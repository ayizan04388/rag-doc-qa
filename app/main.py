import os
import secrets
import time
import uuid
from collections import defaultdict, deque
from pathlib import Path

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, File, HTTPException, Security, UploadFile
from fastapi.security import APIKeyHeader
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from app.ingest import chunk_text, extract_pages
from app.embeddings import embed_document, embed_query
from app.store import save_doc, load_doc, delete_doc
from app.search import top_k_chunks
from app.answer import generate_answer

load_dotenv()
APP_API_KEY = os.getenv("APP_API_KEY")
ENABLE_DOCS = os.getenv("ENABLE_DOCS") == "1"  # production mein docs band rahenge
api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)

RATE_LIMIT = 30  # ek key se ek minute mein itni requests
RATE_WINDOW = 60  # seconds
_hits = defaultdict(deque)


def check_rate_limit(key: str):
    now = time.time()
    q = _hits[key]
    while q and now - q[0] > RATE_WINDOW:
        q.popleft()
    if len(q) >= RATE_LIMIT:
        raise HTTPException(status_code=429, detail="Bahut zyada requests. Thodi der baad try kariye.")
    q.append(now)


def require_api_key(x_api_key: str | None = Security(api_key_header)):
    if not APP_API_KEY:
        raise HTTPException(status_code=500, detail="Server par APP_API_KEY set nahi hai.")
    if not x_api_key or not secrets.compare_digest(x_api_key, APP_API_KEY):
        raise HTTPException(status_code=401, detail="API key galat ya missing hai.")
    check_rate_limit(x_api_key)


app = FastAPI(
    title="Document Q&A (RAG) API",
    docs_url="/docs" if ENABLE_DOCS else None,
    openapi_url="/openapi.json" if ENABLE_DOCS else None,
    redoc_url=None,
)

UPLOAD_DIR = Path("uploads")
UPLOAD_DIR.mkdir(exist_ok=True)
MAX_BYTES = 5 * 1024 * 1024  # 5 MB
MIN_SCORE = 0.6  # isse kam score wale chunks ko relevant nahi maanenge


class AskRequest(BaseModel):
    doc_id: str
    question: str = Field(min_length=3, max_length=500)

@app.get("/", include_in_schema=False)
def home():
    return FileResponse(Path(__file__).parent / "landing.html")
@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/upload", dependencies=[Depends(require_api_key)])
async def upload(file: UploadFile = File(...)):
    if not (file.filename or "").lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Sirf PDF file allowed hai.")

    data = await file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise HTTPException(status_code=413, detail="File 5 MB se badi hai.")
    if not data.startswith(b"%PDF-"):
        raise HTTPException(status_code=400, detail="Ye asli PDF nahi lag rahi.")

    doc_id = uuid.uuid4().hex
    path = UPLOAD_DIR / f"{doc_id}.pdf"
    path.write_bytes(data)

    try:
        pages = extract_pages(str(path))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception:
        raise HTTPException(status_code=400, detail="PDF padhi nahi ja saki.")
    finally:
        # Original PDF hamesha delete hogi, sirf text aur vectors rakhenge
        path.unlink(missing_ok=True)

    chunks = []
    for page_no, page_text in enumerate(pages, start=1):
        for c in chunk_text(page_text):
            if c.strip():
                chunks.append({"text": c, "page": page_no})

    if not chunks:
        raise HTTPException(
            status_code=400,
            detail="PDF mein padhne layak text nahi mila (shayad scanned PDF hai).",
        )

    try:
        vectors = embed_document([c["text"] for c in chunks])
    except Exception:
        raise HTTPException(
            status_code=502,
            detail="Embedding banane mein error aaya. Thodi der baad try kariye.",
        )

    save_doc(doc_id, chunks, vectors)
    return {"doc_id": doc_id, "pages": len(pages), "chunks": len(chunks)}


@app.post("/ask", dependencies=[Depends(require_api_key)])
def ask(req: AskRequest):
    doc = load_doc(req.doc_id)
    if doc is None:
        raise HTTPException(status_code=404, detail="Document nahi mila.")

    try:
        qvec = embed_query(req.question)
    except Exception:
        raise HTTPException(status_code=502, detail="Sawal process nahi ho paya. Thodi der baad try kariye.")

    top = top_k_chunks(qvec, doc["chunks"], doc["vectors"], k=3)
    top = [s for s in top if s["score"] >= MIN_SCORE]

    # Koi relevant chunk nahi mila, to Gemini ko call hi nahi karenge (paisa bhi bachega)
    if not top:
        return {"answer": "Ye document mein nahi mila.", "sources": []}

    try:
        answer = generate_answer(req.question, top)
    except Exception:
        raise HTTPException(status_code=502, detail="Answer banane mein error aaya.")

    return {
        "answer": answer,
        "sources": [
            {"page": s["page"], "score": s["score"], "preview": s["text"][:200]}
            for s in top
        ],
    }


@app.delete("/documents/{doc_id}", dependencies=[Depends(require_api_key)])
def remove_document(doc_id: str):
    if not delete_doc(doc_id):
        raise HTTPException(status_code=404, detail="Document nahi mila.")
    return {"deleted": True}