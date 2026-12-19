import uuid
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile

from app.ingest import chunk_text, extract_pages

app = FastAPI(title="Document Q&A (RAG) API")

UPLOAD_DIR = Path("uploads")
UPLOAD_DIR.mkdir(exist_ok=True)
MAX_BYTES = 5 * 1024 * 1024  # 5 MB


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/upload")
async def upload(file: UploadFile = File(...)):
    if not (file.filename or "").lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Sirf PDF file allowed hai.")

    data = await file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise HTTPException(status_code=413, detail="File 5 MB se badi hai.")
    if not data.startswith(b"%PDF-"):
        raise HTTPException(status_code=400, detail="Ye asli PDF nahi lag rahi.")

    # File ka naam user ka nahi, humara random naam hoga
    doc_id = uuid.uuid4().hex
    path = UPLOAD_DIR / f"{doc_id}.pdf"
    path.write_bytes(data)

    try:
        pages = extract_pages(str(path))
    except ValueError as e:
        path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=str(e))
    except Exception:
        path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail="PDF padhi nahi ja saki.")

    chunks = [c for page in pages for c in chunk_text(page)]
    return {"doc_id": doc_id, "pages": len(pages), "chunks": len(chunks)}