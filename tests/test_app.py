import pytest
from fastapi.testclient import TestClient

import app.store as store
import app.main as main
from app.search import cosine, top_k_chunks
from app.ingest import chunk_text


@pytest.fixture
def client(tmp_path, monkeypatch):
    # Tests ka data asli uploads folder mein nahi jaayega
    monkeypatch.setattr(store, "STORE_DIR", tmp_path)
    monkeypatch.setattr(main, "APP_API_KEY", "test-key")
    return TestClient(main.app, headers={"X-API-Key": "test-key"})


def fake_pdf():
    return b"%PDF-1.4 fake content"


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}


def test_upload_rejects_non_pdf(client):
    r = client.post("/upload", files={"file": ("notes.txt", b"hello", "text/plain")})
    assert r.status_code == 400


def test_upload_rejects_fake_pdf(client):
    r = client.post("/upload", files={"file": ("a.pdf", b"not a pdf", "application/pdf")})
    assert r.status_code == 400


def test_upload_ask_delete_flow(client, monkeypatch):
    monkeypatch.setattr(main, "extract_pages", lambda path: ["Demo Studio 2024 mein bana."])
    monkeypatch.setattr(main, "embed_document", lambda texts: [[1.0, 0.0] for _ in texts])
    monkeypatch.setattr(main, "embed_query", lambda q: [1.0, 0.0])
    monkeypatch.setattr(main, "generate_answer", lambda q, sources: "Demo Studio 2024 mein bana.")

    r = client.post("/upload", files={"file": ("doc.pdf", fake_pdf(), "application/pdf")})
    assert r.status_code == 200
    doc_id = r.json()["doc_id"]
    assert r.json()["pages"] == 1

    r = client.post("/ask", json={"doc_id": doc_id, "question": "Demo Studio kab bana?"})
    assert r.status_code == 200
    body = r.json()
    assert body["answer"] == "Demo Studio 2024 mein bana."
    assert body["sources"][0]["page"] == 1

    r = client.delete(f"/documents/{doc_id}")
    assert r.json() == {"deleted": True}

    r = client.post("/ask", json={"doc_id": doc_id, "question": "Demo Studio kab bana?"})
    assert r.status_code == 404


def test_ask_low_score_skips_llm(client, monkeypatch):
    monkeypatch.setattr(main, "extract_pages", lambda path: ["Kuch aur text."])
    monkeypatch.setattr(main, "embed_document", lambda texts: [[1.0, 0.0] for _ in texts])
    # Query ka vector document se bilkul alag hai, to score 0 aayega
    monkeypatch.setattr(main, "embed_query", lambda q: [0.0, 1.0])

    def should_not_be_called(q, sources):
        raise AssertionError("Gemini call nahi hona chahiye tha")

    monkeypatch.setattr(main, "generate_answer", should_not_be_called)

    r = client.post("/upload", files={"file": ("doc.pdf", fake_pdf(), "application/pdf")})
    doc_id = r.json()["doc_id"]

    r = client.post("/ask", json={"doc_id": doc_id, "question": "Kuch bhi poochiye"})
    assert r.status_code == 200
    assert r.json() == {"answer": "Ye document mein nahi mila.", "sources": []}


def test_invalid_doc_id_is_not_found(client):
    r = client.post("/ask", json={"doc_id": "../secret", "question": "hello there"})
    assert r.status_code == 404
    r = client.delete("/documents/not-a-valid-id")
    assert r.status_code == 404


def test_missing_api_key_is_rejected(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "STORE_DIR", tmp_path)
    monkeypatch.setattr(main, "APP_API_KEY", "test-key")
    c = TestClient(main.app)
    r = c.post("/ask", json={"doc_id": "a" * 32, "question": "hello there"})
    assert r.status_code == 401


def test_cosine_basic():
    assert cosine([1, 0], [1, 0]) == pytest.approx(1.0)
    assert cosine([1, 0], [0, 1]) == pytest.approx(0.0)
    assert cosine([0, 0], [1, 0]) == 0.0


def test_top_k_orders_by_score():
    chunks = [{"text": "a", "page": 1}, {"text": "b", "page": 2}, {"text": "c", "page": 3}]
    vectors = [[0, 1], [1, 0], [0.7, 0.7]]
    top = top_k_chunks([1, 0], chunks, vectors, k=2)
    assert [t["page"] for t in top] == [2, 3]


def test_chunk_text_overlap():
    chunks = chunk_text("a" * 2500)
    assert len(chunks) == 3