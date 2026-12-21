# Document Q&A (RAG) API

Upload a PDF and ask questions about it. Answers come only from the document, with page-level sources. Built with FastAPI and Google Gemini.

**Live demo:** https://rag-doc-qa-ysu5.onrender.com (free tier: the first request after idle can take ~50 seconds)

## How it works

1. **Upload:** the PDF is text-extracted page by page, split into overlapping chunks (1000 characters, 100 overlap), embedded with `gemini-embedding-001`, and stored as JSON under `uploads/`.
2. **Ask:** the question is embedded and compared with the chunks using cosine similarity. The top 3 chunks are kept, and only those with a score of at least 0.6 are used.
3. **Answer:** if no chunk passes the threshold, the API returns "Ye document mein nahi mila." without calling the LLM. Otherwise Gemini answers using only the retrieved context and the response includes the page numbers and previews.

## Endpoints

All endpoints except `/health` require the `X-API-Key` header.

| Method | Path | Description |
|---|---|---|
| GET | `/health` | Health check (no auth) |
| POST | `/upload` | Upload a PDF (multipart field `file`, max 5 MB, max 50 pages). Returns `doc_id`, `pages`, `chunks` |
| POST | `/ask` | JSON body `{"doc_id": "...", "question": "..."}`. Returns `answer` and `sources` |
| DELETE | `/documents/{doc_id}` | Delete a stored document |

Error codes: `401` missing or wrong API key, `404` unknown document, `413` file too large, `400` invalid PDF or no extractable text, `429` rate limit (30 requests per minute per key), `502` upstream Gemini error.

Interactive docs (`/docs`) are disabled in production and enabled only when `ENABLE_DOCS=1` is set.

### Example

```bash
curl -X POST https://rag-doc-qa-ysu5.onrender.com/upload \
  -H "X-API-Key: YOUR_APP_API_KEY" \
  -F "file=@sample.pdf"

curl -X POST https://rag-doc-qa-ysu5.onrender.com/ask \
  -H "X-API-Key: YOUR_APP_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"doc_id": "DOC_ID_FROM_UPLOAD", "question": "What is this document about?"}'
```

## Configuration

Create a `.env` file in the project root (it is git-ignored):

```
GEMINI_API_KEY=your_gemini_api_key
APP_API_KEY=your_long_random_key
ENABLE_DOCS=0
```

Generate an app key with:

```bash
python -c "import secrets; print(secrets.token_urlsafe(32))"
```

| Variable | Required | Purpose |
|---|---|---|
| `GEMINI_API_KEY` | yes | Google Gemini API key |
| `APP_API_KEY` | yes | Key clients must send in `X-API-Key` |
| `ENABLE_DOCS` | no | Set to `1` to expose `/docs` locally |

## Local setup (Windows)

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
uvicorn app.main:app --reload
```

Then open http://127.0.0.1:8000/docs (with `ENABLE_DOCS=1`).

## Tests

```bash
python -m pytest -v
```

The tests mock the Gemini calls, so they run offline and cost nothing.

## Docker

```bash
docker build -t rag-doc-qa .
docker run -p 8000:8000 --env-file .env rag-doc-qa
```

The image runs as a non-root user and excludes `.env`, `uploads/` and tests from the build context.

## Deployment (Render)

- Type: Web Service, runtime Docker, branch `main`
- Environment variables: `GEMINI_API_KEY`, `APP_API_KEY` (do not set `ENABLE_DOCS` in production)
- Health check path: `/health`

## Known limitations

- **No persistent storage on the free tier:** uploaded documents are lost on restart or redeploy.
- **Single instance only:** the rate limiter is in memory and per process.
- **Shared API key:** there are no per-user keys yet.
- **Uploaded text is stored unencrypted** on disk until deleted.
- A privacy notice is needed before public use (DPDP Act, 2023).

## Project structure

```
app/
  main.py        FastAPI routes, auth, rate limit, upload/ask flow
  ingest.py      PDF text extraction and chunking
  embeddings.py  Gemini embedding calls
  store.py       JSON document storage
  search.py      Cosine similarity and top-k retrieval
  answer.py      Gemini answer generation with source-only prompt
tests/           Offline pytest suite
Dockerfile
requirements.txt
```
