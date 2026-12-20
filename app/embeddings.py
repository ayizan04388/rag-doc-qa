import os
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

EMBED_MODEL = "gemini-embedding-001"
BATCH_SIZE = 20  # ek baar mein itne chunks bhejenge, taaki limit na lage

_client = None


def _get_client() -> genai.Client:
    global _client
    if _client is None:
        key = os.getenv("GEMINI_API_KEY")
        if not key:
            raise RuntimeError("GEMINI_API_KEY nahi mili. .env check kariye.")
        _client = genai.Client(api_key=key)
    return _client


def embed_texts(texts: list[str], task_type: str) -> list[list[float]]:
    client = _get_client()
    vectors = []
    for i in range(0, len(texts), BATCH_SIZE):
        batch = texts[i:i + BATCH_SIZE]
        resp = client.models.embed_content(
            model=EMBED_MODEL,
            contents=batch,
            config=types.EmbedContentConfig(task_type=task_type),
        )
        vectors.extend(e.values for e in resp.embeddings)
    return vectors


def embed_document(texts: list[str]) -> list[list[float]]:
    # PDF ke chunks ke liye
    return embed_texts(texts, "RETRIEVAL_DOCUMENT")


def embed_query(text: str) -> list[float]:
    # user ke sawal ke liye
    return embed_texts([text], "RETRIEVAL_QUERY")[0]