import json
import re
from pathlib import Path

STORE_DIR = Path("uploads")
STORE_DIR.mkdir(exist_ok=True)

ID_PATTERN = re.compile(r"[0-9a-f]{32}")


def save_doc(doc_id: str, chunks: list[dict], vectors: list[list[float]]) -> None:
    # chunks: [{"text": "...", "page": 1}, ...]
    data = {"doc_id": doc_id, "chunks": chunks, "vectors": vectors}
    path = STORE_DIR / f"{doc_id}.json"
    path.write_text(json.dumps(data), encoding="utf-8")


def load_doc(doc_id: str) -> dict | None:
    # Security: sirf valid uuid format ki ID allow hai, taaki koi aur path na khul sake
    if not ID_PATTERN.fullmatch(doc_id):
        return None
    path = STORE_DIR / f"{doc_id}.json"
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))