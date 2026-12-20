import json
import re
from pathlib import Path

STORE_DIR = Path("uploads")
STORE_DIR.mkdir(exist_ok=True)

ID_PATTERN = re.compile(r"[0-9a-f]{32}")


def _path_for(doc_id: str) -> Path | None:
    # Security: sirf valid uuid format allow hai, taaki koi aur path na khul sake
    if not ID_PATTERN.fullmatch(doc_id):
        return None
    return STORE_DIR / f"{doc_id}.json"


def save_doc(doc_id: str, chunks: list[dict], vectors: list[list[float]]) -> None:
    path = _path_for(doc_id)
    if path is None:
        raise ValueError("Invalid doc_id")
    data = {"doc_id": doc_id, "chunks": chunks, "vectors": vectors}
    path.write_text(json.dumps(data), encoding="utf-8")


def load_doc(doc_id: str) -> dict | None:
    path = _path_for(doc_id)
    if path is None or not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def delete_doc(doc_id: str) -> bool:
    path = _path_for(doc_id)
    if path is None or not path.exists():
        return False
    path.unlink()
    return True