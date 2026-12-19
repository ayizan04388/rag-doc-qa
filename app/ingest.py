from pypdf import PdfReader

MAX_PAGES = 50
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 100


def extract_pages(path: str) -> list[str]:
    reader = PdfReader(path)
    if len(reader.pages) > MAX_PAGES:
        raise ValueError(f"PDF mein {MAX_PAGES} pages se zyada nahi hone chahiye.")
    return [page.extract_text() or "" for page in reader.pages]


def chunk_text(text: str) -> list[str]:
    chunks = []
    start = 0
    while start < len(text):
        chunks.append(text[start:start + CHUNK_SIZE])
        start += CHUNK_SIZE - CHUNK_OVERLAP
    return chunks