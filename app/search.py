import math


def cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)


def top_k_chunks(query_vec: list[float], chunks: list[dict], vectors: list[list[float]], k: int = 3) -> list[dict]:
    # Har chunk ka score nikaalo, phir sabse milte-julte top k chunks lautaao
    scored = [(cosine(query_vec, v), i) for i, v in enumerate(vectors)]
    scored.sort(reverse=True)
    return [
        {**chunks[i], "score": round(score, 4)}
        for score, i in scored[:k]
    ]