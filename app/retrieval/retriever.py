"""Two-stage retrieval: vector search, then optional cross-encoder reranking.

Stage 1 casts a wide net (top_k by embedding similarity).
Stage 2 re-scores each (query, chunk) pair with a cross-encoder, which reads
both texts together and is far better at judging true relevance. The final
context sent to the LLM is the rerank_top_n best chunks.
"""

from __future__ import annotations

from functools import lru_cache

from sentence_transformers import CrossEncoder

from app.config import get_settings
from app.retrieval.store import VectorStore


@lru_cache
def _reranker() -> CrossEncoder:
    return CrossEncoder(get_settings().reranker_model)


def rerank(query: str, hits: list[dict], top_n: int) -> list[dict]:
    if not hits:
        return []
    scores = _reranker().predict([(query, hit["text"]) for hit in hits])
    for hit, score in zip(hits, scores):
        hit["rerank_score"] = float(score)
    return sorted(hits, key=lambda h: h["rerank_score"], reverse=True)[:top_n]


def retrieve(query: str, store: VectorStore | None = None) -> list[dict]:
    """Full retrieval pass. Returns chunks ready for prompt assembly."""
    settings = get_settings()
    store = store or VectorStore()

    hits = store.query(query, top_k=settings.top_k)

    if settings.enable_reranker:
        return rerank(query, hits, top_n=settings.rerank_top_n)
    return hits[: settings.rerank_top_n]
