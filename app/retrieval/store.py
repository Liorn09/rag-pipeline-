"""Vector store wrapper: Chroma (persistent, local) + sentence-transformers embeddings.

The rest of the app only talks to VectorStore, so swapping Chroma for
pgvector/Qdrant/Pinecone later means changing this one file.
"""

from __future__ import annotations

from functools import lru_cache

import chromadb
from sentence_transformers import SentenceTransformer

from app.config import get_settings
from app.ingestion.chunker import Chunk


@lru_cache
def _embedder() -> SentenceTransformer:
    return SentenceTransformer(get_settings().embedding_model)


def embed_texts(texts: list[str]) -> list[list[float]]:
    return _embedder().encode(texts, normalize_embeddings=True).tolist()


class VectorStore:
    def __init__(self) -> None:
        settings = get_settings()
        self._client = chromadb.PersistentClient(path=settings.chroma_dir)
        self._collection = self._client.get_or_create_collection(
            name=settings.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def add_chunks(self, chunks: list[Chunk]) -> int:
        if not chunks:
            return 0
        self._collection.upsert(
            ids=[c.id for c in chunks],
            documents=[c.text for c in chunks],
            embeddings=embed_texts([c.text for c in chunks]),
            metadatas=[{"source": c.source, "index": c.index, **c.metadata} for c in chunks],
        )
        return len(chunks)

    def query(self, text: str, top_k: int) -> list[dict]:
        """Return the top_k most similar chunks as dicts with text/source/score."""
        result = self._collection.query(
            query_embeddings=embed_texts([text]),
            n_results=top_k,
            include=["documents", "metadatas", "distances"],
        )
        hits = []
        for doc, meta, distance in zip(
            result["documents"][0], result["metadatas"][0], result["distances"][0]
        ):
            hits.append(
                {
                    "text": doc,
                    "source": meta.get("source", "unknown"),
                    "chunk_index": meta.get("index", -1),
                    "score": 1.0 - distance,  # cosine distance -> similarity
                }
            )
        return hits

    def count(self) -> int:
        return self._collection.count()

    def reset(self) -> None:
        settings = get_settings()
        self._client.delete_collection(settings.collection_name)
        self._collection = self._client.get_or_create_collection(
            name=settings.collection_name, metadata={"hnsw:space": "cosine"}
        )
