"""End-to-end RAG pipeline: retrieve -> assemble prompt -> generate -> package answer."""

from __future__ import annotations

from dataclasses import dataclass

from app.generation.llm import complete
from app.generation.prompts import SYSTEM_PROMPT, build_user_message
from app.retrieval.retriever import retrieve
from app.retrieval.store import VectorStore


@dataclass
class RAGAnswer:
    answer: str
    sources: list[dict]   # the chunks the answer was grounded in

    def to_dict(self) -> dict:
        return {
            "answer": self.answer,
            "sources": [
                {
                    "n": i + 1,
                    "source": chunk["source"],
                    "chunk_index": chunk["chunk_index"],
                    "score": round(chunk.get("rerank_score", chunk.get("score", 0.0)), 4),
                    "preview": chunk["text"][:200],
                }
                for i, chunk in enumerate(self.sources)
            ],
        }


def answer_query(query: str, store: VectorStore | None = None) -> RAGAnswer:
    chunks = retrieve(query, store=store)

    if not chunks:
        return RAGAnswer(
            answer="No documents have been ingested yet, so I can't answer that. "
            "Ingest documents first via POST /ingest.",
            sources=[],
        )

    answer = complete(system=SYSTEM_PROMPT, user_message=build_user_message(query, chunks))
    return RAGAnswer(answer=answer, sources=chunks)
