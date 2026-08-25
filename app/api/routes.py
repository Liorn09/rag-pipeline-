"""HTTP API: ingest documents, query the pipeline, inspect status."""

from __future__ import annotations

import tempfile
from pathlib import Path

from fastapi import APIRouter, HTTPException, UploadFile
from pydantic import BaseModel, Field

from app.config import get_settings
from app.generation.pipeline import answer_query
from app.ingestion.chunker import chunk_text
from app.ingestion.loader import SUPPORTED_EXTENSIONS, load_file
from app.retrieval.store import VectorStore

router = APIRouter()


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000)


class IngestResponse(BaseModel):
    files: int
    chunks_indexed: int
    total_chunks_in_store: int


@router.get("/health")
def health() -> dict:
    return {"status": "ok"}


@router.get("/stats")
def stats() -> dict:
    store = VectorStore()
    settings = get_settings()
    return {
        "chunks_in_store": store.count(),
        "collection": settings.collection_name,
        "reranker_enabled": settings.enable_reranker,
        "llm_model": settings.llm_model,
    }


@router.post("/ingest", response_model=IngestResponse)
async def ingest(files: list[UploadFile]) -> IngestResponse:
    settings = get_settings()
    store = VectorStore()
    total_new = 0

    for upload in files:
        suffix = Path(upload.filename or "upload.txt").suffix.lower()
        if suffix not in SUPPORTED_EXTENSIONS:
            raise HTTPException(415, f"Unsupported file type: {suffix}")

        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp.write(await upload.read())
            tmp_path = Path(tmp.name)

        try:
            text, _, metadata = load_file(tmp_path)
            chunks = chunk_text(
                text,
                source=upload.filename or tmp_path.name,
                chunk_size=settings.chunk_size,
                chunk_overlap=settings.chunk_overlap,
                metadata=metadata,
            )
            total_new += store.add_chunks(chunks)
        finally:
            tmp_path.unlink(missing_ok=True)

    return IngestResponse(
        files=len(files), chunks_indexed=total_new, total_chunks_in_store=store.count()
    )


@router.post("/query")
def query(request: QueryRequest) -> dict:
    return answer_query(request.query).to_dict()
