"""FastAPI entrypoint. Run: uvicorn app.main:app --reload"""

from fastapi import FastAPI

from app.api.routes import router

app = FastAPI(
    title="RAG Pipeline",
    description="Production-style Retrieval-Augmented Generation service: "
    "ingestion, two-stage retrieval, grounded generation with citations, and evaluation.",
    version="0.1.0",
)
app.include_router(router)
