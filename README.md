# RAG Pipeline

A production-style **Retrieval-Augmented Generation** service: document ingestion, two-stage retrieval (vector search + cross-encoder reranking), grounded generation with inline citations, and a built-in evaluation harness.

Built to demonstrate how I structure RAG systems for production — not a notebook demo. Clean module boundaries, a swappable vector store, an LLM layer isolated to one file, and evaluation treated as a first-class feature.

## Architecture

```
                    ┌─────────────────────────────────────────────┐
                    │                FastAPI service              │
                    └─────────────────────────────────────────────┘
   INGESTION                    RETRIEVAL                 GENERATION
┌──────────────┐    ┌───────────────────────────────┐   ┌──────────────────┐
│ load .md/.txt │    │ 1. embed query                │   │ numbered context │
│ paragraph-    │───▶│ 2. vector search (Chroma)     │──▶│ grounded prompt  │
│ aware chunks  │    │    top_k = 8                  │   │ Claude generates │
│ + overlap     │    │ 3. cross-encoder rerank       │   │ answer + [n]     │
│ embeddings    │    │    keep top_n = 4             │   │ citations        │
└──────────────┘    └───────────────────────────────┘   └──────────────────┘
                                    │
                          ┌─────────────────┐
                          │ EVAL HARNESS     │
                          │ hit rate · MRR   │
                          │ LLM-judged       │
                          │ faithfulness     │
                          └─────────────────┘
```

**Design decisions worth noting:**

- **Two-stage retrieval.** Embedding search casts a wide net; a cross-encoder then reads each (query, chunk) pair together and re-scores for true relevance. This is one of the highest-leverage quality improvements in RAG.
- **Grounded-or-refuse prompting.** The system prompt requires citations `[1][2]` and explicitly permits "the context doesn't contain this" - in production, refusing beats hallucinating.
- **Evaluation built in.** Retrieval hit rate, MRR, and LLM-judged faithfulness, runnable against a JSONL eval set. If you can't measure a RAG system, you can't improve it.
- **Swappable everything.** Chroma → pgvector/Qdrant is a one-file change (`app/retrieval/store.py`). Same for the LLM provider (`app/generation/llm.py`).
- **Local-first.** Embeddings and reranking run locally via sentence-transformers — no API cost to develop. Only generation calls an API.

## Quickstart

```bash
git clone https://github.com/Liorn09/rag-pipeline && cd rag-pipeline
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env        # add your ANTHROPIC_API_KEY

# Index the sample docs, then start the API
python -m scripts.ingest data/sample_docs
uvicorn app.main:app --reload
```

Query it:

```bash
curl -X POST localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"query": "Why does reranking improve RAG quality?"}'
```

```json
{
  "answer": "Reranking improves quality because the cross-encoder reads the query and chunk together, re-scoring candidates for true relevance rather than raw embedding similarity [3]...",
  "sources": [
    {"n": 1, "source": "rag_overview.md", "chunk_index": 2, "score": 0.87, "preview": "..."}
  ]
}
```

Ingest your own files via the API:

```bash
curl -X POST localhost:8000/ingest -F "files=@mydoc.md"
```

## Evaluation

Create an eval set (`data/eval_questions.jsonl`):

```jsonl
{"question": "What are the core components of a RAG pipeline?", "expected_source": "rag_overview.md"}
{"question": "How is RAG quality measured?", "expected_source": "rag_overview.md"}
```

Run it:

```bash
python -m app.evaluation.harness data/eval_questions.jsonl
```

```json
{
  "cases": 2,
  "retrieval_hit_rate": 1.0,
  "mrr": 1.0,
  "mean_faithfulness": 4.5
}
```

## Project structure

```
app/
├── api/routes.py            # /ingest, /query, /stats, /health
├── ingestion/
│   ├── loader.py            # .md/.txt loaders (extend: PDF, HTML, DOCX)
│   └── chunker.py           # paragraph-aware chunking with overlap
├── retrieval/
│   ├── store.py             # Chroma + sentence-transformers (swappable)
│   └── retriever.py         # vector search → cross-encoder rerank
├── generation/
│   ├── prompts.py           # grounded prompt with [n] citation contract
│   ├── llm.py               # Anthropic client (isolated, swappable)
│   └── pipeline.py          # retrieve → prompt → generate → package
└── evaluation/harness.py    # hit rate, MRR, LLM-judged faithfulness
tests/                       # unit tests (chunker invariants)
scripts/ingest.py            # CLI bulk ingestion
```

## Configuration

Everything tunable lives in `.env` (see `.env.example`): model, chunk size/overlap, `top_k`, reranker on/off. Defaults are sensible for small corpora.

## Roadmap

- [ ] PDF ingestion with OCR fallback (Tesseract) for scanned documents
- [ ] Hybrid retrieval (BM25 + dense) with reciprocal rank fusion
- [ ] Streaming responses (SSE)
- [ ] Query rewriting / multi-query expansion
- [ ] pgvector backend + docker-compose deployment profile

## Tests

```bash
pytest
```

---

**Author:** Omolayo Ipinsanmi · [Portfolio](https://liorn09.github.io/portfolio/) · [LinkedIn](https://www.linkedin.com/in/ipinsanmilayo)
