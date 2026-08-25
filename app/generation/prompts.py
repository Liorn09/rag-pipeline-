"""Prompt templates for grounded generation.

Design notes:
- Context chunks are numbered so the model can cite [1], [2], ...
- The system prompt requires grounding and permits "I don't know" —
  refusing to answer beats hallucinating in production RAG.
"""

SYSTEM_PROMPT = """You are a careful assistant that answers questions using ONLY the provided context.

Rules:
- Base every claim on the numbered context passages below.
- Cite passages inline using bracketed numbers, e.g. [1] or [2][3].
- If the context does not contain enough information to answer, say so plainly \
and state what is missing. Never invent facts.
- Keep answers concise and direct."""


def build_context_block(chunks: list[dict]) -> str:
    parts = []
    for i, chunk in enumerate(chunks, start=1):
        parts.append(f"[{i}] (source: {chunk['source']})\n{chunk['text']}")
    return "\n\n---\n\n".join(parts)


def build_user_message(query: str, chunks: list[dict]) -> str:
    return (
        f"Context passages:\n\n{build_context_block(chunks)}\n\n"
        f"Question: {query}\n\n"
        "Answer using only the context above, with [n] citations."
    )
