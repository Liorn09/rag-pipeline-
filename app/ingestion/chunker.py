"""Paragraph-aware text chunking with overlap.

Splits on paragraph boundaries first, then packs paragraphs into chunks of
roughly `chunk_size` characters. Oversized paragraphs are split on sentence
boundaries. Adjacent chunks share `chunk_overlap` characters of context so
retrieval doesn't lose meaning at chunk edges.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field


@dataclass
class Chunk:
    text: str
    source: str                       # e.g. filename or URL
    index: int                        # position of the chunk within the source
    metadata: dict = field(default_factory=dict)

    @property
    def id(self) -> str:
        return f"{self.source}::{self.index}"


_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")


def _split_long_paragraph(paragraph: str, chunk_size: int) -> list[str]:
    """Split a paragraph longer than chunk_size on sentence boundaries."""
    sentences = _SENTENCE_RE.split(paragraph)
    parts: list[str] = []
    current = ""
    for sentence in sentences:
        if current and len(current) + len(sentence) + 1 > chunk_size:
            parts.append(current.strip())
            current = sentence
        else:
            current = f"{current} {sentence}".strip()
    if current.strip():
        parts.append(current.strip())
    return parts


def chunk_text(
    text: str,
    source: str,
    chunk_size: int = 800,
    chunk_overlap: int = 150,
    metadata: dict | None = None,
) -> list[Chunk]:
    """Chunk a document into overlapping, paragraph-aware segments."""
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")

    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]

    # Flatten paragraphs, splitting any that exceed chunk_size on their own.
    units: list[str] = []
    for paragraph in paragraphs:
        if len(paragraph) > chunk_size:
            units.extend(_split_long_paragraph(paragraph, chunk_size))
        else:
            units.append(paragraph)

    chunks: list[Chunk] = []
    current = ""
    for unit in units:
        if current and len(current) + len(unit) + 2 > chunk_size:
            chunks.append(
                Chunk(text=current.strip(), source=source, index=len(chunks), metadata=metadata or {})
            )
            # Seed the next chunk with trailing overlap from the previous one.
            current = current[-chunk_overlap:] + "\n\n" + unit if chunk_overlap else unit
        else:
            current = f"{current}\n\n{unit}".strip()

    if current.strip():
        chunks.append(
            Chunk(text=current.strip(), source=source, index=len(chunks), metadata=metadata or {})
        )
    return chunks
