"""Load documents from disk into (text, source, metadata) tuples.

Starter version supports .txt and .md. Extend with PDF (pypdf / OCR),
HTML (trafilatura), and DOCX loaders as needed — keep the return
contract identical so the rest of the pipeline never changes.
"""

from __future__ import annotations

from pathlib import Path

SUPPORTED_EXTENSIONS = {".txt", ".md"}


def load_file(path: Path) -> tuple[str, str, dict]:
    if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Unsupported file type: {path.suffix} ({path.name})")
    text = path.read_text(encoding="utf-8", errors="replace")
    metadata = {"filename": path.name, "extension": path.suffix.lower()}
    return text, path.name, metadata


def load_directory(directory: Path) -> list[tuple[str, str, dict]]:
    docs = []
    for path in sorted(directory.rglob("*")):
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS:
            docs.append(load_file(path))
    return docs
