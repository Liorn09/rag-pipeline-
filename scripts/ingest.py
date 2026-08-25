"""CLI ingestion: python -m scripts.ingest data/sample_docs"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config import get_settings          # noqa: E402
from app.ingestion.chunker import chunk_text  # noqa: E402
from app.ingestion.loader import load_directory  # noqa: E402
from app.retrieval.store import VectorStore   # noqa: E402


def main() -> None:
    directory = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data/sample_docs")
    settings = get_settings()
    store = VectorStore()

    docs = load_directory(directory)
    if not docs:
        print(f"No supported documents found in {directory}")
        return

    total = 0
    for text, source, metadata in docs:
        chunks = chunk_text(
            text, source=source,
            chunk_size=settings.chunk_size, chunk_overlap=settings.chunk_overlap,
            metadata=metadata,
        )
        total += store.add_chunks(chunks)
        print(f"  {source}: {len(chunks)} chunks")

    print(f"\nIndexed {total} chunks from {len(docs)} files. Store now holds {store.count()} chunks.")


if __name__ == "__main__":
    main()
