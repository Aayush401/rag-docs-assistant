"""Build-time script to index data/sample_docs into CHROMA_DIR."""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config import get_settings
from app.ingestion import ingest_path
from app.vectorstore import get_vector_store


def main() -> None:
    """Ingest sample documents into ChromaDB using the configured embedding backend."""
    settings = get_settings()
    store = get_vector_store()
    chunks = ingest_path(settings.SAMPLE_DOCS_DIR)
    added = store.add_chunks(chunks)
    print(
        f"Build-time index complete (backend={settings.EMBEDDING_BACKEND}): "
        f"added {added} chunks, total indexed {store.count()}."
    )


if __name__ == "__main__":
    main()
