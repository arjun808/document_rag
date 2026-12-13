import time
from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.core.config import settings
from app.services.vector_store import get_vector_store


def _add_with_retry(store, batch, attempts: int = 4) -> None:
    for attempt in range(attempts):
        try:
            store.add_documents(batch)
            return
        except Exception:
            if attempt == attempts - 1:
                raise
            time.sleep(2**attempt * 5)


def ingest_pdf(path: Path, doc_id: str, filename: str) -> int:
    pages = PyPDFLoader(str(path)).load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
    )
    chunks = splitter.split_documents(pages)

    for chunk in chunks:
        chunk.metadata = {
            "doc_id": doc_id,
            "filename": filename,
            "page": int(chunk.metadata.get("page", 0)),
        }

    store = get_vector_store()
    size = settings.embed_batch_size
    for i in range(0, len(chunks), size):
        _add_with_retry(store, chunks[i : i + size])

    return len(chunks)