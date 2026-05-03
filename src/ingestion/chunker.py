"""
src/ingestion/chunker.py
────────────────────────
Splits cleaned documents into chunks using RecursiveCharacterTextSplitter.
Enriches every chunk with metadata needed for retrieval and traceability.
"""

import uuid
from datetime import datetime, timezone
from typing import List

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


def chunk_documents(
    docs: List[Document],
    chunk_size: int = 800,
    chunk_overlap: int = 100,
) -> List[Document]:
    """
    Split documents into overlapping chunks.

    Each chunk gets enriched metadata:
      - chunk_id      : unique UUID for this chunk
      - chunk_index   : position within the source document
      - chunk_total   : total chunks from this source document
      - source        : original filename
      - doc_type      : pdf / txt / markdown / docx
      - page          : original page number (if available)
      - ingested_at   : ISO timestamp of when this chunk was created
      - char_count    : number of characters in the chunk
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        # Try to split on paragraph breaks first, then sentences, then words
        separators=["\n\n", "\n", ". ", "! ", "? ", " ", ""],
        length_function=len,
    )

    all_chunks: List[Document] = []
    ingested_at = datetime.now(timezone.utc).isoformat()

    # Group docs by source so we can set chunk_total per document
    from collections import defaultdict
    docs_by_source: dict = defaultdict(list)
    for doc in docs:
        source = doc.metadata.get("source", "unknown")
        docs_by_source[source].append(doc)

    for source, source_docs in docs_by_source.items():
        source_chunks = splitter.split_documents(source_docs)

        for idx, chunk in enumerate(source_chunks):
            chunk.metadata.update({
                "chunk_id":    str(uuid.uuid4()),
                "chunk_index": idx,
                "chunk_total": len(source_chunks),
                "ingested_at": ingested_at,
                "char_count":  len(chunk.page_content),
                # Preserve existing source/doc_type/page if already set
                "source":      chunk.metadata.get("source", source),
                "doc_type":    chunk.metadata.get("doc_type", "unknown"),
                "page":        chunk.metadata.get("page", 0),
            })
            all_chunks.append(chunk)

    return all_chunks


def chunks_to_dicts(chunks: List[Document]) -> List[dict]:
    """Convert chunks to JSON-serialisable dicts for saving to disk."""
    return [
        {
            "page_content": chunk.page_content,
            "metadata": chunk.metadata
        }
        for chunk in chunks
    ]


def dicts_to_chunks(data: List[dict]) -> List[Document]:
    """Restore chunks from saved JSON dicts."""
    return [
        Document(
            page_content=item["page_content"],
            metadata=item["metadata"]
        )
        for item in data
    ]
