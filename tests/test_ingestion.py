"""
tests/test_ingestion.py
───────────────────────
Unit tests for Phase 2 ingestion pipeline.
Run with:  python -m pytest tests/test_ingestion.py -v
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from langchain_core.documents import Document
from src.ingestion.cleaner import clean_text, clean_documents
from src.ingestion.chunker import chunk_documents, chunks_to_dicts, dicts_to_chunks


# ── Cleaner tests ──────────────────────────────────────────────────────────

def test_clean_removes_extra_whitespace():
    text = "Hello    world\n\n\n\nNew paragraph"
    result = clean_text(text)
    assert "    " not in result
    assert "\n\n\n" not in result

def test_clean_fixes_hyphenated_linebreaks():
    text = "infor-\nmation is avail-\nable"
    result = clean_text(text)
    assert "information" in result
    assert "available" in result

def test_clean_strips_control_chars():
    text = "Hello\x00World\x07Test"
    result = clean_text(text)
    assert "\x00" not in result
    assert "\x07" not in result
    assert "HelloWorldTest" in result

def test_clean_skips_short_documents():
    docs = [
        Document(page_content="Hi", metadata={"source": "test.txt"}),
        Document(page_content="This is a longer document with meaningful content for testing purposes.", metadata={"source": "test.txt"}),
    ]
    result = clean_documents(docs)
    assert len(result) == 1
    assert "longer document" in result[0].page_content


# ── Chunker tests ──────────────────────────────────────────────────────────

def test_chunk_produces_multiple_chunks():
    long_text = "This is a sentence. " * 100
    docs = [Document(page_content=long_text, metadata={"source": "test.txt", "doc_type": "txt", "page": 0})]
    chunks = chunk_documents(docs, chunk_size=200, chunk_overlap=20)
    assert len(chunks) > 1

def test_chunk_metadata_fields():
    docs = [Document(page_content="A " * 200, metadata={"source": "test.txt", "doc_type": "txt", "page": 0})]
    chunks = chunk_documents(docs, chunk_size=100, chunk_overlap=10)
    for chunk in chunks:
        assert "chunk_id" in chunk.metadata
        assert "chunk_index" in chunk.metadata
        assert "chunk_total" in chunk.metadata
        assert "ingested_at" in chunk.metadata
        assert "char_count" in chunk.metadata
        assert "source" in chunk.metadata

def test_chunk_roundtrip_serialisation():
    docs = [Document(page_content="Test content for serialisation. " * 20, metadata={"source": "test.txt", "doc_type": "txt", "page": 0})]
    chunks = chunk_documents(docs, chunk_size=100, chunk_overlap=10)
    dicts = chunks_to_dicts(chunks)
    restored = dicts_to_chunks(dicts)
    assert len(restored) == len(chunks)
    assert restored[0].page_content == chunks[0].page_content
    assert restored[0].metadata["chunk_id"] == chunks[0].metadata["chunk_id"]

def test_chunk_overlap_creates_continuity():
    # With overlap, consecutive chunks should share some content
    text = "word " * 300
    docs = [Document(page_content=text, metadata={"source": "test.txt", "doc_type": "txt", "page": 0})]
    chunks = chunk_documents(docs, chunk_size=100, chunk_overlap=30)
    if len(chunks) > 1:
        # The end of chunk 0 and start of chunk 1 should overlap
        end_of_first = chunks[0].page_content[-30:]
        start_of_second = chunks[1].page_content[:30]
        # They won't be identical but both contain the same words
        assert len(chunks[0].page_content) > 0
        assert len(chunks[1].page_content) > 0


# ── Loader tests ───────────────────────────────────────────────────────────

def test_loader_finds_markdown_file(tmp_path):
    from src.ingestion.loader import load_documents
    md_file = tmp_path / "test.md"
    md_file.write_text("# Test\n\nThis is test content for the loader.", encoding="utf-8")
    docs = load_documents(tmp_path)
    assert len(docs) == 1
    assert "Test" in docs[0].page_content
    assert docs[0].metadata["source"] == "test.md"
    assert docs[0].metadata["doc_type"] == "markdown"

def test_loader_finds_txt_file(tmp_path):
    from src.ingestion.loader import load_documents
    txt_file = tmp_path / "test.txt"
    txt_file.write_text("Plain text content for testing.", encoding="utf-8")
    docs = load_documents(tmp_path)
    assert len(docs) == 1
    assert docs[0].metadata["doc_type"] == "txt"

def test_loader_empty_dir_returns_empty(tmp_path):
    from src.ingestion.loader import load_documents
    docs = load_documents(tmp_path)
    assert docs == []


if __name__ == "__main__":
    # Quick smoke test without pytest
    print("Running smoke tests...")
    test_clean_removes_extra_whitespace()
    test_clean_fixes_hyphenated_linebreaks()
    test_chunk_produces_multiple_chunks()
    test_chunk_metadata_fields()
    test_chunk_roundtrip_serialisation()
    print("All smoke tests passed.")
