"""
tests/test_vectorstore.py
─────────────────────────
Unit tests for Phase 3: embedder and FAISS store.
Run with:  python -m pytest tests/test_vectorstore.py -v
"""

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from langchain_core.documents import Document
from config import settings


# ── Embedder tests ─────────────────────────────────────────────────────────

def test_embedding_model_loads():
    from src.vectorstore.embedder import get_embedding_model
    model = get_embedding_model(settings.embed_model_name)
    assert model is not None


def test_embed_query_returns_vector():
    from src.vectorstore.embedder import get_embedding_model, embed_query
    model = get_embedding_model(settings.embed_model_name)
    vec = embed_query("What is machine learning?", model)
    assert isinstance(vec, list)
    assert len(vec) == 384       # all-MiniLM-L6-v2 produces 384-dim vectors
    assert all(isinstance(v, float) for v in vec)


def test_similar_texts_have_higher_score():
    """Semantically similar queries should produce more similar vectors."""
    import numpy as np
    from src.vectorstore.embedder import get_embedding_model, embed_query

    model = get_embedding_model(settings.embed_model_name)

    q1 = embed_query("What is machine learning?", model)
    q2 = embed_query("Explain machine learning to me", model)   # similar
    q3 = embed_query("How do I bake a chocolate cake?", model)  # different

    def cosine(a, b):
        a, b = np.array(a), np.array(b)
        return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))

    score_similar = cosine(q1, q2)
    score_different = cosine(q1, q3)

    assert score_similar > score_different, (
        f"Similar texts should score higher: {score_similar:.3f} vs {score_different:.3f}"
    )


# ── FAISS store tests ──────────────────────────────────────────────────────

def _make_test_chunks():
    return [
        Document(
            page_content="RAG stands for Retrieval Augmented Generation. It combines search with LLMs.",
            metadata={"source": "test.txt", "doc_type": "txt", "page": 0,
                      "chunk_id": "1", "chunk_index": 0, "chunk_total": 3,
                      "char_count": 80, "ingested_at": "2024-01-01"}
        ),
        Document(
            page_content="FAISS is a library for efficient similarity search and clustering of dense vectors.",
            metadata={"source": "test.txt", "doc_type": "txt", "page": 0,
                      "chunk_id": "2", "chunk_index": 1, "chunk_total": 3,
                      "char_count": 82, "ingested_at": "2024-01-01"}
        ),
        Document(
            page_content="Python is a popular programming language used in data science and machine learning.",
            metadata={"source": "test.txt", "doc_type": "txt", "page": 0,
                      "chunk_id": "3", "chunk_index": 2, "chunk_total": 3,
                      "char_count": 83, "ingested_at": "2024-01-01"}
        ),
    ]


def test_build_faiss_index():
    from src.vectorstore.embedder import get_embedding_model
    from src.vectorstore.faiss_store import build_faiss_index

    embeddings = get_embedding_model(settings.embed_model_name)
    chunks = _make_test_chunks()
    store = build_faiss_index(chunks, embeddings)

    assert store is not None
    assert store.index.ntotal == len(chunks)


def test_faiss_save_and_load():
    from src.vectorstore.embedder import get_embedding_model
    from src.vectorstore.faiss_store import build_faiss_index, save_faiss_index, load_faiss_index

    embeddings = get_embedding_model(settings.embed_model_name)
    chunks = _make_test_chunks()
    store = build_faiss_index(chunks, embeddings)

    with tempfile.TemporaryDirectory() as tmpdir:
        idx_path = Path(tmpdir) / "index.faiss"
        pkl_path = Path(tmpdir) / "index.pkl"
        save_faiss_index(store, idx_path, pkl_path)

        assert idx_path.exists()
        assert pkl_path.exists()

        loaded = load_faiss_index(idx_path, embeddings)
        assert loaded.index.ntotal == store.index.ntotal


def test_similarity_search_returns_relevant_result():
    from src.vectorstore.embedder import get_embedding_model
    from src.vectorstore.faiss_store import build_faiss_index, similarity_search

    embeddings = get_embedding_model(settings.embed_model_name)
    chunks = _make_test_chunks()
    store = build_faiss_index(chunks, embeddings)

    results = similarity_search(
        store,
        query="What is FAISS used for?",
        top_k=3,
        similarity_threshold=0.0,
    )

    assert len(results) > 0
    # The FAISS chunk should be the top result
    top_doc, top_score = results[0]
    assert "FAISS" in top_doc.page_content
    assert 0.0 <= top_score <= 1.0


def test_similarity_threshold_filters_results():
    from src.vectorstore.embedder import get_embedding_model
    from src.vectorstore.faiss_store import build_faiss_index, similarity_search

    embeddings = get_embedding_model(settings.embed_model_name)
    chunks = _make_test_chunks()
    store = build_faiss_index(chunks, embeddings)

    # High threshold should return fewer results
    strict = similarity_search(store, "RAG pipeline", top_k=3, similarity_threshold=0.9)
    loose  = similarity_search(store, "RAG pipeline", top_k=3, similarity_threshold=0.0)

    assert len(strict) <= len(loose)


if __name__ == "__main__":
    print("Running smoke tests...")
    test_embedding_model_loads()
    test_embed_query_returns_vector()
    test_build_faiss_index()
    test_faiss_save_and_load()
    test_similarity_search_returns_relevant_result()
    print("All smoke tests passed.")
