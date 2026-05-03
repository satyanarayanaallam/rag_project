"""
src/vectorstore/embedder.py
───────────────────────────
Local embedding service using sentence-transformers.
No API key needed. Downloads the model once (~90MB), caches it locally.

Model: all-MiniLM-L6-v2
  - 384-dimensional vectors
  - Fast on CPU (~500 chunks/sec)
  - Good general-purpose semantic similarity
"""

import time
from typing import List

from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings


def get_embedding_model(model_name: str) -> HuggingFaceEmbeddings:
    """
    Load and return the HuggingFace embedding model.
    First call downloads the model (~90MB) and caches it.
    Subsequent calls load from cache instantly.
    """
    print(f"  Loading embedding model: {model_name}")
    print(f"  (downloads ~90MB on first run, cached after)")

    start = time.time()
    embeddings = HuggingFaceEmbeddings(
        model_name=model_name,
        model_kwargs={"device": "cpu"},
        encode_kwargs={
            "normalize_embeddings": True,  # Normalise for cosine similarity
            "batch_size": 32,
        },
    )
    elapsed = round(time.time() - start, 2)
    print(f"  Embedding model loaded in {elapsed}s")
    return embeddings


def embed_texts(texts: List[str], embeddings: HuggingFaceEmbeddings) -> List[List[float]]:
    """
    Embed a list of raw strings. Returns list of float vectors.
    Used for testing — the FAISS store handles batch embedding internally.
    """
    return embeddings.embed_documents(texts)


def embed_query(query: str, embeddings: HuggingFaceEmbeddings) -> List[float]:
    """
    Embed a single query string.
    Uses embed_query (not embed_documents) for query-optimised encoding.
    """
    return embeddings.embed_query(query)
