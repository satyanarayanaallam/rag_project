"""
src/vectorstore/faiss_store.py
──────────────────────────────
Builds, saves, loads, and searches the FAISS vector index.

FAISS (Facebook AI Similarity Search) runs entirely locally —
no network calls, no API keys, persists to two files on disk:
  - vectorstore/index.faiss   (the actual vectors)
  - vectorstore/index.pkl     (metadata + document mapping)
"""

from pathlib import Path
from typing import List, Tuple

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings


def build_faiss_index(
    chunks: List[Document],
    embeddings: HuggingFaceEmbeddings,
) -> FAISS:
    """
    Build a FAISS index from a list of Document chunks.
    Embeds all chunks in batches and creates the index in memory.
    """
    if not chunks:
        raise ValueError("Cannot build index from empty chunk list.")

    print(f"  Embedding {len(chunks)} chunks — this may take a minute...")
    store = FAISS.from_documents(chunks, embeddings)
    print(f"  Index built with {store.index.ntotal} vectors")
    return store


def save_faiss_index(store: FAISS, index_path: Path, pkl_path: Path) -> None:
    """
    Persist the FAISS index to disk.
    Saves two files: index.faiss (vectors) and index.pkl (docstore + metadata).
    """
    index_path.parent.mkdir(parents=True, exist_ok=True)
    store.save_local(
        folder_path=str(index_path.parent),
        index_name=index_path.stem,   # "index" → saves index.faiss + index.pkl
    )
    print(f"  Saved index.faiss ({_file_size(index_path)})")
    print(f"  Saved index.pkl   ({_file_size(pkl_path)})")


def load_faiss_index(
    index_path: Path,
    embeddings: HuggingFaceEmbeddings,
) -> FAISS:
    """
    Load a previously saved FAISS index from disk.
    Called once at API startup — kept in memory for all requests.
    """
    if not index_path.exists():
        raise FileNotFoundError(
            f"FAISS index not found at {index_path}\n"
            f"Run:  python build_index.py"
        )

    store = FAISS.load_local(
        folder_path=str(index_path.parent),
        embeddings=embeddings,
        index_name=index_path.stem,
        allow_dangerous_deserialization=True,  # Safe — we built this index ourselves
    )
    print(f"  Loaded FAISS index: {store.index.ntotal} vectors")
    return store


def similarity_search(
    store: FAISS,
    query: str,
    top_k: int = 5,
    similarity_threshold: float = 0.65,
) -> List[Tuple[Document, float]]:
    """
    Search the FAISS index for chunks most similar to the query.

    Returns a list of (Document, score) tuples where score is cosine
    similarity (0.0–1.0). Chunks below similarity_threshold are filtered out.

    We use similarity_search_with_score (raw L2 distance) and convert manually:
        cosine_similarity = 1 - (l2_distance / 2)
    This is valid because embeddings are L2-normalised at encode time,
    so L2 distance and cosine distance are directly related.
    LangChain's similarity_search_with_relevance_scores can return negative
    values when the index score_threshold logic misfires — we avoid it.
    """
    raw_results = store.similarity_search_with_score(query=query, k=top_k)

    converted = []
    for doc, l2_dist in raw_results:
        # Convert L2 distance → cosine similarity (works because embeddings are normalised)
        cosine_sim = float(1 - (l2_dist / 2))
        # Clamp to [0, 1] to guard against floating point edge cases
        cosine_sim = max(0.0, min(1.0, cosine_sim))
        converted.append((doc, cosine_sim))

    # Filter by threshold
    filtered = [
        (doc, score)
        for doc, score in converted
        if score >= similarity_threshold
    ]

    return filtered


def _file_size(path: Path) -> str:
    """Human-readable file size."""
    if not path.exists():
        return "not found"
    size = path.stat().st_size
    if size < 1024:
        return f"{size}B"
    elif size < 1024 ** 2:
        return f"{size // 1024}KB"
    else:
        return f"{size / 1024 ** 2:.1f}MB"
