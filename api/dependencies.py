"""
api/dependencies.py
───────────────────
Shared application state — loaded ONCE at startup, reused for every request.

This solves the Phase 4 problem where nodes.py reloaded the embedding model
and FAISS index on every single query call. Here we load them once when the
FastAPI app starts, hold them in memory, and inject them via dependency injection.

Components held in memory:
  - HuggingFace embedding model (~90MB)
  - FAISS vector store (index.faiss + docstore)
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Optional

from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings


@dataclass
class AppState:
    """Holds all expensive-to-load resources for the lifetime of the API process."""
    embeddings:   Optional[HuggingFaceEmbeddings] = field(default=None)
    vector_store: Optional[FAISS]                 = field(default=None)
    index_size:   int                             = 0
    ready:        bool                            = False


# Module-level singleton — imported by routes and main.py
app_state = AppState()


def get_app_state() -> AppState:
    """FastAPI dependency — returns the shared app state."""
    return app_state
