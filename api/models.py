"""
api/models.py
─────────────
Pydantic models for all API request and response bodies.
These define exactly what goes in and out of every endpoint.
"""

from typing import List, Optional
from pydantic import BaseModel, Field


# ── /query ─────────────────────────────────────────────────────────────────

class QueryRequest(BaseModel):
    query: str = Field(
        ...,
        min_length=1,
        max_length=1000,
        description="The question to ask the RAG pipeline",
        examples=["What is retrieval augmented generation?"]
    )
    top_k: int = Field(
        default=5,
        ge=1,
        le=20,
        description="Number of chunks to retrieve (overrides config default)"
    )
    similarity_threshold: float = Field(
        default=0.40,
        ge=0.0,
        le=1.0,
        description="Minimum similarity score for retrieved chunks"
    )


class SourceDoc(BaseModel):
    source:      str
    page:        int
    chunk_index: int
    chunk_id:    str
    score:       float
    preview:     str


class QueryResponse(BaseModel):
    query:      str
    answer:     str
    sources:    List[SourceDoc]
    error:      Optional[str]
    latency_ms: int


# ── /ingest ────────────────────────────────────────────────────────────────

class IngestResponse(BaseModel):
    filename:     str
    chunks_added: int
    total_chunks: int
    index_size:   int
    message:      str


# ── /health ────────────────────────────────────────────────────────────────

class HealthResponse(BaseModel):
    status:        str           # "ok" | "degraded" | "error"
    model:         str
    lm_studio_url: str
    lm_studio_up:  bool
    index_loaded:  bool
    index_size:    int
    uptime_seconds: float
