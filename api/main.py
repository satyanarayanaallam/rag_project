"""
api/main.py
───────────
FastAPI application entry point.

Startup sequence (lifespan):
  1. Load embedding model into memory
  2. Load FAISS index into memory
  3. Mark app_state.ready = True
  4. Begin serving requests

All requests then use the in-memory store — no disk reads per query.

Run with:
    uvicorn api.main:app --reload --port 8000

Swagger UI:  http://localhost:8000/docs
ReDoc:       http://localhost:8000/redoc
"""

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from api.dependencies import app_state
from api.middleware import RequestLoggingMiddleware
from api.routes import query, ingest, health
from config import settings


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Runs on startup (before first request) and shutdown.
    Loads the embedding model and FAISS index into memory once.
    """
    # ── STARTUP ────────────────────────────────────────────────────────────
    print("\n" + "═" * 50)
    print("  RAG API — Starting up")
    print("═" * 50)

    settings.ensure_dirs()

    # Load embedding model
    print("\n  Loading embedding model...")
    from src.vectorstore.embedder import get_embedding_model
    app_state.embeddings = get_embedding_model(settings.embed_model_name)
    print("  ✓ Embedding model ready")

    # Load FAISS index
    print("\n  Loading FAISS index...")
    if not settings.faiss_index_path.exists():
        print("  ✗ FAISS index not found!")
        print("  Run these first:")
        print("    python ingest.py --input data/raw")
        print("    python build_index.py")
        print("\n  API will start but /query will return 503 until index is built.\n")
        app_state.ready = False
    else:
        from src.vectorstore.faiss_store import load_faiss_index
        app_state.vector_store = load_faiss_index(
            settings.faiss_index_path,
            app_state.embeddings,
        )
        app_state.index_size = app_state.vector_store.index.ntotal
        app_state.ready = True
        print(f"  ✓ FAISS index loaded — {app_state.index_size} vectors")

    print(f"\n  Model:    {settings.model_name}")
    print(f"  LM Studio: {settings.lm_studio_base_url}")
    print(f"  Docs:     http://localhost:{settings.api_port}/docs")
    print("\n" + "═" * 50 + "\n")

    yield  # App is now running and serving requests

    # ── SHUTDOWN ───────────────────────────────────────────────────────────
    print("\n  RAG API shutting down. Goodbye.\n")


# ── Create FastAPI app ─────────────────────────────────────────────────────
app = FastAPI(
    title="RAG API",
    description=(
        "A production-grade Retrieval-Augmented Generation API "
        "powered by LangGraph, FAISS, and Gemma 3 4B via LM Studio."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

# ── Middleware ─────────────────────────────────────────────────────────────
app.add_middleware(RequestLoggingMiddleware)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://localhost:8080", "http://127.0.0.1"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Routes ─────────────────────────────────────────────────────────────────
app.include_router(query.router,  tags=["RAG"])
app.include_router(ingest.router, tags=["Ingestion"])
app.include_router(health.router, tags=["System"])


@app.get("/", include_in_schema=False)
async def root():
    return {
        "message": "RAG API is running",
        "docs":    "/docs",
        "health":  "/health",
    }
