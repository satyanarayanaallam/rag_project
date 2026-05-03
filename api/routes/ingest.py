"""
api/routes/ingest.py
────────────────────
POST /ingest — upload a new document and re-index.

Accepts a file upload (PDF, TXT, DOCX, MD), saves it to data/raw/,
re-runs ingestion + index build, and reloads the FAISS store in memory.
"""

import shutil
import json
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, UploadFile, File

from api.models import IngestResponse
from api.dependencies import AppState, get_app_state
from config import settings

router = APIRouter()

ALLOWED_EXTENSIONS = {".pdf", ".txt", ".md", ".docx"}


@router.post(
    "/ingest",
    response_model=IngestResponse,
    summary="Upload and ingest a document",
    description="Upload a file (PDF, TXT, DOCX, MD). It will be ingested, embedded, and added to the knowledge base.",
)
async def ingest_endpoint(
    file: UploadFile = File(...),
    state: AppState = Depends(get_app_state),
) -> IngestResponse:

    # ── Validate file type ─────────────────────────────────────────────────
    suffix = Path(file.filename).suffix.lower()
    if suffix not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{suffix}'. Allowed: {ALLOWED_EXTENSIONS}"
        )

    # ── Save uploaded file to data/raw/ ────────────────────────────────────
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    dest_path = settings.data_dir / file.filename

    with open(dest_path, "wb") as f:
        shutil.copyfileobj(file.file, f)

    print(f"  [ingest] Saved {file.filename} to {dest_path}")

    # ── Re-run ingestion pipeline ──────────────────────────────────────────
    try:
        from src.ingestion.loader import load_documents
        from src.ingestion.cleaner import clean_documents
        from src.ingestion.chunker import chunk_documents, chunks_to_dicts, dicts_to_chunks

        # Load existing chunks (if any) + new doc chunks
        existing_chunks = []
        if settings.chunks_cache_path.exists():
            with open(settings.chunks_cache_path) as f:
                existing_chunks = dicts_to_chunks(json.load(f))

        # Load and process new file only
        new_docs  = load_documents(settings.data_dir / file.filename
                                   if (settings.data_dir / file.filename).is_file()
                                   else settings.data_dir)
        cleaned    = clean_documents(new_docs)
        new_chunks = chunk_documents(cleaned, settings.chunk_size, settings.chunk_overlap)

        if not new_chunks:
            raise HTTPException(
                status_code=400,
                detail=(
                    "No indexable content found in uploaded file. "
                    "Ensure the file contains enough readable text."
                ),
            )

        # Merge and save
        all_chunks = existing_chunks + new_chunks
        with open(settings.chunks_cache_path, "w", encoding="utf-8") as f:
            json.dump(chunks_to_dicts(all_chunks), f, ensure_ascii=False, indent=2)

        print(f"  [ingest] {len(new_chunks)} new chunks, {len(all_chunks)} total")

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Ingestion failed: {str(e)}")

    # ── Rebuild FAISS index ────────────────────────────────────────────────
    try:
        from src.vectorstore.faiss_store import build_faiss_index, save_faiss_index, load_faiss_index

        new_store = build_faiss_index(all_chunks, state.embeddings)
        save_faiss_index(new_store, settings.faiss_index_path, settings.faiss_pkl_path)

        # Hot-reload the in-memory store — no restart needed
        state.vector_store = new_store
        state.index_size   = new_store.index.ntotal
        state.ready        = True

        print(f"  [ingest] Index rebuilt: {state.index_size} vectors")

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Index build failed: {str(e)}")

    return IngestResponse(
        filename=file.filename,
        chunks_added=len(new_chunks),
        total_chunks=len(all_chunks),
        index_size=state.index_size,
        message=f"Successfully ingested '{file.filename}' and rebuilt index.",
    )
