"""
build_index.py
──────────────
CLI entry point for Phase 3: embed chunks and build the FAISS index.

Usage:
    python build_index.py

What it does:
    1. Loads chunks from vectorstore/chunks.json (produced by ingest.py)
    2. Loads the local embedding model (sentence-transformers/all-MiniLM-L6-v2)
    3. Embeds all chunks in batches
    4. Builds a FAISS index and saves it to vectorstore/

Run this AFTER ingest.py and BEFORE starting the API.
Re-run whenever you add new documents (ingest → build_index).
"""

import json
import sys
import time
from pathlib import Path

from rich.console import Console
from rich.table import Table
from rich import box

sys.path.insert(0, str(Path(__file__).parent))

from config import settings
from src.ingestion.chunker import dicts_to_chunks
from src.vectorstore.embedder import get_embedding_model
from src.vectorstore.faiss_store import build_faiss_index, save_faiss_index

console = Console()


def main():
    settings.ensure_dirs()
    start = time.time()

    console.rule("[bold]Phase 3 — Embedding + FAISS Index[/bold]")

    # ── Step 1: Load chunks from disk ───────────────────────────────────────
    console.print(f"\n[cyan]Step 1/3[/cyan]  Loading chunks from [bold]{settings.chunks_cache_path}[/bold]")

    if not settings.chunks_cache_path.exists():
        console.print(f"[red]Error:[/red] chunks.json not found.")
        console.print("Run ingestion first:  [bold]python ingest.py --input data/raw[/bold]")
        sys.exit(1)

    with open(settings.chunks_cache_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    chunks = dicts_to_chunks(data)
    console.print(f"  [green]✓[/green]  Loaded [bold]{len(chunks)}[/bold] chunks")

    # Quick stats
    sources = set(c.metadata.get("source", "?") for c in chunks)
    avg_chars = round(sum(len(c.page_content) for c in chunks) / len(chunks))
    console.print(f"  [dim]Sources: {', '.join(sorted(sources))}[/dim]")
    console.print(f"  [dim]Avg chunk size: {avg_chars} chars[/dim]")

    # ── Step 2: Load embedding model ────────────────────────────────────────
    console.print(f"\n[cyan]Step 2/3[/cyan]  Loading embedding model")
    embeddings = get_embedding_model(settings.embed_model_name)

    # Quick sanity check — embed one chunk to confirm model works
    test_vec = embeddings.embed_query("test")
    console.print(f"  [green]✓[/green]  Model ready — vector dimensions: [bold]{len(test_vec)}[/bold]")

    # ── Step 3: Build and save FAISS index ──────────────────────────────────
    console.print(f"\n[cyan]Step 3/3[/cyan]  Building FAISS index")

    store = build_faiss_index(chunks, embeddings)

    save_faiss_index(
        store,
        index_path=settings.faiss_index_path,
        pkl_path=settings.faiss_pkl_path,
    )

    elapsed = round(time.time() - start, 2)

    # ── Summary ─────────────────────────────────────────────────────────────
    console.print()
    console.rule("[bold green]Index build complete[/bold green]")

    table = Table(box=box.SIMPLE, show_header=False)
    table.add_column("Key", style="cyan")
    table.add_column("Value", style="white")

    table.add_row("Total vectors", str(store.index.ntotal))
    table.add_row("Vector dimensions", str(len(test_vec)))
    table.add_row("Embedding model", settings.embed_model_name)
    table.add_row("Index path", str(settings.faiss_index_path))
    table.add_row("Time taken", f"{elapsed}s")

    console.print(table)

    # ── Quick retrieval test ─────────────────────────────────────────────────
    console.print("\n[cyan]Running a quick retrieval test...[/cyan]")

    from src.vectorstore.faiss_store import similarity_search
    test_query = "What is retrieval augmented generation?"
    results = similarity_search(
        store,
        query=test_query,
        top_k=3,
        similarity_threshold=0.0,   # No threshold for this test
    )

    console.print(f"  Query: \"{test_query}\"")
    console.print(f"  Top {len(results)} results:\n")

    for i, (doc, score) in enumerate(results):
        source = doc.metadata.get("source", "?")
        preview = doc.page_content[:100].replace("\n", " ").strip()
        console.print(f"  [bold]{i+1}.[/bold] score=[green]{score:.3f}[/green]  source={source}")
        console.print(f"     {preview}...")
        console.print()

    console.print("[bold]Next step:[/bold]  python rag_pipeline.py --query 'your question'")
    console.print("         or:  uvicorn api.main:app --reload --port 8000")


if __name__ == "__main__":
    main()
