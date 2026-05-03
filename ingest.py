"""
ingest.py
─────────
CLI entry point for the document ingestion pipeline.

Usage:
    python ingest.py                          # uses data/raw/ by default
    python ingest.py --input ./data/raw       # explicit input folder
    python ingest.py --input ./data/raw --verbose

What it does:
    1. Loads all PDF/TXT/DOCX/MD files from the input folder
    2. Cleans the raw text (whitespace, encoding, line breaks)
    3. Splits into overlapping chunks with metadata
    4. Saves chunks to vectorstore/chunks.json

Run this BEFORE build_index.py.
"""

import json
import sys
import time
from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table
from rich import box
from collections import defaultdict

# Make sure project root is on the path
sys.path.insert(0, str(Path(__file__).parent))

from config import settings
from src.ingestion.loader import load_documents
from src.ingestion.cleaner import clean_documents
from src.ingestion.chunker import chunk_documents, chunks_to_dicts

app = typer.Typer(add_completion=False)
console = Console()


@app.command()
def ingest(
    input_dir: Path = typer.Option(
        settings.data_dir,
        "--input", "-i",
        help="Folder containing documents to ingest",
    ),
    verbose: bool = typer.Option(
        False,
        "--verbose", "-v",
        help="Show per-chunk details",
    ),
):
    """
    Ingest documents from INPUT_DIR into chunks saved to vectorstore/chunks.json.
    """
    settings.ensure_dirs()
    start = time.time()

    console.rule("[bold]Phase 2 — Document Ingestion[/bold]")

    # ── Step 1: Load ────────────────────────────────────────────────────────
    console.print(f"\n[cyan]Step 1/3[/cyan]  Loading documents from [bold]{input_dir}[/bold]")

    if not input_dir.exists():
        console.print(f"[red]Error:[/red] Directory not found: {input_dir}")
        console.print("Create it and add some documents:\n  mkdir -p data/raw")
        raise typer.Exit(1)

    raw_docs = load_documents(input_dir)

    if not raw_docs:
        console.print("[red]No documents found.[/red]")
        console.print(f"Add PDF, TXT, DOCX, or Markdown files to: [bold]{input_dir}[/bold]")
        raise typer.Exit(1)

    console.print(f"  [green]✓[/green]  Loaded [bold]{len(raw_docs)}[/bold] page(s) from {input_dir}")

    # ── Step 2: Clean ───────────────────────────────────────────────────────
    console.print(f"\n[cyan]Step 2/3[/cyan]  Cleaning text")
    cleaned_docs = clean_documents(raw_docs)
    console.print(f"  [green]✓[/green]  [bold]{len(cleaned_docs)}[/bold] pages after cleaning")

    # ── Step 3: Chunk ───────────────────────────────────────────────────────
    console.print(f"\n[cyan]Step 3/3[/cyan]  Chunking  "
                  f"(size={settings.chunk_size}, overlap={settings.chunk_overlap})")

    chunks = chunk_documents(
        cleaned_docs,
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
    )

    if not chunks:
        console.print("[red]No chunks produced — check your documents.[/red]")
        raise typer.Exit(1)

    console.print(f"  [green]✓[/green]  Produced [bold]{len(chunks)}[/bold] chunks")

    # ── Save chunks to disk ─────────────────────────────────────────────────
    output_path = settings.chunks_cache_path
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(chunks_to_dicts(chunks), f, ensure_ascii=False, indent=2)

    elapsed = round(time.time() - start, 2)

    # ── Summary table ───────────────────────────────────────────────────────
    console.print()
    console.rule("[bold green]Ingestion complete[/bold green]")

    # Stats by source file
    by_source: dict = defaultdict(list)
    for chunk in chunks:
        by_source[chunk.metadata.get("source", "unknown")].append(chunk)

    table = Table(box=box.SIMPLE, show_header=True, header_style="bold cyan")
    table.add_column("File", style="white")
    table.add_column("Chunks", justify="right", style="green")
    table.add_column("Avg chars", justify="right", style="dim")
    table.add_column("Doc type", style="dim")

    for source, src_chunks in sorted(by_source.items()):
        avg_chars = round(sum(c.metadata["char_count"] for c in src_chunks) / len(src_chunks))
        doc_type = src_chunks[0].metadata.get("doc_type", "?")
        table.add_row(source, str(len(src_chunks)), str(avg_chars), doc_type)

    console.print(table)
    console.print(f"  Total chunks : [bold]{len(chunks)}[/bold]")
    console.print(f"  Saved to     : [bold]{output_path}[/bold]")
    console.print(f"  Time taken   : {elapsed}s")
    console.print()
    console.print("[bold]Next step:[/bold]  python build_index.py")

    # ── Verbose: show sample chunks ─────────────────────────────────────────
    if verbose:
        console.rule("Sample chunks (first 3)")
        for i, chunk in enumerate(chunks[:3]):
            console.print(f"\n[bold cyan]Chunk {i+1}[/bold cyan]")
            console.print(f"  source      : {chunk.metadata['source']}")
            console.print(f"  chunk_id    : {chunk.metadata['chunk_id']}")
            console.print(f"  chunk_index : {chunk.metadata['chunk_index']} / {chunk.metadata['chunk_total']}")
            console.print(f"  char_count  : {chunk.metadata['char_count']}")
            console.print(f"  preview     : {chunk.page_content[:120].strip()}...")


if __name__ == "__main__":
    app()
