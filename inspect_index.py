"""
inspect_index.py
────────────────
Inspect the built FAISS index — useful for debugging retrieval quality.

Usage:
    python inspect_index.py
    python inspect_index.py --query "your custom question"
    python inspect_index.py --query "your question" --top-k 10 --threshold 0.5
"""

import json
import sys
from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich import box

sys.path.insert(0, str(Path(__file__).parent))

from config import settings
from src.vectorstore.embedder import get_embedding_model
from src.vectorstore.faiss_store import load_faiss_index, similarity_search

app = typer.Typer(add_completion=False)
console = Console()


@app.command()
def inspect(
    query: str = typer.Option(
        "What is retrieval augmented generation?",
        "--query", "-q",
        help="Test query to run against the index",
    ),
    top_k: int = typer.Option(5, "--top-k", "-k", help="Number of results to show"),
    threshold: float = typer.Option(0.0, "--threshold", "-t", help="Minimum similarity score (0=show all)"),
):
    """Inspect the FAISS index and test retrieval quality."""

    console.rule("[bold]Index Inspector[/bold]")

    # ── Index stats ──────────────────────────────────────────────────────────
    console.print(f"\n[cyan]Index files[/cyan]")

    if not settings.faiss_index_path.exists():
        console.print("[red]Error:[/red] Index not found. Run: [bold]python build_index.py[/bold]")
        raise typer.Exit(1)

    faiss_size = settings.faiss_index_path.stat().st_size
    pkl_size = settings.faiss_pkl_path.stat().st_size if settings.faiss_pkl_path.exists() else 0

    console.print(f"  index.faiss  : {faiss_size // 1024}KB")
    console.print(f"  index.pkl    : {pkl_size // 1024}KB")

    # ── Chunk stats from JSON ────────────────────────────────────────────────
    if settings.chunks_cache_path.exists():
        with open(settings.chunks_cache_path) as f:
            chunk_data = json.load(f)

        console.print(f"\n[cyan]Chunk stats[/cyan]")
        console.print(f"  Total chunks : {len(chunk_data)}")

        from collections import defaultdict
        by_source = defaultdict(int)
        for c in chunk_data:
            by_source[c["metadata"].get("source", "?")] += 1

        table = Table(box=box.SIMPLE, show_header=True, header_style="bold")
        table.add_column("Source file")
        table.add_column("Chunks", justify="right")
        for src, count in sorted(by_source.items()):
            table.add_row(src, str(count))
        console.print(table)

    # ── Load index + run query ───────────────────────────────────────────────
    console.print(f"\n[cyan]Loading index...[/cyan]")
    embeddings = get_embedding_model(settings.embed_model_name)
    store = load_faiss_index(settings.faiss_index_path, embeddings)

    console.print(f"\n[cyan]Retrieval test[/cyan]")
    console.print(f"  Query     : \"{query}\"")
    console.print(f"  Top-K     : {top_k}")
    console.print(f"  Threshold : {threshold}")
    console.print()

    results = similarity_search(store, query, top_k=top_k, similarity_threshold=threshold)

    if not results:
        console.print("[yellow]No results above threshold.[/yellow]")
        console.print("Try lowering --threshold or check your index was built correctly.")
        raise typer.Exit(0)

    for i, (doc, score) in enumerate(results):
        meta = doc.metadata
        bar_len = int(score * 20)
        bar = "█" * bar_len + "░" * (20 - bar_len)

        console.print(Panel(
            f"[dim]source:[/dim]  {meta.get('source', '?')}  "
            f"[dim]page:[/dim] {meta.get('page', 0)}  "
            f"[dim]chunk:[/dim] {meta.get('chunk_index', '?')}/{meta.get('chunk_total', '?')}\n"
            f"[dim]score:[/dim]  [green]{score:.4f}[/green]  {bar}\n\n"
            f"{doc.page_content[:300].strip()}{'...' if len(doc.page_content) > 300 else ''}",
            title=f"Result {i+1}",
            border_style="dim",
        ))


if __name__ == "__main__":
    app()
