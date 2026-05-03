"""
rag_pipeline.py
───────────────
CLI entry point for running RAG queries directly from the terminal.
Great for testing before starting the full FastAPI server.

Usage:
    python rag_pipeline.py --query "What is RAG?"
    python rag_pipeline.py --query "How does FAISS work?" --no-sources
    python rag_pipeline.py   # prompts for a query interactively
"""

import sys
import time
from pathlib import Path

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich import box
from rich.markdown import Markdown

sys.path.insert(0, str(Path(__file__).parent))

app = typer.Typer(add_completion=False)
console = Console()


@app.command()
def query(
    query: str = typer.Option(
        None,
        "--query", "-q",
        help="Question to ask the RAG pipeline",
    ),
    show_sources: bool = typer.Option(
        True,
        "--sources/--no-sources",
        help="Show retrieved source chunks",
    ),
):
    """Ask a question and get an answer from the RAG pipeline."""

    # Interactive mode if no query provided
    if not query:
        console.print("\n[bold cyan]RAG Pipeline — Interactive Mode[/bold cyan]")
        console.print("Type your question below (Ctrl+C to exit)\n")
        query = typer.prompt("Question")

    # Check index exists
    from config import settings
    if not settings.faiss_index_path.exists():
        console.print("[red]Error:[/red] FAISS index not found.")
        console.print("Run these first:")
        console.print("  python ingest.py --input data/raw")
        console.print("  python build_index.py")
        raise typer.Exit(1)

    console.rule(f"[bold]Query[/bold]")
    console.print(f"\n[bold cyan]{query}[/bold cyan]\n")

    # ── Run pipeline ────────────────────────────────────────────────────────
    from src.graph.pipeline import run_pipeline

    start = time.time()
    result = run_pipeline(query)
    elapsed = round((time.time() - start) * 1000)

    # ── Print answer ────────────────────────────────────────────────────────
    console.rule("[bold green]Answer[/bold green]")
    console.print()
    console.print(Markdown(result["answer"]))
    console.print()

    if result.get("error") and not result["sources"]:
        console.print(f"[yellow]Note:[/yellow] {result['error']}")

    # ── Print sources ───────────────────────────────────────────────────────
    if show_sources and result["sources"]:
        console.rule("[bold]Sources[/bold]")
        table = Table(box=box.SIMPLE, show_header=True, header_style="bold cyan")
        table.add_column("#",        width=3)
        table.add_column("Source",   style="white")
        table.add_column("Page",     justify="right", width=6)
        table.add_column("Chunk",    justify="right", width=7)
        table.add_column("Score",    justify="right", width=7)
        table.add_column("Preview",  style="dim")

        for i, src in enumerate(result["sources"]):
            table.add_row(
                str(i + 1),
                src["source"],
                str(src["page"]),
                str(src["chunk_index"]),
                f"{src['score']:.3f}",
                src["preview"][:80] + "...",
            )
        console.print(table)

    console.print(f"\n[dim]Total time: {elapsed}ms[/dim]")
    console.print()


if __name__ == "__main__":
    app()
