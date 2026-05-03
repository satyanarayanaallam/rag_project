"""
eval/latency_tracker.py
───────────────────────
Analyse request latency logs produced by the FastAPI middleware.
Reads logs/requests.jsonl and prints a summary with p50/p95/p99 stats.

Usage:
    python eval/latency_tracker.py
    python eval/latency_tracker.py --path logs/requests.jsonl
"""

import json
import sys
from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table
from rich import box

sys.path.insert(0, str(Path(__file__).parent.parent))

app     = typer.Typer(add_completion=False)
console = Console()


def _percentile(data: list, p: float) -> float:
    if not data:
        return 0.0
    sorted_data = sorted(data)
    idx = int(len(sorted_data) * p / 100)
    return sorted_data[min(idx, len(sorted_data) - 1)]


@app.command()
def analyse(
    path: Path = typer.Option(
        Path("logs/requests.jsonl"),
        "--path", "-p",
        help="Path to the requests log file",
    ),
):
    """Analyse API request latency from logs/requests.jsonl."""

    console.rule("[bold]Latency Analysis[/bold]")

    if not path.exists():
        console.print(f"\n[yellow]No log file found at {path}[/yellow]")
        console.print("Start the API and make some requests first:")
        console.print("  uvicorn api.main:app --reload --port 8000")
        raise typer.Exit(0)

    # Load log entries
    entries = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    entries.append(json.loads(line))
                except json.JSONDecodeError:
                    pass

    if not entries:
        console.print("[yellow]Log file is empty.[/yellow]")
        raise typer.Exit(0)

    console.print(f"\n  Total requests: [bold]{len(entries)}[/bold]\n")

    # Group by path
    by_path: dict = {}
    for e in entries:
        p = e.get("path", "unknown")
        by_path.setdefault(p, []).append(e)

    # ── Summary table ────────────────────────────────────────────────────────
    table = Table(box=box.SIMPLE, show_header=True, header_style="bold cyan")
    table.add_column("Endpoint",  width=16)
    table.add_column("Requests",  justify="right", width=10)
    table.add_column("p50 (ms)",  justify="right", width=10)
    table.add_column("p95 (ms)",  justify="right", width=10)
    table.add_column("p99 (ms)",  justify="right", width=10)
    table.add_column("Errors",    justify="right", width=8)

    all_latencies = [e["latency_ms"] for e in entries if "latency_ms" in e]

    for endpoint, reqs in sorted(by_path.items()):
        latencies = [r["latency_ms"] for r in reqs if "latency_ms" in r]
        errors    = sum(1 for r in reqs if r.get("status", 200) >= 400)

        p50 = _percentile(latencies, 50)
        p95 = _percentile(latencies, 95)
        p99 = _percentile(latencies, 99)

        p95_col = (
            f"[green]{p95:.0f}[/green]" if p95 < 3000
            else f"[yellow]{p95:.0f}[/yellow]" if p95 < 6000
            else f"[red]{p95:.0f}[/red]"
        )

        table.add_row(
            endpoint,
            str(len(reqs)),
            f"{p50:.0f}",
            p95_col,
            f"{p99:.0f}",
            str(errors) if errors else "[dim]0[/dim]",
        )

    console.print(table)

    # Overall stats
    if all_latencies:
        console.print(f"  Overall p95: {_percentile(all_latencies, 95):.0f}ms")
        console.print(f"  Overall p99: {_percentile(all_latencies, 99):.0f}ms")
        console.print(f"  Max:         {max(all_latencies)}ms")

    console.print()


if __name__ == "__main__":
    app()
