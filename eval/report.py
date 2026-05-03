"""
eval/report.py
──────────────
Compare evaluation runs over time.
Reads all saved JSON files from eval/results/ and prints a trend table.

Usage:
    python eval/report.py             # show all runs
    python eval/report.py --last 5    # show last 5 runs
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

RESULTS_DIR = Path(__file__).parent / "results"
TARGETS = {
    "faithfulness":      0.85,
    "answer_relevancy":  0.80,
    "context_precision": 0.80,
}


def _colour(score: float, target: float) -> str:
    if score <= 0:
        return "[dim]n/a[/dim]"
    if score >= target:
        return f"[green]{score:.3f}[/green]"
    elif score >= target * 0.85:
        return f"[yellow]{score:.3f}[/yellow]"
    else:
        return f"[red]{score:.3f}[/red]"


@app.command()
def report(
    last: int = typer.Option(0, "--last", "-n", help="Show only the last N runs (0 = all)"),
):
    """Show evaluation score trends across all saved runs."""

    console.rule("[bold]Evaluation Report[/bold]")

    if not RESULTS_DIR.exists() or not list(RESULTS_DIR.glob("eval_*.json")):
        console.print("\n[yellow]No evaluation results found.[/yellow]")
        console.print("Run first:  [bold]python eval/run_eval.py[/bold]")
        raise typer.Exit(0)

    # Load all result files sorted by timestamp
    result_files = sorted(RESULTS_DIR.glob("eval_*.json"))
    if last > 0:
        result_files = result_files[-last:]

    runs = []
    for path in result_files:
        with open(path) as f:
            runs.append(json.load(f))

    console.print(f"\n  Showing [bold]{len(runs)}[/bold] run(s)\n")

    # ── Trend table ─────────────────────────────────────────────────────────
    table = Table(box=box.SIMPLE, show_header=True, header_style="bold cyan")
    table.add_column("Run",           width=18)
    table.add_column("Questions",     justify="right", width=10)
    table.add_column("Avg latency",   justify="right", width=12)
    table.add_column("Faithfulness",  justify="right", width=14)
    table.add_column("Ans relevancy", justify="right", width=14)
    table.add_column("Ctx precision", justify="right", width=14)
    table.add_column("Overall",       width=10)

    for run in runs:
        ts      = run.get("timestamp", "unknown")
        scores  = run.get("scores", {})
        n_q     = run.get("num_questions", 0)
        avg_lat = run.get("avg_latency_ms", 0)

        faith = scores.get("faithfulness",      0.0)
        relev = scores.get("answer_relevancy",  0.0)
        prec  = scores.get("context_precision", 0.0)

        all_pass = (
            faith >= TARGETS["faithfulness"] and
            relev  >= TARGETS["answer_relevancy"] and
            prec   >= TARGETS["context_precision"]
        ) if scores else False

        overall = "[green]PASS[/green]" if all_pass else (
            "[yellow]PARTIAL[/yellow]" if scores else "[dim]no scores[/dim]"
        )

        table.add_row(
            ts,
            str(n_q),
            f"{avg_lat}ms",
            _colour(faith, TARGETS["faithfulness"]),
            _colour(relev,  TARGETS["answer_relevancy"]),
            _colour(prec,   TARGETS["context_precision"]),
            overall,
        )

    console.print(table)

    # ── Latest run detail ────────────────────────────────────────────────────
    latest = runs[-1]
    if latest.get("scores"):
        console.print()
        console.rule("Latest run — per-question answers")

        q_table = Table(box=box.SIMPLE, show_header=True, header_style="bold")
        q_table.add_column("#",        width=3)
        q_table.add_column("Question", width=45)
        q_table.add_column("Answer",   width=50)
        q_table.add_column("Ctx", justify="right", width=4)

        for i, row in enumerate(latest.get("rows", [])[:10]):
            q_table.add_row(
                str(i + 1),
                row["question"][:60] + "...",
                row["answer"][:60].replace("\n", " ") + "...",
                str(len(row.get("contexts", []))),
            )

        console.print(q_table)
        if len(latest.get("rows", [])) > 10:
            console.print(f"  [dim]... and {len(latest['rows']) - 10} more rows in the saved JSON[/dim]")

    console.print()


if __name__ == "__main__":
    app()
