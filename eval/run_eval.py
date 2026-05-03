"""
eval/run_eval.py
────────────────
RAGAS-based offline evaluation of the RAG pipeline.

Runs every question in eval/golden_qa.json through the pipeline,
collects answers + retrieved contexts, then scores with RAGAS metrics:

  - Faithfulness        : Are answer claims grounded in context? (target ≥ 0.85)
  - Answer Relevancy    : Does the answer address the question?  (target ≥ 0.80)
  - Context Precision   : Are retrieved chunks relevant?         (target ≥ 0.80)

Saves results to eval/results/eval_<timestamp>.json for trend tracking.

Usage:
    python eval/run_eval.py
    python eval/run_eval.py --questions 5        # quick run with first 5 questions
    python eval/run_eval.py --threshold 0.40     # custom similarity threshold
    python eval/run_eval.py --no-ragas           # skip RAGAS, just collect answers
"""

import json
import sys
import time
from datetime import datetime
from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table
from rich.progress import track
from rich import box

sys.path.insert(0, str(Path(__file__).parent.parent))

app = typer.Typer(add_completion=False)
console = Console()

RESULTS_DIR = Path(__file__).parent / "results"
GOLDEN_PATH = Path(__file__).parent / "golden_qa.json"

# Score targets — used to colour-code results
TARGETS = {
    "faithfulness":       0.85,
    "answer_relevancy":   0.80,
    "context_precision":  0.80,
}


def _colour(score: float, target: float) -> str:
    """Return a rich colour string based on score vs target."""
    if score >= target:
        return f"[green]{score:.3f}[/green]"
    elif score >= target * 0.85:
        return f"[yellow]{score:.3f}[/yellow]"
    else:
        return f"[red]{score:.3f}[/red]"


@app.command()
def evaluate(
    questions: int = typer.Option(
        0,
        "--questions", "-n",
        help="Number of questions to evaluate (0 = all)",
    ),
    threshold: float = typer.Option(
        0.40,
        "--threshold", "-t",
        help="Similarity threshold for retrieval",
    ),
    run_ragas: bool = typer.Option(
        True,
        "--ragas/--no-ragas",
        help="Run RAGAS scoring (requires OpenAI or local LLM judge)",
    ),
    save: bool = typer.Option(
        True,
        "--save/--no-save",
        help="Save results to eval/results/",
    ),
):
    """Evaluate the RAG pipeline against the golden Q&A dataset."""

    console.rule("[bold]Phase 6 — RAG Evaluation[/bold]")

    # ── Load golden dataset ─────────────────────────────────────────────────
    if not GOLDEN_PATH.exists():
        console.print(f"[red]Golden Q&A not found:[/red] {GOLDEN_PATH}")
        raise typer.Exit(1)

    with open(GOLDEN_PATH) as f:
        golden = json.load(f)

    if questions > 0:
        golden = golden[:questions]

    console.print(f"\n  Questions   : [bold]{len(golden)}[/bold]")
    console.print(f"  Threshold   : {threshold}")
    console.print(f"  RAGAS       : {'yes' if run_ragas else 'no (collecting answers only)'}")

    # ── Load pipeline components ────────────────────────────────────────────
    console.print("\n[cyan]Loading pipeline...[/cyan]")
    from config import settings
    from src.vectorstore.embedder import get_embedding_model
    from src.vectorstore.faiss_store import load_faiss_index, similarity_search

    if not settings.faiss_index_path.exists():
        console.print("[red]FAISS index not found.[/red] Run: python build_index.py")
        raise typer.Exit(1)

    embeddings   = get_embedding_model(settings.embed_model_name)
    vector_store = load_faiss_index(settings.faiss_index_path, embeddings)
    console.print(f"  [green]✓[/green]  Index loaded — {vector_store.index.ntotal} vectors")

    from langchain_openai import ChatOpenAI
    from langchain_core.messages import HumanMessage, SystemMessage

    llm = ChatOpenAI(
        base_url=settings.lm_studio_base_url,
        api_key=settings.lm_studio_api_key,
        model=settings.model_name,
        temperature=0.0,
        max_tokens=settings.max_tokens,
        timeout=settings.request_timeout,
    )
    console.print(f"  [green]✓[/green]  LLM ready — {settings.model_name}")

    # ── Run pipeline on every question ──────────────────────────────────────
    console.print(f"\n[cyan]Running {len(golden)} questions through the pipeline...[/cyan]\n")

    eval_rows = []
    total_latency = 0

    for item in track(golden, description="Evaluating..."):
        question     = item["question"]
        ground_truth = item["ground_truth"]

        start = time.time()

        # Retrieve
        retrieved = similarity_search(
            store=vector_store,
            query=question,
            top_k=settings.top_k,
            similarity_threshold=threshold,
        )

        contexts = [doc.page_content for doc, _ in retrieved]

        # Generate
        if retrieved:
            context_str = "\n\n---\n\n".join(
                f"[Source {i+1}]\n{doc.page_content}"
                for i, (doc, _) in enumerate(retrieved)
            )

            system_prompt = """You are a helpful assistant. Answer ONLY from the provided context.
If the context doesn't contain the answer, say so clearly. Be concise."""

            user_prompt = f"Context:\n{context_str}\n\nQuestion: {question}\n\nAnswer:"

            try:
                response = llm.invoke([
                    SystemMessage(content=system_prompt),
                    HumanMessage(content=user_prompt),
                ])
                answer = response.content.strip()
            except Exception as e:
                answer = f"[ERROR: {e}]"
        else:
            answer = "No relevant context found."

        latency_ms = round((time.time() - start) * 1000)
        total_latency += latency_ms

        eval_rows.append({
            "question":     question,
            "ground_truth": ground_truth,
            "answer":       answer,
            "contexts":     contexts,
            "latency_ms":   latency_ms,
        })

    avg_latency = round(total_latency / len(eval_rows))
    console.print(f"\n  [green]✓[/green]  All questions answered — avg latency: {avg_latency}ms")

    # ── RAGAS scoring ───────────────────────────────────────────────────────
    scores = {}

    if run_ragas:
        console.print("\n[cyan]Running RAGAS evaluation...[/cyan]")
        console.print("  (uses LLM as judge — may take a few minutes)\n")

        try:
            from datasets import Dataset
            from ragas import evaluate as ragas_evaluate
            from ragas.metrics import faithfulness, answer_relevancy, context_precision
            from ragas.llms import LangchainLLMWrapper
            from ragas.embeddings import LangchainEmbeddingsWrapper
            from langchain_openai import ChatOpenAI as RagasLLM

            ragas_data = {
                "question":     [r["question"]     for r in eval_rows],
                "answer":       [r["answer"]        for r in eval_rows],
                "contexts":     [r["contexts"]      for r in eval_rows],
                "ground_truth": [r["ground_truth"]  for r in eval_rows],
            }

            dataset = Dataset.from_dict(ragas_data)

            # Wrap LM Studio in RAGAS-compatible wrappers
            # RAGAS needs both an LLM judge and an embedding model
            judge_llm = LangchainLLMWrapper(RagasLLM(
                base_url=settings.lm_studio_base_url,
                api_key=settings.lm_studio_api_key,
                model=settings.model_name,
                temperature=0.0,
            ))

            judge_embeddings = LangchainEmbeddingsWrapper(embeddings)

            # Bind judge to each metric explicitly
            metrics = [faithfulness, answer_relevancy, context_precision]
            for metric in metrics:
                metric.llm = judge_llm
                if hasattr(metric, "embeddings"):
                    metric.embeddings = judge_embeddings

            result = ragas_evaluate(
                dataset=dataset,
                metrics=metrics,
                llm=judge_llm,
                embeddings=judge_embeddings,
            )

            scores = {
                "faithfulness":      float(result["faithfulness"]),
                "answer_relevancy":  float(result["answer_relevancy"]),
                "context_precision": float(result["context_precision"]),
            }

            console.print("  [green]✓[/green]  RAGAS scoring complete")

        except ImportError:
            console.print("  [yellow]RAGAS not installed.[/yellow] Run: pip install ragas datasets")
            run_ragas = False
        except Exception as e:
            console.print(f"  [yellow]RAGAS scoring failed:[/yellow] {e}")
            console.print("  Continuing without RAGAS scores...")
            run_ragas = False

    # ── Print results table ─────────────────────────────────────────────────
    console.print()
    console.rule("[bold green]Evaluation Results[/bold green]")

    # Per-question table
    q_table = Table(box=box.SIMPLE, show_header=True, header_style="bold cyan")
    q_table.add_column("#",           width=3)
    q_table.add_column("Question",    width=40)
    q_table.add_column("Answer preview", width=45)
    q_table.add_column("Ctx",         justify="right", width=4)
    q_table.add_column("ms",          justify="right", width=6)

    for i, row in enumerate(eval_rows):
        q_table.add_row(
            str(i + 1),
            row["question"][:60] + ("..." if len(row["question"]) > 60 else ""),
            row["answer"][:60].replace("\n", " ") + "...",
            str(len(row["contexts"])),
            str(row["latency_ms"]),
        )

    console.print(q_table)

    # RAGAS scores summary
    if scores:
        console.print()
        score_table = Table(box=box.SIMPLE, show_header=True, header_style="bold")
        score_table.add_column("Metric",   style="cyan", width=22)
        score_table.add_column("Score",    justify="right", width=10)
        score_table.add_column("Target",   justify="right", width=10)
        score_table.add_column("Status",   width=12)

        for metric, target in TARGETS.items():
            score  = scores.get(metric, 0.0)
            status = "[green]PASS[/green]" if score >= target else "[red]FAIL[/red]"
            score_table.add_row(
                metric.replace("_", " ").title(),
                _colour(score, target),
                f"{target:.2f}",
                status,
            )

        console.print(score_table)

        all_pass = all(scores.get(m, 0) >= t for m, t in TARGETS.items())
        if all_pass:
            console.print("\n[bold green]  ✓ All metrics pass — pipeline is production-ready![/bold green]")
        else:
            console.print("\n[yellow]  Some metrics below target — consider tuning chunk size or threshold.[/yellow]")

    console.print(f"\n  Questions evaluated : {len(eval_rows)}")
    console.print(f"  Avg latency         : {avg_latency}ms")
    console.print(f"  Total time          : {round(total_latency/1000, 1)}s")

    # ── Save results ────────────────────────────────────────────────────────
    if save:
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        timestamp   = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_path = RESULTS_DIR / f"eval_{timestamp}.json"

        output = {
            "timestamp":   timestamp,
            "num_questions": len(eval_rows),
            "avg_latency_ms": avg_latency,
            "scores":      scores,
            "rows":        eval_rows,
        }

        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(output, f, indent=2, ensure_ascii=False)

        console.print(f"\n  Results saved to: [bold]{output_path}[/bold]")

    console.print()


if __name__ == "__main__":
    app()