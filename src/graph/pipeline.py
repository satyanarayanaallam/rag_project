"""
src/graph/pipeline.py
─────────────────────
Compiles the LangGraph StateGraph and exposes a clean run() function.

The graph:
  START → retrieve_node → grade_docs_node → generate_node → END

Usage:
    from src.graph.pipeline import run_pipeline

    result = run_pipeline("What is RAG?")
    print(result["answer"])
    print(result["sources"])
"""

from typing import Any
from langgraph.graph import StateGraph, START, END

from src.graph.state import GraphState
from src.graph.nodes import retrieve_node, grade_docs_node, generate_node
from src.graph.edges import route_after_grade


def build_graph() -> Any:
    """
    Build and compile the RAG StateGraph.
    Called once at startup — the compiled graph is reused for every query.
    """
    graph = StateGraph(GraphState)

    # ── Register nodes ─────────────────────────────────────────────────────
    graph.add_node("retrieve",  retrieve_node)
    graph.add_node("grade",     grade_docs_node)
    graph.add_node("generate",  generate_node)

    # ── Define edges ───────────────────────────────────────────────────────
    graph.add_edge(START,       "retrieve")
    graph.add_edge("retrieve",  "grade")

    # Conditional edge: grade → generate (always, but generate checks has_docs)
    graph.add_conditional_edges(
        "grade",
        route_after_grade,
        {
            "generate": "generate",
        }
    )

    graph.add_edge("generate",  END)

    return graph.compile()


# ── Module-level compiled graph ────────────────────────────────────────────
# Compiled once when this module is first imported.
# All subsequent calls to run_pipeline() reuse this compiled graph.
_compiled_graph = None


def get_graph() -> Any:
    """Return the compiled graph, building it if not yet initialised."""
    global _compiled_graph
    if _compiled_graph is None:
        _compiled_graph = build_graph()
    return _compiled_graph


def run_pipeline(query: str) -> dict:
    """
    Run the full RAG pipeline for a given query.

    Returns a dict with:
        answer   : str   — the LLM-generated answer
        sources  : list  — list of source metadata dicts
        error    : str   — error message if retrieval failed, else None
        query    : str   — the original query (echoed back)
    """
    if not query or not query.strip():
        return {
            "query":   query,
            "answer":  "Please provide a non-empty question.",
            "sources": [],
            "error":   "Empty query",
        }

    graph = get_graph()

    # Initial state — only query is set; all other fields get filled by nodes
    initial_state: GraphState = {
        "query":          query.strip(),
        "retrieved_docs": [],
        "has_docs":       False,
        "answer":         "",
        "sources":        [],
        "error":          None,
    }

    print(f"\n[pipeline] Starting RAG pipeline")
    print(f"[pipeline] Query: '{query[:80]}'")

    final_state = graph.invoke(initial_state)

    print(f"[pipeline] Done — answer length: {len(final_state.get('answer', ''))} chars\n")

    return {
        "query":   final_state["query"],
        "answer":  final_state["answer"],
        "sources": final_state["sources"],
        "error":   final_state.get("error"),
    }
