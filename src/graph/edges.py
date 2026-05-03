"""
src/graph/edges.py
──────────────────
Conditional edge functions for the LangGraph pipeline.

An edge function receives the current GraphState and returns
a string that tells LangGraph which node to go to next.

Graph structure:
  START
    │
    ▼
  retrieve_node
    │
    ▼
  grade_docs_node ──── (no docs) ──→ generate_node → END
    │                                     ↑
    └──── (docs found) ─────────────────→ ┘
"""

from src.graph.state import GraphState


def route_after_grade(state: GraphState) -> str:
    """
    Decide what happens after grade_docs_node.

    - If docs were found  → go to generate_node (normal path)
    - If no docs found    → go to generate_node anyway
                            (it will return the error message without calling LLM)

    Both paths lead to generate_node. The difference is that generate_node
    checks has_docs and skips the LLM call when False — saving latency.
    """
    if state.get("has_docs"):
        print("  [route] docs found → generate")
        return "generate"
    else:
        print("  [route] no docs → generate (will return error)")
        return "generate"
