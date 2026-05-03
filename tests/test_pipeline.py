"""
tests/test_pipeline.py
──────────────────────
Unit and integration tests for Phase 4: LangGraph RAG pipeline.

Note: generate_node tests require LM Studio to be running.
      Retrieval tests work fully offline.

Run all:          python -m pytest tests/test_pipeline.py -v
Run offline only: python -m pytest tests/test_pipeline.py -v -m "not llm"
"""

import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from langchain_core.documents import Document
from src.graph.state import GraphState
from src.graph.edges import route_after_grade


# ── State tests ────────────────────────────────────────────────────────────

def test_graph_state_structure():
    """GraphState TypedDict should accept all expected fields."""
    state: GraphState = {
        "query":          "What is RAG?",
        "retrieved_docs": [],
        "has_docs":       False,
        "answer":         "",
        "sources":        [],
        "error":          None,
    }
    assert state["query"] == "What is RAG?"
    assert state["has_docs"] is False
    assert state["error"] is None


# ── Edge/routing tests ─────────────────────────────────────────────────────

def test_route_with_docs_goes_to_generate():
    state: GraphState = {
        "query": "test", "retrieved_docs": [("doc", 0.9)],
        "has_docs": True, "answer": "", "sources": [], "error": None,
    }
    assert route_after_grade(state) == "generate"


def test_route_without_docs_goes_to_generate():
    state: GraphState = {
        "query": "test", "retrieved_docs": [],
        "has_docs": False, "answer": "", "sources": [], "error": "No docs",
    }
    # Both paths go to generate — generate_node handles the error internally
    assert route_after_grade(state) == "generate"


# ── Grade node tests ───────────────────────────────────────────────────────

def test_grade_node_passes_when_docs_found():
    from src.graph.nodes import grade_docs_node
    doc = Document(page_content="RAG is great", metadata={"source": "test.txt"})
    state: GraphState = {
        "query": "What is RAG?",
        "retrieved_docs": [(doc, 0.85)],
        "has_docs": True,
        "answer": "", "sources": [], "error": None,
    }
    result = grade_docs_node(state)
    assert result["has_docs"] is True
    assert result["error"] is None


def test_grade_node_fails_when_no_docs():
    from src.graph.nodes import grade_docs_node
    state: GraphState = {
        "query": "What is obscure topic xyz?",
        "retrieved_docs": [],
        "has_docs": False,
        "answer": "", "sources": [], "error": None,
    }
    result = grade_docs_node(state)
    assert result["has_docs"] is False
    assert result["error"] is not None
    assert len(result["error"]) > 0


# ── Generate node tests (mocked LLM — no LM Studio needed) ────────────────

def test_generate_node_returns_error_when_no_docs():
    from src.graph.nodes import generate_node
    state: GraphState = {
        "query": "What is RAG?",
        "retrieved_docs": [],
        "has_docs": False,
        "answer": "",
        "sources": [],
        "error": "No relevant documents found.",
    }
    result = generate_node(state)
    assert result["answer"] == "No relevant documents found."
    assert result["sources"] == []


def test_generate_node_calls_llm_with_context():
    """Mock the LLM to test generate_node logic without LM Studio."""
    from src.graph.nodes import generate_node

    doc = Document(
        page_content="RAG combines retrieval with language generation.",
        metadata={"source": "test.txt", "page": 0, "chunk_index": 0, "chunk_id": "abc"}
    )

    state: GraphState = {
        "query":          "What is RAG?",
        "retrieved_docs": [(doc, 0.92)],
        "has_docs":       True,
        "answer":         "",
        "sources":        [],
        "error":          None,
    }

    mock_response = MagicMock()
    mock_response.content = "RAG stands for Retrieval Augmented Generation."

    with patch("src.graph.nodes._get_llm") as mock_llm_factory:
        mock_llm = MagicMock()
        mock_llm.invoke.return_value = mock_response
        mock_llm_factory.return_value = mock_llm

        result = generate_node(state)

    assert result["answer"] == "RAG stands for Retrieval Augmented Generation."
    assert len(result["sources"]) == 1
    assert result["sources"][0]["source"] == "test.txt"
    assert result["sources"][0]["score"] == 0.92


# ── Full pipeline test (mocked — no LM Studio or FAISS needed) ────────────

def test_pipeline_returns_required_fields():
    """Test run_pipeline returns correct structure with mocked internals."""
    from src.graph.pipeline import run_pipeline

    mock_doc = Document(
        page_content="RAG is a technique that combines retrieval with generation.",
        metadata={"source": "test.txt", "page": 0, "chunk_index": 0,
                  "chunk_id": "abc", "char_count": 60, "ingested_at": "2024-01-01"}
    )

    mock_response = MagicMock()
    mock_response.content = "RAG combines retrieval and generation."

    with patch("src.vectorstore.embedder.get_embedding_model") as mock_embed, \
         patch("src.vectorstore.faiss_store.load_faiss_index") as mock_load, \
         patch("src.vectorstore.faiss_store.similarity_search", return_value=[(mock_doc, 0.88)]), \
         patch("src.graph.nodes._get_llm") as mock_llm_factory:

        mock_embed.return_value = MagicMock()
        mock_load.return_value = MagicMock()

        mock_llm = MagicMock()
        mock_llm.invoke.return_value = mock_response
        mock_llm_factory.return_value = mock_llm

        result = run_pipeline("What is RAG?")

    assert "query"   in result
    assert "answer"  in result
    assert "sources" in result
    assert "error"   in result
    assert result["query"] == "What is RAG?"
    assert result["answer"] == "RAG combines retrieval and generation."
    assert len(result["sources"]) == 1


def test_pipeline_handles_empty_query():
    from src.graph.pipeline import run_pipeline
    result = run_pipeline("")
    assert result["error"] is not None
    assert "empty" in result["error"].lower()


# ── Graph structure test ───────────────────────────────────────────────────

def test_graph_compiles_without_error():
    from src.graph.pipeline import build_graph
    graph = build_graph()
    assert graph is not None


if __name__ == "__main__":
    print("Running smoke tests...")
    test_graph_state_structure()
    test_route_with_docs_goes_to_generate()
    test_grade_node_passes_when_docs_found()
    test_grade_node_fails_when_no_docs()
    test_generate_node_returns_error_when_no_docs()
    test_graph_compiles_without_error()
    print("All smoke tests passed.")