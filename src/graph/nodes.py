"""
src/graph/nodes.py
──────────────────
The three nodes of the RAG pipeline graph.

Each node:
  - Receives the full GraphState
  - Does exactly one job
  - Returns a dict of only the fields it changed

Node flow:
  retrieve_node → grade_docs_node → generate_node
"""

import time
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

from config import settings
from src.graph.state import GraphState


# ── Shared LLM instance ────────────────────────────────────────────────────
# Initialised once, reused for every generate call.
# Points to LM Studio's OpenAI-compatible local endpoint.
def _get_llm() -> ChatOpenAI:
    return ChatOpenAI(
        base_url=settings.lm_studio_base_url,
        api_key=settings.lm_studio_api_key,
        model=settings.model_name,
        temperature=settings.temperature,
        max_tokens=settings.max_tokens,
        timeout=settings.request_timeout,
    )


# ── Node 1: Retrieve ───────────────────────────────────────────────────────

def retrieve_node(state: GraphState) -> dict:
    """
    Search the FAISS index for chunks relevant to the query.

    Inputs from state  : query
    Outputs to state   : retrieved_docs, has_docs
    """
    from src.vectorstore.faiss_store import load_faiss_index, similarity_search
    from src.vectorstore.embedder import get_embedding_model

    query = state["query"]

    # Load index + embeddings (loaded from disk on first call)
    # In production these are cached at API startup — see api/main.py
    embeddings = get_embedding_model(settings.embed_model_name)
    store = load_faiss_index(settings.faiss_index_path, embeddings)

    results = similarity_search(
        store=store,
        query=query,
        top_k=settings.top_k,
        similarity_threshold=settings.similarity_threshold,
    )

    print(f"  [retrieve] query='{query[:60]}...' → {len(results)} chunks found")

    return {
        "retrieved_docs": results,
        "has_docs": len(results) > 0,
    }


# ── Node 2: Grade docs ─────────────────────────────────────────────────────

def grade_docs_node(state: GraphState) -> dict:
    """
    Validate that retrieval returned usable documents.
    Sets error message if nothing was found so generate_node can skip cleanly.

    Inputs from state  : retrieved_docs, has_docs, query
    Outputs to state   : has_docs, error (only if empty)
    """
    if not state.get("has_docs"):
        print(f"  [grade] No relevant documents found for: '{state['query'][:60]}'")
        return {
            "has_docs": False,
            "error": (
                "I couldn't find any relevant information in the knowledge base "
                f"to answer: '{state['query']}'. "
                "Try rephrasing your question or adding more documents."
            ),
        }

    docs = state["retrieved_docs"]
    scores = [score for _, score in docs]
    avg_score = round(sum(scores) / len(scores), 3)
    print(f"  [grade] {len(docs)} docs passed  |  avg score={avg_score}  |  top={scores[0]:.3f}")

    return {"has_docs": True, "error": None}


# ── Node 3: Generate ───────────────────────────────────────────────────────

def generate_node(state: GraphState) -> dict:
    """
    Build a prompt from retrieved context and call the LLM to generate an answer.

    Inputs from state  : query, retrieved_docs, has_docs, error
    Outputs to state   : answer, sources
    """
    # If grading failed, return the error as the answer — no LLM call needed
    if not state.get("has_docs"):
        return {
            "answer": state.get("error", "No relevant documents found."),
            "sources": [],
        }

    query = state["query"]
    retrieved_docs = state["retrieved_docs"]

    # ── Build context string ───────────────────────────────────────────────
    context_parts = []
    sources = []

    for i, (doc, score) in enumerate(retrieved_docs):
        source = doc.metadata.get("source", "unknown")
        page   = doc.metadata.get("page", 0)
        chunk  = doc.metadata.get("chunk_index", i)

        context_parts.append(
            f"[Source {i+1}: {source}, page {page}, chunk {chunk}]\n"
            f"{doc.page_content}"
        )

        sources.append({
            "source":      source,
            "page":        page,
            "chunk_index": chunk,
            "chunk_id":    doc.metadata.get("chunk_id", ""),
            "score":       round(score, 4),
            "preview":     doc.page_content[:150].strip(),
        })

    context = "\n\n---\n\n".join(context_parts)

    # ── System prompt ──────────────────────────────────────────────────────
    system_prompt = """You are a helpful assistant that answers questions based strictly on the provided context.

Rules you must follow:
1. Answer ONLY using information from the provided context.
2. If the context does not contain enough information to answer, say so clearly.
3. Always cite which source(s) you used (e.g. "According to Source 1...").
4. Be concise and direct. Avoid repeating the question back.
5. Do not make up information that is not in the context."""

    # ── User prompt ────────────────────────────────────────────────────────
    user_prompt = f"""Context:
{context}

Question: {query}

Answer based on the context above:"""

    # ── Call LLM ──────────────────────────────────────────────────────────
    llm = _get_llm()

    print(f"  [generate] Calling LM Studio ({settings.model_name})...")
    start = time.time()

    response = llm.invoke([
        SystemMessage(content=system_prompt),
        HumanMessage(content=user_prompt),
    ])

    elapsed = round((time.time() - start) * 1000)
    answer = response.content.strip()

    print(f"  [generate] Response in {elapsed}ms  |  {len(answer)} chars")

    return {
        "answer":  answer,
        "sources": sources,
    }
