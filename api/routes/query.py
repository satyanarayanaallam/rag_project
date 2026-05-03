"""
api/routes/query.py
───────────────────
POST /query — the main RAG endpoint.

Accepts a question, runs it through the LangGraph pipeline,
returns the answer with source citations and latency.
"""

import time
from fastapi import APIRouter, Depends, HTTPException

from api.models import QueryRequest, QueryResponse, SourceDoc
from api.dependencies import AppState, get_app_state
from config import settings

router = APIRouter()


@router.post(
    "/query",
    response_model=QueryResponse,
    summary="Ask a question",
    description="Run a question through the RAG pipeline. Returns an answer grounded in your documents with source citations.",
)
async def query_endpoint(
    request: QueryRequest,
    state: AppState = Depends(get_app_state),
) -> QueryResponse:

    if not state.ready:
        raise HTTPException(
            status_code=503,
            detail="RAG pipeline not ready. Index may still be loading."
        )

    start = time.time()

    # ── Run the LangGraph pipeline ─────────────────────────────────────────
    # We pass the loaded store + embeddings directly into the pipeline
    # so nodes don't reload them from disk on every request.
    from src.vectorstore.faiss_store import similarity_search
    from langchain_openai import ChatOpenAI
    from langchain_core.messages import HumanMessage, SystemMessage

    # Step 1: Retrieve
    retrieved = similarity_search(
        store=state.vector_store,
        query=request.query,
        top_k=request.top_k,
        similarity_threshold=request.similarity_threshold,
    )

    # Step 2: Grade
    if not retrieved:
        latency = round((time.time() - start) * 1000)
        return QueryResponse(
            query=request.query,
            answer=(
                f"I couldn't find relevant information to answer: '{request.query}'. "
                "Try rephrasing or adding more documents."
            ),
            sources=[],
            error="No relevant documents found",
            latency_ms=latency,
        )

    # Step 3: Generate
    context_parts = []
    sources = []

    for i, (doc, score) in enumerate(retrieved):
        source     = doc.metadata.get("source", "unknown")
        page       = doc.metadata.get("page", 0)
        chunk_idx  = doc.metadata.get("chunk_index", i)
        chunk_id   = doc.metadata.get("chunk_id", "")

        context_parts.append(
            f"[Source {i+1}: {source}, page {page}, chunk {chunk_idx}]\n"
            f"{doc.page_content}"
        )
        sources.append(SourceDoc(
            source=source,
            page=page,
            chunk_index=chunk_idx,
            chunk_id=chunk_id,
            score=round(score, 4),
            preview=doc.page_content[:150].strip(),
        ))

    context = "\n\n---\n\n".join(context_parts)

    system_prompt = """You are a helpful assistant that answers questions based strictly on the provided context.

Rules:
1. Answer ONLY using information from the provided context.
2. If the context does not contain enough information, say so clearly.
3. Cite which source(s) you used (e.g. "According to Source 1...").
4. Be concise and direct."""

    user_prompt = f"""Context:
{context}

Question: {request.query}

Answer based on the context above:"""

    llm = ChatOpenAI(
        base_url=settings.lm_studio_base_url,
        api_key=settings.lm_studio_api_key,
        model=settings.model_name,
        temperature=settings.temperature,
        max_tokens=settings.max_tokens,
        timeout=settings.request_timeout,
    )

    response = llm.invoke([
        SystemMessage(content=system_prompt),
        HumanMessage(content=user_prompt),
    ])

    latency = round((time.time() - start) * 1000)

    return QueryResponse(
        query=request.query,
        answer=response.content.strip(),
        sources=sources,
        error=None,
        latency_ms=latency,
    )
