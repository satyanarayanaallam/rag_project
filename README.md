# RAG Project — LangGraph + FAISS + LM Studio

A production-grade Retrieval-Augmented Generation (RAG) system built with **LangGraph**, **FAISS**, and **Gemma 3 4B** running locally via **LM Studio**. Exposed as a **FastAPI** REST API.

---

## Stack

| Component | Technology |
|---|---|
| LLM | Gemma 3 4B via LM Studio (local) |
| Graph framework | LangGraph |
| Embeddings | sentence-transformers/all-MiniLM-L6-v2 (local) |
| Vector store | FAISS (local, persisted to disk) |
| API | FastAPI + Uvicorn |
| Config | pydantic-settings + .env |

---

## Project structure

```
rag_project/
├── config.py               # All settings (loaded from .env)
├── verify_setup.py         # Phase 1 health check
├── ingest.py               # Phase 2: ingest documents into chunks
├── build_index.py          # Phase 3: embed chunks + build FAISS index
├── rag_pipeline.py         # Phase 4: run a query through the LangGraph pipeline
│
├── src/
│   ├── ingestion/          # Document loading, cleaning, chunking
│   ├── vectorstore/        # Embedding service + FAISS store
│   └── graph/              # LangGraph state, nodes, edges, pipeline
│
├── api/
│   ├── main.py             # FastAPI app entry point
│   └── routes/             # /query, /ingest, /health endpoints
│
├── data/raw/               # Drop your documents here (PDF, TXT, DOCX, MD)
├── vectorstore/            # FAISS index files (auto-generated)
├── logs/                   # Request and latency logs
├── tests/                  # Unit tests
└── eval/                   # RAGAS evaluation scripts + golden Q&A dataset
```

---

## Quickstart

### Prerequisites
- Python 3.11+
- [LM Studio](https://lmstudio.ai) installed and running with **Gemma 3 4B** loaded
- LM Studio server started (toggle in LM Studio → "Start Server")

### Setup

```bash
# 1. Clone / create project
cd rag_project

# 2. Create virtual environment
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Verify setup (Phase 1)
python verify_setup.py
```

### Build the RAG pipeline (Phases 2–4)

```bash
# Add documents to data/raw/  (PDF, TXT, DOCX, Markdown)
cp your_docs/* data/raw/

# Ingest documents into chunks
python ingest.py --input data/raw

# Build FAISS vector index
python build_index.py

# Run a query
python rag_pipeline.py --query "What is the main topic of these documents?"
```

### Start the API (Phase 5)

```bash
uvicorn api.main:app --reload --port 8000

# Test
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"query": "What is RAG?"}'

# Swagger docs
open http://localhost:8000/docs
```

---

## LangGraph pipeline

The RAG pipeline is a **StateGraph** with 3 nodes:

```
START → retrieve_node → grade_docs_node → generate_node → END
                              ↓
                    (no docs found) → END with error
```

- `retrieve_node` — embeds query, searches FAISS, filters by similarity threshold
- `grade_docs_node` — checks if retrieved docs are non-empty; routes to error if not
- `generate_node` — builds prompt with context, calls Gemma via LM Studio, returns answer + sources

---

## Configuration

All settings live in `.env` and are loaded via `config.py`:

| Variable | Default | Description |
|---|---|---|
| `LM_STUDIO_BASE_URL` | `http://localhost:1234/v1` | LM Studio server URL |
| `MODEL_NAME` | `gemma-3-4b` | Must match LM Studio model name exactly |
| `EMBED_MODEL_NAME` | `all-MiniLM-L6-v2` | Local embedding model |
| `CHUNK_SIZE` | `800` | Characters per chunk |
| `CHUNK_OVERLAP` | `100` | Overlap between chunks |
| `TOP_K` | `5` | Chunks retrieved per query |
| `SIMILARITY_THRESHOLD` | `0.65` | Minimum cosine score |

---

## Evaluation

```bash
# Run RAGAS evaluation against golden Q&A dataset
python eval/run_eval.py

# Key metrics tracked:
# - Faithfulness      (target ≥ 0.85)
# - Answer relevancy  (target ≥ 0.80)
# - Context precision (target ≥ 0.80)
```
