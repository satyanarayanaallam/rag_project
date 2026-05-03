"""
verify_setup.py
───────────────
Run this after Phase 1 setup to confirm everything is working.

    python verify_setup.py

Checks:
  1. All required packages are importable
  2. Config loads correctly from .env
  3. LM Studio is reachable and returns a model list
  4. LM Studio responds to a real prompt (Gemma is loaded)
  5. Embedding model loads and produces vectors
  6. All project directories exist
"""

import sys
import time
from pathlib import Path

# ── Helpers ────────────────────────────────────────────────────────────────────

def ok(msg: str):
    print(f"  \033[32m✓\033[0m  {msg}")

def fail(msg: str):
    print(f"  \033[31m✗\033[0m  {msg}")

def info(msg: str):
    print(f"  \033[34m·\033[0m  {msg}")

def section(title: str):
    print(f"\n\033[1m{title}\033[0m")
    print("─" * 50)


# ── 1. Package imports ─────────────────────────────────────────────────────────

section("1 · Checking required packages")

required = [
    ("langchain", "langchain"),
    ("langgraph", "langgraph"),
    ("langchain_openai", "langchain-openai"),
    ("langchain_community", "langchain-community"),
    ("faiss", "faiss-cpu"),
    ("sentence_transformers", "sentence-transformers"),
    ("fastapi", "fastapi"),
    ("uvicorn", "uvicorn"),
    ("pydantic", "pydantic"),
    ("pydantic_settings", "pydantic-settings"),
    ("pypdf", "pypdf"),
    ("dotenv", "python-dotenv"),
    ("rich", "rich"),
    ("typer", "typer"),
]

missing = []
for module, pkg in required:
    try:
        __import__(module)
        ok(f"{pkg}")
    except ImportError:
        fail(f"{pkg}  ← run: pip install {pkg}")
        missing.append(pkg)

if missing:
    print(f"\n\033[31mMissing packages: {', '.join(missing)}\033[0m")
    print("Run:  pip install -r requirements.txt\n")
    sys.exit(1)


# ── 2. Config ─────────────────────────────────────────────────────────────────

section("2 · Loading config")

try:
    from config import settings
    ok(f"LM Studio URL:     {settings.lm_studio_base_url}")
    ok(f"Model name:        {settings.model_name}")
    ok(f"Embed model:       {settings.embed_model_name}")
    ok(f"Chunk size:        {settings.chunk_size} chars  |  overlap: {settings.chunk_overlap}")
    ok(f"Top-K:             {settings.top_k}  |  threshold: {settings.similarity_threshold}")
    settings.ensure_dirs()
    ok("All directories created")
except Exception as e:
    fail(f"Config failed: {e}")
    sys.exit(1)


# ── 3. LM Studio reachability ─────────────────────────────────────────────────

section("3 · Checking LM Studio connection")

import urllib.request
import json

models_url = settings.lm_studio_base_url.rstrip("/").replace("/v1", "") + "/v1/models"

try:
    req = urllib.request.Request(models_url)
    with urllib.request.urlopen(req, timeout=5) as resp:
        data = json.loads(resp.read().decode())
    models = [m["id"] for m in data.get("data", [])]
    ok(f"LM Studio is running at {settings.lm_studio_base_url}")
    if models:
        ok(f"Models available: {', '.join(models)}")
        if any(settings.model_name.lower() in m.lower() for m in models):
            ok(f"Target model '{settings.model_name}' is loaded")
        else:
            fail(f"Target model '{settings.model_name}' NOT found in loaded models")
            info(f"Available: {models}")
            info(f"Update MODEL_NAME in .env to match exactly one of the above")
    else:
        fail("No models loaded in LM Studio — open LM Studio and load a model first")
except Exception as e:
    fail(f"Cannot reach LM Studio: {e}")
    info("Make sure LM Studio is open, a model is loaded, and the server is started")
    info(f"Expected URL: {settings.lm_studio_base_url}")
    print("\n\033[33mSkipping LLM prompt test (LM Studio not reachable)\033[0m")
    # Don't exit — let embedding check still run
    models = []


# ── 4. LLM prompt test ────────────────────────────────────────────────────────

if models:
    section("4 · Testing LLM (sending a real prompt)")

    try:
        from langchain_openai import ChatOpenAI
        from langchain_core.messages import HumanMessage

        llm = ChatOpenAI(
            base_url=settings.lm_studio_base_url,
            api_key=settings.lm_studio_api_key,
            model=settings.model_name,
            temperature=0.0,
            max_tokens=64,
            timeout=settings.request_timeout,
        )

        start = time.time()
        response = llm.invoke([HumanMessage(content="Reply with exactly: SETUP OK")])
        elapsed = round((time.time() - start) * 1000)

        ok(f"LLM responded in {elapsed}ms")
        ok(f"Response: \"{response.content.strip()}\"")

    except Exception as e:
        fail(f"LLM call failed: {e}")
        info("If you see a connection error, check LM Studio server is started (not just the app)")
else:
    section("4 · Testing LLM")
    info("Skipped — LM Studio not reachable")


# ── 5. Embedding model ────────────────────────────────────────────────────────

section("5 · Loading embedding model")
info(f"Loading {settings.embed_model_name}  (downloads ~90MB on first run, cached after)")

try:
    from sentence_transformers import SentenceTransformer
    import numpy as np

    start = time.time()
    model = SentenceTransformer(settings.embed_model_name)
    elapsed = round((time.time() - start) * 1000)

    test_sentences = ["What is retrieval augmented generation?", "How does FAISS work?"]
    embeddings = model.encode(test_sentences)

    ok(f"Embedding model loaded in {elapsed}ms")
    ok(f"Vector dimensions: {embeddings.shape[1]}")
    ok(f"Test embeddings shape: {embeddings.shape}")

except Exception as e:
    fail(f"Embedding model failed: {e}")
    info("Run: pip install sentence-transformers")


# ── 6. Directory structure ────────────────────────────────────────────────────

section("6 · Verifying project structure")

expected_dirs = [
    "src/ingestion",
    "src/vectorstore",
    "src/graph",
    "api/routes",
    "data/raw",
    "vectorstore",
    "logs",
    "tests",
    "eval",
]

root = Path(__file__).parent
all_good = True
for d in expected_dirs:
    path = root / d
    if path.exists():
        ok(str(d))
    else:
        fail(f"{d}  ← missing, run: mkdir -p {d}")
        all_good = False

expected_files = [
    "requirements.txt",
    "config.py",
    ".env",
    ".gitignore",
]
for f in expected_files:
    path = root / f
    if path.exists():
        ok(str(f))
    else:
        fail(f"{f}  ← missing")
        all_good = False


# ── Summary ───────────────────────────────────────────────────────────────────

print("\n" + "═" * 50)
if all_good and models:
    print("\033[32m  Phase 1 complete — ready to build Phase 2\033[0m")
elif all_good:
    print("\033[33m  Structure OK — fix LM Studio connection before Phase 2\033[0m")
else:
    print("\033[31m  Fix the issues above before proceeding\033[0m")
print("═" * 50 + "\n")
