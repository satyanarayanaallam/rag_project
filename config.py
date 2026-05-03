from pydantic_settings import BaseSettings
from pydantic import Field
from pathlib import Path

# Project root — everything resolves relative to this
ROOT_DIR = Path(__file__).parent


class Settings(BaseSettings):
    # ── LM Studio ──────────────────────────────────────────────────────────
    # LM Studio exposes an OpenAI-compatible API on localhost.
    # Make sure LM Studio is running and the model is loaded before starting.
    lm_studio_base_url: str = Field(
        default="http://localhost:1234/v1",
        description="LM Studio OpenAI-compatible endpoint"
    )
    lm_studio_api_key: str = Field(
        default="lm-studio",
        description="LM Studio accepts any non-empty string as the API key"
    )
    model_name: str = Field(
        default="gemma-3-4b",
        description="Exact model name as shown in LM Studio"
    )
    temperature: float = Field(default=0.0, description="0 = deterministic answers")
    max_tokens: int = Field(default=1024, description="Max tokens in LLM response")
    request_timeout: int = Field(default=120, description="LLM request timeout in seconds")

    # ── Embedding model ────────────────────────────────────────────────────
    # Runs fully locally via sentence-transformers. No API key needed.
    embed_model_name: str = Field(
        default="sentence-transformers/all-MiniLM-L6-v2",
        description="Local sentence-transformers model for embeddings"
    )
    embed_batch_size: int = Field(default=32, description="Chunks embedded per batch")

    # ── Chunking ───────────────────────────────────────────────────────────
    chunk_size: int = Field(
        default=800,
        description="Max characters per chunk. 800 fits well in Gemma's context."
    )
    chunk_overlap: int = Field(
        default=100,
        description="Overlap between consecutive chunks to preserve context"
    )

    # ── Retrieval ──────────────────────────────────────────────────────────
    top_k: int = Field(default=5, description="Number of chunks retrieved per query")
    similarity_threshold: float = Field(
        default=0.65,
        description="Minimum cosine similarity score. Chunks below this are dropped."
    )

    # ── Paths ──────────────────────────────────────────────────────────────
    data_dir: Path = Field(default=ROOT_DIR / "data" / "raw")
    vectorstore_dir: Path = Field(default=ROOT_DIR / "vectorstore")
    logs_dir: Path = Field(default=ROOT_DIR / "logs")
    chunks_cache_path: Path = Field(default=ROOT_DIR / "vectorstore" / "chunks.json")
    faiss_index_path: Path = Field(default=ROOT_DIR / "vectorstore" / "index.faiss")
    faiss_pkl_path: Path = Field(default=ROOT_DIR / "vectorstore" / "index.pkl")

    # ── API ────────────────────────────────────────────────────────────────
    api_host: str = Field(default="0.0.0.0")
    api_port: int = Field(default=8000)
    api_reload: bool = Field(default=True, description="Hot-reload for development")

    model_config = {
        "env_file": ".env",
        "env_file_encoding": "utf-8",
        "extra": "ignore",
    }

    def ensure_dirs(self):
        """Create all required directories if they don't exist."""
        for path in [self.data_dir, self.vectorstore_dir, self.logs_dir]:
            path.mkdir(parents=True, exist_ok=True)


# Single shared instance — import this everywhere
settings = Settings()


if __name__ == "__main__":
    # Quick sanity check: python config.py
    from rich.console import Console
    from rich.table import Table

    console = Console()
    table = Table(title="RAG Project Settings", show_header=True)
    table.add_column("Setting", style="cyan")
    table.add_column("Value", style="green")

    for key, value in settings.model_dump().items():
        table.add_row(key, str(value))

    console.print(table)