"""Central configuration. All values come from environment variables / .env."""
from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")


def _bool(name: str, default: str) -> bool:
    return os.getenv(name, default).strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    # LLM
    anthropic_api_key: str = os.getenv("ANTHROPIC_API_KEY", "")
    llm_model: str = os.getenv("LLM_MODEL", "claude-sonnet-5-5")
    llm_max_tokens: int = int(os.getenv("LLM_MAX_TOKENS", "1024"))
    llm_temperature: float = float(os.getenv("LLM_TEMPERATURE", "0.2"))

    # Models
    embedding_model: str = os.getenv(
        "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
    )
    rerank_model: str = os.getenv(
        "RERANK_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2"
    )
    use_reranker: bool = _bool("USE_RERANKER", "true")

    # Chunking
    chunk_size: int = int(os.getenv("CHUNK_SIZE", "800"))
    chunk_overlap: int = int(os.getenv("CHUNK_OVERLAP", "150"))

    # Retrieval
    top_k: int = int(os.getenv("TOP_K", "5"))
    candidate_k: int = int(os.getenv("CANDIDATE_K", "20"))
    hybrid_alpha: float = float(os.getenv("HYBRID_ALPHA", "0.5"))  # 1.0 = dense only
    min_relevance_score: float = float(os.getenv("MIN_RELEVANCE_SCORE", "0.0"))
    rewrite_queries: bool = _bool("REWRITE_QUERIES", "true")

    # Memory
    memory_max_turns: int = int(os.getenv("MEMORY_MAX_TURNS", "6"))

    # Paths
    docs_dir: Path = BASE_DIR / os.getenv("DOCS_DIR", "docs")
    vector_db_dir: Path = BASE_DIR / os.getenv("VECTOR_DB_DIR", "storage/chroma")
    collection_name: str = os.getenv("COLLECTION_NAME", "knowledge_base")

    # Supported document types
    supported_extensions: tuple = (".txt", ".md", ".pdf", ".docx", ".csv")

    log_level: str = os.getenv("LOG_LEVEL", "INFO")

    def validate(self) -> None:
        if not self.anthropic_api_key or "your_anthropic" in self.anthropic_api_key:
            raise RuntimeError(
                "ANTHROPIC_API_KEY is not set. Edit the .env file and add your key."
            )
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("CHUNK_OVERLAP must be smaller than CHUNK_SIZE")


settings = Settings()

logging.basicConfig(
    level=getattr(logging, settings.log_level.upper(), logging.INFO),
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
