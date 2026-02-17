"""Application settings loaded from environment variables."""

from __future__ import annotations

from dataclasses import dataclass
import os


@dataclass(frozen=True)
class Settings:
    """Container for runtime configuration values."""

    openai_api_key: str
    pinecone_api_key: str
    pinecone_index_name: str
    pinecone_cloud: str = "aws"
    pinecone_region: str = "us-east-1"
    embedding_model: str = "text-embedding-3-small"
    llm_model: str = "gpt-4o-mini"
    chunk_size: int = 1000
    chunk_overlap: int = 200
    retrieval_k: int = 4
    min_similarity_score: float = 0.35

    @classmethod
    def from_env(cls) -> "Settings":
        """Build settings from the process environment.

        Raises:
            ValueError: If any required environment variable is missing.
        """
        return cls(
            openai_api_key=_get_required_env("OPENAI_API_KEY"),
            pinecone_api_key=_get_required_env("PINECONE_API_KEY"),
            pinecone_index_name=_get_required_env("PINECONE_INDEX_NAME"),
            pinecone_cloud=os.getenv("PINECONE_CLOUD", "aws"),
            pinecone_region=os.getenv("PINECONE_REGION", "us-east-1"),
            embedding_model=os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small"),
            llm_model=os.getenv("OPENAI_CHAT_MODEL", "gpt-4o-mini"),
            chunk_size=_get_int_env("CHUNK_SIZE", 1000),
            chunk_overlap=_get_int_env("CHUNK_OVERLAP", 200),
            retrieval_k=_get_int_env("RETRIEVAL_K", 4),
            min_similarity_score=_get_float_env("MIN_SIMILARITY_SCORE", 0.35),
        )


def _get_required_env(name: str) -> str:
    """Return a required environment variable or raise a clear error."""
    value = os.getenv(name)
    if not value:
        raise ValueError(f"Missing required environment variable: {name}")
    return value


def _get_int_env(name: str, default: int) -> int:
    """Parse an integer environment variable with a fallback default."""
    value = os.getenv(name)
    if value is None:
        return default
    try:
        return int(value)
    except ValueError as exc:
        raise ValueError(f"Environment variable {name} must be an integer.") from exc


def _get_float_env(name: str, default: float) -> float:
    """Parse a float environment variable with a fallback default."""
    value = os.getenv(name)
    if value is None:
        return default
    try:
        return float(value)
    except ValueError as exc:
        raise ValueError(f"Environment variable {name} must be a float.") from exc
