"""Core dataclasses used across the RAG pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class IngestionResult:
    """Summary of a document ingestion operation."""

    total_files: int
    total_chunks: int
    namespace: str


@dataclass
class AnswerResult:
    """Structured answer payload returned to the UI."""

    answer: str
    source: str
    citations: list[str] = field(default_factory=list)
    debug: dict[str, Any] = field(default_factory=dict)

    
    # Beginner notes:
    # - `from __future__ import annotations` delays type-hint evaluation, so you can
    #   use modern type syntax without runtime issues.
    # - `@dataclass` (from `dataclasses`) auto-generates methods like `__init__`,
    #   making data-holder classes shorter and cleaner.
    # - `field(default_factory=...)` creates a new list/dict per instance (avoids
    #   shared mutable defaults).
    # - `Any` (from `typing`) means "this value can be any type" when strict typing
    #   is not required.
