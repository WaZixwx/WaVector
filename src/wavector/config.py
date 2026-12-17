"""Configuration management for wavector."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from wavector.errors import (
    DEFAULT_EMBED_MODEL,
    DEFAULT_EMBED_URL,
    EMBED_MODEL_ENV,
    EMBED_URL_ENV,
    embed_model_hint,
    embed_url_hint,
)

_DEFAULT_PACKAGE_ROOT = Path(__file__).resolve().parents[2]


def _default_data_dir() -> Path:
    env_dir = os.environ.get("WAVECTOR_DATA_DIR")
    if env_dir:
        return Path(env_dir).expanduser().resolve()
    return (_DEFAULT_PACKAGE_ROOT / "data").resolve()


@dataclass(slots=True)
class Config:
    """Runtime configuration for wavector."""

    data_dir: Path = field(default_factory=_default_data_dir)
    memory_db_path: Path | None = None
    code_index_db_path: Path | None = None
    ollama_base_url: str = field(
        default_factory=lambda: os.environ.get(
            EMBED_URL_ENV, DEFAULT_EMBED_URL
        ).strip().rstrip("/")
    )
    embedding_model: str = field(
        default_factory=lambda: os.environ.get(
            EMBED_MODEL_ENV, DEFAULT_EMBED_MODEL
        ).strip()
    )
    embed_batch_size: int = field(
        default_factory=lambda: max(
            1, int(os.environ.get("WAVECTOR_EMBED_BATCH_SIZE", "32"))
        )
    )
    max_embed_chars: int = field(
        default_factory=lambda: max(
            200, int(os.environ.get("WAVECTOR_MAX_EMBED_CHARS", "1800"))
        )
    )
    max_file_bytes: int = 512 * 1024
    request_timeout: float = 60.0
    # Optional local cross-encoder reranker (e.g. text-embeddings-inference).
    rerank_url: str | None = field(
        default_factory=lambda: os.environ.get("WAVECTOR_RERANK_URL") or None
    )
    rerank_top_n: int = field(
        default_factory=lambda: max(1, int(os.environ.get("WAVECTOR_RERANK_TOP_N", "30")))
    )
    chat_url: str | None = field(
        default_factory=lambda: os.environ.get("WAVECTOR_CHAT_URL") or None
    )
    chat_model: str = field(
        default_factory=lambda: os.environ.get("WAVECTOR_CHAT_MODEL", "qwen2.5:3b")
    )
    # Optional vision-language embedding model (e.g. Qwen3-VL-Embedding-2B).
    vl_url: str | None = field(
        default_factory=lambda: os.environ.get("WAVECTOR_VL_URL")
        or os.environ.get("WAVECTOR_OLLAMA_URL")
        or None
    )
    vl_embed_model: str | None = field(
        default_factory=lambda: os.environ.get("WAVECTOR_VL_EMBED_MODEL") or None
    )

    # Independent index daemon: polling is the source of truth (inotify can
    # drop events on atomic saves / WSL drvfs; polling self-heals).
    daemon_interval_sec: float = field(
        default_factory=lambda: max(
            1.0, float(os.environ.get("WAVECTOR_DAEMON_INTERVAL_SEC", "5"))
        )
    )
    daemon_hash_interval_sec: float = field(
        default_factory=lambda: max(
            5.0, float(os.environ.get("WAVECTOR_DAEMON_HASH_INTERVAL_SEC", "60"))
        )
    )
    daemon_governance_sec: float = field(
        default_factory=lambda: max(
            60.0, float(os.environ.get("WAVECTOR_DAEMON_GOVERNANCE_SEC", "86400"))
        )
    )
    cache_max_rows: int = field(
        default_factory=lambda: max(
            1000, int(os.environ.get("WAVECTOR_CACHE_MAX_ROWS", "100000"))
        )
    )
    cache_ttl_days: int = field(
        default_factory=lambda: max(
            1, int(os.environ.get("WAVECTOR_CACHE_TTL_DAYS", "30"))
        )
    )

    def __post_init__(self) -> None:
        self.data_dir = Path(self.data_dir).expanduser().resolve()
        if self.memory_db_path is None:
            env_mem = os.environ.get("WAVECTOR_MEMORY_DB")
            self.memory_db_path = (
                Path(env_mem).expanduser().resolve()
                if env_mem
                else self.data_dir / "memory.db"
            )
        else:
            self.memory_db_path = Path(self.memory_db_path).expanduser().resolve()

        if self.code_index_db_path is None:
            env_idx = os.environ.get("WAVECTOR_CODE_INDEX_DB")
            self.code_index_db_path = (
                Path(env_idx).expanduser().resolve()
                if env_idx
                else self.data_dir / "code_index.db"
            )
        else:
            self.code_index_db_path = (
                Path(self.code_index_db_path).expanduser().resolve()
            )

        self.ollama_base_url = self.ollama_base_url.rstrip("/")

    def ensure_data_dir(self) -> None:
        """Ensure parent directories for SQLite databases exist."""
        assert self.memory_db_path is not None
        assert self.code_index_db_path is not None
        self.memory_db_path.parent.mkdir(parents=True, exist_ok=True)
        self.code_index_db_path.parent.mkdir(parents=True, exist_ok=True)

    def embedding_issue(self) -> tuple[str, str] | None:
        """Return ``(error, hint)`` when the text embedding path cannot work.

        An empty setting is treated as "not configured" instead of being sent
        to the backend, so the caller gets a named, actionable error rather
        than an opaque transport failure.
        """
        if not self.embedding_model:
            return (f"{EMBED_MODEL_ENV} is not configured", embed_model_hint())
        if not self.ollama_base_url:
            return (f"{EMBED_URL_ENV} is not configured", embed_url_hint())
        return None
