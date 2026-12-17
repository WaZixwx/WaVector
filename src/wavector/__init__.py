"""wavector: Universal local vector memory & multi-project semantic code index."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

from wavector.code_index import CodeIndex, hybrid_search
from wavector.config import Config
from wavector.embeddings import Embedder, OllamaEmbedder
from wavector.memory import MemoryStore, format_tail_context
from wavector.rerank import Reranker, build_reranker
from wavector.vl import VLEmbeddings


class VectorTool:
    """High-level unified facade combining MemoryStore and CodeIndex."""

    def __init__(
        self,
        config: Config | None = None,
        embedder: Embedder | None = None,
    ) -> None:
        self.config = config or Config()
        self.config.ensure_data_dir()
        self.embedder: Embedder = embedder or OllamaEmbedder(
            base_url=self.config.ollama_base_url,
            model=self.config.embedding_model,
            max_chars=self.config.max_embed_chars,
            timeout=self.config.request_timeout,
        )
        self.reranker: Reranker = build_reranker(
            self.config.rerank_url, self.config.request_timeout
        )
        self.vl: VLEmbeddings | None = None
        if self.config.vl_embed_model and self.config.vl_url:
            self.vl = VLEmbeddings(
                self.config.vl_url, self.config.vl_embed_model, self.config.request_timeout
            )
        assert self.config.memory_db_path is not None
        assert self.config.code_index_db_path is not None
        self.memory = MemoryStore(self.config.memory_db_path, self.embedder, self.vl)
        self.code_index = CodeIndex(
            self.config.code_index_db_path,
            self.embedder,
            batch_size=self.config.embed_batch_size,
            max_file_bytes=self.config.max_file_bytes,
        )

    def init_all(self) -> None:
        """Initialize both SQLite databases."""
        self.memory.init_db()
        self.code_index.init_db()

    async def aclose(self) -> None:
        """Release pooled embedder connections on long-running shutdown."""
        aclose = getattr(self.embedder, "aclose", None)
        if aclose is not None:
            await aclose()
        reranker_close = getattr(self.reranker, "aclose", None)
        if reranker_close is not None:
            await reranker_close()
        if self.vl is not None:
            await self.vl.aclose()

    async def embedder_status(self) -> dict[str, Any]:
        """Report whether the text embedding path is configured and reachable.

        The answer is what explains an empty store: a missing setting, an
        unreachable backend, or a model the backend does not serve. It never
        raises - a broken backend must not break the diagnostic itself.
        """
        probe = getattr(self.embedder, "health", None)
        if probe is None:
            return {
                "configured": True,
                "base_url": self.config.ollama_base_url,
                "model": self.config.embedding_model,
                "reachable": None,
                "model_present": None,
                "available_models": [],
                "detail": "custom embedder: the embedding backend cannot be probed",
                "hint": None,
            }
        try:
            status = await probe()
        except Exception as exc:  # a probe must never fail the caller
            return {
                "configured": True,
                "base_url": self.config.ollama_base_url,
                "model": self.config.embedding_model,
                "reachable": None,
                "model_present": None,
                "available_models": [],
                "detail": f"embedding health probe failed: {type(exc).__name__}: {exc}",
                "hint": None,
            }
        status.setdefault("configured", True)
        return status

    async def unified_search(
        self,
        query: str,
        scope: str = "both",
        project: Any = None,
        layer: Any = None,
        tags: Sequence[str] | None = None,
        metadata: Mapping[str, Any] | None = None,
        as_of: str | None = None,
        branch: Any = None,
        kind: Any = None,
        author: Any = None,
        include_resolved: bool = False,
        namespace: str | None = None,
        path_filter: str | None = None,
        language: str | None = None,
        top_k: int = 10,
        min_similarity: float = 0.25,
        auto_sync: bool = True,
        context_lines: int = 8,
        extra_synonyms: Mapping[str, Sequence[str]] | None = None,
    ) -> dict[str, Any]:
        """One entry point for memory / code / both.

        No filter is applied unless the caller supplies one. Every supplied
        filter is exact and composable (project and layer accept a value or a
        list of values).
        """
        scope = scope.strip().lower()
        if scope not in ("memory", "code", "both"):
            raise ValueError("scope must be 'memory', 'code', or 'both'")
        result: dict[str, Any] = {"scope": scope, "query": query}

        if scope in ("memory", "both"):
            result["memory"] = await self.memory.search(
                query=query,
                layer=layer,
                project=project,
                tags=tags,
                metadata=dict(metadata) if metadata else None,
                as_of=as_of,
                branch=branch,
                kind=kind,
                author=author,
                include_resolved=include_resolved,
                top_k=top_k,
                min_similarity=min_similarity,
                namespace=namespace,
            )

        if scope in ("code", "both"):
            projects: list[str] | None = None
            if project is not None:
                projects = [project] if isinstance(project, str) else [str(p) for p in project]
            hits: list[dict[str, Any]] = []
            targets = projects if projects else [None]
            for p in targets:
                hits.extend(
                    await self.search_code(
                        query=query,
                        project=p,
                        path_filter=path_filter,
                        language=language,
                        top_k=top_k,
                        auto_sync=auto_sync,
                        context_lines=context_lines,
                        extra_synonyms=extra_synonyms,
                    )
                )
            hits.sort(key=lambda h: h.get("score", 0.0), reverse=True)
            result["code"] = hits[:top_k]
        return result

    async def search_code(
        self,
        query: str,
        project: str | None = None,
        path_filter: str | None = None,
        language: str | None = None,
        top_k: int = 8,
        use_vector: bool = True,
        auto_sync: bool = True,
        context_lines: int = 8,
        extra_synonyms: Mapping[str, Sequence[str]] | None = None,
    ) -> list[dict[str, Any]]:
        """Execute hybrid BM25 + vector code search with live auto-sync and surrounding lines."""
        return await hybrid_search(
            self.code_index,
            query=query,
            project=project,
            top_k=top_k,
            path_filter=path_filter,
            language=language,
            use_vector=use_vector,
            auto_sync=auto_sync,
            context_lines=context_lines,
            extra_synonyms=extra_synonyms,
            reranker=self.reranker,
        )

    async def build_code_index(
        self,
        root: str | Path,
        project: str | None = None,
        incremental: bool = True,
    ) -> dict[str, Any]:
        """Build or incrementally update a project's semantic code index."""
        return await self.code_index.build_index(
            root=root, project=project, incremental=incremental
        )


__all__ = [
    "CodeIndex",
    "Config",
    "Embedder",
    "MemoryStore",
    "OllamaEmbedder",
    "VectorTool",
    "format_tail_context",
    "hybrid_search",
]
