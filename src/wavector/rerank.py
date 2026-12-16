"""Optional cross-encoder reranking for the fused retrieval results.

Ollama does not serve rerankers, so this module talks to a separate local
endpoint (text-embeddings-inference, Infinity, a small FastAPI wrapper, ...).
If no endpoint is configured, or the endpoint fails, retrieval falls back to
the RRF order — reranking is strictly an enhancement, never a hard dependency.
"""

from __future__ import annotations

import logging
from typing import Protocol, Sequence, runtime_checkable

import httpx

logger = logging.getLogger(__name__)


@runtime_checkable
class Reranker(Protocol):
    """Score (query, document) pairs and return aligned adjusted scores."""

    async def rerank(
        self,
        query: str,
        documents: Sequence[str],
        scores: Sequence[float],
    ) -> list[float]:
        """Return one score per document, in the same order as `documents`."""


class NoopReranker:
    """Identity reranker used when no endpoint is configured."""

    async def rerank(
        self,
        query: str,
        documents: Sequence[str],
        scores: Sequence[float],
    ) -> list[float]:
        return [float(s) for s in scores]


class HttpReranker:
    """POST to a local cross-encoder service exposing /rerank."""

    def __init__(self, url: str, timeout: float = 10.0) -> None:
        self.url = url.rstrip("/") + "/rerank"
        self.timeout = timeout
        self._client: httpx.AsyncClient | None = None

    def _get_client(self) -> httpx.AsyncClient:
        if self._client is None or getattr(self._client, "is_closed", False):
            transport = httpx.AsyncHTTPTransport(proxy=None)
            self._client = httpx.AsyncClient(
                transport=transport, timeout=self.timeout, trust_env=False
            )
        return self._client

    async def aclose(self) -> None:
        if self._client is not None and not self._client.is_closed:
            await self._client.aclose()
        self._client = None

    async def rerank(
        self,
        query: str,
        documents: Sequence[str],
        scores: Sequence[float],
    ) -> list[float]:
        fallback = [float(s) for s in scores]
        if not documents:
            return fallback
        try:
            resp = await self._get_client().post(
                self.url,
                json={"query": query, "documents": list(documents)},
            )
            resp.raise_for_status()
            data = resp.json()
        except (httpx.HTTPError, ValueError) as exc:
            logger.warning("rerank endpoint failed, keeping RRF order: %s", exc)
            return fallback

        raw = data.get("scores") if isinstance(data, dict) else None
        if raw is None and isinstance(data, dict):
            results = data.get("results") or []
            raw = [r.get("score", 0.0) for r in results if isinstance(r, dict)]
        if not isinstance(raw, list) or len(raw) != len(documents):
            logger.warning("rerank endpoint returned %s scores for %s docs", 
                           len(raw) if isinstance(raw, list) else type(raw), len(documents))
            return fallback
        try:
            return [float(v) for v in raw]
        except (TypeError, ValueError):
            return fallback


def build_reranker(url: str | None, timeout: float = 10.0) -> Reranker:
    """Return the configured reranker, or a no-op one."""
    return HttpReranker(url, timeout) if url else NoopReranker()
