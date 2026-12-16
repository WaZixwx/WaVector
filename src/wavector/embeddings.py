"""Embedding protocol and Ollama /api/embed batch client."""

from __future__ import annotations

import asyncio
import logging
import random
from typing import Protocol, Sequence, runtime_checkable

import httpx
import numpy as np

logger = logging.getLogger(__name__)


@runtime_checkable
class Embedder(Protocol):
    """Abstract dense text embedding provider."""

    async def embed(self, texts: Sequence[str]) -> list[np.ndarray]:
        """Compute L2-normalized float32 embeddings for a batch of texts."""

    async def embed_one(self, text: str) -> np.ndarray:
        """Compute an L2-normalized float32 embedding for a single text."""


def normalize_vector(vec: np.ndarray) -> np.ndarray:
    """Convert to float32 and L2-normalize."""
    arr = np.asarray(vec, dtype=np.float32)
    norm = float(np.linalg.norm(arr))
    if norm > 0.0:
        arr = arr / norm
    return arr


def cosine_similarity(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    """Compute exact cosine similarity between two 1D vectors."""
    if vec_a.shape != vec_b.shape:
        return 0.0
    norm_a = float(np.linalg.norm(vec_a))
    norm_b = float(np.linalg.norm(vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return float(np.dot(vec_a, vec_b) / (norm_a * norm_b))


class OllamaEmbedder:
    """Ollama batch embedding client using POST /api/embed with proxy bypass."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:11434",
        model: str = "bge-m3:latest",
        max_chars: int = 1800,
        timeout: float = 60.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.max_chars = max_chars
        self.timeout = timeout
        self._client: httpx.AsyncClient | None = None
        self._max_attempts = 4  # initial + 3 retries for transient failures

    def _get_client(self) -> httpx.AsyncClient:
        """Reuse one connection pool; a daemon embeds far more than one batch."""
        if self._client is None or getattr(self._client, "is_closed", False):
            transport = httpx.AsyncHTTPTransport(proxy=None)
            self._client = httpx.AsyncClient(
                transport=transport, timeout=self.timeout, trust_env=False
            )
        return self._client

    async def aclose(self) -> None:
        """Close the pooled client on daemon shutdown."""
        if self._client is not None and not self._client.is_closed:
            await self._client.aclose()
        self._client = None

    def _backoff(self, attempt: int) -> float:
        return 0.5 * (2**attempt) + random.uniform(0.0, 0.1)

    def _prepare_texts(self, texts: Sequence[str]) -> list[str]:
        cleaned: list[str] = []
        for text in texts:
            item = text.strip()
            if not item:
                raise ValueError("Cannot embed empty text")
            if len(item) > self.max_chars:
                logger.debug(
                    "Truncating embedding input %d -> %d chars",
                    len(item),
                    self.max_chars,
                )
                item = item[: self.max_chars]
            cleaned.append(item)
        return cleaned

    @staticmethod
    def _is_context_or_size_error(status_code: int, body: str) -> bool:
        if status_code == 413:
            return True
        low = body.lower()
        return status_code in (400, 500) and (
            "context length" in low or "too large" in low or "exceeds" in low
        )

    async def _post_batch(self, batch: list[str]) -> list[np.ndarray]:
        """Embed a batch, splitting on context limits and retrying transients.

        Context/size errors are *not* retried as-is (splitting is the fix);
        429/5xx and transport errors are retried with exponential backoff.
        """
        client = self._get_client()
        payload = {"model": self.model, "input": batch, "truncate": True}
        for attempt in range(self._max_attempts):
            try:
                resp = await client.post(f"{self.base_url}/api/embed", json=payload)
            except (httpx.TransportError, httpx.TimeoutException) as exc:
                if attempt + 1 < self._max_attempts:
                    await asyncio.sleep(self._backoff(attempt))
                    continue
                raise RuntimeError(
                    f"Ollama embed transport error after {self._max_attempts} attempts: {exc}"
                ) from exc

            if resp.status_code == 200:
                data = resp.json()
                raw_vecs = data.get("embeddings")
                if not isinstance(raw_vecs, list) or len(raw_vecs) != len(batch):
                    raise ValueError(
                        f"Ollama /api/embed returned unexpected embeddings count: "
                        f"expected {len(batch)}, got "
                        f"{len(raw_vecs) if isinstance(raw_vecs, list) else type(raw_vecs)}"
                    )
                return [
                    normalize_vector(np.array(v, dtype=np.float32)) for v in raw_vecs
                ]

            if self._is_context_or_size_error(resp.status_code, resp.text):
                if len(batch) > 1:
                    mid = len(batch) // 2
                    left = await self._post_batch(batch[:mid])
                    right = await self._post_batch(batch[mid:])
                    return left + right
                single = batch[0]
                if len(single) > 256:
                    shorter = max(256, int(len(single) * 0.6))
                    logger.warning(
                        "Ollama context limit hit for single chunk (%d chars); retrying with %d chars",
                        len(single),
                        shorter,
                    )
                    return await self._post_batch([single[:shorter]])

            if resp.status_code in (429, 500, 502, 503, 504):
                if attempt + 1 < self._max_attempts:
                    await asyncio.sleep(self._backoff(attempt))
                    continue

            raise RuntimeError(
                f"Ollama embed request failed ({resp.status_code}): {resp.text}"
            )
        raise RuntimeError("Ollama embed retries exhausted")  # unreachable

    async def embed(self, texts: Sequence[str]) -> list[np.ndarray]:
        """Batch-embed texts via Ollama /api/embed (cached client, proxy bypassed)."""
        if not texts:
            return []
        cleaned = self._prepare_texts(texts)
        return await self._post_batch(cleaned)

    async def embed_one(self, text: str) -> np.ndarray:
        """Embed a single text string."""
        vecs = await self.embed([text])
        return vecs[0]
