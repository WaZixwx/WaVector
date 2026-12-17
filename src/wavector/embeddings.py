"""Embedding protocol and Ollama /api/embed batch client."""

from __future__ import annotations

import asyncio
import logging
import random
from typing import Any, Protocol, Sequence, runtime_checkable

import httpx
import numpy as np

from wavector.errors import (
    DEFAULT_EMBED_MODEL,
    EMBED_MODEL_ENV,
    EMBED_URL_ENV,
    EmbeddingBackendError,
    ConfigurationError,
    embed_model_hint,
    embed_url_hint,
    missing_config_error,
)

logger = logging.getLogger(__name__)

_MAX_BODY_CHARS = 300


def _model_matches(configured: str, listed: str) -> bool:
    """True when a listed model satisfies the configured model name.

    ``bge-m3`` matches a listed ``bge-m3:latest``; two different tags of the
    same base model do not match.
    """
    if configured == listed:
        return True
    c_base, _, c_tag = configured.partition(":")
    l_base, _, l_tag = listed.partition(":")
    if c_base != l_base:
        return False
    if c_tag and l_tag:
        return c_tag == l_tag
    return True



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

    def config_issue(self) -> ConfigurationError | None:
        """Return the configuration failure that blocks embedding, if any.

        An empty model or URL is a *configuration* problem, not a transport
        problem: it is reported by name so the operator knows which setting to
        fix instead of guessing from a stack trace.
        """
        if not self.model.strip():
            return missing_config_error(
                EMBED_MODEL_ENV, embed_model_hint(self.model or DEFAULT_EMBED_MODEL)
            )
        if not self.base_url.strip():
            return missing_config_error(EMBED_URL_ENV, embed_url_hint())
        return None

    async def health(self) -> dict[str, Any]:
        """Probe the embedding backend; never raises.

        Reports whether the backend is reachable and whether it serves the
        configured model, so an empty store can be explained without guessing.
        """
        status: dict[str, Any] = {
            "configured": True,
            "base_url": self.base_url,
            "model": self.model,
            "reachable": None,
            "model_present": None,
            "available_models": [],
            "detail": "",
            "hint": None,
        }
        issue = self.config_issue()
        if issue is not None:
            status.update({"configured": False, "detail": str(issue), "hint": issue.hint})
            return status
        try:
            resp = await self._get_client().get(
                f"{self.base_url}/api/tags", timeout=min(self.timeout, 5.0)
            )
        except Exception as exc:  # a probe must never fail the caller
            status.update(
                {
                    "reachable": False,
                    "detail": (
                        f"embedding backend unreachable at {self.base_url}: "
                        f"{type(exc).__name__}: {exc}"
                    ),
                    "hint": (
                        f"Start the embedding backend (`ollama serve`) or set {EMBED_URL_ENV} "
                        f"to a reachable endpoint, and make sure model {self.model!r} is "
                        "installed there."
                    ),
                }
            )
            return status
        if resp.status_code != 200:
            status.update(
                {
                    "reachable": False,
                    "detail": (
                        f"embedding backend at {self.base_url} answered HTTP "
                        f"{resp.status_code}"
                    ),
                    "hint": (
                        f"Check {EMBED_URL_ENV} and {EMBED_MODEL_ENV}; the endpoint answered "
                        f"HTTP {resp.status_code} for /api/tags."
                    ),
                }
            )
            return status
        try:
            payload = resp.json()
        except ValueError:
            payload = {}
        names = [
            str(entry["name"])
            for entry in (payload.get("models") or [])
            if isinstance(entry, dict) and entry.get("name")
        ]
        status["reachable"] = True
        status["available_models"] = names[:50]
        status["model_present"] = any(_model_matches(self.model, n) for n in names)
        if status["model_present"]:
            status["detail"] = (
                f"embedding backend at {self.base_url} serves model {self.model!r}"
            )
        else:
            listed = ", ".join(names[:10]) or "none listed"
            status["detail"] = (
                f"embedding backend at {self.base_url} does not serve model {self.model!r}"
            )
            status["hint"] = (
                f"Install it (`ollama pull {self.model}`) or set {EMBED_MODEL_ENV} to one "
                f"of the installed models: {listed}"
            )
        return status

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

    def _http_hint(self, status_code: int) -> str:
        """Turn an HTTP status into a concrete remediation hint."""
        if status_code == 404:
            return (
                f"The backend at {self.base_url} does not serve model {self.model!r}. "
                f"Install it (`ollama pull {self.model}`) or set {EMBED_MODEL_ENV} to a "
                "model that is installed."
            )
        if status_code in (400, 422):
            return (
                "The backend rejected the request payload. Lower "
                "WAVECTOR_MAX_EMBED_CHARS (a chunk may exceed the model context) or "
                "check that the model accepts this input."
            )
        if status_code in (401, 403):
            return (
                "The backend rejected the credentials. Configure authentication for the "
                "embedding endpoint."
            )
        if status_code >= 500:
            return (
                "The embedding backend failed while serving the request. Check its logs, "
                "then retry."
            )
        return (
            f"The backend answered HTTP {status_code}. Check {EMBED_URL_ENV} and "
            f"{EMBED_MODEL_ENV}."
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
            except httpx.ConnectError as exc:
                # Nothing is listening on that port: retrying only adds latency to
                # an error the caller can act on immediately.
                raise EmbeddingBackendError(
                    f"embedding backend unreachable at {self.base_url} "
                    f"(model {self.model!r}): {type(exc).__name__}: {exc}",
                    hint=(
                        f"Start the embedding backend (`ollama serve`) or set {EMBED_URL_ENV} "
                        f"to a reachable endpoint, and make sure model {self.model!r} is "
                        f"installed there (`ollama pull {self.model}`)."
                    ),
                ) from exc
            except (httpx.TransportError, httpx.TimeoutException) as exc:
                if attempt + 1 < self._max_attempts:
                    await asyncio.sleep(self._backoff(attempt))
                    continue
                raise EmbeddingBackendError(
                    f"embedding backend unreachable at {self.base_url} "
                    f"(model {self.model!r}) after {self._max_attempts} attempts: "
                    f"{type(exc).__name__}: {exc}",
                    hint=(
                        f"Start the embedding backend (`ollama serve`) or set {EMBED_URL_ENV} "
                        f"to a reachable endpoint, and make sure model {self.model!r} is "
                        f"installed there (`ollama pull {self.model}`)."
                    ),
                ) from exc

            if resp.status_code == 200:
                data = resp.json()
                raw_vecs = data.get("embeddings")
                if not isinstance(raw_vecs, list) or len(raw_vecs) != len(batch):
                    raise EmbeddingBackendError(
                        f"embedding backend at {self.base_url} returned "
                        f"{len(raw_vecs) if isinstance(raw_vecs, list) else type(raw_vecs)} "
                        f"embeddings for {len(batch)} inputs (model {self.model!r})",
                        hint=(
                            "The backend and this client disagree on the /api/embed "
                            "response shape. Check that the endpoint speaks Ollama's "
                            "/api/embed contract."
                        ),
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

            raise EmbeddingBackendError(
                f"embedding request to {self.base_url}/api/embed failed with HTTP "
                f"{resp.status_code} (model {self.model!r}): "
                f"{resp.text[:_MAX_BODY_CHARS]}",
                hint=self._http_hint(resp.status_code),
            )
        raise EmbeddingBackendError(  # unreachable
            f"embedding retries exhausted at {self.base_url} (model {self.model!r})",
            hint=(
                f"The embedding backend kept failing. Check that it is healthy and that "
                f"model {self.model!r} is installed."
            ),
        )

    async def embed(self, texts: Sequence[str]) -> list[np.ndarray]:
        """Batch-embed texts via Ollama /api/embed (cached client, proxy bypassed)."""
        issue = self.config_issue()
        if issue is not None:
            raise issue
        if not texts:
            return []
        cleaned = self._prepare_texts(texts)
        return await self._post_batch(cleaned)

    async def embed_one(self, text: str) -> np.ndarray:
        """Embed a single text string."""
        vecs = await self.embed([text])
        return vecs[0]
