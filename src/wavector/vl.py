"""Vision-language embeddings via Ollama's multimodal /api/embed endpoint.

Text and images are embedded into the same vector space when the model
supports both (e.g. Qwen3-VL-Embedding-2B). Images are sent as base64 in the
`images` array; the model requirement is Ollama >= 0.40.4.
"""

from __future__ import annotations

import base64
from pathlib import Path
from typing import Any

import httpx
import numpy as np

from wavector.errors import EmbeddingBackendError

_IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp"}


class VLEmbeddings:
    """Client for a local vision-language embedding model."""

    def __init__(self, base_url: str, model: str, timeout: float = 120.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout
        self._client: httpx.AsyncClient | None = None
        # Set to False by probe_images() when the endpoint ignores image input.
        self.images_supported: bool = True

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

    @staticmethod
    def is_image(query: str) -> bool:
        suffix = Path(query).suffix.lower()
        return suffix in _IMAGE_SUFFIXES and Path(query).is_file()

    async def embed(
        self, text: str = "", image_path: str | Path | None = None
    ) -> np.ndarray:
        """Embed text, an image, or both into one vector."""
        # Ollama's multimodal embedding path uses a map-shaped `input` entry,
        # NOT the top-level `images` array (which is silently ignored).
        # Verified on Ollama 0.40.21 with embeddinggemma-2:740m.
        payload: dict[str, Any] = {
            "model": self.model,
            "truncate": True,
        }
        if image_path is not None:
            raw = Path(image_path).expanduser().read_bytes()
            image = base64.b64encode(raw).decode("ascii")
            entry: dict[str, str] = {"image": image}
            if text.strip():
                entry["text"] = text
            payload["input"] = [entry]
        else:
            payload["input"] = text
        resp = await self._get_client().post(
            self.base_url + "/api/embed", json=payload
        )
        try:
            resp.raise_for_status()
        except httpx.HTTPStatusError as exc:
            raise EmbeddingBackendError(
                f"VL embed request to {self.base_url}/api/embed failed with HTTP "
                f"{exc.response.status_code} (model {self.model!r}): "
                f"{exc.response.text[:300]}",
                hint=(
                    f"Check that the VL model {self.model!r} is installed at {self.base_url} "
                    "(`ollama pull <model>`) and that the endpoint speaks Ollama's "
                    "/api/embed contract."
                ),
            ) from exc
        data = resp.json()
        vectors = data.get("embeddings") or []
        if not vectors:
            raise ValueError("VL embed endpoint returned no embeddings")
        return np.asarray(vectors[0], dtype=np.float32)

    async def probe_images(self, image_a: str | Path, image_b: str | Path) -> dict[str, Any]:
        """Detect whether the endpoint really encodes images.

        Some models advertise the `vision` capability but Ollama's /api/embed
        silently drops the `images` array. Comparing the vectors of two very
        different images under the same text catches that case before we store
        misleading "visual" vectors.
        """
        vec_a = await self.embed("<image>", image_a)
        vec_b = await self.embed("<image>", image_b)
        text_only = await self.embed("<image>")
        delta_images = float(np.max(np.abs(vec_a - vec_b)))
        delta_text = float(np.max(np.abs(vec_a - text_only)))
        self.images_supported = delta_images > 1e-6 or delta_text > 1e-6
        return {
            "model": self.model,
            "images_supported": self.images_supported,
            "image_a_vs_image_b_delta": delta_images,
            "image_vs_text_delta": delta_text,
        }
