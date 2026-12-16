"""Shared pytest fixtures and deterministic offline FakeEmbedder."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Sequence

import numpy as np
import pytest

from wavector import VectorTool
from wavector.config import Config
from wavector.embeddings import normalize_vector

_TOKEN_RE = re.compile(r"[a-zA-Z0-9_]+|[\u4e00-\u9fff]")


class FakeEmbedder:
    """Deterministic feature-hashing embedder for offline unit & E2E tests."""

    def __init__(self, dim: int = 64) -> None:
        self.dim = dim
        self.calls: int = 0
        self.embedded_count: int = 0

    def _encode(self, text: str) -> np.ndarray:
        clean = text.strip()
        if not clean:
            raise ValueError("Cannot embed empty text")
        vec = np.zeros(self.dim, dtype=np.float32)
        tokens = _TOKEN_RE.findall(clean.lower())
        if not tokens:
            tokens = [clean.lower()]
        # Include character bigrams for CJK / compound terms.
        expanded = list(tokens)
        for i in range(len(tokens) - 1):
            expanded.append(tokens[i] + tokens[i + 1])
        for tok in expanded:
            digest = hashlib.sha256(tok.encode("utf-8")).digest()
            idx = int.from_bytes(digest[:4], "little") % self.dim
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            vec[idx] += sign
        return normalize_vector(vec)

    async def embed(self, texts: Sequence[str]) -> list[np.ndarray]:
        if not texts:
            return []
        self.calls += 1
        self.embedded_count += len(texts)
        return [self._encode(t) for t in texts]

    async def embed_one(self, text: str) -> np.ndarray:
        return (await self.embed([text]))[0]


@pytest.fixture
def fake_embedder() -> FakeEmbedder:
    return FakeEmbedder()


@pytest.fixture
def tool(tmp_path: Path, fake_embedder: FakeEmbedder) -> VectorTool:
    cfg = Config(data_dir=tmp_path, embed_batch_size=4)
    vt = VectorTool(config=cfg, embedder=fake_embedder)
    vt.init_all()
    return vt
