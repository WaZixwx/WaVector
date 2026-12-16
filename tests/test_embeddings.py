"""Tests for OllamaEmbedder adaptive batch-split and shrink retry on 413."""

from __future__ import annotations

import httpx
import numpy as np

from wavector.embeddings import OllamaEmbedder


async def test_ollama_embedder_splits_and_shrinks_on_413(monkeypatch) -> None:
    calls: list[list[int]] = []

    class FakeResponse:
        def __init__(self, status_code: int, data: dict | None = None, text: str = "") -> None:
            self.status_code = status_code
            self._data = data or {}
            self.text = text

        def json(self) -> dict:
            return self._data

    class FakeAsyncClient:
        def __init__(self, *args, **kwargs) -> None:
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args) -> None:
            pass

        async def post(self, url: str, json: dict) -> FakeResponse:
            items = json["input"]
            calls.append([len(x) for x in items])
            if any(len(x) > 900 for x in items) or sum(len(x) for x in items) > 1200:
                return FakeResponse(
                    413,
                    text='{"error":"the input length exceeds the context length"}',
                )
            return FakeResponse(
                200,
                data={"embeddings": [[1.0, 0.0, 0.0, 0.0] for _ in items]},
            )

    monkeypatch.setattr(httpx, "AsyncClient", FakeAsyncClient)

    embedder = OllamaEmbedder(max_chars=1800)
    vecs = await embedder.embed(["a" * 500, "b" * 1400])
    assert len(vecs) == 2
    assert np.isclose(np.linalg.norm(vecs[0]), 1.0)
    assert np.isclose(np.linalg.norm(vecs[1]), 1.0)
    assert len(calls) >= 3
