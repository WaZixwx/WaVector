"""Local-only operations: single-file backup and document ingest."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import numpy as np

from tests.conftest import FakeEmbedder
from wavector import VectorTool
from wavector.backup import backup, restore
from wavector.config import Config
from wavector.ingest import ingest_file
from wavector.vl import VLEmbeddings


async def test_backup_is_one_portable_archive(tmp_path: Path) -> None:
    data = tmp_path / "data"
    data.mkdir()
    tool = VectorTool(config=Config(data_dir=data), embedder=FakeEmbedder())
    tool.init_all()
    await tool.memory.add("A", "note", "alpha backup probe", author="agent-A")

    archive = tmp_path / "store.tar.gz"
    assert backup(data, archive)["success"] is True
    assert archive.is_file()

    restored = tmp_path / "restored"
    assert restore(archive, restored)["success"] is True
    conn = sqlite3.connect(restored / "memory.db")
    assert conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0] == 1
    conn.close()


async def test_ingest_local_document(tool: VectorTool, tmp_path: Path) -> None:
    doc = tmp_path / "notes.md"
    doc.write_text("# Notes\n\nsome durable note text\n", encoding="utf-8")
    report = await ingest_file(tool.memory, doc, "agent-A")
    assert report["success"] is True and report["chunks"] >= 1
    hits = await tool.memory.search(
        "durable note text", kind="doc", min_similarity=0.0
    )
    assert hits


async def test_vision_vectors_are_stored_and_searchable(tmp_path: Path) -> None:
    class FakeVL:
        model = "fake-vl"

        async def embed(self, text: str = "", image_path: Path | None = None):
            return np.array([1, 0, 0], dtype=np.float32) if "red" in text else np.array(
                [0, 1, 0], dtype=np.float32
            )

    data = tmp_path / "data"
    data.mkdir()
    tool = VectorTool(
        config=Config(data_dir=data), embedder=FakeEmbedder(),  # type: ignore[arg-type]
    )
    tool.vl = FakeVL()  # type: ignore[assignment]
    tool.memory.vl_embedder = tool.vl

    red = tmp_path / "red.png"
    red.write_bytes(b"red-bytes")
    blue = tmp_path / "blue.png"
    blue.write_bytes(b"blue-bytes")
    first = await tool.memory.attach(red, "a red screenshot", "agent-A")
    second = await tool.memory.attach(blue, "a blue screenshot", "agent-A")
    assert first["vl_vector"] is True and second["vl_vector"] is True

    query = np.array([1, 0, 0], dtype=np.float32)
    hits = tool.memory.search_vl_image(query, top_k=2)
    assert hits[0]["id"] == first["id"]
    assert hits[0]["similarity"] == 1.0


async def test_vl_probe_detects_ignored_images() -> None:
    vl = VLEmbeddings("http://127.0.0.1:11434", "fake-vl")

    async def ignoring_embed(text: str = "", image_path=None):
        return np.array([1.0, 0.0], dtype=np.float32)

    vl.embed = ignoring_embed  # type: ignore[method-assign]
    report = await vl.probe_images("/tmp/a.png", "/tmp/b.png")
    assert report["images_supported"] is False
    assert vl.images_supported is False
