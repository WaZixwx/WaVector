"""Accuracy & daemon regression tests (offline FakeEmbedder)."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from tests.conftest import FakeEmbedder
from wavector import VectorTool
from wavector.code_index.chunker import embed_hash_of
from wavector.code_index.locking import ReentrantFileLock
from wavector.code_index.verify import verify_project
from wavector.daemon import IndexDaemon


async def _seed(tool: VectorTool, repo: Path, name: str, text: str) -> None:
    repo.mkdir(parents=True, exist_ok=True)
    (repo / name).write_text(text, encoding="utf-8")
    await tool.build_code_index(repo, project="demo")


async def test_auto_sync_project_direct_and_mtime_preserving_rewrite(
    tmp_path: Path, tool: VectorTool, fake_embedder: FakeEmbedder
) -> None:
    repo = tmp_path / "proj"
    await _seed(tool, repo, "a.py", "def original_alpha():\n    return 'aaaa'\n")

    before = fake_embedder.embedded_count
    res = await tool.code_index.auto_sync_project("demo")
    assert res["synced"] is True
    assert res["updated_files"] == 0
    assert fake_embedder.embedded_count == before

    # Equal-length rewrite with mtime restored: ctime changes, fast path sees it.
    path = repo / "a.py"
    st = path.stat()
    path.write_text("def original_alpha():\n    return 'bbbb'\n", encoding="utf-8")
    os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns))
    res = await tool.code_index.auto_sync_project("demo")
    assert res["updated_files"] == 1

    hits = await tool.search_code("bbbb", project="demo", auto_sync=False)
    assert any("bbbb" in h["content"] for h in hits)


async def test_deep_hash_reconciliation_catches_content_drift(
    tmp_path: Path, tool: VectorTool
) -> None:
    repo = tmp_path / "proj"
    await _seed(tool, repo, "a.py", "def stable_marker():\n    return 'v1'\n")

    # Rewrite without touching metadata at all -> only hash comparison sees it.
    (repo / "a.py").write_text("def stable_marker():\n    return 'v2'\n", encoding="utf-8")
    res = await tool.code_index.reconcile_hashes("demo")
    assert res["deep"] is True
    assert res["updated_files"] == 1
    hits = await tool.search_code("v2", project="demo", auto_sync=False)
    assert any("v2" in h["content"] for h in hits)


async def test_transient_stat_error_keeps_index(
    tmp_path: Path, tool: VectorTool, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "proj"
    await _seed(tool, repo, "flaky.py", "def keep_me():\n    return 1\n")

    orig_stat = Path.stat
    orig_lstat = Path.lstat

    def flaky_stat(self: Path, *args: object, **kwargs: object) -> os.stat_result:
        if self.name == "flaky.py":
            raise PermissionError("simulated transient error")
        return orig_stat(self, *args, **kwargs)

    def flaky_lstat(self: Path, *args: object, **kwargs: object) -> os.stat_result:
        if self.name == "flaky.py":
            raise PermissionError("simulated transient error")
        return orig_lstat(self, *args, **kwargs)

    monkeypatch.setattr(Path, "stat", flaky_stat)
    monkeypatch.setattr(Path, "lstat", flaky_lstat)

    res = await tool.code_index.auto_sync_project("demo")
    assert res["removed_files"] == 0
    report = await verify_project(tool.code_index, "demo")
    assert report["ghost_files"] == []


async def test_embed_hash_distinguishes_identical_code_in_two_files(
    tmp_path: Path, tool: VectorTool, fake_embedder: FakeEmbedder
) -> None:
    repo = tmp_path / "proj"
    repo.mkdir()
    body = "def identical_body():\n    return 'same'\n"
    (repo / "a.py").write_text(body, encoding="utf-8")
    (repo / "b.py").write_text(body, encoding="utf-8")
    await tool.build_code_index(repo, project="demo")

    with tool.code_index._connect() as conn:
        rows = conn.execute(
            "SELECT path, content_hash, embed_hash FROM chunks ORDER BY path"
        ).fetchall()
    assert len(rows) >= 2
    a = next(r for r in rows if r["path"] == "a.py")
    b = next(r for r in rows if r["path"] == "b.py")
    assert a["content_hash"] == b["content_hash"]  # same code
    assert a["embed_hash"] != b["embed_hash"]  # different File: header
    assert fake_embedder.embedded_count >= 2  # embedded separately


async def test_verify_detects_ghost_and_fixes(
    tmp_path: Path, tool: VectorTool
) -> None:
    repo = tmp_path / "proj"
    await _seed(tool, repo, "gone.py", "def ghost_marker():\n    return 1\n")

    (repo / "gone.py").unlink()
    report = await verify_project(tool.code_index, "demo")
    assert report["clean"] is False
    assert "gone.py" in report["ghost_files"]

    fixed = await verify_project(tool.code_index, "demo", fix=True)
    assert fixed["clean"] is True


def test_reentrant_lock_does_not_deadlock(tmp_path: Path) -> None:
    lock = ReentrantFileLock(tmp_path / "test.lock", timeout_sec=2.0)
    with lock.hold():
        with lock.hold():
            assert lock._depth == 2
        assert lock._depth == 1
    assert lock._depth == 0


async def test_daemon_once_writes_status(
    tmp_path: Path, tool: VectorTool
) -> None:
    repo = tmp_path / "proj"
    await _seed(tool, repo, "a.py", "def daemon_marker():\n    return 1\n")
    daemon = IndexDaemon(tool)
    result = await daemon.run_once()
    assert "demo" in result
    assert daemon.status_path.exists()
    assert daemon.status_path.read_text(encoding="utf-8").find("sweep_count") >= 0
