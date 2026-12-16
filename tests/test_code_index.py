"""Tests for CodeIndex isolation, ghost cleanup, filters, auto-sync, and security."""

from __future__ import annotations

from pathlib import Path

import pytest

from tests.conftest import FakeEmbedder
from wavector import VectorTool
from wavector.code_index.search import hybrid_search


def _check_fts_integrity(tool: VectorTool) -> None:
    with tool.code_index._connect() as conn:
        conn.execute("INSERT INTO chunks_fts(chunks_fts) VALUES('integrity-check')")


async def test_ghost_file_cleanup_and_incremental_skip(
    tmp_path: Path, tool: VectorTool, fake_embedder: FakeEmbedder
) -> None:
    repo = tmp_path / "proj"
    repo.mkdir()
    (repo / "auth.py").write_text(
        "def verify_login_token(tok: str) -> bool:\n    return tok.startswith('wj_')\n",
        encoding="utf-8",
    )
    (repo / "legacy.py").write_text(
        "def old_ghost_handler():\n    return 'ghost_unique_marker'\n",
        encoding="utf-8",
    )

    s1 = await tool.build_code_index(repo, project="demo")
    assert s1["files"] == 2
    assert s1["updated_files"] == 2
    assert s1["removed_files"] == 0
    _check_fts_integrity(tool)

    # Re-running incremental with no changes must embed 0 chunks.
    calls_before = fake_embedder.calls
    s2 = await tool.build_code_index(repo, project="demo", incremental=True)
    assert s2["unchanged_files"] == 2
    assert s2["embedded"] == 0
    assert fake_embedder.calls == calls_before

    # Delete legacy.py -> incremental build must remove ghost chunks & FTS rows.
    (repo / "legacy.py").unlink()
    s3 = await tool.build_code_index(repo, project="demo", incremental=True)
    assert s3["files"] == 1
    assert s3["removed_files"] == 1
    _check_fts_integrity(tool)

    hits = await tool.search_code("ghost_unique_marker", project="demo", auto_sync=False)
    assert all(h["path"] != "legacy.py" for h in hits)
    bm25_hits = await tool.search_code(
        "ghost_unique_marker", project="demo", use_vector=False, auto_sync=False
    )
    assert bm25_hits == []


async def test_filters_and_multi_project_isolation(
    tmp_path: Path, tool: VectorTool
) -> None:
    alpha = tmp_path / "alpha"
    beta = tmp_path / "beta"
    (alpha / "backend").mkdir(parents=True)
    (alpha / "frontend").mkdir(parents=True)
    (beta / "backend").mkdir(parents=True)

    (alpha / "backend" / "guard.rs").write_text(
        "pub fn check_ad_slot(slot: &str) -> bool { slot == \"banner\" }\n",
        encoding="utf-8",
    )
    (alpha / "frontend" / "Banner_100%.vue").write_text(
        "<template><div class='ad'>Ad Slot Banner</div></template>\n",
        encoding="utf-8",
    )
    (beta / "backend" / "guard.rs").write_text(
        "pub fn check_ad_slot(slot: &str) -> bool { slot == \"beta_only\" }\n",
        encoding="utf-8",
    )

    await tool.build_code_index(alpha, project="alpha")
    await tool.build_code_index(beta, project="beta")

    # path_filter + language + project combined (regression test for old double-WHERE bug).
    rs_hits = await tool.search_code(
        "check_ad_slot",
        project="alpha",
        path_filter="backend",
        language="rs",
        auto_sync=False,
    )
    assert len(rs_hits) == 1
    assert rs_hits[0]["project"] == "alpha"
    assert rs_hits[0]["path"] == "backend/guard.rs"

    # Literal '%' in path_filter must be escaped cleanly.
    pct_hits = await tool.search_code(
        "Ad Slot Banner",
        project="alpha",
        path_filter="100%",
        language="vue",
        auto_sync=False,
    )
    assert len(pct_hits) == 1
    assert pct_hits[0]["path"] == "frontend/Banner_100%.vue"

    # Deleting alpha leaves beta intact.
    del_res = tool.code_index.delete_project("alpha")
    assert del_res["success"]
    assert tool.code_index.stats("alpha")["files"] == 0
    assert tool.code_index.stats("beta")["files"] == 1
    _check_fts_integrity(tool)


async def test_auto_sync_and_sync_files_and_path_traversal_guard(
    tmp_path: Path, tool: VectorTool
) -> None:
    repo = tmp_path / "app"
    repo.mkdir()
    outside = tmp_path / "outside.py"
    outside.write_text("SECRET = 1\n", encoding="utf-8")
    target = repo / "service.py"
    target.write_text("def initial_fn():\n    return 1\n", encoding="utf-8")

    await tool.build_code_index(repo, project="app")

    # Modify on disk and query with auto_sync=True.
    target.write_text(
        "def fresh_auto_synced_handler():\n    return 'updated_value'\n",
        encoding="utf-8",
    )
    hits = await tool.search_code("fresh_auto_synced_handler", project="app", auto_sync=True)
    assert hits
    assert "fresh_auto_synced_handler" in hits[0]["content"]

    # Security: traversal & symlink outside root must be rejected.
    with pytest.raises(ValueError, match="escapes"):
        await tool.code_index.sync_files("app", ["../outside.py"])
    link = repo / "evil_link.py"
    link.symlink_to(outside)
    with pytest.raises(ValueError, match="symlink"):
        await tool.code_index.sync_files("app", ["evil_link.py"])

    # Deleting target and calling sync_files removes it cleanly.
    target.unlink()
    sync_del = await tool.code_index.sync_files("app", ["service.py"])
    assert sync_del["removed_files"] == 1
    _check_fts_integrity(tool)


async def test_fts_injection_and_custom_project_synonyms(
    tmp_path: Path, tool: VectorTool
) -> None:
    repo = tmp_path / "syn_repo"
    repo.mkdir()
    (repo / ".wamemory.json").write_text(
        '{"synonyms": {"闸机核销": ["turnstile_verify"]}}',
        encoding="utf-8",
    )
    (repo / "gate.py").write_text(
        "def turnstile_verify(ticket_id: str) -> bool:\n    return bool(ticket_id)\n",
        encoding="utf-8",
    )
    await tool.build_code_index(repo, project="syn_repo")

    syn_hits = await tool.search_code("闸机核销", project="syn_repo", auto_sync=False)
    assert syn_hits and syn_hits[0]["path"] == "gate.py"

    # Malicious FTS5 syntax queries must never crash.
    for payload in ['" OR *', 'a:b )))(((', 'NOT AND OR', '"""', '!!!???']:
        res = await tool.search_code(
            payload,
            project="syn_repo",
            path_filter="gate",
            auto_sync=False,
        )
        assert isinstance(res, list)


async def test_global_auto_sync_and_live_surrounding_context(
    tmp_path: Path, tool: VectorTool
) -> None:
    repo = tmp_path / "live_repo"
    repo.mkdir()
    src = repo / "workflow.py"
    src.write_text(
        "\n".join(
            [
                "BEFORE_LINE_1 = 'header'",
                "BEFORE_LINE_2 = 'setup'",
                "def target_operation():",
                "    return 'initial_state'",
                "AFTER_LINE_1 = 'cleanup'",
                "AFTER_LINE_2 = 'footer'",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    await tool.build_code_index(repo, project="live_repo")

    # Modify file on disk and search globally (project=None) with auto_sync=True.
    src.write_text(
        "\n".join(
            [
                "BEFORE_LINE_1 = 'header'",
                "BEFORE_LINE_2 = 'setup'",
                "def target_operation():",
                "    return 'live_replayed_marker'",
                "AFTER_LINE_1 = 'cleanup'",
                "AFTER_LINE_2 = 'footer'",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    hits = await tool.search_code(
        "live_replayed_marker",
        project=None,
        auto_sync=True,
        context_lines=2,
    )
    assert hits
    hit = hits[0]
    assert hit["live_from_disk"] is True
    assert "live_replayed_marker" in hit["content"]
    assert hit["context_start_line"] == 1
    assert hit["context_end_line"] == 6
    assert "1: BEFORE_LINE_1 = 'header'" in hit["surrounding_content"]
    assert "6: AFTER_LINE_2 = 'footer'" in hit["surrounding_content"]

    # Deleting the file must also be detected on global search (no stale hits).
    src.unlink()
    gone_hits = await tool.search_code("live_replayed_marker", project=None, auto_sync=True)
    assert gone_hits == []
    _check_fts_integrity(tool)


async def test_rebuild_full_chunks_and_files(tmp_path: Path, tool: VectorTool, fake_embedder: FakeEmbedder) -> None:
    repo = tmp_path / "proj"
    repo.mkdir()
    (repo / "a.py").write_text(
        "def alpha_func():\n    return 'alpha_marker'\n\n\ndef beta_func():\n    return 'beta_marker'\n",
        encoding="utf-8",
    )
    (repo / "b.py").write_text("def gamma_func():\n    return 'gamma_marker'\n", encoding="utf-8")
    await tool.build_code_index(repo, project="demo")

    with tool.code_index._connect() as conn:
        rows = conn.execute("SELECT id, symbol, content_hash FROM chunks WHERE project='demo'").fetchall()
        assert all(r["content_hash"] for r in rows)
        symbol = next(r["symbol"] for r in rows if r["symbol"] == "alpha_func")
        cid = next(r["id"] for r in rows if r["symbol"] == "alpha_func")

    full = await tool.code_index.rebuild("demo", mode="full")
    assert full["mode"] == "full" and full["files"] == 2
    by_symbol = await tool.code_index.rebuild("demo", mode="chunks", chunks=[symbol])
    assert by_symbol["recomputed"] >= 1
    with tool.code_index._connect() as conn:
        fresh_cid = int(conn.execute(
            "SELECT id FROM chunks WHERE project='demo' AND symbol='alpha_func' LIMIT 1"
        ).fetchone()[0])
    by_id = await tool.code_index.rebuild("demo", mode="chunks", chunks=[fresh_cid])
    assert by_id["recomputed"] == 1
    by_files = await tool.code_index.rebuild("demo", mode="files", files=["b.py"])
    assert by_files["updated_files"] == 1
    _check_fts_integrity(tool)


async def test_optional_reranker_changes_ranking(tool: VectorTool, tmp_path: Path) -> None:
    from wavector.rerank import NoopReranker

    repo = tmp_path / "rank"
    repo.mkdir()
    (repo / "a.py").write_text("def alpha():\n    return 'alpha_marker'\n", encoding="utf-8")
    (repo / "b.py").write_text("def beta():\n    return 'beta_marker'\n", encoding="utf-8")
    await tool.build_code_index(repo, project="rank")

    base = await tool.search_code("marker", project="rank", top_k=2)
    assert len(base) == 2
    last_path = base[-1]["path"]

    class BoostLast:
        async def rerank(self, query, documents, scores):
            return [1e6 if i == len(scores) - 1 else -1e6 for i in range(len(scores))]

    hits = await hybrid_search(
        tool.code_index, "marker", project="rank", top_k=2, reranker=BoostLast()
    )
    assert hits[0]["path"] == last_path
    assert hits[0]["reranked"] is True
    assert await NoopReranker().rerank("q", ["a"], [0.5]) == [0.5]


async def test_import_graph_and_channelized_rrf(tool: VectorTool, tmp_path: Path) -> None:
    repo = tmp_path / "graph"
    repo.mkdir()
    (repo / "lib.py").write_text("VALUE = 1\ndef helper():\n    return VALUE\n", encoding="utf-8")
    (repo / "app.py").write_text(
        "from lib import helper\ndef run():\n    return helper()\n", encoding="utf-8"
    )
    (repo / "main.py").write_text(
        "from app import run\ndef main():\n    return run()\n", encoding="utf-8"
    )
    await tool.build_code_index(repo, project="graph")

    assert "app.py" in tool.code_index.find_references("graph", "lib.py")
    impact = tool.code_index.impact("graph", "lib.py", depth=2)
    assert "app.py" in impact["affected"] and "main.py" in impact["affected"]
    assert tool.code_index.graph_stats("graph")["edges"] >= 2

    hits = await tool.search_code("helper", project="graph", top_k=5)
    assert hits
    assert any(
        h.get("path_rank") is not None
        or h.get("symbol_rank") is not None
        or h.get("graph_rank") is not None
        for h in hits
    )
    _check_fts_integrity(tool)


async def test_safe_replace_guards_and_dry_run(tool: VectorTool, tmp_path: Path) -> None:
    repo = tmp_path / "edit"
    repo.mkdir()
    target = repo / "auth.py"
    target.write_text("def verify():\n    return 'jwt'\n", encoding="utf-8")
    await tool.build_code_index(repo, project="edit")

    preview = tool.code_index.safe_replace(
        "edit", "auth.py", "'jwt'", "'session'", dry_run=True
    )
    assert preview["success"] is True and preview["dry_run"] is True
    assert "jwt" in target.read_text(encoding="utf-8")

    applied = tool.code_index.safe_replace(
        "edit", "auth.py", "'jwt'", "'session'", dry_run=False
    )
    assert applied["success"] is True
    assert "session" in target.read_text(encoding="utf-8")

    target.write_text("x = 1\nx = 1\n", encoding="utf-8")
    try:
        tool.code_index.safe_replace("edit", "auth.py", "x = 1", "x = 2", dry_run=True)
    except ValueError as exc:
        assert "exactly one occurrence" in str(exc)
    else:
        raise AssertionError("ambiguous replace should be refused")
