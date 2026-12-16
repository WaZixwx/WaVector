"""Tests for layered MemoryStore and prompt-tail formatting."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from tests.conftest import FakeEmbedder
from wavector import VectorTool
from wavector.memory.store import MemoryStore


async def test_memory_crud_and_layers(tool: VectorTool) -> None:
    res_a = await tool.memory.add("A", "编码偏好", "优先端到端验证，拒绝假按钮", tags=["habits"])
    res_b = await tool.memory.add("B", "工具链", "Debian 13 + Rust 1.100 + Python 3.13")
    res_c1 = await tool.memory.add("C", "认证模块", "使用 Argon2id 和 JWT 鉴权", project="Alpha")
    res_c2 = await tool.memory.add("C", "支付模块", "使用 Stripe Webhook 核销", project="Beta")

    assert res_a["success"] and res_b["success"] and res_c1["success"] and res_c2["success"]

    got = tool.memory.get(res_c1["id"])
    assert got is not None
    assert got["project"] == "Alpha"
    assert "Argon2id" in got["content"]

    alpha_list = tool.memory.list(layer="C", project="Alpha")
    assert len(alpha_list) == 1
    assert alpha_list[0]["title"] == "认证模块"

    upd = await tool.memory.update(res_c1["id"], content="使用 Argon2id 与双 Token 刷新鉴权")
    assert upd["success"]
    assert "双 Token" in tool.memory.get(res_c1["id"])["content"]

    deleted = tool.memory.delete(res_c2["id"])
    assert deleted["success"]
    assert tool.memory.get(res_c2["id"]) is None
    assert tool.memory.delete(999999)["success"] is False


async def test_memory_validation_guards(tool: VectorTool) -> None:
    with pytest.raises(ValueError, match="layer"):
        await tool.memory.add("Z", "bad", "content")
    with pytest.raises(ValueError, match="Layer C"):
        await tool.memory.add("C", "missing project", "content")
    with pytest.raises(ValueError, match="title"):
        await tool.memory.add("A", "   ", "content")
    with pytest.raises(ValueError, match="content"):
        await tool.memory.add("A", "title", "   ")
    with pytest.raises(ValueError, match="query"):
        await tool.memory.search("   ")


async def test_tail_context_single_embedding_call(
    tool: VectorTool, fake_embedder: FakeEmbedder
) -> None:
    await tool.memory.add("A", "工作偏好", "严格零债务和自黑自修")
    await tool.memory.add("B", "环境配置", "Ollama bge-m3 运行在 11434")
    await tool.memory.add("C", "鉴权设计", "登录意图回跳与开放重定向防护", project="App")

    before_calls = fake_embedder.calls
    ctx = await tool.memory.get_tail_context("登录意图回跳与开放重定向", project="App", top_k_per_layer=2)
    assert fake_embedder.calls == before_calls + 1
    assert "CACHE-FRIENDLY TAIL CONTEXT INJECTION" in ctx["tail_context_injection"]
    assert ctx["matched_counts"]["layer_c"] >= 1


async def test_project_dossier_layer(tool: VectorTool) -> None:
    r1 = await tool.memory.add(
        "P",
        "项目起源",
        "从 NAGI 失败复盘中诞生，目标是无状态到有状态的活体认知体",
        project="WaZZZ",
        tags=["dossier"],
        metadata={"section": "起源"},
    )
    r2 = await tool.memory.add(
        "PROJECT",
        "当前状态",
        "G20 / weight_G20.bin 异构融合完成",
        project="WaZZZ",
        metadata={"section": "当前状态"},
    )
    assert r1["layer"] == "P" and r2["layer"] == "P"

    with pytest.raises(ValueError, match="Layer P"):
        await tool.memory.add("P", "缺少项目名", "content")

    dossier = tool.memory.get_dossier("WaZZZ")
    assert dossier["count"] == 2
    assert dossier["sections"] == ["起源", "当前状态"]
    assert "# 项目档案: WaZZZ" in dossier["markdown"]
    assert "weight_G20" in dossier["markdown"]
    assert tool.memory.get_dossier("未登记项目")["count"] == 0

    hits = await tool.memory.search(
        "项目起源", layer="P", project="WaZZZ", min_similarity=-1.0
    )
    assert any(h["id"] == r1["id"] for h in hits)
    assert tool.memory.list(layer="DOSSIER", project="WaZZZ")[0]["id"] == r1["id"]

    ctx = await tool.memory.get_tail_context(
        "项目起源", project="WaZZZ", min_similarity=-1.0
    )
    assert ctx["matched_counts"]["layer_p"] >= 1
    assert "Layer P" in ctx["tail_context_injection"]
    assert "分节: 起源" in ctx["tail_context_injection"]


async def test_legacy_check_constraint_migration(
    tmp_path, fake_embedder: FakeEmbedder
) -> None:
    db_path = tmp_path / "legacy.db"
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE memories (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                layer TEXT NOT NULL CHECK(layer IN ('A', 'B', 'C', 'IMPORTANT')),
                project TEXT, title TEXT NOT NULL, content TEXT NOT NULL,
                tags TEXT, embedding BLOB NOT NULL, metadata TEXT,
                created_at TEXT NOT NULL, updated_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            INSERT INTO memories (layer, project, title, content, tags, embedding, metadata, created_at, updated_at)
            VALUES ('C', 'OldProject', '旧记忆', '迁移前内容', '[]', ?, '{}', '2026-01-01', '2026-01-01')
            """,
            (np.ones(64, dtype=np.float32).tobytes(),),
        )

    store = MemoryStore(db_path, fake_embedder)
    store.init_db()
    old = store.get(1)
    assert old is not None and old["title"] == "旧记忆"
    with store._connect() as conn:
        schema = conn.execute(
            "SELECT sql FROM sqlite_master WHERE type='table' AND name='memories'"
        ).fetchone()["sql"]
    assert "'P'" in schema
    await store.add("P", "档案", "新档案", project="NewProject")
    assert len(store.list(layer="P", project="NewProject")) == 1


async def test_memory_dimension_mismatch_tolerance(tool: VectorTool) -> None:
    await tool.memory.add("A", "正常记录", "Rust incremental compilation enabled")
    with tool.memory._connect() as conn:
        bad_vec = np.ones(12, dtype=np.float32).tobytes()
        conn.execute(
            """
            INSERT INTO memories (layer, project, title, content, tags, embedding, metadata, created_at, updated_at)
            VALUES ('A', '', '坏向量', 'Rust bad dim', '[]', ?, '{}', '2026-01-01', '2026-01-01')
            """,
            (bad_vec,),
        )
        conn.commit()

    hits = await tool.memory.search("Rust incremental", layer="A", min_similarity=-1.0)
    assert len(hits) == 1
    assert hits[0]["title"] == "正常记录"


async def test_unified_search_scope_and_exact_filters(tool: VectorTool) -> None:
    await tool.memory.add("A", "u1", "alpha beta", tags=["x"], metadata={"k": "v"})
    await tool.memory.add("C", "c1", "alpha project one", project="one", tags=["y"], metadata={"k": "v"})
    await tool.memory.add("C", "c2", "alpha project two", project="two")

    r = await tool.unified_search("alpha", scope="memory", min_similarity=0.0)
    assert "code" not in r and len(r["memory"]) == 3
    r = await tool.unified_search("alpha", scope="both", min_similarity=0.0)
    assert "memory" in r and "code" in r

    r = await tool.unified_search("alpha", scope="memory", project="one", min_similarity=0.0)
    assert r["memory"] and all(m["project"] == "one" for m in r["memory"])
    r = await tool.unified_search(
        "alpha", scope="memory", layer=["A", "C"], project=["one", "two"], min_similarity=0.0
    )
    assert len(r["memory"]) == 2
    assert all(m["layer"] == "C" and m["project"] in ("one", "two") for m in r["memory"])

    r = await tool.unified_search("alpha", scope="memory", tags=["x"], min_similarity=0.0)
    assert [m["title"] for m in r["memory"]] == ["u1"]
    r = await tool.unified_search("alpha", scope="memory", metadata={"k": "v"}, min_similarity=0.0)
    assert {m["title"] for m in r["memory"]} == {"u1", "c1"}
    r = await tool.unified_search("alpha", scope="memory", project=[], min_similarity=0.0)
    assert r["memory"] == []
    r = await tool.unified_search("alpha", scope="memory", layer=[], min_similarity=0.0)
    assert r["memory"] == []

    import pytest
    with pytest.raises(ValueError, match="scope"):
        await tool.unified_search("alpha", scope="invalid")


async def test_author_provenance_and_annotation_lifecycle(tool: VectorTool) -> None:
    r = await tool.memory.add("A", "signed", "signed content", author="agent-A", source="session-1")
    got = tool.memory.get(r["id"])
    assert got["author"] == "agent-A" and got["source"] == "session-1"
    ann = await tool.memory.add_annotation(
        target=f"memory:{r['id']}", body="这里可能有问题", author="agent-B", project=None
    )
    hits = await tool.memory.search("这里可能有问题", kind="annotation", min_similarity=0.0)
    assert any(h["id"] == ann["id"] for h in hits)
    tool.memory.resolve_annotation(ann["id"], author="agent-A")
    hits = await tool.memory.search("这里可能有问题", kind="annotation", min_similarity=0.0)
    assert not any(h["id"] == ann["id"] for h in hits)


async def test_feedback_links_health_and_recall(tool: VectorTool) -> None:
    a = await tool.memory.add("A", "x", "alpha fact", author="agent-A")
    b = await tool.memory.add("A", "y", "beta fact", author="agent-A")
    tool.memory.add_link(a["id"], b["id"], "contradicts")
    before = tool.memory.get(a["id"])["strength"]
    tool.memory.feedback_record(a["id"], "adopted", author="agent-B")
    assert tool.memory.get(a["id"])["strength"] > before
    tool.memory.feedback_record(b["id"], "misleading", author="agent-B")
    assert tool.memory.get(b["id"])["strength"] < 1.0
    health = tool.memory.memory_health()
    assert health["contradictions"] == 1 and health["unattributed"] == 0
    assert len(tool.memory.get_links(a["id"])) >= 1
    rec = await tool.memory.recall("alpha", goal="alpha")
    assert "hits" in rec and "gaps" in rec and "contradictions" in rec


async def test_strength_ranks_adopted_above_misleading(tool: VectorTool) -> None:
    # Identical content -> identical embedding, so cosine alone cannot decide order.
    a = await tool.memory.add("A", "probe", "stable retrieval probe", author="agent-A")
    b = await tool.memory.add("A", "probe", "stable retrieval probe", author="agent-A")

    neutral = await tool.memory.search("stable retrieval probe", min_similarity=0.0)
    by_id = {m["id"]: m for m in neutral}
    assert by_id[a["id"]]["score"] == by_id[a["id"]]["similarity"] == 1.0

    tool.memory.feedback_record(a["id"], "adopted", author="agent-B")
    for _ in range(4):
        tool.memory.feedback_record(b["id"], "misleading", author="agent-B")

    ranked = await tool.memory.search("stable retrieval probe", min_similarity=0.0)
    by_id = {m["id"]: m for m in ranked}
    assert [m["id"] for m in ranked][0] == a["id"]
    assert [m["id"] for m in ranked][-1] == b["id"]
    # Semantic gate untouched: identical cosine, only the rank score differs.
    assert by_id[a["id"]]["similarity"] == by_id[b["id"]]["similarity"]
    assert 0.0 < by_id[b["id"]]["score"] < by_id[b["id"]]["similarity"]
    assert by_id[a["id"]]["score"] > by_id[a["id"]]["similarity"]
    assert tool.memory.get(b["id"])["strength"] == 0.1  # clamp held


def test_retrieval_score_is_neutral_and_bounded() -> None:
    from wavector.memory.store import retrieval_score

    assert retrieval_score(0.8, 1.0) == pytest.approx(0.8)
    assert 0.0 < retrieval_score(0.8, 0.1) < 0.8 < retrieval_score(0.8, 3.0)
    assert retrieval_score(0.8, 3.0) < 0.96  # bounded by the strength clamp
    # Out-of-range strength is clamped, never trusted.
    assert retrieval_score(0.8, 999.0) == retrieval_score(0.8, 3.0)
    assert retrieval_score(0.8, -5.0) == retrieval_score(0.8, 0.1)


async def test_handoff_delta_roundtrip(tool: VectorTool) -> None:
    await tool.memory.add("P", "状态", "当前状态 G22", project="WaZZZ", author="agent-A", kind="memory")
    await tool.memory.add("C", "决定", "采用 A", project="WaZZZ", author="agent-A", kind="decision")
    ann = await tool.memory.add_annotation("memory:1", "待复查", author="agent-B", project="WaZZZ")
    delta = await tool.memory.handoff_export(project="WaZZZ", author="agent-A")
    assert delta["schema"] == "wa-v1" and delta["payload_sha256"]
    assert len(delta["open_annotations"]) == 1 and len(delta["decisions"]) == 1
    res = await tool.memory.handoff_import(delta, author="agent-C")
    assert res["imported"] == 0  # exact hash dedupe
    tool.memory.resolve_annotation(ann["id"], author="agent-C")


async def test_unified_search_new_filters(tool: VectorTool) -> None:
    await tool.memory.add("A", "auth", "alpha by alice", author="alice", source="s1")
    await tool.memory.add("A", "auth2", "alpha by bob", author="bob", source="s2")
    r = await tool.unified_search("alpha", scope="memory", author="alice", min_similarity=0.0)
    assert r["memory"] and all(m["author"] == "alice" for m in r["memory"])
    r = await tool.unified_search("alpha", scope="memory", kind="annotation", min_similarity=0.0)
    assert r["memory"] == []
    r = await tool.unified_search("alpha", scope="memory", as_of="2000-01-01", min_similarity=0.0)
    assert r["memory"] == []


async def test_memory_binding_drift_flags_review(tool: VectorTool, tmp_path: Path) -> None:
    repo = tmp_path / "bound"
    repo.mkdir()
    target = repo / "auth.py"
    target.write_text("def authenticate():\n    return 'jwt'\n", encoding="utf-8")
    await tool.build_code_index(repo, project="bound")

    with tool.code_index._connect() as conn:
        row = conn.execute(
            "SELECT path, content_hash FROM chunks "
            "WHERE project='bound' AND symbol='authenticate' LIMIT 1"
        ).fetchone()
    assert row is not None

    m = await tool.memory.add(
        "C", "auth", "鉴权使用 JWT", project="bound", author="agent-A",
        binding_project="bound", binding_path=row["path"],
        binding_symbol="authenticate", binding_hash=row["content_hash"],
    )
    assert tool.memory.review_queue() == []

    target.write_text("def authenticate():\n    return 'session'\n", encoding="utf-8")
    await tool.code_index.sync_files("bound", [target])
    report = tool.memory.reconcile_bindings(tool.code_index)
    assert report["marked"] == 1
    queue = tool.memory.review_queue()
    assert queue and queue[0]["id"] == m["id"]
    assert tool.memory.memory_health()["needs_review"] == 1
    assert tool.memory.memory_health()["healthy"] is False

    target.write_text("def authenticate():\n    return 'jwt'\n", encoding="utf-8")
    await tool.code_index.sync_files("bound", [target])
    report = tool.memory.reconcile_bindings(tool.code_index)
    assert report["cleared"] == 1
    assert tool.memory.review_queue() == []


async def test_supersede_and_recency_and_telemetry(tool: VectorTool) -> None:
    from datetime import datetime, timedelta, timezone

    from wavector.memory.store import retrieval_score

    class ConstantEmbedder:
        async def embed_one(self, text: str):
            return np.full(64, 1.0 / 8.0, dtype=np.float32)

        async def embed(self, texts):
            return [await self.embed_one(t) for t in texts]

    tool.memory.embedder = ConstantEmbedder()
    first = await tool.memory.add("C", "old", "alpha beta gamma", project="P", author="agent-A")
    second = await tool.memory.add("C", "new", "gamma beta alpha", project="P", author="agent-A")
    assert second["superseded"] == 1
    assert tool.memory.get(first["id"])["valid_to"]
    assert any(
        link["relation"] == "supersedes" for link in tool.memory.get_links(second["id"])
    )
    future = (datetime.now(timezone.utc) + timedelta(days=1)).isoformat()
    current = await tool.memory.search("alpha", project="P", as_of=future, min_similarity=0.0)
    assert second["id"] in {h["id"] for h in current}
    assert first["id"] not in {h["id"] for h in current}

    assert retrieval_score(0.8, 1.0, 0) > retrieval_score(0.8, 1.0, 365)
    assert retrieval_score(0.8, 1.0, 365) >= 0.8 * 0.85

    m = await tool.memory.add("A", "telemetry", "retrieval counter probe", author="agent-A")
    hits = await tool.memory.search("retrieval counter probe", min_similarity=0.0)
    assert hits
    with tool.memory._connect() as conn:
        row = conn.execute(
            "SELECT retrieved FROM memory_usage WHERE memory_id = ?", (m["id"],)
        ).fetchone()
    assert row is not None and row["retrieved"] == 1


async def test_namespace_claims_and_audit(tool: VectorTool) -> None:
    a = await tool.memory.add(
        "C", "scoped", "namespace probe alpha", project="P",
        author="agent-A", namespace="team-a",
    )
    await tool.memory.add(
        "C", "scoped", "namespace probe alpha", project="P",
        author="agent-B", namespace="team-b",
    )
    hits = await tool.memory.search("namespace probe", namespace="team-a", min_similarity=0.0)
    assert [h["id"] for h in hits] == [a["id"]]
    rows = tool.memory.list(namespace="team-b")
    assert len(rows) == 1 and rows[0]["namespace"] == "team-b"

    claim = tool.memory.claim("task-1", "agent-A", namespace="team-a")
    assert claim["success"] is True
    conflict = tool.memory.claim("task-1", "agent-B", namespace="team-a")
    assert conflict["success"] is False and conflict["by"] == "agent-A"
    assert tool.memory.release("task-1", "agent-B")["success"] is False
    assert tool.memory.release("task-1", "agent-A")["released"] is True
    assert tool.memory.claim("task-1", "agent-B")["success"] is True

    audit = tool.memory.audit_log(a["id"])
    assert any(entry["action"] == "add" for entry in audit)


async def test_extract_facts_parses_json_reply() -> None:
    from wavector.extract import extract_facts, extract_and_store

    async def fake_reply(prompt: str) -> str:
        return '```json\n["uses JWT for auth", "prefers dark mode"]\n```'

    facts = await extract_facts("some conversation", fake_reply)
    assert facts == ["uses JWT for auth", "prefers dark mode"]

    class Memory:
        def __init__(self) -> None:
            self.saved: list[dict[str, Any]] = []

        async def add(self, **kwargs):
            self.saved.append(kwargs)
            return {"id": len(self.saved)}

    memory = Memory()
    stored = await extract_and_store(memory, "text", "agent-A", fake_reply, project="P")
    assert stored["extracted"] == 2 and stored["ids"] == [1, 2]
    assert all(item["kind"] == "fact" for item in memory.saved)


async def test_artifact_attachment_is_indexed(tool: VectorTool, tmp_path: Path) -> None:
    image = tmp_path / "shot.png"
    image.write_bytes(b"\x89PNG\r\n\x1a\nartifact-bytes")
    result = await tool.memory.attach(image, "screenshot of login page", "agent-A")
    assert result["success"] is True

    stored = tmp_path / "artifacts" / Path(result["path"]).name
    assert stored.is_file() and stored.read_bytes() == image.read_bytes()
    hits = await tool.memory.search(
        "screenshot of login page", kind="artifact", min_similarity=0.0
    )
    assert hits and hits[0]["id"] == result["id"]
    assert hits[0]["metadata"]["sha256"] == result["sha256"]
