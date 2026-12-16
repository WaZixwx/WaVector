"""End-to-end tests for MCP stdio server and 25 exposed tools."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from wavector import VectorTool, mcp_server


def test_mcp_stdio_handshake_and_40_tools(tmp_path: Path) -> None:
    env = os.environ.copy()
    env["WAVECTOR_DATA_DIR"] = str(tmp_path)

    proc = subprocess.Popen(
        [sys.executable, "-m", "wavector.mcp_server"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
    )
    assert proc.stdin is not None and proc.stdout is not None

    def send(msg: dict) -> None:
        proc.stdin.write(json.dumps(msg, ensure_ascii=False) + "\n")
        proc.stdin.flush()

    def recv() -> dict:
        line = proc.stdout.readline()
        assert line, "EOF waiting for MCP response"
        return json.loads(line)

    try:
        send(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {
                    "protocolVersion": "2024-11-05",
                    "capabilities": {},
                    "clientInfo": {"name": "pytest", "version": "1.0"},
                },
            }
        )
        init_res = recv()
        assert init_res["result"]["serverInfo"]["name"] == "wavector_mcp"

        send({"jsonrpc": "2.0", "method": "notifications/initialized"})

        send({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}})
        tools_res = recv()
        tool_names = {t["name"] for t in tools_res["result"]["tools"]}
        assert tool_names == {
            "vector_list",
            "search",
            "memory_search",
            "annotation_add",
            "annotation_resolve",
            "memory_feedback",
            "memory_link",
            "memory_links",
            "memory_extract",
            "memory_attach",
            "memory_search_image",
            "memory_vl_probe",
            "memory_ingest",
            "memory_claim",
            "memory_release",
            "memory_audit",
            "memory_bind",
            "memory_review",
            "memory_health",
            "memory_recall",
            "handoff_export",
            "handoff_import",
            "code_index_rebuild",
            "memory_add",
            "memory_update",
            "memory_delete",
            "memory_get",
            "memory_list",
            "memory_dossier_get",
            "memory_get_tail_context",
            "eval_run",
            "code_search",
            "code_replace",
            "code_find_references",
            "code_impact",
            "code_graph_stats",
            "code_index_build",
            "code_index_sync_files",
            "code_index_stats",
            "code_index_delete",
        }

        send(
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {"name": "code_index_stats", "arguments": {}},
            }
        )
        stats_res = recv()
        assert stats_res["result"].get("isError") is False
        structured = stats_res["result"]["structuredContent"]
        assert structured["total_files"] == 0
        assert structured["total_chunks"] == 0
        # middleware 在工具输出尾部自动附使用铁律（标记来自单一真相源）。
        from wavector.usage_rule import REMINDER_MARKER

        tail_text = stats_res["result"]["content"][-1].get("text", "")
        assert REMINDER_MARKER in tail_text

        send(
            {
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {
                    "name": "code_index_build",
                    "arguments": {"root": str(tmp_path / "does_not_exist")},
                },
            }
        )
        bad_build = recv()
        assert bad_build["result"]["structuredContent"]["success"] is False
    finally:
        proc.stdin.close()
        rc = proc.wait(timeout=10)
        assert rc == 0


async def test_mcp_tool_handlers_with_fake_embedder(
    tmp_path: Path, tool: VectorTool, monkeypatch
) -> None:
    monkeypatch.setattr(mcp_server, "_tool", tool)

    add_res = await mcp_server.memory_add("C", "规范", "保持目录干净", author="e2e-agent", project="Demo")
    assert add_res["success"]
    listed = await mcp_server.memory_list(layer="C", project="Demo")
    assert len(listed) == 1
    got = await mcp_server.memory_get(add_res["id"])
    assert got is not None and got["title"] == "规范"

    repo = tmp_path / "sample_repo"
    repo.mkdir()
    (repo / "handler.py").write_text(
        "def process_webhook_event(sig: str) -> bool:\n    return len(sig) > 0\n",
        encoding="utf-8",
    )
    b_res = await mcp_server.code_index_build(str(repo), project="Sample")
    assert b_res["files"] == 1

    hits = await mcp_server.code_search("process_webhook_event", project="Sample")
    assert hits and hits[0]["path"] == "handler.py"

    # Path traversal via MCP returns structured error without crashing.
    esc = await mcp_server.code_index_sync_files("Sample", ["../escape.py"])
    assert esc["success"] is False
    assert "escapes" in esc["error"]

    del_res = await mcp_server.code_index_delete("Sample")
    assert del_res["success"] is True


async def test_vector_list_lists_all_tools_with_cautions() -> None:
    """vector_list 动态列出全部工具，并带注意事项/工作流/提醒。"""
    result = await mcp_server.vector_list()
    names = {t["name"] for t in result["tools"]}
    assert result["tool_count"] == len(result["tools"])
    assert "vector_list" in names
    assert "search" in names and "code_search" in names
    assert result["cautions"] and result["recommended_workflow"]
    assert result["layers"]["C"].startswith("Project-specific knowledge")
    from wavector.usage_rule import REMINDER_MARKER

    assert REMINDER_MARKER in result["reminder"]


async def test_tail_reminder_middleware_appends_once_and_is_idempotent() -> None:
    """middleware 把铁律追加到工具输出尾部，且带标记幂等去重。"""
    from types import SimpleNamespace

    from mcp.types import CallToolResult, TextContent

    from wavector.usage_rule import REMINDER_MARKER, TOOL_USAGE_RULE

    mw = mcp_server.TailReminderMiddleware()

    async def call_next(_ctx: object) -> CallToolResult:
        return CallToolResult(content=[TextContent(type="text", text="原始结果")])

    ctx = SimpleNamespace(method="tools/call")
    first = await mw(ctx, call_next)
    texts = [b.text for b in first.content if isinstance(b, TextContent)]
    assert texts[0] == "原始结果"
    assert texts[-1] == TOOL_USAGE_RULE
    assert sum(REMINDER_MARKER in t for t in texts) == 1

    # 已带标记的输出（拿第一次结果再过一次）不应重复拼。
    async def call_next2(_ctx: object) -> CallToolResult:
        return first

    second = await mw(ctx, call_next2)
    texts2 = [b.text for b in second.content if isinstance(b, TextContent)]
    assert sum(REMINDER_MARKER in t for t in texts2) == 1

    # 非 tools/call 事件不应被改动。
    async def call_next3(_ctx: object) -> CallToolResult:
        return CallToolResult(content=[TextContent(type="text", text="原始结果")])

    non_tool = await mw(SimpleNamespace(method="tools/list"), call_next3)
    assert len(non_tool.content) == 1
