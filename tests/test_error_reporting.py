"""Failure-reporting contract: every tool failure must be actionable.

The MCP SDK hides the text of an unexpected exception, so the model used to see
a bare "Error executing tool memory_add". These tests pin the replacement: a
structured payload (or an anticipated tool error) that names the cause, the
exception type and the concrete fix.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Sequence

import numpy as np
import pytest

from wavector import VectorTool, mcp_server
from wavector.config import Config
from wavector.embeddings import OllamaEmbedder
from wavector.errors import (
    ConfigurationError,
    EmbeddingBackendError,
    describe_failure,
    failure_message,
)


class UnreachableEmbedder:
    """Embedder whose backend is not running - the Glama / cloud deployment case."""

    async def embed(self, texts: Sequence[str]) -> list[np.ndarray]:
        raise EmbeddingBackendError(
            "embedding backend unreachable at http://127.0.0.1:11434 "
            "(model 'bge-m3:latest') after 4 attempts: ConnectError: refused",
            hint="Start the embedding backend (`ollama serve`) or set WAVECTOR_OLLAMA_URL.",
        )

    async def embed_one(self, text: str) -> np.ndarray:
        raise EmbeddingBackendError(
            "embedding backend unreachable at http://127.0.0.1:11434 "
            "(model 'bge-m3:latest') after 4 attempts: ConnectError: refused",
            hint="Start the embedding backend (`ollama serve`) or set WAVECTOR_OLLAMA_URL.",
        )


class CrashingEmbedder:
    """Embedder that fails in a way nobody predicted."""

    async def embed(self, texts: Sequence[str]) -> list[np.ndarray]:
        raise RuntimeError("boom")

    async def embed_one(self, text: str) -> np.ndarray:
        raise RuntimeError("boom")


def _tool_with(tmp_path: Path, embedder: object) -> VectorTool:
    cfg = Config(data_dir=tmp_path)
    vt = VectorTool(config=cfg, embedder=embedder)  # type: ignore[arg-type]
    vt.init_all()
    return vt


async def test_dict_tool_failure_returns_structured_payload(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setattr(mcp_server, "_tool", _tool_with(tmp_path, UnreachableEmbedder()))

    result = await mcp_server.memory_add(
        "C", "标题", "内容", author="tester", project="Demo"
    )

    assert result["success"] is False
    assert result["error_type"] == "EmbeddingBackendError"
    assert "unreachable" in result["error"]
    assert "bge-m3:latest" in result["error"]
    assert "ollama serve" in result["hint"]


async def test_list_tool_failure_raises_actionable_tool_error(
    tmp_path: Path, monkeypatch
) -> None:
    """List-returning tools cannot carry a payload, so they raise an anticipated error."""
    from mcp.server.mcpserver.exceptions import ToolError

    monkeypatch.setattr(mcp_server, "_tool", _tool_with(tmp_path, UnreachableEmbedder()))

    with pytest.raises(ToolError) as excinfo:
        await mcp_server.memory_search("anything")

    message = str(excinfo.value)
    assert "EmbeddingBackendError" in message
    assert "Hint:" in message
    assert "ollama serve" in message


async def test_unpredicted_failure_still_reports_type_and_hint(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setattr(mcp_server, "_tool", _tool_with(tmp_path, CrashingEmbedder()))

    result = await mcp_server.memory_add(
        "C", "标题", "内容", author="tester", project="Demo"
    )

    assert result["success"] is False
    assert result["error_type"] == "RuntimeError"
    assert "boom" in result["error"]
    assert result["hint"]


async def test_missing_embed_model_is_a_clean_configuration_error(
    tmp_path: Path, monkeypatch
) -> None:
    """An empty WAVECTOR_EMBED_MODEL is named, not sent to the backend."""
    monkeypatch.setenv("WAVECTOR_EMBED_MODEL", "")
    cfg = Config(data_dir=tmp_path)

    issue = cfg.embedding_issue()
    assert issue is not None
    assert issue[0] == "WAVECTOR_EMBED_MODEL is not configured"
    assert "ollama pull" in issue[1]

    embedder = OllamaEmbedder(base_url=cfg.ollama_base_url, model=cfg.embedding_model)
    with pytest.raises(ConfigurationError) as excinfo:
        await embedder.embed(["hello"])
    assert "WAVECTOR_EMBED_MODEL is not configured" in str(excinfo.value)


async def test_missing_backend_url_is_a_clean_configuration_error(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setenv("WAVECTOR_OLLAMA_URL", "")
    cfg = Config(data_dir=tmp_path)

    issue = cfg.embedding_issue()
    assert issue is not None
    assert issue[0] == "WAVECTOR_OLLAMA_URL is not configured"


async def test_unreachable_backend_error_names_url_and_model() -> None:
    """The transport failure says which endpoint and which model failed."""
    embedder = OllamaEmbedder(base_url="http://127.0.0.1:9", model="bge-m3:latest")

    with pytest.raises(EmbeddingBackendError) as excinfo:
        await embedder.embed(["hello"])

    error = str(excinfo.value)
    assert "http://127.0.0.1:9" in error
    assert "bge-m3:latest" in error
    assert excinfo.value.hint


async def test_health_probe_reports_unreachable_backend() -> None:
    embedder = OllamaEmbedder(base_url="http://127.0.0.1:9", model="bge-m3:latest")

    status = await embedder.health()

    assert status["reachable"] is False
    assert status["configured"] is True
    assert "127.0.0.1:9" in status["detail"]
    assert status["hint"]


async def test_memory_health_reports_embedder_status(
    tmp_path: Path, monkeypatch
) -> None:
    """memory_health explains an empty store instead of leaving it to be guessed."""
    monkeypatch.setattr(mcp_server, "_tool", _tool_with(tmp_path, UnreachableEmbedder()))

    health = await mcp_server.memory_health()

    embedder = health["embedder"]
    assert embedder["configured"] is True
    assert embedder["model"] == "bge-m3:latest"
    assert "reachable" in embedder


async def test_optional_capabilities_use_the_same_contract(
    tool: VectorTool, monkeypatch
) -> None:
    """An unconfigured optional capability reports like every other failure."""
    monkeypatch.setattr(mcp_server, "_tool", tool)

    vl = await mcp_server.memory_vl_probe("a.png", "b.png")
    assert vl["success"] is False
    assert vl["error_type"] == "ConfigurationError"
    assert "WAVECTOR_VL_EMBED_MODEL" in vl["error"]
    assert vl["hint"]

    extract = await mcp_server.memory_extract("some text", author="tester")
    assert extract["success"] is False
    assert extract["error_type"] == "ConfigurationError"
    assert "WAVECTOR_CHAT_URL" in extract["error"]
    assert extract["hint"]


def test_describe_failure_shape_is_stable() -> None:
    payload = describe_failure(ValueError("bad input"))

    assert payload["success"] is False
    assert payload["error"] == "bad input"
    assert payload["error_type"] == "ValueError"
    assert payload["hint"]
    assert "error_type=ValueError" in failure_message(payload)


def test_describe_failure_unwraps_the_root_cause() -> None:
    try:
        try:
            raise OSError("disk on fire")
        except OSError as exc:
            raise EmbeddingBackendError("embedding failed", hint="check the backend") from exc
    except EmbeddingBackendError as exc:
        payload = describe_failure(exc)

    assert payload["error_type"] == "EmbeddingBackendError"
    assert payload["cause"] == "OSError: disk on fire"
    assert payload["hint"] == "check the backend"


def _stdio_roundtrip(env_overrides: dict[str, str], tool: str, arguments: dict) -> dict:
    """Call one tool over a real stdio MCP session and return the raw result."""
    env = os.environ.copy()
    env.update(env_overrides)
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
        recv()
        send({"jsonrpc": "2.0", "method": "notifications/initialized"})
        send(
            {
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {"name": tool, "arguments": arguments},
            }
        )
        return recv()
    finally:
        proc.stdin.close()
        proc.wait(timeout=10)


def test_stdio_session_reports_the_missing_model_by_name(tmp_path: Path) -> None:
    """End to end: the model sees why the write failed, not 'Error executing tool X'."""
    res = _stdio_roundtrip(
        {
            "WAVECTOR_DATA_DIR": str(tmp_path),
            "WAVECTOR_EMBED_MODEL": "",
        },
        "memory_add",
        {
            "layer": "C",
            "title": "标题",
            "content": "内容",
            "author": "tester",
            "project": "Demo",
        },
    )

    structured = res["result"]["structuredContent"]
    assert structured["success"] is False
    assert "WAVECTOR_EMBED_MODEL is not configured" in structured["error"]
    assert structured["error_type"] == "ConfigurationError"
    assert structured["hint"]


def test_stdio_session_reports_an_unreachable_backend(tmp_path: Path) -> None:
    """The transport failure names the endpoint, the model and the fix."""
    res = _stdio_roundtrip(
        {
            "WAVECTOR_DATA_DIR": str(tmp_path),
            "WAVECTOR_OLLAMA_URL": "http://127.0.0.1:9",
        },
        "memory_add",
        {
            "layer": "C",
            "title": "标题",
            "content": "内容",
            "author": "tester",
            "project": "Demo",
        },
    )

    structured = res["result"]["structuredContent"]
    assert structured["success"] is False
    assert structured["error_type"] == "EmbeddingBackendError"
    assert "127.0.0.1:9" in structured["error"]
    assert "bge-m3:latest" in structured["error"]
    assert "ollama serve" in structured["hint"]


def test_cli_doctor_reports_the_embedding_backend(tmp_path: Path) -> None:
    """`wavector doctor` explains a broken setup without an MCP client."""
    from wavector.cli import main

    env = {
        "WAVECTOR_DATA_DIR": str(tmp_path),
        "WAVECTOR_OLLAMA_URL": "http://127.0.0.1:9",
    }
    with pytest.MonkeyPatch.context() as mp:
        for key, value in env.items():
            mp.setenv(key, value)
        main(["doctor"])


def test_cli_reports_a_clean_error_instead_of_a_traceback(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from wavector.cli import main

    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("WAVECTOR_DATA_DIR", str(tmp_path))
        mp.setenv("WAVECTOR_OLLAMA_URL", "http://127.0.0.1:9")
        with pytest.raises(SystemExit) as excinfo:
            main(["memory", "search", "anything"])

    assert excinfo.value.code == 1
    captured = capsys.readouterr()
    payload = json.loads(captured.err)
    assert payload["success"] is False
    assert payload["error_type"] == "EmbeddingBackendError"
    assert "127.0.0.1:9" in payload["error"]
    assert payload["hint"]
    assert "Traceback" not in captured.err
