"""Tests for the held-out retrieval evaluation harness."""

from __future__ import annotations

import json
from pathlib import Path

from wavector import VectorTool
from wavector.eval import load_tasks, run_eval


async def test_eval_harness_reports_recall_and_mrr(
    tool: VectorTool, tmp_path: Path
) -> None:
    repo = tmp_path / "evalrepo"
    repo.mkdir()
    (repo / "auth.py").write_text(
        "def verify_token():\n    return 'ok'\n", encoding="utf-8"
    )
    (repo / "other.py").write_text("def ping():\n    return 1\n", encoding="utf-8")
    await tool.build_code_index(repo, project="evalrepo")

    tasks_path = tmp_path / "tasks.json"
    tasks_path.write_text(
        json.dumps(
            [
                {
                    "query": "verify_token",
                    "project": "evalrepo",
                    "kind": "code",
                    "expect_paths": ["auth.py"],
                    "expect_symbols": ["verify_token"],
                }
            ]
        ),
        encoding="utf-8",
    )
    report = await run_eval(tool, load_tasks(tasks_path), top_k=3)
    assert report["tasks"] == 1
    assert report["recall_at_k"] == 1.0
    assert report["mrr"] == 1.0
    assert report["approx_tokens"] > 0
    assert report["results"][0]["matched_rank"] == 1
