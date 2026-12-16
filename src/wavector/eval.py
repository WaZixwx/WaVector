"""Small held-out retrieval evaluation harness.

A task set is a JSON list of objects:
  {"query": "...", "project": "MyRepo", "expect_paths": ["src/auth.py"],
   "expect_symbols": ["verify_token"], "kind": "code"}

For memory tasks use `kind: "memory"` and `expect_text: ["JWT is used"]`.
The harness reports Recall@K, MRR and an approximate token cost, so retrieval
changes can be judged with evidence instead of impressions.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence


@dataclass(slots=True)
class EvalTask:
    query: str
    project: str | None = None
    kind: str = "code"
    expect_paths: list[str] = field(default_factory=list)
    expect_symbols: list[str] = field(default_factory=list)
    expect_text: list[str] = field(default_factory=list)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "EvalTask":
        query = str(raw.get("query") or "").strip()
        if not query:
            raise ValueError("eval task requires a non-empty query")
        return cls(
            query=query,
            project=raw.get("project"),
            kind=str(raw.get("kind") or "code").lower(),
            expect_paths=[str(p) for p in raw.get("expect_paths") or []],
            expect_symbols=[str(s) for s in raw.get("expect_symbols") or []],
            expect_text=[str(t) for t in raw.get("expect_text") or []],
        )


def load_tasks(path: str | Path) -> list[EvalTask]:
    """Load a JSON task set from disk."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError("eval task file must contain a JSON list")
    return [EvalTask.from_dict(item) for item in raw if isinstance(item, dict)]


async def run_eval(
    tool: Any,
    tasks: Sequence[EvalTask],
    top_k: int = 5,
) -> dict[str, Any]:
    """Run the task set and return aggregate retrieval metrics."""
    results: list[dict[str, Any]] = []
    total_latency = 0.0
    total_tokens = 0

    for task in tasks:
        started = time.monotonic()
        if task.kind == "memory":
            hits = await tool.memory.search(
                task.query, project=task.project, top_k=top_k, min_similarity=0.0
            )
            texts = [f"{h.get('title', '')}\n{h.get('content', '')}" for h in hits]
        else:
            hits = await tool.search_code(
                task.query, project=task.project, top_k=top_k
            )
            texts = [str(h.get("content", "")) for h in hits]

        matched_rank: int | None = None
        for rank, text in enumerate(texts, 1):
            hit = hits[rank - 1]
            path_ok = any(
                expected in str(hit.get("path", "")) for expected in task.expect_paths
            )
            symbol_ok = any(
                expected == str(hit.get("symbol") or "")
                for expected in task.expect_symbols
            )
            text_ok = any(expected in text for expected in task.expect_text)
            if path_ok or symbol_ok or text_ok:
                matched_rank = rank
                break

        latency = time.monotonic() - started
        total_latency += latency
        total_tokens += sum(len(t) // 4 for t in texts)
        results.append(
            {
                "query": task.query,
                "project": task.project,
                "kind": task.kind,
                "matched_rank": matched_rank,
                "hits": len(hits),
                "latency_ms": round(latency * 1000, 1),
            }
        )

    hits_at_k = sum(1 for r in results if r["matched_rank"] is not None)
    mrr = sum(
        1.0 / r["matched_rank"] for r in results if r["matched_rank"] is not None
    )
    count = len(results)
    return {
        "tasks": count,
        "top_k": top_k,
        "recall_at_k": round(hits_at_k / count, 4) if count else 0.0,
        "mrr": round(mrr / count, 4) if count else 0.0,
        "avg_latency_ms": round(total_latency * 1000 / count, 1) if count else 0.0,
        "approx_tokens": total_tokens,
        "results": results,
    }
