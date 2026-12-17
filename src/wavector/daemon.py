"""Independent, self-contained code-index daemon.

Starts no MCP server and depends on no agent session. Project roots come from
the ``projects`` table (the single source of truth). Polling is the authority:
inotify-style events can be lost on editor atomic saves, service restarts and
WSL drvfs, while polling self-heals after any downtime.

Three layers:
  L1 fast sweep    (seconds): (mtime, ctime, size) delta -> sync_files
  L2 deep sweep    (minute):  full sha256 reconciliation -> catches mtime-preserving rewrites
  L3 governance    (daily):   embedding cache prune + status file
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import signal
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from wavector import VectorTool
from wavector.config import Config
from wavector.errors import describe_failure, failure_message

logger = logging.getLogger("wavector.daemon")


def _utcnow() -> str:
    return datetime.now(timezone.utc).isoformat()


class IndexDaemon:
    """Keeps every registered project's code index fresh, standalone."""

    def __init__(self, tool: VectorTool, config: Config | None = None) -> None:
        self.tool = tool
        self.config = config or tool.config
        self.status_path = self.config.data_dir / "daemon-status.json"
        self._running = False
        self._started_at = _utcnow()
        self._last_sweep: str | None = None
        self._sweep_count = 0
        self._last_error: str | None = None
        self._per_project: dict[str, Any] = {}

    def _write_status(self) -> None:
        payload = {
            "pid": os.getpid(),
            "started_at": self._started_at,
            "last_sweep": self._last_sweep,
            "sweep_count": self._sweep_count,
            "per_project": self._per_project,
            "last_error": self._last_error,
        }
        self.status_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.status_path.with_name(self.status_path.name + ".tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, self.status_path)

    async def sweep_fast(self) -> dict[str, Any]:
        results: dict[str, Any] = {}
        for proj in self.tool.code_index.list_projects():
            try:
                results[proj] = await self.tool.code_index.auto_sync_project(proj)
            except Exception as exc:  # one project must not stop the others
                logger.exception("fast sweep failed for project %s", proj)
                results[proj] = {"error": str(exc)}
                self._last_error = f"{proj}: {failure_message(describe_failure(exc))}"
        return results

    async def sweep_deep(self) -> dict[str, Any]:
        results: dict[str, Any] = {}
        for proj in self.tool.code_index.list_projects():
            try:
                results[proj] = await self.tool.code_index.reconcile_hashes(proj)
            except Exception as exc:
                logger.exception("deep sweep failed for project %s", proj)
                results[proj] = {"error": str(exc)}
                self._last_error = f"{proj}: {failure_message(describe_failure(exc))}"
        try:
            results["__memory_bindings__"] = self.tool.memory.reconcile_bindings(
                self.tool.code_index
            )
        except Exception as exc:
            logger.exception("memory binding reconciliation failed")
            results["__memory_bindings__"] = {"error": str(exc)}
            self._last_error = f"memory bindings: {failure_message(describe_failure(exc))}"
        return results

    async def governance(self) -> dict[str, Any]:
        try:
            return await self.tool.code_index.prune_cache(
                self.config.cache_max_rows, self.config.cache_ttl_days
            )
        except Exception as exc:
            logger.exception("cache governance failed")
            self._last_error = f"governance: {failure_message(describe_failure(exc))}"
            return {"error": str(exc)}

    async def run_once(self) -> dict[str, Any]:
        """One complete pass (fast + deep + governance); used by CLI/CI."""
        fast = await self.sweep_fast()
        deep = await self.sweep_deep()
        gov = await self.governance()
        self._per_project = {
            proj: {"fast": fast.get(proj), "deep": deep.get(proj)}
            for proj in set(fast) | set(deep)
        }
        self._per_project["__governance__"] = gov
        self._sweep_count += 1
        self._last_sweep = _utcnow()
        self._write_status()
        logger.info("one-shot sweep complete: %s", self._per_project)
        return self._per_project

    def _stop(self) -> None:
        logger.info("shutdown signal received")
        self._running = False

    async def run_forever(self) -> None:
        """Long-running loop with graceful SIGTERM/SIGINT handling."""
        self._running = True
        self._write_status()
        loop = asyncio.get_running_loop()
        for sig in (signal.SIGTERM, signal.SIGINT):
            try:
                loop.add_signal_handler(sig, self._stop)
            except NotImplementedError:  # Windows
                pass

        last_fast = last_deep = last_gov = 0.0
        fast_every = self.config.daemon_interval_sec
        deep_every = self.config.daemon_hash_interval_sec
        gov_every = self.config.daemon_governance_sec
        logger.info(
            "daemon started: fast=%.1fs deep=%.1fs governance=%.1fs",
            fast_every, deep_every, gov_every,
        )
        try:
            while self._running:
                now = time.monotonic()
                did_work = False
                if now - last_fast >= fast_every:
                    self._per_project = await self.sweep_fast()
                    last_fast = now
                    did_work = True
                if now - last_deep >= deep_every:
                    deep = await self.sweep_deep()
                    for proj, res in deep.items():
                        entry = self._per_project.setdefault(proj, {})
                        entry["deep"] = res
                    last_deep = now
                    did_work = True
                if now - last_gov >= gov_every:
                    self._per_project["__governance__"] = await self.governance()
                    last_gov = now
                    did_work = True
                if did_work:
                    self._sweep_count += 1
                    self._last_sweep = _utcnow()
                    self._write_status()
                await asyncio.sleep(1.0)  # tick; does not block signals
        finally:
            await self.tool.aclose()
            self._write_status()
            logger.info("daemon stopped")
