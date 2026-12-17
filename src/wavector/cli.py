"""Unified CLI for wavector."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

from wavector import VectorTool
from wavector.code_index.verify import verify_project
from wavector.config import Config
from wavector.daemon import IndexDaemon
from wavector.errors import WavectorError, describe_failure
from wavector.eval import load_tasks, run_eval
from wavector.backup import backup, restore
from wavector.mcp_server import main as run_mcp_server


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="wavector",
        description="Local vector retrieval: layered memory and multi-project semantic code index",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("mcp", help="Run the MCP stdio server")

    sub.add_parser(
        "doctor",
        help="Diagnose the local setup: paths, embedding backend, store state",
    )

    p_idx = sub.add_parser("index", help="Build or update a project code index")
    p_idx.add_argument("root", type=Path, help="Project root directory")
    p_idx.add_argument("--project", default=None, help="Project identifier (default: directory name)")
    p_idx.add_argument("--full", action="store_true", help="Rebuild the project index from scratch")

    p_search = sub.add_parser("search", help="Hybrid BM25 + vector search over indexed code")
    p_search.add_argument("query", help="Search query")
    p_search.add_argument("--project", default=None, help="Restrict results to a project")
    p_search.add_argument("--path", default=None, help="Filter by relative path substring")
    p_search.add_argument("--lang", default=None, help="Filter by language/extension (e.g. rs, vue)")
    p_search.add_argument("--top-k", type=int, default=8, help="Maximum number of results")
    p_search.add_argument("--no-vector", action="store_true", help="Disable the vector recall branch")
    p_search.add_argument("--no-sync", action="store_true", help="Skip pre-search disk synchronization")
    p_search.add_argument("--json", action="store_true", help="Print raw JSON")

    p_daemon = sub.add_parser(
        "daemon", help="Run the standalone index daemon (no MCP/agent needed)"
    )
    daemon_sub = p_daemon.add_subparsers(dest="daemon_cmd", required=True)
    daemon_sub.add_parser("run", help="Run continuously with layered polling")
    daemon_sub.add_parser("once", help="Run one full sweep and exit")
    daemon_sub.add_parser("status", help="Print the latest daemon status JSON")

    p_verify = sub.add_parser("verify", help="Audit the index against the working tree")
    p_verify.add_argument("--project", default=None, help="Verify only one project")
    p_verify.add_argument("--fix", action="store_true", help="Repair detected drift")

    p_stats = sub.add_parser("stats", help="Show code-index statistics")
    p_stats.add_argument("--project", default=None, help="Optional project name")

    p_mem = sub.add_parser("memory", help="Manage layered memories")
    mem_sub = p_mem.add_subparsers(dest="mem_cmd", required=True)

    p_mem_list = mem_sub.add_parser("list", help="List memories")
    p_mem_list.add_argument("--layer", default=None, choices=["A", "B", "C", "P", "IMPORTANT"])
    p_mem_list.add_argument("--project", default=None)

    p_mem_search = mem_sub.add_parser("search", help="Semantic search memories")
    p_mem_search.add_argument("query")
    p_mem_search.add_argument("--layer", default=None, choices=["A", "B", "C", "P", "IMPORTANT"])
    p_mem_search.add_argument("--project", default=None)
    p_mem_search.add_argument("--top-k", type=int, default=5)

    p_eval = sub.add_parser("eval", help="Run a held-out retrieval evaluation")
    p_eval.add_argument("tasks", type=Path, help="JSON task set path")
    p_eval.add_argument("--top-k", type=int, default=5, help="Results per task")
    p_eval.add_argument("--json", action="store_true", help="Print the raw JSON report")

    p_backup = sub.add_parser("backup", help="Pack the whole data dir into one archive")
    p_backup.add_argument("output", type=Path, help="Archive path (.tar.gz)")
    p_restore = sub.add_parser("restore", help="Restore data from an archive")
    p_restore.add_argument("archive", type=Path, help="Archive path")
    p_restore.add_argument("--force", action="store_true", help="Overwrite existing databases")

    return parser


def main(argv: list[str] | None = None) -> None:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.cmd == "mcp":
        run_mcp_server()
        return

    if args.cmd == "daemon" and args.daemon_cmd == "status":
        status_path = Config().data_dir / "daemon-status.json"
        if status_path.exists():
            print(status_path.read_text(encoding="utf-8"))
        else:
            print(
                json.dumps(
                    {"error": "daemon has not run yet", "status_path": str(status_path)}
                )
            )
        return

    if args.cmd in ("backup", "restore"):
        cfg = Config()
        if args.cmd == "backup":
            report = backup(cfg.data_dir, args.output)
        else:
            report = restore(args.archive, cfg.data_dir, force=args.force)
        print(json.dumps(report, ensure_ascii=False, indent=2, default=str))
        return

    tool = VectorTool(Config())
    tool.init_all()

    try:
        _dispatch(args, tool)
    except WavectorError as exc:
        payload = describe_failure(exc)
        print(
            json.dumps({"success": False, **payload}, ensure_ascii=False, indent=2),
            file=sys.stderr,
        )
        raise SystemExit(1) from None


def _dispatch(args: argparse.Namespace, tool: VectorTool) -> None:
    """Run one CLI command."""
    if args.cmd == "doctor":
        report = {
            "data_dir": str(tool.config.data_dir),
            "memory_db": str(tool.config.memory_db_path),
            "code_index_db": str(tool.config.code_index_db_path),
            "embedder": asyncio.run(tool.embedder_status()),
            "memory": tool.memory.memory_health(),
            "code_index": tool.code_index.stats(),
        }
        print(json.dumps(report, ensure_ascii=False, indent=2, default=str))
        return
    if args.cmd == "index":
        res = asyncio.run(
            tool.build_code_index(
                root=args.root,
                project=args.project,
                incremental=not args.full,
            )
        )
        print(
            f"索引完成 [{res['project']}]: files={res['files']} "
            f"updated={res['updated_files']} unchanged={res['unchanged_files']} "
            f"removed={res['removed_files']} chunks={res['chunks']} skipped={res['skipped']}"
        )
    elif args.cmd == "search":
        results = asyncio.run(
            tool.search_code(
                query=args.query,
                project=args.project,
                path_filter=args.path,
                language=args.lang,
                top_k=args.top_k,
                use_vector=not args.no_vector,
                auto_sync=not args.no_sync,
            )
        )
        if args.json:
            print(json.dumps(results, ensure_ascii=False, indent=2))
            return
        if not results:
            print("无匹配结果")
            return
        for item in results:
            sym = f" [{item['symbol']}]" if item["symbol"] else ""
            loc = f"{item['project']}:{item['path']}:{item['start_line']}-{item['end_line']}"
            print(
                f"{item['score']:.5f}  {loc}{sym} "
                f"(bm25={item['bm25_rank']}, vec={item['vector_rank']})"
            )
            preview = item["content"][:180].replace("\n", " ")
            print(f"    {preview}")
    elif args.cmd == "daemon":
        daemon = IndexDaemon(tool)
        if args.daemon_cmd == "once":
            res = asyncio.run(daemon.run_once())
            print(json.dumps(res, ensure_ascii=False, indent=2, default=str))
        elif args.daemon_cmd == "run":
            asyncio.run(daemon.run_forever())
    elif args.cmd == "verify":
        projects = (
            [args.project] if args.project else tool.code_index.list_projects()
        )
        reports = [
            asyncio.run(verify_project(tool.code_index, proj, fix=args.fix))
            for proj in projects
        ]
        print(json.dumps(reports, ensure_ascii=False, indent=2, default=str))
        if any(not r.get("clean", False) for r in reports):
            raise SystemExit(1)
    elif args.cmd == "stats":
        print(json.dumps(tool.code_index.stats(project=args.project), ensure_ascii=False, indent=2))
    elif args.cmd == "eval":
        report = asyncio.run(run_eval(tool, load_tasks(args.tasks), top_k=args.top_k))
        if args.json:
            print(json.dumps(report, ensure_ascii=False, indent=2))
        else:
            print(
                f"tasks={report['tasks']} recall@{args.top_k}={report['recall_at_k']} "
                f"mrr={report['mrr']} avg_ms={report['avg_latency_ms']} "
                f"approx_tokens={report['approx_tokens']}"
            )
    elif args.cmd == "memory":
        if args.mem_cmd == "list":
            rows = tool.memory.list(layer=args.layer, project=args.project)
            for m in rows:
                proj = f" project={m['project']}" if m["project"] else ""
                print(f"[{m['layer']}] id={m['id']}{proj} | {m['title']}")
        elif args.mem_cmd == "search":
            rows = asyncio.run(
                tool.memory.search(
                    query=args.query,
                    layer=args.layer,
                    project=args.project,
                    top_k=args.top_k,
                )
            )
            for m in rows:
                print(f"[{m['layer']}] id={m['id']} sim={m['similarity']:.4f} | {m['title']}")
                print(f"    {m['content'][:160].replace(chr(10), ' ')}")


if __name__ == "__main__":
    main()
