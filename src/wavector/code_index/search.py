"""Hybrid BM25 + dense vector code search with RRF fusion."""

from __future__ import annotations

import json
import logging
import re
import sqlite3
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from wavector.code_index.graph import pagerank
from wavector.code_index.store import CodeIndex

logger = logging.getLogger(__name__)

# Generic bilingual software engineering synonyms (strictly project-agnostic).
DEFAULT_SYNONYMS: dict[str, tuple[str, ...]] = {
    "鉴权": ("auth", "authenticate", "authorization", "jwt", "token", "session", "login"),
    "认证": ("auth", "login", "oauth", "totp", "2fa", "verify", "session"),
    "权限": ("permission", "role", "rbac", "policy", "guard", "acl", "admin"),
    "路由": ("router", "route", "navigation", "redirect", "guard", "middleware"),
    "缓存": ("cache", "redis", "ttl", "lru", "invalidate", "memo"),
    "数据库": ("database", "sql", "postgres", "sqlite", "migration", "query", "pool"),
    "上传": ("upload", "multipart", "storage", "file", "mime", "presign"),
    "加密": ("encrypt", "decrypt", "cipher", "aes", "hmac", "hash", "keyring"),
    "队列": ("queue", "mq", "stream", "worker", "consumer", "broker", "job"),
    "长连接": ("websocket", "ws", "socket", "stream", "heartbeat", "reconnect"),
    "推送": ("notification", "push", "broadcast", "sse", "event", "dispatch"),
    "限流": ("rate_limit", "ratelimit", "throttle", "burst", "quota", "429"),
    "弹窗": ("modal", "dialog", "popup", "drawer", "overlay"),
    "菜单": ("menu", "context_menu", "dropdown", "submenu", "popover"),
    "日志": ("log", "logger", "tracing", "audit", "telemetry"),
    "配置": ("config", "settings", "env", "dotenv", "options"),
    "测试": ("test", "spec", "assert", "mock", "fixture", "e2e"),
    "搜索": ("search", "query", "bm25", "fts", "vector", "embedding", "index"),
    "支付": ("payment", "checkout", "order", "billing", "webhook", "invoice"),
    "部署": ("deploy", "docker", "nginx", "systemd", "ci", "script"),
    "样式": ("css", "scss", "token", "theme", "layout", "responsive"),
    "地图": ("map", "geo", "location", "coordinate", "tile", "marker"),
    "音视频": ("webrtc", "sfu", "audio", "video", "media", "stream"),
}

_FTS_STRIP = re.compile(r'["*\(\):\-\[\]{}^~+<>/\\|@#$%&!=?,.;\'`]+')
_RRF_K = 60
# Channelized RRF weights: filename hits are far more precise than a generic
# lexical or semantic hit when an agent already knows the entry point.
_CHANNEL_WEIGHTS = {"path": 1.5, "symbol": 1.2, "graph": 1.0}


def _escape_like(value: str) -> str:
    return value.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def _load_project_synonyms(root: Path | None) -> dict[str, tuple[str, ...]]:
    if root is None:
        return {}
    cfg_file = root / ".wamemory.json"
    if not cfg_file.is_file():
        return {}
    try:
        data = json.loads(cfg_file.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    raw_syn = data.get("synonyms")
    if not isinstance(raw_syn, dict):
        return {}
    out: dict[str, tuple[str, ...]] = {}
    for k, vals in raw_syn.items():
        if isinstance(k, str) and isinstance(vals, list):
            out[k] = tuple(str(v) for v in vals if str(v).strip())
    return out


def expand_query(
    query: str,
    extra_synonyms: Mapping[str, Sequence[str]] | None = None,
) -> tuple[str, list[str]]:
    """Expand natural-language query with generic and optional project synonyms."""
    clean = query.strip()
    low = clean.lower()
    merged: dict[str, Sequence[str]] = dict(DEFAULT_SYNONYMS)
    if extra_synonyms:
        for k, vals in extra_synonyms.items():
            merged[k] = tuple(dict.fromkeys([*merged.get(k, ()), *vals]))

    expansions: list[str] = []
    for key, terms in merged.items():
        if key in clean or key.lower() in low:
            expansions.extend(terms)
    return clean, list(dict.fromkeys(expansions))


def build_fts_query(query: str, expansions: Sequence[str]) -> str | None:
    """Build a safe FTS5 MATCH query string; return None when no valid token exists."""
    cleaned = _FTS_STRIP.sub(" ", query)
    raw_words = [w.strip() for w in cleaned.split() if w.strip()]
    exp_words = [
        _FTS_STRIP.sub("", str(e)).strip()
        for e in expansions
        if _FTS_STRIP.sub("", str(e)).strip()
    ]
    terms = list(dict.fromkeys([*raw_words, *exp_words]))[:16]
    if not terms:
        return None
    return " OR ".join(f'"{t}"' for t in terms)


def _build_filters(
    project: str | None,
    path_filter: str | None,
    language: str | None,
    alias: str = "c",
) -> tuple[list[str], list[Any]]:
    clauses: list[str] = []
    params: list[Any] = []
    if project and project.strip():
        clauses.append(f"{alias}.project = ?")
        params.append(project.strip())
    if path_filter and path_filter.strip():
        clauses.append(f"{alias}.path LIKE ? ESCAPE '\\'")
        params.append(f"%{_escape_like(path_filter.strip())}%")
    if language and language.strip():
        clauses.append(f"{alias}.language = ?")
        params.append(language.strip().lower().lstrip("."))
    return clauses, params


def _read_live_snippet(
    root: Path | None,
    rel_path: str,
    start_line: int,
    end_line: int,
    context_lines: int,
    fallback_content: str,
    max_snippet_chars: int,
) -> dict[str, Any]:
    """Read fresh hit slice and surrounding context lines directly from disk."""
    safe_ctx = max(0, min(int(context_lines), 50))
    safe_start = max(1, int(start_line))
    safe_end = max(safe_start, int(end_line))

    if root is not None:
        try:
            root_resolved = root.resolve()
            candidate = root_resolved / rel_path
            if not candidate.is_symlink():
                resolved = candidate.resolve()
                if resolved.is_relative_to(root_resolved) and resolved.is_file():
                    lines = resolved.read_text(encoding="utf-8", errors="replace").splitlines()
                    if lines:
                        hit_start_idx = max(0, min(safe_start - 1, len(lines) - 1))
                        hit_end_idx = max(hit_start_idx, min(safe_end - 1, len(lines) - 1))
                        ctx_start_num = max(1, (hit_start_idx + 1) - safe_ctx)
                        ctx_end_num = min(len(lines), (hit_end_idx + 1) + safe_ctx)
                        live_content = "\n".join(lines[hit_start_idx : hit_end_idx + 1])
                        numbered = "\n".join(
                            f"{ln}: {lines[ln - 1]}"
                            for ln in range(ctx_start_num, ctx_end_num + 1)
                        )
                        return {
                            "content": live_content[:max_snippet_chars],
                            "context_start_line": ctx_start_num,
                            "context_end_line": ctx_end_num,
                            "surrounding_content": numbered[: max_snippet_chars * 3],
                            "live_from_disk": True,
                        }
        except OSError:
            pass

    fallback = fallback_content[:max_snippet_chars]
    return {
        "content": fallback,
        "context_start_line": safe_start,
        "context_end_line": safe_end,
        "surrounding_content": fallback,
        "live_from_disk": False,
    }


async def hybrid_search(
    index: CodeIndex,
    query: str,
    project: str | None = None,
    top_k: int = 8,
    path_filter: str | None = None,
    language: str | None = None,
    use_vector: bool = True,
    auto_sync: bool = True,
    context_lines: int = 8,
    extra_synonyms: Mapping[str, Sequence[str]] | None = None,
    max_snippet_chars: int = 800,
    reranker: Any | None = None,
    rerank_top_n: int = 30,
) -> list[dict[str, Any]]:
    """Run hybrid BM25 + dense vector search with RRF fusion and live disk context."""
    clean_query = query.strip()
    if not clean_query:
        raise ValueError("query must not be empty")

    safe_k = max(1, min(int(top_k), 50))
    proj_name = project.strip() if project and project.strip() else None

    if auto_sync:
        if proj_name:
            await index.auto_sync_project(proj_name)
        else:
            await index.auto_sync_all()

    index.init_db()
    proj_root = index.get_project_root(proj_name) if proj_name else None
    merged_synonyms = dict(_load_project_synonyms(proj_root))
    if extra_synonyms:
        for k, v in extra_synonyms.items():
            merged_synonyms[k] = tuple(dict.fromkeys([*merged_synonyms.get(k, ()), *v]))

    _, expansions = expand_query(clean_query, merged_synonyms)
    fts_q = build_fts_query(clean_query, expansions)

    clauses, filter_params = _build_filters(proj_name, path_filter, language, alias="c")
    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    recall_limit = max(safe_k * 4, 32)

    with index._connect() as conn:
        bm25_rows: list[tuple[int, float]] = []
        if fts_q:
            bm25_where = " AND ".join(["chunks_fts MATCH ?", *clauses])
            try:
                rows = conn.execute(
                    f"""
                    SELECT c.id, bm25(chunks_fts) AS score
                    FROM chunks_fts
                    JOIN chunks c ON c.id = chunks_fts.rowid
                    WHERE {bm25_where}
                    ORDER BY score ASC
                    LIMIT ?
                    """,
                    (fts_q, *filter_params, recall_limit),
                ).fetchall()
                bm25_rows = [(int(r["id"]), float(r["score"])) for r in rows]
            except sqlite3.OperationalError:
                bm25_rows = []

        vec_rows: list[tuple[int, float]] = []
        if use_vector:
            qv = await index.embedder.embed_one(clean_query)
            vec_where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
            candidates = conn.execute(
                f"SELECT c.id, c.embedding FROM chunks c {vec_where}",
                filter_params,
            ).fetchall()

            expected_dim = int(qv.shape[0])
            cand_ids: list[int] = []
            cand_vecs: list[np.ndarray] = []
            for row in candidates:
                blob = row["embedding"]
                if not blob:
                    continue
                vec = np.frombuffer(blob, dtype=np.float32)
                if vec.shape[0] != expected_dim:
                    continue
                cand_ids.append(int(row["id"]))
                cand_vecs.append(vec)

            if cand_vecs:
                matrix = np.stack(cand_vecs)
                sims = matrix @ qv
                if len(sims) > recall_limit:
                    top_idx = np.argpartition(sims, -recall_limit)[-recall_limit:]
                    top_idx = top_idx[np.argsort(sims[top_idx])[::-1]]
                else:
                    top_idx = np.argsort(sims)[::-1]
                vec_rows = [(cand_ids[int(i)], float(sims[int(i)])) for i in top_idx]

        # Additional evidence channels: path, symbol name and import-graph
        # centrality. Each channel is ranked on its own and fused with a
        # channel-specific weight (filename matches are disproportionately
        # precise for agents hunting a known entry point).
        terms = [t.strip('"') for t in (fts_q or "").split(" OR ") if t.strip('"')]
        meta_rows = conn.execute(
            f"SELECT c.id, c.path, c.symbol FROM chunks c {where_sql}",
            filter_params,
        ).fetchall() if terms else []

        path_rows: list[tuple[int, float]] = []
        symbol_rows: list[tuple[int, float]] = []
        for row in meta_rows:
            low_path = str(row["path"]).lower()
            low_symbol = str(row["symbol"] or "").lower()
            path_hits = sum(1 for t in terms if t.lower() in low_path)
            symbol_hits = sum(1 for t in terms if t.lower() in low_symbol)
            if path_hits:
                path_rows.append((int(row["id"]), float(path_hits)))
            if symbol_hits:
                symbol_rows.append((int(row["id"]), float(symbol_hits)))
        path_rows.sort(key=lambda pair: pair[1], reverse=True)
        symbol_rows.sort(key=lambda pair: pair[1], reverse=True)
        path_rows = path_rows[:recall_limit]
        symbol_rows = symbol_rows[:recall_limit]

        graph_rows: list[tuple[int, float]] = []
        if proj_name:
            edges = conn.execute(
                "SELECT src_path, dst_path FROM edges WHERE project = ?", (proj_name,)
            ).fetchall()
        else:
            edges = conn.execute("SELECT src_path, dst_path FROM edges").fetchall()
        centrality = pagerank([(str(e["src_path"]), str(e["dst_path"])) for e in edges])
        if centrality:
            graph_rows = sorted(
                (
                    (int(row["id"]), centrality.get(str(row["path"]), 0.0))
                    for row in conn.execute(
                        f"SELECT c.id, c.path FROM chunks c {where_sql}", filter_params
                    ).fetchall()
                ),
                key=lambda pair: pair[1],
                reverse=True,
            )[:recall_limit]
            graph_rows = [row for row in graph_rows if row[1] > 0.0]

        scores: dict[int, float] = {}
        bm25_rank_map: dict[int, int] = {}
        vec_rank_map: dict[int, int] = {}
        path_rank_map: dict[int, int] = {}
        symbol_rank_map: dict[int, int] = {}
        graph_rank_map: dict[int, int] = {}

        for rank, (rid, _) in enumerate(bm25_rows, 1):
            bm25_rank_map[rid] = rank
            scores[rid] = scores.get(rid, 0.0) + 1.0 / (_RRF_K + rank)

        for rank, (rid, _) in enumerate(vec_rows, 1):
            vec_rank_map[rid] = rank
            scores[rid] = scores.get(rid, 0.0) + 1.0 / (_RRF_K + rank)

        for name, rows, rank_map in (
            ("path", path_rows, path_rank_map),
            ("symbol", symbol_rows, symbol_rank_map),
            ("graph", graph_rows, graph_rank_map),
        ):
            weight = _CHANNEL_WEIGHTS[name]
            for rank, (rid, _) in enumerate(rows, 1):
                rank_map[rid] = rank
                scores[rid] = scores.get(rid, 0.0) + weight / (_RRF_K + rank)

        if not scores:
            return []

        ordered = sorted(scores.items(), key=lambda item: item[1], reverse=True)
        did_rerank = False
        if reranker is not None and len(ordered) > 1:
            pool = ordered[: max(safe_k, min(int(rerank_top_n), len(ordered)))]
            docs = []
            for rid, _ in pool:
                row = conn.execute(
                    "SELECT content FROM chunks WHERE id = ?", (rid,)
                ).fetchone()
                docs.append(str(row["content"]) if row else "")
            try:
                adjusted = await reranker.rerank(clean_query, docs, [s for _, s in pool])
                if len(adjusted) == len(pool):
                    pool = [(rid, float(score)) for (rid, _), score in zip(pool, adjusted)]
                    pool.sort(key=lambda item: item[1], reverse=True)
                    ordered = pool + ordered[len(pool) :]
                    did_rerank = True
            except Exception:  # optional enhancement must never break search
                logger.warning("reranking failed, keeping RRF order", exc_info=True)

        merged = ordered[:safe_k]
        top_ids = [rid for rid, _ in merged]
        placeholders = ",".join("?" for _ in top_ids)
        detail_rows = conn.execute(
            f"""
            SELECT id, project, path, language, symbol, start_line, end_line, content
            FROM chunks WHERE id IN ({placeholders})
            """,
            top_ids,
        ).fetchall()
        details = {int(r["id"]): r for r in detail_rows}
        root_rows = conn.execute("SELECT project, root FROM projects").fetchall()
        project_roots = {str(r["project"]): Path(str(r["root"])) for r in root_rows}

    results: list[dict[str, Any]] = []
    for rid, rrf_score in merged:
        row = details.get(rid)
        if not row:
            continue
        live = _read_live_snippet(
            root=project_roots.get(str(row["project"])),
            rel_path=str(row["path"]),
            start_line=int(row["start_line"]),
            end_line=int(row["end_line"]),
            context_lines=context_lines,
            fallback_content=str(row["content"]),
            max_snippet_chars=max_snippet_chars,
        )
        results.append(
            {
                "project": row["project"],
                "path": row["path"],
                "language": row["language"],
                "symbol": row["symbol"],
                "start_line": row["start_line"],
                "end_line": row["end_line"],
                "context_start_line": live["context_start_line"],
                "context_end_line": live["context_end_line"],
                "score": round(rrf_score, 5),
                "bm25_rank": bm25_rank_map.get(rid),
                "vector_rank": vec_rank_map.get(rid),
                "path_rank": path_rank_map.get(rid),
                "symbol_rank": symbol_rank_map.get(rid),
                "graph_rank": graph_rank_map.get(rid),
                "live_from_disk": live["live_from_disk"],
                "reranked": did_rerank,
                "content": live["content"],
                "surrounding_content": live["surrounding_content"],
            }
        )
    return results
