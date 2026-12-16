"""SQLite + NumPy layered vector memory store (Layer A / B / C / IMPORTANT)."""

from __future__ import annotations

import datetime
import hashlib
import json
import logging
import math
import mimetypes
import sqlite3
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from wavector.embeddings import Embedder
from wavector.memory.formatter import format_tail_context

logger = logging.getLogger(__name__)

VALID_LAYERS = ("A", "B", "C", "P", "IMPORTANT", "ANNOTATION")
_LAYER_ALIASES = {
    "PROJECT": "P",
    "PROJECT_DOSSIER": "P",
    "DOSSIER": "P",
    "档案": "P",
}
_CHECK_WITH_P = "CHECK(layer IN ('A', 'B', 'C', 'P', 'IMPORTANT', 'ANNOTATION'))"

# feedback_record clamps strength to [0.1, 3.0]. A log factor keeps a neutral
# memory (strength 1.0) untouched, gives adopted memories a bounded boost and
# misleading ones a bounded penalty. Raw cosine stays in `similarity` so
# min_similarity and recall's confidence checks keep their semantic meaning;
# `score` is the feedback-adjusted ordering key and may slightly exceed 1.0.
_STRENGTH_RANK_WEIGHT = 0.15
_STRENGTH_MIN = 0.1
_STRENGTH_MAX = 3.0
# Recency is a bounded tie-breaker, not a reason to drop an old fact: at the
# half-life a memory keeps 92.5% of its rank, and never falls below 85%.
_RECENCY_HALF_LIFE_DAYS = 180.0
_RECENCY_FLOOR = 0.85


def _age_days(created_at: str | None, now: datetime.datetime) -> float:
    if not created_at:
        return 0.0
    try:
        created = datetime.datetime.fromisoformat(created_at.replace("Z", "+00:00"))
    except ValueError:
        return 0.0
    if created.tzinfo is None:
        created = created.replace(tzinfo=datetime.timezone.utc)
    return max(0.0, (now - created).total_seconds() / 86400.0)


def retrieval_score(
    similarity: float,
    strength: float,
    age_days: float = 0.0,
) -> float:
    """Blend cosine, feedback strength and bounded recency into a rank score."""
    safe = max(_STRENGTH_MIN, min(_STRENGTH_MAX, float(strength or 1.0)))
    decay = _RECENCY_FLOOR + (1.0 - _RECENCY_FLOOR) * math.exp(
        -math.log(2.0) * max(0.0, float(age_days)) / _RECENCY_HALF_LIFE_DAYS
    )
    return float(similarity) * (1.0 + _STRENGTH_RANK_WEIGHT * math.log(safe)) * decay


def _normalize_layer(layer: str) -> str:
    """Normalize a layer name, accepting documented aliases for Layer P."""
    norm = layer.strip().upper()
    norm = _LAYER_ALIASES.get(norm, norm)
    if norm not in VALID_LAYERS:
        raise ValueError(f"layer must be one of {', '.join(VALID_LAYERS)}")
    return norm


def _as_list(value: Any) -> list[Any] | None:
    """Accept a single value or a sequence; None means 'unrestricted'."""
    if value is None:
        return None
    if isinstance(value, str):
        return [value]
    return list(value)


def _normalize_layers(value: Any) -> list[str] | None:
    seq = _as_list(value)
    if seq is None:
        return None
    return [_normalize_layer(v) for v in seq]


def _normalize_projects(value: Any) -> list[str] | None:
    seq = _as_list(value)
    if seq is None:
        return None
    return [str(v).strip() for v in seq]


def _match_filters(
    item: dict[str, Any],
    tags: Sequence[str] | None,
    metadata: dict[str, Any] | None,
) -> bool:
    """Exact post-filtering for JSON-backed fields (tags / metadata)."""
    if tags:
        have = set(item.get("tags") or [])
        if not all(t in have for t in tags):
            return False
    if metadata:
        meta = item.get("metadata") or {}
        if not all(meta.get(k) == v for k, v in metadata.items()):
            return False
    return True


def _clamp_top_k(top_k: int, maximum: int = 50) -> int:
    return max(1, min(int(top_k), maximum))


def _row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "id": row["id"],
        "layer": row["layer"],
        "project": row["project"],
        "namespace": row["namespace"] if "namespace" in row.keys() else "default",
        "title": row["title"],
        "content": row["content"],
        "tags": json.loads(row["tags"] or "[]"),
        "metadata": json.loads(row["metadata"] or "{}"),
        "author": row["author"] if "author" in row.keys() else "unattributed",
        "source": row["source"] if "source" in row.keys() else None,
        "kind": row["kind"] if "kind" in row.keys() else "memory",
        "target": row["target"] if "target" in row.keys() else None,
        "valid_from": row["valid_from"] if "valid_from" in row.keys() else None,
        "valid_to": row["valid_to"] if "valid_to" in row.keys() else None,
        "branch": row["branch"] if "branch" in row.keys() else "main",
        "strength": float(row["strength"]) if "strength" in row.keys() and row["strength"] is not None else 1.0,
        "binding_project": row["binding_project"] if "binding_project" in row.keys() else None,
        "binding_path": row["binding_path"] if "binding_path" in row.keys() else None,
        "binding_symbol": row["binding_symbol"] if "binding_symbol" in row.keys() else None,
        "binding_hash": row["binding_hash"] if "binding_hash" in row.keys() else None,
        "content_hash": row["content_hash"] if "content_hash" in row.keys() else None,
        "created_at": row["created_at"],
        "updated_at": row["updated_at"],
    }


class MemoryStore:
    """Three-layer vector memory repository backed by SQLite and NumPy."""

    def __init__(self, db_path: Path, embedder: Embedder, vl_embedder: Any = None) -> None:
        self.db_path = Path(db_path)
        self.embedder = embedder
        self.vl_embedder = vl_embedder

    def _connect(self) -> sqlite3.Connection:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA busy_timeout=5000")
        return conn

    @staticmethod
    def _audit(
        conn: sqlite3.Connection,
        memory_id: int | None,
        action: str,
        actor: str,
        details: Any = None,
    ) -> None:
        conn.execute(
            "INSERT INTO memory_audit (memory_id, action, actor, details, created_at) "
            "VALUES (?, ?, ?, ?, ?)",
            (
                memory_id,
                action,
                actor or "unattributed",
                json.dumps(details, ensure_ascii=False) if details is not None else None,
                datetime.datetime.now(datetime.timezone.utc).isoformat(),
            ),
        )

    _TABLE_SQL = """
                CREATE TABLE IF NOT EXISTS {name} (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    layer TEXT NOT NULL CHECK(layer IN ('A', 'B', 'C', 'P', 'IMPORTANT', 'ANNOTATION')),
                    project TEXT,
                    namespace TEXT NOT NULL DEFAULT 'default',
                    title TEXT NOT NULL,
                    content TEXT NOT NULL,
                    tags TEXT,
                    embedding BLOB NOT NULL,
                    metadata TEXT,
                    author TEXT NOT NULL DEFAULT 'unattributed',
                    source TEXT,
                    kind TEXT NOT NULL DEFAULT 'memory',
                    target TEXT,
                    valid_from TEXT,
                    valid_to TEXT,
                    branch TEXT NOT NULL DEFAULT 'main',
                    content_hash TEXT,
                    strength REAL NOT NULL DEFAULT 1.0,
                    binding_project TEXT,
                    binding_path TEXT,
                    binding_symbol TEXT,
                    binding_hash TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """

    def init_db(self) -> None:
        """Create memories table and indexes; migrate legacy CHECK constraints in place."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT sql FROM sqlite_master WHERE type='table' AND name='memories'"
            ).fetchone()
            schema_sql = (row["sql"] if row else "") or ""
            needs_rebuild = row is not None and (
                "'P'" not in schema_sql
                or "'ANNOTATION'" not in schema_sql
                or "author TEXT" not in schema_sql
            )
            if needs_rebuild:
                conn.execute("BEGIN IMMEDIATE")
                try:
                    conn.execute(self._TABLE_SQL.format(name="memories_new"))
                    existing = {r["name"] for r in conn.execute("PRAGMA table_info(memories)")}
                    def col(name: str, fallback: str) -> str:
                        return f"COALESCE({name}, '{fallback}')" if name in existing else f"'{fallback}'"
                    conn.execute(
                        f"""
                        INSERT INTO memories_new
                            (id, layer, project, namespace, title, content, tags, embedding, metadata,
                             author, source, kind, target, valid_from, valid_to, branch,
                             content_hash, strength, created_at, updated_at)
                        SELECT id, layer, project,
                               {col('namespace', 'default')},
                               title, content, tags, embedding, metadata,
                               {col('author', 'unattributed')},
                               {col('source', 'migration')},
                               {col('kind', 'memory')},
                               {col('target', '')},
                               {col('valid_from', '')},
                               {col('valid_to', '')},
                               {col('branch', 'main')},
                               {col('content_hash', '')},
                               {('COALESCE(strength, 1.0)' if 'strength' in existing else '1.0')},
                               created_at, updated_at
                        FROM memories
                        """
                    )
                    conn.execute("DROP TABLE memories")
                    conn.execute("ALTER TABLE memories_new RENAME TO memories")
                    conn.commit()
                except Exception:
                    conn.rollback()
                    raise

            conn.execute(self._TABLE_SQL.format(name="memories"))
            columns = {r["name"] for r in conn.execute("PRAGMA table_info(memories)")}
            for name in ("binding_project", "binding_path", "binding_symbol", "binding_hash"):
                if name not in columns:
                    conn.execute(f"ALTER TABLE memories ADD COLUMN {name} TEXT")
            if "namespace" not in columns:
                conn.execute("ALTER TABLE memories ADD COLUMN namespace TEXT NOT NULL DEFAULT 'default'")
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_memories_binding ON memories(binding_project, binding_path)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_memories_layer ON memories(layer)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_memories_project ON memories(project)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_memories_layer_project ON memories(layer, project)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_memories_author ON memories(author)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_memories_kind_target ON memories(kind, target)"
            )
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS memory_links (
                    src INTEGER NOT NULL,
                    dst INTEGER NOT NULL,
                    relation TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    PRIMARY KEY (src, dst, relation)
                );
                CREATE TABLE IF NOT EXISTS memory_usage (
                    memory_id INTEGER PRIMARY KEY,
                    retrieved INTEGER NOT NULL DEFAULT 0,
                    adopted INTEGER NOT NULL DEFAULT 0,
                    misleading INTEGER NOT NULL DEFAULT 0,
                    last_used TEXT
                );
                CREATE TABLE IF NOT EXISTS handoff_log (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    project TEXT NOT NULL,
                    author TEXT NOT NULL,
                    direction TEXT NOT NULL,
                    payload_sha256 TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS agent_claims (
                    task_key TEXT PRIMARY KEY,
                    namespace TEXT NOT NULL DEFAULT 'default',
                    agent TEXT NOT NULL,
                    claimed_at TEXT NOT NULL,
                    expires_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS memory_audit (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    memory_id INTEGER,
                    action TEXT NOT NULL,
                    actor TEXT NOT NULL,
                    details TEXT,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS artifact_vectors (
                    memory_id INTEGER PRIMARY KEY,
                    model TEXT NOT NULL,
                    dim INTEGER NOT NULL,
                    embedding BLOB NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_memories_namespace ON memories(namespace);
                """
            )
            conn.commit()

    async def add(
        self,
        layer: str,
        title: str,
        content: str,
        project: str | None = None,
        tags: Sequence[str] | None = None,
        metadata: dict[str, Any] | None = None,
        author: str | None = None,
        source: str | None = None,
        kind: str = "memory",
        target: str | None = None,
        valid_from: str | None = None,
        valid_to: str | None = None,
        branch: str = "main",
        binding_project: str | None = None,
        binding_path: str | None = None,
        binding_symbol: str | None = None,
        binding_hash: str | None = None,
        namespace: str = "default",
    ) -> dict[str, Any]:
        """Embed and insert a record. Every record carries provenance."""
        norm_layer = _normalize_layer(layer)
        clean_title = title.strip()
        clean_content = content.strip()
        if not clean_title:
            raise ValueError("title must not be empty")
        if not clean_content:
            raise ValueError("content must not be empty")

        clean_project = (project or "").strip()
        if norm_layer in ("C", "P") and not clean_project:
            raise ValueError(f"Layer {norm_layer} requires a non-empty project name")
        clean_author = (author or "unattributed").strip()
        if not clean_author:
            raise ValueError("author must not be empty")

        self.init_db()
        vec = await self.embedder.embed_one(clean_content)
        now = datetime.datetime.now(datetime.timezone.utc).isoformat()
        blob = vec.astype(np.float32).tobytes()
        tags_json = json.dumps(list(tags or []), ensure_ascii=False)
        meta_json = json.dumps(metadata or {}, ensure_ascii=False)
        content_hash = hashlib.sha256(clean_content.encode("utf-8")).hexdigest()

        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO memories (layer, project, namespace, title, content, tags, embedding, metadata,
                    author, source, kind, target, valid_from, valid_to, branch, content_hash,
                    binding_project, binding_path, binding_symbol, binding_hash,
                    created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    norm_layer, clean_project, (namespace or "default").strip(),
                    clean_title, clean_content, tags_json, blob, meta_json,
                    clean_author, (source or "").strip(), kind.strip(), (target or "").strip(),
                    (valid_from or "").strip() or now, (valid_to or "").strip(), branch.strip() or "main",
                    content_hash,
                    (binding_project or clean_project or "").strip() or None,
                    (binding_path or "").strip() or None,
                    (binding_symbol or "").strip() or None,
                    (binding_hash or "").strip() or None,
                    now, now,
                ),
            )
            mem_id = int(cur.lastrowid)
            self._audit(conn, mem_id, "add", clean_author, {"layer": norm_layer})
            # Write-time consolidation: link to highly similar existing records.
            near = self._search_by_vector(
                vec, layer=None, project=None, top_k=5, min_similarity=0.90
            )
            superseded = 0
            for m in near:
                if int(m["id"]) == mem_id:
                    continue
                conn.execute(
                    "INSERT OR IGNORE INTO memory_links (src, dst, relation, created_at) VALUES (?, ?, 'related', ?)",
                    (mem_id, int(m["id"]), now),
                )
                if (
                    m.get("layer") == norm_layer
                    and (m.get("project") or "") == clean_project
                    and m.get("content_hash")
                    and m["content_hash"] != content_hash
                ):
                    conn.execute(
                        "UPDATE memories SET valid_to = ?, updated_at = ? "
                        "WHERE id = ? AND (valid_to IS NULL OR valid_to = '')",
                        (now, now, int(m["id"])),
                    )
                    conn.execute(
                        "INSERT OR IGNORE INTO memory_links (src, dst, relation, created_at) "
                        "VALUES (?, ?, 'supersedes', ?)",
                        (mem_id, int(m["id"]), now),
                    )
                    superseded += 1
            conn.commit()

        return {
            "success": True,
            "id": mem_id,
            "layer": norm_layer,
            "project": clean_project,
            "author": clean_author,
            "kind": kind,
            "superseded": superseded,
            "message": f"已写入 Layer {norm_layer}（署名：{clean_author}）",
        }

    async def update(
        self,
        memory_id: int,
        title: str | None = None,
        content: str | None = None,
        project: str | None = None,
        tags: Sequence[str] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Update an existing memory; recompute embedding if content changed."""
        self.init_db()
        fields = ["updated_at = ?"]
        params: list[Any] = [datetime.datetime.now(datetime.timezone.utc).isoformat()]

        if title is not None:
            clean_title = title.strip()
            if not clean_title:
                raise ValueError("title must not be empty")
            fields.append("title = ?")
            params.append(clean_title)
        if content is not None:
            clean_content = content.strip()
            if not clean_content:
                raise ValueError("content must not be empty")
            vec = await self.embedder.embed_one(clean_content)
            fields.append("content = ?")
            params.append(clean_content)
            fields.append("embedding = ?")
            params.append(vec.astype(np.float32).tobytes())
        if project is not None:
            fields.append("project = ?")
            params.append(project.strip())
        if tags is not None:
            fields.append("tags = ?")
            params.append(json.dumps(list(tags), ensure_ascii=False))
        if metadata is not None:
            fields.append("metadata = ?")
            params.append(json.dumps(metadata, ensure_ascii=False))

        params.append(memory_id)
        with self._connect() as conn:
            cur = conn.execute(
                f"UPDATE memories SET {', '.join(fields)} WHERE id = ?",
                params,
            )
            if cur.rowcount:
                self._audit(conn, memory_id, "update", "system", {"fields": fields})
            conn.commit()
            if cur.rowcount == 0:
                return {"success": False, "error": f"未找到 ID 为 {memory_id} 的记忆条目"}
        return {"success": True, "id": memory_id, "message": "记忆已更新"}

    def delete(self, memory_id: int) -> dict[str, Any]:
        """Delete a memory entry by ID."""
        self.init_db()
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM memories WHERE id = ?", (memory_id,))
            if cur.rowcount:
                self._audit(conn, memory_id, "delete", "system")
            conn.commit()
            if cur.rowcount == 0:
                return {"success": False, "error": f"未找到 ID 为 {memory_id} 的记忆条目"}
        return {"success": True, "id": memory_id, "message": "记忆已删除"}

    def get(self, memory_id: int) -> dict[str, Any] | None:
        """Fetch a single memory entry by ID."""
        self.init_db()
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT id, layer, project, namespace, title, content, tags, metadata,
                       author, source, kind, target, valid_from, valid_to, branch, strength,
                       created_at, updated_at
                FROM memories WHERE id = ?
                """,
                (memory_id,),
            ).fetchone()
            return _row_to_dict(row) if row else None

    def list(
        self,
        layer: str | Sequence[str] | None = None,
        project: str | Sequence[str] | None = None,
        tags: Sequence[str] | None = None,
        metadata: dict[str, Any] | None = None,
        limit: int = 100,
        namespace: str | None = None,
    ) -> list[dict[str, Any]]:
        """List memories. Any supplied filter is exact; none means unrestricted."""
        self.init_db()
        layers = _normalize_layers(layer)
        projects = _normalize_projects(project)
        if layers is not None and not layers:
            return []
        if projects is not None and not projects:
            return []
        clauses: list[str] = []
        params: list[Any] = []
        if layers:
            clauses.append(f"layer IN ({','.join('?' for _ in layers)})")
            params.extend(layers)
        if projects:
            clauses.append(f"project IN ({','.join('?' for _ in projects)})")
            params.extend(projects)
        if namespace:
            clauses.append("namespace = ?")
            params.append(namespace.strip())
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        safe_limit = max(1, min(int(limit), 500))
        with self._connect() as conn:
            rows = conn.execute(
                f"""
                SELECT id, layer, project, namespace, title, content, tags, metadata,
                       author, source, kind, target, valid_from, valid_to, branch, strength,
                       created_at, updated_at
                FROM memories {where_sql}
                ORDER BY id ASC
                """,
                params,
            ).fetchall()
            items = [_row_to_dict(r) for r in rows]
        items = [i for i in items if _match_filters(i, tags, metadata)]
        return items[:safe_limit]

    def get_dossier(self, project: str) -> dict[str, Any]:
        """Return the full Layer P project dossier, grouped by metadata.section."""
        clean_project = project.strip()
        if not clean_project:
            raise ValueError("project must not be empty")
        entries = self.list(layer="P", project=clean_project, limit=500)
        sections: dict[str, list[dict[str, Any]]] = {}
        for entry in entries:
            section = str(entry.get("metadata", {}).get("section") or "未分类")
            sections.setdefault(section, []).append(entry)

        lines = [f"# 项目档案: {clean_project}", ""]
        for section, items in sections.items():
            lines.append(f"## {section}")
            for item in items:
                lines.append(f"### {item['title']}")
                lines.append(item["content"])
                lines.append("")
        return {
            "success": True,
            "project": clean_project,
            "count": len(entries),
            "sections": list(sections),
            "entries": entries,
            "markdown": "\n".join(lines).strip(),
        }

    def _search_by_vector(
        self,
        query_vec: np.ndarray,
        layer: str | Sequence[str] | None = None,
        project: str | Sequence[str] | None = None,
        tags: Sequence[str] | None = None,
        metadata: dict[str, Any] | None = None,
        as_of: str | None = None,
        branch: str | Sequence[str] | None = None,
        kind: str | Sequence[str] | None = None,
        author: str | Sequence[str] | None = None,
        include_resolved: bool = False,
        top_k: int = 5,
        min_similarity: float = 0.35,
        namespace: str | None = None,
    ) -> list[dict[str, Any]]:
        """Cosine search. Supplied filters are exact; no filter means all memories."""
        self.init_db()
        layers = _normalize_layers(layer)
        projects = _normalize_projects(project)
        if layers is not None and not layers:
            return []
        if projects is not None and not projects:
            return []
        clauses: list[str] = []
        params: list[Any] = []
        if layers:
            clauses.append(f"layer IN ({','.join('?' for _ in layers)})")
            params.extend(layers)
        if projects:
            clauses.append(f"project IN ({','.join('?' for _ in projects)})")
            params.extend(projects)
        if namespace:
            clauses.append("namespace = ?")
            params.append(namespace.strip())
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        safe_k = _clamp_top_k(top_k)

        with self._connect() as conn:
            rows = conn.execute(
                f"""
                SELECT id, layer, project, namespace, title, content, tags, metadata, embedding,
                       author, source, kind, target, valid_from, valid_to, branch, strength,
                       binding_project, binding_path, binding_symbol, binding_hash,
                       content_hash, created_at, updated_at
                FROM memories {where_sql}
                """,
                params,
            ).fetchall()

        if not rows:
            return []

        expected_dim = int(query_vec.shape[0])
        meta_list: list[dict[str, Any]] = []
        vecs: list[np.ndarray] = []
        for row in rows:
            blob = row["embedding"]
            if not blob:
                continue
            vec = np.frombuffer(blob, dtype=np.float32)
            if vec.shape[0] != expected_dim:
                continue
            item = _row_to_dict(row)
            if not _match_filters(item, tags, metadata):
                continue
            if as_of and item.get("valid_from") and item["valid_from"] > as_of:
                continue
            if as_of and item.get("valid_to") and item["valid_to"] <= as_of:
                continue
            branches = _as_list(branch)
            if branches is not None and item.get("branch", "main") not in branches:
                continue
            kinds = _as_list(kind)
            if kinds is not None and item.get("kind", "memory") not in kinds:
                continue
            authors = _as_list(author)
            if authors is not None and item.get("author") not in authors:
                continue
            if not include_resolved and item.get("kind") == "annotation":
                if (item.get("metadata") or {}).get("status") == "resolved":
                    continue
            vecs.append(vec)
            meta_list.append(item)

        if not vecs:
            return []

        matrix = np.stack(vecs)
        cosines = matrix @ query_vec
        now = datetime.datetime.now(datetime.timezone.utc)
        ranked: list[tuple[float, dict[str, Any]]] = []
        for idx, cosine in enumerate(cosines):
            sim = float(cosine)
            if sim < min_similarity:
                continue
            item = meta_list[idx]
            item["similarity"] = round(sim, 4)
            item["score"] = round(
                retrieval_score(
                    sim,
                    item.get("strength", 1.0),
                    _age_days(item.get("created_at"), now),
                ),
                4,
            )
            ranked.append((item["score"], item))
        ranked.sort(key=lambda pair: pair[0], reverse=True)
        return [item for _, item in ranked[:safe_k]]

    def _record_retrieval(self, ids: Sequence[int]) -> None:
        """Count real retrievals (not internal consolidation lookups)."""
        if not ids:
            return
        now = datetime.datetime.now(datetime.timezone.utc).isoformat()
        with self._connect() as conn:
            conn.executemany(
                """
                INSERT INTO memory_usage
                    (memory_id, retrieved, adopted, misleading, last_used)
                VALUES (?, 1, 0, 0, ?)
                ON CONFLICT(memory_id) DO UPDATE SET
                    retrieved = retrieved + 1, last_used = excluded.last_used
                """,
                [(int(i), now) for i in ids],
            )

    async def search(
        self,
        query: str,
        layer: str | Sequence[str] | None = None,
        project: str | Sequence[str] | None = None,
        tags: Sequence[str] | None = None,
        metadata: dict[str, Any] | None = None,
        as_of: str | None = None,
        branch: str | Sequence[str] | None = None,
        kind: str | Sequence[str] | None = None,
        author: str | Sequence[str] | None = None,
        include_resolved: bool = False,
        top_k: int = 5,
        min_similarity: float = 0.35,
        namespace: str | None = None,
    ) -> list[dict[str, Any]]:
        """Semantic search over memories; filters compose, none means unrestricted."""
        clean_q = query.strip()
        if not clean_q:
            raise ValueError("query must not be empty")
        qv = await self.embedder.embed_one(clean_q)
        results = self._search_by_vector(
            qv,
            layer=layer,
            project=project,
            tags=tags,
            metadata=metadata,
            as_of=as_of,
            branch=branch,
            kind=kind,
            author=author,
            include_resolved=include_resolved,
            top_k=top_k,
            min_similarity=min_similarity,
            namespace=namespace,
        )
        self._record_retrieval([int(r["id"]) for r in results])
        return results

    # ------------------------------------------------------------------
    # Lifecycle: links, usage-driven consolidation, health, recall, handoff
    # ------------------------------------------------------------------
    def add_link(self, src: int, dst: int, relation: str) -> dict[str, Any]:
        if src == dst:
            raise ValueError("src and dst must differ")
        rel = relation.strip().lower()
        if not rel:
            raise ValueError("relation must not be empty")
        self.init_db()
        with self._connect() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO memory_links (src, dst, relation, created_at) VALUES (?, ?, ?, ?)",
                (src, dst, rel, datetime.datetime.now(datetime.timezone.utc).isoformat()),
            )
            conn.commit()
        return {"success": True, "src": src, "dst": dst, "relation": rel}

    def get_links(self, memory_id: int) -> list[dict[str, Any]]:
        self.init_db()
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT l.src, l.dst, l.relation, m.title AS dst_title
                FROM memory_links l LEFT JOIN memories m ON m.id = l.dst
                WHERE l.src = ? OR l.dst = ?
                """,
                (memory_id, memory_id),
            ).fetchall()
        return [dict(r) for r in rows]

    def claim(
        self,
        task_key: str,
        agent: str,
        namespace: str = "default",
        ttl_sec: int = 900,
    ) -> dict[str, Any]:
        """Atomically claim a local task; unexpired claims block other agents."""
        self.init_db()
        now = datetime.datetime.now(datetime.timezone.utc)
        expires = (
            now + datetime.timedelta(seconds=max(1, int(ttl_sec)))
        ).isoformat()
        stamp = now.isoformat()
        with self._connect() as conn:
            existing = conn.execute(
                "SELECT agent, expires_at FROM agent_claims WHERE task_key = ?",
                (task_key,),
            ).fetchone()
            if existing and existing["expires_at"] > stamp:
                return {
                    "success": False,
                    "error": "task already claimed",
                    "by": existing["agent"],
                    "expires_at": existing["expires_at"],
                }
            conn.execute(
                "INSERT INTO agent_claims (task_key, namespace, agent, claimed_at, expires_at) "
                "VALUES (?, ?, ?, ?, ?) "
                "ON CONFLICT(task_key) DO UPDATE SET namespace = excluded.namespace, "
                "agent = excluded.agent, claimed_at = excluded.claimed_at, "
                "expires_at = excluded.expires_at",
                (task_key, namespace or "default", agent, stamp, expires),
            )
        return {"success": True, "task_key": task_key, "agent": agent, "expires_at": expires}

    def release(self, task_key: str, agent: str) -> dict[str, Any]:
        """Release a claim; only the claiming agent may release it."""
        self.init_db()
        with self._connect() as conn:
            row = conn.execute(
                "SELECT agent FROM agent_claims WHERE task_key = ?", (task_key,)
            ).fetchone()
            if row is None:
                return {"success": True, "released": False}
            if row["agent"] != agent:
                return {"success": False, "error": "claim held by another agent"}
            conn.execute("DELETE FROM agent_claims WHERE task_key = ?", (task_key,))
        return {"success": True, "released": True}

    def audit_log(
        self, memory_id: int | None = None, limit: int = 50
    ) -> list[dict[str, Any]]:
        """Return recent local audit entries."""
        self.init_db()
        with self._connect() as conn:
            if memory_id is None:
                rows = conn.execute(
                    "SELECT * FROM memory_audit ORDER BY id DESC LIMIT ?",
                    (max(1, min(int(limit), 500)),),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM memory_audit WHERE memory_id = ? ORDER BY id DESC LIMIT ?",
                    (memory_id, max(1, min(int(limit), 500))),
                ).fetchall()
        return [dict(r) for r in rows]

    async def attach(
        self,
        path: str | Path,
        caption: str,
        author: str,
        project: str | None = None,
        namespace: str = "default",
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Store a local file under data/artifacts and index its caption.

        The binary lives in one place inside the data directory; the memory row
        references it by a relative path, so the whole store stays portable.
        """
        source = Path(path).expanduser().resolve()
        if not source.is_file():
            raise ValueError(f"artifact not found: {source}")
        raw = source.read_bytes()
        if not raw:
            raise ValueError("artifact must not be empty")
        clean_caption = caption.strip()
        if not clean_caption:
            raise ValueError("caption must not be empty")

        digest = hashlib.sha256(raw).hexdigest()
        suffix = source.suffix.lower() or ".bin"
        artifact_dir = self.db_path.parent / "artifacts"
        artifact_dir.mkdir(parents=True, exist_ok=True)
        dest = artifact_dir / f"{digest}{suffix}"
        if not dest.exists():
            dest.write_bytes(raw)

        self.init_db()
        vec = await self.embedder.embed_one(clean_caption)
        now = datetime.datetime.now(datetime.timezone.utc).isoformat()
        meta = dict(metadata or {})
        meta.update(
            {
                "sha256": digest,
                "size": len(raw),
                "mime": mimetypes.guess_type(source.name)[0]
                or "application/octet-stream",
            }
        )
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO memories
                    (layer, project, namespace, title, content, tags, embedding, metadata,
                     author, source, kind, target, valid_from, branch, content_hash,
                     created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    "C" if project else "A",
                    (project or "").strip() or None,
                    (namespace or "default").strip(),
                    clean_caption[:80],
                    clean_caption,
                    "[]",
                    vec.astype(np.float32).tobytes(),
                    json.dumps(meta, ensure_ascii=False),
                    author,
                    "artifact",  # source
                    "artifact",  # kind
                    f"artifacts/{dest.name}",  # target
                    now,  # valid_from
                    "main",  # branch
                    hashlib.sha256(clean_caption.encode("utf-8")).hexdigest(),
                    now,
                    now,
                ),
            )
            mem_id = int(cur.lastrowid)
            self._audit(conn, mem_id, "attach", author, {"sha256": digest})
            conn.commit()
        vl_vector = False
        if self.vl_embedder is not None and getattr(
            self.vl_embedder, "images_supported", True
        ):
            try:
                vl_vec = await self.vl_embedder.embed(clean_caption, source)
                with self._connect() as conn:
                    conn.execute(
                        "INSERT INTO artifact_vectors "
                        "(memory_id, model, dim, embedding, created_at) VALUES (?, ?, ?, ?, ?) "
                        "ON CONFLICT(memory_id) DO UPDATE SET model = excluded.model, "
                        "dim = excluded.dim, embedding = excluded.embedding",
                        (
                            mem_id,
                            getattr(self.vl_embedder, "model", "vl"),
                            int(vl_vec.shape[0]),
                            vl_vec.astype(np.float32).tobytes(),
                            now,
                        ),
                    )
                vl_vector = True
            except Exception:
                logger.warning("vision embedding failed; caption search still works", exc_info=True)
        return {
            "success": True,
            "id": mem_id,
            "sha256": digest,
            "path": f"artifacts/{dest.name}",
            "vl_vector": vl_vector,
        }

    def search_vl_image(
        self,
        query_vec: np.ndarray,
        top_k: int = 5,
        namespace: str | None = None,
    ) -> list[dict[str, Any]]:
        """Cosine search over vision-language artifact vectors."""
        self.init_db()
        clauses: list[str] = []
        params: list[Any] = []
        if namespace:
            clauses.append("m.namespace = ?")
            params.append(namespace.strip())
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT m.id, m.title, m.content, m.target, m.metadata, m.namespace, "
                f"m.project, v.embedding FROM artifact_vectors v "
                f"JOIN memories m ON m.id = v.memory_id {where_sql}",
                params,
            ).fetchall()
        dim = int(query_vec.shape[0])
        results: list[dict[str, Any]] = []
        for row in rows:
            vec = np.frombuffer(row["embedding"], dtype=np.float32)
            if vec.shape[0] != dim:
                continue
            sim = float(vec @ query_vec)
            results.append(
                {
                    "id": int(row["id"]),
                    "title": row["title"],
                    "content": row["content"],
                    "target": row["target"],
                    "namespace": row["namespace"],
                    "project": row["project"],
                    "metadata": json.loads(row["metadata"] or "{}"),
                    "similarity": round(sim, 4),
                }
            )
        results.sort(key=lambda item: item["similarity"], reverse=True)
        return results[:_clamp_top_k(top_k)]

    def bind(
        self,
        memory_id: int,
        project: str | None,
        path: str,
        symbol: str | None = None,
        chunk_hash: str | None = None,
    ) -> dict[str, Any]:
        """Bind a memory to a code chunk so drift can be detected later."""
        self.init_db()
        with self._connect() as conn:
            cur = conn.execute(
                "UPDATE memories SET binding_project = ?, binding_path = ?, "
                "binding_symbol = ?, binding_hash = ?, updated_at = ? WHERE id = ?",
                (
                    (project or "").strip() or None,
                    path.strip() or None,
                    (symbol or "").strip() or None,
                    (chunk_hash or "").strip() or None,
                    datetime.datetime.now(datetime.timezone.utc).isoformat(),
                    memory_id,
                ),
            )
            conn.commit()
            if cur.rowcount == 0:
                raise ValueError(f"memory {memory_id} not found")
        return {"success": True, "id": memory_id, "binding_path": path}

    def review_queue(self, project: str | None = None) -> list[dict[str, Any]]:
        """List memories whose bound code has drifted and need human review."""
        self.init_db()
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT id, layer, project, title, binding_project, binding_path, "
                "binding_symbol, metadata FROM memories WHERE binding_path IS NOT NULL"
            ).fetchall()
        queue = []
        for r in rows:
            meta = json.loads(r["metadata"] or "{}")
            if meta.get("review_state") != "needs_review":
                continue
            if project and (r["project"] or "") != project:
                continue
            queue.append(
                {
                    "id": r["id"],
                    "title": r["title"],
                    "layer": r["layer"],
                    "project": r["project"],
                    "binding_project": r["binding_project"],
                    "binding_path": r["binding_path"],
                    "binding_symbol": r["binding_symbol"],
                    "detected_at": meta.get("review_detected_at"),
                }
            )
        return queue

    def reconcile_bindings(self, code_index: Any) -> dict[str, Any]:
        """Compare bound chunks with the current index; flag drift for review.

        Never rewrites memory content: a human or agent decides what the new
        code means. Memories whose chunk hash matches again are cleared.
        """
        self.init_db()
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT id, binding_project, binding_path, binding_symbol, binding_hash, metadata "
                "FROM memories WHERE binding_path IS NOT NULL AND binding_hash IS NOT NULL"
            ).fetchall()
        if not rows:
            return {"checked": 0, "marked": 0, "cleared": 0, "missing": 0}

        now = datetime.datetime.now(datetime.timezone.utc).isoformat()
        mark: list[tuple[str, int]] = []
        clear: list[tuple[str, int]] = []
        missing = 0
        with code_index._connect() as cconn:
            for r in rows:
                clauses = ["project = ?", "path = ?"]
                params: list[Any] = [r["binding_project"], r["binding_path"]]
                if r["binding_symbol"]:
                    clauses.append("symbol = ?")
                    params.append(r["binding_symbol"])
                chunk = cconn.execute(
                    f"SELECT content_hash FROM chunks WHERE {' AND '.join(clauses)} LIMIT 1",
                    params,
                ).fetchone()
                if chunk is None:
                    missing += 1
                    continue
                meta = json.loads(r["metadata"] or "{}")
                drifted = chunk["content_hash"] != r["binding_hash"]
                if drifted and meta.get("review_state") != "needs_review":
                    meta["review_state"] = "needs_review"
                    meta["review_detected_at"] = now
                    mark.append((json.dumps(meta, ensure_ascii=False), int(r["id"])))
                elif not drifted and meta.get("review_state") == "needs_review":
                    meta.pop("review_state", None)
                    meta.pop("review_detected_at", None)
                    clear.append((json.dumps(meta, ensure_ascii=False), int(r["id"])))

        with self._connect() as conn:
            conn.executemany(
                "UPDATE memories SET metadata = ?, updated_at = ? WHERE id = ?",
                [(payload, now, mid) for payload, mid in mark],
            )
            conn.executemany(
                "UPDATE memories SET metadata = ?, updated_at = ? WHERE id = ?",
                [(payload, now, mid) for payload, mid in clear],
            )
            conn.commit()
        return {
            "checked": len(rows),
            "marked": len(mark),
            "cleared": len(clear),
            "missing": missing,
        }

    def feedback_record(
        self,
        memory_id: int,
        outcome: str,
        author: str | None = None,
        note: str | None = None,
    ) -> dict[str, Any]:
        """Closed-loop consolidation: successful use strengthens, misleading weakens."""
        if outcome not in ("adopted", "misleading", "ignored"):
            raise ValueError("outcome must be adopted | misleading | ignored")
        self.init_db()
        now = datetime.datetime.now(datetime.timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO memory_usage (memory_id, retrieved, adopted, misleading, last_used)
                VALUES (?, 1, 0, 0, ?)
                ON CONFLICT(memory_id) DO UPDATE SET
                    retrieved = retrieved + 1,
                    last_used = excluded.last_used
                """,
                (memory_id, now),
            )
            if outcome == "adopted":
                conn.execute(
                    "UPDATE memory_usage SET adopted = adopted + 1 WHERE memory_id = ?", (memory_id,)
                )
                conn.execute(
                    "UPDATE memories SET strength = MIN(3.0, strength + 0.15), updated_at = ? WHERE id = ?",
                    (now, memory_id),
                )
            elif outcome == "misleading":
                conn.execute(
                    "UPDATE memory_usage SET misleading = misleading + 1 WHERE memory_id = ?", (memory_id,)
                )
                conn.execute(
                    "UPDATE memories SET strength = MAX(0.1, strength - 0.25), updated_at = ? WHERE id = ?",
                    (now, memory_id),
                )
            if note:
                self._connect_note(conn, memory_id, author or "feedback", note, "feedback")
            conn.commit()
        return {"success": True, "memory_id": memory_id, "outcome": outcome}

    def _connect_note(self, conn: sqlite3.Connection, memory_id: int, author: str, body: str, kind: str) -> None:
        now = datetime.datetime.now(datetime.timezone.utc).isoformat()
        conn.execute(
            """
            INSERT INTO memories (layer, project, title, content, tags, embedding, metadata,
                author, source, kind, target, valid_from, branch, content_hash, created_at, updated_at)
            VALUES ('ANNOTATION', NULL, ?, ?, '[]', ?, ?, ?, ?, ?, ?, ?, 'main', ?, ?, ?)
            """,
            (
                f"{kind} note on #{memory_id}",
                body,
                np.zeros(1, dtype=np.float32).tobytes(),
                json.dumps({"status": "open", "target": f"memory:{memory_id}"}, ensure_ascii=False),
                author,
                kind,
                "annotation",
                f"memory:{memory_id}",
                now,
                hashlib.sha256(body.encode("utf-8")).hexdigest(),
                now,
                now,
            ),
        )

    async def add_annotation(
        self,
        target: str,
        body: str,
        author: str,
        project: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Unbounded side-notes; only resolved ones disappear from default search."""
        self.init_db()
        vec = await self.embedder.embed_one(body.strip())
        now = datetime.datetime.now(datetime.timezone.utc).isoformat()
        meta = dict(metadata or {})
        meta.update({"status": "open", "target": target})
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO memories (layer, project, title, content, tags, embedding, metadata,
                    author, source, kind, target, valid_from, branch, content_hash, created_at, updated_at)
                VALUES ('ANNOTATION', ?, ?, ?, '[]', ?, ?, ?, ?, 'annotation', ?, ?, 'main', ?, ?, ?)
                """,
                (
                    (project or "").strip() or None,
                    f"旁注: {target}",
                    body.strip(),
                    vec.astype(np.float32).tobytes(),
                    json.dumps(meta, ensure_ascii=False),
                    author,
                    "annotation",
                    target,
                    now,
                    hashlib.sha256(body.encode("utf-8")).hexdigest(),
                    now,
                    now,
                ),
            )
            conn.commit()
            aid = int(cur.lastrowid)
        return {"success": True, "id": aid, "kind": "annotation", "target": target, "author": author}

    def resolve_annotation(self, annotation_id: int, author: str, delete: bool = True) -> dict[str, Any]:
        """Confirmed fixed: mark resolved and (by default) delete it."""
        self.init_db()
        with self._connect() as conn:
            row = conn.execute(
                "SELECT kind, metadata FROM memories WHERE id = ?", (annotation_id,)
            ).fetchone()
            if not row or row["kind"] != "annotation":
                raise ValueError("annotation not found")
            if delete:
                conn.execute("DELETE FROM memories WHERE id = ?", (annotation_id,))
            else:
                meta = json.loads(row["metadata"] or "{}")
                meta["status"] = "resolved"
                meta["resolved_by"] = author
                conn.execute(
                    "UPDATE memories SET metadata = ?, updated_at = ? WHERE id = ?",
                    (json.dumps(meta, ensure_ascii=False), datetime.datetime.now(datetime.timezone.utc).isoformat(), annotation_id),
                )
            conn.commit()
        return {"success": True, "id": annotation_id, "deleted": delete, "resolved_by": author}

    def memory_health(self, project: str | None = None) -> dict[str, Any]:
        """Interoception of the memory organ: coverage, staleness, blind spots."""
        self.init_db()
        now = datetime.datetime.now(datetime.timezone.utc).isoformat()
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT id, layer, project, author, kind, valid_from, valid_to, metadata, strength FROM memories"
            ).fetchall()
        rows = [r for r in rows if not project or (r["project"] or "") == project]
        by_layer: dict[str, int] = {}
        unattributed = stale = 0
        open_annotations = 0
        low_strength = 0
        needs_review = 0
        for r in rows:
            by_layer[r["layer"]] = by_layer.get(r["layer"], 0) + 1
            if not r["author"] or r["author"] == "unattributed":
                unattributed += 1
            if r["valid_to"] and r["valid_to"] <= now:
                stale += 1
            meta = json.loads(r["metadata"] or "{}")
            if r["kind"] == "annotation" and meta.get("status") == "open":
                open_annotations += 1
            if float(r["strength"] or 1.0) < 0.5:
                low_strength += 1
            if meta.get("review_state") == "needs_review":
                needs_review += 1
        contradictions = 0
        with self._connect() as conn:
            contradictions = int(
                conn.execute("SELECT COUNT(*) FROM memory_links WHERE relation='contradicts'").fetchone()[0]
            )
        return {
            "success": True,
            "project": project,
            "total": len(rows),
            "by_layer": by_layer,
            "unattributed": unattributed,
            "stale": stale,
            "open_annotations": open_annotations,
            "low_strength": low_strength,
            "needs_review": needs_review,
            "contradictions": contradictions,
            "healthy": unattributed == 0 and stale == 0 and low_strength == 0 and needs_review == 0,
        }

    async def recall(self, query: str, goal: str | None = None, project: str | None = None) -> dict[str, Any]:
        """Active recall: hits + gaps + contradictions + stale, not just matches."""
        hits = await self.search(query=query, project=project, top_k=8, min_similarity=0.2)
        goal_q = goal or query
        gaps = []
        if hits and max(h["similarity"] for h in hits) < 0.55:
            gaps.append(f"低置信度：'{goal_q}' 没有高相似记忆支撑")
        if len(hits) < 2:
            gaps.append("覆盖不足：当前检索到的记忆少于 2 条")
        contradictions = []
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT src, dst, relation FROM memory_links WHERE relation='contradicts'"
            ).fetchall()
        hit_ids = {int(h["id"]) for h in hits}
        for r in rows:
            if int(r["src"]) in hit_ids or int(r["dst"]) in hit_ids:
                contradictions.append({"src": r["src"], "dst": r["dst"], "relation": r["relation"]})
        stale = [h["title"] for h in hits if h.get("valid_to") and h["valid_to"] <= datetime.datetime.now(datetime.timezone.utc).isoformat()]
        review = self.review_queue(project)
        if review:
            gaps.append(f"{len(review)} 条记忆绑定的代码已变化，需复审")
        return {
            "hits": hits,
            "gaps": gaps,
            "contradictions": contradictions,
            "stale": stale,
            "needs_review": review,
        }

    async def handoff_export(self, project: str | None = None, since: str | None = None, author: str = "handoff") -> dict[str, Any]:
        """Machine-readable, compact memory delta for the next agent."""
        self.init_db()
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, layer, project, title, content, tags, author, source, kind, target,
                       valid_from, valid_to, branch, strength, created_at, updated_at, metadata
                FROM memories
                """
            ).fetchall()
        rows = [r for r in rows if not project or (r["project"] or "") == project]
        if since:
            rows = [r for r in rows if (r["updated_at"] or "") >= since]
        items = []
        for r in rows:
            d = _row_to_dict(r)
            items.append({k: d[k] for k in (
                "id", "layer", "project", "title", "content", "author", "source", "kind",
                "target", "valid_from", "valid_to", "branch", "strength", "created_at", "updated_at", "metadata"
            )})
        open_notes = [i for i in items if i["kind"] == "annotation" and (i["metadata"] or {}).get("status") == "open"]
        decisions = [i for i in items if i["kind"] == "decision"]
        pending = [i for i in items if i["kind"] == "pending"]
        delta = {
            "schema": "wa-v1",
            "project": project,
            "exported_by": author,
            "exported_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "memories": [i for i in items if i["kind"] not in ("annotation", "decision", "pending")],
            "open_annotations": open_notes,
            "decisions": decisions,
            "pending": pending,
            "health": self.memory_health(project),
        }
        payload = json.dumps(delta, ensure_ascii=False, sort_keys=True)
        delta["payload_sha256"] = hashlib.sha256(payload.encode("utf-8")).hexdigest()
        return delta

    async def handoff_import(self, delta: dict[str, Any], author: str, source: str = "handoff") -> dict[str, Any]:
        """Import a delta with provenance; skip exact content-hash duplicates."""
        if delta.get("schema") != "wa-v1":
            raise ValueError("unsupported handoff schema")
        self.init_db()
        added = []
        for section in ("memories", "open_annotations", "decisions", "pending"):
            for item in delta.get(section) or []:
                h = hashlib.sha256((item.get("content") or "").encode("utf-8")).hexdigest()
                with self._connect() as conn:
                    exists = conn.execute(
                        "SELECT id FROM memories WHERE content_hash = ? LIMIT 1", (h,)
                    ).fetchone()
                if exists:
                    continue
                res = await self.add(
                    layer=item.get("layer") or "C",
                    title=item.get("title") or "imported",
                    content=item.get("content") or "",
                    project=item.get("project"),
                    tags=item.get("tags"),
                    metadata=item.get("metadata"),
                    author=author,
                    source=source,
                    kind=item.get("kind") or "memory",
                    target=item.get("target"),
                    valid_from=item.get("valid_from"),
                    valid_to=item.get("valid_to"),
                    branch=item.get("branch") or "main",
                )
                added.append(res["id"])
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO handoff_log (project, author, direction, payload_sha256, created_at) VALUES (?, ?, 'import', ?, ?)",
                (delta.get("project") or "", author, delta.get("payload_sha256", ""), datetime.datetime.now(datetime.timezone.utc).isoformat()),
            )
            conn.commit()
        return {"success": True, "imported": len(added), "ids": added, "by": author}

    async def get_tail_context(
        self,
        query: str,
        project: str | None = None,
        top_k_per_layer: int = 3,
        min_similarity: float = 0.25,
    ) -> dict[str, Any]:
        """Compute one query embedding and return cache-friendly tail injection block."""
        clean_q = query.strip()
        if not clean_q:
            raise ValueError("query must not be empty")
        k = _clamp_top_k(top_k_per_layer, maximum=20)
        qv = await self.embedder.embed_one(clean_q)

        layer_a = self._search_by_vector(
            qv, layer="A", top_k=k, min_similarity=min_similarity
        )
        layer_b = self._search_by_vector(
            qv, layer="B", top_k=k, min_similarity=min_similarity
        )
        layer_c: list[dict[str, Any]] = []
        layer_p: list[dict[str, Any]] = []
        if project and project.strip():
            layer_c = self._search_by_vector(
                qv,
                layer="C",
                project=project.strip(),
                top_k=k,
                min_similarity=min_similarity,
            )
            layer_p = self._search_by_vector(
                qv,
                layer="P",
                project=project.strip(),
                top_k=k,
                min_similarity=min_similarity,
            )

        formatted = format_tail_context(
            layer_a_memories=layer_a,
            layer_b_memories=layer_b,
            layer_c_memories=layer_c,
            layer_p_memories=layer_p,
            query=clean_q,
        )
        return {
            "tail_context_injection": formatted,
            "matched_counts": {
                "layer_a": len(layer_a),
                "layer_b": len(layer_b),
                "layer_c": len(layer_c),
                "layer_p": len(layer_p),
            },
        }
