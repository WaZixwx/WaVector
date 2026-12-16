"""SQLite FTS5 + dense vector multi-project code index store."""

from __future__ import annotations

import datetime
import sqlite3
import stat
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator, Sequence

import numpy as np

from wavector.code_index.chunker import (
    INDEXED_SUFFIXES,
    Chunk,
    chunk_file,
    embed_hash_of,
    format_chunk_for_embedding,
    iter_files,
    read_file_hash,
)
from wavector.code_index.edit import safe_replace
from wavector.code_index.graph import build_edges, pagerank
from wavector.code_index.locking import ReentrantFileLock
from wavector.embeddings import Embedder


class CodeIndex:
    """Multi-project isolated semantic + BM25 code index."""

    def __init__(
        self,
        db_path: Path,
        embedder: Embedder,
        batch_size: int = 32,
        max_file_bytes: int = 512 * 1024,
    ) -> None:
        self.db_path = Path(db_path)
        self.embedder = embedder
        self.batch_size = max(1, int(batch_size))
        self.max_file_bytes = int(max_file_bytes)
        self._lock = ReentrantFileLock(self.db_path.parent / "code_index.lock")

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        """Yield a connection that is always closed, even for long-running daemons."""
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA busy_timeout=30000")
        try:
            yield conn
            conn.commit()
        except BaseException:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _chunk_if_stable(
        self, path: Path, root: Path
    ) -> tuple[str, list[Chunk]] | None:
        """Chunk a file only if it was not modified while being read.

        Returns None on unstable reads (the caller keeps the previous index
        and retries next sweep) instead of storing a half-written snapshot.
        """
        try:
            before = path.stat()
        except OSError:
            return None
        file_hash, chunks = chunk_file(path, root, max_file_bytes=self.max_file_bytes)
        try:
            after = path.stat()
        except OSError:
            return None
        if (before.st_mtime_ns, before.st_size) != (after.st_mtime_ns, after.st_size):
            return None
        return file_hash, chunks

    @staticmethod
    def _confirmed_removed(root: Path, rel: str) -> bool:
        """Only ENOENT/ENOTDIR proves a path is gone.

        Transient errors (EACCES/EIO) must not turn into ghost cleanup.
        """
        try:
            (root / rel).lstat()
        except (FileNotFoundError, NotADirectoryError):
            return True
        except OSError:
            return False
        return False

    def init_db(self) -> None:
        """Create projects, files, chunks, FTS5 table and sync triggers."""
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS projects (
                    project TEXT PRIMARY KEY,
                    root TEXT NOT NULL,
                    indexed_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS files (
                    project TEXT NOT NULL,
                    path TEXT NOT NULL,
                    language TEXT NOT NULL,
                    mtime_ns INTEGER NOT NULL,
                    ctime_ns INTEGER NOT NULL DEFAULT 0,
                    size INTEGER NOT NULL,
                    file_hash TEXT NOT NULL,
                    chunk_count INTEGER NOT NULL,
                    PRIMARY KEY (project, path)
                );

                CREATE TABLE IF NOT EXISTS chunks (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    project TEXT NOT NULL,
                    path TEXT NOT NULL,
                    language TEXT NOT NULL,
                    symbol TEXT,
                    start_line INTEGER NOT NULL,
                    end_line INTEGER NOT NULL,
                    content TEXT NOT NULL,
                    embedding BLOB NOT NULL,
                    embed_hash TEXT
                );

                CREATE INDEX IF NOT EXISTS idx_chunks_project_path
                    ON chunks(project, path);
                CREATE INDEX IF NOT EXISTS idx_chunks_project_lang
                    ON chunks(project, language);

                CREATE TABLE IF NOT EXISTS edges (
                    project TEXT NOT NULL,
                    src_path TEXT NOT NULL,
                    src_symbol TEXT,
                    dst_path TEXT NOT NULL,
                    dst_symbol TEXT,
                    relation TEXT NOT NULL DEFAULT 'imports',
                    PRIMARY KEY (project, src_path, dst_path, relation)
                );
                CREATE INDEX IF NOT EXISTS idx_edges_dst ON edges(project, dst_path);

                CREATE TABLE IF NOT EXISTS chunk_embedding_cache (
                    content_hash TEXT PRIMARY KEY,
                    embed_hash TEXT,
                    embedding BLOB NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
                    content,
                    symbol,
                    path,
                    project UNINDEXED,
                    content='chunks',
                    content_rowid='id',
                    tokenize='unicode61 remove_diacritics 2'
                );

                CREATE TRIGGER IF NOT EXISTS chunks_ai AFTER INSERT ON chunks BEGIN
                    INSERT INTO chunks_fts(rowid, content, symbol, path, project)
                    VALUES (new.id, new.content, COALESCE(new.symbol, ''), new.path, new.project);
                END;

                CREATE TRIGGER IF NOT EXISTS chunks_ad AFTER DELETE ON chunks BEGIN
                    INSERT INTO chunks_fts(chunks_fts, rowid, content, symbol, path, project)
                    VALUES ('delete', old.id, old.content, COALESCE(old.symbol, ''), old.path, old.project);
                END;

                CREATE TRIGGER IF NOT EXISTS chunks_au AFTER UPDATE ON chunks BEGIN
                    INSERT INTO chunks_fts(chunks_fts, rowid, content, symbol, path, project)
                    VALUES ('delete', old.id, old.content, COALESCE(old.symbol, ''), old.path, old.project);
                    INSERT INTO chunks_fts(rowid, content, symbol, path, project)
                    VALUES (new.id, new.content, COALESCE(new.symbol, ''), new.path, new.project);
                END;
                """
            )
            cols_chunks = {r["name"] for r in conn.execute("PRAGMA table_info(chunks)")}
            if "content_hash" not in cols_chunks:
                conn.execute("ALTER TABLE chunks ADD COLUMN content_hash TEXT")
                conn.execute("UPDATE chunks SET content_hash = ''")
            if "embed_hash" not in cols_chunks:
                conn.execute("ALTER TABLE chunks ADD COLUMN embed_hash TEXT")

            cols_files = {r["name"] for r in conn.execute("PRAGMA table_info(files)")}
            if "ctime_ns" not in cols_files:
                conn.execute(
                    "ALTER TABLE files ADD COLUMN ctime_ns INTEGER NOT NULL DEFAULT 0"
                )

            cols_cache = {
                r["name"]
                for r in conn.execute("PRAGMA table_info(chunk_embedding_cache)")
            }
            if "embed_hash" not in cols_cache:
                conn.execute("ALTER TABLE chunk_embedding_cache ADD COLUMN embed_hash TEXT")
                # Old cache keys were content_hash (no File:/Symbol: header),
                # so those vectors can belong to a different file. Drop them.
                conn.execute("DELETE FROM chunk_embedding_cache")
            conn.commit()

    def list_projects(self) -> list[str]:
        """Return all registered project names sorted ascending."""
        self.init_db()
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT project FROM projects ORDER BY project ASC"
            ).fetchall()
            return [str(r["project"]) for r in rows]

    def get_project_root(self, project: str) -> Path | None:
        """Return registered root path for a project if present."""
        self.init_db()
        with self._connect() as conn:
            row = conn.execute(
                "SELECT root FROM projects WHERE project = ?",
                (project,),
            ).fetchone()
            return Path(row["root"]) if row else None

    async def _embed_chunks(
        self, chunks: Sequence[Chunk], force: bool = False
    ) -> list[np.ndarray]:
        """Embedding cache keyed by the exact text fed to the embedder.

        The key is ``embed_hash = sha256(format_chunk_for_embedding(chunk))``,
        which includes the File:/Symbol: headers. ``content_hash`` alone is
        unsafe: identical code in two files would share one header-baked vector.
        """
        self.init_db()
        # Defensive: callers should set it in chunk_file, but a fake/rebuilt
        # chunk may not. Compute from the real header text before caching.
        for c in chunks:
            if not c.embed_hash:
                c.embed_hash = embed_hash_of(c)
        cached: dict[str, np.ndarray] = {}
        if not force:
            with self._connect() as conn:
                hashes = [c.embed_hash for c in chunks]
                cached_rows = conn.execute(
                    f"SELECT embed_hash, embedding FROM chunk_embedding_cache WHERE embed_hash IN ({','.join('?' for _ in hashes)})",
                    hashes,
                ).fetchall() if hashes else []
            cached = {
                r["embed_hash"]: np.frombuffer(r["embedding"], dtype=np.float32)
                for r in cached_rows
            }
        to_compute = [c for c in chunks if c.embed_hash not in cached]
        for offset in range(0, len(to_compute), self.batch_size):
            batch = to_compute[offset : offset + self.batch_size]
            texts = [format_chunk_for_embedding(c) for c in batch]
            vecs = await self.embedder.embed(texts)
            for c, v in zip(batch, vecs):
                cached[c.embed_hash] = np.asarray(v, dtype=np.float32)
        now = datetime.datetime.now(datetime.timezone.utc).isoformat()
        with self._connect() as conn:
            for c in to_compute:
                conn.execute(
                    "INSERT OR REPLACE INTO chunk_embedding_cache "
                    "(content_hash, embed_hash, embedding, created_at) VALUES (?, ?, ?, ?)",
                    # Legacy readers look up content_hash; store the new key
                    # there too so they miss rather than reuse a stale vector.
                    (c.embed_hash, c.embed_hash, cached[c.embed_hash].tobytes(), now),
                )
            conn.commit()
        return [cached[c.embed_hash] for c in chunks]

    @staticmethod
    def _replace_edges(
        conn: sqlite3.Connection,
        project: str,
        rel: str,
        chunks: Sequence[Chunk],
        known_paths: set[str],
    ) -> None:
        """Rebuild the import edges for one file from its chunk text."""
        conn.execute("DELETE FROM edges WHERE project = ? AND src_path = ?", (project, rel))
        if not chunks:
            return
        text = "\n".join(c.content for c in chunks)
        for edge in build_edges(project, rel, text, known_paths):
            conn.execute(
                "INSERT OR IGNORE INTO edges "
                "(project, src_path, src_symbol, dst_path, dst_symbol, relation) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                edge,
            )

    async def _flush_pending(
        self,
        conn: sqlite3.Connection,
        project: str,
        pending: list[tuple[str, str, int, int, int, str, list[Chunk]]],
        stats: dict[str, Any],
        force: bool = False,
    ) -> None:
        if not pending:
            return
        all_chunks = [c for _, _, _, _, _, _, chunks in pending for c in chunks]
        vectors = await self._embed_chunks(all_chunks, force=force) if all_chunks else []

        vec_idx = 0
        # Embedding happens above, outside the lock; this critical section is
        # only the short DB replace, so agents are not blocked by Ollama calls.
        with self._lock.hold(), conn:
            known_paths = {
                r["path"]
                for r in conn.execute("SELECT path FROM files WHERE project = ?", (project,))
            }
            known_paths.update(entry[0] for entry in pending)
            for rel, lang, mtime_ns, ctime_ns, size, file_hash, chunks in pending:
                conn.execute(
                    "DELETE FROM chunks WHERE project = ? AND path = ?",
                    (project, rel),
                )
                for chunk in chunks:
                    vec = vectors[vec_idx]
                    vec_idx += 1
                    conn.execute(
                        """
                        INSERT INTO chunks (
                            project, path, language, symbol, start_line, end_line,
                            content, embedding, content_hash, embed_hash
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            project,
                            chunk.path,
                            chunk.language,
                            chunk.symbol,
                            chunk.start_line,
                            chunk.end_line,
                            chunk.content,
                            vec.astype(np.float32).tobytes(),
                            chunk.content_hash,
                            chunk.embed_hash,
                        ),
                    )
                if chunks:
                    conn.execute(
                        """
                        INSERT INTO files (
                            project, path, language, mtime_ns, ctime_ns, size,
                            file_hash, chunk_count
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                        ON CONFLICT(project, path) DO UPDATE SET
                            language = excluded.language,
                            mtime_ns = excluded.mtime_ns,
                            ctime_ns = excluded.ctime_ns,
                            size = excluded.size,
                            file_hash = excluded.file_hash,
                            chunk_count = excluded.chunk_count
                        """,
                        (
                            project, rel, lang, mtime_ns, ctime_ns,
                            size, file_hash, len(chunks),
                        ),
                    )
                else:
                    conn.execute(
                        "DELETE FROM files WHERE project = ? AND path = ?",
                        (project, rel),
                    )
                self._replace_edges(conn, project, rel, chunks, known_paths)
                stats["updated_files"] += 1
                stats["chunks"] += len(chunks)
                stats["embedded"] += len(chunks)
        pending.clear()

    async def build_index(
        self,
        root: str | Path,
        project: str | None = None,
        incremental: bool = True,
        force: bool = False,
    ) -> dict[str, Any]:
        """Build or incrementally update the semantic index for a project directory."""
        root_path = Path(root).expanduser().resolve()
        if not root_path.exists() or not root_path.is_dir():
            raise ValueError(f"Project root does not exist or is not a directory: {root_path}")

        proj_name = (project or root_path.name).strip()
        if not proj_name:
            raise ValueError("Project name must not be empty")

        self.init_db()
        disk_files = list(iter_files(root_path, max_file_bytes=self.max_file_bytes))

        result: dict[str, Any] = {
            "project": proj_name,
            "root": str(root_path),
            "files": 0,
            "updated_files": 0,
            "unchanged_files": 0,
            "removed_files": 0,
            "chunks": 0,
            "embedded": 0,
            "skipped": 0,
        }

        with self._connect() as conn:
            existing_rows = conn.execute(
                "SELECT path, mtime_ns, ctime_ns, size, file_hash FROM files WHERE project = ?",
                (proj_name,),
            ).fetchall()
            existing = {
                row["path"]: (
                    row["mtime_ns"], row["ctime_ns"], row["size"], row["file_hash"]
                )
                for row in existing_rows
            }

            if not incremental:
                with self._lock.hold(), conn:
                    conn.execute("DELETE FROM chunks WHERE project = ?", (proj_name,))
                    conn.execute("DELETE FROM files WHERE project = ?", (proj_name,))
                    conn.execute("DELETE FROM edges WHERE project = ?", (proj_name,))
                existing.clear()

            disk_paths: set[str] = set()
            skipped_paths: set[str] = set()
            pending: list[tuple[str, str, int, int, int, str, list[Chunk]]] = []
            pending_chunk_count = 0

            for fp in disk_files:
                rel = fp.resolve().relative_to(root_path).as_posix()
                try:
                    st = fp.stat()
                except FileNotFoundError:
                    # Confirmed gone: let stale cleanup remove the index row.
                    result["skipped"] += 1
                    continue
                except OSError:
                    # Transient (EACCES/EIO/etc.): keep the old index row.
                    result["skipped"] += 1
                    skipped_paths.add(rel)
                    continue

                prev = existing.get(rel)
                sig = (st.st_mtime_ns, st.st_ctime_ns, st.st_size)
                if incremental and prev and (prev[0], prev[1], prev[2]) == sig:
                    disk_paths.add(rel)
                    result["files"] += 1
                    result["unchanged_files"] += 1
                    continue

                snapshot = self._chunk_if_stable(fp, root_path)
                if snapshot is None:
                    # Changed while reading or transient stat failure: keep the
                    # previous index and retry on the next sweep.
                    result["skipped"] += 1
                    skipped_paths.add(rel)
                    continue
                file_hash, chunks = snapshot
                if not file_hash:
                    # Unindexable per shared rule: drop any stale entry here.
                    disk_paths.add(rel)
                    result["skipped"] += 1
                    with self._lock.hold(), conn:
                        conn.execute(
                            "DELETE FROM chunks WHERE project = ? AND path = ?",
                            (proj_name, rel),
                        )
                        conn.execute(
                            "DELETE FROM files WHERE project = ? AND path = ?",
                            (proj_name, rel),
                        )
                        conn.execute(
                            "DELETE FROM edges WHERE project = ? AND src_path = ?",
                            (proj_name, rel),
                        )
                    result["removed_files"] += 1
                    continue

                disk_paths.add(rel)
                result["files"] += 1

                if incremental and prev and prev[3] == file_hash:
                    with self._lock.hold(), conn:
                        conn.execute(
                            "UPDATE files SET mtime_ns = ?, ctime_ns = ?, size = ? "
                            "WHERE project = ? AND path = ?",
                            (
                                st.st_mtime_ns, st.st_ctime_ns, st.st_size,
                                proj_name, rel,
                            ),
                        )
                    result["unchanged_files"] += 1
                    continue

                lang = fp.suffix.lower().lstrip(".") or "text"
                pending.append(
                    (
                        rel, lang, st.st_mtime_ns, st.st_ctime_ns,
                        st.st_size, file_hash, chunks,
                    )
                )
                pending_chunk_count += len(chunks)

                if pending_chunk_count >= self.batch_size:
                    await self._flush_pending(conn, proj_name, pending, result, force=force)
                    pending_chunk_count = 0

            await self._flush_pending(conn, proj_name, pending, result, force=force)

            stale_paths = sorted(
                rel
                for rel in ((set(existing) - disk_paths) - skipped_paths)
                if self._confirmed_removed(root_path, rel)
            )
            if stale_paths:
                with self._lock.hold(), conn:
                    for rel in stale_paths:
                        conn.execute(
                            "DELETE FROM chunks WHERE project = ? AND path = ?",
                            (proj_name, rel),
                        )
                        conn.execute(
                            "DELETE FROM files WHERE project = ? AND path = ?",
                            (proj_name, rel),
                        )
                        conn.execute(
                            "DELETE FROM edges WHERE project = ? AND src_path = ?",
                            (proj_name, rel),
                        )
                result["removed_files"] = len(stale_paths)

            now = datetime.datetime.now(datetime.timezone.utc).isoformat()
            with self._lock.hold(), conn:
                conn.execute(
                    """
                    INSERT INTO projects (project, root, indexed_at)
                    VALUES (?, ?, ?)
                    ON CONFLICT(project) DO UPDATE SET
                        root = excluded.root,
                        indexed_at = excluded.indexed_at
                    """,
                    (proj_name, str(root_path), now),
                )

        return result

    async def sync_files(
        self,
        project: str,
        paths: Sequence[str | Path],
        force: bool = False,
    ) -> dict[str, Any]:
        """Incrementally sync specific files inside a registered project."""
        proj_name = project.strip()
        if not proj_name:
            raise ValueError("project must not be empty")
        root_path = self.get_project_root(proj_name)
        if root_path is None:
            raise ValueError(f"Project '{proj_name}' is not indexed yet")
        root_resolved = root_path.resolve()

        validated: list[tuple[str, Path]] = []
        for raw_p in paths:
            p_obj = Path(raw_p)
            candidate = p_obj if p_obj.is_absolute() else (root_resolved / p_obj)
            if candidate.is_symlink():
                raise ValueError(f"Path must not be a symlink: {raw_p}")
            resolved = candidate.resolve()
            if not resolved.is_relative_to(root_resolved):
                raise ValueError(f"Path escapes project root: {raw_p}")
            rel = resolved.relative_to(root_resolved).as_posix()
            validated.append((rel, candidate))

        stats: dict[str, Any] = {
            "project": proj_name,
            "updated_files": 0,
            "unchanged_files": 0,
            "removed_files": 0,
            "chunks": 0,
            "embedded": 0,
        }

        with self._connect() as conn:
            pending: list[tuple[str, str, int, int, int, str, list[Chunk]]] = []
            pending_count = 0

            for rel, candidate in validated:
                # Classify the path before touching the index. Only a
                # confirmed removal may delete rows; transient errors must
                # keep the previous index (no ghost cleanup on EACCES/EIO).
                remove = False
                try:
                    st = candidate.lstat()
                except (FileNotFoundError, NotADirectoryError):
                    remove = True
                except OSError:
                    stats["unchanged_files"] += 1
                    continue
                else:
                    if (
                        candidate.is_symlink()
                        or not stat.S_ISREG(st.st_mode)
                        or candidate.suffix.lower() not in INDEXED_SUFFIXES
                    ):
                        remove = True

                if remove:
                    with self._lock.hold(), conn:
                        c1 = conn.execute(
                            "DELETE FROM chunks WHERE project = ? AND path = ?",
                            (proj_name, rel),
                        ).rowcount
                        c2 = conn.execute(
                            "DELETE FROM files WHERE project = ? AND path = ?",
                            (proj_name, rel),
                        ).rowcount
                        conn.execute(
                            "DELETE FROM edges WHERE project = ? AND src_path = ?",
                            (proj_name, rel),
                        )
                    if c1 or c2:
                        stats["removed_files"] += 1
                    continue

                row = conn.execute(
                    "SELECT file_hash FROM files WHERE project = ? AND path = ?",
                    (proj_name, rel),
                ).fetchone()
                snapshot = self._chunk_if_stable(candidate, root_resolved)
                if snapshot is None:
                    stats["unchanged_files"] += 1
                    continue
                file_hash, chunks = snapshot
                if not file_hash:
                    with self._lock.hold(), conn:
                        conn.execute(
                            "DELETE FROM chunks WHERE project = ? AND path = ?",
                            (proj_name, rel),
                        )
                        conn.execute(
                            "DELETE FROM files WHERE project = ? AND path = ?",
                            (proj_name, rel),
                        )
                        conn.execute(
                            "DELETE FROM edges WHERE project = ? AND src_path = ?",
                            (proj_name, rel),
                        )
                    # Only report a removal if an index row actually existed;
                    # unindexable files that were never indexed are a no-op.
                    if row is not None:
                        stats["removed_files"] += 1
                    continue

                st = candidate.stat()
                if row and row["file_hash"] == file_hash and not force:
                    with self._lock.hold(), conn:
                        conn.execute(
                            "UPDATE files SET mtime_ns = ?, ctime_ns = ?, size = ? "
                            "WHERE project = ? AND path = ?",
                            (
                                st.st_mtime_ns, st.st_ctime_ns, st.st_size,
                                proj_name, rel,
                            ),
                        )
                    stats["unchanged_files"] += 1
                    continue

                lang = candidate.suffix.lower().lstrip(".") or "text"
                pending.append(
                    (
                        rel, lang, st.st_mtime_ns, st.st_ctime_ns,
                        st.st_size, file_hash, chunks,
                    )
                )
                pending_count += len(chunks)
                if pending_count >= self.batch_size:
                    await self._flush_pending(conn, proj_name, pending, stats, force=force)
                    pending_count = 0

            await self._flush_pending(conn, proj_name, pending, stats, force=force)

        return stats

    async def auto_sync_project(self, project: str) -> dict[str, Any]:
        """Fast (mtime, ctime, size) check; sync only real deltas.

        Transient stat failures are kept out of ghost detection. Hash-level
        reconciliation is the daemon's deep sweep / ``verify`` tool's job.
        """
        root_path = self.get_project_root(project)
        if root_path is None or not root_path.is_dir():
            return {"synced": False, "reason": "project_root_unavailable"}

        root_resolved = root_path.resolve()
        disk_stat: dict[str, tuple[int, int, int]] = {}
        uncertain: set[str] = set()
        for fp in iter_files(root_resolved, max_file_bytes=self.max_file_bytes):
            try:
                st = fp.stat()
            except FileNotFoundError:
                continue  # vanished since discovery; stale cleanup handles it
            except OSError:
                uncertain.add(fp.relative_to(root_resolved).as_posix())
                continue
            rel = fp.relative_to(root_resolved).as_posix()
            disk_stat[rel] = (st.st_mtime_ns, st.st_ctime_ns, st.st_size)

        with self._connect() as conn:
            db_rows = conn.execute(
                "SELECT path, mtime_ns, ctime_ns, size FROM files WHERE project = ?",
                (project,),
            ).fetchall()
            db_stat = {
                r["path"]: (r["mtime_ns"], r["ctime_ns"], r["size"]) for r in db_rows
            }

        removed = sorted(
            rel
            for rel in ((set(db_stat) - set(disk_stat)) - uncertain)
            if self._confirmed_removed(root_resolved, rel)
        )
        changed = sorted(
            rel for rel, ms in disk_stat.items() if db_stat.get(rel) != ms
        )
        if not removed and not changed:
            return {
                "synced": True,
                "updated_files": 0,
                "unchanged_files": len(disk_stat),
                "removed_files": 0,
            }

        sync_res = await self.sync_files(project, [*removed, *changed])
        sync_res["synced"] = True
        return sync_res

    async def reconcile_hashes(self, project: str) -> dict[str, Any]:
        """L2 deep sweep: full sha256 comparison against the disk.

        This catches content changes that preserve mtime/ctime/size, which the
        fast path cannot see. It is also a periodic self-check for any DB/disk
        drift left by an interrupted write or a cross-process race.
        """
        root = self.get_project_root(project)
        if root is None or not root.is_dir():
            return {"synced": False, "reason": "project_root_unavailable"}
        root_resolved = root.resolve()

        disk: dict[str, str] = {}
        for fp in iter_files(root_resolved, max_file_bytes=self.max_file_bytes):
            rel = fp.relative_to(root_resolved).as_posix()
            file_hash, _ = read_file_hash(fp, max_file_bytes=self.max_file_bytes)
            disk[rel] = file_hash  # "" => no longer indexable, drop its rows
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT path, file_hash FROM files WHERE project = ?",
                (project,),
            ).fetchall()
        db_hash = {r["path"]: r["file_hash"] for r in rows}

        changed: list[str] = []
        for rel, h in disk.items():
            if h:
                if h != db_hash.get(rel):
                    changed.append(rel)
            elif rel in db_hash:
                # Became unindexable (empty/binary/oversized): drop old rows.
                # If it was never indexed, do nothing (avoid endless no-op work).
                changed.append(rel)
        removed = sorted(set(db_hash) - set(disk))
        if not changed and not removed:
            return {
                "synced": True, "deep": True, "updated_files": 0,
                "unchanged_files": len(disk), "removed_files": 0,
            }
        res = await self.sync_files(project, [*removed, *changed])
        res["synced"] = True
        res["deep"] = True
        return res

    async def auto_sync_all(self) -> dict[str, dict[str, Any]]:
        """Fast (mtime, ctime, size) delta sync across all registered projects."""
        results: dict[str, dict[str, Any]] = {}
        for proj in self.list_projects():
            results[proj] = await self.auto_sync_project(proj)
        return results

    async def prune_cache(
        self, max_rows: int = 100_000, ttl_days: int = 30
    ) -> dict[str, int]:
        """Bound the embedding cache by TTL then row count (daemon L3)."""
        cutoff = (
            datetime.datetime.now(datetime.timezone.utc)
            - datetime.timedelta(days=ttl_days)
        ).isoformat()
        with self._lock.hold(), self._connect() as conn:
            expired = conn.execute(
                "DELETE FROM chunk_embedding_cache WHERE created_at < ?", (cutoff,)
            ).rowcount
            total = conn.execute(
                "SELECT COUNT(*) FROM chunk_embedding_cache"
            ).fetchone()[0]
            excess = max(0, int(total) - max(0, int(max_rows)))
            if excess:
                conn.execute(
                    "DELETE FROM chunk_embedding_cache WHERE embed_hash IN "
                    "(SELECT embed_hash FROM chunk_embedding_cache "
                    " ORDER BY created_at ASC LIMIT ?)",
                    (excess,),
                )
        return {"expired": expired, "excess_deleted": excess}

    async def rebuild(
        self,
        project: str,
        mode: str = "full",
        chunks: Sequence[str | int] | None = None,
        files: Sequence[str | Path] | None = None,
        force: bool = True,
    ) -> dict[str, Any]:
        """Explicit recompute: full project, named/numbered chunks, or whole files.

        No recompute argument -> mode='full' and force=True (overwrite cache).
        """
        proj = project.strip()
        if not proj:
            raise ValueError("project must not be empty")
        root = self.get_project_root(proj)
        if root is None:
            raise ValueError(f"Project not indexed: {proj}")
        mode = mode.strip().lower()
        if mode not in ("full", "chunks", "files"):
            raise ValueError("mode must be full | chunks | files")
        if mode == "full":
            res = await self.build_index(root, proj, incremental=False, force=True)
            res["mode"] = "full"
            return res
        if mode == "files":
            if not files:
                raise ValueError("files must be provided for mode='files'")
            res = await self.sync_files(proj, files, force=True)
            res["mode"] = "files"
            return res
        if not chunks:
            raise ValueError("chunks must be provided for mode='chunks'")
        targets: list[tuple[int, Chunk]] = []
        cols = (
            "id, path, language, symbol, start_line, end_line, "
            "content, content_hash"
        )
        with self._connect() as conn:
            for key in chunks:
                if isinstance(key, int) or str(key).isdigit():
                    rows = conn.execute(
                        f"SELECT {cols} FROM chunks WHERE project=? AND id=?",
                        (proj, int(key)),
                    ).fetchall()
                else:
                    rows = conn.execute(
                        f"SELECT {cols} FROM chunks WHERE project=? AND symbol=?",
                        (proj, str(key)),
                    ).fetchall()
                for r in rows:
                    ch = Chunk(
                        path=r["path"],
                        language=r["language"],
                        symbol=r["symbol"],
                        start_line=r["start_line"],
                        end_line=r["end_line"],
                        content=r["content"],
                        file_hash="",  # not needed for embedding; content identity is content_hash
                        content_hash=r["content_hash"] or "",
                    )
                    ch.embed_hash = embed_hash_of(ch)
                    targets.append((int(r["id"]), ch))
        if not targets:
            return {"success": True, "project": proj, "mode": mode, "recomputed": 0}
        vecs = await self._embed_chunks([ch for _, ch in targets], force=force)
        with self._lock.hold(), self._connect() as conn:
            for (cid, ch), vec in zip(targets, vecs):
                conn.execute(
                    "UPDATE chunks SET embedding = ?, content_hash = ?, embed_hash = ? "
                    "WHERE id = ?",
                    (
                        np.asarray(vec, dtype=np.float32).tobytes(),
                        ch.content_hash,
                        ch.embed_hash,
                        cid,
                    ),
                )
            conn.commit()
        return {"success": True, "project": proj, "mode": mode, "recomputed": len(targets)}

    def delete_project(self, project: str) -> dict[str, Any]:
        """Remove all indexed files, chunks, and metadata for a project."""
        proj_name = project.strip()
        if not proj_name:
            raise ValueError("project must not be empty")
        self.init_db()
        with self._lock.hold(), self._connect() as conn:
            with conn:
                chunks_deleted = conn.execute(
                    "DELETE FROM chunks WHERE project = ?",
                    (proj_name,),
                ).rowcount
                files_deleted = conn.execute(
                    "DELETE FROM files WHERE project = ?",
                    (proj_name,),
                ).rowcount
                conn.execute("DELETE FROM edges WHERE project = ?", (proj_name,))
                proj_deleted = conn.execute(
                    "DELETE FROM projects WHERE project = ?",
                    (proj_name,),
                ).rowcount
        return {
            "success": proj_deleted > 0 or files_deleted > 0 or chunks_deleted > 0,
            "project": proj_name,
            "deleted_files": files_deleted,
            "deleted_chunks": chunks_deleted,
        }

    def safe_replace(
        self,
        project: str,
        path: str,
        old: str,
        new: str,
        symbol: str | None = None,
        dry_run: bool = True,
    ) -> dict[str, Any]:
        """Guard-backed source edit; dry-run by default."""
        root = self.get_project_root(project)
        if root is None or not root.is_dir():
            raise ValueError(f"Project not indexed: {project}")
        with self._connect() as conn:
            chunks = [dict(r) for r in conn.execute(
                "SELECT symbol, start_line, end_line FROM chunks WHERE project = ? AND path = ?",
                (project, path),
            ).fetchall()]
        return safe_replace(root, path, old, new, symbol, dry_run, chunks)

    def find_references(self, project: str, path: str, symbol: str | None = None) -> list[str]:
        """Return files that import the given file (or symbol, when recorded)."""
        self.init_db()
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT src_path FROM edges WHERE project = ? AND dst_path = ?",
                (project, path),
            ).fetchall()
        return sorted({str(r["src_path"]) for r in rows})

    def impact(
        self,
        project: str,
        path: str,
        symbol: str | None = None,
        depth: int = 2,
    ) -> dict[str, Any]:
        """Transitively affected files if `path` changes (reverse import BFS)."""
        self.init_db()
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT src_path, dst_path FROM edges WHERE project = ?", (project,)
            ).fetchall()
        reverse: dict[str, set[str]] = {}
        for r in rows:
            reverse.setdefault(str(r["dst_path"]), set()).add(str(r["src_path"]))
        seen = {path}
        frontier = [path]
        layers: list[list[str]] = []
        for _ in range(max(0, min(5, int(depth)))):
            following: list[str] = []
            for node in frontier:
                for src in sorted(reverse.get(node, set())):
                    if src not in seen:
                        seen.add(src)
                        following.append(src)
            if not following:
                break
            layers.append(sorted(following))
            frontier = following
        return {
            "project": project,
            "path": path,
            "symbol": symbol,
            "depth": depth,
            "affected": sorted(seen - {path}),
            "layers": layers,
        }

    def graph_stats(self, project: str | None = None) -> dict[str, Any]:
        """Edge count and most central files by PageRank."""
        self.init_db()
        with self._connect() as conn:
            if project and project.strip():
                rows = conn.execute(
                    "SELECT src_path, dst_path FROM edges WHERE project = ?",
                    (project.strip(),),
                ).fetchall()
            else:
                rows = conn.execute("SELECT project, src_path, dst_path FROM edges").fetchall()
        pairs = [(str(r["src_path"]), str(r["dst_path"])) for r in rows]
        ranked = sorted(pagerank(pairs).items(), key=lambda item: item[1], reverse=True)[:10]
        return {"edges": len(pairs), "top": [{"path": p, "rank": round(s, 4)} for p, s in ranked]}

    def stats(self, project: str | None = None) -> dict[str, Any]:
        """Return index statistics globally or for a specific project."""
        self.init_db()
        with self._connect() as conn:
            if project and project.strip():
                proj = project.strip()
                row = conn.execute(
                    """
                    SELECT
                        (SELECT COUNT(*) FROM files WHERE project = ?),
                        (SELECT COUNT(*) FROM chunks WHERE project = ?),
                        (SELECT root FROM projects WHERE project = ?),
                        (SELECT indexed_at FROM projects WHERE project = ?)
                    """,
                    (proj, proj, proj, proj),
                ).fetchone()
                return {
                    "project": proj,
                    "root": row[2],
                    "indexed_at": row[3],
                    "files": row[0] or 0,
                    "chunks": row[1] or 0,
                    "embedded": row[1] or 0,
                }

            proj_rows = conn.execute(
                """
                SELECT p.project, p.root, p.indexed_at,
                       COUNT(DISTINCT f.path) AS file_count,
                       COALESCE(SUM(f.chunk_count), 0) AS chunk_count
                FROM projects p
                LEFT JOIN files f ON f.project = p.project
                GROUP BY p.project
                ORDER BY p.project ASC
                """
            ).fetchall()
            totals = conn.execute(
                "SELECT COUNT(*), (SELECT COUNT(*) FROM chunks) FROM files"
            ).fetchone()
            return {
                "projects": [
                    {
                        "project": r["project"],
                        "root": r["root"],
                        "indexed_at": r["indexed_at"],
                        "files": r["file_count"] or 0,
                        "chunks": r["chunk_count"] or 0,
                    }
                    for r in proj_rows
                ],
                "total_files": totals[0] or 0,
                "total_chunks": totals[1] or 0,
            }
