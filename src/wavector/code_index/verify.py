"""Read-only consistency audit: DB chunks vs. a fresh chunk of the disk.

Reports ghost files (DB has, disk lacks), missing files, file-hash drift and
chunk content/line drift as JSON. ``--fix`` delegates to the existing
``auto_sync_project`` instead of duplicating deletion logic.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from wavector.code_index.chunker import chunk_file, iter_files, read_file_hash


async def verify_project(
    code_index: Any, project: str, fix: bool = False
) -> dict[str, Any]:
    """Compare one registered project's index with its working tree."""
    root = code_index.get_project_root(project)
    if root is None or not root.is_dir():
        return {"project": project, "error": "project_root_unavailable"}

    root_resolved = root.resolve()
    disk_hashes: dict[str, str] = {}
    disk_paths: set[str] = set()
    unindexable: set[str] = set()
    for fp in iter_files(root_resolved, max_file_bytes=code_index.max_file_bytes):
        rel = fp.relative_to(root_resolved).as_posix()
        disk_paths.add(rel)
        h, _ = read_file_hash(fp, max_file_bytes=code_index.max_file_bytes)
        disk_hashes[rel] = h
        if not h:
            # Empty/binary/oversized: intentionally not indexed. Same rule as
            # chunk_file/read_file_hash, so it is not a "missing file".
            unindexable.add(rel)

    with code_index._connect() as conn:
        db_files = conn.execute(
            "SELECT path, file_hash, chunk_count FROM files WHERE project = ?",
            (project,),
        ).fetchall()
        db_chunks = conn.execute(
            "SELECT path, content, content_hash, start_line, end_line "
            "FROM chunks WHERE project = ? ORDER BY path, start_line",
            (project,),
        ).fetchall()

    db_by_path = {r["path"]: r for r in db_files}
    chunks_by_path: dict[str, list[Any]] = {}
    for row in db_chunks:
        chunks_by_path.setdefault(row["path"], []).append(row)

    ghost_files = sorted(
        rel
        for rel in (set(db_by_path) - disk_paths)
        if code_index._confirmed_removed(root_resolved, rel)
    )
    missing_files = sorted((disk_paths - set(db_by_path)) - unindexable)
    file_hash_mismatch: list[str] = []
    chunk_content_mismatch: list[str] = []
    line_drift: list[str] = []

    for rel in sorted(disk_paths & set(db_by_path)):
        db_hash = db_by_path[rel]["file_hash"]
        if disk_hashes[rel] != db_hash:
            file_hash_mismatch.append(rel)

        file_hash, chunks = chunk_file(
            root_resolved / rel, root_resolved, max_file_bytes=code_index.max_file_bytes
        )
        if not file_hash:
            continue  # unindexable now; reported via file_hash_mismatch above
        expected = [(c.content_hash, c.start_line, c.end_line) for c in chunks]
        actual = [
            (r["content_hash"], r["start_line"], r["end_line"])
            for r in chunks_by_path.get(rel, [])
        ]
        if [e[0] for e in expected] != [a[0] for a in actual]:
            chunk_content_mismatch.append(rel)
        elif expected != actual:
            line_drift.append(rel)

    report: dict[str, Any] = {
        "project": project,
        "files_on_disk": len(disk_paths),
        "files_in_db": len(db_by_path),
        "unindexable": sorted(unindexable),
        "ghost_files": ghost_files,
        "missing_files": missing_files,
        "file_hash_mismatch": file_hash_mismatch,
        "chunk_content_mismatch": chunk_content_mismatch,
        "line_drift": line_drift,
    }
    dirty = any(
        report[k]
        for k in (
            "ghost_files", "missing_files", "file_hash_mismatch",
            "chunk_content_mismatch", "line_drift",
        )
    )
    report["clean"] = not dirty

    if fix and dirty:
        repair = await code_index.auto_sync_project(project)
        report["fix"] = repair
        # Re-check after repair; report is authoritative on final state.
        return await verify_project(code_index, project, fix=False)

    return report
