"""Single-file backup and restore for the whole local data directory.

Uses SQLite's online backup API so a live WAL database is copied consistently,
then packs both databases plus data/artifacts into one tar.gz. No external
service is involved; moving that one archive moves the entire store.
"""

from __future__ import annotations

import shutil
import sqlite3
import tarfile
import tempfile
from pathlib import Path


def backup(data_dir: str | Path, output: str | Path) -> dict[str, object]:
    """Create one archive containing both databases and all artifacts."""
    root = Path(data_dir).expanduser().resolve()
    target = Path(output).expanduser().resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    files: list[str] = []
    with tempfile.TemporaryDirectory() as tmp:
        stage = Path(tmp) / "data"
        stage.mkdir()
        for name in ("memory.db", "code_index.db"):
            source = root / name
            if not source.is_file():
                continue
            src_conn = sqlite3.connect(f"file:{source}?mode=ro", uri=True)
            dst_conn = sqlite3.connect(stage / name)
            try:
                src_conn.backup(dst_conn)
            finally:
                src_conn.close()
                dst_conn.close()
            files.append(name)
        artifacts = root / "artifacts"
        if artifacts.is_dir():
            shutil.copytree(artifacts, stage / "artifacts")
            files.append("artifacts")
        with tarfile.open(target, "w:gz") as tar:
            tar.add(stage, arcname="data")
    return {"success": True, "archive": str(target), "included": files}


def restore(
    archive: str | Path, data_dir: str | Path, force: bool = False
) -> dict[str, object]:
    """Restore an archive into data_dir. Requires force to overwrite."""
    source = Path(archive).expanduser().resolve()
    root = Path(data_dir).expanduser().resolve()
    if not source.is_file():
        raise ValueError(f"archive not found: {source}")
    with tempfile.TemporaryDirectory() as tmp:
        with tarfile.open(source, "r:gz") as tar:
            members = tar.getnames()
            if "data/memory.db" not in members or "data/code_index.db" not in members:
                raise ValueError("archive does not contain both databases")
            tar.extractall(tmp, filter="data")
        stage = Path(tmp) / "data"
        for name in ("memory.db", "code_index.db"):
            if (root / name).exists() and not force:
                raise ValueError(f"{name} exists; pass force=True to overwrite")
        root.mkdir(parents=True, exist_ok=True)
        for name in ("memory.db", "code_index.db"):
            shutil.copy2(stage / name, root / name)
        staged_artifacts = stage / "artifacts"
        if staged_artifacts.is_dir():
            target_artifacts = root / "artifacts"
            if target_artifacts.exists() and not force:
                raise ValueError("artifacts exist; pass force=True to overwrite")
            if target_artifacts.exists():
                shutil.rmtree(target_artifacts)
            shutil.copytree(staged_artifacts, target_artifacts)
    return {"success": True, "restored_to": str(root)}
