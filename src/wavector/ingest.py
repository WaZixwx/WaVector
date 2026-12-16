"""Ingest local documents into layered memory without external connectors."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from wavector.code_index.chunker import chunk_file, _window_range

_SUPPORTED = {".md", ".txt", ".json", ".yaml", ".yml", ".toml", ".py", ".rs", ".wz", ".ts"}


async def ingest_file(
    memory: Any,
    path: str | Path,
    author: str,
    project: str | None = None,
    namespace: str = "default",
) -> dict[str, Any]:
    """Chunk a local document and write each chunk as a memory."""
    source = Path(path).expanduser().resolve()
    if not source.is_file():
        raise ValueError(f"document not found: {source}")
    if source.suffix.lower() not in _SUPPORTED:
        raise ValueError(f"unsupported document type: {source.suffix}")
    if source.stat().st_size > 512 * 1024:
        raise ValueError("document is too large to ingest")

    root = source.parent
    if source.suffix.lower() == ".md":
        _hash, chunks = chunk_file(source, root)
        spans = [(c.start_line, c.end_line, c.content) for c in chunks]
    else:
        lines = source.read_text(encoding="utf-8", errors="replace").splitlines()
        spans = [
            (start + 1, end, "\n".join(lines[start:end]).strip())
            for start, end in _window_range(0, len(lines))
        ]

    ids: list[int] = []
    written = 0
    for start_line, end_line, content in spans:
        if not content.strip():
            continue
        result = await memory.add(
            layer="C" if project else "B",
            title=f"{source.name}:{start_line}-{end_line}",
            content=content,
            project=project,
            author=author,
            source=str(source),
            kind="doc",
            namespace=namespace,
        )
        ids.append(int(result["id"]))
        written += 1
    return {"success": True, "document": str(source), "chunks": written, "ids": ids}
