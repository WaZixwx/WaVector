"""Conservative, hash-verified source edits for coding agents.

No LSP dependency: the guard is (1) exactly one matching occurrence,
(2) optional symbol-scope check against the indexed chunk, (3) atomic write,
and (4) a post-write hash check. Anything ambiguous is refused.
"""

from __future__ import annotations

import hashlib
import os
import tempfile
from pathlib import Path
from typing import Any


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def locate_symbol_line(chunks: list[Any], offset: int) -> tuple[str | None, int | None]:
    """Return the symbol and 1-based start line containing a character offset."""
    for chunk in chunks:
        if int(chunk["start_line"]) <= offset <= int(chunk["end_line"]):
            return chunk["symbol"], int(chunk["start_line"])
    return None, None


def safe_replace(
    root: Path,
    path: str,
    old: str,
    new: str,
    symbol: str | None = None,
    dry_run: bool = True,
    chunks: list[Any] | None = None,
) -> dict[str, Any]:
    """Replace a single unique occurrence under strict guards."""
    if not old:
        raise ValueError("old text must not be empty")
    if old == new:
        raise ValueError("old and new text are identical")

    resolved_root = root.resolve()
    candidate = (resolved_root / path).resolve()
    if not candidate.is_relative_to(resolved_root):
        raise ValueError("path escapes project root")
    if candidate.is_symlink() or not candidate.is_file():
        raise ValueError("path must be a regular file, not a symlink")

    original = candidate.read_text(encoding="utf-8")
    occurrences = original.count(old)
    if occurrences != 1:
        raise ValueError(f"expected exactly one occurrence, found {occurrences}")

    offset = original.index(old)
    line = original.count("\n", 0, offset) + 1
    matched_symbol, matched_start = (None, None)
    if chunks:
        matched_symbol, matched_start = locate_symbol_line(chunks, line)
    if symbol and matched_symbol != symbol:
        raise ValueError(
            f"symbol mismatch: expected {symbol!r}, chunk has {matched_symbol!r}"
        )

    updated = original.replace(old, new, 1)
    report = {
        "success": True,
        "path": path,
        "line": line,
        "symbol": matched_symbol,
        "chunk_start_line": matched_start,
        "before_hash": _sha256(original),
        "after_hash": _sha256(updated),
        "dry_run": dry_run,
    }
    if dry_run:
        return report

    fd, tmp_name = tempfile.mkstemp(dir=candidate.parent, prefix=".wavector-")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(updated)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, candidate)
    finally:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)

    if candidate.read_text(encoding="utf-8") != updated:
        raise RuntimeError("post-write verification failed")
    return report
