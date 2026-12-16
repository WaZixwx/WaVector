"""Structure-aware multi-language file discovery and chunking."""

from __future__ import annotations

import hashlib
import os
import re
import stat
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator

DEFAULT_EXCLUDE_DIRS: frozenset[str] = frozenset(
    {
        ".git",
        "node_modules",
        "target",
        ".venv",
        "venv",
        "dist",
        "build",
        "__pycache__",
        ".cache",
        "coverage",
        ".idea",
        ".vscode",
        "wasm",
        ".mypy_cache",
        ".pytest_cache",
        ".ruff_cache",
        ".next",
        ".nuxt",
        ".turbo",
        "uploads",
    }
)

EXCLUDE_FILENAMES: frozenset[str] = frozenset(
    {
        ".wamemory.json",
        "package-lock.json",
        "pnpm-lock.yaml",
        "yarn.lock",
        "composer.lock",
        "Cargo.lock",
    }
)

INDEXED_SUFFIXES: frozenset[str] = frozenset(
    {
        ".rs",
        ".wz",
        ".ts",
        ".tsx",
        ".js",
        ".jsx",
        ".mjs",
        ".cjs",
        ".vue",
        ".go",
        ".py",
        ".kt",
        ".kts",
        ".swift",
        ".java",
        ".c",
        ".cpp",
        ".cc",
        ".h",
        ".hpp",
        ".md",
        ".toml",
        ".yaml",
        ".yml",
        ".json",
        ".conf",
        ".sh",
        ".bash",
        ".sql",
        ".html",
        ".scss",
        ".css",
    }
)

CHUNK_LINES = 60
CHUNK_OVERLAP = 12
MIN_CHUNK_CHARS = 15

_CODE_PATTERNS: dict[str, re.Pattern[str]] = {
    ".rs": re.compile(
        r"^\s*(?:pub(?:\([^)]*\))?\s+)?(?:async\s+)?(?:unsafe\s+)?fn\s+(\w+)"
        r"|^\s*(?:pub(?:\([^)]*\))?\s+)?(?:struct|enum|trait|mod|type)\s+(\w+)"
        r"|^\s*impl(?:<[^>]*>)?\s+(?:[\w:]+\s+for\s+)?([\w:]+)"
    ),
    ".wz": re.compile(
        r"^\s*(?:extern\s+)?fn\s+(\w+)"
        r"|^\s*(?:extern\s+)?struct\s+(\w+)"
        r"|^\s*(?:enum|trait|domain|theorem|macro|type)\s+(\w+)"
        r"|^\s*(?:abortive\s+)?effect\s+(\w+)"
        r"|^\s*impl(?:<[^>]*>)?\s+(?:[\w:]+\s+for\s+)?([\w:]+)"
    ),
    ".ts": re.compile(
        r"^\s*(?:export\s+(?:default\s+)?)?(?:async\s+)?function\s+(\w+)"
        r"|^\s*(?:export\s+(?:default\s+)?)?(?:abstract\s+)?class\s+(\w+)"
        r"|^\s*(?:export\s+)?(?:interface|type|enum)\s+(\w+)"
        r"|^\s*export\s+(?:const|let)\s+(\w+)\s*="
    ),
    ".tsx": re.compile(
        r"^\s*(?:export\s+(?:default\s+)?)?(?:async\s+)?function\s+(\w+)"
        r"|^\s*(?:export\s+(?:default\s+)?)?(?:abstract\s+)?class\s+(\w+)"
        r"|^\s*(?:export\s+)?(?:interface|type|enum)\s+(\w+)"
        r"|^\s*export\s+(?:const|let)\s+(\w+)\s*="
    ),
    ".js": re.compile(
        r"^\s*(?:export\s+(?:default\s+)?)?(?:async\s+)?function\s+(\w+)"
        r"|^\s*(?:export\s+(?:default\s+)?)?class\s+(\w+)"
        r"|^\s*export\s+(?:const|let)\s+(\w+)\s*="
    ),
    ".jsx": re.compile(
        r"^\s*(?:export\s+(?:default\s+)?)?(?:async\s+)?function\s+(\w+)"
        r"|^\s*(?:export\s+(?:default\s+)?)?class\s+(\w+)"
        r"|^\s*export\s+(?:const|let)\s+(\w+)\s*="
    ),
    ".mjs": re.compile(
        r"^\s*(?:export\s+(?:default\s+)?)?(?:async\s+)?function\s+(\w+)"
        r"|^\s*(?:export\s+(?:default\s+)?)?class\s+(\w+)"
        r"|^\s*export\s+(?:const|let)\s+(\w+)\s*="
    ),
    ".cjs": re.compile(
        r"^\s*(?:async\s+)?function\s+(\w+)|^\s*class\s+(\w+)"
    ),
    ".go": re.compile(
        r"^func\s+(?:\([^)]*\)\s*)?(\w+)|^type\s+(\w+)\s+(?:struct|interface)"
    ),
    ".py": re.compile(
        r"^\s*(?:async\s+)?def\s+(\w+)|^\s*class\s+(\w+)"
    ),
    ".kt": re.compile(
        r"^\s*(?:(?:public|private|internal|protected|suspend|override|open|data|sealed|abstract|inline)\s+)*(?:fun|class|interface|object|enum\s+class)\s+(\w+)"
    ),
    ".kts": re.compile(
        r"^\s*(?:suspend\s+)?fun\s+(\w+)|^\s*(?:class|object)\s+(\w+)"
    ),
    ".swift": re.compile(
        r"^\s*(?:(?:public|private|internal|fileprivate|open|static|class|override|mutating)\s+)*(?:func|class|struct|enum|protocol|extension|actor)\s+(\w+)"
    ),
    ".java": re.compile(
        r"^\s*(?:(?:public|private|protected|static|final|abstract)\s+)*(?:class|interface|enum|record)\s+(\w+)"
    ),
    ".c": re.compile(r"^(?:static\s+)?(?:inline\s+)?[\w*]+\s+(\w+)\s*\("),
    ".cpp": re.compile(r"^\s*(?:class|struct|enum|namespace)\s+(\w+)"),
    ".cc": re.compile(r"^\s*(?:class|struct|enum|namespace)\s+(\w+)"),
    ".h": re.compile(r"^\s*(?:class|struct|enum|typedef)\s+(\w+)"),
    ".hpp": re.compile(r"^\s*(?:class|struct|enum|namespace)\s+(\w+)"),
    ".sql": re.compile(
        r"^\s*CREATE\s+(?:OR\s+REPLACE\s+)?(?:TABLE|VIEW|INDEX|FUNCTION|PROCEDURE|TRIGGER)\s+(?:IF\s+NOT\s+EXISTS\s+)?([\w.\"]+)",
        re.IGNORECASE,
    ),
    ".sh": re.compile(r"^\s*(?:function\s+)?([A-Za-z_]\w*)\s*\(\s*\)"),
    ".bash": re.compile(r"^\s*(?:function\s+)?([A-Za-z_]\w*)\s*\(\s*\)"),
}

_VUE_BLOCK_START = re.compile(r"^<(template|script|style)(?:\s|>|$)", re.IGNORECASE)
_FENCE_RE = re.compile(r"^\s*(```|~~~)")
_HEADING_RE = re.compile(r"^(#{1,4})\s+(.+?)\s*$")


@dataclass(slots=True)
class Chunk:
    """A single indexed text/code segment (always a complete syntax unit)."""

    path: str
    language: str
    symbol: str | None
    start_line: int
    end_line: int
    content: str
    file_hash: str
    content_hash: str = ""
    embed_hash: str = ""


def embed_hash_of(chunk: Chunk) -> str:
    """Key for the embedding cache.

    Embeddings are computed over ``format_chunk_for_embedding(chunk)`` which
    includes File:/Symbol: headers; the key must cover the *same* text. Using
    ``content_hash`` here would make identical code in different files share
    one vector baked with the first file's header (wrong). `content_hash`
    remains the content identity for diff/verify.
    """
    return hashlib.sha256(format_chunk_for_embedding(chunk).encode("utf-8")).hexdigest()


def read_file_hash(path: Path, max_file_bytes: int = 512 * 1024) -> tuple[str, bytes]:
    """Read + sha256 a file using the same validity rules as ``chunk_file``.

    Returns ``(hash, raw)``; ``(\"\", b\"\")`` for unreadable/empty/binary/oversized
    files so callers share one definition of "indexable".
    """
    try:
        raw = path.read_bytes()
    except OSError:
        return "", b""
    if not raw or len(raw) > max_file_bytes or is_binary_bytes(raw):
        return "", b""
    return hashlib.sha256(raw).hexdigest(), raw


def is_binary_bytes(raw: bytes) -> bool:
    """Detect binary content by inspecting leading bytes for NUL."""
    return b"\x00" in raw[:8192]


def format_chunk_for_embedding(chunk: Chunk) -> str:
    """Enrich chunk text with path and symbol metadata for embedding only."""
    header = [f"File: {chunk.path}"]
    if chunk.symbol:
        header.append(f"Symbol: {chunk.symbol}")
    return "\n".join(header) + "\n\n" + chunk.content


def iter_files(
    root: Path,
    exclude_dirs: frozenset[str] = DEFAULT_EXCLUDE_DIRS,
    indexed_suffixes: frozenset[str] = INDEXED_SUFFIXES,
    max_file_bytes: int = 512 * 1024,
) -> Iterator[Path]:
    """Yield indexable regular files inside root without following symlinks.

    Symlinks are filtered before stat, so paths produced by os.walk from the
    resolved root cannot escape it. One stat() confirms a regular file and
    applies the size cutoff, keeping the disk set identical to what
    ``chunk_file`` can actually index (no oversized-file false "changes").
    """
    resolved_root = root.resolve()
    for dirpath, dirnames, filenames in os.walk(resolved_root, followlinks=False):
        safe_dirs: list[str] = []
        for d in dirnames:
            if d in exclude_dirs or d.startswith("."):
                continue
            try:
                if (Path(dirpath) / d).is_symlink():
                    continue
            except OSError:
                continue  # transient; treat as absent this pass
            safe_dirs.append(d)
        dirnames[:] = sorted(safe_dirs)
        for name in sorted(filenames):
            if name in EXCLUDE_FILENAMES:
                continue
            candidate = Path(dirpath) / name
            try:
                if candidate.is_symlink():
                    continue
            except OSError:
                continue
            if candidate.suffix.lower() not in indexed_suffixes:
                continue
            try:
                st = candidate.stat()
            except OSError:
                continue
            if (
                not stat.S_ISREG(st.st_mode)
                or st.st_size == 0  # chunk_file skips empty files; keep sets equal
                or st.st_size > max_file_bytes
            ):
                continue
            yield candidate


def _window_range(
    start: int,
    end: int,
    chunk_lines: int = CHUNK_LINES,
    overlap: int = CHUNK_OVERLAP,
) -> Iterable[tuple[int, int]]:
    if start >= end:
        return
    step = max(1, chunk_lines - overlap)
    idx = start
    while idx < end:
        win_end = min(idx + chunk_lines, end)
        yield (idx, win_end)
        if win_end >= end:
            break
        idx += step


def _emit_subdivided(
    spans: list[tuple[int, int, str | None]],
    start: int,
    end: int,
    symbol: str | None,
) -> None:
    if end <= start:
        return
    if end - start > CHUNK_LINES * 2:
        for s, e in _window_range(start, end):
            spans.append((s, e, symbol))
    else:
        spans.append((start, end, symbol))


def _slice_markdown(lines: list[str]) -> list[tuple[int, int, str | None]]:
    """Slice markdown by headings while ignoring headings inside fenced blocks."""
    spans: list[tuple[int, int, str | None]] = []
    heading_stack: list[tuple[int, str]] = []
    start = 0
    current_symbol: str | None = None
    in_fence = False
    fence_marker = ""

    for i, line in enumerate(lines):
        fence_match = _FENCE_RE.match(line)
        if fence_match:
            marker = fence_match.group(1)
            if not in_fence:
                in_fence = True
                fence_marker = marker
            elif marker == fence_marker:
                in_fence = False
                fence_marker = ""
            continue
        if in_fence:
            continue

        m = _HEADING_RE.match(line)
        if m:
            if i > start:
                _emit_subdivided(spans, start, i, current_symbol)
            level = len(m.group(1))
            title = re.sub(r"\s+#+\s*$", "", m.group(2)).strip()[:100]
            while heading_stack and heading_stack[-1][0] >= level:
                heading_stack.pop()
            heading_stack.append((level, title))
            current_symbol = " > ".join(t for _, t in heading_stack)[:120]
            start = i

    if len(lines) > start:
        _emit_subdivided(spans, start, len(lines), current_symbol)
    return spans


def _slice_code(
    lines: list[str],
    suffix: str,
    base_offset: int = 0,
    preamble_symbol: str | None = "<module>",
) -> list[tuple[int, int, str | None]]:
    """Slice source code preserving top-of-file preamble and function/type blocks."""
    pat = _CODE_PATTERNS.get(suffix)
    boundaries: list[tuple[int, str | None]] = []
    if pat:
        for i, line in enumerate(lines):
            m = pat.match(line)
            if m:
                sym = next((g for g in m.groups() if g), None)
                boundaries.append((i, sym))

    spans: list[tuple[int, int, str | None]] = []
    if not boundaries:
        for s, e in _window_range(0, len(lines)):
            spans.append((s + base_offset, e + base_offset, preamble_symbol))
        return spans

    if boundaries[0][0] > 0:
        preamble_spans: list[tuple[int, int, str | None]] = []
        _emit_subdivided(preamble_spans, 0, boundaries[0][0], preamble_symbol)
        for s, e, sym in preamble_spans:
            spans.append((s + base_offset, e + base_offset, sym))

    for idx, (start, sym) in enumerate(boundaries):
        end = boundaries[idx + 1][0] if idx + 1 < len(boundaries) else len(lines)
        block_spans: list[tuple[int, int, str | None]] = []
        _emit_subdivided(block_spans, start, end, sym)
        for s, e, bsym in block_spans:
            spans.append((s + base_offset, e + base_offset, bsym))

    return spans


def _slice_vue_sfc(lines: list[str]) -> list[tuple[int, int, str | None]]:
    """Slice a Vue Single File Component into <template>, <script>, and <style>."""
    spans: list[tuple[int, int, str | None]] = []
    n = len(lines)
    i = 0

    while i < n:
        m = _VUE_BLOCK_START.match(lines[i])
        if not m:
            gap_start = i
            while i < n and not _VUE_BLOCK_START.match(lines[i]):
                i += 1
            for s, e in _window_range(gap_start, i):
                spans.append((s, e, "<sfc:header>"))
            continue

        tag = m.group(1).lower()
        block_start = i
        open_re = re.compile(rf"<{tag}\b(?![^>]*/>)", re.IGNORECASE)
        close_re = re.compile(rf"</{tag}\s*>", re.IGNORECASE)

        depth = 0
        j = i
        while j < n:
            line = lines[j]
            if tag == "template":
                depth += len(open_re.findall(line))
                depth -= len(close_re.findall(line))
                j += 1
                if depth <= 0:
                    break
            else:
                if j == block_start and close_re.search(line) and ">" in line:
                    # Single-line <script .../> or <script>...</script>
                    j += 1
                    break
                if j > block_start and close_re.match(line.strip()):
                    j += 1
                    break
                j += 1

        block_end = j
        block_lines = lines[block_start:block_end]
        if tag == "script":
            # Detect lang="js" vs ts
            header_line = lines[block_start].lower()
            script_suffix = ".js" if 'lang="js"' in header_line or "lang='js'" in header_line else ".ts"
            spans.extend(
                _slice_code(
                    block_lines,
                    script_suffix,
                    base_offset=block_start,
                    preamble_symbol="<script>",
                )
            )
        else:
            _emit_subdivided(spans, block_start, block_end, f"<{tag}>")
        i = block_end

    return spans


def chunk_file(
    path: Path,
    root: Path,
    max_file_bytes: int = 512 * 1024,
) -> tuple[str, list[Chunk]]:
    """Read, validate, and slice a source/doc file into Chunks.

    Returns (file_hash, chunks). Returns ("", []) for unreadable/binary/oversized files.
    """
    file_hash, raw = read_file_hash(path, max_file_bytes)
    if not file_hash:
        return "", []

    text = raw.decode("utf-8", errors="replace")
    lines = text.splitlines()
    if not lines:
        return file_hash, []

    suffix = path.suffix.lower()
    if suffix == ".md":
        spans = _slice_markdown(lines)
    elif suffix == ".vue":
        spans = _slice_vue_sfc(lines)
    elif suffix in _CODE_PATTERNS:
        spans = _slice_code(lines, suffix)
    else:
        spans = [(s, e, None) for s, e in _window_range(0, len(lines))]

    rel = path.resolve().relative_to(root.resolve()).as_posix()
    language = suffix.lstrip(".") or "text"

    chunks: list[Chunk] = []
    for start, end, symbol in spans:
        content = "\n".join(lines[start:end]).strip()
        if len(content) < MIN_CHUNK_CHARS and len(spans) > 1:
            continue
        if not content:
            continue
        ch = Chunk(
            path=rel,
            language=language,
            symbol=symbol,
            start_line=start + 1,
            end_line=end,
            content=content,
            file_hash=file_hash,
            content_hash=hashlib.sha256(content.encode("utf-8")).hexdigest(),
        )
        ch.embed_hash = embed_hash_of(ch)
        chunks.append(ch)
    # A chunk must never contain only half of a syntax unit. If a slice is
    # unbalanced, merge it with the following slice until balance is restored.
    if suffix not in (".md",):
        merged: list[Chunk] = []
        pending: Chunk | None = None
        for ch in chunks:
            cur = ch if pending is None else Chunk(
                path=ch.path, language=ch.language,
                symbol=pending.symbol or ch.symbol,
                start_line=pending.start_line, end_line=ch.end_line,
                content=pending.content + "\n" + ch.content,
                file_hash=ch.file_hash,
            )
            if _is_balanced(cur.content, suffix):
                cur.content_hash = hashlib.sha256(cur.content.encode("utf-8")).hexdigest()
                cur.embed_hash = embed_hash_of(cur)
                merged.append(cur)
                pending = None
            else:
                pending = cur
        if pending is not None:
            pending.content_hash = hashlib.sha256(pending.content.encode("utf-8")).hexdigest()
            pending.embed_hash = embed_hash_of(pending)
            merged.append(pending)
        chunks = merged
    return file_hash, chunks


def _is_balanced(text: str, suffix: str) -> bool:
    """Conservative bracket/quote balance check (no half-syntax chunks)."""
    if suffix in (".md", ".html", ".vue", ".scss", ".css"):
        return True
    # Generics and arrows (->, =>) make '<'/'>' unreliable; only count
    # unambiguous brackets. This avoids splitting at a Rust/TS arrow.
    pairs = {")": "(", "]": "[", "}": "{"}
    stack: list[str] = []
    quote: str | None = None
    escaped = False
    for c in text:
        if quote:
            if escaped:
                escaped = False
            elif c == "\\":
                escaped = True
            elif c == quote:
                quote = None
            continue
        if c in ("'", '"', "`"):
            quote = c
        elif c in "([{":
            stack.append(c)
        elif c in ")]}" and stack and stack[-1] == pairs[c]:
            stack.pop()
        elif c in ")]}":
            return False
    return quote is None and not stack
