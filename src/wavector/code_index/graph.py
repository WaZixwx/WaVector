"""Lightweight import graph and PageRank over indexed code chunks.

No tree-sitter or LSP dependency: a conservative regex pass is enough to
build file-level edges for common languages. The graph is a retrieval channel,
not a refactoring engine — symbol-level precision is intentionally left to
LSP-backed tools.
"""

from __future__ import annotations

import re
from typing import Iterable

_IMPORT_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"^\s*from\s+([\w.]+)\s+import\b", re.MULTILINE),          # Python
    re.compile(r"^\s*import\s+([\w.]+)", re.MULTILINE),                   # Python / Java / Kotlin
    re.compile(r"^\s*use\s+([\w:]+)", re.MULTILINE),                      # Rust
    re.compile(r"^\s*(?:\"|')([^\"']+)(?:\"|')", re.MULTILINE),           # Go import block
    re.compile(r"^\s*import\s+['\"]([^'\"]+)['\"]", re.MULTILINE),  # WZL
    re.compile(r"import\s+.*?\s+from\s+['\"]([^'\"]+)['\"]"),             # JS / TS
    re.compile(r"require\(\s*['\"]([^'\"]+)['\"]\s*\)"),                  # CommonJS
)

_SUFFIXES = (".py", ".ts", ".tsx", ".js", ".jsx", ".rs", ".wz", ".go", ".java", ".kt")


def _candidate_modules(module: str) -> set[str]:
    """Normalize an import string into comparable dotted module forms."""
    cleaned = module.strip().strip("\"'").rstrip("/")
    if cleaned.endswith(_SUFFIXES):
        cleaned = cleaned.rsplit(".", 1)[0]
    cleaned = cleaned.replace("/", ".")
    while ".." in cleaned:
        cleaned = cleaned.replace("..", ".")
    return {cleaned, cleaned.lstrip(".")}


def extract_imports(text: str) -> list[str]:
    """Return raw module strings referenced by import statements."""
    found: list[str] = []
    for pattern in _IMPORT_PATTERNS:
        found.extend(m.group(1) for m in pattern.finditer(text))
    return list(dict.fromkeys(found))


def build_edges(
    project: str,
    rel_path: str,
    text: str,
    known_paths: Iterable[str],
) -> list[tuple[str, str, str, str, str]]:
    """Build (project, src_path, src_symbol, dst_path, dst_symbol, relation) rows."""
    paths = list(known_paths)
    stems: dict[str, str] = {}
    for p in paths:
        stem = p
        if stem.endswith(_SUFFIXES):
            stem = stem.rsplit(".", 1)[0]
        stem = stem.replace("/", ".").replace(".__init__", "")
        stems[p] = stem

    edges: list[tuple[str, str, str, str, str]] = []
    for module in extract_imports(text):
        candidates = _candidate_modules(module)
        for target, stem in stems.items():
            if target == rel_path:
                continue
            if any(stem == c or stem.endswith("." + c) or c.endswith("." + stem) for c in candidates):
                edges.append((project, rel_path, "", target, "", "imports"))
                break
    return edges


def pagerank(
    edges: Iterable[tuple[str, str]],
    damping: float = 0.85,
    iterations: int = 20,
) -> dict[str, float]:
    """PageRank over directed (src_path, dst_path) file edges."""
    nodes: set[str] = set()
    out_degree: dict[str, int] = {}
    for src, dst in edges:
        nodes.add(src)
        nodes.add(dst)
        out_degree[src] = out_degree.get(src, 0) + 1
    if not nodes:
        return {}
    n = len(nodes)
    rank = {node: 1.0 / n for node in nodes}
    for _ in range(iterations):
        next_rank = {node: (1.0 - damping) / n for node in nodes}
        for src, dst in edges:
            weight = rank[src] / max(1, out_degree.get(src, 1))
            next_rank[dst] = next_rank.get(dst, 0.0) + damping * weight
        rank = next_rank
    return rank


def reverse_neighbors(
    edges: Iterable[tuple[str, str, str, str]],
    path: str,
    symbol: str | None = None,
) -> list[str]:
    """Return files that import the given file (and optionally symbol)."""
    return sorted(
        {
            src
            for src, dst_path, _dst_symbol, _rel in edges
            if dst_path == path and (not symbol or not _dst_symbol or _dst_symbol == symbol)
        }
    )
