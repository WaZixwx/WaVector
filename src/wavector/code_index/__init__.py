"""Multi-project structure-aware semantic code index and hybrid search."""

from wavector.code_index.chunker import (
    DEFAULT_EXCLUDE_DIRS,
    INDEXED_SUFFIXES,
    Chunk,
    chunk_file,
    format_chunk_for_embedding,
    iter_files,
)
from wavector.code_index.search import (
    DEFAULT_SYNONYMS,
    build_fts_query,
    expand_query,
    hybrid_search,
)
from wavector.code_index.store import CodeIndex

__all__ = [
    "Chunk",
    "CodeIndex",
    "DEFAULT_EXCLUDE_DIRS",
    "DEFAULT_SYNONYMS",
    "INDEXED_SUFFIXES",
    "build_fts_query",
    "chunk_file",
    "expand_query",
    "format_chunk_for_embedding",
    "hybrid_search",
    "iter_files",
]
