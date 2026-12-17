# Architecture

## 1. Module layout

`wavector` uses a layered, object-oriented design with no global state: every path, model and policy is injected through `Config`, and tests can run fully offline with `FakeEmbedder`.

```text
src/wavector/
├── config.py          # Config dataclass + WAVECTOR_* environment variables
├── errors.py          # Typed failures + the structured {error, error_type, hint} contract
├── embeddings.py      # Embedder protocol + OllamaEmbedder (POST /api/embed, proxy bypass)
├── memory/
│   ├── store.py       # MemoryStore: A/B/C/P CRUD, NumPy retrieval, feedback ranking, dossiers
│   └── formatter.py   # Prompt-tail formatter (preserves prefix cache)
├── code_index/
│   ├── chunker.py     # Multilingual structure-aware chunking + binary/symlink filtering + hashes
│   ├── store.py       # CodeIndex: projects/files/chunks/FTS5 + flock + incremental/deep sync
│   ├── locking.py     # Re-entrant cross-process flock (auto-released on crash)
│   ├── verify.py      # Consistency audit: database chunks vs. fresh disk chunks
│   ├── search.py      # Dynamic WHERE + bilingual synonyms + channelized RRF
│   ├── graph.py       # Lightweight import edges + PageRank + reference/impact queries
│   └── edit.py        # Hash-verified single-occurrence source edits (dry-run by default)
├── rerank.py          # Optional local cross-encoder client (graceful fallback)
├── eval.py            # Held-out recall / MRR / token-cost harness
├── extract.py         # Optional Ollama chat-based fact extraction
├── ingest.py          # Local document chunking into memory
├── vl.py              # Optional vision-language /api/embed client (base64 images)
├── backup.py          # Single-file SQLite + artifact backup/restore
├── daemon.py          # Standalone index daemon (layered polling, no MCP/agent dependency)
├── mcp_server.py      # MCP stdio server (Python SDK 2.x, 40 tools, including unified search)
└── cli.py             # Command-line entry point (doctor / daemon / verify / eval subcommands)
```

Embeddings are computed externally: `OllamaEmbedder` posts to Ollama's `/api/embed`. The verified setup runs Ollama on the Windows host with WSL2 mirrored networking, see [Usage and Configuration](USAGE.md#5-verified-embedding-backend-wsl-mirrored-networking--ollama-on-windows).

### 1.1 Failure handling

The MCP SDK hides the text of an unexpected exception: the model sees `Error executing tool <name>` and nothing else, so a missing model, a wrong URL or an unreachable backend are indistinguishable from each other. `mcp_server.mcp_tool` closes that gap for every tool:

- `errors.py` owns the contract. `describe_failure()` turns any exception into `{success, error, error_type, hint, cause}`; `failure_message()` renders the same payload as one actionable line.
- Typed failures carry their own remedy. `ConfigurationError` names the missing `WAVECTOR_*` setting, `EmbeddingBackendError` names the endpoint, the model and the status code, and both keep the original exception as `__cause__`.
- The guard returns the payload for tools that return a dict and raises an anticipated tool error for tools that return a list, whose schema cannot carry one.
- Nothing is silently swallowed: the traceback goes to the MCP server log on stderr, and `wavector doctor` / `memory_health` report the embedding backend status that explains an empty store.

---

## 2. Database design and consistency guarantees

### 2.1 `data/memory.db`

- Table `memories(id, layer, project, title, content, tags, embedding, metadata, author, strength, created_at, updated_at, ...)`; `layer ∈ {A, B, C, P, IMPORTANT, ANNOTATION}`.
- **Layer P (project dossier)**: isolated by `project`, with sections marked by `metadata.section` (origins / history / goals / detailed mechanisms / current state). `get_dossier(project)` performs a deterministic full-text retrieval; `get_tail_context` injects it when the project matches.
- `init_db()` migrates legacy CHECK constraints atomically (new table → copy → drop → rename) with zero memory loss.
- `PRAGMA journal_mode=WAL` and `PRAGMA busy_timeout=5000`.

**Retrieval and ranking**

- Cosine search runs as a single matrix product, `np.stack(vecs) @ query_vec`, with vector dimensions validated.
- `similarity` is the raw cosine and remains the semantic threshold for `min_similarity`.
- `score = similarity × (1 + 0.15·ln(strength))` is the ordering key. `feedback_record` clamps `strength` to `[0.1, 3.0]`, so the factor is bounded and exactly neutral at `strength=1.0`: adopted memories move up, misleading ones move down. `score` may slightly exceed 1.0 and is used only for ordering.
- `memory_search`, `search`, `memory_get_tail_context` and `recall` share one ranking function, so feedback applies consistently to every recall path.

### 2.2 `data/code_index.db`

- `projects(project PK, root, indexed_at)`: registered roots and last index times.
- `files(project, path, language, mtime_ns, ctime_ns, size, file_hash, chunk_count)`: the fast path uses `(mtime_ns, ctime_ns, size)`, the L2 deep sweep uses full `sha256`; only `ENOENT/ENOTDIR` confirms deletion, while transient `stat` failures enter an uncertain set and never trigger ghost cleanup.
- `chunks(id PK, project, path, language, symbol, start_line, end_line, content, embedding, content_hash, embed_hash)`: `content_hash = sha256(content)` is the content identity; `embed_hash = sha256(File:/Symbol: header + content)` is the cache key and matches the text actually sent to Ollama, preventing reuse of a header-baked vector across files. Vectors are normalized `float32`.
- `chunk_embedding_cache(content_hash, embed_hash, embedding, created_at)`: keyed by `embed_hash`, governed by TTL and a row cap. The `content_hash` column remains for legacy readers but is written with the new key so stale lookups miss rather than return a wrong vector.
- `chunks_fts`: an external-content FTS5 table (`content='chunks'`, `content_rowid='id'`) kept in sync by SQLite triggers `chunks_ai` / `chunks_ad` / `chunks_au`, avoiding index corruption from manual edits.

---

## 3. Hybrid retrieval pipeline

1. **Index freshness (daemon is authoritative)**: `daemon.py` runs a three-layer loop — L1 `(mtime, ctime, size)` fast sweep, L2 full `sha256` reconciliation, L3 cache governance. It runs standalone, without MCP or agents. The search-side `auto_sync=True` is a standalone / failure fallback. All write paths are serialized by `flock`, and WAL read transactions see a consistent snapshot.
2. **Query expansion and safe FTS5 escaping**: built-in general bilingual engineering synonyms are merged with an optional per-project `.wamemory.json`; FTS5 operators are stripped and tokens wrapped in double quotes. Symbol-only queries degrade gracefully.
3. **Dual recall and RRF fusion**:
   - **BM25 branch**: `chunks_fts MATCH ?` combined with dynamic `WHERE` filters (`project` / `path_filter` / `language`).
   - **Vector branch**: NumPy matrix product with `np.argpartition` for efficient Top-K.
   - **Fusion**: standard Reciprocal Rank Fusion (`score += 1 / (60 + rank)`), followed by a metadata lookup for the merged results.
4. **Live re-read**: hit snippets are re-read from disk with exact line numbers and `context_lines` before being returned, so stale slices never reach the caller.
5. **Channelized fusion**: BM25 and vector ranks are joined by path, symbol-name and PageRank-centrality channels. Each channel is ranked independently, then fused with weights (`path = 1.5`, `symbol = 1.2`, `graph = 1.0`) before the final Top-K.
6. **Optional reranking**: when `WAVECTOR_RERANK_URL` is set, the fused Top-N is sent to a local cross-encoder and rescored. Any failure falls back to the RRF order.

---

## 4. Memory bindings and lifecycle

- A memory may carry `binding_project`, `binding_path`, `binding_symbol` and `binding_hash`, linking the fact to a specific code chunk.
- The daemon deep sweep compares each binding's `content_hash` with the current index. On drift it sets `metadata.review_state = "needs_review"` (never rewriting the fact itself); when the chunk matches again the flag is cleared. `memory_health.needs_review` and `memory_review` expose the queue.
- Writing a semantically near-duplicate fact in the same project sets the older row's `valid_to` and adds a `supersedes` link, keeping history addressable.
- Ranking multiplies the feedback factor by a bounded recency factor (`0.85 … 1.0`, 180-day half-life). Raw cosine remains the semantic gate. Real retrievals increment `memory_usage.retrieved`.

---

## 5. Evaluation

`wavector eval <tasks.json>` (or the MCP `eval_run` tool) runs a held-out task set with expected paths, symbols or memory text and reports Recall@K, MRR, average latency and approximate token cost. See `eval/tasks.example.json` for the schema.

---

## 6. Local-only extensions

All of these live inside the single `data/` directory; none require a hosted service.

- **Governance tables**: `memories.namespace`, `agent_claims` (atomic task keys with TTL) and `memory_audit` (actor/action trail). Search, list and write accept `namespace`, so agents can share one store without mixing scopes.
- **Fact extraction**: `extract.py` calls Ollama `/api/chat` only when `WAVECTOR_CHAT_URL` is set. Extracted facts are plain memories with `kind='fact'`; a missing chat model produces a clean error.
- **Artifacts**: binary files are written once to `data/artifacts/<sha256><ext>` and referenced by relative `target` from a `kind='artifact'` memory. Captions are embedded by the normal text embedder. When `WAVECTOR_VL_EMBED_MODEL` is configured, `vl.py` posts the image as base64 in the `images` array of `/api/embed` and stores the resulting vector in `artifact_vectors` (memory.db), keeping it in the same SQLite file. `memory_search_image` embeds the query (image or text) with the same model and runs cosine search over those vectors; dimension mismatches are skipped rather than corrupting text search. A VL failure is non-fatal and leaves caption search intact. `memory_vl_probe` compares two different images under the same text and sets `images_supported=False` if the endpoint ignores them; in that case `attach` stores no VL vector instead of a misleading text-only one. Verified setup: `RizwanMalik/qwen3-vl-embedding-2b:q4_0-q8_0` silently ignores top-level `images` (two different images gave delta 0.0), while `embeddinggemma-2:740m` works with map-shaped input entries (`{"text": ..., "image": base64}`) — two different images gave delta 0.13 and text/image queries ranked correctly.
- **Backup / restore**: `backup.py` uses SQLite's online backup API, packs both databases plus `artifacts/` into one `.tar.gz`, and restores with an explicit overwrite flag.
- **Document ingest**: `ingest.py` reuses the code chunker for Markdown and a line-window fallback for other text formats, writing each chunk as a `kind='doc'` memory.
- **Safe editing**: `code_index/edit.py` requires a unique match, optionally verifies the indexed symbol, writes via a temp file + `os.replace`, and checks the post-write hash. Dry-run is the default.
