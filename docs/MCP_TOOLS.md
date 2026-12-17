# MCP Tool Reference

Server: `wavector_mcp` (MCP Python SDK 2.x, stdio transport)
Start command: `/path/to/WaVector/.venv/bin/python -m wavector.mcp_server`

---

## Overview and automatic reminder

### Failure contract

A failing tool never dies with a bare `Error executing tool <name>`. The MCP SDK hides the text of an *unexpected* exception, so every tool body runs behind a guard that turns a failure into an actionable one:

| Tool return type | On failure |
|---|---|
| dict / object | returns `{"success": false, "error": "...", "error_type": "<ExceptionClass>", "hint": "<the concrete fix>", "cause": "<root cause>"}` |
| list | raises an anticipated tool error (`isError: true`) whose message carries the same text |

- `error` names what went wrong, including the endpoint and the model when the embedding backend is involved.
- `error_type` is the exception class that actually failed (`EmbeddingBackendError`, `ConfigurationError`, `ValueError`, …).
- `hint` is the fix, when one is known — for example *"Start the embedding backend (`ollama serve`) or set `WAVECTOR_OLLAMA_URL` …"*.
- `cause` is the root cause when the failure was wrapped.

The full traceback stays in the MCP server log on **stderr** (stdout carries the JSON-RPC channel only). `memory_health` additionally reports the embedding backend status, and `wavector doctor` does the same from a shell.

### `vector_list`

Takes no arguments. Returns the full tool list (names, descriptions and parameters, generated dynamically from the MCP registry so it never drifts from the implementation), layer descriptions, the recommended workflow, key cautions, the usage rule and documentation paths. Call it first when unsure which tool to use.

> **Automatic tail reminder**: every tool call appends a fixed usage rule to the end of its output. The text comes from `src/wavector/usage_rule.py` and is deduplicated by marker. Because it sits at the **end of tool output** rather than in the system prompt, it does not change the LLM prefix-cache prefix; after compaction, the cache is rebuilt once and then remains stable. It applies to every agent connected to this MCP server (CodeBuddy, Antigravity, minimax code and others).

---

## 1. Code indexing, graph and semantic search (9 tools)

### `code_search`

Hybrid search over indexed code and documentation (BM25 + dense vectors + RRF). Returns snippets re-read from disk with exact line numbers and surrounding context (`surrounding_content`), avoiding whole-file reads. After a hit, inspect `surrounding_content` or use a local `read_file` to confirm the calling context before editing.

- `query` (`str`, required): natural-language intent or symbol keywords.
- `project` (`str | None`): project name; when supplied, results are limited to that project and it is synchronized incrementally. When omitted, all projects are synchronized before cross-project search.
- `path_filter` (`str | None`): relative path substring, e.g. `"rust-workspace/core"`.
- `language` (`str | None`): extension / language filter, e.g. `"rs"`, `"vue"`, `"ts"`, `"py"`, `"md"`.
- `top_k` (`int`, default `8`): number of results, range `1..50`.
- `auto_sync` (`bool`, default `True`): replay disk changes and deletions before search so no stale index is returned.
- `context_lines` (`int`, default `8`): lines of context to re-read on each side of a hit, range `0..50`.
- Each hit includes `bm25_rank`, `vector_rank`, `path_rank`, `symbol_rank` and `graph_rank` (the channelized-RRF evidence) plus `reranked`, indicating whether the optional cross-encoder was applied.

### `code_find_references`

List files that import the given file, using the lightweight import graph built during indexing.

- `project` (`str`, required): registered project name.
- `path` (`str`, required): relative path of the imported file.
- `symbol` (`str | None`): optional symbol filter for future symbol-level edges.

### `code_impact`

Show files transitively affected if a path changes, via reverse-import breadth-first search.

- `project` (`str`, required): project name.
- `path` (`str`, required): file that would change.
- `symbol` (`str | None`): optional symbol context.
- `depth` (`int`, default `2`): traversal depth, capped at 5.

### `code_graph_stats`

Return the import-edge count and the most central files by PageRank, globally or per project.

- `project` (`str | None`): optional project name.

### `code_replace`

Hash-verified source edit: requires exactly one occurrence, optionally checks the indexed symbol, writes atomically and verifies by hash. Dry-run by default.

- `project` / `path` (`str`, required): registered project and relative file path.
- `old` / `new` (`str`, required): replacement text; must differ.
- `symbol` (`str | None`): if supplied, the hit must fall in a chunk with that symbol.
- `dry_run` (`bool`, default `True`): preview only; pass `False` to actually write.

### `code_index_build`

Build or incrementally update a project's index, clearing ghost files that have been deleted or renamed on disk.

- `root` (`str`, required): absolute path to the project root.
- `project` (`str | None`): project identifier, defaulting to the directory name.
- `incremental` (`bool`, default `True`): `True` updates incrementally; `False` rebuilds the project index.

### `code_index_sync_files`

Synchronize a specific list of files in seconds. Out-of-root paths and symlinks are rejected; deleted files are removed from the index.

- `project` (`str`, required): registered project name.
- `paths` (`list[str]`, required): file paths.

### `code_index_stats`

Show file counts, chunk counts and the last index time, globally or for one project.

- `project` (`str | None`): optional project name.

### `code_index_delete`

Remove all index records for a project without touching source files on disk.

- `project` (`str`, required): project name.

---

## 2. Unified retrieval and layered vector memory (30 tools)

Layers: `A` user profile / `B` system environment / `C` project-specific knowledge / `P` project dossier / `IMPORTANT` important memories. **Writes** to `C` and `P` require `project`; **queries** are not restricted by it.

### `search` (recommended entry point)

`search(query, scope="both", project=None, layer=None, tags=None, metadata=None, path_filter=None, language=None, top_k=10, min_similarity=0.25, auto_sync=True, context_lines=8)`

- Minimal usage `search(query)`: with no filters supplied, searches memory and code across the whole store.
- `scope`: `'memory'` / `'code'` / `'both'`, default `'both'`.
- `project` / `layer`: a single string or a list of strings; when supplied, filtering is exact, and an empty list returns no results.
- Filters compose freely, e.g. `scope='both', project=['ProjectA','ProjectB'], layer=['C','P'], tags=['handover'], path_filter='src'`.
- The `memory` branch honors `tags` / `metadata` (all must match); the `code` branch honors `path_filter` / `language`.
- Returns `{"scope": ..., "memory": [...], "code": [...]}` (only the keys selected by `scope`).
- Memory results include both `similarity` (raw cosine, gated by `min_similarity`) and `score` (feedback-weighted ordering value, which may slightly exceed 1.0). Ordering uses `score`.

### `memory_search`

Cosine search over memories, with the same parameters as the memory branch of `search`; omitting `layer` / `project` searches all memories. Hits include `similarity` and feedback-weighted `score`, so adopted memories rank higher and misleading ones lower.

### `memory_add`

Write a memory (`layer`, `title`, `content`, `author`, `project=None`, `tags=None`, `metadata=None`). `author` is required. `C` / `P` layers require `project`. For `Layer P`, pass `metadata={"section": "origins|history|goals|mechanisms|current state"}` to group the dossier.

### `memory_update`

Update an existing memory (`memory_id`, `title`, `content`, `project`, `tags`, `metadata`); the embedding is recomputed when the content changes.

### `memory_delete`

Delete a memory by `memory_id`.

### `memory_get`

Fetch the full detail of one memory by `memory_id`.

### `memory_list`

List memories (`layer` / `project` may be a single value or a list, `tags` / `metadata` optional, `limit=100`); no filters means the whole store.

### `memory_dossier_get`

`memory_dossier_get(project)` returns **all Layer P entries** for a project at once, grouped by `metadata.section`, with both `entries` and a `markdown` rendering. It is a deterministic entry point for reading full background, independent of vector similarity.

### `memory_get_tail_context`

Computes one query embedding and returns a **prompt-tail injection block** summarizing all layers (`query`, `project=None`, `top_k_per_layer=3`). When `project` is supplied, that project's Layer P dossier is injected as well.

### `annotation_add` / `annotation_resolve`

Annotations are unbounded. `annotation_add(target, body, author, project=None, metadata=None)` accepts `memory:<id>` or `code:<project>:<path>:<line>` as `target`. `annotation_resolve(id, author, delete=True)` deletes by default; pass `delete=False` to mark it resolved for audit. Resolved annotations are hidden from default search.

### `memory_feedback`

`memory_feedback(memory_id, outcome, author=None, note=None)`: `adopted` raises retrieval strength, `misleading` lowers it, and `ignored` only records the event. The adjusted strength immediately affects ranking.

### `memory_link` / `memory_links`

Create and inspect memory edges with relations `related` / `contradicts` / `derives`.

### `memory_bind` / `memory_review`

`memory_bind(memory_id, project, path, symbol=None, chunk_hash=None)` links a memory to a code chunk. `memory_review(reconcile=True, project=None)` compares all bindings with the current index and returns the review queue; drift is flagged as `metadata.review_state = "needs_review"` rather than silently rewriting the fact.

### `memory_extract` / `memory_attach` / `memory_ingest`

Local extensions that keep all data under `data/`:

- `memory_extract(text, author, project=None, namespace='default', source=None)` uses a local Ollama chat model (`WAVECTOR_CHAT_URL`) to extract atomic facts and store them as `kind='fact'` memories. Returns a clean error if no chat URL is configured.
- `memory_attach(path, caption, author, project=None, namespace='default')` copies a file into `data/artifacts/` under a content-addressed name and indexes its caption as `kind='artifact'`. When a vision-language model is configured, an image vector is stored too (`vl_vector: true` in the response).
- `memory_search_image(query, top_k=5, namespace=None)` embeds the query with the vision-language model — `query` may be an image path or plain text — and returns matching artifacts from `artifact_vectors`. Returns a clean error if `WAVECTOR_VL_EMBED_MODEL` is unset.
- `memory_vl_probe(image_a, image_b)` checks whether the configured model truly encodes images: it embeds two different images with the same placeholder text and reports `images_supported` plus the vector deltas. When false, `memory_attach` skips VL-vector storage and caption search remains the fallback.
- `memory_ingest(path, author, project=None, namespace='default')` chunks a local Markdown/text/JSON document and writes each chunk as `kind='doc'`.

### `memory_claim` / `memory_release` / `memory_audit`

Lightweight local governance: `claim(task_key, agent, namespace='default', ttl_sec=900)` is atomic and blocks other agents until expiry; `release(task_key, agent)` only works for the holder; `audit(memory_id=None, limit=50)` returns the change trail. `memory_add`, `memory_search`, `memory_list` and `search` accept a `namespace` filter.

### `memory_health`

Diagnose memory-store health: total and per-layer counts, unattributed entries, stale entries, open annotations, low-strength entries and contradictions.

It also reports the **embedding backend** under `embedder` (`configured`, `base_url`, `model`, `reachable`, `model_present`, `available_models`, `detail`, `hint`). An empty store with a healthy database almost always means the embedding backend is unreachable or does not serve the configured model — this block names which of the two it is.

### `memory_recall`

Active recall: returns hits, coverage gaps, contradictions and stale entries rather than only similar matches.

### `handoff_export` / `handoff_import`

Machine-readable memory deltas for cross-session handoff (memories + open annotations + decisions and pending items + health report), replacing Markdown chat logs. Imports deduplicate by content hash and require authorship.

### `code_index_rebuild`

`code_index_rebuild(project, mode="full"|"chunks"|"files", chunks=None, files=None, force=True)`: with no recompute target, performs a full overwrite; `chunks` accepts chunk IDs or symbols and `files` accepts file names (no limit).

---

## 3. Evaluation (1 tool)

### `eval_run`

Run a held-out JSON task set and report Recall@K, MRR, average latency and approximate token cost. The task schema is documented in `eval/tasks.example.json`.

- `tasks_path` (`str`, required): absolute path to the JSON task file.
- `top_k` (`int`, default `5`): results considered per task.
