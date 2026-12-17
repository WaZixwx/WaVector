# WaVector

<!-- mcp-name: io.github.WaZixwx/wavector -->

**Your AI coding agent reads whole files and burns your context window. WaVector makes it search first, read second.**

A local-first vector retrieval library and MCP server (Python SDK 2.x) — one engine, two corpora: layered memory and a multi-project semantic code index.

[![License: AGPL-3.0](https://img.shields.io/badge/License-AGPL--3.0-blue.svg)](https://github.com/WaZixwx/WaVector/blob/main/LICENSE)
[![MCP SDK 2.x](https://img.shields.io/badge/MCP%20SDK-2.x-green.svg)](https://github.com/WaZixwx/WaVector/blob/main/docs/MCP_TOOLS.md)
[![Local-first](https://img.shields.io/badge/local--first-no%20external%20service-important.svg)](#local-only-operations)

---

## Why WaVector

An AI coding assistant that reads entire files to answer a question wastes tokens on code it never uses. WaVector flips the workflow:

```
Traditional:   question ──▶ read 10 files ──▶ answer                (high token cost)
WaVector:      question ──▶ search ──▶ read 1 snippet ──▶ answer    (low token cost)
```

- **Search before read** — the assistant locates the exact file, symbol and line range first, then reads only the surrounding context.
- **One engine, two corpora** — memory and code share the same retrieval pipeline; filters compose freely.
- **Fully local** — everything lives in `data/`; no external service unless you opt into a chat model.
- **Fresh by design** — a standalone daemon keeps indexes current across multiple agents and sessions.

> WaVector is not another vector database. It is an MCP-native retrieval layer built specifically for AI coding assistants.

---

## How it works

```mermaid
flowchart LR
    A[AI agent / MCP client] --> B[WaVector MCP server]
    B --> C{search}
    C --> D[Layered memory<br/>A / B / C / P]
    C --> E[Code index<br/>BM25 + dense + RRF]
    E --> F[Re-read hit snippets from disk]
    D --> G[Ranked context<br/>with feedback scores]
    F --> G
    G --> A
    H[Standalone daemon<br/>L1 fast / L2 deep / L3 governance] -.-> E
    H -.-> D
```

---

## Verified setups

Everything below was actually run on real hardware, with the exact versions recorded so you can reproduce it.

| Component | Verified on | Result |
|---|---|---|
| Embedding backend | Ollama on the Windows host + WSL2 mirrored networking (`127.0.0.1:11434`) | `bge-m3:latest` works — see [setup notes](https://github.com/WaZixwx/WaVector/blob/main/docs/USAGE.md#5-verified-embedding-backend-wsl-mirrored-networking--ollama-on-windows) |
| Vision-language embedding | Windows Ollama **0.40.21**, model `embeddinggemma-2:740m` | Two different images produce different vectors; text→image and image→image both rank correctly |
| VL embed API shape | Same setup | Ollama expects a map-shaped `input` (`[{"text": ..., "image": "<base64>"}]`). The top-level `images` array is **silently ignored** — which is why the earlier `RizwanMalik/qwen3-vl-embedding-2b` test failed. `memory_vl_probe` detects this automatically and a failing model is skipped in favor of caption search |

If your setup differs and works, open an issue — that is how this table stays honest.

---

## Features

### 🧠 Layered vector memory

Four layers with project isolation, feedback-driven ranking and cross-session handoff:

| Layer | Contents | Isolation |
|---|---|---|
| **A** | User profile, long-term engineering preferences | Global |
| **B** | System environment, verified toolchain facts | Global |
| **C** | Project-specific knowledge | By `project` |
| **P** | Project dossier: origins, history, goals, mechanisms, current state | By `project` + `metadata.section` |

- **Unified retrieval** — `search(query, scope="both"|"memory"|"code", ...)`. `project` / `layer` / `tags` / `metadata` / `path_filter` / `language` compose freely; any supplied filter is applied exactly.
- **Feedback loop** — `memory_feedback` records adopted / misleading outcomes as memory strength. Raw cosine `similarity` stays the semantic threshold; feedback-weighted `score` drives ordering. `memory_search`, `search`, `memory_get_tail_context` and `recall` share the same ranking implementation.
- **Cache-friendly injection** — `memory_get_tail_context` produces a prompt-tail block so dynamic content does not break the LLM prefix cache.

### 🔍 Multi-project code index

- **Structure-aware chunking** — Vue SFC preserves exact 1-based line numbers for `<template>` / `<script>` / `<style>`; Rust / TypeScript / JavaScript / Go / Python / Kotlin / Swift / Java / C/C++ / SQL / Shell preserve the file preamble (imports, constants, type definitions) and function, class and impl boundaries; Markdown preserves heading breadcrumbs and ignores pseudo-headings inside fenced code blocks; binary files, lock files and symlink escapes are skipped automatically.
- **Hybrid retrieval** — SQLite FTS5 (`unicode61`) BM25 + Ollama `/api/embed` cosine + general bilingual engineering synonyms (extensible per project via `.wamemory.json`), fused with RRF (`k=60`).
- **No ghost entries** — incremental fast path uses `(mtime_ns, ctime_ns, size)`, deep reconciliation uses full `sha256`; only `ENOENT/ENOTDIR` confirms deletion, so transient `stat` failures keep the previous index. Hit snippets are always re-read from disk with the requested `context_lines`.
- **Correct cache key** — `embed_hash = sha256(File:/Symbol: header + body)` matches the exact text sent to Ollama, so identical code in different files never reuses a vector baked with another file's header.
- **Cross-process write safety** — a re-entrant `flock` covers every write path, with WAL, a 30s busy timeout and exponential backoff; connections are closed after use, making it safe for long-running services.

### 🕸️ Code graph, reranking and evaluation

- **Five-channel fusion** — BM25, dense vectors, path, symbol and PageRank centrality, fused with channelized RRF (filename matches weighted 1.5×).
- **Impact analysis** — `code_find_references` answers "who imports this"; `code_impact` answers "what breaks if it changes".
- **Optional reranking** — a local cross-encoder (`WAVECTOR_RERANK_URL`) reorders the fused Top-N. If it is not configured or fails, RRF ordering is kept — reranking is never a hard dependency.
- **Held-out evaluation** — `wavector eval <tasks.json>` reports Recall@K, MRR and approximate token cost on a held-out task set.

### 🔄 Memory lifecycle

- **Chunk binding** — memories bind to a code chunk (`file` / `symbol` / `content_hash`). The daemon's deep sweep detects drift and puts them in a review queue instead of silently rewriting them.
- **Supersession** — high-similarity writes supersede older facts in the same project, preserving history through `valid_to` and a `supersedes` link.
- **Recency decay** — bounded decay and real retrieval counters refine ranking and telemetry.

### ⚙️ Standalone index daemon

When multiple agents (CodeBuddy / Antigravity / minimax code) share one vector store, freshness is handled by a long-running service rather than "whoever happens to search updates the index". Polling is the authority and self-heals without inotify:

| Tier | Interval | What it does |
|---|---|---|
| **L1 fast sweep** | 5s | `(mtime, ctime, size)` deltas |
| **L2 deep sweep** | 60s | Full `sha256` reconciliation, catching mtime-preserving rewrites |
| **L3 governance** | Daily | Embedding-cache pruning |

`wavector verify [--fix]` compares database chunks with a fresh chunk of each file and reports ghosts, missing files, hash drift and line drift as JSON; `--fix` repairs drift through the existing sync logic.

### 🔧 Actionable failures

A failing tool never answers with a bare `Error executing tool <name>`. Every failure carries what went wrong, which exception it was and what to do about it:

```json
{
  "success": false,
  "error": "embedding backend unreachable at http://127.0.0.1:11434 (model 'bge-m3:latest'): ConnectError: All connection attempts failed",
  "error_type": "EmbeddingBackendError",
  "hint": "Start the embedding backend (`ollama serve`) or set WAVECTOR_OLLAMA_URL to a reachable endpoint, and make sure model 'bge-m3:latest' is installed there (`ollama pull bge-m3:latest`).",
  "cause": "ConnectError: All connection attempts failed"
}
```

- A missing setting is named, not guessed: `WAVECTOR_EMBED_MODEL is not configured`.
- The traceback stays in the MCP server log on stderr; stdout carries the JSON-RPC channel only.
- `wavector doctor` (or `memory_health`) reports whether the embedding backend is reachable and whether it serves the configured model — the usual reason for an empty store.

### 🔒 Local-only operations

Everything stays inside `data/`; no external service is required unless you opt into a chat model.

- **Governance** — memories carry a `namespace`; agents can atomically claim and release task keys, and every add / update / delete is recorded in a local audit log.
- **Fact extraction** — with `WAVECTOR_CHAT_URL` set, `memory_extract` asks a local Ollama chat model for atomic facts and stores them as ordinary memories. Unconfigured is a clean error, never a failure of the rest of the system.
- **Artifacts** — `memory_attach` copies a file into `data/artifacts/` (content-addressed name) and indexes its caption. With a vision-language embedding model configured (`WAVECTOR_VL_EMBED_MODEL`), the image is also embedded into `artifact_vectors`, and `memory_search_image` supports image→image and text→image search. **Verified with `embeddinggemma-2:740m` on Windows Ollama 0.40.21** — see [Verified setups](#verified-setups) for the API-shape caveat.
- **Portability** — `wavector backup <archive.tar.gz>` snapshots both SQLite databases and all artifacts into one file via SQLite's online backup API; `wavector restore` puts them back.
- **Connectors, locally** — `memory_ingest` chunks local Markdown / text / JSON documents into memories instead of calling Notion or Slack APIs.
- **Safe editing** — `code_replace` requires exactly one match, optionally checks the indexed symbol, writes atomically and verifies the result by hash. Dry-run by default.

---

## Quick start

### Prerequisites

- **OS**: Linux / macOS / **WSL2** (verified on Windows 11 + WSL2 Mirrored Debian 13). Uses POSIX `fcntl.flock` for cross-process write locking — **native Windows is not supported** (use WSL2).
- **Python**: 3.12+
- **Ollama** (the built-in embedder is **Ollama only**) running locally with an embedding model:

  ```bash
  ollama pull bge-m3:latest
  ```

  The default backend expects Ollama at `127.0.0.1:11434`. See [Verified embedding backend](https://github.com/WaZixwx/WaVector/blob/main/docs/USAGE.md#5-verified-embedding-backend-wsl-mirrored-networking--ollama-on-windows) for the WSL2 mirrored-networking setup.

### Install from PyPI

```bash
pip install wavector
```

With [`uv`](https://docs.astral.sh/uv/) you can skip the install step entirely and run the MCP server from an ephemeral environment:

```bash
uvx wavector-mcp
```

`wavector-mcp` is the stdio MCP entry point; `wavector` is the CLI. Both need the local Ollama embedding model described above.

### The fast path — let an agent do it

You do not have to configure anything by hand. Tell your AI coding assistant:

> 帮我 clone https://github.com/WaZixwx/WaVector 然后配置 MCP

That is the whole setup. The agent clones the repo, creates the virtualenv, installs dependencies, and writes the MCP entry below into your client's configuration.

### Manual setup

```bash
git clone https://github.com/WaZixwx/WaVector.git
cd WaVector
python -m venv .venv
source .venv/bin/activate
pip install -e .
```

Verify the environment:

```bash
.venv/bin/pytest -v
```

### Connect it to your MCP client

WaVector runs over stdio via the MCP Python SDK (v2.x). Add this entry to your client's MCP configuration (Claude Code, Antigravity, Cursor, Cline, …):

```json
{
  "mcpServers": {
    "wavector": {
      "command": "/absolute/path/to/WaVector/.venv/bin/python",
      "args": ["-m", "wavector.mcp_server"],
      "disabled": false
    }
  }
}
```

Only two fields matter: `command` must point at the `python` inside WaVector's `.venv`, and `args` is always `["-m", "wavector.mcp_server"]`. No environment variables are required for the default setup.

If you installed from PyPI (or have `uv`), point the client at the packaged MCP entry point instead — no clone or venv needed:

```json
{
  "mcpServers": {
    "wavector": {
      "command": "uvx",
      "args": ["wavector-mcp"]
    }
  }
}
```

The full 40-tool reference is in [docs/MCP_TOOLS.md](https://github.com/WaZixwx/WaVector/blob/main/docs/MCP_TOOLS.md), and configuration details are in [docs/USAGE.md](https://github.com/WaZixwx/WaVector/blob/main/docs/USAGE.md).

### CLI

```bash
# Diagnose the local setup: paths, embedding backend, store state
wavector doctor

# Index a project (incremental by default; --full rebuilds)
wavector index /path/to/project --project MyProject

# Hybrid semantic search (path and language filters supported)
wavector search "login redirect intent" --project MyProject --path frontend/src --lang ts

# Index statistics
wavector stats --project MyProject

# Daemon
wavector daemon once     # one full sweep, then exit
wavector daemon run      # run continuously
wavector daemon status   # print the latest status JSON

# Consistency check
wavector verify --project MyProject
wavector verify --fix

# Layered memory
wavector memory list

# Held-out retrieval evaluation
wavector eval eval/tasks.example.json --json

# One-file portability
wavector backup /path/to/wavector-backup.tar.gz
wavector restore /path/to/wavector-backup.tar.gz --force
```

### Run the daemon as a systemd user service

```bash
mkdir -p ~/.config/systemd/user
cp deploy/wavector-indexer.service ~/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user enable --now wavector-indexer
systemctl --user status wavector-indexer
journalctl --user -u wavector-indexer -f
```

### Python library

```python
import asyncio
from wavector import VectorTool

async def main():
    vt = VectorTool()
    vt.init_all()
    await vt.build_code_index("/path/to/repo", project="MyRepo")
    hits = await vt.search_code(
        "authentication middleware",
        project="MyRepo",
        path_filter="src/auth",
        top_k=5,
    )
    for h in hits:
        print(f"{h['path']}:{h['start_line']}-{h['end_line']} [{h['symbol']}]")

asyncio.run(main())
```

---

## Documentation

- [Architecture](https://github.com/WaZixwx/WaVector/blob/main/docs/ARCHITECTURE.md) — retrieval pipeline, storage layout, daemon design
- [MCP tool reference](https://github.com/WaZixwx/WaVector/blob/main/docs/MCP_TOOLS.md) — all 40 tools, arguments and return shapes
- [Usage and configuration](https://github.com/WaZixwx/WaVector/blob/main/docs/USAGE.md) — embedding backends, environment variables, agent-assisted setup
- [Releasing](https://github.com/WaZixwx/WaVector/blob/main/docs/RELEASING.md) — how one tag reaches PyPI, the MCP Registry and Glama

## License

Released under the **GNU Affero General Public License v3.0 (AGPL-3.0-only)**; see [LICENSE](https://github.com/WaZixwx/WaVector/blob/main/LICENSE). Anyone offering the software over a network must comply with AGPLv3 source-disclosure obligations.