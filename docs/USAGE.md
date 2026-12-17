# Usage and Configuration

## 1. Environment variables

Every setting can be overridden through environment variables; the defaults work out of the box.

| Variable | Default | Description |
|---|---|---|
| `WAVECTOR_DATA_DIR` | `<repo>/data` | SQLite data directory |
| `WAVECTOR_MEMORY_DB` | `<data_dir>/memory.db` | Layered memory database path |
| `WAVECTOR_CODE_INDEX_DB` | `<data_dir>/code_index.db` | Code index database path |
| `WAVECTOR_OLLAMA_URL` | `http://127.0.0.1:11434` | Ollama endpoint, connected directly with proxy bypass by default. Set it to an empty value to disable the text embedding path explicitly — the tools then report `WAVECTOR_OLLAMA_URL is not configured` instead of failing at the transport layer |
| `WAVECTOR_EMBED_MODEL` | `bge-m3:latest` | Embedding model. An empty value is reported as `WAVECTOR_EMBED_MODEL is not configured` (a named, actionable error), never as an opaque transport failure |
| `WAVECTOR_EMBED_BATCH_SIZE` | `32` | Texts per `/api/embed` batch |
| `WAVECTOR_MAX_EMBED_CHARS` | `1800` | Maximum characters per chunk; on HTTP 413 the batch is split and shortened automatically |
| `WAVECTOR_DAEMON_INTERVAL_SEC` | `5` | L1 fast-sweep interval (`mtime` / `ctime` / `size`) |
| `WAVECTOR_DAEMON_HASH_INTERVAL_SEC` | `60` | L2 full-`sha256` reconciliation interval, catching mtime-preserving rewrites |
| `WAVECTOR_DAEMON_GOVERNANCE_SEC` | `86400` | L3 embedding-cache governance interval |
| `WAVECTOR_CACHE_MAX_ROWS` | `100000` | Embedding-cache row cap; oldest rows are evicted first |
| `WAVECTOR_CACHE_TTL_DAYS` | `30` | Embedding-cache TTL in days |
| `WAVECTOR_RERANK_URL` | unset | Optional local cross-encoder base URL (expects `POST /rerank`); unset means RRF order |
| `WAVECTOR_RERANK_TOP_N` | `30` | Fused candidates sent to the reranker |
| `WAVECTOR_CHAT_URL` | unset | Ollama base URL for optional fact extraction (`memory_extract`); unset disables it |
| `WAVECTOR_CHAT_MODEL` | `qwen2.5:3b` | Chat model used for extraction |
| `WAVECTOR_VL_EMBED_MODEL` | unset | Optional vision-language embedding model for image→image / text→image search |
| `WAVECTOR_VL_URL` | `WAVECTOR_OLLAMA_URL` | Ollama base URL for the VL model |

---

## 2. Per-project synonym extension (`.wamemory.json`)

General bilingual software-engineering synonyms are built in. To add domain-specific mappings for a repository, place an optional `.wamemory.json` in its root — no changes to this tool's source are needed:

```json
{
  "synonyms": {
    "gate validation": ["gate", "verify_ticket", "qr_code", "checkin"],
    "ticket wallet": ["ticket_wallet", "pass", "voucher"]
  }
}
```

---

## 3. Mounting in an MCP client

### Antigravity CLI

```bash
agy mcp add wavector /path/to/WaVector/.venv/bin/python -m wavector.mcp_server
```

### Standard `.mcp.json`

```json
{
  "mcpServers": {
    "wavector": {
      "type": "stdio",
      "command": "/path/to/WaVector/.venv/bin/python",
      "args": ["-m", "wavector.mcp_server"]
    }
  }
}
```

### Let an agent configure it

You do not have to edit configuration files yourself — just tell any MCP-capable coding agent:

> **帮我配置这个 MCP**

For a deterministic result, include the repository path in the same message:

> 帮我配置这个 MCP：仓库在 `/path/to/WaVector`，用 `.venv/bin/python -m wavector.mcp_server` 启动，server key 用 `wavector`。

The agent should:

1. Locate the client's MCP configuration: CodeBuddy → `~/.codebuddy/.mcp.json`, minimax code → `~/.minimax/mcp.json`, Antigravity CLI → `agy mcp add`, other clients → a workspace `.mcp.json`.
2. Add a `stdio` entry with `command` pointing at the repository's `.venv/bin/python` and `args: ["-m", "wavector.mcp_server"]`.
3. Reconnect the MCP client, then call `vector_list` and confirm 40 tools plus the `[WAVECTOR TOOL USAGE RULE]` tail reminder.
4. Check embedding connectivity with `curl -s http://127.0.0.1:11434/api/tags`; for the verified Windows-Ollama / WSL-mirrored setup see [section 5](#5-verified-embedding-backend-wsl-mirrored-networking--ollama-on-windows).

---

## 4. Recommended workflow

1. **Search before read**: call `code_search(query="...", project="<ProjectName>")` to obtain file paths and line ranges.
2. **Read locally**: read only the context around the hit lines instead of loading whole large files.
3. **Keep fresh automatically**: once the daemon is running, the L1 sweep (5s by default) refreshes indexes incrementally and multiple agents share the same fresh index. For immediate synchronization, call `code_index_sync_files(project="<ProjectName>", paths=[...])`; `code_search`'s `auto_sync=True` remains the standalone and failure fallback.
4. **Audit regularly**: `wavector verify` checks database-versus-disk consistency without modifying the index. Check daemon state with `wavector daemon status` or `journalctl --user -u wavector-indexer -f`.

### Daemon deployment

Index freshness is owned by a standalone service, not by "whoever happens to search". Monitored roots come from the `projects` table; register a new project once with:

```bash
wavector index <root> --project <name>
```

Deploy with systemd user so it follows user login:

```bash
mkdir -p ~/.config/systemd/user
cp /path/to/WaVector/deploy/wavector-indexer.service ~/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user enable --now wavector-indexer
systemctl --user status wavector-indexer
journalctl --user -u wavector-indexer -f
# stop: systemctl --user stop wavector-indexer
```

---

## 5. Verified embedding backend: WSL mirrored networking + Ollama on Windows

This is a verified deployment topology. WaVector does **not** host a model: `OllamaEmbedder` (`src/wavector/embeddings.py`) POSTs to Ollama's `/api/embed`. Here Ollama runs on the **Windows host**, while WSL2 uses **mirrored networking**, so `127.0.0.1:11434` inside WSL reaches the Windows service directly — no NAT address, no port forwarding, no `host.docker.internal`.

### Windows host

Install Ollama for Windows (verified with **0.40.21**) and pull the embedding model. The default listener is `127.0.0.1:11434`:

```powershell
ollama pull bge-m3
# ollama.exe listens on 127.0.0.1:11434 by default
```

Verified model metadata from `/api/tags`: `bge-m3:latest`, GGUF / bert, 566.70M parameters, F16, **1024-dimensional** embeddings, 8192-token context, embedding-only capability.

### WSL2

`C:\Users\<user>\.wslconfig` on the Windows host — verified configuration:

```ini
[wsl2]
memory=4GB
processors=8
swap=16GB
swapFile=D:\\WSL\\Shared\\swap.vhdx
networkingMode=mirrored
dnsTunneling=true
firewall=true
autoProxy=true
```

Apply changes from an elevated Windows PowerShell with `wsl --shutdown`, then reopen the distro. Mirrored mode requires a recent Windows 11 build; `firewall=true` keeps the Windows-side listener reachable from WSL.

No WaVector environment variables need to be set — the defaults already match this topology:

```bash
# WAVECTOR_OLLAMA_URL=http://127.0.0.1:11434
# WAVECTOR_EMBED_MODEL=bge-m3:latest

curl -s http://127.0.0.1:11434/api/tags      # lists bge-m3:latest
curl -s http://127.0.0.1:11434/api/version   # {"version":"0.40.21"}
wavector memory search "backend check"       # end-to-end embedding round trip
```

### Notes

- In mirrored mode, do **not** set `WAVECTOR_OLLAMA_URL` to the NAT gateway address from `/etc/resolv.conf`; `127.0.0.1` is correct here.
- Do not run a second Ollama server inside WSL — it would contend for the same `11434` port.
- `OllamaEmbedder` uses `trust_env=False` and `proxy=None`, so `HTTP_PROXY` / `HTTPS_PROXY` cannot hijack the localhost call.
- In non-mirrored (NAT) mode this shortcut does not hold: bind Ollama to `0.0.0.0` and use the Windows host IP instead. That path is **not** the verified configuration.

---

## 6. Keeping memory trustworthy

Bind a fact to the code it describes when writing it (via `memory_add` binding fields or `memory_bind`). The daemon's deep sweep compares the bound chunk's `content_hash` with the current index and flags drift without rewriting the fact:

```bash
wavector daemon once          # includes memory-binding reconciliation
# or via MCP: memory_review(reconcile=True)
```

Review the queue with `memory_health()` / `memory_review`, then either update the fact with `memory_update` or clear the flag by re-syncing the matching chunk.

Measure retrieval quality on your own repositories with a held-out task set:

```bash
wavector eval eval/tasks.example.json --json
```

The report contains Recall@K, MRR, average latency and approximate token cost — useful when comparing reranker settings or chunking changes.

---

## 7. Troubleshooting: what to run when something fails

Every tool failure names its cause and its fix, and the same diagnosis is available from a shell.

```bash
# Paths, embedding backend, store state - the first thing to run
wavector doctor
```

`wavector doctor` prints the data directory, the embedding backend status (`configured`, `reachable`, `model_present`, `available_models`, `detail`, `hint`) and the state of both stores. The same block is returned by the MCP tool `memory_health` under `embedder`.

Typical findings:

| Symptom | Meaning | Fix |
|---|---|---|
| `WAVECTOR_EMBED_MODEL is not configured` | the setting is empty | set it to a model the backend serves (default `bge-m3:latest`) |
| `WAVECTOR_OLLAMA_URL is not configured` | the endpoint is empty | set it to a reachable base URL (default `http://127.0.0.1:11434`) |
| `embedding backend unreachable at <url>` | nothing is listening | start the backend (`ollama serve`) or point the URL at a running one |
| `does not serve model '<model>'` | the backend runs, but not with that model | `ollama pull <model>` or set `WAVECTOR_EMBED_MODEL` to an installed model |
| store is empty while the database is healthy | nothing was ever embedded | the backend was unreachable or unconfigured during the writes; fix it, then re-index |

MCP clients show the traceback of an unexpected failure in the server log (stderr). `wavector daemon status` keeps the last failure, with its hint, in `daemon-status.json`.

---

## 8. Portability and local extensions

Everything stays inside `data/` — one directory holds both SQLite databases and `artifacts/`.

```bash
# One-file snapshot (uses SQLite online backup, safe against WAL)
wavector backup /path/to/wavector.tar.gz
wavector restore /path/to/wavector.tar.gz --force
```

For cross-machine continuity, copy that single archive (or sync `data/` with your preferred file sync tool) and run `wavector restore` on the other machine. No cloud account is required.

Optional local capabilities:

- `memory_extract` — set `WAVECTOR_CHAT_URL` and pull a small chat model in Ollama, then extract facts from conversation text.
- **Vision-language reality check**: `RizwanMalik/qwen3-vl-embedding-2b:q4_0-q8_0` was tested first and **failed** — Ollama 0.40.21 ignores top-level `images`, giving bit-identical vectors for different images. It was deleted. `embeddinggemma-2:740m` (1.3 GB, 768-dim, Apache-2.0) is the working replacement: Ollama expects map-shaped input `{"input": [{"text": ..., "image": "<base64>"}]}`. Real screenshots gave `images_supported: true` (image A vs B delta 0.13) and text/image queries ranked the correct screenshot first. Enable with `WAVECTOR_VL_EMBED_MODEL=embeddinggemma-2:740m` and restart the MCP client. `memory_vl_probe(path_a, path_b)` verifies any model before you trust image search; on failure WaVector stores no visual vectors and falls back to caption search.
- `memory_attach` — images/documents are copied into `data/artifacts/` and indexed by caption.
- `memory_ingest` — local Markdown/text/JSON documents become searchable memories.
- `code_replace` — guarded source edits; **dry-run by default**, pass `dry_run=False` only after reviewing the preview.
- `memory_claim` / `memory_release` / `memory_audit` — local namespaces and task claims for multiple agents sharing one store.

