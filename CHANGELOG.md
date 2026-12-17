# Changelog

All notable changes to WaVector are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[semantic versioning](https://semver.org/spec/v2.0.0.html).

## [1.0.2] - 2026-12-17

### Fixed

- **Tool failures are actionable.** The MCP SDK hides the text of an unexpected
  exception, so every failing tool used to answer with a bare
  `Error executing tool <name>` — no exception type, no cause, no way forward.
  Every tool now runs behind a guard that returns
  `{success: false, error, error_type, hint, cause}` (dict-returning tools) or
  raises an anticipated tool error carrying the same text (list-returning
  tools, whose schema cannot carry a payload).
- **The text embedding path is validated like the VL path.** An empty
  `WAVECTOR_EMBED_MODEL` or `WAVECTOR_OLLAMA_URL` is reported as
  `<variable> is not configured` instead of being sent to the backend and
  failing as an opaque transport error.
- **Embedding failures name their endpoint and model.** An unreachable
  backend, a missing model or a refused request now report the URL, the model,
  the status code and the root cause (`EmbeddingBackendError`).
- **Connection failures fail fast.** A refused connection is reported
  immediately instead of after four retries with backoff.
- **Failures leave a trace.** The traceback is written to the MCP server log on
  stderr (stdout carries the JSON-RPC channel only), and the daemon status file
  keeps the last failure together with its hint.
- **The CLI no longer dumps a traceback** for an embedding or configuration
  problem; it prints the same structured payload and exits with status 1.

### Added

- `wavector doctor` — diagnoses paths, the embedding backend (configured /
  reachable / model present / available models) and the state of both stores.
- `memory_health` now reports the embedding backend under `embedder`, which
  explains an empty store instead of leaving it to be guessed.
- `vector_list` documents the failure contract, so an agent knows to read
  `error_type` and `hint` before retrying.
- `src/wavector/errors.py` — the single source of truth for typed failures and
  the `{error, error_type, hint, cause}` contract.
- **Releases publish to the MCP Registry by themselves.** A new
  `.github/workflows/publish-mcp-registry.yml` job publishes `server.json`
  through GitHub Actions OIDC when a `v*` tag is pushed — no stored secret, and
  no five-minute registry token to refresh by hand. The release flow is
  documented in [docs/RELEASING.md](docs/RELEASING.md).

### Compatibility

- No tool was added, removed or renamed; the tool count stays at 40 and every
  successful response keeps its existing shape. The failure payload only adds
  fields to the existing `{"success": false, "error": ...}` response, so
  clients that read `success` and `error` keep working.
