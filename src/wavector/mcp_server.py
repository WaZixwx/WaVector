"""MCP 2.x stdio server exposing layered memory and multi-project code search tools."""

from __future__ import annotations

import functools
import logging
import sys
from typing import Annotated, Any, Awaitable, Callable, get_origin, get_type_hints

from mcp.server.mcpserver import MCPServer
from mcp.types import CallToolResult, TextContent, ToolAnnotations
from pydantic import Field

from wavector import VectorTool
from wavector.config import Config
from wavector.errors import (
    ConfigurationError,
    describe_failure,
    failure_message,
    missing_config_payload,
)
from wavector.eval import load_tasks, run_eval
from wavector.extract import OllamaChat, extract_and_store
from wavector.ingest import ingest_file
from wavector.usage_rule import REMINDER_MARKER, TOOL_USAGE_RULE

try:  # mcp >= 2.3 reports an anticipated failure with its own text
    from mcp.server.mcpserver.exceptions import ToolError
except ImportError:  # pragma: no cover - older SDK releases
    class ToolError(RuntimeError):  # type: ignore[no-redef]
        """Fallback for SDK releases without the anticipated-failure type."""


logger = logging.getLogger(__name__)


def _configure_error_logging() -> None:
    """Send failure traces to stderr; stdout carries the JSON-RPC channel."""
    log = logging.getLogger("wavector")
    if not any(getattr(h, "_wavector_handler", False) for h in log.handlers):
        handler = logging.StreamHandler(sys.stderr)
        handler.setFormatter(
            logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
        )
        handler._wavector_handler = True  # type: ignore[attr-defined]
        log.addHandler(handler)
    log.setLevel(logging.INFO)
    log.propagate = False
    # Request logs would drown the failure traces this handler exists for.
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)


_configure_error_logging()


class TailReminderMiddleware:
    """Append the fixed usage rule to the output of every tools/call.

    The reminder is appended to the tool result rather than the system prompt,
    so it does not alter the LLM prefix-cache prefix. The first recomputation
    after compaction is caused by compaction itself; afterwards the cache
    remains stable. The text comes from the single source of truth,
    usage_rule.TOOL_USAGE_RULE, and is deduplicated with REMINDER_MARKER so the
    same output is never appended twice.

    SDK versions differ: this middleware runs before output conversion, so a
    raw tools/call result may be an already-serialized dict (content as
    [{'type', 'text'}, ...]) in mcp 1.x, or a CallToolResult object in others.
    Both shapes are supported.
    """

    @staticmethod
    def _append(result: Any) -> Any:
        if isinstance(result, CallToolResult):
            existing = "\n".join(
                b.text for b in result.content if isinstance(b, TextContent)
            )
            if REMINDER_MARKER in existing:
                return result
            result.content.append(TextContent(type="text", text=TOOL_USAGE_RULE))
            return result
        if isinstance(result, dict) and isinstance(result.get("content"), list):
            existing = "\n".join(
                str(b.get("text", ""))
                for b in result["content"]
                if isinstance(b, dict)
            )
            if REMINDER_MARKER in existing:
                return result
            result["content"].append({"type": "text", "text": TOOL_USAGE_RULE})
        return result

    async def __call__(self, ctx: Any, call_next: Any) -> Any:
        result = await call_next(ctx)
        if getattr(ctx, "method", None) != "tools/call":
            return result
        return self._append(result)


server = MCPServer("wavector_mcp", middleware=[TailReminderMiddleware()])
_tool: VectorTool | None = None


def get_tool() -> VectorTool:
    """Return initialized VectorTool singleton for the MCP server process."""
    global _tool
    if _tool is None:
        _tool = VectorTool(Config())
        _tool.init_all()
    return _tool


def _returns_sequence(fn: Callable[..., Any]) -> bool:
    """True when a tool's declared return type is a list.

    List-returning tools cannot carry a structured error payload without
    breaking their schema, so their failures are raised as anticipated tool
    errors instead.
    """
    try:
        origin = get_origin(get_type_hints(fn).get("return"))
    except Exception:
        origin = None
    if origin is not None:
        return origin in (list, tuple, set)
    raw = fn.__annotations__.get("return")
    return isinstance(raw, str) and raw.strip().startswith(("list", "Sequence", "tuple"))


def _tool_guard(fn: Callable[..., Awaitable[Any]]) -> Callable[..., Awaitable[Any]]:
    """Give a tool one failure contract.

    The MCP SDK hides the text of an *unexpected* exception: a crash reaches
    the model as a bare "Error executing tool <name>" with no cause, no type
    and no way forward. This wrapper turns every failure into an actionable
    one - a structured payload for tools that return a dict, an anticipated
    tool error for tools that return a list - and always leaves a trace in the
    server log.
    """
    sequence = _returns_sequence(fn)

    @functools.wraps(fn)
    async def wrapper(*args: Any, **kwargs: Any) -> Any:
        try:
            return await fn(*args, **kwargs)
        except ToolError:
            raise
        except Exception as exc:
            payload = describe_failure(exc)
            if isinstance(exc, (ValueError, ConfigurationError)):
                logger.info("tool %s failed: %s", fn.__name__, payload["error"])
            elif getattr(exc, "hint", ""):
                logger.warning("tool %s failed: %s", fn.__name__, payload["error"])
            else:
                logger.exception("tool %s failed: %s", fn.__name__, payload["error"])
            if sequence:
                raise ToolError(failure_message(payload)) from exc
            return payload

    return wrapper


def mcp_tool(
    **kwargs: Any,
) -> Callable[[Callable[..., Awaitable[Any]]], Callable[..., Awaitable[Any]]]:
    """Register an MCP tool with the shared failure contract."""

    def decorator(fn: Callable[..., Awaitable[Any]]) -> Callable[..., Awaitable[Any]]:
        return server.tool(**kwargs)(_tool_guard(fn))

    return decorator


@mcp_tool()
async def vector_list() -> dict[str, Any]:
    """Usage overview: tool list, layer descriptions, workflow and cautions.

    Call this first when unsure which tool to use. The list is generated
    dynamically from the MCP registry, so it always matches the implementation
    and never drifts from the documentation.
    """
    tools = await server.list_tools()
    return {
        "server": "wavector_mcp",
        "tool_count": len(tools),
        "tools": [
            {
                "name": t.name,
                "description": t.description,
                "params": list((t.input_schema or {}).get("properties", {}).keys()),
            }
            for t in tools
        ],
        "layers": {
            "A": "User profile and long-term engineering preferences",
            "B": "System environment and verified toolchain facts",
            "C": "Project-specific knowledge, strictly isolated by project",
            "P": "Project dossier (origins/history/goals/mechanisms/current state, grouped by metadata.section)",
            "IMPORTANT": "Important memories (marked with [IMPORTANT] plus type and tech stack)",
            "rule": "Writes to C/P require project; queries are not restricted by it",
        },
        "recommended_workflow": [
            "1. Search before read: code_search(query, project) locates files and line ranges",
            "2. Read locally: read only the surrounding lines, never whole large files",
            "3. Stay fresh: the daemon L1 sweep refreshes automatically; use code_index_sync_files for instant sync",
            "4. Audit regularly: wavector verify checks database-versus-disk consistency",
        ],
        "cautions": [
            "Inspect surrounding_content / neighboring lines before editing a hit; never judge out of context",
            "C/P writes require project; queries are not restricted by it",
            "memory_add requires author attribution; handoff_import enforces attribution and content-hash dedupe",
            "Keep code_search auto_sync enabled so stale indexes are never returned",
            "Never load whole large files into context; locate lines with code_search and read locally",
            "Use memory_get_tail_context for tail injection; keep it out of the system prompt to protect the prefix cache",
            "Configure project-specific synonyms in .wamemory.json at the project root",
            "Resolved annotations no longer appear in search results by default",
            "Every tool output ends with an auto-appended usage rule (middleware, idempotent, cache-safe)",
            "On a failure read error_type and hint first: the fix is usually a setting or a missing model, not a different query",
        ],
        "error_contract": {
            "shape": {
                "success": False,
                "error": "<what went wrong>",
                "error_type": "<exception class>",
                "hint": "<the concrete fix, when one is known>",
            },
            "note": (
                "A failing tool never dies with a bare 'Error executing tool <name>': it "
                "returns this payload (or raises an anticipated tool error carrying the "
                "same text for list-returning tools). The full traceback stays in the "
                "server log on stderr."
            ),
        },
        "embedding_status": (
            "memory_health reports the embedding backend (configured / reachable / model "
            "present); an empty store with a healthy database usually means the backend "
            "is unreachable or the model is not installed."
        ),
        "reminder": TOOL_USAGE_RULE.strip(),
        "docs": [
            "docs/MCP_TOOLS.md",
            "docs/USAGE.md",
            "README.md",
        ],
    }


@mcp_tool()
async def search(
    query: str,
    scope: str = "both",
    project: str | list[str] | None = None,
    layer: str | list[str] | None = None,
    tags: list[str] | None = None,
    metadata: dict[str, Any] | None = None,
    as_of: str | None = None,
    branch: str | list[str] | None = None,
    kind: str | list[str] | None = None,
    author: str | list[str] | None = None,
    include_resolved: bool = False,
    namespace: str | None = None,
    path_filter: str | None = None,
    language: str | None = None,
    top_k: int = 10,
    min_similarity: float = 0.25,
    auto_sync: bool = True,
    context_lines: int = 8,
) -> dict[str, Any]:
    """Unified retrieval over memory, code, or both; scope='both' by default.

    With no filters, searches the whole store. Once project / layer / tags /
    metadata / path_filter / language are supplied, each is applied exactly
    and the filters compose freely.

    Args:
        query: retrieval intent or question.
        scope: 'memory' / 'code' / 'both', default 'both'.
        project: exact project name, single value or list; omitted means all projects.
        layer: exact layer name (A/B/C/P/IMPORTANT or alias), single value or list; omitted means all layers.
        tags: memory tags, all of which must match.
        metadata: exact key/value matches on memory metadata.
        path_filter: relative code-path substring, applied when scope is code/both.
        language: code language suffix, applied when scope is code/both.
        top_k: results per branch, range 1-50.
        min_similarity: cosine threshold for memory; not applicable to the code branch, which uses RRF.
        auto_sync: whether to synchronize disk state before code search.
        context_lines: lines of context re-read around code hits.
    """
    return await get_tool().unified_search(
        query=query, scope=scope, project=project, layer=layer,
        tags=tags, metadata=metadata, as_of=as_of, branch=branch,
        kind=kind, author=author, include_resolved=include_resolved,
        namespace=namespace,
        path_filter=path_filter, language=language, top_k=top_k,
        min_similarity=min_similarity, auto_sync=auto_sync, context_lines=context_lines,
    )


@mcp_tool()
async def memory_search(
    query: str,
    layer: str | list[str] | None = None,
    project: str | list[str] | None = None,
    tags: list[str] | None = None,
    metadata: dict[str, Any] | None = None,
    top_k: int = 5,
    min_similarity: float = 0.35,
    namespace: str | None = None,
) -> list[dict[str, Any]]:
    """Cosine-search memories with feedback-weighted ranking. Omitting layer/project searches everything."""
    return await get_tool().memory.search(
        query=query,
        layer=layer,
        project=project,
        tags=tags,
        metadata=metadata,
        top_k=top_k,
        min_similarity=min_similarity,
        namespace=namespace,
    )


@mcp_tool()
async def memory_add(
    layer: str,
    title: str,
    content: str,
    author: str,
    project: str | None = None,
    tags: list[str] | None = None,
    metadata: dict[str, Any] | None = None,
    source: str | None = None,
    kind: str = "memory",
    target: str | None = None,
    valid_from: str | None = None,
    valid_to: str | None = None,
    branch: str = "main",
    binding_project: str | None = None,
    binding_path: str | None = None,
    binding_symbol: str | None = None,
    binding_hash: str | None = None,
    namespace: str = "default",
) -> dict[str, Any]:
    """Write a memory. author is required; C/P layers require project.

    Binding fields link the memory to a code chunk so the daemon can flag it
    for review when that chunk changes.
    """
    return await get_tool().memory.add(
        layer=layer, title=title, content=content, author=author,
        project=project, tags=tags, metadata=metadata, source=source,
        kind=kind, target=target, valid_from=valid_from, valid_to=valid_to, branch=branch,
        binding_project=binding_project, binding_path=binding_path,
        binding_symbol=binding_symbol, binding_hash=binding_hash,
        namespace=namespace,
    )


@mcp_tool()
async def annotation_add(
    target: str,
    body: str,
    author: str,
    project: str | None = None,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Add an unbounded annotation; target is memory:<id> or code:<project>:<path>:<line>."""
    return await get_tool().memory.add_annotation(
        target=target, body=body, author=author, project=project, metadata=metadata
    )


@mcp_tool()
async def annotation_resolve(annotation_id: int, author: str, delete: bool = True) -> dict[str, Any]:
    """Mark an annotation resolved: deleted by default, or marked resolved for audit."""
    return get_tool().memory.resolve_annotation(annotation_id, author, delete)


@mcp_tool()
async def memory_feedback(memory_id: int, outcome: str, author: str | None = None, note: str | None = None) -> dict[str, Any]:
    """Record feedback and adjust strength: adopted raises rank, misleading lowers it, ignored only logs."""
    return get_tool().memory.feedback_record(memory_id, outcome, author, note)


@mcp_tool()
async def memory_link(src: int, dst: int, relation: str) -> dict[str, Any]:
    """Create a memory edge with relation related / contradicts / derives."""
    return get_tool().memory.add_link(src, dst, relation)


@mcp_tool()
async def memory_links(memory_id: int) -> list[dict[str, Any]]:
    """List all edges attached to a memory."""
    return get_tool().memory.get_links(memory_id)


@mcp_tool()
async def memory_claim(
    task_key: str,
    agent: str,
    namespace: str = "default",
    ttl_sec: int = 900,
) -> dict[str, Any]:
    """Atomically claim a local task key; unexpired claims block other agents."""
    return get_tool().memory.claim(task_key, agent, namespace, ttl_sec)


@mcp_tool()
async def memory_release(task_key: str, agent: str) -> dict[str, Any]:
    """Release a claim; only the claiming agent may release it."""
    return get_tool().memory.release(task_key, agent)


@mcp_tool()
async def memory_audit(memory_id: int | None = None, limit: int = 50) -> list[dict[str, Any]]:
    """Return recent local audit entries for changes to memories."""
    return get_tool().memory.audit_log(memory_id, limit)


@mcp_tool()
async def memory_bind(
    memory_id: int,
    project: str | None,
    path: str,
    symbol: str | None = None,
    chunk_hash: str | None = None,
) -> dict[str, Any]:
    """Bind a memory to a code chunk; drift flags it for review on the next deep sweep."""
    return get_tool().memory.bind(memory_id, project, path, symbol, chunk_hash)


@mcp_tool()
async def memory_review(reconcile: bool = True, project: str | None = None) -> dict[str, Any]:
    """Reconcile memory bindings against the code index and return the review queue."""
    report = get_tool().memory.reconcile_bindings(get_tool().code_index) if reconcile else None
    queue = get_tool().memory.review_queue(project)
    return {"success": True, "reconcile": report, "count": len(queue), "queue": queue}


@mcp_tool()
async def memory_health(project: str | None = None) -> dict[str, Any]:
    """Diagnose store health: layers, attribution, staleness, annotations, low strength and contradictions.

    Also reports the embedding backend status (configured / reachable / model
    present). An unreachable embedding service is the usual reason a store stays
    empty, so the diagnosis names it instead of leaving it to be guessed.
    """
    tool = get_tool()
    health = tool.memory.memory_health(project)
    health["embedder"] = await tool.embedder_status()
    return health


@mcp_tool()
async def memory_recall(query: str, goal: str | None = None, project: str | None = None) -> dict[str, Any]:
    """Active recall: hits, coverage gaps, contradictions and stale entries, not just matches."""
    return await get_tool().memory.recall(query, goal, project)


@mcp_tool()
async def handoff_export(project: str | None = None, since: str | None = None, author: str = "handoff") -> dict[str, Any]:
    """Export a compact memory delta for cross-session handoff, replacing Markdown chat logs."""
    return await get_tool().memory.handoff_export(project, since, author)


@mcp_tool()
async def handoff_import(delta: dict[str, Any], author: str, source: str = "handoff") -> dict[str, Any]:
    """Import a memory delta with content-hash deduplication and mandatory attribution."""
    return await get_tool().memory.handoff_import(delta, author, source)


@mcp_tool()
async def code_index_rebuild(
    project: str,
    mode: str = "full",
    chunks: list[str | int] | None = None,
    files: list[str] | None = None,
    force: bool = True,
) -> dict[str, Any]:
    """Targeted recomputation: full overwrite, chunks by ID/symbol, or files by name (no limit)."""
    return await get_tool().code_index.rebuild(project, mode, chunks, files, force)


@mcp_tool()
async def memory_update(
    memory_id: int,
    title: str | None = None,
    content: str | None = None,
    project: str | None = None,
    tags: list[str] | None = None,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Update a memory; recompute its embedding when the content changes."""
    return await get_tool().memory.update(
        memory_id=memory_id,
        title=title,
        content=content,
        project=project,
        tags=tags,
        metadata=metadata,
    )


@mcp_tool()
async def memory_delete(memory_id: int) -> dict[str, Any]:
    """Delete one memory by ID."""
    return get_tool().memory.delete(memory_id)


@mcp_tool()
async def memory_get(memory_id: int) -> dict[str, Any] | None:
    """Fetch the full detail of one memory by ID."""
    return get_tool().memory.get(memory_id)


@mcp_tool()
async def memory_list(
    layer: str | list[str] | None = None,
    project: str | list[str] | None = None,
    tags: list[str] | None = None,
    metadata: dict[str, Any] | None = None,
    limit: int = 100,
    namespace: str | None = None,
) -> list[dict[str, Any]]:
    """List memories; no filters means the whole store, supplied filters are exact."""
    return get_tool().memory.list(
        layer=layer, project=project, tags=tags, metadata=metadata,
        limit=limit, namespace=namespace,
    )


@mcp_tool()
async def memory_dossier_get(project: str) -> dict[str, Any]:
    """Return all Layer P entries for a project at once, grouped by metadata.section with Markdown.

    A deterministic entry point for reading origins, history, goals, mechanisms
    and current state when taking over a project; it does not depend on vector
    similarity. For similarity search use memory_search(layer='P', project=...).
    """
    return get_tool().memory.get_dossier(project)


@mcp_tool(
    annotations=ToolAnnotations(
        readOnlyHint=True,
        destructiveHint=False,
        idempotentHint=True,
        openWorldHint=False,
    )
)
async def memory_get_tail_context(
    query: Annotated[
        str,
        Field(description="Natural-language query embedded once and matched against all four memory layers; must not be empty."),
    ],
    project: Annotated[
        str | None,
        Field(description="Scopes C/P project memories to this project id; A/B global layers are always searched. Omit to skip project layers."),
    ] = None,
    top_k_per_layer: Annotated[
        int,
        Field(description="Maximum hits taken from each of layers A/B/C/P (clamped to 1-20, default 3); the block grows at most 4x this value."),
    ] = 3,
) -> dict[str, Any]:
    """Build a ready-to-append prompt-tail block from layered-memory search hits, ordered so dynamic memory content stays after the stable API prefix and does not invalidate the LLM prefix cache.

    Read-only and local: formats existing memories only; it never adds, updates or deletes anything and calls no external service beyond the configured local embedder. Repeated calls with the same inputs return the same block.

    Use this when assembling a prompt whose prefix should stay cache-stable across turns. For raw ranked hits with similarity scores use memory_search; for coverage gaps, contradictions and stale entries use memory_recall; to fetch one memory by id use memory_get.

    Returns `tail_context_injection` (the formatted text block) and `matched_counts` per layer.
    """
    return await get_tool().memory.get_tail_context(
        query=query,
        project=project,
        top_k_per_layer=top_k_per_layer,
    )


@mcp_tool()
async def code_search(
    query: str,
    project: str | None = None,
    path_filter: str | None = None,
    language: str | None = None,
    top_k: int = 8,
    auto_sync: bool = True,
    context_lines: int = 8,
) -> list[dict[str, Any]]:
    """Project-level code search: FTS5 BM25 + dense vectors + RRF, with snippets re-read from disk.

    Follow search-before-read: confirm the calling context from `surrounding_content`
    or a local `read_file` before editing, and never load whole large files.

    Args:
        query: natural-language intent or symbol keywords.
        project: optional project name; when omitted, all projects are synced before cross-project search.
        path_filter: relative path substring, e.g. 'backend/src' or 'frontend/src/views'.
        language: language / suffix filter, e.g. 'rs', 'ts', 'vue', 'py', 'go', 'md'.
        top_k: number of most relevant snippets, range 1-50, default 8.
        auto_sync: replay disk changes and clear ghosts before search; enabled by default so no stale index is returned.
        context_lines: lines re-read on each side of a hit as `surrounding_content`, range 0-50, default 8.
    """
    return await get_tool().search_code(
        query=query,
        project=project,
        path_filter=path_filter,
        language=language,
        top_k=top_k,
        auto_sync=auto_sync,
        context_lines=context_lines,
    )


@mcp_tool()
async def code_index_build(
    root: str,
    project: str | None = None,
    incremental: bool = True,
) -> dict[str, Any]:
    """Build or incrementally update a project's code index, clearing deleted ghost files.

    Args:
        root: absolute path to the project root.
        project: project identifier, defaulting to the directory name.
        incremental: incremental update by default; False rebuilds the project index.
    """
    return await get_tool().build_code_index(
        root=root,
        project=project,
        incremental=incremental,
    )


@mcp_tool()
async def code_index_sync_files(
    project: str,
    paths: list[str],
) -> dict[str, Any]:
    """Synchronize only the listed files within a project; deleted files are removed from the index."""
    return await get_tool().code_index.sync_files(project=project, paths=paths)


@mcp_tool()
async def memory_vl_probe(image_a: str, image_b: str) -> dict[str, Any]:
    """Check whether the configured VL model truly encodes images via /api/embed."""
    tool = get_tool()
    if tool.vl is None:
        return missing_config_payload(
            "WAVECTOR_VL_EMBED_MODEL",
            "Set WAVECTOR_VL_EMBED_MODEL to a vision-language embedding model served "
            "by the Ollama endpoint (e.g. embeddinggemma-2:740m) and restart the MCP "
            "client. Image search is optional: caption search keeps working without it.",
        )
    report = await tool.vl.probe_images(image_a, image_b)
    report["success"] = True
    return report


@mcp_tool()
async def memory_search_image(
    query: str,
    top_k: int = 5,
    namespace: str | None = None,
) -> dict[str, Any]:
    """Search artifacts by image or text using the vision-language embedding model."""
    tool = get_tool()
    if tool.vl is None:
        return missing_config_payload(
            "WAVECTOR_VL_EMBED_MODEL",
            "Set WAVECTOR_VL_EMBED_MODEL to a vision-language embedding model served "
            "by the Ollama endpoint (e.g. embeddinggemma-2:740m) and restart the MCP "
            "client. Image search is optional: caption search keeps working without it.",
        )
    from pathlib import Path

    is_image = Path(query).is_file() and Path(query).suffix.lower() in {
        ".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp"
    }
    vec = await tool.vl.embed("" if is_image else query, query if is_image else None)
    hits = tool.memory.search_vl_image(vec, top_k=top_k, namespace=namespace)
    return {"success": True, "query_type": "image" if is_image else "text", "hits": hits}


@mcp_tool()
async def memory_ingest(
    path: str,
    author: str,
    project: str | None = None,
    namespace: str = "default",
) -> dict[str, Any]:
    """Chunk a local document and write each chunk into layered memory."""
    return await ingest_file(get_tool().memory, path, author, project, namespace)


@mcp_tool()
async def memory_attach(
    path: str,
    caption: str,
    author: str,
    project: str | None = None,
    namespace: str = "default",
) -> dict[str, Any]:
    """Store a local file under data/artifacts and index its caption for retrieval."""
    return await get_tool().memory.attach(path, caption, author, project, namespace)


@mcp_tool()
async def memory_extract(
    text: str,
    author: str,
    project: str | None = None,
    namespace: str = "default",
    source: str | None = None,
) -> dict[str, Any]:
    """Extract durable facts with a local chat model and store them as memories."""
    tool = get_tool()
    if not tool.config.chat_url:
        return missing_config_payload(
            "WAVECTOR_CHAT_URL",
            "Set WAVECTOR_CHAT_URL to the base URL of a local Ollama chat endpoint and "
            "pull a small chat model (`ollama pull qwen2.5:3b`). Fact extraction is "
            "optional: memories can be written without it.",
        )
    chat = OllamaChat(
        tool.config.chat_url, tool.config.chat_model, tool.config.request_timeout
    )
    try:
        return await extract_and_store(
            tool.memory, text, author, chat, project, namespace, source
        )
    finally:
        await chat.aclose()


@mcp_tool()
async def eval_run(tasks_path: str, top_k: int = 5) -> dict[str, Any]:
    """Run a JSON task set and report Recall@K, MRR, latency and approximate tokens."""
    tasks = load_tasks(tasks_path)
    report = await run_eval(get_tool(), tasks, top_k=top_k)
    report["success"] = True
    return report


@mcp_tool()
async def code_replace(
    project: str,
    path: str,
    old: str,
    new: str,
    symbol: str | None = None,
    dry_run: bool = True,
) -> dict[str, Any]:
    """Hash-verified single-occurrence edit; dry-run by default. Ambiguity is refused."""
    return get_tool().code_index.safe_replace(
        project, path, old, new, symbol, dry_run
    )


@mcp_tool()
async def code_find_references(project: str, path: str, symbol: str | None = None) -> dict[str, Any]:
    """List files that import the given file, using the lightweight import graph."""
    refs = get_tool().code_index.find_references(project, path, symbol)
    return {"success": True, "project": project, "path": path, "references": refs}


@mcp_tool()
async def code_impact(
    project: str,
    path: str,
    symbol: str | None = None,
    depth: int = 2,
) -> dict[str, Any]:
    """Show transitively affected files if `path` changes (reverse import BFS)."""
    return get_tool().code_index.impact(project, path, symbol, depth)


@mcp_tool()
async def code_graph_stats(project: str | None = None) -> dict[str, Any]:
    """Show import-graph edge count and the most central files."""
    return get_tool().code_index.graph_stats(project)


@mcp_tool()
async def code_index_stats(project: str | None = None) -> dict[str, Any]:
    """Show index statistics globally or for one project."""
    return get_tool().code_index.stats(project=project)


@mcp_tool()
async def code_index_delete(project: str) -> dict[str, Any]:
    """Delete all index data for a project without touching source files on disk."""
    return get_tool().code_index.delete_project(project=project)


def main() -> None:
    """Entry point for stdio MCP server."""
    get_tool()
    server.run(transport="stdio")


if __name__ == "__main__":
    main()
