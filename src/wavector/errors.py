"""Structured, actionable failure reporting.

The MCP SDK deliberately hides the text of an *unexpected* exception: the model
only sees ``Error executing tool <name>`` and the traceback stays on the
server. That is the right default for a crash, but it is the wrong default for
a failure a user can act on - a missing embedding model, an unreachable
embedding backend, a wrong model name.

This module is the single place that decides how such a failure is described:

- a human-readable ``error`` message,
- the ``error_type`` (the exception class that actually failed),
- a ``hint`` naming the concrete fix, when one is known,
- the root ``cause`` when the failure was wrapped.

Failures that reach the MCP layer are returned as
``{"success": False, "error": ..., "error_type": ..., "hint": ...}`` or, for
tools that return a list, raised as an anticipated ``ToolError`` whose message
carries the same information.
"""

from __future__ import annotations

from typing import Any

import httpx

EMBED_MODEL_ENV = "WAVECTOR_EMBED_MODEL"
EMBED_URL_ENV = "WAVECTOR_OLLAMA_URL"
DEFAULT_EMBED_MODEL = "bge-m3:latest"
DEFAULT_EMBED_URL = "http://127.0.0.1:11434"

GENERIC_HINT = (
    "Unexpected server-side failure. The MCP server log (stderr) holds the full "
    "traceback; run `wavector verify` or `wavector stats` to check the local store."
)


class WavectorError(Exception):
    """Base class for wavector failures that carry a remediation hint."""

    def __init__(self, message: str, hint: str = "") -> None:
        super().__init__(message)
        self.hint = hint


class ConfigurationError(WavectorError):
    """A required setting is missing or empty."""


class EmbeddingBackendError(WavectorError):
    """The embedding backend is unreachable, lacks the model, or refused the request."""


def missing_config_error(env_name: str, hint: str) -> ConfigurationError:
    """Build the standard 'this setting is not configured' failure."""
    return ConfigurationError(f"{env_name} is not configured", hint=hint)


def missing_config_payload(env_name: str, hint: str) -> dict[str, Any]:
    """Structured payload for an optional capability that is not configured."""
    return {
        "success": False,
        "error": f"{env_name} is not configured",
        "error_type": "ConfigurationError",
        "hint": hint,
    }


def embed_model_hint(model: str = DEFAULT_EMBED_MODEL) -> str:
    """Hint for a missing / wrong embedding model name."""
    return (
        f"Set {EMBED_MODEL_ENV} to an embedding model the backend actually serves "
        f"(default {DEFAULT_EMBED_MODEL}). Install it first with "
        f"`ollama pull {model}` or point {EMBED_MODEL_ENV} at an installed model."
    )


def embed_url_hint() -> str:
    """Hint for a missing / wrong embedding backend URL."""
    return (
        f"Set {EMBED_URL_ENV} to the base URL of a running embedding backend "
        f"(default {DEFAULT_EMBED_URL}). Start one with `ollama serve`, or point "
        f"{EMBED_URL_ENV} at a reachable endpoint."
    )


def _root_cause(exc: BaseException) -> BaseException | None:
    """Return the deepest wrapped cause of an exception, if there is one."""
    seen = {id(exc)}
    current = exc
    while current.__cause__ is not None and id(current.__cause__) not in seen:
        current = current.__cause__
        seen.add(id(current))
    return current if current is not exc else None


def _hint_for(exc: BaseException) -> str:
    """Best-effort remediation hint for an exception."""
    hint = getattr(exc, "hint", "")
    if isinstance(hint, str) and hint.strip():
        return hint.strip()
    if isinstance(exc, httpx.ConnectError):
        return (
            "The embedding backend is unreachable. Start it (`ollama serve`) or set "
            f"{EMBED_URL_ENV} to a reachable endpoint, and make sure the model named by "
            f"{EMBED_MODEL_ENV} is installed there."
        )
    if isinstance(exc, httpx.TimeoutException):
        return (
            "The request timed out. The backend may still be loading the model - retry "
            "the call, or raise the timeout if it keeps hanging."
        )
    if isinstance(exc, httpx.HTTPStatusError):
        status = exc.response.status_code
        return (
            f"The backend answered HTTP {status}. Check that {EMBED_URL_ENV} and "
            f"{EMBED_MODEL_ENV} point at a model that exists, and that the service is healthy."
        )
    if isinstance(exc, FileNotFoundError):
        return "The referenced file or directory does not exist. Check the path."
    if isinstance(exc, PermissionError):
        return "The process is not allowed to read or write that path. Check permissions."
    return GENERIC_HINT


def describe_failure(exc: BaseException) -> dict[str, Any]:
    """Describe a failure as a structured, model-readable payload."""
    message = str(exc).strip() or type(exc).__name__
    payload: dict[str, Any] = {
        "success": False,
        "error": message,
        "error_type": type(exc).__name__,
    }
    hint = _hint_for(exc)
    if hint:
        payload["hint"] = hint
    cause = _root_cause(exc)
    if cause is not None:
        payload["cause"] = f"{type(cause).__name__}: {str(cause).strip()}"
    return payload


def failure_message(payload: dict[str, Any]) -> str:
    """Render a failure payload as one actionable line for a tool error."""
    parts = [str(payload.get("error", "tool call failed"))]
    error_type = payload.get("error_type")
    if error_type:
        parts.append(f"(error_type={error_type})")
    cause = payload.get("cause")
    if cause:
        parts.append(f"cause={cause}")
    line = " ".join(parts)
    hint = payload.get("hint")
    if hint:
        line = f"{line}. Hint: {hint}"
    return line


__all__ = [
    "DEFAULT_EMBED_MODEL",
    "DEFAULT_EMBED_URL",
    "EMBED_MODEL_ENV",
    "EMBED_URL_ENV",
    "GENERIC_HINT",
    "ConfigurationError",
    "EmbeddingBackendError",
    "WavectorError",
    "describe_failure",
    "embed_model_hint",
    "embed_url_hint",
    "failure_message",
    "missing_config_error",
    "missing_config_payload",
]
