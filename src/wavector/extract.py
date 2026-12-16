"""Optional LLM-backed fact extraction from local text.

Uses the same Ollama service as embeddings, but a chat model. Nothing is
extracted unless WAVECTOR_CHAT_URL is configured; every extracted fact is
stored as an ordinary memory with `kind='fact'`, so it stays inside the same
SQLite store and obeys namespace/project/feedback rules.
"""

from __future__ import annotations

import json
from typing import Any, Awaitable, Callable

import httpx

Reply = Callable[[str], Awaitable[str]]

_PROMPT = """Extract durable facts from the text below as a JSON array of short strings.
Keep only facts that remain useful in future sessions. Return JSON only.

TEXT:
{text}
"""


async def extract_facts(text: str, reply: Reply) -> list[str]:
    """Ask a chat model for atomic facts and parse the JSON reply."""
    cleaned = text.strip()
    if not cleaned:
        raise ValueError("text must not be empty")
    raw = (await reply(_PROMPT.format(text=cleaned))).strip()
    if raw.startswith("```"):
        raw = raw.strip("`")
        if raw.lower().startswith("json"):
            raw = raw[4:].strip()
    try:
        data = json.loads(raw)
    except ValueError as exc:
        raise ValueError("chat model did not return valid JSON") from exc
    if isinstance(data, dict):
        data = data.get("facts") or []
    if not isinstance(data, list):
        raise ValueError("expected a JSON array of facts")
    return [str(item).strip() for item in data if str(item).strip()]


class OllamaChat:
    """Minimal chat client for /api/chat with proxy bypass."""

    def __init__(self, base_url: str, model: str, timeout: float = 60.0) -> None:
        self.url = base_url.rstrip("/") + "/api/chat"
        self.model = model
        self.timeout = timeout
        self._client: httpx.AsyncClient | None = None

    def _get_client(self) -> httpx.AsyncClient:
        if self._client is None or getattr(self._client, "is_closed", False):
            transport = httpx.AsyncHTTPTransport(proxy=None)
            self._client = httpx.AsyncClient(
                transport=transport, timeout=self.timeout, trust_env=False
            )
        return self._client

    async def aclose(self) -> None:
        if self._client is not None and not self._client.is_closed:
            await self._client.aclose()
        self._client = None

    async def __call__(self, prompt: str) -> str:
        resp = await self._get_client().post(
            self.url,
            json={
                "model": self.model,
                "messages": [{"role": "user", "content": prompt}],
                "stream": False,
                "format": "json",
            },
        )
        resp.raise_for_status()
        data = resp.json()
        return str((data.get("message") or {}).get("content") or "")


async def extract_and_store(
    memory: Any,
    text: str,
    author: str,
    chat: Any,
    project: str | None = None,
    namespace: str = "default",
    source: str | None = None,
) -> dict[str, Any]:
    """Extract facts and write them as ordinary memories."""
    facts = await extract_facts(text, chat)
    ids: list[int] = []
    for fact in facts:
        result = await memory.add(
            layer="C" if project else "A",
            title=fact[:80],
            content=fact,
            project=project,
            author=author,
            source=source or "extract",
            kind="fact",
            namespace=namespace,
        )
        ids.append(int(result["id"]))
    return {"success": True, "extracted": len(facts), "ids": ids}
