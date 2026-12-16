"""Tail-injection prompt formatter to preserve LLM API prefix cache."""

from __future__ import annotations

from typing import Any, Sequence


def format_tail_context(
    layer_a_memories: Sequence[dict[str, Any]] | None = None,
    layer_b_memories: Sequence[dict[str, Any]] | None = None,
    layer_c_memories: Sequence[dict[str, Any]] | None = None,
    layer_p_memories: Sequence[dict[str, Any]] | None = None,
    query: str = "",
) -> str:
    """Format matched layered memories for appending to the end of a prompt."""
    del query  # Reserved for optional trace headers without breaking prefix cache.
    sections: list[str] = []

    if layer_p_memories:
        lines = ["### [Layer P: 项目档案（起源 / 历程 / 目标 / 详情）]"]
        for m in layer_p_memories:
            sim = f" (相似度: {m['similarity']})" if "similarity" in m else ""
            proj = m.get("project") or "通用"
            section = m.get("metadata", {}).get("section") or "未分类"
            lines.append(f"- **{m['title']}** (项目: {proj}, 分节: {section}){sim}:\n  {m['content']}")
        sections.append("\n".join(lines))

    if layer_a_memories:
        lines = ["### [Layer A: 用户画像与长期特质]"]
        for m in layer_a_memories:
            sim = f" (相似度: {m['similarity']})" if "similarity" in m else ""
            lines.append(f"- **{m['title']}**{sim}:\n  {m['content']}")
        sections.append("\n".join(lines))

    if layer_b_memories:
        lines = ["### [Layer B: 系统环境与已核实工具链事实]"]
        for m in layer_b_memories:
            sim = f" (相似度: {m['similarity']})" if "similarity" in m else ""
            lines.append(f"- **{m['title']}**{sim}:\n  {m['content']}")
        sections.append("\n".join(lines))

    if layer_c_memories:
        lines = ["### [Layer C: 项目专精知识与业务约束]"]
        for m in layer_c_memories:
            sim = f" (相似度: {m['similarity']})" if "similarity" in m else ""
            proj = m.get("project") or "通用"
            lines.append(f"- **{m['title']}** (项目: {proj}){sim}:\n  {m['content']}")
        sections.append("\n".join(lines))

    if not sections:
        return ""

    body = "\n\n".join(sections)
    return (
        "\n\n<!-- [CACHE-FRIENDLY TAIL CONTEXT INJECTION: 保留前缀缓存命中，动态上下文置于末尾] -->\n"
        "--- 记忆知识库末尾注入 ---\n"
        f"{body}\n"
        "--- 记忆注入结束 ---\n"
    )
