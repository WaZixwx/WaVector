"""WaVector tool usage rule (single source of truth).

Shared by the MCP server's TailReminderMiddleware and the CodeBuddy
UserPromptSubmit hook so the two copies cannot drift. The reminder is appended
to the end of tool output or the user prompt, never to the head of the system
prompt, so it does not trigger LLM prefix-cache recomputation.
"""

REMINDER_MARKER = "[WAVECTOR TOOL USAGE RULE]"

TOOL_USAGE_RULE = (
    "\n\n---\n" + REMINDER_MARKER + "\n"
    "1. For any task touching this project's code or memory, read context first with "
    "mcp__wavector__search / code_search / memory_recall; never edit from memory alone.\n"
    "2. When unsure which tools or parameters to use, call mcp__wavector__vector_list "
    "for the full list and cautions.\n"
    "3. After a hit, inspect surrounding_content or read nearby lines locally before editing; "
    "never load whole large files into context.\n"
    "4. To place context at the end of the conversation without breaking the prefix cache, use "
    "memory_get_tail_context; never put it in the system prompt.\n"
)
