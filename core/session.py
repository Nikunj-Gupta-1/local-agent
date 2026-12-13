"""
core/session.py
───────────────
Bounded multi-turn conversation history for AgentEngine sessions.
Keeps recent user/assistant exchanges within active context-mode budgets.
"""

from __future__ import annotations

from typing import Any, Dict, List


class SessionHistory:
    """Stores and slices bounded multi-turn conversation history."""

    def __init__(self, max_entries: int = 24, max_user_chars: int = 3000, max_assistant_chars: int = 6000):
        self.max_entries = max_entries
        self.max_user_chars = max_user_chars
        self.max_assistant_chars = max_assistant_chars
        self.messages: List[Dict[str, str]] = []

    def clear(self) -> None:
        self.messages.clear()

    def record_turn(self, user_prompt: str, assistant_reply: str) -> None:
        """Persist a completed user/assistant turn (bounded per turn and total length)."""
        u_txt = (user_prompt or "").strip()
        a_txt = (assistant_reply or "").strip()
        if not u_txt:
            return
        self.messages.append({"role": "user", "content": u_txt[: self.max_user_chars]})
        if a_txt:
            self.messages.append({"role": "assistant", "content": a_txt[: self.max_assistant_chars]})
        if len(self.messages) > self.max_entries:
            self.messages = self.messages[-self.max_entries :]

    def recent_messages(self, profile: Dict[str, Any]) -> List[Dict[str, str]]:
        """Return recent turns fitting safely inside a fraction of the active context profile."""
        if not self.messages:
            return []
        mode_id = profile.get("id", "normal")
        max_chars = {"low": 2400, "normal": 8000, "high": 16000}.get(mode_id, 6000)

        selected: List[Dict[str, str]] = []
        used = 0
        for msg in reversed(self.messages):
            content = str(msg.get("content", ""))
            if used + len(content) > max_chars and selected:
                break
            if len(content) > max_chars:
                content = content[: max(400, max_chars - 40)] + "\n... [earlier reply truncated]"
            selected.append({"role": msg["role"], "content": content})
            used += len(content)

        selected.reverse()
        while selected and selected[0].get("role") != "user":
            selected.pop(0)
        return selected

    def format_summary(self, profile: Dict[str, Any], max_messages: int = 6, max_snippet_chars: int = 900) -> str:
        """Compact readable summary of recent turns for PlannerAgent context."""
        msgs = self.recent_messages(profile)
        if not msgs:
            return ""
        lines: List[str] = []
        for msg in msgs[-max_messages:]:
            role = "User" if msg["role"] == "user" else "Assistant"
            snippet = msg["content"].strip()
            if len(snippet) > max_snippet_chars:
                snippet = snippet[:max_snippet_chars] + "..."
            lines.append(f"{role}: {snippet}")
        return "\n".join(lines)
