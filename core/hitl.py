"""
core/hitl.py
────────────
Human-in-the-Loop (HITL) approval gate and interactive response queue manager.
Supports Safe, Auto, and Strict safety modes plus ask_user and plan review gates.
"""

from __future__ import annotations

import queue
import time
from typing import Any, Callable, Dict, Generator, Optional

MUTATING_TOOLS = frozenset({"run_command", "write_file", "edit_file_lines"})
VALID_SAFETY_MODES = frozenset({"safe", "auto", "strict"})


class HITLGate:
    """Manages safety policies and non-deadlocking approval queues."""

    def __init__(self, safety_mode: str = "safe"):
        mode = (safety_mode or "safe").strip().lower()
        self.safety_mode: str = mode if mode in VALID_SAFETY_MODES else "safe"
        self.approval_queues: Dict[str, queue.Queue] = {}
        self._action_seq = 0

    def set_safety_mode(self, mode: str) -> None:
        norm = (mode or "").strip().lower()
        if norm in VALID_SAFETY_MODES:
            self.safety_mode = norm

    def next_action_id(self, name: str) -> str:
        self._action_seq += 1
        return f"action_{int(time.time() * 1000)}_{self._action_seq}_{name}"

    def submit_response(self, action_id: str, response_data: Dict[str, Any]) -> None:
        """Deliver user approval/input from the UI or CLI to a waiting HITL queue."""
        q = self.approval_queues.get(action_id)
        if q is not None:
            q.put(response_data)

    def await_response(
        self,
        event_payload: Dict[str, Any],
    ) -> Generator[Dict[str, Any], None, Dict[str, Any]]:
        """Register queue BEFORE yielding so synchronous/fast consumers never deadlock."""
        action_id = event_payload["action_id"]
        q: queue.Queue = queue.Queue()
        self.approval_queues[action_id] = q
        try:
            yield event_payload
            return q.get()
        finally:
            self.approval_queues.pop(action_id, None)

    def run_tool(
        self,
        name: str,
        args: Dict[str, Any],
        dispatch_fn: Callable[[str, Dict[str, Any], str], Dict[str, Any]],
        readonly_for_subagent: bool = False,
        on_reject_feedback: Optional[Callable[[str], None]] = None,
    ) -> Generator[Dict[str, Any], None, Dict[str, Any]]:
        """Enforce safety policy, run tool via `dispatch_fn`, yield events, and return tool result."""
        action_id = self.next_action_id(name)

        needs_approval = False
        if name == "ask_user":
            needs_approval = True
            ev: Dict[str, Any] = {
                "type": "ask_user",
                "action_id": action_id,
                "question": args.get("question", ""),
            }
        elif self.safety_mode == "strict":
            needs_approval = True
            ev = {"type": "tool_approval_required", "action_id": action_id, "name": name, "args": args}
        elif not readonly_for_subagent and self.safety_mode == "safe" and name in MUTATING_TOOLS:
            needs_approval = True
            ev = {"type": "tool_approval_required", "action_id": action_id, "name": name, "args": args}
        else:
            ev = {"type": "tool_executing", "name": name, "args": args}

        if needs_approval:
            resp = yield from self.await_response(ev)
            if not resp.get("approved", True):
                feedback = str(resp.get("feedback", "")).strip()
                msg = f"Action rejected by user: {feedback}" if feedback else "Action rejected by user."
                if feedback and on_reject_feedback:
                    on_reject_feedback(feedback)
                result: Dict[str, Any] = {"ok": False, "error": msg}
                yield {"type": "tool_result", "name": name, "result": result}
                return result
            if name == "ask_user" and "answer" in resp:
                result = {"ok": True, "user_answer": resp["answer"]}
                yield {"type": "tool_result", "name": name, "result": result}
                return result
        else:
            yield ev

        result = dispatch_fn(name, args, action_id)
        yield {"type": "tool_result", "name": name, "result": result}
        return result
