"""
core/agents/executor_agent.py
─────────────────────────────
Specialized ExecutorAgent responsible for carrying out both DIRECT single-prompt
turns and scoped PlannerAgent subtasks using one unified tool-calling loop,
automatic context compaction, empty-thinking recovery, guaranteed final synthesis,
and grounded evidence tracking.
"""

from __future__ import annotations

import json
from typing import Any, Callable, Dict, Generator, List, Optional

from core.context import compute_safe_max_tokens, fit_messages_to_budget
from core.providers.base import BaseProvider, call_chat_stream
from core.tools_schema import TOOLS_SCHEMA, parse_tool_call


def _summarize_tool_result(name: str, result: Dict[str, Any]) -> str:
    """Extract a compact grounded evidence line so downstream subtasks keep verified facts."""
    ok = result.get("ok", True)
    if not ok:
        return f"{name} -> ERROR: {result.get('error') or result.get('reason') or 'failed'}"
    if name == "list_dir":
        entries = result.get("entries") or []
        names = [e.get("name", "") for e in entries[:15]]
        return f"list_dir({result.get('path', '')}) -> {len(entries)} items: {', '.join(names)}"
    if name == "find_similar_files":
        matches = result.get("matches") or []
        paths = [m.get("path", "") for m in matches[:8]]
        return f"find_similar_files({result.get('query', '')}) -> {', '.join(paths)}"
    if name == "stat_file":
        return f"stat_file({result.get('path', '')}) -> {result.get('size_bytes', 0)}B, {result.get('total_lines', '?')} lines"
    if name in ("read_file", "read_file_lines"):
        content = str(result.get("content", "")).strip().replace("\n", "\\n")
        return f"{name}({result.get('path', '')}) -> {content[:350]}"
    if name == "write_file":
        return f"write_file -> {result.get('path', '')} ({result.get('bytes_written', 0)}B)"
    if name == "edit_file_lines":
        return f"edit_file_lines({result.get('path', '')}) -> lines {result.get('start_line')}-{result.get('end_line')}"
    if name == "run_command":
        code = result.get("exit_code")
        out = (result.get("stdout") or result.get("stderr") or "").strip().replace("\n", " ")
        return f"run_command(`{result.get('cmd', '')}`) -> exit={code} {out[:250]}"
    if name == "ask_user":
        return f"ask_user -> user answered: {result.get('user_answer', '')}"
    if name == "recall_memory":
        return f"recall_memory -> {result.get('count', 0)} matches"
    return f"{name} -> ok=True"


ToolRunnerFn = Callable[[str, Dict[str, Any], Dict[str, Any]], Generator[Dict[str, Any], None, Dict[str, Any]]]


class ExecutorAgent:
    """Tool-using execution specialist shared by both DIRECT and PLAN execution paths."""

    def __init__(self, max_turns_direct: int = 15, max_turns_subtask: int = 15):
        self.max_turns_direct = max_turns_direct
        self.max_turns_subtask = max_turns_subtask

    def _run_tool_loop(
        self,
        provider: BaseProvider,
        history: List[Dict[str, Any]],
        tool_runner: ToolRunnerFn,
        max_turns: int,
        enable_thinking: bool,
        is_interrupted_fn: Callable[[], bool],
        context_window: int,
        trigger_pct: float,
        target_pct: float,
        max_output_tokens: Optional[int],
        *,
        subtask_id: Optional[Any] = None,
        emit_turn_start: bool = False,
        emit_interrupted_event: bool = False,
        context_label: Optional[str] = None,
        empty_nudge_status: str = "requesting direct final answer...",
        empty_nudge_prompt: str = "Please provide your final answer directly now based on the information gathered above.",
        limit_status_prefix: str = "Reached tool-call limit",
        limit_prompt: str = "You have reached the tool-call limit for this turn. Using everything gathered above, write a complete, clear final answer now.",
        on_evidence: Optional[Callable[[str], None]] = None,
    ) -> Generator[Dict[str, Any], None, Dict[str, Any]]:
        """
        Unified multi-turn tool execution loop with context compaction,
        empty-thinking recovery, and guaranteed final synthesis.
        """
        tool_records: List[Dict[str, Any]] = []
        evidence_snippets: List[str] = []
        last_assistant_text = ""
        last_turn_had_tools = False
        empty_recoveries = 0
        ctx_desc = context_label or f"{context_window}-token context"

        for turn in range(max_turns):
            if is_interrupted_fn():
                if emit_interrupted_event:
                    yield {"type": "interrupted", "message": "Execution halted by user."}
                break

            if emit_turn_start:
                yield {"type": "turn_start", "round": turn + 1}

            history, evicted, est_tokens = fit_messages_to_budget(
                history,
                context_window=context_window,
                tools=TOOLS_SCHEMA,
                trigger_pct=trigger_pct,
                target_pct=target_pct,
            )
            if evicted > 0:
                yield {
                    "type": "status",
                    "message": f"Compacted {evicted} older message(s) to stay within {ctx_desc} (~{est_tokens} tokens).",
                }
            safe_max_tokens = compute_safe_max_tokens(
                est_tokens,
                context_window,
                requested_max_tokens=max_output_tokens,
            )

            current_text: List[str] = []
            tool_calls: List[Dict[str, Any]] = []
            finish_reason: Optional[str] = None

            for chunk in call_chat_stream(
                provider,
                history,
                tools=TOOLS_SCHEMA,
                temperature=0.7,
                enable_thinking=enable_thinking,
                max_tokens=safe_max_tokens,
            ):
                if is_interrupted_fn():
                    break
                ctype = chunk.get("type")
                if ctype == "token":
                    current_text.append(chunk.get("content", ""))
                    yield {"type": "token", "content": chunk.get("content", "")}
                elif ctype == "thinking":
                    yield {"type": "thinking", "content": chunk.get("content", "")}
                elif ctype == "tool_call":
                    tool_calls.append(chunk.get("tool_call"))
                elif ctype == "done":
                    finish_reason = chunk.get("finish_reason")
                elif ctype == "error":
                    err_msg = chunk.get("error", "Unknown provider error")
                    yield {"type": "error", "error": err_msg}
                    return {
                        "subtask_id": subtask_id,
                        "last_response": last_assistant_text,
                        "tool_records": tool_records,
                        "evidence_snippets": evidence_snippets,
                        "provider_error": err_msg,
                    }
                elif ctype == "status":
                    yield {"type": "status", "message": chunk.get("message", "")}

            if is_interrupted_fn():
                if emit_interrupted_event:
                    yield {"type": "interrupted", "message": "Execution halted by user."}
                break

            accumulated = "".join(current_text).strip()
            if accumulated:
                last_assistant_text = accumulated

            if tool_calls:
                last_turn_had_tools = True
                history.append({"role": "assistant", "content": accumulated, "tool_calls": tool_calls})
                for tc in tool_calls:
                    if is_interrupted_fn():
                        break
                    name, args = parse_tool_call(tc)
                    result = yield from tool_runner(name, args, tc)

                    ok_flag = bool(result.get("ok", False))
                    if name == "run_command" and ok_flag and result.get("exit_code", 0) != 0:
                        ok_flag = False
                    tool_records.append({
                        "name": name,
                        "ok": ok_flag,
                        "args": args,
                        "error": result.get("error") or result.get("stderr") or result.get("reason") or "",
                    })
                    summary_line = _summarize_tool_result(name, result)
                    evidence_snippets.append(summary_line)
                    if on_evidence:
                        on_evidence(summary_line)

                    history.append({
                        "role": "tool",
                        "tool_call_id": tc.get("id", f"exec_{turn}_{name}"),
                        "name": name,
                        "content": json.dumps(result, ensure_ascii=False),
                    })
            elif not accumulated and empty_recoveries < 1:
                empty_recoveries += 1
                last_turn_had_tools = False
                reason_hint = (
                    "hit max output length while thinking"
                    if finish_reason == "length"
                    else "returned no final text"
                )
                yield {
                    "type": "status",
                    "message": f"Model {reason_hint} — {empty_nudge_status}",
                }
                history.append({"role": "user", "content": empty_nudge_prompt})
                continue
            else:
                last_turn_had_tools = False
                history.append({"role": "assistant", "content": accumulated})
                break

        # Guaranteed final synthesis turn if we exhausted max_turns right after tool calls
        if last_turn_had_tools and not is_interrupted_fn():
            yield {
                "type": "status",
                "message": f"{limit_status_prefix} ({max_turns} turns) — generating final answer...",
            }
            history.append({"role": "user", "content": limit_prompt})
            history, _, est_tokens = fit_messages_to_budget(
                history,
                context_window=context_window,
                tools=None,
                trigger_pct=trigger_pct,
                target_pct=target_pct,
            )
            safe_max_tokens = compute_safe_max_tokens(
                est_tokens,
                context_window,
                requested_max_tokens=max_output_tokens,
            )
            synth_text: List[str] = []
            for chunk in call_chat_stream(
                provider,
                history,
                tools=None,
                temperature=0.5,
                enable_thinking=False,
                max_tokens=safe_max_tokens,
            ):
                if is_interrupted_fn():
                    break
                ctype = chunk.get("type")
                if ctype == "token":
                    synth_text.append(chunk.get("content", ""))
                    yield {"type": "token", "content": chunk.get("content", "")}
                elif ctype == "thinking":
                    yield {"type": "thinking", "content": chunk.get("content", "")}
                elif ctype == "status":
                    yield {"type": "status", "message": chunk.get("message", "")}
                elif ctype == "error":
                    err_msg = chunk.get("error", "Unknown provider error")
                    yield {"type": "error", "error": err_msg}
                    return {
                        "subtask_id": subtask_id,
                        "last_response": last_assistant_text,
                        "tool_records": tool_records,
                        "evidence_snippets": evidence_snippets,
                        "provider_error": err_msg,
                    }
            final_synth = "".join(synth_text).strip()
            if final_synth:
                last_assistant_text = final_synth

        return {
            "subtask_id": subtask_id,
            "last_response": last_assistant_text,
            "tool_records": tool_records,
            "evidence_snippets": evidence_snippets,
            "provider_error": "",
        }

    def execute_direct(
        self,
        provider: BaseProvider,
        system_prompt: str,
        user_prompt: str,
        tool_runner: ToolRunnerFn,
        prior_conversation: List[Dict[str, str]] | None = None,
        enable_thinking: bool = True,
        is_interrupted_fn: Callable[[], bool] = lambda: False,
        context_window: int = 65536,
        context_label: Optional[str] = None,
        trigger_pct: float = 0.75,
        target_pct: float = 0.55,
        max_output_tokens: Optional[int] = None,
        on_evidence: Optional[Callable[[str], None]] = None,
    ) -> Generator[Dict[str, Any], None, Dict[str, Any]]:
        """Execute a direct single-prompt turn (with optional tool calls & synthesis)."""
        history: List[Dict[str, Any]] = [
            {"role": "system", "content": system_prompt},
            *(prior_conversation or []),
            {"role": "user", "content": user_prompt},
        ]
        return (
            yield from self._run_tool_loop(
                provider=provider,
                history=history,
                tool_runner=tool_runner,
                max_turns=self.max_turns_direct,
                enable_thinking=enable_thinking,
                is_interrupted_fn=is_interrupted_fn,
                context_window=context_window,
                trigger_pct=trigger_pct,
                target_pct=target_pct,
                max_output_tokens=max_output_tokens,
                subtask_id=None,
                emit_turn_start=False,
                emit_interrupted_event=True,
                context_label=context_label,
                on_evidence=on_evidence,
            )
        )

    def execute_subtask(
        self,
        provider: BaseProvider,
        system_prompt: str,
        subtask: Dict[str, Any],
        tool_runner: ToolRunnerFn,
        prior_evidence: List[str] | None = None,
        prior_conversation: List[Dict[str, str]] | None = None,
        retry_guidance: str = "",
        enable_thinking: bool = True,
        is_interrupted_fn: Callable[[], bool] = lambda: False,
        context_window: int = 16384,
        trigger_pct: float = 0.65,
        target_pct: float = 0.48,
        max_output_tokens: Optional[int] = None,
        on_evidence: Optional[Callable[[str], None]] = None,
    ) -> Generator[Dict[str, Any], None, Dict[str, Any]]:
        """Execute a single planned subtask across up to max_turns_subtask rounds."""
        task_lines = [
            "Please complete this sub-task assigned by PlannerAgent:",
            f"**[{subtask.get('id')}] {subtask.get('title')}**",
            "",
            str(subtask.get("scope", "")),
        ]
        if prior_evidence:
            task_lines.extend([
                "",
                "Verified Tool Evidence from Previous Sub-Tasks (use these exact facts — do NOT invent missing values):",
                *[f"- {e}" for e in prior_evidence[-8:]],
            ])
        if retry_guidance:
            task_lines.extend([
                "",
                "CriticAgent Feedback from Previous Attempt (MUST address this):",
                retry_guidance,
            ])

        history: List[Dict[str, Any]] = [
            {"role": "system", "content": system_prompt},
            *(prior_conversation or []),
            {"role": "user", "content": "\n".join(task_lines)},
        ]
        return (
            yield from self._run_tool_loop(
                provider=provider,
                history=history,
                tool_runner=tool_runner,
                max_turns=self.max_turns_subtask,
                enable_thinking=enable_thinking,
                is_interrupted_fn=is_interrupted_fn,
                context_window=context_window,
                trigger_pct=trigger_pct,
                target_pct=target_pct,
                max_output_tokens=max_output_tokens,
                subtask_id=subtask.get("id"),
                emit_turn_start=True,
                emit_interrupted_event=False,
                empty_nudge_status="requesting direct subtask summary...",
                empty_nudge_prompt="Please provide your concise summary/result for this sub-task directly now.",
                limit_status_prefix="Reached sub-task tool limit",
                limit_prompt="You have reached the tool-call limit for this sub-task. Summarize what you completed and observed clearly now.",
                on_evidence=on_evidence,
            )
        )
