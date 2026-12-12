"""
core/context.py
───────────────
Shared context window budgeting, token estimation, and safe message eviction
for Local Agent. Designed so small-context models (e.g. 16k on remote Magnitude)
never overflow due to accumulated tool outputs or oversized prompts.
"""

import json
from typing import Any, Dict, List, Optional, Tuple

EVICT_PLACEHOLDER = (
    "[Tool output evicted to stay within context window. "
    "Use read_file_lines or re-run the tool if you need this content again.]"
)

CONTEXT_PROFILES: Dict[str, Dict[str, Any]] = {
    "low": {
        "id": "low",
        "label": "Low (16k)",
        "context_window": 16384,
        "max_file_bytes": 12000,
        "max_command_output_chars": 2000,
        "max_read_lines": 150,
        "max_dir_entries": 60,
        "memory_top_k": 2,
        "memory_max_chars": 800,
        "scratchpad_max_chars": 1800,
        "trigger_pct": 0.65,
        "target_pct": 0.48,
        "planner_max_subtasks": 6,
        "planner_discovery_default": False,
        "default_max_output": 2048,
    },
    "normal": {
        "id": "normal",
        "label": "Normal (64k)",
        "context_window": 65536,
        "max_file_bytes": 48000,
        "max_command_output_chars": 4000,
        "max_read_lines": 300,
        "max_dir_entries": 120,
        "memory_top_k": 3,
        "memory_max_chars": 1200,
        "scratchpad_max_chars": 2800,
        "trigger_pct": 0.75,
        "target_pct": 0.55,
        "planner_max_subtasks": 12,
        "planner_discovery_default": True,
        "default_max_output": 4096,
    },
    "high": {
        "id": "high",
        "label": "High (128k+)",
        "context_window": 131072,
        "max_file_bytes": 65536,
        "max_command_output_chars": 6000,
        "max_read_lines": 500,
        "max_dir_entries": 200,
        "memory_top_k": 4,
        "memory_max_chars": 2000,
        "scratchpad_max_chars": 4000,
        "trigger_pct": 0.80,
        "target_pct": 0.60,
        "planner_max_subtasks": 16,
        "planner_discovery_default": True,
        "default_max_output": 8192,
    },
}

_MODE_ALIASES = {
    "low": "low",
    "low 16k": "low",
    "low (16k)": "low",
    "16k": "low",
    "normal": "normal",
    "normal 64k": "normal",
    "normal (64k)": "normal",
    "medium": "normal",
    "64k": "normal",
    "high": "high",
    "high 128k+": "high",
    "high (128k+)": "high",
    "128k": "high",
    "128k+": "high",
    "cloud": "high",
}


def normalize_context_mode(mode: Optional[str]) -> Optional[str]:
    """Normalize user/UI mode string to 'low', 'normal', or 'high' (or None)."""
    if not mode:
        return None
    return _MODE_ALIASES.get(str(mode).strip().lower())


def get_context_profile(
    mode: Optional[str] = None,
    context_window: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Resolve an explicit context mode ('low' / 'normal' / 'high') into concrete
    token/tool/eviction budgets. If `mode` is omitted, infer from `context_window`.
    """
    norm = normalize_context_mode(mode)
    if norm is None:
        cw = int(context_window or 65536)
        if cw <= 24576:
            norm = "low"
        elif cw <= 98304:
            norm = "normal"
        else:
            norm = "high"
        profile = dict(CONTEXT_PROFILES[norm])
        profile["context_window"] = max(1024, cw)
        return profile

    profile = dict(CONTEXT_PROFILES[norm])
    if norm == "high" and context_window and int(context_window) > profile["context_window"]:
        profile["context_window"] = int(context_window)
    return profile


def estimate_request_tokens(
    messages: List[Dict[str, Any]],
    tools: Optional[List[Dict[str, Any]]] = None,
) -> int:
    """
    Conservative token estimate (~3 chars/token for code + JSON framing)
    counting both message history and serialized tool schemas.
    """
    total_chars = 0
    for m in messages:
        total_chars += len(json.dumps(m, ensure_ascii=False)) + 16
    if tools:
        # Chat templates add wrapper tokens around tool definitions (~15% overhead)
        tools_chars = len(json.dumps(tools, ensure_ascii=False))
        total_chars += int(tools_chars * 1.15)
    return max(1, (total_chars + 2) // 3)


def compute_safe_max_tokens(
    estimated_input_tokens: int,
    context_window: int,
    requested_max_tokens: Optional[int] = None,
    min_output: int = 256,
    safety_margin: int = 512,
) -> int:
    """
    Clamp max_tokens so estimated_input_tokens + max_tokens fits inside context_window.
    """
    ctx = max(1024, int(context_window or 16384))
    available = ctx - estimated_input_tokens - safety_margin
    if available < min_output:
        available = max(64, ctx - estimated_input_tokens - 64)

    default_cap = min(8192, max(512, ctx // 4))
    desired = int(requested_max_tokens) if requested_max_tokens is not None else default_cap
    return max(64, min(desired, available))


def _compact_tool_message(msg: Dict[str, Any]) -> Dict[str, Any]:
    """Replace a large tool payload with a compact placeholder preserving metadata."""
    content_str = str(msg.get("content", ""))
    meta: Dict[str, Any] = {"ok": True, "evicted": True, "content": EVICT_PLACEHOLDER}
    try:
        parsed = json.loads(content_str)
        if isinstance(parsed, dict):
            meta["ok"] = parsed.get("ok", True)
            for key in ("path", "cmd", "query", "total_lines", "total_bytes", "exit_code"):
                if key in parsed:
                    meta[key] = parsed[key]
    except Exception:
        pass

    new_msg: Dict[str, Any] = {
        "role": "tool",
        "content": json.dumps(meta, ensure_ascii=False),
    }
    if "tool_call_id" in msg:
        new_msg["tool_call_id"] = msg["tool_call_id"]
    if "name" in msg:
        new_msg["name"] = msg["name"]
    return new_msg


def _truncate_tool_message(msg: Dict[str, Any], max_chars: int) -> Dict[str, Any]:
    """Hard-truncate a single oversized tool message when it alone threatens the window."""
    content_str = str(msg.get("content", ""))
    if len(content_str) <= max_chars:
        return msg

    notice = "\n... [truncated to fit context window — use read_file_lines for specific ranges]"
    truncated_payload: Dict[str, Any] = {
        "ok": True,
        "truncated_for_context": True,
        "content": content_str[: max(200, max_chars - len(notice))] + notice,
    }
    try:
        parsed = json.loads(content_str)
        if isinstance(parsed, dict):
            truncated_payload["ok"] = parsed.get("ok", True)
            for key in ("path", "cmd", "exit_code", "total_lines", "total_bytes"):
                if key in parsed:
                    truncated_payload[key] = parsed[key]
            for text_key in ("content", "stdout", "stderr", "error"):
                if isinstance(parsed.get(text_key), str):
                    raw_val = parsed[text_key]
                    truncated_payload["content"] = raw_val[: max(200, max_chars - len(notice) - 120)] + notice
                    break
    except Exception:
        pass

    new_msg = dict(msg)
    new_msg["content"] = json.dumps(truncated_payload, ensure_ascii=False)
    return new_msg


def _group_atomic_turns(non_system_messages: List[Dict[str, Any]]) -> List[List[Dict[str, Any]]]:
    """
    Group messages into atomic units so an assistant(tool_calls) message is never
    separated from its following role=='tool' response messages.
    """
    groups: List[List[Dict[str, Any]]] = []
    i = 0
    n = len(non_system_messages)
    while i < n:
        msg = non_system_messages[i]
        if msg.get("role") == "assistant" and msg.get("tool_calls"):
            group = [msg]
            i += 1
            while i < n and non_system_messages[i].get("role") == "tool":
                group.append(non_system_messages[i])
                i += 1
            groups.append(group)
        else:
            groups.append([msg])
            i += 1
    return groups


def fit_messages_to_budget(
    messages: List[Dict[str, Any]],
    context_window: int,
    tools: Optional[List[Dict[str, Any]]] = None,
    trigger_pct: float = 0.65,
    target_pct: float = 0.48,
    keep_recent: int = 4,
    min_evict_chars: int = 500,
) -> Tuple[List[Dict[str, Any]], int, int]:
    """
    Ensure `messages` (+ `tools`) fit comfortably within `context_window`.

    Returns:
        (pruned_messages, evicted_count, estimated_tokens)
    """
    ctx = max(1024, int(context_window or 16384))
    msgs = [dict(m) for m in messages]
    current_tokens = estimate_request_tokens(msgs, tools)
    trigger_tokens = int(ctx * trigger_pct)
    target_tokens = int(ctx * target_pct)

    if current_tokens <= trigger_tokens:
        return msgs, 0, current_tokens

    evicted_count = 0

    # Pass 1: Evict older large tool outputs (preserving system prompt + last `keep_recent` messages)
    protected_tail = max(1, min(keep_recent, len(msgs) - 1))
    evict_end = max(1, len(msgs) - protected_tail)
    for i in range(1, evict_end):
        if current_tokens <= target_tokens:
            break
        if msgs[i].get("role") != "tool":
            continue
        if len(str(msgs[i].get("content", ""))) <= min_evict_chars:
            continue
        msgs[i] = _compact_tool_message(msgs[i])
        evicted_count += 1
        current_tokens = estimate_request_tokens(msgs, tools)

    if current_tokens <= trigger_tokens:
        return msgs, evicted_count, current_tokens

    # Pass 2: Still over budget — also evict older tool outputs inside the tail (except the very last message)
    for i in range(evict_end, max(1, len(msgs) - 1)):
        if current_tokens <= target_tokens:
            break
        if msgs[i].get("role") != "tool":
            continue
        if len(str(msgs[i].get("content", ""))) <= min_evict_chars:
            continue
        msgs[i] = _compact_tool_message(msgs[i])
        evicted_count += 1
        current_tokens = estimate_request_tokens(msgs, tools)

    if current_tokens <= trigger_tokens:
        return msgs, evicted_count, current_tokens

    # Pass 3: Drop oldest atomic turns cleanly.
    # If earlier chat turns exist before the current user prompt, drop those oldest
    # chat turns first so the active prompt stays intact.
    has_system = bool(msgs) and msgs[0].get("role") == "system"
    head = [msgs[0]] if has_system else []
    body = msgs[1:] if has_system else msgs
    groups = _group_atomic_turns(body)

    while len(groups) > 2 and current_tokens > target_tokens:
        user_group_indices = [idx for idx, g in enumerate(groups) if g and g[0].get("role") == "user"]
        if len(user_group_indices) > 1:
            # Drop the oldest historical turn before the latest user prompt
            groups.pop(0)
            while groups and groups[0][0].get("role") != "user" and len(groups) > 1:
                groups.pop(0)
        else:
            # Single active user prompt: preserve groups[0] and drop oldest intermediate turn
            groups.pop(1)
        evicted_count += 1
        msgs = head + [m for g in groups for m in g]
        current_tokens = estimate_request_tokens(msgs, tools)

    # Pass 4: Last-resort truncation if the newest single tool result itself pushes past 80% of context
    hard_limit = int(ctx * 0.80)
    if current_tokens > hard_limit and msgs and msgs[-1].get("role") == "tool":
        excess_tokens = current_tokens - int(ctx * 0.65)
        cur_len = len(str(msgs[-1].get("content", "")))
        allowed_chars = max(600, cur_len - (excess_tokens * 3))
        msgs[-1] = _truncate_tool_message(msgs[-1], allowed_chars)
        evicted_count += 1
        current_tokens = estimate_request_tokens(msgs, tools)

    return msgs, evicted_count, current_tokens
