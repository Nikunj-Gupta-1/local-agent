"""
tests/test_context.py
─────────────────────
Unit tests for shared 16k context budgeting, token estimation, and safe eviction.
"""

import json
import unittest
from core.context import (
    CONTEXT_PROFILES,
    estimate_request_tokens,
    compute_safe_max_tokens,
    fit_messages_to_budget,
    get_context_profile,
    normalize_context_mode,
)
from core.tools_schema import TOOLS_SCHEMA


class TestContextBudget(unittest.TestCase):
    def test_context_profiles_low_normal_high(self):
        self.assertEqual(normalize_context_mode("Low 16k"), "low")
        self.assertEqual(normalize_context_mode("Normal 64k"), "normal")
        self.assertEqual(normalize_context_mode("High 128k+"), "high")

        low = get_context_profile("low")
        normal = get_context_profile("normal")
        high = get_context_profile("high", context_window=262144)

        self.assertEqual(low["context_window"], 16384)
        self.assertEqual(low["max_file_bytes"], 12000)
        self.assertEqual(low["max_read_lines"], 150)

        self.assertEqual(normal["context_window"], 65536)
        self.assertEqual(normal["max_file_bytes"], 48000)
        self.assertEqual(normal["max_read_lines"], 300)

        self.assertEqual(high["context_window"], 262144)
        self.assertEqual(high["max_read_lines"], 500)

    def test_estimate_request_tokens_includes_tools(self):
        msgs = [{"role": "user", "content": "hello"}]
        without_tools = estimate_request_tokens(msgs, tools=None)
        with_tools = estimate_request_tokens(msgs, tools=TOOLS_SCHEMA)
        self.assertGreater(with_tools, without_tools + 1000)

    def test_compute_safe_max_tokens_never_exceeds_window(self):
        # Plenty of room
        m1 = compute_safe_max_tokens(4000, context_window=16384)
        self.assertEqual(m1, 4096)
        self.assertLessEqual(4000 + m1, 16384)

        # Tight room
        m2 = compute_safe_max_tokens(14500, context_window=16384, requested_max_tokens=4096)
        self.assertLessEqual(14500 + m2, 16384)
        self.assertGreaterEqual(m2, 256)

        # Explicit small request (e.g. classifier)
        m3 = compute_safe_max_tokens(2000, context_window=16384, requested_max_tokens=16)
        self.assertEqual(m3, 64)  # Clamped to safe minimum 64

    def test_fit_messages_evicts_old_tool_outputs_preserving_recent(self):
        big_file = "x" * 18000  # ~6000 tokens each
        msgs = [
            {"role": "system", "content": "You are an assistant."},
            {"role": "user", "content": "Inspect files"},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "c1", "name": "read_file", "content": json.dumps({"ok": True, "path": "/repo/a.py", "content": big_file})},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "c2", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "c2", "name": "read_file", "content": json.dumps({"ok": True, "path": "/repo/b.py", "content": big_file})},
            {"role": "assistant", "content": "Now checking c.py"},
            {"role": "user", "content": "Continue"},
        ]

        pruned, evicted, est = fit_messages_to_budget(msgs, context_window=16384, tools=TOOLS_SCHEMA)
        self.assertGreaterEqual(evicted, 1)
        self.assertLess(est, int(16384 * 0.65))
        # System prompt and latest user message untouched
        self.assertEqual(pruned[0]["content"], "You are an assistant.")
        self.assertEqual(pruned[-1]["content"], "Continue")
        # Evicted tool message preserves path & tool_call_id
        evicted_tool = pruned[3]
        self.assertEqual(evicted_tool["tool_call_id"], "c1")
        payload = json.loads(evicted_tool["content"])
        self.assertTrue(payload.get("evicted"))
        self.assertEqual(payload.get("path"), "/repo/a.py")

    def test_fit_messages_atomic_pruning_never_orphans_tool_messages(self):
        # Create many turns with large assistant text so Pass 3 atomic turn dropping triggers
        msgs = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "Goal"},
        ]
        for i in range(8):
            msgs.append({
                "role": "assistant",
                "content": "thinking text " * 250,
                "tool_calls": [{"id": f"tc_{i}", "type": "function", "function": {"name": "stat_file", "arguments": "{}"}}],
            })
            msgs.append({
                "role": "tool",
                "tool_call_id": f"tc_{i}",
                "name": "stat_file",
                "content": json.dumps({"ok": True, "size_bytes": 100}),
            })

        pruned, evicted, est = fit_messages_to_budget(msgs, context_window=4096, tools=None)
        self.assertGreater(evicted, 0)
        # Verify NO tool message appears without a preceding assistant(tool_calls) or tool message
        for idx, m in enumerate(pruned):
            if m.get("role") == "tool":
                self.assertGreater(idx, 0)
                prev = pruned[idx - 1]
                valid_prev = (prev.get("role") == "assistant" and bool(prev.get("tool_calls"))) or prev.get("role") == "tool"
                self.assertTrue(valid_prev, f"Orphaned tool message at index {idx}")

    def test_fit_messages_truncates_single_oversized_latest_tool(self):
        huge = "A" * 40000
        msgs = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "read huge"},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "c1", "name": "read_file", "content": json.dumps({"ok": True, "path": "/huge.log", "content": huge})},
        ]
        pruned, evicted, est = fit_messages_to_budget(msgs, context_window=8192, tools=None)
        self.assertGreaterEqual(evicted, 1)
        self.assertLessEqual(est, int(8192 * 0.80))
        data = json.loads(pruned[-1]["content"])
        self.assertTrue(data.get("truncated_for_context"))


if __name__ == "__main__":
    unittest.main()
