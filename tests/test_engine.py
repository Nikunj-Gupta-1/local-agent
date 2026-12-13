"""
tests/test_engine.py
────────────────────
Unit tests for the AgentEngine, Scratchpad, and Tool execution.
"""

import unittest
import tempfile
from pathlib import Path
from core.engine import AgentEngine
from core.scratchpad import ScratchpadManager


class TestEngine(unittest.TestCase):
    def test_scratchpad(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            out_dir = Path(tmpdir)
            sm = ScratchpadManager(out_dir, [tmpdir])

            sm.load_or_init("Test Goal", [{"id": 1, "title": "Subtask 1", "scope": "Scope 1"}])
            sm.add_discovery("Found config file at ./config.yaml")
            sm.add_note("Remember to run tests")
            sm.add_file(str(out_dir / "test.txt"))

            view = sm.build_agent_view()
            self.assertIn("Test Goal", view)
            self.assertIn("Subtask 1", view)
            self.assertIn("Found config file", view)
            self.assertTrue(sm.path.exists())

    def test_engine_init_and_tool_dispatch(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            config = {
                "provider": "ollama",
                "model": "test-model",
                "workspace_roots": [tmpdir],
                "output_dir": tmpdir,
                "safety_mode": "safe",
            }
            engine = AgentEngine(config)

            # Create a test file
            test_file = Path(tmpdir) / "sample.txt"
            test_file.write_text("Hello World\nLine 2\nLine 3", encoding="utf-8")

            # Test list_dir
            res_list = engine._dispatch_tool("list_dir", {"path": tmpdir}, "action_1")
            self.assertTrue(res_list.get("ok"))
            self.assertTrue(any(e["name"] == "sample.txt" for e in res_list.get("entries", [])))

            # Test stat_file
            res_stat = engine._dispatch_tool("stat_file", {"path": str(test_file)}, "action_2")
            self.assertTrue(res_stat.get("ok"))
            self.assertEqual(res_stat.get("total_lines"), 3)

            # Test read_file_lines
            res_lines = engine._dispatch_tool(
                "read_file_lines",
                {"path": str(test_file), "start_line": 1, "end_line": 2},
                "action_3",
            )
            self.assertTrue(res_lines.get("ok"))
            self.assertIn("Hello World", res_lines.get("content", ""))

    def test_small_context_file_and_scratchpad_caps(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            # Create 75 files to test list_dir truncation under 16k
            for idx in range(75):
                (Path(tmpdir) / f"f_{idx:03d}.txt").write_text("hi", encoding="utf-8")

            # Create a 250-line file to test read_file_lines cap under 16k
            big_file = Path(tmpdir) / "big.txt"
            big_file.write_text("\n".join(f"line {i}" for i in range(1, 251)), encoding="utf-8")

            engine = AgentEngine({
                "provider": "magnitude",
                "context_mode": "low",
                "workspace_roots": [tmpdir],
                "output_dir": tmpdir,
                "memory_db_path": str(Path(tmpdir) / "mem.db"),
                "seed_knowledge_base": False,
            })

            res_list = engine._dispatch_tool("list_dir", {"path": tmpdir}, "a1")
            self.assertTrue(res_list["ok"])
            self.assertTrue(res_list.get("truncated"))
            self.assertEqual(len(res_list["entries"]), 60)

            res_lines = engine._dispatch_tool(
                "read_file_lines",
                {"path": str(big_file), "start_line": 1, "end_line": 250},
                "a2",
            )
            self.assertTrue(res_lines["ok"])
            self.assertTrue(res_lines.get("truncated"))
            self.assertEqual(res_lines["end_line"], 150)

            # Switching context mode to Normal (64k) unlocks 300-line reads & 64k window
            engine.set_context_mode("normal")
            self.assertEqual(engine.provider.context_window, 65536)
            res_lines_normal = engine._dispatch_tool(
                "read_file_lines",
                {"path": str(big_file), "start_line": 1, "end_line": 250},
                "a3",
            )
            self.assertTrue(res_lines_normal["ok"])
            self.assertFalse(res_lines_normal.get("truncated", False))
            self.assertEqual(res_lines_normal["end_line"], 250)

            # Switching to High (128k+) updates provider window to 131072
            engine.set_context_mode("high")
            self.assertEqual(engine.provider.context_window, 131072)

            # Scratchpad view stays bounded even with many discoveries while file keeps all
            sm = ScratchpadManager(Path(tmpdir), [tmpdir])
            for i in range(15):
                sm.add_discovery(f"Discovery #{i}: " + ("detail " * 25))
            view = sm.build_agent_view(max_chars=600)
            self.assertLessEqual(len(view), 620)
            self.assertIn("Discovery #0", sm.path.read_text(encoding="utf-8"))

    def test_direct_loop_triggers_eviction_under_small_context(self):
        import json
        from core.providers.base import BaseProvider

        class _EvictionMockProvider(BaseProvider):
            def __init__(self):
                super().__init__({})
                self.context_window = 3072
                self.turn = 0
                self.seen_max_tokens = []

            def list_models(self):
                return ["mock"]

            def test_connection(self):
                return {"ok": True, "message": "ok", "models": ["mock"]}

            def chat_stream(self, messages, tools=None, temperature=1.0, enable_thinking=False, max_tokens=None):
                self.turn += 1
                self.seen_max_tokens.append(max_tokens)
                if self.turn <= 2:
                    tc = {
                        "id": f"tc_{self.turn}",
                        "type": "function",
                        "function": {"name": "read_file", "arguments": json.dumps({"path": self._target})},
                    }
                    yield {"type": "tool_call", "tool_call": tc}
                    yield {"type": "done", "content": "", "thinking": "", "tool_calls": [tc]}
                    return
                yield {"type": "token", "content": "All done."}
                yield {"type": "done", "content": "All done.", "thinking": "", "tool_calls": []}

        with tempfile.TemporaryDirectory() as tmpdir:
            sample = Path(tmpdir) / "doc.txt"
            sample.write_text("data line\n" * 600, encoding="utf-8")
            eng = AgentEngine({
                "provider": "magnitude",
                "magnitude_context_window": 3072,
                "prompt_classifier": {"mode": "direct_only"},
                "workspace_roots": [tmpdir],
                "output_dir": tmpdir,
                "memory_db_path": str(Path(tmpdir) / "mem.db"),
                "seed_knowledge_base": False,
                "safety_mode": "auto",
            })
            mock_prov = _EvictionMockProvider()
            mock_prov._target = str(sample)
            eng.provider = mock_prov

            events = list(eng.execute_stream("inspect doc.txt"))
            statuses = [e["message"] for e in events if e["type"] == "status"]
            self.assertTrue(any("Compacted" in s for s in statuses), f"Expected eviction status, got: {statuses}")
            self.assertTrue(all(mt is not None and mt <= 3072 for mt in mock_prov.seen_max_tokens))

    def test_direct_loop_guarantees_final_answer_when_tool_limit_reached_and_on_empty_thinking(self):
        import json
        from core.providers.base import BaseProvider

        class _AlwaysToolThenSynthesizeProvider(BaseProvider):
            def __init__(self, target):
                super().__init__({})
                self.context_window = 65536
                self.target = target
                self.calls = 0

            def list_models(self):
                return ["mock"]

            def test_connection(self):
                return {"ok": True, "message": "ok", "models": ["mock"]}

            def chat_stream(self, messages, tools=None, temperature=1.0, enable_thinking=False, max_tokens=None):
                self.calls += 1
                if tools:
                    tc = {
                        "id": f"tc_{self.calls}",
                        "type": "function",
                        "function": {"name": "stat_file", "arguments": json.dumps({"path": self.target})},
                    }
                    yield {"type": "tool_call", "tool_call": tc}
                    yield {"type": "done", "content": "", "thinking": "", "tool_calls": [tc], "finish_reason": "tool_calls"}
                    return
                # Final synthesis call with tools=None
                yield {"type": "token", "content": "Final trip summary from gathered files."}
                yield {"type": "done", "content": "Final trip summary from gathered files.", "thinking": "", "tool_calls": [], "finish_reason": "stop"}

        class _ThinkingCutOffProvider(BaseProvider):
            def __init__(self):
                super().__init__({})
                self.context_window = 65536
                self.calls = 0

            def list_models(self):
                return ["mock"]

            def test_connection(self):
                return {"ok": True, "message": "ok", "models": ["mock"]}

            def chat_stream(self, messages, tools=None, temperature=1.0, enable_thinking=False, max_tokens=None):
                self.calls += 1
                if self.calls == 1:
                    yield {"type": "thinking", "content": "long reasoning cut off..."}
                    yield {"type": "done", "content": "", "thinking": "long reasoning cut off...", "tool_calls": [], "finish_reason": "length"}
                    return
                yield {"type": "token", "content": "Recovered final answer."}
                yield {"type": "done", "content": "Recovered final answer.", "thinking": "", "tool_calls": [], "finish_reason": "stop"}

        with tempfile.TemporaryDirectory() as tmpdir:
            sample = Path(tmpdir) / "trip.txt"
            sample.write_text("Tokyo trip in May", encoding="utf-8")

            # 1. Tool-limit reached -> must run final synthesis turn instead of stopping silently
            eng = AgentEngine({
                "provider": "magnitude",
                "context_mode": "normal",
                "max_turns_direct": 2,
                "prompt_classifier": {"mode": "direct_only"},
                "workspace_roots": [tmpdir],
                "output_dir": tmpdir,
                "memory_db_path": str(Path(tmpdir) / "mem.db"),
                "seed_knowledge_base": False,
                "safety_mode": "auto",
            })
            eng.provider = _AlwaysToolThenSynthesizeProvider(str(sample))
            events = list(eng.execute_stream("summarize trips"))
            tokens = "".join(e["content"] for e in events if e["type"] == "token")
            self.assertIn("Final trip summary", tokens)

            # 2. Thinking hit length limit with empty text -> must recover and emit answer
            eng.provider = _ThinkingCutOffProvider()
            events2 = list(eng.execute_stream("summarize trips"))
            tokens2 = "".join(e["content"] for e in events2 if e["type"] == "token")
            self.assertIn("Recovered final answer.", tokens2)

    def test_multi_turn_conversation_history_persists_and_resets(self):
        from core.providers.base import BaseProvider

        class _HistorySpyProvider(BaseProvider):
            def __init__(self):
                super().__init__({})
                self.context_window = 65536
                self.seen_histories = []

            def list_models(self):
                return ["mock"]

            def test_connection(self):
                return {"ok": True, "message": "ok", "models": ["mock"]}

            def chat_stream(self, messages, tools=None, temperature=1.0, enable_thinking=False, max_tokens=None):
                self.seen_histories.append([dict(m) for m in messages])
                if len(self.seen_histories) == 1:
                    reply = "China directory contains shows_list.txt with top shows: Dynasty Show, Acrobatics, Lantern Fest."
                else:
                    reply = "Top spots from shows_list.txt: 1. Dynasty Show, 2. Acrobatics."
                yield {"type": "token", "content": reply}
                yield {"type": "done", "content": reply, "thinking": "", "tool_calls": [], "finish_reason": "stop"}

        with tempfile.TemporaryDirectory() as tmpdir:
            eng = AgentEngine({
                "provider": "magnitude",
                "context_mode": "normal",
                "prompt_classifier": {"mode": "direct_only"},
                "workspace_roots": [tmpdir],
                "output_dir": tmpdir,
                "memory_db_path": str(Path(tmpdir) / "mem.db"),
                "seed_knowledge_base": False,
                "safety_mode": "auto",
            })
            spy = _HistorySpyProvider()
            eng.provider = spy

            list(eng.execute_stream("give me a full summary of the china directory"))
            list(eng.execute_stream("tell me the top 5 spots from the shows list"))

            # Second turn MUST include first turn's user prompt and assistant summary
            turn2_msgs = spy.seen_histories[1]
            roles = [m["role"] for m in turn2_msgs]
            self.assertEqual(roles, ["system", "user", "assistant", "user"])
            self.assertIn("china directory", turn2_msgs[1]["content"])
            self.assertIn("Dynasty Show", turn2_msgs[2]["content"])
            self.assertIn("top 5 spots", turn2_msgs[3]["content"])

            # Reset clears history cleanly
            eng.reset_session()
            self.assertEqual(eng.conversation_history, [])

    def test_config_max_file_bytes_and_cmd_caps_are_honored(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            big = Path(tmpdir) / "data.txt"
            big.write_text("0123456789" * 200, encoding="utf-8")  # 2000 bytes
            eng = AgentEngine({
                "provider": "ollama",
                "context_mode": "high",
                "max_file_bytes": 500,
                "max_command_output_chars": 40,
                "workspace_roots": [tmpdir],
                "output_dir": tmpdir,
                "memory_db_path": str(Path(tmpdir) / "mem.db"),
                "seed_knowledge_base": False,
            })
            res = eng._dispatch_tool("read_file", {"path": str(big)}, "a1")
            self.assertTrue(res["ok"])
            self.assertTrue(res["truncated"])
            self.assertEqual(res["returned_bytes"], 500)

            cmd_res = eng._dispatch_tool("run_command", {"cmd": "python3 -c \"print('X'*200)\""}, "a2")
            self.assertTrue(cmd_res["ok"])
            self.assertTrue(cmd_res["truncated"])
            self.assertEqual(len(cmd_res["stdout"]), 40)


if __name__ == "__main__":
    unittest.main()
