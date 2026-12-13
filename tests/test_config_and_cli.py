"""
tests/test_config_and_cli.py
────────────────────────────
Unit tests for shared configuration helpers (`core/config.py`), shared path
guards (`tools/guards.py`), and the refactored terminal CLI (`cli/app.py`).
"""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from cli.app import _handle_slash_command, parse_args
from core.config import (
    PROVIDER_ORDER,
    apply_context_mode,
    get_effective_limits,
    get_provider_model,
    get_saved_models,
    load_config,
    normalize_provider_id,
    save_config,
    set_provider_model,
    set_provider_url,
    sync_active_model,
)
from core.context import CONTEXT_PROFILES
from core.engine import AgentEngine
from tools.editing import edit_file_lines
from tools.guards import guard_path, is_path_allowed


class TestSharedConfigAndGuards(unittest.TestCase):
    def test_provider_list_has_openrouter_and_no_nvidia(self):
        self.assertIn("openrouter", PROVIDER_ORDER)
        self.assertNotIn("nvidia", PROVIDER_ORDER)
        self.assertEqual(normalize_provider_id("lmstudio"), "openai_compatible")
        self.assertEqual(normalize_provider_id("openrouter"), "openrouter")

    def test_config_roundtrip_and_model_isolation(self):
        with tempfile.TemporaryDirectory() as td:
            cfg_path = Path(td) / "config.yaml"
            cfg = {
                "provider": "magnitude",
                "model": "hf:org/model.gguf",
                "magnitude_model": "hf:org/model.gguf",
                "openrouter_model": "anthropic/claude-sonnet-4",
            }
            save_config(cfg, cfg_path)
            loaded = load_config(cfg_path)

            # Ollama must NOT inherit Magnitude's active model when ollama_model is unset
            self.assertEqual(get_provider_model(loaded, "ollama"), "gemma4-e4b-64k:latest")
            self.assertEqual(get_provider_model(loaded, "openrouter"), "anthropic/claude-sonnet-4")
            self.assertEqual(get_provider_model(loaded, "magnitude"), "hf:org/model.gguf")

            set_provider_model(loaded, "openrouter", "google/gemini-2.5-flash")
            self.assertEqual(loaded["openrouter_model"], "google/gemini-2.5-flash")
            self.assertIn("google/gemini-2.5-flash", get_saved_models(loaded, "openrouter"))

            sync_active_model(loaded, "openrouter")
            self.assertEqual(loaded["provider"], "openrouter")
            self.assertEqual(loaded["model"], "google/gemini-2.5-flash")

            norm_url = set_provider_url(loaded, "magnitude", "10.0.0.42")
            self.assertEqual(norm_url, "http://10.0.0.42:10100/inference/v1")

            profile = apply_context_mode(loaded, "low")
            self.assertEqual(loaded["context_window"], 16384)
            limits = get_effective_limits({"max_file_bytes": 4096}, profile)
            self.assertEqual(limits["max_file_bytes"], 4096)
            # High config cap must never exceed Low 16k profile cap
            limits_clamped = get_effective_limits({"max_file_bytes": 999999}, CONTEXT_PROFILES["low"])
            self.assertEqual(limits_clamped["max_file_bytes"], CONTEXT_PROFILES["low"]["max_file_bytes"])

    def test_shared_guards_protect_editing_and_files(self):
        with tempfile.TemporaryDirectory() as td:
            allowed = Path(td) / "allowed"
            outside = Path(td) / "allowed_other"
            allowed.mkdir()
            outside.mkdir()
            f_in = allowed / "ok.txt"
            f_out = outside / "nope.txt"
            f_in.write_text("line1\nline2\n", encoding="utf-8")
            f_out.write_text("secret\n", encoding="utf-8")

            self.assertTrue(is_path_allowed(str(f_in), [str(allowed)]))
            self.assertFalse(is_path_allowed(str(f_out), [str(allowed)]))
            self.assertEqual(guard_path(str(f_in), [str(allowed)]), f_in.resolve())
            with self.assertRaises(PermissionError):
                edit_file_lines(str(f_out), 1, 1, "hacked", [str(allowed)])

    def test_cli_args_and_slash_commands(self):
        ns = parse_args(["--provider", "openrouter", "--context", "high", "--safety", "auto", "--no-prompt"])
        self.assertEqual(ns.provider, "openrouter")
        self.assertEqual(ns.context, "high")
        self.assertEqual(ns.safety, "auto")
        self.assertTrue(ns.no_prompt)

        with tempfile.TemporaryDirectory() as td:
            cfg = {
                "provider": "openrouter",
                "workspace_roots": [td],
                "output_dir": td,
                "log_dir": td,
                "memory_db_path": str(Path(td) / "m.db"),
                "seed_knowledge_base": False,
            }
            eng = AgentEngine(cfg)
            with patch("cli.app.save_config"):
                self.assertTrue(_handle_slash_command("/mode low", eng, cfg))
                self.assertEqual(eng.get_effective_context_mode(), "low")
                self.assertTrue(_handle_slash_command("/thinking off", eng, cfg))
                self.assertFalse(eng.config["enable_thinking"])
                self.assertTrue(_handle_slash_command("/critic off", eng, cfg))
                self.assertFalse(eng.config["satisfaction_loop"]["enabled"])
                self.assertTrue(_handle_slash_command("/safety strict", eng, cfg))
                self.assertEqual(eng.safety_mode, "strict")
                self.assertFalse(_handle_slash_command("/exit", eng, cfg))


if __name__ == "__main__":
    unittest.main()
