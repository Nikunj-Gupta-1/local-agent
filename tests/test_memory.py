"""
tests/test_memory.py
────────────────────
Unit tests for the Long-Term Memory RAG system.
"""

import unittest
import tempfile
from pathlib import Path
from core.memory.store import MemoryStore
from core.memory.indexer import harvest_session_memory
from core.memory.hook import get_memory_context


class TestMemoryRAG(unittest.TestCase):
    def test_memory_store_lifecycle(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = str(Path(tmpdir) / "test_memory.db")
            store = MemoryStore(db_path=db_path)

            # 1. Add memories
            id1 = store.add_memory(
                content="Project uses pytest for test runs and python 3.11",
                category="architecture",
                project_path="/test/project",
            )
            self.assertTrue(bool(id1))

            id2 = store.add_memory(
                content="Database connection timeout should be set to 60s",
                category="decision",
                project_path="/test/project",
            )
            self.assertTrue(bool(id2))

            # 2. Query memories
            results = store.query_memories("pytest python test", project_path="/test/project")
            self.assertGreaterEqual(len(results), 1)
            self.assertIn("pytest", results[0]["content"])

            # 3. List and Delete
            all_mems = store.list_memories(project_path="/test/project")
            self.assertEqual(len(all_mems), 2)

            deleted = store.delete_memory(id1)
            self.assertTrue(deleted)

            remaining = store.list_memories(project_path="/test/project")
            self.assertEqual(len(remaining), 1)

    def test_harvest_and_hook(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = str(Path(tmpdir) / "test_memory.db")
            store = MemoryStore(db_path=db_path)

            harvest_session_memory(
                memory_store=store,
                project_path="/app",
                session_id="session_123",
                goal="Refactor authentication layer",
                discoveries=["Auth token is stored in HTTP-only cookie with samesite=strict"],
                notes=["Make sure to test CORS header allow-credentials"],
                solution_summary="Auth cookies migrated successfully.",
            )

            ctx, items = get_memory_context(store, "How is auth token stored?", "/app")
            self.assertGreaterEqual(len(items), 1)
            self.assertIn("Relevant Past Memories", ctx)
            self.assertIn("HTTP-only cookie", ctx)

    def test_ollama_offline_circuit_breaker_avoids_repeated_http_calls(self):
        from unittest.mock import patch
        import requests

        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = str(Path(tmpdir) / "offline_memory.db")
            store = MemoryStore(db_path=db_path, auto_seed=False, ollama_retry_cooldown=300.0)
            calls = []

            def fail_post(*args, **kwargs):
                calls.append(args[0])
                raise requests.exceptions.ConnectionError("Ollama offline")

            with patch("core.memory.store.requests.post", side_effect=fail_post):
                store.add_memory("First offline architecture note", project_path="/proj")
                store.add_memory("Second offline architecture note", project_path="/proj")
                res = store.query_memories("offline architecture", project_path="/proj")

            # Must attempt Ollama at most once, then short-circuit to trigram embeddings with zero network calls
            self.assertEqual(len(calls), 1)
            self.assertGreaterEqual(len(res), 1)


if __name__ == "__main__":
    unittest.main()
