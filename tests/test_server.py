"""
tests/test_server.py
────────────────────
Unit tests for the Flask REST & SSE endpoints.
"""

import unittest
from server.api import app, engine, CFG_PATH
from core.providers.openai_compatible_provider import MagnitudeProvider


class TestServerAPI(unittest.TestCase):
    def setUp(self):
        self.client = app.test_client()

    def test_get_config(self):
        res = self.client.get("/api/config")
        self.assertEqual(res.status_code, 200)
        data = res.get_json()
        self.assertTrue(data["ok"])
        self.assertIn("active_provider", data)

    def test_static_index(self):
        res = self.client.get("/")
        self.assertEqual(res.status_code, 200)
        self.assertIn(b"Local Agent", res.data)
        self.assertIn(b"cfgMagnitudeUrl", res.data)

        res_css = self.client.get("/style.css")
        self.assertEqual(res_css.status_code, 200)
        res_js = self.client.get("/app.js")
        self.assertEqual(res_js.status_code, 200)

    def test_workspace_files(self):
        res = self.client.get("/api/workspace/files")
        self.assertEqual(res.status_code, 200)

    def test_memory_routes(self):
        res = self.client.get("/api/memory")
        self.assertEqual(res.status_code, 200)
        data = res.get_json()
        self.assertTrue(data["ok"])
        self.assertIn("memories", data)

    def test_update_config_reloads_magnitude_provider(self):
        orig_text = CFG_PATH.read_text(encoding="utf-8") if CFG_PATH.exists() else None
        orig_prov = engine.provider_name
        orig_cfg = dict(engine.config)
        orig_ctx_mode = engine.context_mode
        try:
            # Bare IP should normalize cleanly and honor explicit context_mode
            res = self.client.post("/api/config", json={
                "provider": "magnitude",
                "magnitude_url": "10.30.90.212",
                "magnitude_api_key": "test-net-key",
                "magnitude_model": "default",
                "context_mode": "low",
            })
            self.assertEqual(res.status_code, 200)
            body = res.get_json()
            self.assertEqual(body["context_mode"], "low")
            self.assertEqual(body["context_window"], 16384)
            self.assertEqual(engine.provider_name, "magnitude")
            self.assertIsInstance(engine.provider, MagnitudeProvider)
            self.assertEqual(engine.provider.url, "http://10.30.90.212:10100/inference/v1")
            self.assertEqual(engine.provider.api_key, "test-net-key")
            self.assertEqual(engine.provider.context_window, 16384)

            # Live-switch to Normal (64k)
            res2 = self.client.post("/api/config", json={"context_mode": "normal"})
            self.assertEqual(res2.status_code, 200)
            self.assertEqual(res2.get_json()["context_window"], 65536)
            self.assertEqual(engine.provider.context_window, 65536)
        finally:
            if orig_text is not None:
                CFG_PATH.write_text(orig_text, encoding="utf-8")
            engine.context_mode = orig_ctx_mode
            engine.set_provider(orig_prov, orig_cfg)


if __name__ == "__main__":
    unittest.main()
