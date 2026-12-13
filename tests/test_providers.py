"""
tests/test_providers.py
───────────────────────
Unit tests for AI providers.
"""

import json
import unittest
from unittest.mock import patch
from core.providers import get_provider
from core.providers.ollama_provider import OllamaProvider
from core.providers.gemini_provider import GeminiProvider
from core.providers.openrouter_provider import OpenRouterProvider
from core.providers.openai_compatible_provider import (
    OpenAICompatibleProvider,
    MagnitudeProvider,
    normalize_magnitude_url,
    normalize_openai_base_url,
)


class _FakeStreamResponse:
    def __init__(self, status_code=200, lines=None, json_body=None, text=""):
        self.status_code = status_code
        self._lines = lines or []
        self._json_body = json_body
        self.text = text
        self.reason = "Error"
        self.closed = False

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False

    def close(self):
        self.closed = True

    def json(self):
        if self._json_body is not None:
            return self._json_body
        return json.loads(self.text)

    def iter_lines(self, decode_unicode=True):
        for line in self._lines:
            yield line


class TestProviders(unittest.TestCase):
    def test_url_normalization_for_magnitude_and_openai(self):
        self.assertEqual(normalize_magnitude_url("10.30.90.212"), "http://10.30.90.212:10100/inference/v1")
        self.assertEqual(normalize_magnitude_url("10.30.90.212:10100"), "http://10.30.90.212:10100/inference/v1")
        self.assertEqual(normalize_magnitude_url("http://10.30.90.212:10100/inference/v1/"), "http://10.30.90.212:10100/inference/v1")
        self.assertEqual(normalize_magnitude_url("https://laptop.ts.net/inference/v1"), "https://laptop.ts.net/inference/v1")
        self.assertEqual(normalize_openai_base_url("10.30.90.212:1234"), "http://10.30.90.212:1234/v1")
        self.assertEqual(normalize_openai_base_url("https://openrouter.ai/api/v1/"), "https://openrouter.ai/api/v1")

    def test_provider_factory(self):
        prov = get_provider("ollama", {"ollama_url": "http://127.0.0.1:11434"})
        self.assertIsInstance(prov, OllamaProvider)

        prov_gemini = get_provider("gemini", {"gemini_api_key": "test_key"})
        self.assertIsInstance(prov_gemini, GeminiProvider)

        prov_or = get_provider("openrouter", {
            "openrouter_api_key": "sk-or-test-key",
            "openrouter_model": "anthropic/claude-sonnet-4",
        })
        self.assertIsInstance(prov_or, OpenRouterProvider)
        self.assertEqual(prov_or.url, "https://openrouter.ai/api/v1")
        self.assertEqual(prov_or.api_key, "sk-or-test-key")
        self.assertEqual(prov_or.model, "anthropic/claude-sonnet-4")
        self.assertEqual(prov_or.context_window, 131072)

        prov_lm = get_provider("lmstudio", {"openai_base_url": "http://localhost:1234/v1"})
        self.assertIsInstance(prov_lm, OpenAICompatibleProvider)

        prov_mag = get_provider("magnitude", {
            "magnitude_url": "http://192.168.1.25:10100/inference/v1",
            "magnitude_api_key": "mag-secret-key",
            "magnitude_model": "qwen3-moe",
            "magnitude_context_window": 16384,
        })
        self.assertIsInstance(prov_mag, MagnitudeProvider)
        self.assertEqual(prov_mag.url, "http://192.168.1.25:10100/inference/v1")
        self.assertEqual(prov_mag.api_key, "mag-secret-key")
        self.assertEqual(prov_mag.model, "qwen3-moe")
        self.assertEqual(prov_mag.context_window, 16384)

    def test_magnitude_streaming_null_tool_args_and_no_space_sse(self):
        lines = [
            'data:{"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_1","function":{"name":"read_file","arguments":null}}]}}]}',
            'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"name":null,"arguments":"{\\"path\\": "}}]}}]}',
            'data:{"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"\\"a.py\\"}"}}]}}]}',
            "data:[DONE]",
        ]
        captured = {}

        def fake_post(url, json=None, headers=None, stream=True, timeout=None):
            captured["url"] = url
            captured["payload"] = json
            captured["headers"] = headers
            captured["timeout"] = timeout
            return _FakeStreamResponse(status_code=200, lines=lines)

        prov = MagnitudeProvider({
            "magnitude_url": "http://10.0.0.5:10100/inference/v1/",
            "magnitude_api_key": "net-key-123",
            "magnitude_model": "default",
            "magnitude_context_window": 16384,
            "connect_timeout": 12,
            "read_timeout": 450,
        })
        with patch("core.providers.openai_compatible_provider.requests.post", side_effect=fake_post):
            events = list(prov.chat_stream([{"role": "user", "content": "read a.py"}]))

        self.assertEqual(captured["url"], "http://10.0.0.5:10100/inference/v1/chat/completions")
        self.assertEqual(captured["headers"]["Authorization"], "Bearer net-key-123")
        self.assertEqual(captured["timeout"], (12.0, 450.0))
        self.assertLessEqual(captured["payload"]["max_tokens"], 16384)
        self.assertEqual(events[0]["type"], "status")
        done = [e for e in events if e["type"] == "done"][0]
        self.assertEqual(len(done["tool_calls"]), 1)
        self.assertEqual(done["tool_calls"][0]["function"]["name"], "read_file")
        self.assertEqual(done["tool_calls"][0]["function"]["arguments"], '{"path": "a.py"}')

    def test_magnitude_inline_think_tags_split_across_chunks(self):
        lines = [
            'data: {"choices":[{"delta":{"content":"<thi"}}]}',
            'data: {"choices":[{"delta":{"content":"nk>internal step 1"}}]}',
            'data: {"choices":[{"delta":{"content":"</t"}}]}',
            'data: {"choices":[{"delta":{"content":"hink>DIRECT"}}]}',
            "data: [DONE]",
        ]
        prov = MagnitudeProvider({"magnitude_api_key": "k"})
        with patch("core.providers.openai_compatible_provider.requests.post", return_value=_FakeStreamResponse(200, lines)):
            events = list(prov.chat_stream([{"role": "user", "content": "hi"}]))

        done = [e for e in events if e["type"] == "done"][0]
        self.assertEqual(done["thinking"], "internal step 1")
        self.assertEqual(done["content"], "DIRECT")

    def test_magnitude_400_thinking_kwargs_auto_retry_and_401_error(self):
        calls = []

        def fake_post_retry(url, json=None, headers=None, stream=True, timeout=None):
            calls.append(dict(json))
            if len(calls) == 1:
                return _FakeStreamResponse(status_code=400, json_body={"error": {"message": "Unknown field chat_template_kwargs"}})
            return _FakeStreamResponse(status_code=200, lines=['data: {"choices":[{"delta":{"content":"ok"}}]}', "data: [DONE]"])

        prov = MagnitudeProvider({"magnitude_api_key": "k", "send_thinking_control": True})
        with patch("core.providers.openai_compatible_provider.requests.post", side_effect=fake_post_retry):
            events = list(prov.chat_stream([{"role": "user", "content": "hi"}], enable_thinking=False))

        self.assertEqual(len(calls), 2)
        self.assertIn("chat_template_kwargs", calls[0])
        self.assertNotIn("chat_template_kwargs", calls[1])
        self.assertEqual([e for e in events if e["type"] == "done"][0]["content"], "ok")

        # 401 surfaces clear Network Access Key message
        err_resp = _FakeStreamResponse(status_code=401, json_body={"error": {"message": "Unauthorized key"}})
        with patch("core.providers.openai_compatible_provider.requests.post", return_value=err_resp):
            err_events = list(prov.chat_stream([{"role": "user", "content": "hi"}]))
        err_ev = [e for e in err_events if e["type"] == "error"][0]
        self.assertIn("401", err_ev["error"])
        self.assertIn("Unauthorized key", err_ev["error"])

    def test_magnitude_stream_error_finish_reason_and_unique_fallback_ids(self):
        # Non-retryable mid-stream error object should surface clearly
        err_lines = ['data: {"error": {"message": "Context overflow on remote"}}']
        prov = MagnitudeProvider({"magnitude_api_key": "k", "overload_retry_delay": 0})
        with patch("core.providers.openai_compatible_provider.requests.post", return_value=_FakeStreamResponse(200, err_lines)):
            evs = list(prov.chat_stream([{"role": "user", "content": "hi"}]))
        self.assertTrue(any(e["type"] == "error" and "Context overflow on remote" in e["error"] for e in evs))

        # Retryable Magnitude memory-slot overload error retries and succeeds while closing streams
        responses = [
            _FakeStreamResponse(200, ['data: {"error": {"message": "Service unavailable: the server is overloaded; please retry your request. 73400320 bytes are required but 60764980 are available"}}']),
            _FakeStreamResponse(503, json_body={"error": {"message": "Service unavailable"}}),
            _FakeStreamResponse(200, ['data: {"choices":[{"delta":{"content":"Recovered!"}}]}', "data: [DONE]"]),
        ]
        idx_box = {"i": 0}
        def fake_overload_post(*args, **kwargs):
            resp = responses[idx_box["i"]]
            idx_box["i"] += 1
            return resp

        with patch("core.providers.openai_compatible_provider.requests.post", side_effect=fake_overload_post):
            retry_evs = list(prov.chat_stream([{"role": "user", "content": "retry me"}]))
        self.assertEqual([e for e in retry_evs if e["type"] == "done"][0]["content"], "Recovered!")
        self.assertTrue(all(r.closed for r in responses), "All HTTP streaming responses must be explicitly closed")

        # HTTP 500 residency prefix-cache error retries with prefix-cache bust and succeeds
        prefix_calls = []
        prefix_resps = [
            _FakeStreamResponse(500, json_body={"error": {"message": "internal engine failure: residency: prefix hit is no longer cached."}}),
            _FakeStreamResponse(200, ['data: {"choices":[{"delta":{"content":"Fresh prefill ok"}}]}', "data: [DONE]"]),
        ]
        def fake_prefix_post(url, json=None, headers=None, stream=True, timeout=None):
            prefix_calls.append(json["messages"][0]["content"])
            return prefix_resps[len(prefix_calls) - 1]

        with patch("core.providers.openai_compatible_provider.requests.post", side_effect=fake_prefix_post):
            p_evs = list(prov.chat_stream([{"role": "system", "content": "sys"}, {"role": "user", "content": "follow up"}]))
        self.assertEqual([e for e in p_evs if e["type"] == "done"][0]["content"], "Fresh prefill ok")
        self.assertEqual(len(prefix_calls), 2)
        self.assertNotEqual(prefix_calls[0], prefix_calls[1], "Retry must bust stale prefix cache")

        # Two turns omitting tool_call id must receive distinct fallback IDs and expose finish_reason
        tc_lines = [
            'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"name":"list_dir","arguments":{"path":"."}}}]},"finish_reason":"tool_calls"}]}',
            "data: [DONE]",
        ]
        with patch("core.providers.openai_compatible_provider.requests.post", return_value=_FakeStreamResponse(200, tc_lines)):
            d1 = [e for e in prov.chat_stream([{"role": "user", "content": "1"}]) if e["type"] == "done"][0]
            d2 = [e for e in prov.chat_stream([{"role": "user", "content": "2"}]) if e["type"] == "done"][0]
        self.assertEqual(d1["finish_reason"], "tool_calls")
        self.assertNotEqual(d1["tool_calls"][0]["id"], d2["tool_calls"][0]["id"])

    def test_gemini_conversion(self):
        prov = GeminiProvider({"gemini_api_key": "test"})
        messages = [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi there!"},
            {"role": "tool", "name": "list_dir", "content": '{"ok": true}'},
        ]
        sys_instruction, contents = prov._convert_messages(messages)
        self.assertEqual(sys_instruction, {"parts": [{"text": "You are a helpful assistant."}]})
        self.assertEqual(len(contents), 3)
        self.assertEqual(contents[0]["role"], "user")
        self.assertEqual(contents[1]["role"], "model")
        self.assertEqual(contents[2]["role"], "user")
        self.assertIn("functionResponse", contents[2]["parts"][0])

    def test_openrouter_headers_tools_streaming_and_missing_key(self):
        # Missing API key surfaces clear error immediately without network call
        prov_no_key = OpenRouterProvider({"openrouter_api_key": ""})
        with patch.dict("os.environ", {"OPENROUTER_API_KEY": ""}, clear=False):
            prov_no_key = OpenRouterProvider({"openrouter_api_key": ""})
            test_res = prov_no_key.test_connection()
            self.assertFalse(test_res["ok"])
            self.assertIn("missing", test_res["message"].lower())
            stream_evs = list(prov_no_key.chat_stream([{"role": "user", "content": "hi"}]))
            self.assertEqual(stream_evs[0]["type"], "error")

        captured = {}

        def fake_post(url, json=None, headers=None, stream=True, timeout=None):
            captured["url"] = url
            captured["payload"] = json
            captured["headers"] = headers
            return _FakeStreamResponse(
                200,
                ['data: {"choices":[{"delta":{"content":"hello from openrouter"}}]}', "data: [DONE]"],
            )

        prov = OpenRouterProvider({
            "openrouter_api_key": "sk-or-v1-abc",
            "openrouter_model": "google/gemini-2.5-flash",
        })
        with patch("core.providers.openai_compatible_provider.requests.post", side_effect=fake_post):
            evs = list(
                prov.chat_stream(
                    [{"role": "user", "content": "hi"}],
                    tools=[{"type": "function", "function": {"name": "list_dir"}}],
                )
            )
        self.assertEqual(captured["url"], "https://openrouter.ai/api/v1/chat/completions")
        self.assertEqual(captured["headers"]["Authorization"], "Bearer sk-or-v1-abc")
        self.assertIn("HTTP-Referer", captured["headers"])
        self.assertEqual(captured["headers"]["X-Title"], "Local Agent")
        self.assertIn("tools", captured["payload"])
        done = [e for e in evs if e["type"] == "done"][0]
        self.assertEqual(done["content"], "hello from openrouter")

    def test_token_estimation(self):
        prov = OllamaProvider({})
        messages = [
            {"role": "user", "content": "Short test message with ~40 chars total"}
        ]
        tokens = prov.estimate_tokens(messages)
        self.assertGreater(tokens, 0)


if __name__ == "__main__":
    unittest.main()
