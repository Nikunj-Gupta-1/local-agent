"""
core/providers/openai_compatible_provider.py
───────────────────────────────────────────
Generic OpenAI-compatible provider for Magnitude, LM Studio, vLLM, LocalAI,
Jan, OpenRouter, Groq, Together, and custom self-hosted endpoints.

Includes remote/slow-model safeguards:
  - Dedicated MagnitudeProvider preset (port 10100, /inference/v1, Bearer key)
  - Configurable connect & read timeouts for long prompt prefill / TTFT
  - Safe tool_calls delta merging (handles null arguments/name chunks)
  - Inline <think>...</think> stream separation so reasoning never breaks JSON parsing
  - Context-clamped max_tokens and optional thinking-control fallback on HTTP 400
"""

import json
import time
import uuid
import requests
from urllib.parse import urlparse
from typing import Generator, Dict, Any, List, Optional, Tuple
from core.providers.base import BaseProvider
from core.context import (
    estimate_request_tokens,
    compute_safe_max_tokens,
    get_context_profile,
    normalize_context_mode,
)


def normalize_magnitude_url(raw: str, default_host: str = "127.0.0.1", default_port: int = 10100) -> str:
    """
    Accept a bare IP/hostname ('10.30.90.212'), host:port ('10.30.90.212:10100'),
    or full URL ('http://10.30.90.212:10100/inference/v1') and normalize cleanly.
    """
    val = (raw or "").strip()
    if not val:
        return f"http://{default_host}:{default_port}/inference/v1"
    if "://" not in val:
        val = f"http://{val}"
    parsed = urlparse(val)
    scheme = parsed.scheme or "http"
    host = parsed.hostname or default_host
    port = parsed.port
    path = (parsed.path or "").rstrip("/")

    if not path:
        if port is None:
            port = default_port
        path = "/inference/v1"
    elif path == "/inference":
        path = "/inference/v1"

    netloc = f"{host}:{port}" if port else host
    return f"{scheme}://{netloc}{path}".rstrip("/")


def normalize_openai_base_url(raw: str, default_url: str = "http://localhost:1234/v1") -> str:
    """
    Normalize any standard OpenAI-compatible endpoint URL.
    Accepts bare host:port ('10.30.90.212:1234') or full base URLs
    ('https://openrouter.ai/api/v1', 'http://10.30.90.212:10100/inference/v1').
    """
    val = (raw or "").strip()
    if not val:
        return default_url.rstrip("/")
    if "://" not in val:
        val = f"http://{val}"
    parsed = urlparse(val)
    scheme = parsed.scheme or "http"
    netloc = parsed.netloc
    path = (parsed.path or "").rstrip("/")
    if not path:
        path = "/v1"
    return f"{scheme}://{netloc}{path}".rstrip("/")


class _ThinkTagStreamParser:
    """Incrementally splits inline <think>...</think> tags across arbitrary stream chunks."""

    OPEN_TAG = "<think>"
    CLOSE_TAG = "</think>"

    def __init__(self):
        self.in_think = False
        self.buf = ""

    @staticmethod
    def _partial_suffix_len(text: str, tag: str) -> int:
        max_check = min(len(text), len(tag) - 1)
        for length in range(max_check, 0, -1):
            if text.endswith(tag[:length]):
                return length
        return 0

    def feed(self, text: str) -> List[Tuple[str, str]]:
        if not text:
            return []
        self.buf += text
        out: List[Tuple[str, str]] = []

        while self.buf:
            if not self.in_think:
                idx = self.buf.find(self.OPEN_TAG)
                if idx != -1:
                    if idx > 0:
                        out.append(("token", self.buf[:idx]))
                    self.buf = self.buf[idx + len(self.OPEN_TAG):]
                    self.in_think = True
                    continue
                keep = self._partial_suffix_len(self.buf, self.OPEN_TAG)
                emit_len = len(self.buf) - keep
                if emit_len > 0:
                    out.append(("token", self.buf[:emit_len]))
                    self.buf = self.buf[emit_len:]
                break
            else:
                idx = self.buf.find(self.CLOSE_TAG)
                if idx != -1:
                    if idx > 0:
                        out.append(("thinking", self.buf[:idx]))
                    self.buf = self.buf[idx + len(self.CLOSE_TAG):]
                    self.in_think = False
                    continue
                keep = self._partial_suffix_len(self.buf, self.CLOSE_TAG)
                emit_len = len(self.buf) - keep
                if emit_len > 0:
                    out.append(("thinking", self.buf[:emit_len]))
                    self.buf = self.buf[emit_len:]
                break

        return out

    def flush(self) -> List[Tuple[str, str]]:
        if not self.buf:
            return []
        kind = "thinking" if self.in_think else "token"
        rem = self.buf
        self.buf = ""
        return [(kind, rem)]


class OpenAICompatibleProvider(BaseProvider):
    provider_label = "OpenAI-compatible endpoint"

    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.url = normalize_openai_base_url(config.get("openai_base_url") or "http://localhost:1234/v1")
        self.api_key = config.get("openai_api_key", "")
        self.model = config.get("model") or config.get("lm_model") or "local-model"
        self.context_window = self._resolve_context_window(config, default_ctx=65536)
        self.connect_timeout = float(config.get("connect_timeout", 15))
        self.read_timeout = float(config.get("read_timeout", 600))
        self.send_thinking_control = bool(config.get("send_thinking_control", False))
        self.overload_max_retries = int(config.get("overload_max_retries", 4))
        self.overload_retry_delay = float(config.get("overload_retry_delay", 1.5))

    @staticmethod
    def _is_retryable_overload(message: str) -> bool:
        low = (message or "").lower()
        return any(
            marker in low
            for marker in (
                "overloaded",
                "service unavailable",
                "please retry",
                "bytes are required",
                "try again",
            )
        )

    @staticmethod
    def _is_retryable_prefix_error(message: str) -> bool:
        low = (message or "").lower()
        return any(
            marker in low
            for marker in (
                "prefix hit is no longer cached",
                "no longer cached",
                "residency:",
            )
        )

    @staticmethod
    def _bust_prefix_cache(messages: List[Dict[str, Any]], attempt_num: int) -> List[Dict[str, Any]]:
        """
        Return a shallow copy of messages with harmless leading whitespace added to the
        first message so Magnitude bypasses a stale/evicted prefix-cache slot and runs
        a clean fresh prefill.
        """
        if not messages:
            return messages
        cloned = [dict(m) for m in messages]
        first_content = cloned[0].get("content")
        if isinstance(first_content, str):
            cloned[0]["content"] = (" " * max(1, attempt_num)) + first_content.lstrip(" ")
        return cloned

    @staticmethod
    def _resolve_context_window(config: Dict[str, Any], default_ctx: int = 65536) -> int:
        mode = normalize_context_mode(config.get("context_mode"))
        raw_ctx = config.get("context_window")
        if mode:
            return int(get_context_profile(mode=mode, context_window=raw_ctx)["context_window"])
        return int(raw_ctx or default_ctx)

    def _headers(self) -> Dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    @staticmethod
    def _extract_error_detail(r: requests.Response) -> str:
        try:
            body = r.json()
            if isinstance(body, dict):
                err = body.get("error")
                if isinstance(err, dict):
                    return str(err.get("message") or err)
                if err:
                    return str(err)
                return str(body.get("detail") or body.get("message") or r.text[:250])
        except Exception:
            pass
        return (r.text or "")[:250].strip()

    def test_connection(self) -> Dict[str, Any]:
        try:
            headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
            r = requests.get(f"{self.url}/models", headers=headers, timeout=self.connect_timeout)
            if r.status_code == 200:
                data = r.json()
                models = [m.get("id") for m in data.get("data", []) if isinstance(m, dict) and m.get("id")]
                return {
                    "ok": True,
                    "message": f"Connected to {self.provider_label} ({len(models)} models available)",
                    "models": models or [self.model],
                }
            detail = self._extract_error_detail(r)
            if r.status_code in (401, 403):
                return {
                    "ok": False,
                    "message": f"Authentication failed (HTTP {r.status_code}). Check your API / Network Access Key. {detail}".strip(),
                    "models": [],
                }
            return {
                "ok": False,
                "message": f"{self.provider_label} responded with HTTP {r.status_code}: {detail}".strip(),
                "models": [],
            }
        except requests.exceptions.Timeout:
            return {
                "ok": False,
                "message": f"Timed out connecting to {self.url} after {int(self.connect_timeout)}s. Check IP, port, and firewall.",
                "models": [],
            }
        except requests.exceptions.ConnectionError:
            return {
                "ok": False,
                "message": f"Cannot reach {self.provider_label} at {self.url}. Ensure the server and network access are enabled.",
                "models": [],
            }
        except Exception as e:
            return {"ok": False, "message": f"Connection error: {str(e)}", "models": []}

    def list_models(self) -> List[str]:
        res = self.test_connection()
        return res.get("models", [])

    def chat_stream(
        self,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]] = None,
        temperature: float = 1.0,
        enable_thinking: bool = False,
        max_tokens: Optional[int] = None,
    ) -> Generator[Dict[str, Any], None, None]:
        endpoint = f"{self.url}/chat/completions"
        headers = self._headers()

        est_input = estimate_request_tokens(messages, tools)
        safe_max_tokens = compute_safe_max_tokens(
            estimated_input_tokens=est_input,
            context_window=self.context_window,
            requested_max_tokens=max_tokens,
        )

        payload: Dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": safe_max_tokens,
            "stream": True,
        }
        if tools:
            payload["tools"] = tools

        used_thinking_kwargs = False
        if not enable_thinking and self.send_thinking_control:
            payload["chat_template_kwargs"] = {"enable_thinking": False}
            used_thinking_kwargs = True

        max_attempts = max(1, 1 + self.overload_max_retries)
        retry_delay = max(0.0, self.overload_retry_delay)

        for attempt in range(max_attempts):
            full_content: List[str] = []
            full_thinking: List[str] = []
            accumulated_tool_calls: Dict[int, Dict[str, Any]] = {}
            think_parser = _ThinkTagStreamParser()
            finish_reason: Optional[str] = None
            should_retry = False
            retry_reason = ""

            if attempt == 0:
                yield {
                    "type": "status",
                    "message": f"Waiting for {self.provider_label} ({self.model})...",
                }

            try:
                with requests.post(
                    endpoint,
                    json=payload,
                    headers=headers,
                    stream=True,
                    timeout=(self.connect_timeout, self.read_timeout),
                ) as r:
                    # Auto-retry once without chat_template_kwargs if the backend rejects extra fields
                    if r.status_code == 400 and used_thinking_kwargs:
                        payload.pop("chat_template_kwargs", None)
                        used_thinking_kwargs = False
                        should_retry = True
                        retry_reason = "Retrying without chat_template_kwargs..."
                    elif r.status_code in (429, 503) or (
                        r.status_code == 500
                        and (
                            self._is_retryable_prefix_error(self._extract_error_detail(r))
                            or self._is_retryable_overload(self._extract_error_detail(r))
                        )
                    ):
                        detail = self._extract_error_detail(r)
                        is_prefix_err = self._is_retryable_prefix_error(detail)
                        if attempt < max_attempts - 1:
                            should_retry = True
                            if is_prefix_err:
                                payload["messages"] = self._bust_prefix_cache(messages, attempt + 1)
                                retry_reason = (
                                    f"{self.provider_label} prefix cache evicted (HTTP {r.status_code}) — "
                                    f"retrying fresh prefill in {retry_delay:.1f}s ({attempt + 1}/{max_attempts - 1})..."
                                )
                            else:
                                retry_reason = (
                                    f"{self.provider_label} busy / freeing memory (HTTP {r.status_code}) — "
                                    f"retrying in {retry_delay:.1f}s ({attempt + 1}/{max_attempts - 1})..."
                                )
                        else:
                            tip = (
                                "Tip: This is an internal Magnitude prefix-cache/residency error under tight memory. "
                                "Try lowering context in Magnitude (e.g. 32k) or updating Magnitude on the remote laptop."
                                if is_prefix_err
                                else (
                                    "Tip: Lower 'Max Output Tokens' in Magnitude's model settings (e.g. 4096-8192 instead of 50k) "
                                    "and close other open chats on the remote machine to free request memory."
                                )
                            )
                            yield {
                                "type": "error",
                                "error": f"[{self.provider_label} HTTP {r.status_code}] {detail or r.reason}. {tip}",
                            }
                            return
                    elif r.status_code >= 400:
                        detail = self._extract_error_detail(r)
                        if r.status_code in (401, 403):
                            yield {
                                "type": "error",
                                "error": f"[{self.provider_label} HTTP {r.status_code}] Invalid or missing API / Network Access Key. {detail}".strip(),
                            }
                        elif r.status_code == 404:
                            yield {
                                "type": "error",
                                "error": f"[{self.provider_label} HTTP 404] Endpoint or model '{self.model}' not found at {endpoint}. {detail}".strip(),
                            }
                        else:
                            yield {
                                "type": "error",
                                "error": f"[{self.provider_label} HTTP {r.status_code}] {detail or r.reason}",
                            }
                        return
                    else:
                        for line in r.iter_lines(decode_unicode=True):
                            if not line:
                                continue
                            if isinstance(line, bytes):
                                line = line.decode("utf-8", errors="replace")
                            if not line.startswith("data:"):
                                continue

                            data_str = line[5:].strip()
                            if not data_str or data_str == "[DONE]":
                                if data_str == "[DONE]":
                                    break
                                continue
                            try:
                                chunk = json.loads(data_str)
                            except Exception:
                                continue

                            if isinstance(chunk, dict) and chunk.get("error"):
                                err_obj = chunk["error"]
                                err_msg = err_obj.get("message") if isinstance(err_obj, dict) else str(err_obj)
                                no_output_yet = not full_content and not full_thinking and not accumulated_tool_calls
                                is_prefix_err = self._is_retryable_prefix_error(err_msg)
                                is_overload = self._is_retryable_overload(err_msg)
                                if no_output_yet and (is_prefix_err or is_overload) and attempt < max_attempts - 1:
                                    should_retry = True
                                    if is_prefix_err:
                                        payload["messages"] = self._bust_prefix_cache(messages, attempt + 1)
                                        retry_reason = (
                                            f"{self.provider_label} prefix cache evicted — "
                                            f"retrying fresh prefill in {retry_delay:.1f}s ({attempt + 1}/{max_attempts - 1})..."
                                        )
                                    else:
                                        retry_reason = (
                                            f"{self.provider_label} busy / freeing memory — "
                                            f"retrying in {retry_delay:.1f}s ({attempt + 1}/{max_attempts - 1})..."
                                        )
                                    break
                                hint = (
                                    " Tip: Lower 'Max Output Tokens' in Magnitude (e.g. 4096-8192 instead of 50k) "
                                    "or switch Context Mode to Low 16k to reduce memory reservation."
                                    if (is_overload or is_prefix_err)
                                    else ""
                                )
                                yield {"type": "error", "error": f"[{self.provider_label} stream error] {err_msg}{hint}"}
                                return

                            choices = chunk.get("choices") or []
                            if not choices:
                                continue
                            choice0 = choices[0] or {}
                            if choice0.get("finish_reason"):
                                finish_reason = str(choice0["finish_reason"])
                            delta = choice0.get("delta") or {}

                            reasoning = delta.get("reasoning_content") or delta.get("reasoning") or delta.get("thinking") or ""
                            content = delta.get("content") or ""
                            tc_deltas = delta.get("tool_calls") or []

                            if reasoning:
                                full_thinking.append(reasoning)
                                yield {"type": "thinking", "content": reasoning}

                            if content:
                                for kind, piece in think_parser.feed(content):
                                    if kind == "thinking":
                                        full_thinking.append(piece)
                                        yield {"type": "thinking", "content": piece}
                                    else:
                                        full_content.append(piece)
                                        yield {"type": "token", "content": piece}

                            if tc_deltas:
                                for tcd in tc_deltas:
                                    if not isinstance(tcd, dict):
                                        continue
                                    idx = int(tcd.get("index", 0) or 0)
                                    fn_delta = tcd.get("function") or {}
                                    fn_name = fn_delta.get("name") or ""
                                    raw_args = fn_delta.get("arguments")
                                    if isinstance(raw_args, dict):
                                        fn_args = json.dumps(raw_args, ensure_ascii=False)
                                    else:
                                        fn_args = str(raw_args) if raw_args is not None else ""

                                    if idx not in accumulated_tool_calls:
                                        accumulated_tool_calls[idx] = {
                                            "id": tcd.get("id") or f"call_{uuid.uuid4().hex[:8]}",
                                            "type": "function",
                                            "function": {
                                                "name": fn_name,
                                                "arguments": fn_args,
                                            },
                                        }
                                    else:
                                        if tcd.get("id"):
                                            accumulated_tool_calls[idx]["id"] = tcd["id"]
                                        fn = accumulated_tool_calls[idx]["function"]
                                        if fn_args:
                                            fn["arguments"] += fn_args
                                        if fn_name:
                                            fn["name"] = fn_name

                if should_retry:
                    if retry_reason and "chat_template_kwargs" not in retry_reason:
                        yield {"type": "status", "message": retry_reason}
                        if retry_delay > 0:
                            time.sleep(retry_delay)
                            retry_delay = min(10.0, retry_delay * 2.0)
                    continue

                for kind, piece in think_parser.flush():
                    if kind == "thinking":
                        full_thinking.append(piece)
                        yield {"type": "thinking", "content": piece}
                    else:
                        full_content.append(piece)
                        yield {"type": "token", "content": piece}

                tool_calls_list = [accumulated_tool_calls[k] for k in sorted(accumulated_tool_calls)]
                for tc in tool_calls_list:
                    yield {"type": "tool_call", "tool_call": tc}

                yield {
                    "type": "done",
                    "content": "".join(full_content),
                    "thinking": "".join(full_thinking),
                    "tool_calls": tool_calls_list,
                    "finish_reason": finish_reason,
                }
                return

            except requests.exceptions.Timeout:
                yield {
                    "type": "error",
                    "error": (
                        f"{self.provider_label} timed out (connect={int(self.connect_timeout)}s, "
                        f"read={int(self.read_timeout)}s). The remote model may still be loading or prefilling a large prompt."
                    ),
                }
                return
            except requests.exceptions.ConnectionError as e:
                yield {
                    "type": "error",
                    "error": f"Cannot reach {self.provider_label} at {self.url}: {str(e)}",
                }
                return
            except Exception as e:
                yield {"type": "error", "error": f"{self.provider_label} error: {str(e)}"}
                return


class MagnitudeProvider(OpenAICompatibleProvider):
    """First-class preset for remote or local Magnitude inference servers (/inference/v1)."""

    provider_label = "Magnitude"

    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.url = normalize_magnitude_url(
            config.get("magnitude_url") or "http://127.0.0.1:10100/inference/v1"
        )
        self.api_key = config.get("magnitude_api_key", "")
        self.model = config.get("magnitude_model") or config.get("model") or "default"
        mode = normalize_context_mode(config.get("context_mode"))
        raw_ctx = config.get("magnitude_context_window") or config.get("context_window")
        if mode:
            self.context_window = int(get_context_profile(mode=mode, context_window=raw_ctx)["context_window"])
        else:
            self.context_window = int(raw_ctx or 16384)
