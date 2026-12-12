"""
core/providers/base.py
──────────────────────
Abstract Base Provider interface for all LLM backends.
"""

from abc import ABC, abstractmethod
from typing import Generator, Dict, Any, List, Optional
import inspect
import json

class BaseProvider(ABC):
    def __init__(self, config: Dict[str, Any]):
        self.config = config

    @abstractmethod
    def chat_stream(
        self,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]] = None,
        temperature: float = 1.0,
        enable_thinking: bool = False,
        max_tokens: Optional[int] = None,
    ) -> Generator[Dict[str, Any], None, None]:
        """
        Yields chunk dictionaries:
          {"type": "token", "content": str}
          {"type": "thinking", "content": str}
          {"type": "tool_call", "tool_call": dict}
          {"type": "status", "message": str}
          {"type": "done", "content": str, "thinking": str, "tool_calls": list}
        """
        pass

    @abstractmethod
    def list_models(self) -> List[str]:
        """Fetch available models from the provider endpoint."""
        pass

    @abstractmethod
    def test_connection(self) -> Dict[str, Any]:
        """
        Test endpoint reachability and credentials.
        Returns: {"ok": bool, "message": str, "models": list[str]}
        """
        pass

    def estimate_tokens(self, messages: List[Dict[str, Any]]) -> int:
        """Rough token estimate (~3 characters per token)."""
        total_chars = sum(len(json.dumps(m, ensure_ascii=False)) for m in messages)
        return max(1, total_chars // 3)


def call_chat_stream(
    provider: BaseProvider,
    messages: List[Dict[str, Any]],
    tools: Optional[List[Dict[str, Any]]] = None,
    temperature: float = 1.0,
    enable_thinking: bool = False,
    max_tokens: Optional[int] = None,
) -> Generator[Dict[str, Any], None, None]:
    """
    Backward-compatible helper that passes `max_tokens` only when the provider's
    `chat_stream` implementation accepts it (preserves custom/mock subclasses).
    """
    kwargs: Dict[str, Any] = {
        "tools": tools,
        "temperature": temperature,
        "enable_thinking": enable_thinking,
    }
    if max_tokens is not None:
        try:
            sig = inspect.signature(provider.chat_stream)
            if "max_tokens" in sig.parameters or any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
            ):
                kwargs["max_tokens"] = max_tokens
        except Exception:
            pass
    return provider.chat_stream(messages, **kwargs)
