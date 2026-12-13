"""
core/providers/openrouter_provider.py
─────────────────────────────────────
OpenRouter cloud provider built directly on top of OpenAICompatibleProvider.
Reuses unified OpenAI SSE streaming, tool calling, inline <think> parsing,
and automatic 429/503 backoff while adding OpenRouter attribution headers.
"""

from __future__ import annotations

from typing import Any, Dict

from core.config import (
    get_provider_api_key,
    get_provider_model,
    normalize_openai_base_url,
)
from core.providers.openai_compatible_provider import OpenAICompatibleProvider


class OpenRouterProvider(OpenAICompatibleProvider):
    """First-class OpenRouter API provider (https://openrouter.ai/api/v1)."""

    provider_label = "OpenRouter"
    require_api_key = True

    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.url = normalize_openai_base_url(
            config.get("openrouter_url") or "https://openrouter.ai/api/v1",
            default_url="https://openrouter.ai/api/v1",
        )
        self.api_key = get_provider_api_key(config, "openrouter")
        self.model = get_provider_model(config, "openrouter")
        self.context_window = self._resolve_context_window(config, default_ctx=131072)
        self.site_url = str(config.get("openrouter_site_url") or "https://github.com/Nikunj-Gupta-1/local-agent")
        self.app_name = str(config.get("openrouter_app_name") or "Local Agent")

    def _extra_headers(self) -> Dict[str, str]:
        headers: Dict[str, str] = {}
        if self.site_url:
            headers["HTTP-Referer"] = self.site_url
        if self.app_name:
            headers["X-Title"] = self.app_name
        return headers
