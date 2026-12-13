"""
core/providers/__init__.py
──────────────────────────
Provider factory and registry.
"""

from typing import Any, Dict

from core.config import normalize_provider_id
from core.providers.base import BaseProvider
from core.providers.gemini_provider import GeminiProvider
from core.providers.ollama_provider import OllamaProvider
from core.providers.openai_compatible_provider import (
    MagnitudeProvider,
    OpenAICompatibleProvider,
)
from core.providers.openrouter_provider import OpenRouterProvider

PROVIDER_REGISTRY = {
    "ollama": OllamaProvider,
    "openrouter": OpenRouterProvider,
    "gemini": GeminiProvider,
    "lmstudio": OpenAICompatibleProvider,
    "openai_compatible": OpenAICompatibleProvider,
    "magnitude": MagnitudeProvider,
}


def get_provider(provider_name: str, config: Dict[str, Any]) -> BaseProvider:
    key = (provider_name or "ollama").strip().lower()
    provider_cls = PROVIDER_REGISTRY.get(key) or PROVIDER_REGISTRY[normalize_provider_id(key)]
    return provider_cls(config)


__all__ = [
    "BaseProvider",
    "GeminiProvider",
    "MagnitudeProvider",
    "OllamaProvider",
    "OpenAICompatibleProvider",
    "OpenRouterProvider",
    "PROVIDER_REGISTRY",
    "get_provider",
]
