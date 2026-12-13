"""
core/config.py
──────────────
Single source of truth for loading/saving config.yaml, normalizing endpoint URLs,
mapping providers <-> models/keys, and resolving effective tool/context limits.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import urlparse

import yaml

from core.context import CONTEXT_PROFILES, normalize_context_mode

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config.yaml"

PROVIDER_SPECS: Dict[str, Dict[str, Any]] = {
    "magnitude": {
        "id": "magnitude",
        "display": "Magnitude",
        "model_key": "magnitude_model",
        "default_model": "default",
        "url_key": "magnitude_url",
        "default_url": "http://127.0.0.1:10100/inference/v1",
        "url_label": "Magnitude URL:",
        "api_key_field": "magnitude_api_key",
        "env_api_key": "MAGNITUDE_API_KEY",
        "editable_endpoint": True,
        "connect_label": "⚡ Connect",
        "fallback_models": ["default"],
    },
    "openrouter": {
        "id": "openrouter",
        "display": "OpenRouter",
        "model_key": "openrouter_model",
        "default_model": "openrouter/auto",
        "url_key": "openrouter_url",
        "default_url": "https://openrouter.ai/api/v1",
        "url_label": "OpenRouter URL:",
        "api_key_field": "openrouter_api_key",
        "env_api_key": "OPENROUTER_API_KEY",
        "editable_endpoint": True,
        "connect_label": "↻ Models",
        "fallback_models": [
            "openrouter/auto",
            "anthropic/claude-sonnet-4",
            "openai/gpt-4o-mini",
            "google/gemini-2.5-flash",
            "deepseek/deepseek-chat-v3-0324",
        ],
    },
    "openai_compatible": {
        "id": "openai_compatible",
        "display": "OpenAI-Compatible",
        "model_key": "lm_model",
        "default_model": "local-model",
        "url_key": "openai_base_url",
        "default_url": "http://localhost:1234/v1",
        "url_label": "API Base URL:",
        "api_key_field": "openai_api_key",
        "env_api_key": "OPENAI_API_KEY",
        "editable_endpoint": True,
        "connect_label": "⚡ Connect",
        "fallback_models": ["local-model"],
    },
    "ollama": {
        "id": "ollama",
        "display": "Local Ollama",
        "model_key": "ollama_model",
        "default_model": "gemma4-e4b-64k:latest",
        "url_key": "ollama_url",
        "default_url": "http://127.0.0.1:11434",
        "url_label": "Ollama URL:",
        "api_key_field": "",
        "env_api_key": "",
        "editable_endpoint": True,
        "connect_label": "⚡ Connect",
        "fallback_models": [],
    },
    "gemini": {
        "id": "gemini",
        "display": "Google Gemini",
        "model_key": "gemini_model",
        "default_model": "gemini-2.5-flash",
        "url_key": "",
        "default_url": "Google Gemini Cloud API",
        "url_label": "Endpoint:",
        "api_key_field": "gemini_api_key",
        "env_api_key": "GEMINI_API_KEY",
        "editable_endpoint": False,
        "connect_label": "↻ Models",
        "fallback_models": [
            "gemini-2.5-flash",
            "gemini-2.5-pro",
            "gemini-2.5-flash-lite",
        ],
    },
}

PROVIDER_ORDER: List[str] = [
    "magnitude",
    "openrouter",
    "openai_compatible",
    "ollama",
    "gemini",
]

PROVIDER_DISPLAY_LIST: List[str] = [PROVIDER_SPECS[pid]["display"] for pid in PROVIDER_ORDER]

PROVIDER_ID_TO_DISPLAY: Dict[str, str] = {
    pid: spec["display"] for pid, spec in PROVIDER_SPECS.items()
}
PROVIDER_ID_TO_DISPLAY["lmstudio"] = PROVIDER_SPECS["openai_compatible"]["display"]

PROVIDER_DISPLAY_TO_ID: Dict[str, str] = {
    spec["display"]: pid for pid, spec in PROVIDER_SPECS.items()
}
PROVIDER_DISPLAY_TO_ID["LM Studio"] = "openai_compatible"


def normalize_provider_id(provider: Optional[str]) -> str:
    """Map provider aliases to canonical provider IDs."""
    key = (provider or "ollama").strip().lower()
    if key == "lmstudio":
        return "openai_compatible"
    if key in PROVIDER_SPECS:
        return key
    return "ollama"


def normalize_magnitude_url(
    raw: str,
    default_host: str = "127.0.0.1",
    default_port: int = 10100,
) -> str:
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


def normalize_ollama_url(raw: str, default_url: str = "http://127.0.0.1:11434") -> str:
    val = (raw or "").strip()
    if not val:
        return default_url.rstrip("/")
    if "://" not in val:
        val = f"http://{val}"
    return val.rstrip("/")


def load_config(path: Optional[Path] = None, resolve_paths: bool = False) -> Dict[str, Any]:
    """Load YAML config from disk, returning an empty dict if missing."""
    cfg_path = Path(path) if path else DEFAULT_CONFIG_PATH
    cfg: Dict[str, Any] = {}
    if cfg_path.exists():
        with open(cfg_path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}

    if resolve_paths:
        roots = cfg.get("workspace_roots") or [os.getcwd()]
        cfg["workspace_roots"] = [str(Path(os.path.expanduser(r)).resolve()) for r in roots]
        cfg["output_dir"] = str(Path(os.path.expanduser(cfg.get("output_dir", "./output"))).resolve())
        cfg["log_dir"] = str(Path(os.path.expanduser(cfg.get("log_dir", "./logs/sessions"))).resolve())

    return cfg


def save_config(cfg: Dict[str, Any], path: Optional[Path] = None) -> None:
    """Persist config dictionary cleanly to YAML."""
    cfg_path = Path(path) if path else DEFAULT_CONFIG_PATH
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    with open(cfg_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, default_flow_style=False, sort_keys=False)


def get_provider_model(cfg: Dict[str, Any], provider: str) -> str:
    """Return the configured model ID for `provider` without leaking another provider's model."""
    pid = normalize_provider_id(provider)
    spec = PROVIDER_SPECS[pid]
    model_key = spec["model_key"]
    explicit = (cfg.get(model_key) or "").strip()
    if explicit:
        return explicit

    active_raw = cfg.get("provider")
    if (not active_raw or normalize_provider_id(active_raw) == pid) and cfg.get("model"):
        return str(cfg["model"]).strip()

    return spec["default_model"]


def remember_custom_model(cfg: Dict[str, Any], provider: str, model_name: str, limit: int = 12) -> None:
    """Keep a per-provider MRU list of custom model IDs inside cfg['custom_models']."""
    name = (model_name or "").strip()
    if not name:
        return
    pid = normalize_provider_id(provider)
    saved_map = dict(cfg.get("custom_models") or {})
    lst = [m for m in (saved_map.get(pid) or []) if m != name]
    lst.insert(0, name)
    saved_map[pid] = lst[:limit]
    cfg["custom_models"] = saved_map


def set_provider_model(
    cfg: Dict[str, Any],
    provider: str,
    model_name: str,
    remember: bool = True,
) -> str:
    """Sync both provider-specific model key and top-level `model` in `cfg`."""
    pid = normalize_provider_id(provider)
    spec = PROVIDER_SPECS[pid]
    cleaned = (model_name or "").strip() or spec["default_model"]
    cfg[spec["model_key"]] = cleaned
    if normalize_provider_id(cfg.get("provider", pid)) == pid:
        cfg["model"] = cleaned
    if remember:
        remember_custom_model(cfg, pid, cleaned)
    return cleaned


def sync_active_model(cfg: Dict[str, Any], provider: Optional[str] = None) -> str:
    """Ensure cfg['provider'] and cfg['model'] match the active provider's configured model."""
    pid = normalize_provider_id(provider or cfg.get("provider"))
    cfg["provider"] = pid
    model = get_provider_model(cfg, pid)
    cfg["model"] = model
    return model


def get_saved_models(
    cfg: Dict[str, Any],
    provider: str,
    discovered: Optional[List[str]] = None,
) -> List[str]:
    """Build ordered, deduplicated list of models for a provider (active, custom, discovered, defaults)."""
    pid = normalize_provider_id(provider)
    spec = PROVIDER_SPECS[pid]
    items: List[str] = [get_provider_model(cfg, pid)]
    saved_map = cfg.get("custom_models") or {}
    if isinstance(saved_map, dict):
        items.extend(saved_map.get(pid) or [])
    if discovered:
        items.extend(discovered)
    items.extend(spec.get("fallback_models") or [])
    return list(dict.fromkeys([m for m in items if m]))


def get_provider_url(cfg: Dict[str, Any], provider: str) -> str:
    pid = normalize_provider_id(provider)
    spec = PROVIDER_SPECS[pid]
    url_key = spec["url_key"]
    if not url_key:
        return spec["default_url"]
    return str(cfg.get(url_key) or spec["default_url"])


def set_provider_url(cfg: Dict[str, Any], provider: str, raw_url: str) -> str:
    """Normalize and store the endpoint URL for `provider`."""
    pid = normalize_provider_id(provider)
    spec = PROVIDER_SPECS[pid]
    url_key = spec["url_key"]
    if not url_key:
        return spec["default_url"]

    if pid == "magnitude":
        norm = normalize_magnitude_url(raw_url)
    elif pid == "openrouter":
        norm = normalize_openai_base_url(raw_url, default_url=spec["default_url"])
    elif pid == "openai_compatible":
        norm = normalize_openai_base_url(raw_url, default_url=spec["default_url"])
    elif pid == "ollama":
        norm = normalize_ollama_url(raw_url, default_url=spec["default_url"])
    else:
        norm = (raw_url or spec["default_url"]).strip().rstrip("/")

    cfg[url_key] = norm
    return norm


def get_provider_api_key(cfg: Dict[str, Any], provider: str) -> str:
    pid = normalize_provider_id(provider)
    spec = PROVIDER_SPECS[pid]
    key_field = spec["api_key_field"]
    env_key = spec["env_api_key"]
    val = (cfg.get(key_field) or "").strip() if key_field else ""
    if val:
        return val
    if env_key:
        return (os.environ.get(env_key) or "").strip()
    return ""


def apply_context_mode(cfg: Dict[str, Any], mode: str) -> Dict[str, Any]:
    """Normalize and persist context_mode + matching context_window in `cfg`."""
    norm = normalize_context_mode(mode) or "normal"
    profile = dict(CONTEXT_PROFILES[norm])
    cfg["context_mode"] = norm
    cfg["context_window"] = profile["context_window"]
    return profile


def get_effective_limits(cfg: Dict[str, Any], profile: Dict[str, Any]) -> Dict[str, int]:
    """
    Resolve effective file/command/dir/line limits by combining the active context
    profile with optional top-level upper-bound overrides from config.yaml
    (`max_file_bytes`, `max_command_output_chars`).
    """
    max_file_bytes = int(profile["max_file_bytes"])
    max_cmd_chars = int(profile["max_command_output_chars"])

    cfg_file = cfg.get("max_file_bytes")
    if isinstance(cfg_file, (int, float)) and int(cfg_file) > 0:
        max_file_bytes = min(max_file_bytes, int(cfg_file))

    cfg_cmd = cfg.get("max_command_output_chars")
    if isinstance(cfg_cmd, (int, float)) and int(cfg_cmd) > 0:
        max_cmd_chars = min(max_cmd_chars, int(cfg_cmd))

    return {
        "max_file_bytes": max_file_bytes,
        "max_command_output_chars": max_cmd_chars,
        "max_dir_entries": int(profile["max_dir_entries"]),
        "max_read_lines": int(profile["max_read_lines"]),
    }
