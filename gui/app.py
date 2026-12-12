"""
gui/app.py
──────────
Native Desktop GUI for Local Agent.
Built with CustomTkinter for modern macOS curves, dark obsidian palette,
quick remote IP/endpoint switching, fully customizable model picker,
explicit Context Mode selector (Low 16k / Normal 64k / High 128k+),
and Antigravity / Codex styling without any browser or web server.
"""

import os
import sys
import json
import yaml
import queue
import threading
from pathlib import Path
from typing import Dict, Any, List, Optional
import tkinter as tk
from tkinter import filedialog, messagebox

import customtkinter as ctk

# Ensure project root is in path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from core.engine import AgentEngine
from core.context import CONTEXT_PROFILES, normalize_context_mode
from core.providers import get_provider
from core.providers.openai_compatible_provider import (
    normalize_magnitude_url,
    normalize_openai_base_url,
)
from tools.files import list_dir

# ── Appearance Configuration ──
ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")

# Design tokens
CLR_BG = "#0A0C0E"
CLR_SURFACE = "#121519"
CLR_SUBBAR = "#0E1116"
CLR_CARD = "#181B20"
CLR_CARD_HOVER = "#20242B"
CLR_INPUT = "#15181E"
CLR_BORDER = "#252932"
CLR_TEXT_MAIN = "#F1F5F9"
CLR_TEXT_MUTED = "#94A3B8"
CLR_CYAN = "#00D2FF"
CLR_BLUE = "#3B82F6"
CLR_PURPLE = "#A855F7"
CLR_GREEN = "#10B981"
CLR_AMBER = "#F59E0B"
CLR_RED = "#EF4444"

FONT_SANS = ("SF Pro Display", 13)
FONT_SANS_SMALL = ("SF Pro Display", 12)
FONT_SANS_BOLD = ("SF Pro Display", 13, "bold")
FONT_TITLE = ("SF Pro Display", 15, "bold")
FONT_MONO = ("JetBrains Mono", 12)
FONT_MONO_SMALL = ("JetBrains Mono", 11)

CONTEXT_SEG_LABELS = ["Low 16k", "Normal 64k", "High 128k+"]
CONTEXT_LABEL_TO_ID = {
    "Low 16k": "low",
    "Normal 64k": "normal",
    "High 128k+": "high",
}
CONTEXT_ID_TO_LABEL = {v: k for k, v in CONTEXT_LABEL_TO_ID.items()}

PROVIDER_DISPLAY_LIST = [
    "Magnitude",
    "OpenAI-Compatible",
    "Local Ollama",
    "Google Gemini",
    "NVIDIA NIM",
]
PROVIDER_DISPLAY_TO_ID = {
    "Magnitude": "magnitude",
    "OpenAI-Compatible": "openai_compatible",
    "LM Studio": "openai_compatible",
    "Local Ollama": "ollama",
    "Google Gemini": "gemini",
    "NVIDIA NIM": "nvidia",
}
PROVIDER_ID_TO_DISPLAY = {
    "magnitude": "Magnitude",
    "openai_compatible": "OpenAI-Compatible",
    "lmstudio": "OpenAI-Compatible",
    "ollama": "Local Ollama",
    "gemini": "Google Gemini",
    "nvidia": "NVIDIA NIM",
}


def load_config() -> Dict[str, Any]:
    cfg_path = PROJECT_ROOT / "config.yaml"
    if cfg_path.exists():
        with open(cfg_path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f) or {}
    return {}


def save_config(cfg: Dict[str, Any]):
    cfg_path = PROJECT_ROOT / "config.yaml"
    with open(cfg_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, default_flow_style=False, sort_keys=False)


class SettingsDialog(ctk.CTkToplevel):
    def __init__(self, parent, engine: AgentEngine, on_save_callback):
        super().__init__(parent)
        self.engine = engine
        self.on_save = on_save_callback
        self.title("AI Sources, Remote Host & Context Settings")
        self.geometry("680x760")
        self.resizable(False, False)
        self.configure(fg_color=CLR_BG)

        # Center on parent
        self.transient(parent)
        self.grab_set()

        self._build_ui()

    def _build_ui(self):
        cfg = load_config()

        # Title
        hdr_top = ctk.CTkFrame(self, fg_color="transparent")
        hdr_top.pack(fill="x", padx=20, pady=(16, 8))
        ctk.CTkLabel(hdr_top, text="AI Sources & Context Configuration", font=FONT_TITLE, text_color=CLR_TEXT_MAIN).pack(side="left")

        # Scrollable container
        container = ctk.CTkScrollableFrame(self, fg_color="transparent")
        container.pack(fill="both", expand=True, padx=20, pady=4)

        # ── 0. Context Mode & Remote Timeouts ──
        ctx_box = ctk.CTkFrame(container, fg_color=CLR_CARD, corner_radius=14, border_width=1, border_color=CLR_BORDER)
        ctx_box.pack(fill="x", pady=8, padx=2)

        ctk.CTkLabel(ctx_box, text="Context Window Mode & Remote Timeouts", font=FONT_SANS_BOLD, text_color=CLR_CYAN).pack(anchor="w", padx=14, pady=(12, 6))

        cur_ctx_id = self.engine.get_effective_context_mode()
        self.ctx_mode_seg = ctk.CTkSegmentedButton(
            ctx_box,
            values=CONTEXT_SEG_LABELS,
            height=30,
            corner_radius=10,
        )
        self.ctx_mode_seg.set(CONTEXT_ID_TO_LABEL.get(cur_ctx_id, "Normal 64k"))
        self.ctx_mode_seg.pack(fill="x", padx=14, pady=(2, 6))

        ctk.CTkLabel(
            ctx_box,
            text="Low 16k: tight file caps + early eviction · Normal 64k: balanced · High 128k+: cloud / large context",
            font=FONT_MONO_SMALL,
            text_color=CLR_TEXT_MUTED,
        ).pack(anchor="w", padx=14, pady=(0, 8))

        timeout_row = ctk.CTkFrame(ctx_box, fg_color="transparent")
        timeout_row.pack(fill="x", padx=14, pady=(2, 12))

        ctk.CTkLabel(timeout_row, text="Connect Timeout (s):", font=FONT_SANS_SMALL, text_color=CLR_TEXT_MUTED).pack(side="left")
        self.connect_timeout_entry = ctk.CTkEntry(timeout_row, width=70, fg_color=CLR_INPUT, border_color=CLR_BORDER)
        self.connect_timeout_entry.pack(side="left", padx=(6, 18))
        self.connect_timeout_entry.insert(0, str(cfg.get("connect_timeout", 15)))

        ctk.CTkLabel(timeout_row, text="Read / Prefill Timeout (s):", font=FONT_SANS_SMALL, text_color=CLR_TEXT_MUTED).pack(side="left")
        self.read_timeout_entry = ctk.CTkEntry(timeout_row, width=80, fg_color=CLR_INPUT, border_color=CLR_BORDER)
        self.read_timeout_entry.pack(side="left", padx=(6, 18))
        self.read_timeout_entry.insert(0, str(cfg.get("read_timeout", 600)))

        self.send_think_ctrl_var = tk.BooleanVar(value=bool(cfg.get("send_thinking_control", False)))
        ctk.CTkSwitch(
            timeout_row,
            text="Send thinking=false flag",
            variable=self.send_think_ctrl_var,
            font=FONT_SANS_SMALL,
        ).pack(side="right")

        # ── 1. Magnitude (Remote / Local) ──
        mag_box = ctk.CTkFrame(container, fg_color=CLR_CARD, corner_radius=14, border_width=1, border_color=CLR_BORDER)
        mag_box.pack(fill="x", pady=8, padx=2)

        hdr_mag = ctk.CTkFrame(mag_box, fg_color="transparent")
        hdr_mag.pack(fill="x", padx=14, pady=(12, 6))
        ctk.CTkLabel(hdr_mag, text="Magnitude (Remote / Local Server)", font=FONT_SANS_BOLD, text_color=CLR_AMBER).pack(side="left")
        ctk.CTkButton(hdr_mag, text="Test & Fetch Models", width=140, height=26, corner_radius=8, fg_color=CLR_SURFACE,
                       hover_color=CLR_CARD_HOVER, command=lambda: self._test_prov("magnitude")).pack(side="right")

        ctk.CTkLabel(mag_box, text="Remote IP or Base URL (e.g. 10.30.90.212 or http://10.30.90.212:10100/inference/v1):", font=FONT_SANS_SMALL, text_color=CLR_TEXT_MUTED).pack(anchor="w", padx=14, pady=(4, 2))
        self.mag_url_entry = ctk.CTkEntry(mag_box, fg_color=CLR_INPUT, border_color=CLR_BORDER)
        self.mag_url_entry.pack(fill="x", padx=14, pady=2)
        self.mag_url_entry.insert(0, cfg.get("magnitude_url", "http://10.30.90.212:10100/inference/v1"))

        ctk.CTkLabel(mag_box, text="Network Access Key (Settings → Network in Magnitude):", font=FONT_SANS_SMALL, text_color=CLR_TEXT_MUTED).pack(anchor="w", padx=14, pady=(6, 2))
        self.mag_key_entry = ctk.CTkEntry(mag_box, show="•", fg_color=CLR_INPUT, border_color=CLR_BORDER)
        self.mag_key_entry.pack(fill="x", padx=14, pady=2)
        self.mag_key_entry.insert(0, cfg.get("magnitude_api_key", ""))

        ctk.CTkLabel(mag_box, text="Default Model (exact model ID or 'default'):", font=FONT_SANS_SMALL, text_color=CLR_TEXT_MUTED).pack(anchor="w", padx=14, pady=(6, 2))
        self.mag_model_entry = ctk.CTkEntry(mag_box, fg_color=CLR_INPUT, border_color=CLR_BORDER)
        self.mag_model_entry.pack(fill="x", padx=14, pady=(2, 8))
        self.mag_model_entry.insert(0, cfg.get("magnitude_model", "default"))

        self.mag_status = ctk.CTkLabel(mag_box, text="", font=FONT_MONO_SMALL, wraplength=590, justify="left")
        self.mag_status.pack(padx=14, pady=(0, 8), anchor="w")

        # ── 2. Custom / Any OpenAI-Compatible API ──
        lm_box = ctk.CTkFrame(container, fg_color=CLR_CARD, corner_radius=14, border_width=1, border_color=CLR_BORDER)
        lm_box.pack(fill="x", pady=8, padx=2)

        hdr4 = ctk.CTkFrame(lm_box, fg_color="transparent")
        hdr4.pack(fill="x", padx=14, pady=(12, 6))
        ctk.CTkLabel(hdr4, text="Custom / OpenAI-Compatible API (LM Studio, vLLM, OpenRouter, Groq...)", font=FONT_SANS_BOLD, text_color=CLR_PURPLE).pack(side="left")
        ctk.CTkButton(hdr4, text="Test & Fetch Models", width=140, height=26, corner_radius=8, fg_color=CLR_SURFACE,
                       hover_color=CLR_CARD_HOVER, command=lambda: self._test_prov("openai_compatible")).pack(side="right")

        ctk.CTkLabel(lm_box, text="Base URL (any standard /v1 endpoint):", font=FONT_SANS_SMALL, text_color=CLR_TEXT_MUTED).pack(anchor="w", padx=14, pady=(4, 2))
        self.lm_url_entry = ctk.CTkEntry(lm_box, fg_color=CLR_INPUT, border_color=CLR_BORDER)
        self.lm_url_entry.pack(fill="x", padx=14, pady=2)
        self.lm_url_entry.insert(0, cfg.get("openai_base_url", "http://localhost:1234/v1"))

        ctk.CTkLabel(lm_box, text="API Key (optional for local servers):", font=FONT_SANS_SMALL, text_color=CLR_TEXT_MUTED).pack(anchor="w", padx=14, pady=(6, 2))
        self.lm_key_entry = ctk.CTkEntry(lm_box, show="•", fg_color=CLR_INPUT, border_color=CLR_BORDER)
        self.lm_key_entry.pack(fill="x", padx=14, pady=2)
        self.lm_key_entry.insert(0, cfg.get("openai_api_key", ""))

        ctk.CTkLabel(lm_box, text="Model ID:", font=FONT_SANS_SMALL, text_color=CLR_TEXT_MUTED).pack(anchor="w", padx=14, pady=(6, 2))
        self.lm_model_entry = ctk.CTkEntry(lm_box, fg_color=CLR_INPUT, border_color=CLR_BORDER)
        self.lm_model_entry.pack(fill="x", padx=14, pady=(2, 8))
        self.lm_model_entry.insert(0, cfg.get("lm_model", "local-model"))

        self.lm_status = ctk.CTkLabel(lm_box, text="", font=FONT_MONO_SMALL, wraplength=590, justify="left")
        self.lm_status.pack(padx=14, pady=(0, 8), anchor="w")

        # ── 3. Google Gemini ──
        gemini_box = ctk.CTkFrame(container, fg_color=CLR_CARD, corner_radius=14, border_width=1, border_color=CLR_BORDER)
        gemini_box.pack(fill="x", pady=8, padx=2)

        hdr1 = ctk.CTkFrame(gemini_box, fg_color="transparent")
        hdr1.pack(fill="x", padx=14, pady=(12, 6))
        ctk.CTkLabel(hdr1, text="Google Gemini API", font=FONT_SANS_BOLD, text_color=CLR_BLUE).pack(side="left")
        ctk.CTkButton(hdr1, text="Test Connection", width=110, height=26, corner_radius=8, fg_color=CLR_SURFACE,
                       hover_color=CLR_CARD_HOVER, command=lambda: self._test_prov("gemini")).pack(side="right")

        ctk.CTkLabel(gemini_box, text="Gemini API Key:", font=FONT_SANS_SMALL, text_color=CLR_TEXT_MUTED).pack(anchor="w", padx=14, pady=(4, 2))
        self.gemini_key_entry = ctk.CTkEntry(gemini_box, show="•", fg_color=CLR_INPUT, border_color=CLR_BORDER)
        self.gemini_key_entry.pack(fill="x", padx=14, pady=2)
        self.gemini_key_entry.insert(0, cfg.get("gemini_api_key", ""))

        ctk.CTkLabel(gemini_box, text="Model:", font=FONT_SANS_SMALL, text_color=CLR_TEXT_MUTED).pack(anchor="w", padx=14, pady=(6, 2))
        self.gemini_model_entry = ctk.CTkEntry(gemini_box, fg_color=CLR_INPUT, border_color=CLR_BORDER)
        self.gemini_model_entry.pack(fill="x", padx=14, pady=(2, 8))
        self.gemini_model_entry.insert(0, cfg.get("gemini_model", "gemini-2.5-flash"))

        self.gemini_status = ctk.CTkLabel(gemini_box, text="", font=FONT_MONO_SMALL, wraplength=590, justify="left")
        self.gemini_status.pack(padx=14, pady=(0, 8), anchor="w")

        # ── 4. NVIDIA NIM ──
        nvidia_box = ctk.CTkFrame(container, fg_color=CLR_CARD, corner_radius=14, border_width=1, border_color=CLR_BORDER)
        nvidia_box.pack(fill="x", pady=8, padx=2)

        hdr2 = ctk.CTkFrame(nvidia_box, fg_color="transparent")
        hdr2.pack(fill="x", padx=14, pady=(12, 6))
        ctk.CTkLabel(hdr2, text="NVIDIA NIM", font=FONT_SANS_BOLD, text_color=CLR_GREEN).pack(side="left")
        ctk.CTkButton(hdr2, text="Test Connection", width=110, height=26, corner_radius=8, fg_color=CLR_SURFACE,
                       hover_color=CLR_CARD_HOVER, command=lambda: self._test_prov("nvidia")).pack(side="right")

        ctk.CTkLabel(nvidia_box, text="NVIDIA API Key:", font=FONT_SANS_SMALL, text_color=CLR_TEXT_MUTED).pack(anchor="w", padx=14, pady=(4, 2))
        self.nvidia_key_entry = ctk.CTkEntry(nvidia_box, show="•", fg_color=CLR_INPUT, border_color=CLR_BORDER)
        self.nvidia_key_entry.pack(fill="x", padx=14, pady=2)
        self.nvidia_key_entry.insert(0, cfg.get("nvidia_api_key", ""))

        ctk.CTkLabel(nvidia_box, text="Model:", font=FONT_SANS_SMALL, text_color=CLR_TEXT_MUTED).pack(anchor="w", padx=14, pady=(6, 2))
        self.nvidia_model_entry = ctk.CTkEntry(nvidia_box, fg_color=CLR_INPUT, border_color=CLR_BORDER)
        self.nvidia_model_entry.pack(fill="x", padx=14, pady=(2, 8))
        self.nvidia_model_entry.insert(0, cfg.get("nvidia_model", "nvidia/nemotron-3-ultra-550b-a55b"))

        self.nvidia_status = ctk.CTkLabel(nvidia_box, text="", font=FONT_MONO_SMALL, wraplength=590, justify="left")
        self.nvidia_status.pack(padx=14, pady=(0, 8), anchor="w")

        # ── 5. Local Ollama ──
        ollama_box = ctk.CTkFrame(container, fg_color=CLR_CARD, corner_radius=14, border_width=1, border_color=CLR_BORDER)
        ollama_box.pack(fill="x", pady=8, padx=2)

        hdr3 = ctk.CTkFrame(ollama_box, fg_color="transparent")
        hdr3.pack(fill="x", padx=14, pady=(12, 6))
        ctk.CTkLabel(hdr3, text="Local Ollama", font=FONT_SANS_BOLD, text_color=CLR_CYAN).pack(side="left")
        ctk.CTkButton(hdr3, text="Test Connection", width=110, height=26, corner_radius=8, fg_color=CLR_SURFACE,
                       hover_color=CLR_CARD_HOVER, command=lambda: self._test_prov("ollama")).pack(side="right")

        ctk.CTkLabel(ollama_box, text="Endpoint URL:", font=FONT_SANS_SMALL, text_color=CLR_TEXT_MUTED).pack(anchor="w", padx=14, pady=(4, 2))
        self.ollama_url_entry = ctk.CTkEntry(ollama_box, fg_color=CLR_INPUT, border_color=CLR_BORDER)
        self.ollama_url_entry.pack(fill="x", padx=14, pady=2)
        self.ollama_url_entry.insert(0, cfg.get("ollama_url", "http://127.0.0.1:11434"))

        ctk.CTkLabel(ollama_box, text="Model:", font=FONT_SANS_SMALL, text_color=CLR_TEXT_MUTED).pack(anchor="w", padx=14, pady=(6, 2))
        self.ollama_model_entry = ctk.CTkEntry(ollama_box, fg_color=CLR_INPUT, border_color=CLR_BORDER)
        self.ollama_model_entry.pack(fill="x", padx=14, pady=(2, 8))
        self.ollama_model_entry.insert(0, cfg.get("ollama_model") or cfg.get("model", "gemma4-e4b-64k:latest"))

        self.ollama_status = ctk.CTkLabel(ollama_box, text="", font=FONT_MONO_SMALL, wraplength=590, justify="left")
        self.ollama_status.pack(padx=14, pady=(0, 8), anchor="w")

        # Save Button
        save_btn = ctk.CTkButton(
            self,
            text="Save Settings",
            font=FONT_SANS_BOLD,
            height=38,
            corner_radius=12,
            fg_color=CLR_BLUE,
            hover_color="#2563eb",
            command=self._save_and_close,
        )
        save_btn.pack(fill="x", padx=20, pady=14)

    def _test_prov(self, provider: str):
        cfg = load_config()
        if provider == "gemini":
            cfg["gemini_api_key"] = self.gemini_key_entry.get().strip()
            cfg["model"] = self.gemini_model_entry.get().strip()
            lbl = self.gemini_status
        elif provider == "nvidia":
            cfg["nvidia_api_key"] = self.nvidia_key_entry.get().strip()
            cfg["model"] = self.nvidia_model_entry.get().strip()
            lbl = self.nvidia_status
        elif provider == "ollama":
            cfg["ollama_url"] = self.ollama_url_entry.get().strip()
            cfg["model"] = self.ollama_model_entry.get().strip()
            lbl = self.ollama_status
        elif provider == "magnitude":
            norm_url = normalize_magnitude_url(self.mag_url_entry.get().strip())
            self.mag_url_entry.delete(0, "end")
            self.mag_url_entry.insert(0, norm_url)
            cfg["magnitude_url"] = norm_url
            cfg["magnitude_api_key"] = self.mag_key_entry.get().strip()
            cfg["magnitude_model"] = self.mag_model_entry.get().strip() or "default"
            lbl = self.mag_status
        else:
            norm_url = normalize_openai_base_url(self.lm_url_entry.get().strip())
            self.lm_url_entry.delete(0, "end")
            self.lm_url_entry.insert(0, norm_url)
            cfg["openai_base_url"] = norm_url
            cfg["openai_api_key"] = self.lm_key_entry.get().strip()
            cfg["model"] = self.lm_model_entry.get().strip() or "local-model"
            lbl = self.lm_status

        try:
            cfg["connect_timeout"] = float(self.connect_timeout_entry.get().strip() or 15)
        except ValueError:
            pass

        lbl.configure(text="Connecting...", text_color=CLR_CYAN)

        def run():
            try:
                p = get_provider(provider, cfg)
                res = p.test_connection()
                if res.get("ok"):
                    models = res.get("models") or []
                    preview = f" — Models: {', '.join(models[:4])}{'...' if len(models) > 4 else ''}" if models else ""
                    self.after(0, lambda: lbl.configure(text=f"✓ {res.get('message')}{preview}", text_color=CLR_GREEN))
                else:
                    self.after(0, lambda: lbl.configure(text=f"✗ {res.get('message')}", text_color=CLR_RED))
            except Exception as e:
                self.after(0, lambda: lbl.configure(text=f"✗ Error: {e}", text_color=CLR_RED))

        threading.Thread(target=run, daemon=True).start()

    def _save_and_close(self):
        cfg = load_config()
        ctx_mode = CONTEXT_LABEL_TO_ID.get(self.ctx_mode_seg.get(), "normal")
        cfg["context_mode"] = ctx_mode
        cfg["context_window"] = CONTEXT_PROFILES[ctx_mode]["context_window"]
        try:
            cfg["connect_timeout"] = max(2, int(float(self.connect_timeout_entry.get().strip() or 15)))
        except ValueError:
            cfg["connect_timeout"] = 15
        try:
            cfg["read_timeout"] = max(30, int(float(self.read_timeout_entry.get().strip() or 600)))
        except ValueError:
            cfg["read_timeout"] = 600
        cfg["send_thinking_control"] = bool(self.send_think_ctrl_var.get())

        cfg["gemini_api_key"] = self.gemini_key_entry.get().strip()
        cfg["gemini_model"] = self.gemini_model_entry.get().strip()
        cfg["nvidia_api_key"] = self.nvidia_key_entry.get().strip()
        cfg["nvidia_model"] = self.nvidia_model_entry.get().strip()
        cfg["ollama_url"] = self.ollama_url_entry.get().strip()
        ollama_m = self.ollama_model_entry.get().strip()
        if ollama_m:
            cfg["ollama_model"] = ollama_m
        cfg["magnitude_url"] = normalize_magnitude_url(self.mag_url_entry.get().strip())
        cfg["magnitude_api_key"] = self.mag_key_entry.get().strip()
        cfg["magnitude_model"] = self.mag_model_entry.get().strip() or "default"
        cfg["openai_base_url"] = normalize_openai_base_url(self.lm_url_entry.get().strip())
        cfg["openai_api_key"] = self.lm_key_entry.get().strip()
        cfg["lm_model"] = self.lm_model_entry.get().strip() or "local-model"

        active_prov = self.engine.provider_name or cfg.get("provider", "ollama")
        cfg["provider"] = active_prov
        if active_prov == "ollama" and ollama_m:
            cfg["model"] = ollama_m
        elif active_prov == "gemini" and cfg["gemini_model"]:
            cfg["model"] = cfg["gemini_model"]
        elif active_prov == "nvidia" and cfg["nvidia_model"]:
            cfg["model"] = cfg["nvidia_model"]
        elif active_prov == "magnitude":
            cfg["model"] = cfg["magnitude_model"]
        elif active_prov in ("lmstudio", "openai_compatible") and cfg["lm_model"]:
            cfg["model"] = cfg["lm_model"]

        save_config(cfg)

        self.on_save()
        self.destroy()


class MemoryDialog(ctk.CTkToplevel):
    def __init__(self, parent, engine: AgentEngine):
        super().__init__(parent)
        self.engine = engine
        self.title("Long-Term Project Memory (RAG)")
        self.geometry("620x550")
        self.configure(fg_color=CLR_BG)
        self.transient(parent)
        self.grab_set()

        self._build_ui()
        self._load_memories()

    def _build_ui(self):
        hdr = ctk.CTkFrame(self, fg_color="transparent")
        hdr.pack(fill="x", padx=16, pady=(16, 8))
        ctk.CTkLabel(hdr, text="Indexed Long-Term Memories", font=FONT_TITLE, text_color=CLR_PURPLE).pack(side="left")

        ctk.CTkButton(
            hdr,
            text="Clear Memories",
            width=110,
            height=26,
            corner_radius=8,
            fg_color="#371b1d",
            hover_color="#542327",
            text_color=CLR_RED,
            command=self._clear_all,
        ).pack(side="right")

        self.list_frame = ctk.CTkScrollableFrame(self, fg_color="transparent")
        self.list_frame.pack(fill="both", expand=True, padx=16, pady=8)

    def _load_memories(self):
        for widget in self.list_frame.winfo_children():
            widget.destroy()

        root = self.engine.workspace_roots[0] if self.engine.workspace_roots else None
        memories = self.engine.memory_store.list_memories(project_path=root)

        if not memories:
            ctk.CTkLabel(
                self.list_frame,
                text="No memories indexed yet.\n\nMemories are automatically recorded when the agent discovers\narchitecture patterns, solves bugs, or reaches task goals!",
                font=FONT_SANS,
                text_color=CLR_TEXT_MUTED,
                justify="center",
            ).pack(pady=40)
            return

        for m in memories:
            card = ctk.CTkFrame(self.list_frame, fg_color=CLR_CARD, corner_radius=10, border_width=1, border_color=CLR_BORDER)
            card.pack(fill="x", pady=4, padx=2)

            chdr = ctk.CTkFrame(card, fg_color="transparent")
            chdr.pack(fill="x", padx=10, pady=(8, 2))

            cat = m.get("category", "info").upper()
            ctk.CTkLabel(chdr, text=cat, font=FONT_MONO_SMALL, text_color=CLR_PURPLE).pack(side="left")

            mem_id = m.get("id")
            ctk.CTkButton(
                chdr,
                text="Delete",
                width=50,
                height=20,
                corner_radius=6,
                fg_color="transparent",
                hover_color=CLR_CARD_HOVER,
                text_color=CLR_RED,
                command=lambda mid=mem_id: self._delete_mem(mid),
            ).pack(side="right")

            txt = ctk.CTkLabel(card, text=m.get("content", ""), font=FONT_SANS, text_color=CLR_TEXT_MAIN, wraplength=520, justify="left")
            txt.pack(padx=10, pady=(2, 8), anchor="w")

    def _delete_mem(self, mem_id: str):
        self.engine.memory_store.delete_memory(mem_id)
        self._load_memories()

    def _clear_all(self):
        if messagebox.askyesno("Confirm Clear", "Clear all long-term memories for this workspace?"):
            root = self.engine.workspace_roots[0] if self.engine.workspace_roots else None
            self.engine.memory_store.clear_memories(project_path=root)
            self._load_memories()


class LocalAgentApp(ctk.CTk):
    def __init__(self):
        super().__init__()

        self.title("Local Agent · Remote Magnitude & Multi-Model Edition")
        self.geometry("1280x850")
        self.minsize(1040, 680)
        self.configure(fg_color=CLR_BG)

        self.config = load_config()
        self.engine = AgentEngine(self.config)
        self.is_executing = False
        self._discovered_models: Dict[str, List[str]] = {}

        self._build_header()
        self._build_control_bar()
        self._build_body()
        self._build_footer()
        self._update_file_list()
        self._sync_endpoint_bar()
        self._update_footer_status("Idle")

    def _build_header(self):
        self.header = ctk.CTkFrame(self, height=52, fg_color=CLR_SURFACE, corner_radius=0)
        self.header.pack(fill="x", side="top")

        # ── Left: Project Folder Pill ──
        root_path = self.engine.workspace_roots[0] if self.engine.workspace_roots else "project"
        folder_name = Path(root_path).name or "workspace"

        self.folder_btn = ctk.CTkButton(
            self.header,
            text=f"📁 {folder_name}",
            font=FONT_SANS_BOLD,
            height=30,
            corner_radius=15,
            fg_color=CLR_CARD,
            hover_color=CLR_CARD_HOVER,
            command=self._choose_workspace_folder,
        )
        self.folder_btn.pack(side="left", padx=(14, 8), pady=10)

        # ── Center: Provider & Customizable Model Selector ──
        cur_prov = self.config.get("provider", "ollama")

        self.prov_select = ctk.CTkOptionMenu(
            self.header,
            values=PROVIDER_DISPLAY_LIST,
            font=FONT_SANS_BOLD,
            height=30,
            width=155,
            corner_radius=10,
            fg_color=CLR_CARD,
            button_color=CLR_CARD_HOVER,
            command=self._on_provider_change,
        )
        self.prov_select.set(PROVIDER_ID_TO_DISPLAY.get(cur_prov, "Local Ollama"))
        self.prov_select.pack(side="left", padx=4)

        initial_models = self._saved_models_for(cur_prov)
        self.model_select = ctk.CTkComboBox(
            self.header,
            values=initial_models,
            font=FONT_SANS,
            height=30,
            width=250,
            corner_radius=10,
            fg_color=CLR_INPUT,
            border_color=CLR_BORDER,
            command=self._on_model_change,
        )
        self.model_select.set(initial_models[0])
        self.model_select.pack(side="left", padx=(4, 2))

        self.refresh_models_btn = ctk.CTkButton(
            self.header,
            text="↻",
            font=FONT_SANS_BOLD,
            width=30,
            height=30,
            corner_radius=10,
            fg_color=CLR_CARD,
            hover_color=CLR_CARD_HOVER,
            command=self._connect_and_fetch_models,
        )
        self.refresh_models_btn.pack(side="left", padx=(2, 8))

        # ── Right: Safety, Memory, Plan, Settings ──
        self.settings_btn = ctk.CTkButton(
            self.header,
            text="⚙ Settings",
            width=85,
            height=30,
            corner_radius=10,
            fg_color=CLR_CARD,
            hover_color=CLR_CARD_HOVER,
            command=self._open_settings,
        )
        self.settings_btn.pack(side="right", padx=(4, 14))

        self.plan_btn = ctk.CTkButton(
            self.header,
            text="📋 Plan",
            width=70,
            height=30,
            corner_radius=10,
            fg_color=CLR_CARD,
            hover_color=CLR_CARD_HOVER,
            command=self._toggle_scratchpad,
        )
        self.plan_btn.pack(side="right", padx=4)

        self.memory_btn = ctk.CTkButton(
            self.header,
            text="🧠 Memory",
            width=85,
            height=30,
            corner_radius=10,
            fg_color=CLR_CARD,
            hover_color=CLR_CARD_HOVER,
            command=self._open_memory,
        )
        self.memory_btn.pack(side="right", padx=4)

        # Safety mode segmented button
        self.safety_seg = ctk.CTkSegmentedButton(
            self.header,
            values=["Safe", "Auto", "Strict"],
            height=28,
            corner_radius=14,
            command=self._on_safety_mode_change,
        )
        self.safety_seg.set(self.config.get("safety_mode", "safe").capitalize())
        self.safety_seg.pack(side="right", padx=8)

    def _build_control_bar(self):
        """Compact bar for Context Mode (Low 16k / Normal 64k / High 128k+), remote IP/URL, and speed toggles."""
        self.control_bar = ctk.CTkFrame(
            self,
            height=44,
            fg_color=CLR_SUBBAR,
            corner_radius=0,
            border_width=1,
            border_color=CLR_BORDER,
        )
        self.control_bar.pack(fill="x", side="top")

        # Left: Context Mode selector
        ctk.CTkLabel(
            self.control_bar,
            text="Context:",
            font=FONT_SANS_SMALL,
            text_color=CLR_TEXT_MUTED,
        ).pack(side="left", padx=(14, 6), pady=7)

        cur_ctx_id = self.engine.get_effective_context_mode()
        self.context_seg = ctk.CTkSegmentedButton(
            self.control_bar,
            values=CONTEXT_SEG_LABELS,
            height=26,
            corner_radius=10,
            font=FONT_SANS_SMALL,
            command=self._on_context_mode_change,
        )
        self.context_seg.set(CONTEXT_ID_TO_LABEL.get(cur_ctx_id, "Normal 64k"))
        self.context_seg.pack(side="left", padx=(0, 14), pady=7)

        # Center: Editable Remote IP / Endpoint URL input + Connect button
        self.endpoint_label = ctk.CTkLabel(
            self.control_bar,
            text="Host / URL:",
            font=FONT_SANS_SMALL,
            text_color=CLR_TEXT_MUTED,
        )
        self.endpoint_label.pack(side="left", padx=(0, 6))

        self.endpoint_entry = ctk.CTkEntry(
            self.control_bar,
            width=310,
            height=28,
            font=FONT_MONO_SMALL,
            fg_color=CLR_INPUT,
            border_color=CLR_BORDER,
            placeholder_text="10.30.90.212 or http://host:port/v1",
        )
        self.endpoint_entry.pack(side="left", padx=(0, 6), pady=7)
        self.endpoint_entry.bind("<Return>", lambda _e: self._connect_and_fetch_models())

        self.connect_btn = ctk.CTkButton(
            self.control_bar,
            text="⚡ Connect",
            font=FONT_SANS_SMALL,
            width=84,
            height=28,
            corner_radius=8,
            fg_color=CLR_CARD,
            hover_color=CLR_CARD_HOVER,
            command=self._connect_and_fetch_models,
        )
        self.connect_btn.pack(side="left", padx=(0, 8), pady=7)

        self.conn_badge = ctk.CTkLabel(
            self.control_bar,
            text="",
            font=FONT_MONO_SMALL,
            text_color=CLR_TEXT_MUTED,
        )
        self.conn_badge.pack(side="left", padx=(0, 10))

        # Right: Quick Thinking & Critic toggles (handy for slow 10 tok/s vs fast 20+ tok/s models)
        self.critic_var = tk.BooleanVar(
            value=bool(self.config.get("satisfaction_loop", {}).get("enabled", True))
        )
        self.critic_switch = ctk.CTkSwitch(
            self.control_bar,
            text="Critic",
            variable=self.critic_var,
            width=72,
            switch_width=32,
            switch_height=16,
            font=FONT_SANS_SMALL,
            command=self._on_quick_toggles_change,
        )
        self.critic_switch.pack(side="right", padx=(6, 14), pady=7)

        self.thinking_var = tk.BooleanVar(
            value=bool(self.config.get("enable_thinking", True))
        )
        self.thinking_switch = ctk.CTkSwitch(
            self.control_bar,
            text="Thinking",
            variable=self.thinking_var,
            width=86,
            switch_width=32,
            switch_height=16,
            font=FONT_SANS_SMALL,
            command=self._on_quick_toggles_change,
        )
        self.thinking_switch.pack(side="right", padx=6, pady=7)

    def _build_body(self):
        self.body = ctk.CTkFrame(self, fg_color="transparent")
        self.body.pack(fill="both", expand=True)

        # ── Left Sidebar ──
        self.sidebar = ctk.CTkFrame(self.body, width=240, fg_color=CLR_SURFACE, corner_radius=12)
        self.sidebar.pack(side="left", fill="y", padx=(12, 6), pady=10)
        self.sidebar.pack_propagate(False)

        new_chat_btn = ctk.CTkButton(
            self.sidebar,
            text="+ New Session",
            font=FONT_SANS_BOLD,
            height=32,
            corner_radius=10,
            fg_color=CLR_CARD,
            hover_color=CLR_CARD_HOVER,
            command=self._reset_session,
        )
        new_chat_btn.pack(fill="x", padx=10, pady=(12, 8))

        files_hdr = ctk.CTkFrame(self.sidebar, fg_color="transparent")
        files_hdr.pack(fill="x", padx=12, pady=(8, 4))
        ctk.CTkLabel(files_hdr, text="WORKSPACE FILES", font=FONT_MONO_SMALL, text_color=CLR_TEXT_MUTED).pack(side="left")
        ctk.CTkButton(
            files_hdr,
            text="↻",
            width=24,
            height=20,
            corner_radius=6,
            fg_color="transparent",
            hover_color=CLR_CARD_HOVER,
            text_color=CLR_TEXT_MUTED,
            command=self._update_file_list,
        ).pack(side="right")

        self.files_box = ctk.CTkScrollableFrame(self.sidebar, fg_color="transparent")
        self.files_box.pack(fill="both", expand=True, padx=4, pady=4)

        # ── Center: Chat Canvas & Input ──
        self.main_content = ctk.CTkFrame(self.body, fg_color="transparent")
        self.main_content.pack(side="left", fill="both", expand=True, padx=(6, 12), pady=10)

        # Scrollable messages area
        self.messages_scroll = ctk.CTkScrollableFrame(self.main_content, fg_color="transparent")
        self.messages_scroll.pack(fill="both", expand=True)

        # Welcome Empty State
        self._render_empty_state()

        # Bottom Input Area
        self.input_card = ctk.CTkFrame(self.main_content, height=84, fg_color=CLR_CARD, corner_radius=18, border_width=1, border_color=CLR_BORDER)
        self.input_card.pack(fill="x", pady=(10, 4))

        self.input_entry = ctk.CTkTextbox(
            self.input_card,
            font=FONT_SANS,
            fg_color="transparent",
            height=48,
            wrap="word",
        )
        self.input_entry.pack(fill="x", padx=14, pady=(8, 2))
        self.input_entry.bind("<Return>", self._on_enter_press)

        # Actions row inside input card
        actions_row = ctk.CTkFrame(self.input_card, fg_color="transparent", height=28)
        actions_row.pack(fill="x", padx=12, pady=(0, 6))

        self.stop_btn = ctk.CTkButton(
            actions_row,
            text="■ Interrupt",
            font=FONT_SANS_BOLD,
            width=94,
            height=26,
            corner_radius=12,
            fg_color=CLR_RED,
            hover_color="#dc2626",
            command=self._interrupt_agent,
        )
        # Hidden initially

        ctk.CTkLabel(
            actions_row,
            text="Enter to send · Shift+Enter for newline",
            font=FONT_MONO_SMALL,
            text_color=CLR_TEXT_MUTED,
        ).pack(side="left", padx=6)

        self.send_btn = ctk.CTkButton(
            actions_row,
            text="▲ Send",
            font=FONT_SANS_BOLD,
            width=76,
            height=26,
            corner_radius=12,
            fg_color=CLR_BLUE,
            hover_color="#2563eb",
            command=self._send_prompt,
        )
        self.send_btn.pack(side="right")

    def _build_footer(self):
        self.footer = ctk.CTkFrame(self, height=26, fg_color=CLR_SURFACE, corner_radius=0)
        self.footer.pack(fill="x", side="bottom")

        self.footer_left = ctk.CTkLabel(
            self.footer,
            text="",
            font=FONT_MONO_SMALL,
            text_color=CLR_TEXT_MUTED,
        )
        self.footer_left.pack(side="left", padx=14, pady=3)

        self.footer_right = ctk.CTkLabel(
            self.footer,
            text="Idle",
            font=FONT_MONO_SMALL,
            text_color=CLR_CYAN,
        )
        self.footer_right.pack(side="right", padx=14, pady=3)

    def _render_empty_state(self):
        self.empty_frame = ctk.CTkFrame(self.messages_scroll, fg_color=CLR_CARD, corner_radius=18, border_width=1, border_color=CLR_BORDER)
        self.empty_frame.pack(pady=50, padx=40)
        ctk.CTkLabel(self.empty_frame, text="⚡ Local Agent Ready", font=FONT_TITLE, text_color=CLR_CYAN).pack(pady=(22, 6))
        ctk.CTkLabel(
            self.empty_frame,
            text=(
                "Connect to Magnitude on another device, any OpenAI-compatible API, Ollama, Gemini, or NVIDIA NIM.\n"
                "Switch between Low (16k), Normal (64k), and High (128k+) context modes anytime in the top bar."
            ),
            font=FONT_SANS,
            text_color=CLR_TEXT_MUTED,
            justify="center",
        ).pack(padx=26, pady=(0, 22))

    def _update_footer_status(self, state_text: Optional[str] = None):
        prov = PROVIDER_ID_TO_DISPLAY.get(self.engine.provider_name, self.engine.provider_name)
        model = getattr(self.engine.provider, "model", "") or self.model_select.get()
        profile = self.engine._active_context_profile()
        url = getattr(self.engine.provider, "url", "")
        host_part = f" · {url}" if url else ""
        self.footer_left.configure(text=f"● {prov} · {model} · {profile['label']}{host_part}")
        if state_text is not None:
            color = CLR_AMBER if ("Waiting" in state_text or "Compacted" in state_text) else (CLR_GREEN if state_text == "Idle" else CLR_CYAN)
            self.footer_right.configure(text=state_text, text_color=color)

    def _on_enter_press(self, event):
        if not (event.state & 0x1):  # Shift key not held
            self._send_prompt()
            return "break"

    def _choose_workspace_folder(self):
        new_dir = filedialog.askdirectory(initialdir=self.engine.workspace_roots[0], title="Select Project Workspace")
        if new_dir:
            self.engine.set_workspace_root(new_dir)
            self.config["workspace_roots"] = [new_dir]
            save_config(self.config)
            self.folder_btn.configure(text=f"📁 {Path(new_dir).name}")
            self._update_file_list()

    def _update_file_list(self):
        for w in self.files_box.winfo_children():
            w.destroy()
        root = self.engine.workspace_roots[0] if self.engine.workspace_roots else "."
        res = list_dir(root, self.engine.workspace_roots, max_entries=50)
        if res.get("ok"):
            for e in res.get("entries", [])[:40]:
                icon = "📁" if e["type"] == "dir" else "📄"
                lbl = ctk.CTkLabel(self.files_box, text=f"{icon} {e['name']}", font=FONT_MONO_SMALL, text_color=CLR_TEXT_MUTED)
                lbl.pack(anchor="w", padx=4, pady=1)

    def _default_model_for(self, prov: str) -> str:
        if prov == "magnitude":
            return self.config.get("magnitude_model", "default")
        if prov == "gemini":
            return self.config.get("gemini_model", "gemini-2.5-flash")
        if prov == "nvidia":
            return self.config.get("nvidia_model", "nvidia/nemotron-3-ultra-550b-a55b")
        if prov in ("lmstudio", "openai_compatible"):
            return self.config.get("lm_model", "local-model")
        return self.config.get("ollama_model") or self.config.get("model", "gemma4-e4b-64k:latest")

    def _saved_models_for(self, prov: str) -> List[str]:
        base = [self._default_model_for(prov)]
        saved_map = self.config.get("custom_models") or {}
        if isinstance(saved_map, dict):
            base.extend(saved_map.get(prov) or [])
        base.extend(self._discovered_models.get(prov) or [])
        if prov == "gemini":
            base.extend(["gemini-2.5-flash", "gemini-2.5-pro", "gemini-2.5-flash-lite"])
        elif prov == "nvidia":
            base.extend(["nvidia/nemotron-3-ultra-550b-a55b"])
        elif prov == "magnitude":
            base.append("default")
        return list(dict.fromkeys([m for m in base if m]))

    def _remember_custom_model(self, prov: str, model_name: str):
        if not model_name:
            return
        saved_map = dict(self.config.get("custom_models") or {})
        lst = list(saved_map.get(prov) or [])
        if model_name not in lst:
            lst.insert(0, model_name)
            saved_map[prov] = lst[:12]
            self.config["custom_models"] = saved_map

    def _sync_endpoint_bar(self):
        prov = self.engine.provider_name
        self.endpoint_entry.configure(state="normal")
        self.endpoint_entry.delete(0, "end")

        if prov == "magnitude":
            self.endpoint_label.configure(text="Magnitude IP / URL:")
            self.endpoint_entry.insert(0, self.config.get("magnitude_url", "http://10.30.90.212:10100/inference/v1"))
            self.connect_btn.configure(state="normal", text="⚡ Connect")
        elif prov in ("openai_compatible", "lmstudio"):
            self.endpoint_label.configure(text="API Base URL:")
            self.endpoint_entry.insert(0, self.config.get("openai_base_url", "http://localhost:1234/v1"))
            self.connect_btn.configure(state="normal", text="⚡ Connect")
        elif prov == "ollama":
            self.endpoint_label.configure(text="Ollama URL:")
            self.endpoint_entry.insert(0, self.config.get("ollama_url", "http://127.0.0.1:11434"))
            self.connect_btn.configure(state="normal", text="⚡ Connect")
        elif prov == "gemini":
            self.endpoint_label.configure(text="Endpoint:")
            self.endpoint_entry.insert(0, "Google Gemini Cloud API")
            self.endpoint_entry.configure(state="disabled")
            self.connect_btn.configure(state="normal", text="↻ Models")
        elif prov == "nvidia":
            self.endpoint_label.configure(text="Endpoint:")
            self.endpoint_entry.insert(0, self.config.get("nvidia_url", "https://integrate.api.nvidia.com/v1"))
            self.endpoint_entry.configure(state="disabled")
            self.connect_btn.configure(state="normal", text="⚡ Test")

    def _connect_and_fetch_models(self):
        """Apply any edited IP/URL in the quick bar, test connectivity, and populate the model selector."""
        prov = self.engine.provider_name
        raw_url = self.endpoint_entry.get().strip() if str(self.endpoint_entry.cget("state")) == "normal" else ""

        if prov == "magnitude" and raw_url:
            norm = normalize_magnitude_url(raw_url)
            self.config["magnitude_url"] = norm
            self.endpoint_entry.delete(0, "end")
            self.endpoint_entry.insert(0, norm)
        elif prov in ("openai_compatible", "lmstudio") and raw_url:
            norm = normalize_openai_base_url(raw_url)
            self.config["openai_base_url"] = norm
            self.endpoint_entry.delete(0, "end")
            self.endpoint_entry.insert(0, norm)
        elif prov == "ollama" and raw_url:
            norm = raw_url if "://" in raw_url else f"http://{raw_url}"
            self.config["ollama_url"] = norm.rstrip("/")
            self.endpoint_entry.delete(0, "end")
            self.endpoint_entry.insert(0, self.config["ollama_url"])

        self.engine.set_provider(prov, self.config)
        self._on_model_change(self.model_select.get(), persist=False)
        save_config(self.config)

        self.conn_badge.configure(text="● Connecting...", text_color=CLR_CYAN)
        self._update_footer_status("Checking connection...")

        def run():
            try:
                res = self.engine.provider.test_connection()
                ok_flag = bool(res.get("ok"))
                models = res.get("models") or []
                msg = res.get("message", "")

                def apply_ui():
                    if ok_flag:
                        if models:
                            self._discovered_models[prov] = models
                            cur = self.model_select.get().strip()
                            all_vals = list(dict.fromkeys(models + self._saved_models_for(prov)))
                            self.model_select.configure(values=all_vals)
                            if (not cur or cur == "default" or cur == "local-model") and models:
                                self.model_select.set(models[0])
                                self._on_model_change(models[0])
                        self.conn_badge.configure(
                            text=f"● Connected ({len(models)} model{'s' if len(models) != 1 else ''})",
                            text_color=CLR_GREEN,
                        )
                        self._update_footer_status("Idle")
                    else:
                        short_err = msg[:44] + ("…" if len(msg) > 44 else "")
                        self.conn_badge.configure(text=f"● {short_err}", text_color=CLR_RED)
                        self._update_footer_status("Connection error")

                self.after(0, apply_ui)
            except Exception as exc:
                self.after(0, lambda: self.conn_badge.configure(text=f"● Error: {str(exc)[:36]}", text_color=CLR_RED))

        threading.Thread(target=run, daemon=True).start()

    def _on_context_mode_change(self, label: str):
        mode_id = CONTEXT_LABEL_TO_ID.get(label, "normal")
        self.engine.set_context_mode(mode_id)
        self.config["context_mode"] = mode_id
        self.config["context_window"] = CONTEXT_PROFILES[mode_id]["context_window"]
        save_config(self.config)
        self._update_footer_status()

    def _on_quick_toggles_change(self):
        self.config["enable_thinking"] = bool(self.thinking_var.get())
        self.engine.config["enable_thinking"] = self.config["enable_thinking"]
        sat_cfg = dict(self.config.get("satisfaction_loop") or {})
        sat_cfg["enabled"] = bool(self.critic_var.get())
        self.config["satisfaction_loop"] = sat_cfg
        self.engine.config["satisfaction_loop"] = sat_cfg
        save_config(self.config)

    def _on_model_change(self, choice: str, persist: bool = True):
        model_name = (choice or "").strip()
        if not model_name:
            return
        prov = self.engine.provider_name
        self.config["model"] = model_name
        if prov == "magnitude":
            self.config["magnitude_model"] = model_name
        elif prov in ("lmstudio", "openai_compatible"):
            self.config["lm_model"] = model_name
        elif prov == "ollama":
            self.config["ollama_model"] = model_name
        elif prov == "gemini":
            self.config["gemini_model"] = model_name
        elif prov == "nvidia":
            self.config["nvidia_model"] = model_name

        self._remember_custom_model(prov, model_name)
        vals = self._saved_models_for(prov)
        self.model_select.configure(values=vals)
        self.engine.config["model"] = model_name
        self.engine.provider.model = model_name
        if persist:
            save_config(self.config)
        self._update_footer_status()

    def _on_provider_change(self, choice: str):
        prov = PROVIDER_DISPLAY_TO_ID.get(choice, "ollama")
        self.config["provider"] = prov
        self.engine.set_provider(prov, self.config)

        vals = self._saved_models_for(prov)
        self.model_select.configure(values=vals)
        self.model_select.set(vals[0])
        self._on_model_change(vals[0], persist=False)
        self._sync_endpoint_bar()
        self.conn_badge.configure(text="", text_color=CLR_TEXT_MUTED)
        save_config(self.config)
        self._update_footer_status("Idle")

    def _on_safety_mode_change(self, mode: str):
        self.engine.set_safety_mode(mode.lower())
        self.config["safety_mode"] = mode.lower()
        save_config(self.config)

    def _open_settings(self):
        SettingsDialog(self, self.engine, on_save_callback=self._reload_settings)

    def _reload_settings(self):
        self.config = load_config()
        self.engine.config = self.config
        prov = self.config.get("provider", self.engine.provider_name or "ollama")
        self.engine.set_provider(prov, self.config)
        if self.config.get("context_mode"):
            self.engine.set_context_mode(self.config["context_mode"])
        self.prov_select.set(PROVIDER_ID_TO_DISPLAY.get(prov, "Local Ollama"))
        self.context_seg.set(CONTEXT_ID_TO_LABEL.get(self.engine.get_effective_context_mode(), "Normal 64k"))
        vals = self._saved_models_for(prov)
        self.model_select.configure(values=vals)
        self.model_select.set(vals[0])
        self.engine.provider.model = vals[0]
        self.thinking_var.set(bool(self.config.get("enable_thinking", True)))
        self.critic_var.set(bool(self.config.get("satisfaction_loop", {}).get("enabled", True)))
        self._sync_endpoint_bar()
        self._update_footer_status("Idle")

    def _open_memory(self):
        MemoryDialog(self, self.engine)

    def _toggle_scratchpad(self):
        sp_path = self.engine.scratchpad.path
        if sp_path.exists():
            content = sp_path.read_text(encoding="utf-8")
            top = ctk.CTkToplevel(self)
            top.title("Active Scratchpad State")
            top.geometry("560x600")
            txt = ctk.CTkTextbox(top, font=FONT_MONO, fg_color=CLR_BG)
            txt.pack(fill="both", expand=True, padx=12, pady=12)
            txt.insert("1.0", content)
        else:
            messagebox.showinfo("Scratchpad", "Scratchpad is currently empty. Run a task to initialize the plan.")

    def _reset_session(self):
        self.engine.reset_session()
        for w in self.messages_scroll.winfo_children():
            w.destroy()
        self._render_empty_state()
        self._update_footer_status("Idle")

    def _interrupt_agent(self):
        from tkinter import simpledialog
        fb = simpledialog.askstring(
            "Interrupt / Redirect Agent",
            "Enter redirection instructions for dynamic replanning (leave empty to stop execution):",
            parent=self,
        )
        if fb and fb.strip():
            self.engine.redirect(fb.strip())
        else:
            self.engine.interrupt()
            self.stop_btn.pack_forget()

    def _scroll_chat_bottom(self):
        try:
            self.messages_scroll._parent_canvas.yview_moveto(1.0)
        except Exception:
            pass

    def _send_prompt(self):
        text = self.input_entry.get("1.0", "end").strip()
        if not text or self.is_executing:
            return

        # Apply any edited endpoint URL or typed model name before sending
        prov = self.engine.provider_name
        if str(self.endpoint_entry.cget("state")) == "normal":
            raw_url = self.endpoint_entry.get().strip()
            if prov == "magnitude" and raw_url:
                norm = normalize_magnitude_url(raw_url)
                if norm != self.config.get("magnitude_url"):
                    self.config["magnitude_url"] = norm
                    self.endpoint_entry.delete(0, "end")
                    self.endpoint_entry.insert(0, norm)
                    self.engine.set_provider(prov, self.config)
            elif prov in ("openai_compatible", "lmstudio") and raw_url:
                norm = normalize_openai_base_url(raw_url)
                if norm != self.config.get("openai_base_url"):
                    self.config["openai_base_url"] = norm
                    self.endpoint_entry.delete(0, "end")
                    self.endpoint_entry.insert(0, norm)
                    self.engine.set_provider(prov, self.config)

        self._on_model_change(self.model_select.get())

        self.input_entry.delete("1.0", "end")
        if hasattr(self, "empty_frame") and self.empty_frame and self.empty_frame.winfo_exists():
            self.empty_frame.destroy()

        # Render user message
        u_frame = ctk.CTkFrame(self.messages_scroll, fg_color="#1E232B", corner_radius=16, border_width=1, border_color=CLR_BORDER)
        u_frame.pack(anchor="e", pady=8, padx=20)
        ctk.CTkLabel(u_frame, text=text, font=FONT_SANS, text_color=CLR_TEXT_MAIN, wraplength=740, justify="left").pack(padx=16, pady=10)

        # Prepare agent container
        agent_frame = ctk.CTkFrame(self.messages_scroll, fg_color=CLR_CARD, corner_radius=16, border_width=1, border_color=CLR_BORDER)
        agent_frame.pack(fill="x", pady=8, padx=20)
        self._scroll_chat_bottom()

        self.is_executing = True
        self.stop_btn.pack(side="left")
        self._update_footer_status("Running...")

        # Launch execution thread
        threading.Thread(target=self._run_agent_thread, args=(text, agent_frame), daemon=True).start()

    def _run_agent_thread(self, prompt: str, container: ctk.CTkFrame):
        try:
            for event in self.engine.execute_stream(prompt):
                ev_type = event.get("type")

                if ev_type == "memory_recalled":
                    items = event.get("items", [])
                    self.after(0, self._render_memory_pill, container, items)

                elif ev_type == "route_selected":
                    route = event.get("route", "DIRECT")
                    reason = event.get("reason", "")
                    if route == "DIRECT":
                        self.after(0, self._render_route_pill, container, route, reason)

                elif ev_type == "status":
                    msg = event.get("message", "")
                    self.after(0, self._render_status_card, container, msg)
                    self.after(0, self._update_footer_status, msg[:48])

                elif ev_type == "error":
                    err_text = event.get("error", "An unexpected error occurred.")
                    self.after(0, self._render_error_card, container, err_text)
                    self.after(0, self._update_footer_status, "Error")

                elif ev_type == "plan_created":
                    subtasks = event.get("subtasks", [])
                    complexity = event.get("complexity", "medium")
                    self.after(0, self._render_plan_card, container, subtasks, complexity)

                elif ev_type == "plan_approval_required":
                    action_id = event.get("action_id")
                    subtasks = event.get("subtasks", [])
                    self.after(0, self._render_plan_approval_card, container, action_id, subtasks)

                elif ev_type == "plan_updated":
                    subtasks = event.get("subtasks", [])
                    reason = event.get("reason", "Adapted plan")
                    self.after(0, self._render_plan_updated_card, container, subtasks, reason)

                elif ev_type == "agent_message":
                    sender = event.get("sender", "")
                    recipient = event.get("recipient", "")
                    msg_type = event.get("message_type", "")
                    summary = event.get("summary", "")
                    self.after(0, self._render_agent_msg_card, container, sender, recipient, msg_type, summary)

                elif ev_type == "subtask_evaluated":
                    sid = event.get("subtask_id")
                    satisfied = event.get("satisfied", True)
                    reason = event.get("reason", "")
                    self.after(0, self._render_eval_card, container, sid, satisfied, reason)

                elif ev_type == "thinking":
                    content = event.get("content", "")
                    self.after(0, self._append_thinking, container, content)
                    self.after(0, self._update_footer_status, "Thinking...")

                elif ev_type == "token":
                    content = event.get("content", "")
                    self.after(0, self._append_text, container, content)
                    self.after(0, self._update_footer_status, "Streaming response...")

                elif ev_type == "tool_approval_required":
                    action_id = event.get("action_id")
                    name = event.get("name")
                    args = event.get("args")
                    self.after(0, self._render_approval_card, container, action_id, name, args)

                elif ev_type == "ask_user":
                    action_id = event.get("action_id")
                    question = event.get("question")
                    self.after(0, self._render_ask_user_card, container, action_id, question)

                elif ev_type == "tool_result":
                    name = event.get("name")
                    result = event.get("result")
                    self.after(0, self._render_tool_result, container, name, result)
        except Exception as exc:
            import traceback
            traceback.print_exc()
            err_msg = f"Unexpected agent runtime error: {type(exc).__name__}: {exc}"
            self.after(0, self._render_error_card, container, err_msg)
            self.after(0, self._update_footer_status, "Runtime error")
        finally:
            self.after(0, self._on_finish_execution)

    def _render_route_pill(self, container, route: str, reason: str):
        pill = ctk.CTkFrame(container, fg_color="#0F2432", corner_radius=12, border_width=1, border_color=CLR_CYAN)
        pill.pack(anchor="w", padx=14, pady=4)
        ctk.CTkLabel(pill, text="⚡ Direct Response Mode", font=FONT_SANS_BOLD, text_color=CLR_CYAN).pack(padx=12, pady=4)
        self._scroll_chat_bottom()

    def _render_status_card(self, container, message: str):
        # Reuse a single live pill for repetitive "Waiting for ..." turn updates
        if message.startswith("Waiting for "):
            if hasattr(container, "_live_wait_lbl") and container._live_wait_lbl.winfo_exists():
                container._live_wait_lbl.configure(text=f"⏳ {message}")
                return
            card = ctk.CTkFrame(container, fg_color="#1D222B", corner_radius=10, border_width=1, border_color=CLR_BORDER)
            card.pack(fill="x", padx=14, pady=3)
            lbl = ctk.CTkLabel(card, text=f"⏳ {message}", font=FONT_MONO_SMALL, text_color=CLR_TEXT_MUTED, wraplength=700, justify="left")
            lbl.pack(padx=10, pady=4, anchor="w")
            container._live_wait_lbl = lbl
            self._scroll_chat_bottom()
            return

        card = ctk.CTkFrame(container, fg_color="#2D2108", corner_radius=10, border_width=1, border_color=CLR_AMBER)
        card.pack(fill="x", padx=14, pady=4)
        ctk.CTkLabel(card, text=f"⏳ {message}", font=FONT_SANS_SMALL, text_color=CLR_AMBER, wraplength=700, justify="left").pack(padx=12, pady=5, anchor="w")
        self._scroll_chat_bottom()

    def _render_error_card(self, container, error: str):
        card = ctk.CTkFrame(container, fg_color="#2B1113", corner_radius=12, border_width=1, border_color=CLR_RED)
        card.pack(fill="x", padx=14, pady=6)
        ctk.CTkLabel(card, text="⚠️ API Execution Error", font=FONT_SANS_BOLD, text_color=CLR_RED).pack(anchor="w", padx=12, pady=(8, 2))
        err_box = ctk.CTkTextbox(card, font=FONT_MONO_SMALL, height=70, fg_color="#180A0B", text_color="#FCA5A5")
        err_box.pack(fill="x", padx=12, pady=(2, 6))
        err_box.insert("1.0", error)
        ctk.CTkLabel(card, text="💡 Tip: Check Host/URL & ⚡ Connect in the top bar, or open Settings (⚙) to check your Network Access Key.", font=FONT_MONO_SMALL, text_color=CLR_TEXT_MUTED).pack(anchor="w", padx=12, pady=(0, 8))
        self._scroll_chat_bottom()

    def _render_memory_pill(self, container, items):
        pill = ctk.CTkFrame(container, fg_color="#2b1a3d", corner_radius=12, border_width=1, border_color=CLR_PURPLE)
        pill.pack(anchor="w", padx=14, pady=6)
        ctk.CTkLabel(pill, text=f"🧠 Recalled {len(items)} past memories from project history", font=FONT_SANS_BOLD, text_color="#d8b4fe").pack(padx=12, pady=4)
        self._scroll_chat_bottom()

    def _render_plan_card(self, container, subtasks, complexity):
        p_frame = ctk.CTkFrame(container, fg_color=CLR_SURFACE, corner_radius=12, border_width=1, border_color=CLR_BORDER)
        p_frame.pack(fill="x", padx=14, pady=6)
        ctk.CTkLabel(p_frame, text=f"◈ Task Plan ({complexity.upper()})", font=FONT_SANS_BOLD, text_color=CLR_CYAN).pack(anchor="w", padx=12, pady=(8, 4))
        for st in subtasks:
            lbl = ctk.CTkLabel(p_frame, text=f"○ [{st['id']}] {st['title']}", font=FONT_MONO_SMALL, text_color=CLR_TEXT_MUTED)
            lbl.pack(anchor="w", padx=16, pady=2)
        self._scroll_chat_bottom()

    def _auto_resize_textbox(self, box: ctk.CTkTextbox, min_h: int = 64, max_h: int = 420, line_px: int = 20):
        try:
            text = box.get("1.0", "end-1c")
            visual_lines = 0
            for ln in text.splitlines() or [""]:
                visual_lines += max(1, (len(ln) // 95) + 1)
            new_h = max(min_h, min(max_h, visual_lines * line_px + 20))
            if abs(new_h - int(box.cget("height"))) >= 16:
                box.configure(height=new_h)
        except Exception:
            pass

    def _append_thinking(self, container, content):
        if not hasattr(container, "_thinking_box"):
            t_frame = ctk.CTkFrame(container, fg_color="#0D0F12", corner_radius=10, border_width=1, border_color=CLR_BORDER)
            t_frame.pack(fill="x", padx=14, pady=6)
            ctk.CTkLabel(t_frame, text="🧠 Thinking Process", font=FONT_MONO_SMALL, text_color=CLR_TEXT_MUTED).pack(anchor="w", padx=10, pady=(6, 2))
            box = ctk.CTkTextbox(t_frame, font=FONT_MONO_SMALL, height=70, fg_color="transparent")
            box.pack(fill="x", padx=10, pady=(2, 6))
            container._thinking_box = box
        container._thinking_box.insert("end", content)
        self._auto_resize_textbox(container._thinking_box, min_h=70, max_h=180, line_px=17)
        container._thinking_box.see("end")
        self._scroll_chat_bottom()

    def _append_text(self, container, content):
        if not hasattr(container, "_text_box"):
            wrapper = ctk.CTkFrame(container, fg_color="transparent")
            wrapper.pack(fill="x", padx=14, pady=(6, 8))

            hdr = ctk.CTkFrame(wrapper, fg_color="transparent")
            hdr.pack(fill="x")
            ctk.CTkLabel(hdr, text="Assistant", font=FONT_MONO_SMALL, text_color=CLR_TEXT_MUTED).pack(side="left")

            box = ctk.CTkTextbox(wrapper, font=FONT_SANS, fg_color="transparent", wrap="word", height=72)

            def copy_reply():
                try:
                    self.clipboard_clear()
                    self.clipboard_append(box.get("1.0", "end-1c"))
                except Exception:
                    pass

            ctk.CTkButton(
                hdr,
                text="Copy",
                width=50,
                height=20,
                corner_radius=6,
                fg_color=CLR_SURFACE,
                hover_color=CLR_CARD_HOVER,
                font=FONT_MONO_SMALL,
                command=copy_reply,
            ).pack(side="right")

            box.pack(fill="x", pady=(4, 0))
            container._text_box = box
        container._text_box.insert("end", content)
        self._auto_resize_textbox(container._text_box, min_h=72, max_h=420, line_px=21)
        container._text_box.see("end")
        self._scroll_chat_bottom()

    def _render_approval_card(self, container, action_id, name, args):
        card = ctk.CTkFrame(container, fg_color=CLR_SURFACE, corner_radius=12, border_width=1, border_color=CLR_AMBER)
        card.pack(fill="x", padx=14, pady=6)

        hdr = ctk.CTkFrame(card, fg_color="transparent")
        hdr.pack(fill="x", padx=12, pady=(8, 4))
        ctk.CTkLabel(hdr, text=f"⚙ Action Approval: {name}", font=FONT_SANS_BOLD, text_color=CLR_AMBER).pack(side="left")

        body = ctk.CTkTextbox(card, font=FONT_MONO_SMALL, height=70, fg_color="#08090C")
        body.pack(fill="x", padx=12, pady=4)
        body.insert("1.0", json.dumps(args, indent=2))

        btn_row = ctk.CTkFrame(card, fg_color="transparent")
        btn_row.pack(fill="x", padx=12, pady=(6, 10))

        fb_entry = ctk.CTkEntry(card, font=FONT_SANS, placeholder_text="Optional modification / rejection feedback...", fg_color=CLR_INPUT, border_color=CLR_BORDER)
        fb_entry.pack(fill="x", padx=12, pady=(0, 6))

        def on_auth():
            self.engine.submit_user_response(action_id, {"approved": True})
            btn_row.destroy()
            fb_entry.destroy()
            ctk.CTkLabel(card, text="✓ Action Authorized", font=FONT_SANS_BOLD, text_color=CLR_GREEN).pack(padx=12, pady=4)

        def on_rej():
            fb = fb_entry.get().strip()
            self.engine.submit_user_response(action_id, {"approved": False, "feedback": fb})
            btn_row.destroy()
            fb_entry.destroy()
            ctk.CTkLabel(card, text=f"✗ Action Rejected{': ' + fb if fb else ''}", font=FONT_SANS_BOLD, text_color=CLR_RED).pack(padx=12, pady=4)

        ctk.CTkButton(btn_row, text="Authorize", width=90, height=26, corner_radius=8, fg_color=CLR_GREEN, hover_color="#059669", text_color="#000", command=on_auth).pack(side="left", padx=4)
        ctk.CTkButton(btn_row, text="Reject", width=80, height=26, corner_radius=8, fg_color=CLR_RED, hover_color="#dc2626", command=on_rej).pack(side="left", padx=4)
        self._scroll_chat_bottom()

    def _render_plan_approval_card(self, container, action_id, subtasks):
        card = ctk.CTkFrame(container, fg_color=CLR_SURFACE, corner_radius=12, border_width=1, border_color=CLR_CYAN)
        card.pack(fill="x", padx=14, pady=6)
        ctk.CTkLabel(card, text=f"🧭 Plan Review ({len(subtasks)} steps) — Approve or Provide Feedback", font=FONT_SANS_BOLD, text_color=CLR_CYAN).pack(anchor="w", padx=12, pady=(8, 4))
        fb_entry = ctk.CTkEntry(card, font=FONT_SANS, placeholder_text="Optional feedback to revise the plan...", fg_color=CLR_INPUT, border_color=CLR_BORDER)
        fb_entry.pack(fill="x", padx=12, pady=4)
        btn_row = ctk.CTkFrame(card, fg_color="transparent")
        btn_row.pack(fill="x", padx=12, pady=(4, 10))

        def on_approve():
            fb = fb_entry.get().strip()
            self.engine.submit_user_response(action_id, {"approved": True, "feedback": fb})
            btn_row.destroy()
            fb_entry.destroy()
            ctk.CTkLabel(card, text="✓ Plan Approved", font=FONT_SANS_BOLD, text_color=CLR_GREEN).pack(padx=12, pady=4)

        def on_revise_or_cancel():
            fb = fb_entry.get().strip()
            self.engine.submit_user_response(action_id, {"approved": False, "feedback": fb})
            btn_row.destroy()
            fb_entry.destroy()
            ctk.CTkLabel(card, text="↻ Replanning with feedback..." if fb else "✗ Plan Cancelled", font=FONT_SANS_BOLD, text_color=CLR_AMBER if fb else CLR_RED).pack(padx=12, pady=4)

        ctk.CTkButton(btn_row, text="Approve Plan", width=110, height=26, corner_radius=8, fg_color=CLR_GREEN, text_color="#000", command=on_approve).pack(side="left", padx=4)
        ctk.CTkButton(btn_row, text="Revise / Cancel", width=115, height=26, corner_radius=8, fg_color=CLR_AMBER, text_color="#000", command=on_revise_or_cancel).pack(side="left", padx=4)
        self._scroll_chat_bottom()

    def _render_plan_updated_card(self, container, subtasks, reason):
        p_frame = ctk.CTkFrame(container, fg_color=CLR_SURFACE, corner_radius=12, border_width=1, border_color=CLR_PURPLE)
        p_frame.pack(fill="x", padx=14, pady=6)
        ctk.CTkLabel(p_frame, text=f"🔄 Adapted Plan: {reason}", font=FONT_SANS_BOLD, text_color=CLR_PURPLE, wraplength=640, justify="left").pack(anchor="w", padx=12, pady=(8, 4))
        for st in subtasks:
            mark = "✓" if st.get("done") else "○"
            ctk.CTkLabel(p_frame, text=f"{mark} [{st['id']}] {st['title']}", font=FONT_MONO_SMALL, text_color=CLR_TEXT_MUTED).pack(anchor="w", padx=16, pady=2)
        self._scroll_chat_bottom()

    def _render_agent_msg_card(self, container, sender, recipient, msg_type, summary):
        lbl = ctk.CTkLabel(
            container,
            text=f"🤝 {sender} → {recipient} [{msg_type}]: {summary}",
            font=FONT_MONO_SMALL,
            text_color=CLR_CYAN,
            wraplength=700,
            justify="left",
        )
        lbl.pack(anchor="w", padx=16, pady=2)
        self._scroll_chat_bottom()

    def _render_eval_card(self, container, sid, satisfied, reason):
        col = CLR_GREEN if satisfied else CLR_AMBER
        icon = "✓" if satisfied else "↻"
        lbl = ctk.CTkLabel(
            container,
            text=f"{icon} CriticAgent [{sid}]: {reason}",
            font=FONT_MONO_SMALL,
            text_color=col,
            wraplength=700,
            justify="left",
        )
        lbl.pack(anchor="w", padx=16, pady=2)
        self._scroll_chat_bottom()

    def _render_ask_user_card(self, container, action_id, question):
        card = ctk.CTkFrame(container, fg_color=CLR_SURFACE, corner_radius=12, border_width=1, border_color=CLR_CYAN)
        card.pack(fill="x", padx=14, pady=6)

        ctk.CTkLabel(card, text=f"❓ {question}", font=FONT_SANS_BOLD, text_color=CLR_CYAN, wraplength=640, justify="left").pack(padx=12, pady=(10, 6), anchor="w")

        inp_row = ctk.CTkFrame(card, fg_color="transparent")
        inp_row.pack(fill="x", padx=12, pady=(4, 10))

        entry = ctk.CTkEntry(inp_row, font=FONT_SANS, fg_color=CLR_INPUT, border_color=CLR_BORDER)
        entry.pack(side="left", fill="x", expand=True, padx=(0, 8))

        def on_reply():
            ans = entry.get().strip()
            self.engine.submit_user_response(action_id, {"approved": True, "answer": ans})
            inp_row.destroy()
            ctk.CTkLabel(card, text=f'Replied: "{ans}"', font=FONT_SANS, text_color=CLR_TEXT_MUTED).pack(padx=12, pady=4)

        ctk.CTkButton(inp_row, text="Submit", width=70, height=28, corner_radius=8, fg_color=CLR_BLUE, command=on_reply).pack(side="right")
        self._scroll_chat_bottom()

    def _render_tool_result(self, container, name, result):
        card = ctk.CTkFrame(container, fg_color=CLR_SURFACE, corner_radius=10, border_width=1, border_color=CLR_BORDER)
        card.pack(fill="x", padx=14, pady=4)
        ok = result.get("ok", True)
        ctk.CTkLabel(card, text=f"⚙ {name} [{'OK' if ok else 'ERROR'}]", font=FONT_MONO_SMALL, text_color=CLR_GREEN if ok else CLR_RED).pack(anchor="w", padx=10, pady=(6, 2))
        res_box = ctk.CTkTextbox(card, font=FONT_MONO_SMALL, height=64, fg_color="#08090C")
        res_box.pack(fill="x", padx=10, pady=(2, 6))
        res_box.insert("1.0", json.dumps(result, indent=2)[:2500])
        self._scroll_chat_bottom()

    def _on_finish_execution(self):
        self.is_executing = False
        self.stop_btn.pack_forget()
        self._update_file_list()
        self._update_footer_status("Idle")


def launch_gui():
    app = LocalAgentApp()
    app.mainloop()


if __name__ == "__main__":
    launch_gui()
