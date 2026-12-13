"""
gui/dialogs.py
──────────────
Modal dialogs for Local Agent Desktop GUI:
  - SettingsDialog   : Context mode, timeouts, thinking/critic toggles, and provider credentials
  - MemoryDialog     : Inspect, delete, and clear Long-Term Memory (RAG) entries
  - ScratchpadDialog : View active output/scratchpad.md state
"""

from __future__ import annotations

import threading
import tkinter as tk
from tkinter import messagebox
from typing import Callable, Dict, Optional

import customtkinter as ctk

from core.config import (
    apply_context_mode,
    get_provider_model,
    get_provider_url,
    load_config,
    save_config,
    set_provider_url,
    sync_active_model,
)
from core.engine import AgentEngine
from core.providers import get_provider
from gui.theme import (
    CLR_AMBER,
    CLR_BG,
    CLR_BLUE,
    CLR_BORDER,
    CLR_CARD,
    CLR_CARD_HOVER,
    CLR_CYAN,
    CLR_GREEN,
    CLR_INPUT,
    CLR_PURPLE,
    CLR_RED,
    CLR_SURFACE,
    CLR_TEXT_MAIN,
    CLR_TEXT_MUTED,
    CONTEXT_ID_TO_LABEL,
    CONTEXT_LABEL_TO_ID,
    CONTEXT_SEG_LABELS,
    FONT_MONO,
    FONT_MONO_SMALL,
    FONT_SANS,
    FONT_SANS_BOLD,
    FONT_SANS_SMALL,
    FONT_TITLE,
)


class SettingsDialog(ctk.CTkToplevel):
    """Unified settings modal covering Context Mode, Runtime Toggles, and all 5 AI Providers."""

    def __init__(self, parent, engine: AgentEngine, on_save_callback: Callable[[], None]):
        super().__init__(parent)
        self.engine = engine
        self.on_save = on_save_callback
        self.title("AI Sources, Remote Host & Context Settings")
        self.geometry("700x680")
        self.minsize(640, 520)
        self.configure(fg_color=CLR_BG)

        self.transient(parent)
        self.grab_set()
        self._build_ui()

    def _build_ui(self) -> None:
        cfg = load_config()

        hdr_top = ctk.CTkFrame(self, fg_color="transparent")
        hdr_top.pack(fill="x", padx=20, pady=(16, 6))
        ctk.CTkLabel(
            hdr_top,
            text="AI Sources & Runtime Configuration",
            font=FONT_TITLE,
            text_color=CLR_TEXT_MAIN,
        ).pack(side="left")

        # Bottom action row packed first with side="bottom" so it is always visible on any display
        footer = ctk.CTkFrame(self, fg_color="transparent")
        footer.pack(fill="x", side="bottom", padx=20, pady=(8, 14))
        ctk.CTkButton(
            footer,
            text="Save Settings",
            font=FONT_SANS_BOLD,
            height=36,
            corner_radius=10,
            fg_color=CLR_BLUE,
            hover_color="#2563eb",
            command=self._save_and_close,
        ).pack(side="right", fill="x", expand=True, padx=(8, 0))
        ctk.CTkButton(
            footer,
            text="Cancel",
            font=FONT_SANS,
            width=100,
            height=36,
            corner_radius=10,
            fg_color=CLR_CARD,
            hover_color=CLR_CARD_HOVER,
            command=self.destroy,
        ).pack(side="left")

        container = ctk.CTkScrollableFrame(self, fg_color="transparent")
        container.pack(fill="both", expand=True, padx=20, pady=4)

        # ── 0. Context Mode, Timeouts & Execution Switches ──
        ctx_box = ctk.CTkFrame(
            container,
            fg_color=CLR_CARD,
            corner_radius=14,
            border_width=1,
            border_color=CLR_BORDER,
        )
        ctx_box.pack(fill="x", pady=8, padx=2)

        ctk.CTkLabel(
            ctx_box,
            text="Context Window Mode, Timeouts & Behavior",
            font=FONT_SANS_BOLD,
            text_color=CLR_CYAN,
        ).pack(anchor="w", padx=14, pady=(12, 6))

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
            wraplength=600,
            justify="left",
        ).pack(anchor="w", padx=14, pady=(0, 10))

        # Row A: Timeouts (cleanly separated from switches so nothing clips!)
        timeout_row = ctk.CTkFrame(ctx_box, fg_color="transparent")
        timeout_row.pack(fill="x", padx=14, pady=(0, 10))

        ctk.CTkLabel(timeout_row, text="Connect Timeout (s):", font=FONT_SANS_SMALL, text_color=CLR_TEXT_MUTED).pack(side="left")
        self.connect_timeout_entry = ctk.CTkEntry(timeout_row, width=76, fg_color=CLR_INPUT, border_color=CLR_BORDER)
        self.connect_timeout_entry.pack(side="left", padx=(8, 22))
        self.connect_timeout_entry.insert(0, str(cfg.get("connect_timeout", 15)))

        ctk.CTkLabel(timeout_row, text="Read / Prefill Timeout (s):", font=FONT_SANS_SMALL, text_color=CLR_TEXT_MUTED).pack(side="left")
        self.read_timeout_entry = ctk.CTkEntry(timeout_row, width=84, fg_color=CLR_INPUT, border_color=CLR_BORDER)
        self.read_timeout_entry.pack(side="left", padx=(8, 0))
        self.read_timeout_entry.insert(0, str(cfg.get("read_timeout", 600)))

        # Row B: Synced Thinking & Critic switches (no clipping, synced with top bar!)
        toggles_row = ctk.CTkFrame(ctx_box, fg_color="transparent")
        toggles_row.pack(fill="x", padx=14, pady=(0, 8))

        self.enable_thinking_var = tk.BooleanVar(value=bool(cfg.get("enable_thinking", True)))
        self.enable_thinking_switch = ctk.CTkSwitch(
            toggles_row,
            text="Enable Thinking Traces",
            variable=self.enable_thinking_var,
            width=210,
            switch_width=36,
            switch_height=18,
            progress_color=CLR_PURPLE,
            font=FONT_SANS_SMALL,
        )
        self.enable_thinking_switch.pack(side="left", padx=(0, 20))

        self.enable_critic_var = tk.BooleanVar(
            value=bool(cfg.get("satisfaction_loop", {}).get("enabled", True))
        )
        self.enable_critic_switch = ctk.CTkSwitch(
            toggles_row,
            text="Enable Critic Verification",
            variable=self.enable_critic_var,
            width=210,
            switch_width=36,
            switch_height=18,
            progress_color=CLR_GREEN,
            font=FONT_SANS_SMALL,
        )
        self.enable_critic_switch.pack(side="left")

        # Row C: Dedicated row for backend thinking-control flag (plenty of horizontal room!)
        think_ctrl_row = ctk.CTkFrame(ctx_box, fg_color="transparent")
        think_ctrl_row.pack(fill="x", padx=14, pady=(0, 12))

        self.send_think_ctrl_var = tk.BooleanVar(value=bool(cfg.get("send_thinking_control", False)))
        self.send_think_ctrl_switch = ctk.CTkSwitch(
            think_ctrl_row,
            text="Send thinking=false flag to OpenAI / Magnitude backends",
            variable=self.send_think_ctrl_var,
            width=420,
            switch_width=36,
            switch_height=18,
            progress_color=CLR_CYAN,
            font=FONT_SANS_SMALL,
        )
        self.send_think_ctrl_switch.pack(anchor="w")

        # ── Provider Cards ──
        self._provider_fields: Dict[str, Dict[str, ctk.CTkBaseClass]] = {}

        self._build_provider_card(
            container,
            provider_id="magnitude",
            title="Magnitude (Remote / Local Server)",
            accent=CLR_AMBER,
            test_btn_text="Test & Fetch Models",
            url_label="Remote IP or Base URL (e.g. 10.30.90.212 or http://10.30.90.212:10100/inference/v1):",
            url_val=get_provider_url(cfg, "magnitude"),
            key_label="Network Access Key (Settings → Network in Magnitude):",
            key_val=cfg.get("magnitude_api_key", ""),
            model_label="Default Model (exact model ID or 'default'):",
            model_val=get_provider_model(cfg, "magnitude"),
        )

        self._build_provider_card(
            container,
            provider_id="openrouter",
            title="OpenRouter Cloud API",
            accent=CLR_GREEN,
            test_btn_text="Test & Fetch Models",
            url_label="Base URL (default https://openrouter.ai/api/v1):",
            url_val=get_provider_url(cfg, "openrouter"),
            key_label="OpenRouter API Key (or set OPENROUTER_API_KEY env var):",
            key_val=cfg.get("openrouter_api_key", ""),
            model_label="Model ID (e.g. openrouter/auto, anthropic/claude-sonnet-4, google/gemini-2.5-flash):",
            model_val=get_provider_model(cfg, "openrouter"),
        )

        self._build_provider_card(
            container,
            provider_id="openai_compatible",
            title="Custom / OpenAI-Compatible API (LM Studio, vLLM, Groq...)",
            accent=CLR_PURPLE,
            test_btn_text="Test & Fetch Models",
            url_label="Base URL (any standard /v1 endpoint):",
            url_val=get_provider_url(cfg, "openai_compatible"),
            key_label="API Key (optional for local servers):",
            key_val=cfg.get("openai_api_key", ""),
            model_label="Model ID:",
            model_val=get_provider_model(cfg, "openai_compatible"),
        )

        self._build_provider_card(
            container,
            provider_id="gemini",
            title="Google Gemini API",
            accent=CLR_BLUE,
            test_btn_text="Test Connection",
            url_label=None,
            url_val=None,
            key_label="Gemini API Key:",
            key_val=cfg.get("gemini_api_key", ""),
            model_label="Model:",
            model_val=get_provider_model(cfg, "gemini"),
        )

        self._build_provider_card(
            container,
            provider_id="ollama",
            title="Local Ollama",
            accent=CLR_CYAN,
            test_btn_text="Test Connection",
            url_label="Endpoint URL:",
            url_val=get_provider_url(cfg, "ollama"),
            key_label=None,
            key_val=None,
            model_label="Model:",
            model_val=get_provider_model(cfg, "ollama"),
        )

    def _build_provider_card(
        self,
        parent,
        *,
        provider_id: str,
        title: str,
        accent: str,
        test_btn_text: str,
        url_label: Optional[str],
        url_val: Optional[str],
        key_label: Optional[str],
        key_val: Optional[str],
        model_label: str,
        model_val: str,
    ) -> None:
        box = ctk.CTkFrame(
            parent,
            fg_color=CLR_CARD,
            corner_radius=14,
            border_width=1,
            border_color=CLR_BORDER,
        )
        box.pack(fill="x", pady=8, padx=2)

        hdr = ctk.CTkFrame(box, fg_color="transparent")
        hdr.pack(fill="x", padx=14, pady=(12, 6))
        ctk.CTkLabel(hdr, text=title, font=FONT_SANS_BOLD, text_color=accent).pack(side="left")
        ctk.CTkButton(
            hdr,
            text=test_btn_text,
            width=142,
            height=26,
            corner_radius=8,
            fg_color=CLR_SURFACE,
            hover_color=CLR_CARD_HOVER,
            command=lambda pid=provider_id: self._test_provider(pid),
        ).pack(side="right")

        fields: Dict[str, ctk.CTkBaseClass] = {}

        if url_label is not None:
            ctk.CTkLabel(box, text=url_label, font=FONT_SANS_SMALL, text_color=CLR_TEXT_MUTED).pack(
                anchor="w", padx=14, pady=(4, 2)
            )
            url_entry = ctk.CTkEntry(box, fg_color=CLR_INPUT, border_color=CLR_BORDER)
            url_entry.pack(fill="x", padx=14, pady=2)
            url_entry.insert(0, url_val or "")
            fields["url"] = url_entry

        if key_label is not None:
            ctk.CTkLabel(box, text=key_label, font=FONT_SANS_SMALL, text_color=CLR_TEXT_MUTED).pack(
                anchor="w", padx=14, pady=(6, 2)
            )
            key_entry = ctk.CTkEntry(box, show="•", fg_color=CLR_INPUT, border_color=CLR_BORDER)
            key_entry.pack(fill="x", padx=14, pady=2)
            key_entry.insert(0, key_val or "")
            fields["key"] = key_entry

        ctk.CTkLabel(box, text=model_label, font=FONT_SANS_SMALL, text_color=CLR_TEXT_MUTED).pack(
            anchor="w", padx=14, pady=(6, 2)
        )
        model_entry = ctk.CTkEntry(box, fg_color=CLR_INPUT, border_color=CLR_BORDER)
        model_entry.pack(fill="x", padx=14, pady=(2, 8))
        model_entry.insert(0, model_val or "")
        fields["model"] = model_entry

        status_lbl = ctk.CTkLabel(box, text="", font=FONT_MONO_SMALL, wraplength=600, justify="left")
        status_lbl.pack(padx=14, pady=(0, 8), anchor="w")
        fields["status"] = status_lbl

        self._provider_fields[provider_id] = fields

    def _collect_provider_into_cfg(self, provider_id: str, cfg: Dict, normalize_entry: bool = False) -> None:
        fields = self._provider_fields[provider_id]
        if "url" in fields:
            raw_url = fields["url"].get().strip()
            norm_url = set_provider_url(cfg, provider_id, raw_url)
            if normalize_entry and raw_url:
                fields["url"].delete(0, "end")
                fields["url"].insert(0, norm_url)

        key_map = {
            "magnitude": "magnitude_api_key",
            "openrouter": "openrouter_api_key",
            "openai_compatible": "openai_api_key",
            "gemini": "gemini_api_key",
        }
        if "key" in fields and provider_id in key_map:
            cfg[key_map[provider_id]] = fields["key"].get().strip()

        model_map = {
            "magnitude": ("magnitude_model", "default"),
            "openrouter": ("openrouter_model", "openrouter/auto"),
            "openai_compatible": ("lm_model", "local-model"),
            "gemini": ("gemini_model", "gemini-2.5-flash"),
            "ollama": ("ollama_model", "gemma4-e4b-64k:latest"),
        }
        m_key, fallback = model_map[provider_id]
        m_val = fields["model"].get().strip() or fallback
        cfg[m_key] = m_val

    def _test_provider(self, provider_id: str) -> None:
        cfg = load_config()
        self._collect_provider_into_cfg(provider_id, cfg, normalize_entry=True)
        try:
            cfg["connect_timeout"] = max(2.0, float(self.connect_timeout_entry.get().strip() or 15))
        except ValueError:
            pass

        lbl = self._provider_fields[provider_id]["status"]
        lbl.configure(text="Connecting...", text_color=CLR_CYAN)

        def run() -> None:
            try:
                provider = get_provider(provider_id, cfg)
                res = provider.test_connection()
                if res.get("ok"):
                    models = res.get("models") or []
                    preview = f" — Models: {', '.join(models[:4])}{'...' if len(models) > 4 else ''}" if models else ""
                    text = f"✓ {res.get('message')}{preview}"
                    color = CLR_GREEN
                else:
                    text = f"✗ {res.get('message')}"
                    color = CLR_RED
            except Exception as exc:
                text = f"✗ Error: {exc}"
                color = CLR_RED

            def update_label() -> None:
                if self.winfo_exists() and lbl.winfo_exists():
                    lbl.configure(text=text, text_color=color)

            self.after(0, update_label)

        threading.Thread(target=run, daemon=True).start()

    def _save_and_close(self) -> None:
        cfg = load_config()
        ctx_mode = CONTEXT_LABEL_TO_ID.get(self.ctx_mode_seg.get(), "normal")
        apply_context_mode(cfg, ctx_mode)

        try:
            cfg["connect_timeout"] = max(2, int(float(self.connect_timeout_entry.get().strip() or 15)))
        except ValueError:
            cfg["connect_timeout"] = 15
        try:
            cfg["read_timeout"] = max(30, int(float(self.read_timeout_entry.get().strip() or 600)))
        except ValueError:
            cfg["read_timeout"] = 600

        cfg["enable_thinking"] = bool(self.enable_thinking_var.get())
        sat_cfg = dict(cfg.get("satisfaction_loop") or {})
        sat_cfg["enabled"] = bool(self.enable_critic_var.get())
        cfg["satisfaction_loop"] = sat_cfg
        cfg["send_thinking_control"] = bool(self.send_think_ctrl_var.get())

        for pid in self._provider_fields:
            self._collect_provider_into_cfg(pid, cfg, normalize_entry=False)

        active_prov = self.engine.provider_name or cfg.get("provider", "ollama")
        sync_active_model(cfg, active_prov)
        save_config(cfg)

        self.on_save()
        self.destroy()


class MemoryDialog(ctk.CTkToplevel):
    """Modal viewer and manager for Long-Term Project Memory (SQLite RAG)."""

    def __init__(self, parent, engine: AgentEngine):
        super().__init__(parent)
        self.engine = engine
        self.title("Long-Term Project Memory (RAG)")
        self.geometry("640x560")
        self.minsize(520, 400)
        self.configure(fg_color=CLR_BG)
        self.transient(parent)
        self.grab_set()

        self._build_ui()
        self._load_memories()

    def _build_ui(self) -> None:
        hdr = ctk.CTkFrame(self, fg_color="transparent")
        hdr.pack(fill="x", padx=16, pady=(16, 8))
        ctk.CTkLabel(hdr, text="Indexed Long-Term Memories", font=FONT_TITLE, text_color=CLR_PURPLE).pack(side="left")

        ctk.CTkButton(
            hdr,
            text="Clear Memories",
            width=116,
            height=28,
            corner_radius=8,
            fg_color="#371b1d",
            hover_color="#542327",
            text_color=CLR_RED,
            command=self._clear_all,
        ).pack(side="right")

        self.list_frame = ctk.CTkScrollableFrame(self, fg_color="transparent")
        self.list_frame.pack(fill="both", expand=True, padx=16, pady=8)

    def _load_memories(self) -> None:
        for widget in self.list_frame.winfo_children():
            widget.destroy()

        root = self.engine.workspace_roots[0] if self.engine.workspace_roots else None
        memories = self.engine.memory_store.list_memories(project_path=root)

        if not memories:
            ctk.CTkLabel(
                self.list_frame,
                text=(
                    "No memories indexed yet.\n\n"
                    "Memories are automatically recorded when the agent discovers\n"
                    "architecture patterns, solves bugs, or reaches task goals."
                ),
                font=FONT_SANS,
                text_color=CLR_TEXT_MUTED,
                justify="center",
            ).pack(pady=40)
            return

        for m in memories:
            card = ctk.CTkFrame(
                self.list_frame,
                fg_color=CLR_CARD,
                corner_radius=10,
                border_width=1,
                border_color=CLR_BORDER,
            )
            card.pack(fill="x", pady=4, padx=2)

            chdr = ctk.CTkFrame(card, fg_color="transparent")
            chdr.pack(fill="x", padx=10, pady=(8, 2))

            cat = m.get("category", "info").upper()
            ctk.CTkLabel(chdr, text=cat, font=FONT_MONO_SMALL, text_color=CLR_PURPLE).pack(side="left")

            mem_id = m.get("id")
            ctk.CTkButton(
                chdr,
                text="Delete",
                width=54,
                height=22,
                corner_radius=6,
                fg_color="transparent",
                hover_color=CLR_CARD_HOVER,
                text_color=CLR_RED,
                command=lambda mid=mem_id: self._delete_mem(mid),
            ).pack(side="right")

            ctk.CTkLabel(
                card,
                text=m.get("content", ""),
                font=FONT_SANS,
                text_color=CLR_TEXT_MAIN,
                wraplength=540,
                justify="left",
            ).pack(padx=10, pady=(2, 8), anchor="w")

    def _delete_mem(self, mem_id: str) -> None:
        self.engine.memory_store.delete_memory(mem_id)
        self._load_memories()

    def _clear_all(self) -> None:
        if messagebox.askyesno("Confirm Clear", "Clear all long-term memories for this workspace?"):
            root = self.engine.workspace_roots[0] if self.engine.workspace_roots else None
            self.engine.memory_store.clear_memories(project_path=root)
            self._load_memories()


class ScratchpadDialog(ctk.CTkToplevel):
    """Modal viewer for the active scratchpad markdown file."""

    def __init__(self, parent, content: str):
        super().__init__(parent)
        self.title("Active Scratchpad State")
        self.geometry("600x620")
        self.minsize(480, 420)
        self.configure(fg_color=CLR_BG)
        self.transient(parent)

        txt = ctk.CTkTextbox(self, font=FONT_MONO, fg_color=CLR_SURFACE, wrap="word")
        txt.pack(fill="both", expand=True, padx=14, pady=14)
        txt.insert("1.0", content)
        txt.configure(state="disabled")
