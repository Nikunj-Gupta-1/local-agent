"""
gui/app.py
──────────
Native Desktop GUI controller for Local Agent.
Built with CustomTkinter using modular theme, dialog, and chat-feed components,
responsive non-overlapping header/control bars, live Thinking & Critic switches,
context-mode switching, and unified multi-provider support.
"""

from __future__ import annotations

import sys
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, simpledialog
from typing import Dict, List, Optional

import customtkinter as ctk

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.config import (
    PROVIDER_DISPLAY_LIST,
    PROVIDER_DISPLAY_TO_ID,
    PROVIDER_ID_TO_DISPLAY,
    PROVIDER_SPECS,
    apply_context_mode,
    get_provider_url,
    get_saved_models,
    load_config,
    normalize_provider_id,
    save_config,
    set_provider_model,
    set_provider_url,
)
from core.engine import AgentEngine
from gui.chat_widgets import ChatFeed
from gui.dialogs import MemoryDialog, ScratchpadDialog, SettingsDialog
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
    CLR_SUBBAR,
    CLR_SURFACE,
    CLR_TEXT_MUTED,
    CONTEXT_ID_TO_LABEL,
    CONTEXT_LABEL_TO_ID,
    CONTEXT_SEG_LABELS,
    FONT_MONO_SMALL,
    FONT_SANS,
    FONT_SANS_BOLD,
    FONT_SANS_SMALL,
    configure_appearance,
)
from tools.files import list_dir

configure_appearance()


def _truncate_label(text: str, max_len: int = 18) -> str:
    cleaned = (text or "").strip() or "workspace"
    return cleaned if len(cleaned) <= max_len else cleaned[: max_len - 1] + "…"


class LocalAgentApp(ctk.CTk):
    def __init__(self):
        super().__init__()

        self.title("Local Agent · Multi-Model Desktop Workspace")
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
        self.protocol("WM_DELETE_WINDOW", self._on_close)

    # ── Top Header Bar ────────────────────────────────────────────────────────

    def _build_header(self) -> None:
        self.header = ctk.CTkFrame(self, height=52, fg_color=CLR_SURFACE, corner_radius=0)
        self.header.pack(fill="x", side="top")
        self.header.grid_columnconfigure(0, weight=1)
        self.header.grid_columnconfigure(1, weight=0)

        left_group = ctk.CTkFrame(self.header, fg_color="transparent")
        left_group.grid(row=0, column=0, sticky="ew", padx=(14, 8), pady=10)
        left_group.grid_columnconfigure(2, weight=1)

        right_group = ctk.CTkFrame(self.header, fg_color="transparent")
        right_group.grid(row=0, column=1, sticky="e", padx=(8, 14), pady=10)

        # Left: Workspace Folder + Provider + Flexible Model Picker + Refresh
        root_path = self.engine.workspace_roots[0] if self.engine.workspace_roots else "project"
        folder_name = _truncate_label(Path(root_path).name or "workspace", max_len=16)

        self.folder_btn = ctk.CTkButton(
            left_group,
            text=f"📁 {folder_name}",
            font=FONT_SANS_BOLD,
            width=124,
            height=30,
            corner_radius=15,
            fg_color=CLR_CARD,
            hover_color=CLR_CARD_HOVER,
            command=self._choose_workspace_folder,
        )
        self.folder_btn.grid(row=0, column=0, sticky="w", padx=(0, 8))

        cur_prov = normalize_provider_id(self.engine.provider_name)
        self.prov_select = ctk.CTkOptionMenu(
            left_group,
            values=PROVIDER_DISPLAY_LIST,
            font=FONT_SANS_BOLD,
            height=30,
            width=142,
            corner_radius=10,
            fg_color=CLR_CARD,
            button_color=CLR_CARD_HOVER,
            command=self._on_provider_change,
        )
        self.prov_select.set(PROVIDER_ID_TO_DISPLAY.get(cur_prov, "Local Ollama"))
        self.prov_select.grid(row=0, column=1, sticky="w", padx=(0, 6))

        initial_models = get_saved_models(self.config, cur_prov, self._discovered_models.get(cur_prov))
        self.model_select = ctk.CTkComboBox(
            left_group,
            values=initial_models,
            font=FONT_SANS,
            height=30,
            width=180,
            corner_radius=10,
            fg_color=CLR_INPUT,
            border_color=CLR_BORDER,
            command=self._on_model_change,
        )
        self.model_select.set(initial_models[0])
        self.model_select.grid(row=0, column=2, sticky="ew", padx=(0, 4))
        if hasattr(self.model_select, "_entry"):
            self.model_select._entry.bind("<Return>", lambda _e: self._on_model_change(self.model_select.get()))

        self.refresh_models_btn = ctk.CTkButton(
            left_group,
            text="↻",
            font=FONT_SANS_BOLD,
            width=30,
            height=30,
            corner_radius=10,
            fg_color=CLR_CARD,
            hover_color=CLR_CARD_HOVER,
            command=self._connect_and_fetch_models,
        )
        self.refresh_models_btn.grid(row=0, column=3, sticky="e")

        # Right: Safety Mode + Memory + Plan + Settings
        self.safety_seg = ctk.CTkSegmentedButton(
            right_group,
            values=["Safe", "Auto", "Strict"],
            height=28,
            corner_radius=14,
            command=self._on_safety_mode_change,
        )
        safe_val = str(self.config.get("safety_mode", "safe")).strip().lower()
        if safe_val not in ("safe", "auto", "strict"):
            safe_val = "safe"
        self.safety_seg.set(safe_val.capitalize())
        self.safety_seg.pack(side="left", padx=(0, 8))

        self.memory_btn = ctk.CTkButton(
            right_group,
            text="🧠 Memory",
            width=84,
            height=30,
            corner_radius=10,
            fg_color=CLR_CARD,
            hover_color=CLR_CARD_HOVER,
            command=self._open_memory,
        )
        self.memory_btn.pack(side="left", padx=3)

        self.plan_btn = ctk.CTkButton(
            right_group,
            text="📋 Plan",
            width=68,
            height=30,
            corner_radius=10,
            fg_color=CLR_CARD,
            hover_color=CLR_CARD_HOVER,
            command=self._open_scratchpad,
        )
        self.plan_btn.pack(side="left", padx=3)

        self.settings_btn = ctk.CTkButton(
            right_group,
            text="⚙ Settings",
            width=86,
            height=30,
            corner_radius=10,
            fg_color=CLR_CARD,
            hover_color=CLR_CARD_HOVER,
            command=self._open_settings,
        )
        self.settings_btn.pack(side="left", padx=(3, 0))

    # ── Control Bar (3-column Grid: zero clipping or switch collision at any width) ──

    def _build_control_bar(self) -> None:
        self.control_bar = ctk.CTkFrame(
            self,
            height=46,
            fg_color=CLR_SUBBAR,
            corner_radius=0,
            border_width=1,
            border_color=CLR_BORDER,
        )
        self.control_bar.pack(fill="x", side="top")
        self.control_bar.grid_columnconfigure(0, weight=0)
        self.control_bar.grid_columnconfigure(1, weight=1)
        self.control_bar.grid_columnconfigure(2, weight=0)

        # Col 0: Context Mode selector
        ctx_group = ctk.CTkFrame(self.control_bar, fg_color="transparent")
        ctx_group.grid(row=0, column=0, sticky="w", padx=(14, 10), pady=7)

        ctk.CTkLabel(
            ctx_group,
            text="Context:",
            font=FONT_SANS_SMALL,
            text_color=CLR_TEXT_MUTED,
        ).pack(side="left", padx=(0, 6))

        cur_ctx_id = self.engine.get_effective_context_mode()
        self.context_seg = ctk.CTkSegmentedButton(
            ctx_group,
            values=CONTEXT_SEG_LABELS,
            height=26,
            corner_radius=10,
            font=FONT_SANS_SMALL,
            command=self._on_context_mode_change,
        )
        self.context_seg.set(CONTEXT_ID_TO_LABEL.get(cur_ctx_id, "Normal 64k"))
        self.context_seg.pack(side="left")

        # Col 1: Flexible Endpoint Host / URL bar + Connect button + compact connection dot
        endpoint_group = ctk.CTkFrame(self.control_bar, fg_color="transparent")
        endpoint_group.grid(row=0, column=1, sticky="ew", padx=6, pady=7)
        endpoint_group.grid_columnconfigure(1, weight=1)

        self.endpoint_label = ctk.CTkLabel(
            endpoint_group,
            text="Host / URL:",
            font=FONT_SANS_SMALL,
            text_color=CLR_TEXT_MUTED,
        )
        self.endpoint_label.grid(row=0, column=0, sticky="w", padx=(0, 6))

        self.endpoint_entry = ctk.CTkEntry(
            endpoint_group,
            height=28,
            font=FONT_MONO_SMALL,
            fg_color=CLR_INPUT,
            border_color=CLR_BORDER,
            placeholder_text="10.30.90.212 or https://openrouter.ai/api/v1",
        )
        self.endpoint_entry.grid(row=0, column=1, sticky="ew", padx=(0, 6))
        self.endpoint_entry.bind("<Return>", lambda _e: self._connect_and_fetch_models())

        self.connect_btn = ctk.CTkButton(
            endpoint_group,
            text="⚡ Connect",
            font=FONT_SANS_SMALL,
            width=84,
            height=28,
            corner_radius=8,
            fg_color=CLR_CARD,
            hover_color=CLR_CARD_HOVER,
            command=self._connect_and_fetch_models,
        )
        self.connect_btn.grid(row=0, column=2, sticky="e", padx=(0, 6))

        self.conn_badge = ctk.CTkLabel(
            endpoint_group,
            text="",
            width=84,
            anchor="w",
            font=FONT_MONO_SMALL,
            text_color=CLR_TEXT_MUTED,
        )
        self.conn_badge.grid(row=0, column=3, sticky="e")

        # Col 2: Dedicated right-pinned switches (guaranteed unclipped at >=1040px)
        toggles_group = ctk.CTkFrame(self.control_bar, fg_color="transparent")
        toggles_group.grid(row=0, column=2, sticky="e", padx=(10, 14), pady=7)

        self.thinking_var = tk.BooleanVar(value=bool(self.config.get("enable_thinking", True)))
        self.thinking_switch = ctk.CTkSwitch(
            toggles_group,
            text="Thinking",
            variable=self.thinking_var,
            width=102,
            switch_width=34,
            switch_height=18,
            progress_color=CLR_PURPLE,
            font=FONT_SANS_SMALL,
            command=self._on_quick_toggles_change,
        )
        self.thinking_switch.pack(side="left", padx=(0, 10))

        self.critic_var = tk.BooleanVar(
            value=bool(self.config.get("satisfaction_loop", {}).get("enabled", True))
        )
        self.critic_switch = ctk.CTkSwitch(
            toggles_group,
            text="Critic",
            variable=self.critic_var,
            width=84,
            switch_width=34,
            switch_height=18,
            progress_color=CLR_GREEN,
            font=FONT_SANS_SMALL,
            command=self._on_quick_toggles_change,
        )
        self.critic_switch.pack(side="left")

    # ── Main Body (Sidebar + Chat Feed + Input Composer) ──────────────────────

    def _build_body(self) -> None:
        self.body = ctk.CTkFrame(self, fg_color="transparent")
        self.body.pack(fill="both", expand=True)

        # Left Sidebar
        self.sidebar = ctk.CTkFrame(self.body, width=240, fg_color=CLR_SURFACE, corner_radius=12)
        self.sidebar.pack(side="left", fill="y", padx=(12, 6), pady=10)
        self.sidebar.pack_propagate(False)

        ctk.CTkButton(
            self.sidebar,
            text="+ New Session",
            font=FONT_SANS_BOLD,
            height=32,
            corner_radius=10,
            fg_color=CLR_CARD,
            hover_color=CLR_CARD_HOVER,
            command=self._reset_session,
        ).pack(fill="x", padx=10, pady=(12, 8))

        files_hdr = ctk.CTkFrame(self.sidebar, fg_color="transparent")
        files_hdr.pack(fill="x", padx=12, pady=(8, 4))
        ctk.CTkLabel(files_hdr, text="WORKSPACE FILES", font=FONT_MONO_SMALL, text_color=CLR_TEXT_MUTED).pack(
            side="left"
        )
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

        # Center: Chat Feed & Composer
        self.main_content = ctk.CTkFrame(self.body, fg_color="transparent")
        self.main_content.pack(side="left", fill="both", expand=True, padx=(6, 12), pady=10)

        self.messages_scroll = ctk.CTkScrollableFrame(self.main_content, fg_color="transparent")
        self.messages_scroll.pack(fill="both", expand=True)

        self.chat_feed = ChatFeed(
            scroll_frame=self.messages_scroll,
            root_window=self,
            on_submit_hitl=self.engine.submit_user_response,
            is_thinking_enabled=lambda: bool(self.thinking_var.get()),
        )

        # Bottom Input Composer
        self.input_card = ctk.CTkFrame(
            self.main_content,
            height=84,
            fg_color=CLR_CARD,
            corner_radius=18,
            border_width=1,
            border_color=CLR_BORDER,
        )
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

    def _build_footer(self) -> None:
        self.footer = ctk.CTkFrame(self, height=26, fg_color=CLR_SURFACE, corner_radius=0)
        self.footer.pack(fill="x", side="bottom")

        self.footer_left = ctk.CTkLabel(self.footer, text="", font=FONT_MONO_SMALL, text_color=CLR_TEXT_MUTED)
        self.footer_left.pack(side="left", padx=14, pady=3)

        self.footer_right = ctk.CTkLabel(self.footer, text="Idle", font=FONT_MONO_SMALL, text_color=CLR_CYAN)
        self.footer_right.pack(side="right", padx=14, pady=3)

    # ── Status & Sync Helpers ─────────────────────────────────────────────────

    def _update_footer_status(self, state_text: Optional[str] = None) -> None:
        if not self.winfo_exists():
            return
        prov = PROVIDER_ID_TO_DISPLAY.get(self.engine.provider_name, self.engine.provider_name)
        model = getattr(self.engine.provider, "model", "") or self.model_select.get()
        profile = self.engine._active_context_profile()
        url = getattr(self.engine.provider, "url", "")
        host_part = f" · {url}" if url else ""
        t_flag = "T:on" if self.thinking_var.get() else "T:off"
        c_flag = "C:on" if self.critic_var.get() else "C:off"
        self.footer_left.configure(text=f"● {prov} · {model} · {profile['label']} · {t_flag} {c_flag}{host_part}")
        if state_text is not None:
            color = (
                CLR_AMBER
                if ("Waiting" in state_text or "Compacted" in state_text or "Interrupted" in state_text)
                else (
                    CLR_RED
                    if ("Error" in state_text or "error" in state_text)
                    else (CLR_GREEN if state_text == "Idle" else CLR_CYAN)
                )
            )
            self.footer_right.configure(text=state_text, text_color=color)

    def _sync_endpoint_bar(self) -> None:
        prov = normalize_provider_id(self.engine.provider_name)
        spec = PROVIDER_SPECS[prov]

        self.endpoint_entry.configure(state="normal")
        self.endpoint_entry.delete(0, "end")
        self.endpoint_label.configure(text=spec["url_label"])
        self.endpoint_entry.insert(0, get_provider_url(self.config, prov))
        if not spec["editable_endpoint"]:
            self.endpoint_entry.configure(state="disabled")
        self.connect_btn.configure(state="normal", text=spec["connect_label"])

    def _apply_endpoint_entry_if_changed(self) -> bool:
        prov = normalize_provider_id(self.engine.provider_name)
        spec = PROVIDER_SPECS[prov]
        if not spec["editable_endpoint"] or str(self.endpoint_entry.cget("state")) != "normal":
            return False
        raw_url = self.endpoint_entry.get().strip()
        if not raw_url:
            return False
        prev = get_provider_url(self.config, prov)
        norm = set_provider_url(self.config, prov, raw_url)
        self.endpoint_entry.delete(0, "end")
        self.endpoint_entry.insert(0, norm)
        return norm != prev

    def _update_file_list(self) -> None:
        for w in self.files_box.winfo_children():
            w.destroy()
        root = self.engine.workspace_roots[0] if self.engine.workspace_roots else "."
        res = list_dir(root, self.engine.workspace_roots, max_entries=50)
        if res.get("ok"):
            for entry in res.get("entries", [])[:40]:
                icon = "📁" if entry["type"] == "dir" else "📄"
                ctk.CTkLabel(
                    self.files_box,
                    text=f"{icon} {entry['name']}",
                    font=FONT_MONO_SMALL,
                    text_color=CLR_TEXT_MUTED,
                ).pack(anchor="w", padx=4, pady=1)

    # ── UI Callbacks ──────────────────────────────────────────────────────────

    def _on_close(self) -> None:
        self.engine.interrupt()
        self.destroy()

    def _on_enter_press(self, event):
        if not (event.state & 0x1):
            self._send_prompt()
            return "break"
        return None

    def _choose_workspace_folder(self) -> None:
        initial = self.engine.workspace_roots[0] if self.engine.workspace_roots else "."
        new_dir = filedialog.askdirectory(initialdir=initial, title="Select Project Workspace")
        if new_dir:
            self.engine.set_workspace_root(new_dir)
            self.config["workspace_roots"] = [new_dir]
            save_config(self.config)
            self.folder_btn.configure(text=f"📁 {_truncate_label(Path(new_dir).name, 16)}")
            self._update_file_list()

    def _connect_and_fetch_models(self) -> None:
        prov = normalize_provider_id(self.engine.provider_name)
        self._apply_endpoint_entry_if_changed()
        self.engine.set_provider(prov, self.config)
        self._on_model_change(self.model_select.get(), persist=False)
        save_config(self.config)

        self.conn_badge.configure(text="● Checking…", text_color=CLR_CYAN)
        self._update_footer_status("Checking connection...")

        def run() -> None:
            try:
                res = self.engine.provider.test_connection()
                ok_flag = bool(res.get("ok"))
                models = res.get("models") or []
                msg = res.get("message", "")

                def apply_ui() -> None:
                    if not self.winfo_exists():
                        return
                    if ok_flag:
                        if models:
                            self._discovered_models[prov] = models
                            cur = self.model_select.get().strip()
                            all_vals = get_saved_models(self.config, prov, models)
                            self.model_select.configure(values=all_vals)
                            if (not cur or cur in ("default", "local-model")) and models:
                                self.model_select.set(models[0])
                                self._on_model_change(models[0])
                        self.conn_badge.configure(
                            text=f"● {len(models)} mod" if len(models) != 1 else "● 1 model",
                            text_color=CLR_GREEN,
                        )
                        self._update_footer_status("Idle")
                    else:
                        self.conn_badge.configure(text="● Offline", text_color=CLR_RED)
                        short_err = msg[:56] + ("…" if len(msg) > 56 else "")
                        self._update_footer_status(f"Error: {short_err}")

                self.after(0, apply_ui)
            except Exception as exc:
                self.after(
                    0,
                    lambda: (
                        self.winfo_exists()
                        and (
                            self.conn_badge.configure(text="● Error", text_color=CLR_RED),
                            self._update_footer_status(f"Error: {str(exc)[:48]}"),
                        )
                    ),
                )

        threading.Thread(target=run, daemon=True).start()

    def _on_context_mode_change(self, label: str) -> None:
        mode_id = CONTEXT_LABEL_TO_ID.get(label, "normal")
        apply_context_mode(self.config, mode_id)
        self.engine.set_context_mode(mode_id)
        save_config(self.config)
        self._update_footer_status()

    def _on_quick_toggles_change(self) -> None:
        thinking_on = bool(self.thinking_var.get())
        critic_on = bool(self.critic_var.get())

        self.config["enable_thinking"] = thinking_on
        self.engine.config["enable_thinking"] = thinking_on

        sat_cfg = dict(self.config.get("satisfaction_loop") or {})
        sat_cfg["enabled"] = critic_on
        self.config["satisfaction_loop"] = sat_cfg
        self.engine.config["satisfaction_loop"] = sat_cfg

        save_config(self.config)
        self._update_footer_status()

    def _on_model_change(self, choice: str, persist: bool = True) -> None:
        model_name = (choice or "").strip()
        if not model_name:
            return
        prov = normalize_provider_id(self.engine.provider_name)
        cleaned = set_provider_model(self.config, prov, model_name, remember=True)
        vals = get_saved_models(self.config, prov, self._discovered_models.get(prov))
        self.model_select.configure(values=vals)
        self.engine.config["model"] = cleaned
        self.engine.provider.model = cleaned
        if persist:
            save_config(self.config)
        self._update_footer_status()

    def _on_provider_change(self, choice: str) -> None:
        prov = PROVIDER_DISPLAY_TO_ID.get(choice, "ollama")
        self.config["provider"] = prov
        self.engine.set_provider(prov, self.config)

        vals = get_saved_models(self.config, prov, self._discovered_models.get(prov))
        self.model_select.configure(values=vals)
        self.model_select.set(vals[0])
        self._on_model_change(vals[0], persist=False)
        self._sync_endpoint_bar()
        self.conn_badge.configure(text="", text_color=CLR_TEXT_MUTED)
        save_config(self.config)
        self._update_footer_status("Idle")

    def _on_safety_mode_change(self, mode: str) -> None:
        norm = mode.lower()
        self.engine.set_safety_mode(norm)
        self.config["safety_mode"] = norm
        save_config(self.config)

    def _open_settings(self) -> None:
        SettingsDialog(self, self.engine, on_save_callback=self._reload_settings)

    def _reload_settings(self) -> None:
        self.config = load_config()
        self.engine.config = self.config
        prov = normalize_provider_id(self.config.get("provider", self.engine.provider_name or "ollama"))
        self.engine.set_provider(prov, self.config)
        if self.config.get("context_mode"):
            self.engine.set_context_mode(self.config["context_mode"])

        self.prov_select.set(PROVIDER_ID_TO_DISPLAY.get(prov, "Local Ollama"))
        self.context_seg.set(CONTEXT_ID_TO_LABEL.get(self.engine.get_effective_context_mode(), "Normal 64k"))

        vals = get_saved_models(self.config, prov, self._discovered_models.get(prov))
        self.model_select.configure(values=vals)
        self.model_select.set(vals[0])
        self.engine.provider.model = vals[0]

        self.thinking_var.set(bool(self.config.get("enable_thinking", True)))
        self.critic_var.set(bool(self.config.get("satisfaction_loop", {}).get("enabled", True)))
        self._sync_endpoint_bar()
        self._update_footer_status("Idle")

    def _open_memory(self) -> None:
        MemoryDialog(self, self.engine)

    def _open_scratchpad(self) -> None:
        sp_path = self.engine.scratchpad.path
        if sp_path.exists():
            ScratchpadDialog(self, sp_path.read_text(encoding="utf-8"))
        else:
            messagebox.showinfo("Scratchpad", "Scratchpad is currently empty. Run a task to initialize the plan.")

    def _reset_session(self) -> None:
        self.engine.reset_session()
        self.chat_feed.clear()
        self._update_footer_status("Idle")

    def _interrupt_agent(self) -> None:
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

    # ── Prompt Execution & Event Dispatch ─────────────────────────────────────

    def _send_prompt(self) -> None:
        text = self.input_entry.get("1.0", "end").strip()
        if not text or self.is_executing:
            return

        if self._apply_endpoint_entry_if_changed():
            self.engine.set_provider(self.engine.provider_name, self.config)
        self._on_model_change(self.model_select.get())

        self.input_entry.delete("1.0", "end")
        agent_frame = self.chat_feed.start_turn(text)

        self.is_executing = True
        self.stop_btn.pack(side="left")
        self._update_footer_status("Running...")

        threading.Thread(target=self._run_agent_thread, args=(text, agent_frame), daemon=True).start()

    def _run_agent_thread(self, prompt: str, container: ctk.CTkFrame) -> None:
        try:
            for event in self.engine.execute_stream(prompt):
                ev_type = event.get("type")

                if ev_type == "memory_recalled":
                    self.after(0, self.chat_feed.render_memory_pill, container, event.get("items", []))
                elif ev_type == "route_selected":
                    self.after(0, self.chat_feed.render_route_pill, container, event.get("route", "DIRECT"))
                elif ev_type == "planner_start":
                    self.after(0, self._update_footer_status, "Planning task...")
                elif ev_type == "status":
                    msg = event.get("message", "")
                    self.after(0, self.chat_feed.render_status_card, container, msg)
                    self.after(0, self._update_footer_status, msg[:48])
                elif ev_type == "interrupted":
                    msg = event.get("message", "Execution interrupted.")
                    self.after(0, self.chat_feed.render_interrupted_card, container, msg)
                    self.after(0, self._update_footer_status, "Interrupted")
                elif ev_type == "error":
                    err_text = event.get("error", "An unexpected error occurred.")
                    self.after(0, self.chat_feed.render_error_card, container, err_text)
                    self.after(0, self._update_footer_status, "Error")
                elif ev_type == "plan_created":
                    self.after(
                        0,
                        self.chat_feed.render_plan_card,
                        container,
                        event.get("subtasks", []),
                        event.get("complexity", "medium"),
                    )
                elif ev_type == "plan_approval_required":
                    self.after(
                        0,
                        self.chat_feed.render_plan_approval_card,
                        container,
                        event.get("action_id", ""),
                        event.get("subtasks", []),
                    )
                elif ev_type == "plan_updated":
                    self.after(
                        0,
                        self.chat_feed.render_plan_updated_card,
                        container,
                        event.get("subtasks", []),
                        event.get("reason", "Adapted plan"),
                    )
                elif ev_type == "subtask_start":
                    st = event.get("subtask", {})
                    self.after(0, self.chat_feed.render_subtask_banner, container, st)
                    self.after(0, self._update_footer_status, f"Sub-task [{st.get('id')}]: {str(st.get('title', ''))[:32]}")
                elif ev_type == "agent_message":
                    self.after(
                        0,
                        self.chat_feed.render_agent_msg_card,
                        container,
                        event.get("sender", ""),
                        event.get("recipient", ""),
                        event.get("message_type", ""),
                        event.get("summary", ""),
                    )
                elif ev_type == "subtask_evaluated":
                    self.after(
                        0,
                        self.chat_feed.render_eval_card,
                        container,
                        event.get("subtask_id"),
                        event.get("satisfied", True),
                        event.get("reason", ""),
                    )
                elif ev_type == "thinking":
                    self.after(0, self.chat_feed.append_thinking, container, event.get("content", ""))
                    self.after(0, self._update_footer_status, "Thinking...")
                elif ev_type == "token":
                    self.after(0, self.chat_feed.append_text, container, event.get("content", ""))
                    self.after(0, self._update_footer_status, "Streaming response...")
                elif ev_type == "tool_executing":
                    self.after(0, self._update_footer_status, f"Running {event.get('name', 'tool')}...")
                elif ev_type == "tool_approval_required":
                    self.after(
                        0,
                        self.chat_feed.render_approval_card,
                        container,
                        event.get("action_id", ""),
                        event.get("name", ""),
                        event.get("args", {}),
                    )
                elif ev_type == "ask_user":
                    self.after(
                        0,
                        self.chat_feed.render_ask_user_card,
                        container,
                        event.get("action_id", ""),
                        event.get("question", ""),
                    )
                elif ev_type == "tool_result":
                    self.after(
                        0,
                        self.chat_feed.render_tool_result,
                        container,
                        event.get("name", ""),
                        event.get("result", {}),
                    )
        except Exception as exc:
            import traceback

            traceback.print_exc()
            err_msg = f"Unexpected agent runtime error: {type(exc).__name__}: {exc}"
            self.after(0, self.chat_feed.render_error_card, container, err_msg)
            self.after(0, self._update_footer_status, "Runtime error")
        finally:
            self.after(0, self._on_finish_execution)

    def _on_finish_execution(self) -> None:
        if not self.winfo_exists():
            return
        self.is_executing = False
        self.stop_btn.pack_forget()
        self._update_file_list()
        self._update_footer_status("Idle")


def launch_gui() -> None:
    app = LocalAgentApp()
    app.mainloop()


if __name__ == "__main__":
    launch_gui()
