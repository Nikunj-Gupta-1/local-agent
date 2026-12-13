"""
gui/chat_widgets.py
───────────────────
Reusable chat feed & event card renderers for the Local Agent Desktop GUI.
Separates message/card visual presentation from application orchestration logic.
"""

from __future__ import annotations

import json
from typing import Any, Callable, Dict, List

import customtkinter as ctk

from gui.theme import (
    CLR_AMBER,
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
    FONT_MONO_SMALL,
    FONT_SANS,
    FONT_SANS_BOLD,
    FONT_SANS_SMALL,
    FONT_TITLE,
)


def auto_resize_textbox(box: ctk.CTkTextbox, min_h: int = 64, max_h: int = 420, line_px: int = 20) -> None:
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


class ChatFeed:
    """Manages rendering of user messages and streaming AgentEngine event cards."""

    def __init__(
        self,
        scroll_frame: ctk.CTkScrollableFrame,
        root_window: ctk.CTk,
        on_submit_hitl: Callable[[str, Dict[str, Any]], None],
        is_thinking_enabled: Callable[[], bool],
    ):
        self.scroll = scroll_frame
        self.root = root_window
        self.on_submit_hitl = on_submit_hitl
        self.is_thinking_enabled = is_thinking_enabled
        self.empty_frame: ctk.CTkFrame | None = None
        self.render_empty_state()

    def scroll_bottom(self) -> None:
        try:
            self.scroll._parent_canvas.yview_moveto(1.0)
        except Exception:
            pass

    def clear(self) -> None:
        for w in self.scroll.winfo_children():
            w.destroy()
        self.empty_frame = None
        self.render_empty_state()

    def render_empty_state(self) -> None:
        self.empty_frame = ctk.CTkFrame(
            self.scroll,
            fg_color=CLR_CARD,
            corner_radius=18,
            border_width=1,
            border_color=CLR_BORDER,
        )
        self.empty_frame.pack(pady=50, padx=40)
        ctk.CTkLabel(
            self.empty_frame,
            text="⚡ Local Agent Ready",
            font=FONT_TITLE,
            text_color=CLR_CYAN,
        ).pack(pady=(22, 6))
        ctk.CTkLabel(
            self.empty_frame,
            text=(
                "Connect to Magnitude, OpenRouter, any OpenAI-compatible API, Local Ollama, or Google Gemini.\n"
                "Switch between Low (16k), Normal (64k), and High (128k+) context modes anytime in the bar above."
            ),
            font=FONT_SANS,
            text_color=CLR_TEXT_MUTED,
            justify="center",
        ).pack(padx=26, pady=(0, 22))

    def start_turn(self, prompt: str) -> ctk.CTkFrame:
        if self.empty_frame is not None and self.empty_frame.winfo_exists():
            self.empty_frame.destroy()
            self.empty_frame = None

        u_frame = ctk.CTkFrame(
            self.scroll,
            fg_color="#1E232B",
            corner_radius=16,
            border_width=1,
            border_color=CLR_BORDER,
        )
        u_frame.pack(anchor="e", pady=8, padx=20)
        ctk.CTkLabel(
            u_frame,
            text=prompt,
            font=FONT_SANS,
            text_color=CLR_TEXT_MAIN,
            wraplength=740,
            justify="left",
        ).pack(padx=16, pady=10)

        agent_frame = ctk.CTkFrame(
            self.scroll,
            fg_color=CLR_CARD,
            corner_radius=16,
            border_width=1,
            border_color=CLR_BORDER,
        )
        agent_frame.pack(fill="x", pady=8, padx=20)
        self.scroll_bottom()
        return agent_frame

    def render_route_pill(self, container: ctk.CTkFrame, route: str) -> None:
        if not container.winfo_exists() or route != "DIRECT":
            return
        pill = ctk.CTkFrame(container, fg_color="#0F2432", corner_radius=12, border_width=1, border_color=CLR_CYAN)
        pill.pack(anchor="w", padx=14, pady=4)
        ctk.CTkLabel(pill, text="⚡ Direct Response Mode", font=FONT_SANS_BOLD, text_color=CLR_CYAN).pack(padx=12, pady=4)
        self.scroll_bottom()

    def render_memory_pill(self, container: ctk.CTkFrame, items: List[Dict[str, Any]]) -> None:
        if not container.winfo_exists():
            return
        pill = ctk.CTkFrame(container, fg_color="#2b1a3d", corner_radius=12, border_width=1, border_color=CLR_PURPLE)
        pill.pack(anchor="w", padx=14, pady=6)
        ctk.CTkLabel(
            pill,
            text=f"🧠 Recalled {len(items)} past memories from project history",
            font=FONT_SANS_BOLD,
            text_color="#d8b4fe",
        ).pack(padx=12, pady=4)
        self.scroll_bottom()

    def render_status_card(self, container: ctk.CTkFrame, message: str) -> None:
        if not container.winfo_exists():
            return
        if message.startswith("Waiting for "):
            live_lbl = getattr(container, "_live_wait_lbl", None)
            if live_lbl is not None and live_lbl.winfo_exists():
                live_lbl.configure(text=f"⏳ {message}")
                return
            card = ctk.CTkFrame(container, fg_color="#1D222B", corner_radius=10, border_width=1, border_color=CLR_BORDER)
            card.pack(fill="x", padx=14, pady=3)
            lbl = ctk.CTkLabel(
                card,
                text=f"⏳ {message}",
                font=FONT_MONO_SMALL,
                text_color=CLR_TEXT_MUTED,
                wraplength=700,
                justify="left",
            )
            lbl.pack(padx=10, pady=4, anchor="w")
            container._live_wait_lbl = lbl
            self.scroll_bottom()
            return

        card = ctk.CTkFrame(container, fg_color="#2D2108", corner_radius=10, border_width=1, border_color=CLR_AMBER)
        card.pack(fill="x", padx=14, pady=4)
        ctk.CTkLabel(
            card,
            text=f"⏳ {message}",
            font=FONT_SANS_SMALL,
            text_color=CLR_AMBER,
            wraplength=700,
            justify="left",
        ).pack(padx=12, pady=5, anchor="w")
        self.scroll_bottom()

    def render_interrupted_card(self, container: ctk.CTkFrame, message: str) -> None:
        if not container.winfo_exists():
            return
        card = ctk.CTkFrame(container, fg_color="#2D2108", corner_radius=10, border_width=1, border_color=CLR_AMBER)
        card.pack(fill="x", padx=14, pady=6)
        ctk.CTkLabel(
            card,
            text=f"⏹ {message}",
            font=FONT_SANS_BOLD,
            text_color=CLR_AMBER,
            wraplength=700,
            justify="left",
        ).pack(padx=12, pady=6, anchor="w")
        self.scroll_bottom()

    def render_error_card(self, container: ctk.CTkFrame, error: str) -> None:
        if not container.winfo_exists():
            return
        card = ctk.CTkFrame(container, fg_color="#2B1113", corner_radius=12, border_width=1, border_color=CLR_RED)
        card.pack(fill="x", padx=14, pady=6)
        ctk.CTkLabel(card, text="⚠️ Execution Error", font=FONT_SANS_BOLD, text_color=CLR_RED).pack(
            anchor="w", padx=12, pady=(8, 2)
        )
        err_box = ctk.CTkTextbox(card, font=FONT_MONO_SMALL, height=70, fg_color="#180A0B", text_color="#FCA5A5")
        err_box.pack(fill="x", padx=12, pady=(2, 6))
        err_box.insert("1.0", error)
        err_box.configure(state="disabled")
        ctk.CTkLabel(
            card,
            text="💡 Tip: Check Host/URL & ⚡ Connect in the bar above, or open Settings (⚙) to check your API key.",
            font=FONT_MONO_SMALL,
            text_color=CLR_TEXT_MUTED,
        ).pack(anchor="w", padx=12, pady=(0, 8))
        self.scroll_bottom()

    def render_plan_card(self, container: ctk.CTkFrame, subtasks: List[Dict[str, Any]], complexity: str) -> None:
        if not container.winfo_exists():
            return
        p_frame = ctk.CTkFrame(container, fg_color=CLR_SURFACE, corner_radius=12, border_width=1, border_color=CLR_BORDER)
        p_frame.pack(fill="x", padx=14, pady=6)
        ctk.CTkLabel(
            p_frame,
            text=f"◈ Task Plan ({complexity.upper()})",
            font=FONT_SANS_BOLD,
            text_color=CLR_CYAN,
        ).pack(anchor="w", padx=12, pady=(8, 4))
        for st in subtasks:
            ctk.CTkLabel(
                p_frame,
                text=f"○ [{st['id']}] {st['title']}",
                font=FONT_MONO_SMALL,
                text_color=CLR_TEXT_MUTED,
            ).pack(anchor="w", padx=16, pady=2)
        ctk.CTkFrame(p_frame, height=6, fg_color="transparent").pack()
        self.scroll_bottom()

    def render_plan_updated_card(self, container: ctk.CTkFrame, subtasks: List[Dict[str, Any]], reason: str) -> None:
        if not container.winfo_exists():
            return
        p_frame = ctk.CTkFrame(container, fg_color=CLR_SURFACE, corner_radius=12, border_width=1, border_color=CLR_PURPLE)
        p_frame.pack(fill="x", padx=14, pady=6)
        ctk.CTkLabel(
            p_frame,
            text=f"🔄 Adapted Plan: {reason}",
            font=FONT_SANS_BOLD,
            text_color=CLR_PURPLE,
            wraplength=640,
            justify="left",
        ).pack(anchor="w", padx=12, pady=(8, 4))
        for st in subtasks:
            mark = "✓" if st.get("done") else "○"
            ctk.CTkLabel(
                p_frame,
                text=f"{mark} [{st['id']}] {st['title']}",
                font=FONT_MONO_SMALL,
                text_color=CLR_TEXT_MUTED,
            ).pack(anchor="w", padx=16, pady=2)
        ctk.CTkFrame(p_frame, height=6, fg_color="transparent").pack()
        self.scroll_bottom()

    def render_subtask_banner(self, container: ctk.CTkFrame, subtask: Dict[str, Any]) -> None:
        if not container.winfo_exists():
            return
        pill = ctk.CTkFrame(container, fg_color="#171C24", corner_radius=10, border_width=1, border_color=CLR_BORDER)
        pill.pack(fill="x", padx=14, pady=(8, 3))
        ctk.CTkLabel(
            pill,
            text=f"▸ Sub-task [{subtask.get('id')}]: {subtask.get('title', '')}",
            font=FONT_SANS_BOLD,
            text_color=CLR_TEXT_MAIN,
            wraplength=700,
            justify="left",
        ).pack(anchor="w", padx=12, pady=5)
        self.scroll_bottom()

    def render_agent_msg_card(
        self,
        container: ctk.CTkFrame,
        sender: str,
        recipient: str,
        msg_type: str,
        summary: str,
    ) -> None:
        if not container.winfo_exists():
            return
        ctk.CTkLabel(
            container,
            text=f"🤝 {sender} → {recipient} [{msg_type}]: {summary}",
            font=FONT_MONO_SMALL,
            text_color=CLR_CYAN,
            wraplength=700,
            justify="left",
        ).pack(anchor="w", padx=16, pady=2)
        self.scroll_bottom()

    def render_eval_card(self, container: ctk.CTkFrame, sid: Any, satisfied: bool, reason: str) -> None:
        if not container.winfo_exists():
            return
        col = CLR_GREEN if satisfied else CLR_AMBER
        icon = "✓" if satisfied else "↻"
        ctk.CTkLabel(
            container,
            text=f"{icon} CriticAgent [{sid}]: {reason}",
            font=FONT_MONO_SMALL,
            text_color=col,
            wraplength=700,
            justify="left",
        ).pack(anchor="w", padx=16, pady=2)
        self.scroll_bottom()

    def append_thinking(self, container: ctk.CTkFrame, content: str) -> None:
        if not container.winfo_exists():
            return
        if not hasattr(container, "_thinking_box"):
            expanded = bool(self.is_thinking_enabled())
            t_frame = ctk.CTkFrame(container, fg_color="#0D0F12", corner_radius=10, border_width=1, border_color=CLR_BORDER)
            t_frame.pack(fill="x", padx=14, pady=6)

            box = ctk.CTkTextbox(t_frame, font=FONT_MONO_SMALL, height=70, fg_color="transparent", wrap="word")
            state = {"expanded": expanded}

            def toggle_thinking() -> None:
                state["expanded"] = not state["expanded"]
                if state["expanded"]:
                    toggle_btn.configure(text="🧠 Thinking Process  ▾")
                    box.pack(fill="x", padx=10, pady=(2, 6))
                    auto_resize_textbox(box, min_h=70, max_h=180, line_px=17)
                else:
                    toggle_btn.configure(text="🧠 Thinking Process (collapsed)  ▸")
                    box.pack_forget()

            toggle_btn = ctk.CTkButton(
                t_frame,
                text="🧠 Thinking Process  ▾" if expanded else "🧠 Thinking Process (collapsed)  ▸",
                font=FONT_MONO_SMALL,
                height=24,
                anchor="w",
                fg_color="transparent",
                hover_color=CLR_CARD_HOVER,
                text_color=CLR_TEXT_MUTED,
                command=toggle_thinking,
            )
            toggle_btn.pack(fill="x", padx=6, pady=(4, 2))
            if expanded:
                box.pack(fill="x", padx=10, pady=(2, 6))
            container._thinking_box = box
            container._thinking_state = state

        container._thinking_box.insert("end", content)
        if container._thinking_state["expanded"]:
            auto_resize_textbox(container._thinking_box, min_h=70, max_h=180, line_px=17)
            container._thinking_box.see("end")
        self.scroll_bottom()

    def append_text(self, container: ctk.CTkFrame, content: str) -> None:
        if not container.winfo_exists():
            return
        if not hasattr(container, "_text_box"):
            wrapper = ctk.CTkFrame(container, fg_color="transparent")
            wrapper.pack(fill="x", padx=14, pady=(6, 8))

            hdr = ctk.CTkFrame(wrapper, fg_color="transparent")
            hdr.pack(fill="x")
            ctk.CTkLabel(hdr, text="Assistant", font=FONT_MONO_SMALL, text_color=CLR_TEXT_MUTED).pack(side="left")

            box = ctk.CTkTextbox(wrapper, font=FONT_SANS, fg_color="transparent", wrap="word", height=72)

            copy_btn = ctk.CTkButton(
                hdr,
                text="Copy",
                width=60,
                height=22,
                corner_radius=6,
                fg_color=CLR_SURFACE,
                hover_color=CLR_CARD_HOVER,
                font=FONT_MONO_SMALL,
            )

            def copy_reply() -> None:
                try:
                    self.root.clipboard_clear()
                    self.root.clipboard_append(box.get("1.0", "end-1c"))
                    copy_btn.configure(text="✓ Copied")
                    self.root.after(1400, lambda: copy_btn.winfo_exists() and copy_btn.configure(text="Copy"))
                except Exception:
                    pass

            copy_btn.configure(command=copy_reply)
            copy_btn.pack(side="right")

            box.pack(fill="x", pady=(4, 0))
            container._text_box = box

        container._text_box.insert("end", content)
        auto_resize_textbox(container._text_box, min_h=72, max_h=420, line_px=21)
        container._text_box.see("end")
        self.scroll_bottom()

    def render_approval_card(
        self,
        container: ctk.CTkFrame,
        action_id: str,
        name: str,
        args: Dict[str, Any],
    ) -> None:
        if not container.winfo_exists():
            return
        card = ctk.CTkFrame(container, fg_color=CLR_SURFACE, corner_radius=12, border_width=1, border_color=CLR_AMBER)
        card.pack(fill="x", padx=14, pady=6)

        hdr = ctk.CTkFrame(card, fg_color="transparent")
        hdr.pack(fill="x", padx=12, pady=(8, 4))
        ctk.CTkLabel(hdr, text=f"⚙ Action Approval: {name}", font=FONT_SANS_BOLD, text_color=CLR_AMBER).pack(side="left")

        body = ctk.CTkTextbox(card, font=FONT_MONO_SMALL, height=72, fg_color="#08090C")
        body.pack(fill="x", padx=12, pady=4)
        body.insert("1.0", json.dumps(args, indent=2, ensure_ascii=False))
        body.configure(state="disabled")

        fb_entry = ctk.CTkEntry(
            card,
            font=FONT_SANS,
            placeholder_text="Optional modification / rejection feedback...",
            fg_color=CLR_INPUT,
            border_color=CLR_BORDER,
        )
        fb_entry.pack(fill="x", padx=12, pady=(4, 4))

        btn_row = ctk.CTkFrame(card, fg_color="transparent")
        btn_row.pack(fill="x", padx=12, pady=(4, 10))

        def on_auth() -> None:
            self.on_submit_hitl(action_id, {"approved": True})
            btn_row.destroy()
            fb_entry.destroy()
            ctk.CTkLabel(card, text="✓ Action Authorized", font=FONT_SANS_BOLD, text_color=CLR_GREEN).pack(
                anchor="w", padx=12, pady=(0, 8)
            )

        def on_rej() -> None:
            fb = fb_entry.get().strip()
            self.on_submit_hitl(action_id, {"approved": False, "feedback": fb})
            btn_row.destroy()
            fb_entry.destroy()
            ctk.CTkLabel(
                card,
                text=f"✗ Action Rejected{': ' + fb if fb else ''}",
                font=FONT_SANS_BOLD,
                text_color=CLR_RED,
            ).pack(anchor="w", padx=12, pady=(0, 8))

        ctk.CTkButton(
            btn_row,
            text="Authorize",
            width=94,
            height=28,
            corner_radius=8,
            fg_color=CLR_GREEN,
            hover_color="#059669",
            text_color="#000",
            command=on_auth,
        ).pack(side="left", padx=(0, 6))
        ctk.CTkButton(
            btn_row,
            text="Reject",
            width=82,
            height=28,
            corner_radius=8,
            fg_color=CLR_RED,
            hover_color="#dc2626",
            command=on_rej,
        ).pack(side="left")
        self.scroll_bottom()

    def render_plan_approval_card(
        self,
        container: ctk.CTkFrame,
        action_id: str,
        subtasks: List[Dict[str, Any]],
    ) -> None:
        if not container.winfo_exists():
            return
        card = ctk.CTkFrame(container, fg_color=CLR_SURFACE, corner_radius=12, border_width=1, border_color=CLR_CYAN)
        card.pack(fill="x", padx=14, pady=6)
        ctk.CTkLabel(
            card,
            text=f"🧭 Plan Review ({len(subtasks)} steps) — Approve or Provide Feedback",
            font=FONT_SANS_BOLD,
            text_color=CLR_CYAN,
        ).pack(anchor="w", padx=12, pady=(8, 4))

        fb_entry = ctk.CTkEntry(
            card,
            font=FONT_SANS,
            placeholder_text="Optional feedback to revise the plan...",
            fg_color=CLR_INPUT,
            border_color=CLR_BORDER,
        )
        fb_entry.pack(fill="x", padx=12, pady=4)

        btn_row = ctk.CTkFrame(card, fg_color="transparent")
        btn_row.pack(fill="x", padx=12, pady=(4, 10))

        def on_approve() -> None:
            fb = fb_entry.get().strip()
            self.on_submit_hitl(action_id, {"approved": True, "feedback": fb})
            btn_row.destroy()
            fb_entry.destroy()
            ctk.CTkLabel(card, text="✓ Plan Approved", font=FONT_SANS_BOLD, text_color=CLR_GREEN).pack(
                anchor="w", padx=12, pady=(0, 8)
            )

        def on_revise_or_cancel() -> None:
            fb = fb_entry.get().strip()
            self.on_submit_hitl(action_id, {"approved": False, "feedback": fb})
            btn_row.destroy()
            fb_entry.destroy()
            ctk.CTkLabel(
                card,
                text="↻ Replanning with feedback..." if fb else "✗ Plan Cancelled",
                font=FONT_SANS_BOLD,
                text_color=CLR_AMBER if fb else CLR_RED,
            ).pack(anchor="w", padx=12, pady=(0, 8))

        ctk.CTkButton(
            btn_row,
            text="Approve Plan",
            width=112,
            height=28,
            corner_radius=8,
            fg_color=CLR_GREEN,
            hover_color="#059669",
            text_color="#000",
            command=on_approve,
        ).pack(side="left", padx=(0, 6))
        ctk.CTkButton(
            btn_row,
            text="Revise / Cancel",
            width=118,
            height=28,
            corner_radius=8,
            fg_color=CLR_AMBER,
            hover_color="#d97706",
            text_color="#000",
            command=on_revise_or_cancel,
        ).pack(side="left")
        self.scroll_bottom()

    def render_ask_user_card(self, container: ctk.CTkFrame, action_id: str, question: str) -> None:
        if not container.winfo_exists():
            return
        card = ctk.CTkFrame(container, fg_color=CLR_SURFACE, corner_radius=12, border_width=1, border_color=CLR_CYAN)
        card.pack(fill="x", padx=14, pady=6)

        ctk.CTkLabel(
            card,
            text=f"❓ {question}",
            font=FONT_SANS_BOLD,
            text_color=CLR_CYAN,
            wraplength=640,
            justify="left",
        ).pack(padx=12, pady=(10, 6), anchor="w")

        inp_row = ctk.CTkFrame(card, fg_color="transparent")
        inp_row.pack(fill="x", padx=12, pady=(4, 10))

        entry = ctk.CTkEntry(inp_row, font=FONT_SANS, fg_color=CLR_INPUT, border_color=CLR_BORDER)
        entry.pack(side="left", fill="x", expand=True, padx=(0, 8))

        def on_reply(_event=None) -> None:
            ans = entry.get().strip()
            self.on_submit_hitl(action_id, {"approved": True, "answer": ans})
            inp_row.destroy()
            ctk.CTkLabel(card, text=f'Replied: "{ans}"', font=FONT_SANS, text_color=CLR_TEXT_MUTED).pack(
                anchor="w", padx=12, pady=(0, 8)
            )

        entry.bind("<Return>", on_reply)
        ctk.CTkButton(inp_row, text="Submit", width=76, height=28, corner_radius=8, fg_color=CLR_BLUE, command=on_reply).pack(
            side="right"
        )
        self.scroll_bottom()

    def render_tool_result(self, container: ctk.CTkFrame, name: str, result: Dict[str, Any]) -> None:
        if not container.winfo_exists():
            return
        card = ctk.CTkFrame(container, fg_color=CLR_SURFACE, corner_radius=10, border_width=1, border_color=CLR_BORDER)
        card.pack(fill="x", padx=14, pady=4)
        ok_flag = result.get("ok", True)
        ctk.CTkLabel(
            card,
            text=f"⚙ {name} [{'OK' if ok_flag else 'ERROR'}]",
            font=FONT_MONO_SMALL,
            text_color=CLR_GREEN if ok_flag else CLR_RED,
        ).pack(anchor="w", padx=10, pady=(6, 2))
        res_box = ctk.CTkTextbox(card, font=FONT_MONO_SMALL, height=64, fg_color="#08090C")
        res_box.pack(fill="x", padx=10, pady=(2, 6))
        res_box.insert("1.0", json.dumps(result, indent=2, ensure_ascii=False)[:2500])
        res_box.configure(state="disabled")
        self.scroll_bottom()
