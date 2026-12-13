"""
gui/theme.py
────────────
Centralized design tokens, typography, and context-mode label mappings
for the Local Agent native CustomTkinter desktop UI.
"""

from __future__ import annotations

import customtkinter as ctk

# Color Palette (Dark Obsidian)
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

# Typography
FONT_SANS = ("SF Pro Display", 13)
FONT_SANS_SMALL = ("SF Pro Display", 12)
FONT_SANS_BOLD = ("SF Pro Display", 13, "bold")
FONT_TITLE = ("SF Pro Display", 15, "bold")
FONT_MONO = ("JetBrains Mono", 12)
FONT_MONO_SMALL = ("JetBrains Mono", 11)

# Context Mode UI Labels
CONTEXT_SEG_LABELS = ["Low 16k", "Normal 64k", "High 128k+"]
CONTEXT_LABEL_TO_ID = {
    "Low 16k": "low",
    "Normal 64k": "normal",
    "High 128k+": "high",
}
CONTEXT_ID_TO_LABEL = {v: k for k, v in CONTEXT_LABEL_TO_ID.items()}


def configure_appearance() -> None:
    ctk.set_appearance_mode("dark")
    ctk.set_default_color_theme("blue")
