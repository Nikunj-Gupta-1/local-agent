"""
tests/test_gui.py
─────────────────
Automated regression tests for the Native Desktop GUI (`gui/`):
  - Header and control-bar widgets never overlap or clip at minsize (1040x680) or 1280x850
  - Thinking and Critic switches stay unclipped and sync live with AgentEngine
  - SettingsDialog switches stay unclipped and contain OpenRouter (no NVIDIA NIM)
"""

import unittest
from unittest.mock import patch

from gui.app import LocalAgentApp
from gui.dialogs import SettingsDialog


class TestDesktopGUI(unittest.TestCase):
    def test_header_control_bar_switches_and_settings_layout(self):
        with patch("gui.app.save_config"), patch("gui.dialogs.save_config"):
            app = LocalAgentApp()
            app.withdraw()
            try:
                for w_px, h_px in ((1040, 680), (1280, 850)):
                    app.geometry(f"{w_px}x{h_px}")
                    app.conn_badge.configure(text="● 12 mod")
                    app.update()

                    for bar_name, bar in (("header", app.header), ("control_bar", app.control_bar)):
                        boxes = []
                        for col in bar.winfo_children():
                            cx = col.winfo_x()
                            for child in col.winfo_children():
                                ax = cx + child.winfo_x()
                                aw = child.winfo_width()
                                boxes.append((ax, ax + aw, child.__class__.__name__))
                        boxes.sort()
                        for i in range(len(boxes) - 1):
                            self.assertLessEqual(
                                boxes[i][1],
                                boxes[i + 1][0] + 1,
                                f"Overlap in {bar_name} at {w_px}px: {boxes[i]} vs {boxes[i + 1]}",
                            )
                        self.assertLessEqual(boxes[-1][1], bar.winfo_width())

                    for sw in (app.thinking_switch, app.critic_switch):
                        self.assertGreaterEqual(sw.winfo_width(), sw.winfo_reqwidth())

                # Toggle Thinking & Critic live and verify engine state updates
                orig_t = app.thinking_var.get()
                orig_c = app.critic_var.get()
                app.thinking_switch.toggle()
                app.critic_switch.toggle()
                self.assertEqual(app.engine.config["enable_thinking"], not orig_t)
                self.assertEqual(app.engine.config["satisfaction_loop"]["enabled"], not orig_c)

                # Verify OpenRouter present & NVIDIA NIM removed
                provs = app.prov_select.cget("values")
                self.assertIn("OpenRouter", provs)
                self.assertNotIn("NVIDIA NIM", provs)

                # Verify SettingsDialog switches do not clip or overflow
                dlg = SettingsDialog(app, app.engine, lambda: None)
                dlg.withdraw()
                dlg.geometry("700x680")
                dlg.update()
                try:
                    for sw in (dlg.enable_thinking_switch, dlg.enable_critic_switch, dlg.send_think_ctrl_switch):
                        self.assertGreaterEqual(sw.winfo_width(), sw.winfo_reqwidth())
                        self.assertLessEqual(sw.winfo_x() + sw.winfo_width(), sw.master.winfo_width() + 2)
                finally:
                    dlg.destroy()
            finally:
                app.destroy()


if __name__ == "__main__":
    unittest.main()
