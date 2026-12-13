"""
core/tool_dispatcher.py
───────────────────────
Executes workspace-guarded tools on behalf of AgentEngine with active context
limits, config upper-bound caps, safety filters, and structured error wrapping.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Dict, List

from core.config import get_effective_limits
from core.scratchpad import ScratchpadManager
from tools.editing import edit_file_lines
from tools.files import find_similar_files, list_dir, read_file, read_file_lines, stat_file
from tools.memory import recall_memory
from tools.notify import alert_user
from tools.shell import run_command
from tools.writer import write_file


class ToolDispatcher:
    """Dispatches named tool invocations safely against configured workspace roots."""

    def __init__(
        self,
        get_config: Callable[[], Dict[str, Any]],
        get_profile: Callable[[], Dict[str, Any]],
        get_workspace_roots: Callable[[], List[str]],
        get_output_dir: Callable[[], Path],
        scratchpad: ScratchpadManager,
    ):
        self._get_config = get_config
        self._get_profile = get_profile
        self._get_workspace_roots = get_workspace_roots
        self._get_output_dir = get_output_dir
        self._scratchpad = scratchpad

    def dispatch(self, name: str, args: Dict[str, Any], action_id: str = "") -> Dict[str, Any]:
        cfg = self._get_config()
        roots = self._get_workspace_roots()
        profile = self._get_profile()
        limits = get_effective_limits(cfg, profile)

        max_f = limits["max_file_bytes"]
        max_cmd = limits["max_command_output_chars"]
        max_entries = limits["max_dir_entries"]
        max_lines = limits["max_read_lines"]
        timeout = int(cfg.get("command_timeout", 30))
        blocked = cfg.get("blocked_commands", ["rm -rf", "mkfs", "dd if="])

        try:
            if name == "list_dir":
                return list_dir(args.get("path", "."), roots, max_entries=max_entries)
            if name == "find_similar_files":
                default_root = roots[0] if roots else "."
                return find_similar_files(args.get("query", ""), args.get("root", default_root), roots)
            if name == "read_file":
                return read_file(args.get("path", ""), roots, max_bytes=max_f)
            if name == "read_file_lines":
                return read_file_lines(
                    args.get("path", ""),
                    roots,
                    int(args.get("start_line", 1)),
                    int(args.get("end_line", 100)),
                    max_lines=max_lines,
                    max_bytes=max_f,
                )
            if name == "stat_file":
                return stat_file(args.get("path", ""), roots)
            if name == "write_file":
                res = write_file(
                    args.get("filename", ""),
                    args.get("content", ""),
                    str(self._get_output_dir()),
                    append=bool(args.get("append", False)),
                )
                if res.get("ok") and "path" in res:
                    self._scratchpad.add_file(res["path"])
                return res
            if name == "edit_file_lines":
                res = edit_file_lines(
                    args.get("path", ""),
                    int(args.get("start_line", 1)),
                    int(args.get("end_line", 1)),
                    args.get("new_text", ""),
                    roots,
                )
                if res.get("ok"):
                    self._scratchpad.add_file(args.get("path", ""))
                return res
            if name == "alert_user":
                return alert_user(args.get("title", "Agent Notification"), args.get("message", ""))
            if name == "update_scratchpad":
                disc = args.get("key_discoveries", "")
                note = args.get("notes", "")
                if disc:
                    self._scratchpad.add_discovery(disc)
                if note:
                    self._scratchpad.add_note(note)
                return {"ok": True, "message": "Scratchpad updated."}
            if name == "recall_memory":
                return recall_memory(args.get("query", ""), project_path=roots[0] if roots else "")
            if name == "run_command":
                cmd = args.get("cmd", "")
                return run_command(
                    cmd,
                    blocked,
                    [],
                    timeout=timeout,
                    max_output_chars=max_cmd,
                    auto_confirm=True,
                )
            return {"ok": False, "error": f"Unknown tool: {name}"}
        except PermissionError as exc:
            return {
                "ok": False,
                "error": str(exc),
                "error_type": "PermissionError",
                "allowed_roots": roots,
            }
        except Exception as exc:
            return {
                "ok": False,
                "error": str(exc),
                "error_type": type(exc).__name__,
            }
