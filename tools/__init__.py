"""
tools
─────
Workspace-guarded filesystem, editing, shell, notification, and memory tools.
"""

from tools.editing import edit_file_lines
from tools.files import find_similar_files, list_dir, read_file, read_file_lines, stat_file
from tools.guards import guard_path, is_path_allowed, resolve_path
from tools.memory import recall_memory, set_memory_store
from tools.notify import alert_user
from tools.shell import run_command
from tools.writer import write_file

__all__ = [
    "alert_user",
    "edit_file_lines",
    "find_similar_files",
    "guard_path",
    "is_path_allowed",
    "list_dir",
    "read_file",
    "read_file_lines",
    "recall_memory",
    "resolve_path",
    "run_command",
    "set_memory_store",
    "stat_file",
    "write_file",
]
