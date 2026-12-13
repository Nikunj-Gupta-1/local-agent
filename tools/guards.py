"""
tools/guards.py
───────────────
Shared workspace-boundary path resolution and guard helpers.
Ensures all filesystem read/list/stat/edit tools stay strictly inside configured workspace_roots.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Iterable


def resolve_path(path: str) -> Path:
    """Expand '~' and resolve symlinks/relative segments to an absolute Path."""
    return Path(os.path.expanduser(path)).resolve()


def is_path_allowed(path: str, roots: Iterable[str]) -> bool:
    """Return True only if `path` equals or is nested inside one of `roots`."""
    target = resolve_path(path)
    for root in roots:
        root_path = resolve_path(root)
        if target == root_path or root_path in target.parents:
            return True
    return False


def guard_path(path: str, roots: list[str]) -> Path:
    """Resolve `path` or raise PermissionError if it escapes allowed workspace roots."""
    if not is_path_allowed(path, roots):
        raise PermissionError(
            f"Path '{path}' is outside allowed workspace roots: {roots}"
        )
    return resolve_path(path)
