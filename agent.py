#!/usr/bin/env python3
"""
agent.py
────────
Terminal CLI entry point for Local Agent.
Delegates cleanly to `cli.app.main()`, which runs directly on `core.engine.AgentEngine`.
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from cli.app import main

if __name__ == "__main__":
    main()
