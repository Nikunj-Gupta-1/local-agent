#!/usr/bin/env python3
"""
run_app.py
──────────
One-click application launcher for Local Agent.
Launches the standalone native desktop GUI by default, or the terminal CLI with `--cli`.
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def main() -> None:
    if "--cli" in sys.argv:
        from cli.app import main as run_cli

        cli_args = [a for a in sys.argv[1:] if a != "--cli"]
        run_cli(cli_args)
        return

    from gui.app import launch_gui

    print("""
╔═══════════════════════════════════════════════════════════════╗
║                   Local Agent Desktop App                     ║
║  Magnitude · OpenRouter · OpenAI API · Ollama · Gemini · RAG  ║
╚═══════════════════════════════════════════════════════════════╝
Opening native desktop window...
    """)
    launch_gui()


if __name__ == "__main__":
    main()
