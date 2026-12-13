"""
cli/app.py
──────────
Interactive Terminal CLI powered directly by AgentEngine.
Supports all providers (Local Ollama, Magnitude, OpenRouter, OpenAI-Compatible,
Google Gemini), selectable context modes, interactive HITL plan/tool approvals,
live slash commands, and JSONL session audit logging.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

from cli.formatting import BLD, RST, SessionLogger, bold, dim, err, info, mag, ok, warn
from core.config import (
    PROVIDER_ORDER,
    PROVIDER_SPECS,
    apply_context_mode,
    get_provider_api_key,
    get_provider_model,
    get_provider_url,
    load_config,
    normalize_provider_id,
    save_config,
    set_provider_model,
    set_provider_url,
    sync_active_model,
)
from core.context import normalize_context_mode
from core.engine import AgentEngine
from core.providers import get_provider
from tools.notify import alert_user

CLI_HELP_TEXT = """\
Slash commands:
  /help                  Show this command reference
  /new | /reset          Clear session conversation history and scratchpad
  /mode <low|normal|high> Switch context window mode (16k / 64k / 128k+)
  /safety <safe|auto|strict> Switch HITL safety approval policy
  /thinking <on|off>     Toggle model reasoning traces
  /critic <on|off>       Toggle CriticAgent post-subtask verification
  /plan                  Display current scratchpad contents
  /memory                List recent long-term memories for this workspace
  /exit | exit | quit    Exit the CLI
"""


def _prompt_context_mode(cfg: Dict[str, Any]) -> Dict[str, Any]:
    default_mode = normalize_context_mode(cfg.get("context_mode")) or "normal"
    print(f"\n  {bold('Select Context Window Mode:')}")
    print("    [1] Low (16k)      — tight file limits & early eviction (for 16k models)")
    print("    [2] Normal (64k)   — balanced (for 64k models)")
    print("    [3] High (128k+)   — large / cloud context models")
    def_num = {"low": "1", "normal": "2", "high": "3"}.get(default_mode, "2")
    ans = input(bold(f"  Context mode [1-3] (default: {def_num}): ")).strip() or def_num
    mode_id = {"1": "low", "2": "normal", "3": "high"}.get(ans, default_mode)
    return apply_context_mode(cfg, mode_id)


def _interactive_setup(cfg: Dict[str, Any]) -> str:
    """Interactive provider, endpoint, API key, model, and context-mode setup wizard."""
    active_pid = normalize_provider_id(cfg.get("provider"))
    default_idx = PROVIDER_ORDER.index(active_pid) + 1 if active_pid in PROVIDER_ORDER else 1

    print(f"\n{bold('╔══════════════════════════════════════════════════════╗')}")
    print(f"{bold('║             Select AI Model Provider                 ║')}")
    print(f"{bold('╚══════════════════════════════════════════════════════╝')}")
    for idx, pid in enumerate(PROVIDER_ORDER, 1):
        spec = PROVIDER_SPECS[pid]
        marker = " (current)" if pid == active_pid else ""
        print(f"  [{idx}] {spec['display']}{marker}")
        if spec["url_key"]:
            print(f"      URL    : {dim(get_provider_url(cfg, pid))}")
        print(f"      Model  : {dim(get_provider_model(cfg, pid))}")
    print("")

    choice = input(bold(f"Select provider [1-{len(PROVIDER_ORDER)}] (default: {default_idx}): ")).strip()
    if choice.isdigit() and 1 <= int(choice) <= len(PROVIDER_ORDER):
        pid = PROVIDER_ORDER[int(choice) - 1]
    else:
        pid = active_pid

    spec = PROVIDER_SPECS[pid]
    cfg["provider"] = pid

    # Endpoint URL (for configurable endpoints)
    if spec["url_key"] and spec["editable_endpoint"]:
        cur_url = get_provider_url(cfg, pid)
        url_in = input(bold(f"  {spec['display']} URL [{cur_url}]: ")).strip()
        set_provider_url(cfg, pid, url_in or cur_url)

    # API key prompt when needed
    key_field = spec["api_key_field"]
    if key_field:
        existing_key = get_provider_api_key(cfg, pid)
        if existing_key:
            cfg[key_field] = existing_key
            print(f"  Using {spec['display']} API key from {info('config.yaml / env')}")
        else:
            key_in = input(bold(f"  {spec['display']} API Key (leave blank if none): ")).strip()
            if key_in:
                cfg[key_field] = key_in

    # Probe connection & discover models
    sync_active_model(cfg, pid)
    probe = get_provider(pid, cfg)
    conn = probe.test_connection()
    discovered: List[str] = conn.get("models") or []
    if conn.get("ok"):
        print(f"  {ok('✓')} {conn.get('message')}")
        if discovered:
            print("  Available models (showing up to 15):")
            for idx_m, m_id in enumerate(discovered[:15], 1):
                print(f"    [{idx_m}] {m_id}")
    else:
        print(f"  {warn('⚠')} {conn.get('message')}")

    default_model = get_provider_model(cfg, pid)
    suggested = default_model or (discovered[0] if discovered else spec["default_model"])
    model_in = input(bold(f"  Choose model # or type custom ID [{suggested}]: ")).strip()
    if model_in.isdigit() and 1 <= int(model_in) <= min(15, len(discovered)):
        chosen_model = discovered[int(model_in) - 1]
    elif model_in:
        chosen_model = model_in
    else:
        chosen_model = suggested

    set_provider_model(cfg, pid, chosen_model)
    _prompt_context_mode(cfg)
    save_config(cfg)
    return pid


def _handle_slash_command(cmd_line: str, engine: AgentEngine, cfg: Dict[str, Any]) -> bool:
    """Process a `/...` REPL command. Returns True to keep running, False to exit."""
    parts = cmd_line.strip().split(maxsplit=1)
    cmd = parts[0].lower()
    arg = parts[1].strip() if len(parts) > 1 else ""

    if cmd in ("/exit", "/quit"):
        print("Bye!")
        return False

    if cmd == "/help":
        print(CLI_HELP_TEXT)
        return True

    if cmd in ("/new", "/reset"):
        engine.reset_session()
        print(ok("✓ Session history and scratchpad cleared."))
        return True

    if cmd == "/mode":
        norm = normalize_context_mode(arg)
        if not norm:
            print(warn("Usage: /mode <low|normal|high>"))
            return True
        apply_context_mode(cfg, norm)
        engine.set_context_mode(norm)
        save_config(cfg)
        profile = engine._active_context_profile()
        print(ok(f"✓ Context mode switched to {profile['label']} ({profile['context_window']} tokens)."))
        return True

    if cmd == "/safety":
        mode = arg.lower()
        if mode not in ("safe", "auto", "strict"):
            print(warn("Usage: /safety <safe|auto|strict>"))
            return True
        engine.set_safety_mode(mode)
        cfg["safety_mode"] = mode
        save_config(cfg)
        print(ok(f"✓ Safety mode set to {mode}."))
        return True

    if cmd == "/thinking":
        if arg.lower() not in ("on", "off", "true", "false"):
            print(warn("Usage: /thinking <on|off>"))
            return True
        enabled = arg.lower() in ("on", "true")
        cfg["enable_thinking"] = enabled
        engine.config["enable_thinking"] = enabled
        save_config(cfg)
        print(ok(f"✓ Thinking traces {'enabled' if enabled else 'disabled'}."))
        return True

    if cmd == "/critic":
        if arg.lower() not in ("on", "off", "true", "false"):
            print(warn("Usage: /critic <on|off>"))
            return True
        enabled = arg.lower() in ("on", "true")
        sat = dict(cfg.get("satisfaction_loop") or {})
        sat["enabled"] = enabled
        cfg["satisfaction_loop"] = sat
        engine.config["satisfaction_loop"] = sat
        save_config(cfg)
        print(ok(f"✓ CriticAgent verification {'enabled' if enabled else 'disabled'}."))
        return True

    if cmd == "/plan":
        if engine.scratchpad.path.exists():
            print(engine.scratchpad.path.read_text(encoding="utf-8"))
        else:
            print(dim("Scratchpad is currently empty."))
        return True

    if cmd == "/memory":
        root = engine.workspace_roots[0] if engine.workspace_roots else None
        mems = engine.memory_store.list_memories(project_path=root, limit=15)
        if not mems:
            print(dim("No memories indexed yet."))
        else:
            for m in mems:
                print(f"  {mag(m.get('category', 'info').upper())} [{m['id'][:8]}]: {m['content'][:160]}")
        return True

    print(warn(f"Unknown command: {cmd}. Type /help for available commands."))
    return True


def _run_prompt(engine: AgentEngine, prompt: str, logger: SessionLogger, debug_level: int) -> None:
    """Consume `engine.execute_stream(prompt)` and render live terminal output + HITL prompts."""
    in_thinking = False
    in_tokens = False

    def close_streams() -> None:
        nonlocal in_thinking, in_tokens
        if in_thinking:
            print(RST)
            in_thinking = False
        if in_tokens:
            print()
            in_tokens = False

    try:
        for ev in engine.execute_stream(prompt):
            etype = ev.get("type")

            if etype == "memory_recalled":
                items = ev.get("items", [])
                print(dim(f"  [memory] Recalled {len(items)} relevant project memories"))

            elif etype == "route_selected":
                if debug_level >= 1:
                    print(dim(f"  [route] {ev.get('route')} — {ev.get('reason', '')}"))

            elif etype == "status":
                close_streams()
                print(dim(f"  ⏳ {ev.get('message', '')}"))

            elif etype == "plan_created":
                close_streams()
                subtasks = ev.get("subtasks", [])
                print(f"\n{bold('◈ Task Plan')} ({ev.get('complexity', 'medium').upper()}):")
                for st in subtasks:
                    deps = f" (after {st['depends_on']})" if st.get("depends_on") else ""
                    print(f"  ○ [{st['id']}] {st['title']}{dim(deps)}")

            elif etype == "plan_updated":
                close_streams()
                print(f"\n{mag('🔄 Plan updated')}: {ev.get('reason', '')}")
                for st in ev.get("subtasks", []):
                    mark = ok("✓") if st.get("done") else "○"
                    print(f"  {mark} [{st['id']}] {st['title']}")

            elif etype == "plan_approval_required":
                close_streams()
                action_id = ev["action_id"]
                print(f"\n{info('🧭 Review Plan')} — [Y] Approve · [n] Cancel · or type feedback to revise:")
                ans = input(bold("  Approve plan? [Y/n/feedback]: ")).strip()
                if ans.lower() in ("n", "no"):
                    engine.submit_user_response(action_id, {"approved": False})
                elif ans and ans.lower() not in ("y", "yes"):
                    engine.submit_user_response(action_id, {"approved": False, "feedback": ans})
                else:
                    engine.submit_user_response(action_id, {"approved": True})

            elif etype == "subtask_start":
                close_streams()
                st = ev.get("subtask", {})
                sid = st.get("id")
                title = st.get("title", "")
                print(f"\n{dim('─' * 55)}")
                print(f"{mag(f'  Sub-task [{sid}]')}: {bold(title)}")
                print(dim("─" * 55))

            elif etype == "agent_message":
                if debug_level >= 2:
                    close_streams()
                    print(dim(f"  🤝 {ev.get('sender')} → {ev.get('recipient')} [{ev.get('message_type')}]: {ev.get('summary')}"))

            elif etype == "subtask_evaluated":
                close_streams()
                sat = ev.get("satisfied", True)
                prefix = ok("✓ CriticAgent") if sat else warn("↻ CriticAgent")
                print(f"  {prefix} [{ev.get('subtask_id')}]: {ev.get('reason', '')}")

            elif etype == "thinking":
                if debug_level >= 2 and engine.config.get("enable_thinking", True):
                    if in_tokens:
                        print()
                        in_tokens = False
                    if not in_thinking:
                        print(f"\n{dim('💭 Thinking: ')}", end="", flush=True)
                        in_thinking = True
                    print(dim(ev.get("content", "")), end="", flush=True)

            elif etype == "token":
                if in_thinking:
                    print(RST)
                    in_thinking = False
                if not in_tokens:
                    print(f"\n{bold('Assistant:')} ", end="", flush=True)
                    in_tokens = True
                print(ev.get("content", ""), end="", flush=True)

            elif etype == "tool_executing":
                if debug_level >= 1:
                    close_streams()
                    args_str = json.dumps(ev.get("args", {}), ensure_ascii=False)[:140]
                    print(dim(f"  ⚙ {ev.get('name')}({args_str})"))

            elif etype == "tool_approval_required":
                close_streams()
                action_id = ev["action_id"]
                print(f"\n{warn('⚠ Tool Approval Required')}: {bold(ev.get('name'))}")
                print(dim(json.dumps(ev.get("args", {}), indent=2, ensure_ascii=False)[:800]))
                ans = input(bold("  Authorize? [y/N/feedback]: ")).strip()
                if ans.lower() in ("y", "yes"):
                    engine.submit_user_response(action_id, {"approved": True})
                elif ans and ans.lower() not in ("n", "no"):
                    engine.submit_user_response(action_id, {"approved": False, "feedback": ans})
                else:
                    engine.submit_user_response(action_id, {"approved": False})

            elif etype == "ask_user":
                close_streams()
                action_id = ev["action_id"]
                print(f"\n{info('❓ Agent asks')}: {ev.get('question', '')}")
                ans = input(bold("  Your answer: ")).strip()
                engine.submit_user_response(action_id, {"approved": True, "answer": ans})

            elif etype == "tool_result":
                res = ev.get("result", {})
                logger.write("tool_result", {"name": ev.get("name"), "ok": res.get("ok", True)})
                if debug_level >= 1:
                    close_streams()
                    status_tag = ok("OK") if res.get("ok", True) else err("ERROR")
                    extra = "" if res.get("ok", True) else f" — {res.get('error') or res.get('reason') or ''}"
                    print(dim(f"  ↳ {ev.get('name')} [{status_tag}{dim(']')}{extra}"))

            elif etype == "interrupted":
                close_streams()
                print(warn(f"\n⏹ {ev.get('message', 'Execution interrupted.')}"))

            elif etype == "error":
                close_streams()
                print(err(f"\n✗ Error: {ev.get('error', 'Unknown error')}"))
                logger.write("error", {"error": ev.get("error", "")})

            elif etype == "complete":
                close_streams()
                logger.write("complete", {"prompt": prompt[:200]})
                alert_user("Local Agent", "Task complete.")
    except KeyboardInterrupt:
        engine.interrupt()
        close_streams()
        print(warn("\n⏹ Interrupted by Ctrl+C."))


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Local Agent interactive terminal CLI")
    parser.add_argument("--provider", help="Provider ID (ollama, magnitude, openrouter, openai_compatible, gemini)")
    parser.add_argument("--model", help="Override model ID")
    parser.add_argument("--context", help="Context mode (low, normal, high)")
    parser.add_argument("--safety", choices=["safe", "auto", "strict"], help="HITL safety policy")
    parser.add_argument("--no-prompt", action="store_true", help="Skip interactive startup wizard and use config.yaml")
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> None:
    args = parse_args(argv)
    cfg = load_config(resolve_paths=True)
    Path(cfg["output_dir"]).mkdir(parents=True, exist_ok=True)

    try:
        if args.provider:
            cfg["provider"] = normalize_provider_id(args.provider)
        if args.context:
            apply_context_mode(cfg, args.context)
        if args.safety:
            cfg["safety_mode"] = args.safety
        if args.model:
            set_provider_model(cfg, cfg.get("provider", "ollama"), args.model)

        if not args.no_prompt and not (args.provider or args.model):
            _interactive_setup(cfg)
        else:
            sync_active_model(cfg)
    except (KeyboardInterrupt, EOFError):
        print("\nBye!")
        sys.exit(0)

    engine = AgentEngine(cfg)
    engine.scratchpad.clear()
    logger = SessionLogger(engine.log_dir)
    debug_level = int(cfg.get("debug_level", 1))
    profile = engine._active_context_profile()
    spec = PROVIDER_SPECS[engine.provider_name]
    critic_on = bool(cfg.get("satisfaction_loop", {}).get("enabled", True))
    thinking_on = bool(cfg.get("enable_thinking", True))

    print(f"""
{BLD}╔══════════════════════════════════════════════════════╗
║     Local Agent CLI  ·  {spec['display']:<27s}  ║
╚══════════════════════════════════════════════════════╝{RST}
  Model    : {info(getattr(engine.provider, 'model', cfg.get('model', '')))}
  Context  : {info(f"{profile['label']} ({profile['context_window']} tokens)")}
  Safety   : {info(engine.safety_mode)}
  Thinking : {ok('on') if thinking_on else warn('off')}   Critic: {ok('on') if critic_on else warn('off')}
  Roots    : {info(', '.join(engine.workspace_roots))}
  Output   : {info(str(engine.output_dir))}
  Log      : {dim(str(logger.path))}

{dim('Type your request and press Enter. Type /help for commands, or "exit" to quit.')}
""")

    while True:
        try:
            user_input = input(f"\n{BLD}You:{RST} ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nBye!")
            break
        if not user_input:
            continue
        if user_input.lower() in ("exit", "quit", "bye"):
            print("Bye!")
            break
        if user_input.startswith("/"):
            if not _handle_slash_command(user_input, engine, cfg):
                break
            continue

        logger.write("user_prompt", {"prompt": user_input})
        _run_prompt(engine, user_input, logger, debug_level)
