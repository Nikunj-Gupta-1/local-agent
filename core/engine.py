"""
core/engine.py
──────────────
Decoupled Multi-Agent Execution Engine. Emits structured streaming events
for both the Native Desktop GUI and Terminal CLI without blocking.

Coordinates three specialized collaborating agents over CollaborationBus:
  - PlannerAgent  : Workspace discovery, dependency DAG planning, and dynamic replanning
  - ExecutorAgent : Unified tool-using execution loop (DIRECT & PLAN) with evidence tracking
  - CriticAgent   : Independent verification using read-only tools & structured feedback
"""

from __future__ import annotations

import datetime
import os
import time
from pathlib import Path
from typing import Any, Dict, Generator, List, Optional, Set

from core.agents import CollaborationBus, CriticAgent, ExecutorAgent, PlannerAgent
from core.classifier import PromptClassifier
from core.config import normalize_provider_id
from core.context import get_context_profile, normalize_context_mode
from core.hitl import HITLGate
from core.memory.hook import get_memory_context
from core.memory.indexer import harvest_session_memory
from core.memory.store import MemoryStore
from core.providers import get_provider
from core.providers.base import BaseProvider
from core.scratchpad import ScratchpadManager
from core.session import SessionHistory
from core.tool_dispatcher import ToolDispatcher
from tools.files import list_dir
from tools.memory import set_memory_store


class AgentEngine:
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.context_mode: Optional[str] = normalize_context_mode(config.get("context_mode"))
        self.provider_name = normalize_provider_id(config.get("provider", "ollama"))
        self.provider: BaseProvider = get_provider(self.provider_name, config)

        self.workspace_roots = [
            str(Path(os.path.expanduser(r)).resolve())
            for r in config.get("workspace_roots", [os.getcwd()])
        ]
        self.output_dir = Path(os.path.expanduser(config.get("output_dir", "./output"))).resolve()
        self.log_dir = Path(os.path.expanduser(config.get("log_dir", "./logs/sessions"))).resolve()
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.log_dir.mkdir(parents=True, exist_ok=True)

        self.scratchpad = ScratchpadManager(self.output_dir, self.workspace_roots)
        self.memory_store = MemoryStore(
            db_path=config.get("memory_db_path"),
            ollama_url=config.get("ollama_url", "http://127.0.0.1:11434"),
            auto_seed=config.get("seed_knowledge_base"),
            enable_ollama_embeddings=bool(config.get("ollama_embeddings", True)),
        )
        set_memory_store(self.memory_store)

        self.hitl = HITLGate(safety_mode=config.get("safety_mode", "safe"))
        self.session = SessionHistory()
        self.dispatcher = ToolDispatcher(
            get_config=lambda: self.config,
            get_profile=self._active_context_profile,
            get_workspace_roots=lambda: self.workspace_roots,
            get_output_dir=lambda: self.output_dir,
            scratchpad=self.scratchpad,
        )

        self.is_interrupted = False
        self.redirect_feedback: Optional[str] = None

        # Specialized multi-agent collaborators
        max_sub = int(config.get("scope_assessment", {}).get("max_subtasks", 12))
        eval_temp = float(config.get("satisfaction_loop", {}).get("evaluator_temperature", 0.1))
        max_turns_direct = int(config.get("max_turns_direct", 15))
        max_turns_subtask = int(config.get("max_turns_subtask", 15))
        self.planner_agent = PlannerAgent(max_subtasks=max_sub)
        self.executor_agent = ExecutorAgent(
            max_turns_direct=max_turns_direct,
            max_turns_subtask=max_turns_subtask,
        )
        self.critic_agent = CriticAgent(temperature=eval_temp)
        self.bus = CollaborationBus()

        prompt_path = Path(__file__).parent.parent / "prompts" / "system.txt"
        self.base_system_prompt = (
            prompt_path.read_text(encoding="utf-8")
            if prompt_path.exists()
            else "You are a local assistant with access to:\n{workspace_roots_list}"
        )

    # ── Compatibility properties delegating to modular subsystems ─────────────

    @property
    def safety_mode(self) -> str:
        return self.hitl.safety_mode

    @safety_mode.setter
    def safety_mode(self, mode: str) -> None:
        self.hitl.set_safety_mode(mode)

    @property
    def approval_queues(self):
        return self.hitl.approval_queues

    @property
    def conversation_history(self) -> List[Dict[str, str]]:
        return self.session.messages

    @conversation_history.setter
    def conversation_history(self, value: List[Dict[str, str]]) -> None:
        self.session.messages = value

    # ── Session, provider, context & workspace configuration ──────────────────

    def reset_session(self) -> None:
        """Clear both scratchpad state and multi-turn conversation history for a new chat."""
        self.scratchpad.clear()
        self.session.clear()

    def set_safety_mode(self, mode: str) -> None:
        self.hitl.set_safety_mode(mode)

    def set_context_mode(self, mode: str) -> None:
        norm = normalize_context_mode(mode)
        if not norm:
            return
        self.context_mode = norm
        self.config["context_mode"] = norm
        profile = self._active_context_profile()
        if hasattr(self.provider, "context_window"):
            self.provider.context_window = profile["context_window"]

    def get_effective_context_mode(self) -> str:
        return self._active_context_profile()["id"]

    def set_provider(self, provider_name: str, config: Dict[str, Any]) -> None:
        self.config.update(config)
        if "context_mode" in config:
            self.context_mode = normalize_context_mode(config.get("context_mode"))
        elif self.context_mode:
            self.config["context_mode"] = self.context_mode
        self.provider_name = normalize_provider_id(provider_name)
        self.provider = get_provider(self.provider_name, self.config)
        if self.context_mode and hasattr(self.provider, "context_window"):
            self.provider.context_window = self._active_context_profile()["context_window"]

    def set_workspace_root(self, root_path: str) -> None:
        resolved = str(Path(os.path.expanduser(root_path)).resolve())
        self.workspace_roots = [resolved]
        self.scratchpad.workspace_roots = self.workspace_roots

    def interrupt(self) -> None:
        """Signal the engine to stop processing promptly."""
        self.is_interrupted = True

    def redirect(self, feedback: str) -> None:
        """Supply mid-run redirection instructions that trigger dynamic replanning."""
        fb = (feedback or "").strip()
        if fb:
            self.redirect_feedback = fb

    def submit_user_response(self, action_id: str, response_data: Dict[str, Any]) -> None:
        """Deliver user approval / input from the GUI or CLI to a waiting HITL queue."""
        self.hitl.submit_response(action_id, response_data)

    # ── Internal helpers ──────────────────────────────────────────────────────

    def _active_context_profile(self) -> Dict[str, Any]:
        prov_ctx = getattr(self.provider, "context_window", None)
        raw_ctx = int(prov_ctx) if prov_ctx else int(self.config.get("context_window", 65536) or 65536)
        return get_context_profile(mode=self.context_mode, context_window=raw_ctx)

    def _effective_context_window(self) -> int:
        return int(self._active_context_profile()["context_window"])

    def _snapshot_workspace(self) -> str:
        root = self.workspace_roots[0] if self.workspace_roots else "."
        try:
            res = list_dir(root, self.workspace_roots)
            if res.get("ok"):
                lines = [
                    f"  {'[DIR] ' if e['type'] == 'dir' else '      '}{e['name']}"
                    for e in res.get("entries", [])[:25]
                ]
                return f"{root}/\n" + "\n".join(lines)
        except Exception:
            pass
        return "(could not snapshot workspace)"

    def _build_full_system_prompt(self, memory_context: str = "") -> str:
        roots_block = "\n".join(f"- {r}" for r in self.workspace_roots) or "- ."
        base_prompt = self.base_system_prompt.replace("{workspace_roots_list}", roots_block)
        profile = self._active_context_profile()
        pad = self.scratchpad.build_agent_view(max_chars=int(profile["scratchpad_max_chars"]))
        parts = [base_prompt]
        if memory_context:
            parts.append(f"\n---\n{memory_context}\n---")
        if pad.strip():
            parts.append(f"\n---\n## Current Scratchpad State\n\n{pad}\n---")
        return "\n\n".join(parts)

    def _dispatch_tool(self, name: str, args: Dict[str, Any], action_id: str = "") -> Dict[str, Any]:
        return self.dispatcher.dispatch(name, args, action_id)

    def _run_tool_with_hitl(
        self,
        name: str,
        args: Dict[str, Any],
        tc: Dict[str, Any],
        readonly_for_subagent: bool = False,
    ) -> Generator[Dict[str, Any], None, Dict[str, Any]]:
        return (
            yield from self.hitl.run_tool(
                name=name,
                args=args,
                dispatch_fn=self._dispatch_tool,
                readonly_for_subagent=readonly_for_subagent,
                on_reject_feedback=self.redirect,
            )
        )

    def _emit_bus_msg(
        self,
        sender: str,
        recipient: str,
        message_type: str,
        summary: str,
        payload: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        return self.bus.send(sender, recipient, message_type, summary, payload).to_event()

    def _replan_remaining(
        self,
        user_prompt: str,
        completed_subtasks: List[Dict[str, Any]],
        trigger_context: str,
        feedback: str,
        next_id: int,
        workspace_snapshot: Optional[str] = None,
    ) -> Optional[List[Dict[str, Any]]]:
        revised = self.planner_agent.replan(
            provider=self.provider,
            user_request=user_prompt,
            workspace_snapshot=workspace_snapshot or self._snapshot_workspace(),
            completed_subtasks=completed_subtasks,
            trigger_context=trigger_context,
            feedback=feedback,
            bus_log=self.bus.format_recent_log(),
            scratchpad_context=self.scratchpad.build_agent_view(),
            next_id=next_id,
        )
        if revised and revised.get("subtasks"):
            return revised["subtasks"]
        return None

    # ── Main streaming orchestration entry point ──────────────────────────────

    def execute_stream(self, user_prompt: str, session_id: str = "") -> Generator[Dict[str, Any], None, None]:
        """Execute a user prompt via DIRECT fast path or multi-agent PLAN orchestration."""
        self.is_interrupted = False
        self.redirect_feedback = None
        self.bus = CollaborationBus()

        project_root = self.workspace_roots[0] if self.workspace_roots else os.getcwd()
        yield {
            "type": "run_start",
            "prompt": user_prompt,
            "project_root": project_root,
            "timestamp": datetime.datetime.now().isoformat(),
        }

        self.scratchpad.add_prompt(user_prompt)

        # 1. Recall Long-Term Memory (RAG)
        profile = self._active_context_profile()
        ctx_window = int(profile["context_window"])
        small_ctx = profile["id"] == "low"
        memory_ctx, recalled_items = get_memory_context(
            self.memory_store,
            user_prompt,
            project_root,
            top_k=int(profile["memory_top_k"]),
            max_chars=int(profile["memory_max_chars"]),
        )
        if recalled_items:
            yield {"type": "memory_recalled", "items": recalled_items}

        # 2. Classify Intent: Direct Response vs Multi-Agent Plan
        classifier_mode = self.config.get("prompt_classifier", {}).get("mode", "auto")
        route, reason = PromptClassifier(mode=classifier_mode).classify(user_prompt, provider=self.provider)
        yield {"type": "route_selected", "route": route, "reason": reason}

        # ── Fast Path: Direct Execution (delegates to unified ExecutorAgent loop) ──
        if route == "DIRECT":
            report = yield from self.executor_agent.execute_direct(
                provider=self.provider,
                system_prompt=self._build_full_system_prompt(memory_ctx),
                user_prompt=user_prompt,
                tool_runner=lambda n, a, tc: self._run_tool_with_hitl(n, a, tc, readonly_for_subagent=False),
                prior_conversation=self.session.recent_messages(profile),
                enable_thinking=self.config.get("enable_thinking", False if small_ctx else True),
                is_interrupted_fn=lambda: self.is_interrupted,
                context_window=ctx_window,
                context_label=f"{profile['label']} context",
                trigger_pct=float(profile["trigger_pct"]),
                target_pct=float(profile["target_pct"]),
                max_output_tokens=int(profile["default_max_output"]),
                on_evidence=lambda line: self.scratchpad.add_evidence([line]),
            )
            if report.get("provider_error"):
                return
            if report.get("last_response"):
                self.session.record_turn(user_prompt, report["last_response"])
            yield {"type": "complete", "timestamp": datetime.datetime.now().isoformat()}
            return

        # ── Multi-Agent Collaborative Planning & Execution Path ──
        yield from self._execute_planned_workflow(
            user_prompt=user_prompt,
            session_id=session_id,
            project_root=project_root,
            memory_ctx=memory_ctx,
            profile=profile,
        )

    def _execute_planned_workflow(
        self,
        user_prompt: str,
        session_id: str,
        project_root: str,
        memory_ctx: str,
        profile: Dict[str, Any],
    ) -> Generator[Dict[str, Any], None, None]:
        ctx_window = int(profile["context_window"])
        small_ctx = profile["id"] == "low"
        snapshot = self._snapshot_workspace()
        scratch_txt = self.scratchpad.build_agent_view(max_chars=int(profile["scratchpad_max_chars"]))
        recent_chat_summary = self.session.format_summary(profile)
        if recent_chat_summary:
            scratch_txt = f"{scratch_txt}\n\n## Recent Conversation History\n{recent_chat_summary}"

        plan_res = None
        if self.config.get("scope_assessment", {}).get("enabled", True):
            yield {"type": "planner_start"}
            plan_res = yield from self.planner_agent.plan_stream(
                provider=self.provider,
                user_request=user_prompt,
                workspace_snapshot=snapshot,
                scratchpad_context=scratch_txt,
                memory_context=memory_ctx,
                tool_runner=lambda n, a, tc: self._run_tool_with_hitl(n, a, tc, readonly_for_subagent=True),
                enable_discovery_tools=bool(
                    self.config.get("planner_discovery_tools", profile["planner_discovery_default"])
                ),
                context_window=ctx_window,
            )

        if not plan_res or not plan_res.get("subtasks"):
            plan_res = {
                "complexity": "small",
                "reasoning": "Single atomic task fallback",
                "subtasks": [{"id": 1, "title": user_prompt, "scope": user_prompt, "depends_on": []}],
            }

        subtasks: List[Dict[str, Any]] = plan_res["subtasks"]
        yield {
            "type": "plan_created",
            "complexity": plan_res.get("complexity", "medium"),
            "reasoning": plan_res.get("reasoning", ""),
            "subtasks": subtasks,
        }
        yield self._emit_bus_msg(
            "PlannerAgent",
            "Human",
            "plan_proposal",
            f"Proposed {len(subtasks)}-step plan ({plan_res.get('complexity', 'medium')}): {plan_res.get('reasoning', '')}",
            {"subtasks": subtasks},
        )

        # Pre-Execution HITL Plan Approval Gate (Safe / Strict modes when enabled)
        plan_approval_enabled = self.config.get("plan_approval", self.safety_mode in ("safe", "strict"))
        if plan_approval_enabled and self.safety_mode in ("safe", "strict"):
            resp = yield from self.hitl.await_response({
                "type": "plan_approval_required",
                "action_id": self.hitl.next_action_id("plan_approval"),
                "complexity": plan_res.get("complexity", "medium"),
                "reasoning": plan_res.get("reasoning", ""),
                "subtasks": subtasks,
            })
            if not resp.get("approved", True):
                feedback = str(resp.get("feedback", "")).strip()
                if feedback:
                    revised = self._replan_remaining(
                        user_prompt=user_prompt,
                        completed_subtasks=[],
                        trigger_context="User requested plan modification prior to execution.",
                        feedback=feedback,
                        next_id=1,
                        workspace_snapshot=snapshot,
                    )
                    if revised:
                        subtasks = revised
                        yield {
                            "type": "plan_updated",
                            "reason": f"Adapted to user feedback: {feedback}",
                            "subtasks": subtasks,
                        }
                else:
                    yield {"type": "interrupted", "message": "Plan cancelled by user before execution."}
                    yield {
                        "type": "complete",
                        "scratchpad": self.scratchpad.to_dict(),
                        "timestamp": datetime.datetime.now().isoformat(),
                    }
                    return
            elif isinstance(resp.get("subtasks"), list) and resp["subtasks"]:
                subtasks = resp["subtasks"]
                yield {"type": "plan_updated", "reason": "User edited plan steps.", "subtasks": subtasks}
            elif resp.get("feedback"):
                fb = str(resp["feedback"]).strip()
                revised = self._replan_remaining(
                    user_prompt=user_prompt,
                    completed_subtasks=[],
                    trigger_context="User added refinement instructions.",
                    feedback=fb,
                    next_id=1,
                    workspace_snapshot=snapshot,
                )
                if revised:
                    subtasks = revised
                    yield {"type": "plan_updated", "reason": f"Refined per user input: {fb}", "subtasks": subtasks}

        self.scratchpad.load_or_init(user_prompt, subtasks)

        # Dependency-Aware Adaptive Execution Loop
        task_map: Dict[int, Dict[str, Any]] = {int(st["id"]): dict(st) for st in subtasks}
        completed_ids: Set[int] = set()
        failed_ids: Set[int] = set()
        overall_solution = ""
        max_subtask_retries = min(2, int(self.config.get("satisfaction_loop", {}).get("max_retries", 2)))
        eval_enabled = bool(self.config.get("satisfaction_loop", {}).get("enabled", True))
        max_replans = 2
        replan_count = 0

        def apply_replan_to_map(new_subtasks: List[Dict[str, Any]]) -> None:
            nonlocal task_map
            task_map = {cid: task_map[cid] for cid in completed_ids}
            for item in new_subtasks:
                task_map[int(item["id"])] = dict(item)
            self.scratchpad.replace_remaining_plan(completed_ids, new_subtasks)

        while len(completed_ids) + len(failed_ids) < len(task_map):
            if self.is_interrupted:
                yield {"type": "interrupted", "message": "Execution halted by user."}
                break

            # Dynamic replanning on mid-run user redirection
            if self.redirect_feedback and replan_count < max_replans:
                fb = self.redirect_feedback
                self.redirect_feedback = None
                replan_count += 1
                yield self._emit_bus_msg("Human", "PlannerAgent", "replan_request", fb)
                revised = self._replan_remaining(
                    user_prompt=user_prompt,
                    completed_subtasks=[task_map[i] for i in sorted(completed_ids)],
                    trigger_context="User requested mid-run redirection.",
                    feedback=fb,
                    next_id=max(task_map.keys(), default=0) + 1,
                )
                if revised:
                    apply_replan_to_map(revised)
                    yield {"type": "plan_updated", "reason": f"Redirected: {fb}", "subtasks": list(task_map.values())}
                    continue

            pending = [
                st for sid, st in task_map.items()
                if sid not in completed_ids and sid not in failed_ids
            ]
            runnable = [
                st for st in pending
                if all(int(dep) in completed_ids for dep in st.get("depends_on", []))
            ]

            if not runnable:
                if failed_ids and replan_count < max_replans:
                    replan_count += 1
                    yield self._emit_bus_msg(
                        "ExecutorAgent",
                        "PlannerAgent",
                        "replan_request",
                        f"Remaining subtasks blocked by failed dependencies {sorted(failed_ids)}.",
                    )
                    revised = self._replan_remaining(
                        user_prompt=user_prompt,
                        completed_subtasks=[task_map[i] for i in sorted(completed_ids)],
                        trigger_context=f"Subtasks {sorted(failed_ids)} failed, blocking remaining dependencies.",
                        feedback="Work around failed steps or produce an alternative path.",
                        next_id=max(task_map.keys(), default=0) + 1,
                    )
                    if revised:
                        apply_replan_to_map(revised)
                        yield {
                            "type": "plan_updated",
                            "reason": "Replanned around blocked dependency.",
                            "subtasks": list(task_map.values()),
                        }
                        continue
                for st in pending:
                    self.scratchpad.mark_failed(int(st["id"]))
                    failed_ids.add(int(st["id"]))
                break

            subtask = sorted(runnable, key=lambda s: int(s["id"]))[0]
            sid = int(subtask["id"])
            yield {"type": "subtask_start", "subtask": subtask}
            yield self._emit_bus_msg(
                "PlannerAgent",
                "ExecutorAgent",
                "task_handoff",
                f"Execute [{sid}] {subtask['title']}",
                {"subtask_id": sid, "depends_on": subtask.get("depends_on", [])},
            )

            retry_guidance = ""
            attempts = 1 + (max_subtask_retries if eval_enabled else 0)
            succeeded = False
            replanned_this_step = False

            for attempt in range(1, attempts + 1):
                if self.is_interrupted:
                    break

                report = yield from self.executor_agent.execute_subtask(
                    provider=self.provider,
                    system_prompt=self._build_full_system_prompt(memory_ctx),
                    subtask=subtask,
                    tool_runner=lambda n, a, tc: self._run_tool_with_hitl(n, a, tc, readonly_for_subagent=False),
                    prior_evidence=self.scratchpad.evidence,
                    prior_conversation=self.session.recent_messages(profile),
                    retry_guidance=retry_guidance,
                    enable_thinking=self.config.get("enable_thinking", False if small_ctx else True),
                    is_interrupted_fn=lambda: self.is_interrupted,
                    context_window=ctx_window,
                    trigger_pct=float(profile["trigger_pct"]),
                    target_pct=float(profile["target_pct"]),
                    max_output_tokens=int(profile["default_max_output"]),
                )

                if report.get("provider_error"):
                    return
                if report.get("last_response"):
                    overall_solution = report["last_response"]
                if report.get("evidence_snippets"):
                    self.scratchpad.add_evidence(report["evidence_snippets"])
                if self.is_interrupted:
                    break
                if not eval_enabled:
                    succeeded = True
                    break

                yield self._emit_bus_msg(
                    "ExecutorAgent",
                    "CriticAgent",
                    "execution_report",
                    f"Completed attempt {attempt} for [{sid}] with {len(report.get('tool_records', []))} tool calls.",
                )

                verdict = yield from self.critic_agent.evaluate_stream(
                    provider=self.provider,
                    subtask=subtask,
                    report=report,
                    original_request=user_prompt,
                    tool_runner=lambda n, a, tc: self._run_tool_with_hitl(n, a, tc, readonly_for_subagent=True),
                    context_window=ctx_window,
                )

                satisfied = bool(verdict.get("satisfied", True))
                reason_txt = verdict.get("reason", "Subtask evaluated.")
                next_act = verdict.get("next_action", "")
                needs_replan = bool(verdict.get("needs_replan", False))

                yield {
                    "type": "subtask_evaluated",
                    "subtask_id": sid,
                    "attempt": attempt,
                    "satisfied": satisfied,
                    "reason": reason_txt,
                    "next_action": next_act,
                    "needs_replan": needs_replan,
                }

                if satisfied:
                    succeeded = True
                    break

                if needs_replan or attempt >= attempts:
                    if replan_count < max_replans:
                        replan_count += 1
                        yield self._emit_bus_msg(
                            "CriticAgent",
                            "PlannerAgent",
                            "replan_request",
                            f"[{sid}] failed verification: {reason_txt} | {next_act}",
                        )
                        revised = self._replan_remaining(
                            user_prompt=user_prompt,
                            completed_subtasks=[task_map[i] for i in sorted(completed_ids)],
                            trigger_context=f"Subtask [{sid}] '{subtask['title']}' failed: {reason_txt}",
                            feedback=next_act or reason_txt,
                            next_id=max(task_map.keys(), default=0) + 1,
                        )
                        if revised:
                            apply_replan_to_map(revised)
                            yield {
                                "type": "plan_updated",
                                "reason": f"CriticAgent triggered replan: {reason_txt}",
                                "subtasks": list(task_map.values()),
                            }
                            replanned_this_step = True
                            break
                    break

                yield self._emit_bus_msg(
                    "CriticAgent",
                    "ExecutorAgent",
                    "retry_guidance",
                    next_act or reason_txt,
                )
                retry_guidance = f"{reason_txt}\nNext action: {next_act}"

            if succeeded:
                self.scratchpad.mark_done(sid)
                completed_ids.add(sid)
            elif not replanned_this_step:
                self.scratchpad.mark_failed(sid)
                failed_ids.add(sid)

        if overall_solution:
            self.session.record_turn(user_prompt, overall_solution)

        harvest_session_memory(
            memory_store=self.memory_store,
            project_path=project_root,
            session_id=session_id or f"sess_{int(time.time())}",
            goal=user_prompt,
            discoveries=self.scratchpad.discoveries,
            notes=self.scratchpad.notes,
            solution_summary=overall_solution,
        )

        yield {
            "type": "complete",
            "scratchpad": self.scratchpad.to_dict(),
            "agent_messages": [m.to_dict() for m in self.bus.messages],
            "timestamp": datetime.datetime.now().isoformat(),
        }
