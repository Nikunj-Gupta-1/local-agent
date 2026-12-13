# Local Agent

> [!NOTE]
> Looking for the faster, cross-platform Rust + React/TypeScript rewrite with strict UTF-8 streaming and a Tailscale-ready desktop/mobile PWA? Check out **[Local-Agent-Rs](https://github.com/Nikunj-Gupta-1/Local-Agent-Rs)** (an AI-assisted port of this Python project).

A privacy-preserving autonomous coding and workspace assistant with a native macOS CustomTkinter desktop app, an interactive terminal CLI, a modular 3-agent collaborative orchestration loop (`PlannerAgent`, `ExecutorAgent`, `CriticAgent`), persistent multi-turn session history, hybrid BM25 + vector Long-Term Memory RAG, selectable Context Window Modes (`Low 16k` / `Normal 64k` / `High 128k+`), and multi-provider AI support (**Magnitude**, **OpenRouter**, any **OpenAI-compatible `/v1` API**, **Local Ollama**, and **Google Gemini**).

![Local Agent Desktop UI — Task Plan & HITL Tool Authorization](assets/desktop_ui.jpg)

<details>
<summary>System Architecture Diagram</summary>

![System Architecture Diagram](architecture_diagram.jpg)

</details>

---

## Highlights

* **Unified Multi-Provider Layer (`core/providers/`)**:
  * **Magnitude (`MagnitudeProvider`)**: First-class support for local or remote [Magnitude](https://magnitude.dev) servers (`http://<IP>:10100/inference/v1`) with Bearer **Network Access Key** auth, bare-IP URL auto-normalization (type just `10.30.90.212`), configurable connect/prefill timeouts (`15s` / `600s`), automatic retry with backoff on HTTP `503`/`429` overload and HTTP `500` prefix-cache residency errors, null-safe tool-call delta merging, and inline `<think>...</think>` separation.
  * **OpenRouter (`OpenRouterProvider`)**: Direct cloud access to hundreds of models via `https://openrouter.ai/api/v1` with API key auth (`openrouter_api_key` or `OPENROUTER_API_KEY`), live `/models` discovery, attribution headers, and full shared SSE streaming & tool-calling support.
  * **Any Standard OpenAI-Compatible API (`OpenAICompatibleProvider`)**: Connect to LM Studio, vLLM, llama.cpp, Groq, Together, Jan, or any standard `/v1` endpoint with live `/models` discovery and editable custom model IDs.
  * **Local Ollama** and **Google Gemini** share the same `BaseProvider` streaming contract.
* **Selectable Context Window Modes & Budget Manager (`core/context.py`)**:
  * Switch live in the GUI, CLI (`/mode`), or `config.yaml` between:
    * **Low (`16k`)**: Tight file (`12 KB` / `150` lines), directory (`60` entries), and command (`2,000` chars) caps with early multi-pass tool eviction (`65% → 48%`).
    * **Normal (`64k`)**: Balanced limits (`48 KB` / `300` lines / `120` entries / `4,000` cmd chars, eviction at `75% → 55%`).
    * **High (`128k+`)**: Full limits for large local or cloud models (`64 KB` / `500` lines / `200` entries / `6,000` cmd chars, eviction at `80% → 60%`).
  * Honors top-level `max_file_bytes` / `max_command_output_chars` config caps as upper-bound overrides, counts serialized `TOOLS_SCHEMA` in token estimates, preserves atomic `assistant(tool_calls) + tool` turn pairs during pruning, and dynamically clamps `max_tokens`.
* **Modular Core Engine (`core/`)**:
  * **`AgentEngine` (`core/engine.py`)**: Orchestrates `SessionHistory` (`core/session.py`), `HITLGate` (`core/hitl.py`), `ToolDispatcher` (`core/tool_dispatcher.py`), `ScratchpadManager` (`core/scratchpad.py`), `MemoryStore` (`core/memory/`), and `PromptClassifier` (`core/classifier.py`).
  * **Unified `ExecutorAgent` (`core/agents/executor_agent.py`)**: Single shared tool-calling execution loop powering both `DIRECT` fast-path turns and planned subtasks, with automatic context compaction, empty-thinking recovery, and guaranteed final synthesis (`tools=None`) if a turn limit is reached.
  * **`PlannerAgent` & `CriticAgent` (`core/agents/`)**: Dependency-linked DAG planning (`depends_on`), dynamic replanning, and independent read-only verification communicating over `CollaborationBus` (`core/agents/bus.py`).
* **Local Hybrid BM25 + Vector RAG (`core/memory/`)**:
  * SQLite store (`data/memory/memory.db`) seeded with `knowledge/agent_kb.json`, combining Okapi BM25 ranking with Ollama `nomic-embed-text` embeddings and a zero-latency offline circuit-breaker fallback to pure-Python hashed character-trigram vectors when Ollama isn't running locally.
* **Human-in-the-Loop (HITL) Governance (`core/hitl.py`)**:
  * **Pre-Execution Plan Review**: Inspect, approve, revise with feedback, or cancel generated plans before execution in `Safe`/`Strict` modes.
  * **Tool Authorization Gate**: `Safe` (reads auto-run; writes/edits/shell require authorization + optional feedback), `Auto`, and `Strict` modes.
  * **Interactive Clarification & Mid-Run Redirect**: `ask_user` pauses for answers; **Interrupt** halts or feeds dynamic redirection instructions.
* **Native Desktop GUI & Terminal CLI**:
  * **Native Desktop GUI (`gui/`)**: Modular CustomTkinter app (`gui/app.py`, `gui/dialogs.py`, `gui/chat_widgets.py`, `gui/theme.py`) with a responsive non-overlapping header and control bar, quick endpoint bar with **⚡ Connect** + live model fetching, `Low 16k | Normal 64k | High 128k+` context selector, unclipped `Thinking` & `Critic` switches synced with Settings, collapsible thinking boxes, auto-resizing reply cards with Copy button, and a live status footer.
  * **Terminal CLI (`cli/` + `agent.py`)**: Thin interactive CLI running directly on `AgentEngine` with provider setup wizard, `--provider` / `--model` / `--context` / `--safety` / `--no-prompt` flags, interactive HITL approvals, and live slash commands (`/mode`, `/safety`, `/thinking`, `/critic`, `/plan`, `/memory`, `/new`, `/help`).

---

## Installation & Setup

### 1. Clone & Install Dependencies
```bash
git clone https://github.com/Nikunj-Gupta-1/local-agent.git
cd local-agent
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 2. Configure Your Workspace & Provider
Copy the example config (never commit `config.yaml` or API keys — `config.yaml` is gitignored):
```bash
cp config.yaml.example config.yaml
```
Edit `config.yaml` to set `workspace_roots`, `output_dir`, `log_dir`, and your provider/API settings (or configure providers directly inside the GUI **Settings (⚙)** modal).

### 3. Quick Start

* **Launch Native Desktop App (default):**
  ```bash
  ./venv/bin/python run_app.py
  ```
* **Launch Terminal CLI:**
  ```bash
  ./venv/bin/python agent.py
  # or skip the setup prompt and use config.yaml directly:
  ./venv/bin/python agent.py --no-prompt
  # or launch CLI via run_app.py:
  ./venv/bin/python run_app.py --cli
  ```

### Connecting to OpenRouter
1. Get an API key from [openrouter.ai](https://openrouter.ai) and either export `OPENROUTER_API_KEY` or paste it into **⚙ Settings → OpenRouter Cloud API**.
2. Select **OpenRouter** in the provider dropdown (or CLI startup menu), click **↻ Models** to fetch available models, and choose a model such as `openrouter/auto`, `anthropic/claude-sonnet-4`, or `google/gemini-2.5-flash`.

### Connecting to Remote Magnitude
1. On the remote machine running **Magnitude**, enable **Settings → Network → Network access** and copy the **Network Access Key**.
2. Paste the key into **⚙ Settings → Magnitude**, select **Magnitude** in the header dropdown, enter the remote IP (e.g. `10.30.90.212`), and click **⚡ Connect**.
3. Pick `Low 16k`, `Normal 64k`, or `High 128k+` and toggle **Thinking** / **Critic** anytime on the control bar.

---

## Architecture Overview

```
local-agent/
├── run_app.py                 ← Desktop GUI (default) & CLI (--cli) launcher
├── agent.py                   ← Terminal CLI entry point (delegates to cli/)
├── requirements.txt           ← Minimal runtime dependencies (CustomTkinter, PyYAML, requests)
├── config.yaml.example        ← Template configuration (no secrets)
├── knowledge/
│   └── agent_kb.json          ← Curated seed RAG knowledge base
├── core/
│   ├── config.py              ← Shared config I/O, URL normalization, provider↔model sync & limit caps
│   ├── context.py             ← Context Mode profiles (16k/64k/128k+), eviction & max_tokens
│   ├── classifier.py          ← 2-tier prompt intent classifier (DIRECT vs PLAN)
│   ├── session.py             ← Bounded multi-turn conversation history
│   ├── hitl.py                ← HITL safety policy & non-deadlocking approval queues
│   ├── tool_dispatcher.py     ← Workspace-guarded tool dispatch with effective limits
│   ├── scratchpad.py          ← Persistent scratchpad & bounded agent context view
│   ├── tools_schema.py        ← JSON schemas for 12 tools & shared tool-call parser
│   ├── engine.py              ← Multi-agent event-streaming orchestrator
│   ├── agents/
│   │   ├── bus.py             ← Inter-agent CollaborationBus & AgentMessage
│   │   ├── planner_agent.py   ← Discovery, DAG planning & dynamic replanning
│   │   ├── executor_agent.py  ← Unified tool loop (DIRECT & subtask) + guaranteed synthesis
│   │   └── critic_agent.py    ← Read-only verification & retry/replan critic
│   ├── memory/
│   │   ├── store.py           ← SQLite hybrid BM25 + vector store (Ollama + offline cooldown trigram fallback)
│   │   ├── indexer.py         ← Session memory harvester
│   │   └── hook.py            ← Bounded cited [MEM-...] context injection hook
│   └── providers/
│       ├── base.py            ← Unified BaseProvider streaming interface
│       ├── openai_compatible_provider.py ← Shared OpenAI SSE provider & MagnitudeProvider
│       ├── openrouter_provider.py        ← OpenRouter provider (inherits OpenAICompatibleProvider)
│       ├── ollama_provider.py            ← Local Ollama provider
│       └── gemini_provider.py            ← Google Gemini provider
├── gui/
│   ├── theme.py               ← Design tokens, fonts & context-mode labels
│   ├── dialogs.py             ← SettingsDialog, MemoryDialog & ScratchpadDialog
│   ├── chat_widgets.py        ← ChatFeed & collapsible thinking / approval / tool cards
│   └── app.py                 ← LocalAgentApp desktop window controller
├── cli/
│   ├── formatting.py          ← ANSI styling & JSONL session audit logger
│   └── app.py                 ← Interactive terminal CLI powered by AgentEngine
├── tools/
│   ├── guards.py              ← Shared workspace-root path guards
│   ├── files.py               ← Bounded list, search, read, line-range read & stat tools
│   ├── editing.py             ← Line-range editor with automatic backups
│   ├── shell.py               ← Blocked-pattern guarded shell runner
│   ├── writer.py              ← Output-dir confined file writer
│   ├── notify.py              ← macOS desktop notifications
│   └── memory.py              ← On-demand RAG recall tool
├── prompts/system.txt         ← Lean dynamic system prompt template
└── tests/                     ← Automated unit & integration test suite
```

---

## Running Automated Tests

```bash
./venv/bin/python -m unittest discover -s tests -v
```
