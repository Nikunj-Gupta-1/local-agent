# Local Agent

A privacy-preserving autonomous coding and workspace assistant equipped with a native macOS CustomTkinter desktop app, an optional Flask SSE Web UI, a terminal CLI, a 3-agent collaborative orchestration loop (`PlannerAgent`, `ExecutorAgent`, `CriticAgent`), persistent multi-turn session memory, hybrid BM25 + vector Long-Term Memory RAG, selectable Context Window Modes (`Low 16k` / `Normal 64k` / `High 128k+`), and multi-provider AI support (**Magnitude**, any **OpenAI-compatible `/v1` API**, **Ollama**, **Google Gemini**, and **NVIDIA NIM**).

![Local Agent Desktop UI — Task Plan & HITL Tool Authorization](assets/desktop_ui.jpg)

<details>
<summary>System Architecture Diagram</summary>

![System Architecture Diagram](architecture_diagram.jpg)

</details>

---

## Highlights

* **Multi-Provider AI Support (`core/providers/`)**:
  * **Magnitude (`MagnitudeProvider`)**: First-class support for local or remote [Magnitude](https://magnitude.dev) servers (`http://<IP>:10100/inference/v1`) with Bearer **Network Access Key** auth, bare-IP URL auto-normalization (type just `10.30.90.212`), configurable connect/prefill timeouts (`15s` / `600s`), immediate stream closing, automatic retry with backoff on HTTP `503`/`429` overload and HTTP `500` prefix-cache residency errors, null-safe tool-call delta merging, and inline `<think>...</think>` separation.
  * **Any Standard OpenAI-Compatible API (`OpenAICompatibleProvider`)**: Connect to LM Studio, vLLM, llama.cpp, OpenRouter, Groq, Together, Jan, or any standard `/v1` endpoint with live `/models` discovery and fully editable custom model IDs.
  * **Local Ollama**, **Google Gemini**, and **NVIDIA NIM** all share the unified `BaseProvider` streaming interface.
* **Selectable Context Window Modes & Budget Manager (`core/context.py`)**:
  * Switch live in the GUI, Web UI, CLI, or `config.yaml` between:
    * **Low (`16k`)**: Tight file (`12 KB` / `150` lines), directory (`60` entries), and command (`2,000` chars) caps with early multi-pass tool eviction (`65% → 48%`).
    * **Normal (`64k`)**: Balanced limits (`48 KB` / `300` lines / `120` entries / `4,000` cmd chars, eviction at `75% → 55%`).
    * **High (`128k+`)**: Full limits for large local or cloud models (`64 KB` / `500` lines / `200` entries / `6,000` cmd chars, eviction at `80% → 60%`).
  * Counts serialized `TOOLS_SCHEMA` in token estimates, preserves atomic `assistant(tool_calls) + tool` turn pairs during pruning, and dynamically clamps `max_tokens` so requests never exceed the active window.
* **Persistent Multi-Turn Session History & Reliable Tool Loops (`core/engine.py`)**:
  * Retains bounded multi-turn conversation history across follow-up prompts in both `DIRECT` and `PLAN` paths (cleared via **+ New Session** / **+ New Task**), and records `DIRECT`-mode tool evidence into `output/scratchpad.md`.
  * Guarantees a final synthesis turn (`tools=None`) if a tool-call turn limit is reached, and automatically recovers if a reasoning model exhausts output tokens inside thinking without emitting final text.
* **Multi-Agent Collaborative Architecture (`core/agents/`)**:
  * **`PlannerAgent` (`core/agents/planner_agent.py`)**: Uses optional read-only discovery tools and `ask_user` to detect ambiguities, builds a dependency-linked subtask DAG (`depends_on`), and dynamically replans when tasks fail or user requirements change.
  * **`ExecutorAgent` (`core/agents/executor_agent.py`)**: Runs scoped tool-calling loops (`TOOLS_SCHEMA`) with automatic context compaction, records verified tool evidence into `output/scratchpad.md`, and submits structured `ExecutionReport`s.
  * **`CriticAgent` (`core/agents/critic_agent.py`)**: Independently inspects workspace artifacts with read-only tools and returns structured verdicts (`satisfied`, `next_action`, `needs_replan`) driving retries or dynamic replanning over `CollaborationBus` (`core/agents/bus.py`). Can be toggled live from the GUI/Web bar on slower remote hardware.
* **2-Tier Prompt Intent Classifier (`core/classifier.py`)**: Routes simple conversational/Q&A requests (`DIRECT`) in `<1 ms` via Tier-1 regex matching (without letting greeting prefixes swallow multi-file workspace requests) and reserves multi-agent decomposition (`PLAN`) for complex engineering tasks via regex + Tier-2 LLM classification.
* **Local Hybrid BM25 + Vector RAG (`core/memory/`)**: SQLite store (`data/memory/memory.db`) seeded with `knowledge/agent_kb.json`, combining Okapi BM25 ranking with Ollama `nomic-embed-text` embeddings (falling back automatically to pure-Python hashed character-trigram vectors when Ollama isn't running locally), injecting cited `[MEM-...]` context and harvesting session knowledge automatically.
* **Human-in-the-Loop (HITL) Governance**:
  * **Pre-Execution Plan Review**: Inspect, approve, revise with feedback, or cancel generated plans before execution in `Safe`/`Strict` modes.
  * **Tool Authorization Gate**: `Safe` (reads auto-run; writes/edits/shell require `[Authorize]`/`[Reject]` + optional feedback), `Auto`, and `Strict` modes.
  * **Interactive Clarification & Mid-Run Redirect**: `ask_user` pauses for user answers; **Interrupt** supports halting or supplying dynamic redirection instructions.
* **Native Desktop, Web & CLI Interfaces**:
  * **Native Desktop GUI (`gui/app.py`)**: Standalone CustomTkinter window (`./venv/bin/python run_app.py`) featuring a quick remote Host/IP bar with **⚡ Connect** + live model fetching, editable model selector with remembered custom models, `Low 16k | Normal 64k | High 128k+` context mode selector, live `Thinking` & `Critic` toggles, auto-resizing reply cards with Copy button, and a live status footer.
  * **Web Interface (`server/api.py`)**: Flask REST + SSE UI at `http://127.0.0.1:5000` (`./venv/bin/python run_app.py --web`) with matching provider/model/endpoint/context-mode controls and live status/error banners.
  * **CLI (`agent.py`)**: Terminal mode (`./venv/bin/python agent.py`) supporting Ollama, NVIDIA NIM, Magnitude, and any custom OpenAI-compatible API with interactive `/models` selection and context-mode choice.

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
Edit `config.yaml` to set `workspace_roots`, `output_dir`, `log_dir`, and your model/API settings (or configure providers directly inside the GUI **Settings (⚙)** modal).

### 3. Connecting to Remote Magnitude (Another Device on Your Network)
No local LLM needs to run on this machine — embeddings automatically fall back to pure-Python trigrams when Ollama isn't running.

1. On the remote machine running **Magnitude**, enable **Settings → Network → Network access** and copy the **Network Access Key**.
2. In Magnitude's model settings, keep **Max Output Tokens** reasonable (e.g., `4096–8192` rather than `50k`) so each request leaves enough VRAM/RAM headroom for back-to-back tool calls.
3. Launch Local Agent (`./venv/bin/python run_app.py`), open **⚙ Settings → Magnitude**, paste your **Network Access Key**, and click **Save Settings**.
4. Switch the header provider dropdown to **Magnitude**, type the remote machine's IP (e.g. `10.30.90.212` — auto-expands to `http://10.30.90.212:10100/inference/v1`) into the **Magnitude IP / URL** bar, and click **⚡ Connect** to populate all loaded models into the model selector.
5. Pick your context mode on the control bar:
   * **`Low 16k`** for 16k-context models (and optionally toggle **Critic** / **Thinking** off for slower ~10 tok/sec models).
   * **`Normal 64k`** for 64k-context models.
   * **`High 128k+`** for cloud or large-context models.

### 4. Local Inference with Ollama (Optional)
```bash
ollama serve
ollama pull gemma4-e4b-64k:latest   # or any local tool-capable model
```

---

## Quick Start & Reproducing Demonstrations

* **Launch Native Desktop App (default):**
  ```bash
  ./venv/bin/python run_app.py
  ```
* **Launch Web UI (`http://127.0.0.1:5000`):**
  ```bash
  ./venv/bin/python run_app.py --web
  ```
* **Launch Terminal CLI:**
  ```bash
  ./venv/bin/python agent.py
  ```

### Suggested Demonstration Prompts
1. **Direct Fast-Path:** `"tell me how i can multiply 2 matrices"` → routes to `DIRECT` in `<1 ms` with zero planner overhead.
2. **Multi-Turn Workspace Follow-Up:** Ask `"summarize the files in this workspace"`, then follow up with `"what are the top 5 items from that list?"` → uses persistent session history and recorded tool evidence without re-searching the entire directory.
3. **Multi-Agent Planning & HITL:** `"build a python calculator module with tests"` in **Safe** mode → shows `PlannerAgent` DAG, Pre-Execution Plan Review gate, `ExecutorAgent` tool approval cards, `CriticAgent` verification verdicts, and inter-agent messages.
4. **Clarification (`ask_user`):** `"export a summary report from workspace data"` → agent pauses to confirm format/filename before writing.
5. **Local RAG Recall:** Open the **Memory** window to inspect seeded/harvested entries and ask `"what safety boundaries does Local Agent enforce?"` to observe `[MEM-...]` citation injection.

---

## Architecture Overview

```
local-agent/
├── run_app.py                 ← Desktop & Web app launcher (--web for web mode)
├── agent.py                   ← Interactive CLI agent (Ollama, NIM, Magnitude, OpenAI API)
├── requirements.txt           ← Python dependencies
├── config.yaml.example        ← Safe template configuration (no secrets)
├── architecture_diagram.jpg   ← High-resolution system architecture diagram
├── knowledge/
│   └── agent_kb.json          ← Curated seed RAG knowledge base
├── core/
│   ├── engine.py              ← Multi-agent event-streaming orchestrator + session history
│   ├── context.py             ← Context Mode profiles (16k/64k/128k+), eviction & max_tokens
│   ├── classifier.py          ← 2-tier prompt intent classifier (DIRECT vs PLAN)
│   ├── planner.py             ← Planner facade delegating to PlannerAgent
│   ├── evaluator.py           ← Evaluator facade delegating to CriticAgent
│   ├── scratchpad.py          ← Persistent scratchpad & bounded agent context view
│   ├── tools_schema.py        ← JSON schemas for 12 tools
│   ├── agents/
│   │   ├── bus.py             ← Inter-agent CollaborationBus & AgentMessage
│   │   ├── planner_agent.py   ← Discovery, DAG planning & dynamic replanning
│   │   ├── executor_agent.py  ← Tool-using execution specialist + guaranteed synthesis
│   │   └── critic_agent.py    ← Read-only verification & retry/replan critic
│   ├── memory/
│   │   ├── store.py           ← SQLite hybrid BM25 + vector store (Ollama + trigram fallback)
│   │   ├── indexer.py         ← Session memory harvester
│   │   └── hook.py            ← Bounded cited [MEM-...] context injection hook
│   └── providers/             ← BaseProvider, Magnitude, OpenAI-Compatible, Ollama, Gemini, NIM
├── gui/app.py                 ← Standalone native macOS desktop GUI
├── server/                    ← Flask REST/SSE backend & web frontend
├── tools/                     ← Workspace-guarded file (capped), edit, shell, notify, RAG tools
├── prompts/system.txt         ← Lean dynamic system prompt template
└── tests/                     ← 36 automated unit & integration tests
```

---

## Running Automated Tests

```bash
./venv/bin/python -m unittest discover tests -v
```
