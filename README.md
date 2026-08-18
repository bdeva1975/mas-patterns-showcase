# MAS Patterns Showcase

**Eight multi-agent AI architecture patterns. One codebase. Live agent visualization.**

Watch supervisors delegate, agents hand off conversations, reasoning trees get pruned,
and orchestrators re-plan mid-flight — every pattern streams its agent activity live
to your browser via SSE.

> Works with **OpenAI** and **Anthropic** APIs. Runs locally with `uvicorn` + `vite`. No database, no Docker required.

## The eight patterns

| # | Pattern | Business demo | What it teaches |
|---|---------|--------------|-----------------|
| 1 | **Simple Sequential** | ReleaseNotesGen — git log → release notes | Code-scripted relay; the predictable baseline |
| 2 | **Chain-of-Agents** | ContractPipeline — multi-specialist contract review | Accumulating dossier vs replaced artifact |
| 3 | **Supervisor Network** | DiligenceBot — startup due-diligence memo | LLM decomposition + parallel workers, hub-and-spoke |
| 4 | **Hand-Off** | TriageDesk — support triage with escalation | Lateral control transfer, no central boss |
| 5 | **Tree-of-Thoughts** | PricingLab — pricing strategy search | Branch → score → prune → deepen (one mind deliberating) |
| 6 | **Semantic Consensus** | SecondOpinion — GPT vs Claude claim panel | Cross-model debate; honest disagreement |
| 7 | **Magentic** | EventOps — event planning that survives a cancelled venue | Task ledger + progress review + re-planning |
| 8 | **Hierarchical Network** | NewsroomAI — autonomous newsroom | Supervisors of supervisors; desk-level autonomy |

## Quickstart

```bash
git clone https://github.com/bdeva1975/mas-patterns-showcase.git
cd mas-patterns-showcase

# Backend
cd backend
python -m venv .venv
.venv/Scripts/activate        # Windows  |  source .venv/bin/activate on macOS/Linux
pip install -r requirements.txt
cp ../.env.example ../.env    # then add your API key(s)
uvicorn main:app --reload --port 8000

# Frontend (second terminal)
cd frontend
npm install
npm run dev                   # open http://localhost:5173
```

One API key is enough — every pattern runs on OpenAI *or* Anthropic
(Pattern 6 is best with both, since cross-model debate is its point).

## How it works

Every pattern is a single async function emitting a **shared event vocabulary**
(`agent_started`, `llm_call`, `handoff`, `branch_scored`, `replan`, ...) onto an
in-process bus. FastAPI streams the bus over SSE; one React timeline component
renders all eight patterns. Adding pattern #9 = one Python file + two lines.

```
React UI  ←SSE←  FastAPI  ←queue←  pattern runner  →  OpenAI / Anthropic
```

Corporate proxy? Already handled — `truststore` makes Python use your OS
certificate store, so TLS-inspecting networks (Netskope, Zscaler) work out of the box.

## Design choices worth stealing

- **Replacement vs accumulation** — Pattern 1 does `artifact = ...`, Pattern 2 does `dossier += ...`. One character of spirit, an architecture of difference.
- **Tolerant JSON extraction** — LLMs fence their JSON no matter what you tell them; `core/json_utils.py` parses strict → fenced → first balanced block.
- **Every run ends** — pattern crashes become visible `run_error` events, never silent dead streams.
- **Scripted curveball** — Pattern 7 injects a venue cancellation into a worker's output so every demo shows re-planning, not just the happy path.

## License

MIT