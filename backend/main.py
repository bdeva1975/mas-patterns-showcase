"""MAS Patterns Showcase — FastAPI backend."""

import asyncio
from typing import Awaitable, Callable

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from sse_starlette.sse import EventSourceResponse

from core.events import EventType, bus
from core.schemas import PatternInfo, RunAccepted, RunRequest

app = FastAPI(title="MAS Patterns Showcase", version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],  # Vite dev server
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# Pattern registry: id -> (info, runner). Each pattern module registers here.
# A runner receives (run_id, request) and emits events on the bus as it works.
# ---------------------------------------------------------------------------
Runner = Callable[[str, RunRequest], Awaitable[None]]
PATTERNS: dict[str, tuple[PatternInfo, Runner]] = {}


def register(info: PatternInfo, runner: Runner) -> None:
    PATTERNS[info.id] = (info, runner)


# --- Built-in demo pattern: proves the SSE pipeline without any LLM ---------
async def _demo_runner(run_id: str, req: RunRequest) -> None:
    agents = ["planner", "researcher", "writer"]
    await bus.emit(run_id, EventType.RUN_STARTED, detail=f"Demo run for: {req.input_text}")
    for agent in agents:
        await bus.emit(run_id, EventType.AGENT_STARTED, agent=agent)
        await asyncio.sleep(1.0)
        await bus.emit(run_id, EventType.LLM_CALL, agent=agent, detail="(simulated call)")
        await asyncio.sleep(1.0)
        await bus.emit(run_id, EventType.AGENT_FINISHED, agent=agent, detail=f"{agent} done")
    await bus.emit(run_id, EventType.RUN_FINISHED, detail="Demo complete", result="All agents finished.")
    await bus.close_run(run_id)


register(
    PatternInfo(
        id="demo",
        name="Pipeline demo",
        tagline="Simulated three-agent run to test the event stream",
        category="internal",
        business_case="Smoke test",
    ),
    _demo_runner,
)

from patterns.p1_sequential.pattern import INFO as SEQ_INFO, run as seq_run

register(SEQ_INFO, seq_run)

from patterns.p2_chain.pattern import INFO as CHAIN_INFO, run as chain_run

register(CHAIN_INFO, chain_run)

from patterns.p3_supervisor.pattern import INFO as SUP_INFO, run as sup_run

register(SUP_INFO, sup_run)

from patterns.p4_handoff.pattern import INFO as HANDOFF_INFO, run as handoff_run

register(HANDOFF_INFO, handoff_run)

from patterns.p5_tot.pattern import INFO as TOT_INFO, run as tot_run

register(TOT_INFO, tot_run)

from patterns.p6_consensus.pattern import INFO as CONS_INFO, run as cons_run

register(CONS_INFO, cons_run)

from patterns.p7_magentic.pattern import INFO as MAG_INFO, run as mag_run

register(MAG_INFO, mag_run)

from patterns.p8_hierarchical.pattern import INFO as HIER_INFO, run as hier_run

register(HIER_INFO, hier_run)

# ---------------------------------------------------------------------------


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/api/patterns", response_model=list[PatternInfo])
async def list_patterns() -> list[PatternInfo]:
    return [info for info, _ in PATTERNS.values()]


@app.post("/api/patterns/{pattern_id}/run", response_model=RunAccepted)
async def run_pattern(pattern_id: str, req: RunRequest) -> RunAccepted:
    entry = PATTERNS.get(pattern_id)
    if entry is None:
        raise HTTPException(404, f"Unknown pattern: {pattern_id}")
    _, runner = entry
    run_id = bus.create_run()

    async def _guarded() -> None:
        try:
            await runner(run_id, req)
        except Exception as exc:  # noqa: BLE001 — surface anything to the UI
            await bus.emit(run_id, EventType.RUN_ERROR, detail=str(exc))
            await bus.close_run(run_id)

    asyncio.create_task(_guarded())
    return RunAccepted(run_id=run_id, stream_url=f"/api/runs/{run_id}/stream")


@app.get("/api/runs/{run_id}/stream")
async def stream_run(run_id: str) -> EventSourceResponse:
    return EventSourceResponse(bus.subscribe(run_id))