"""Pattern 7 — Magentic Orchestration.

Business case: EventOps. An orchestrator plans a corporate event by
maintaining an explicit TASK LEDGER (facts, guesses, plan) and a PROGRESS
LEDGER. It delegates steps to workers, reviews progress after each one,
and RE-PLANS when reality changes. A scripted curveball ("venue cancelled")
is injected mid-run so every demo shows the recovery behaviour — the thing
that distinguishes Magentic from a plain Supervisor.
"""

import json

from langchain_core.messages import HumanMessage, SystemMessage

from core.events import EventType, bus
from core.json_utils import extract_json
from core.llm_factory import get_llm
from core.schemas import PatternInfo, RunRequest

INFO = PatternInfo(
    id="magentic",
    name="7 · Magentic — EventOps",
    tagline="Ledger-driven orchestrator: plan → execute → review → RE-PLAN on curveball",
    category="Centralized orchestration",
    business_case="Corporate event planning that survives a venue cancellation",
)

WORKERS = {
    "venue_scout": "You research and propose venues with capacity/cost estimates.",
    "logistics": "You handle catering, AV, transport, and scheduling details.",
    "comms": "You draft invitations, agendas, and attendee communications.",
}

PLAN_PROMPT = (
    "You are a Magentic orchestrator planning a corporate event. Build the "
    "initial task ledger. Respond ONLY with JSON (no fences): "
    '{"facts": ["<known from the request>"], "guesses": ["<assumptions>"], '
    '"plan": [{"worker": "venue_scout"|"logistics"|"comms", "task": "<instruction>"}]} '
    "Plan 3-4 steps, at most one step per worker unless truly needed."
)

REVIEW_PROMPT = (
    "You are the orchestrator reviewing progress. Given the ledger and the "
    "latest worker output (which may contain NEW EVENTS), decide. Respond ONLY "
    'with JSON (no fences): {"status": "on_track" | "replan", '
    '"new_facts": ["<facts learned>"], '
    '"revised_plan": [{"worker": "...", "task": "..."}] or null, '
    '"reason": "<one line>"}. '
    "Use replan ONLY if the new information invalidates remaining steps."
)

FINAL_PROMPT = (
    "You are the orchestrator. Produce the final event plan in markdown from the "
    "ledger: Overview, Venue, Logistics, Communications, and a Changes section "
    "honestly noting any mid-flight re-planning and why."
)

CURVEBALL = (
    "\n\n[NEW EVENT — URGENT]: The venue just emailed — they are CANCELLING the "
    "booking due to double-booking. A replacement venue must be found and all "
    "dependent arrangements revisited."
)

MAX_STEPS = 6


async def run(run_id: str, req: RunRequest) -> None:
    llm = get_llm(provider=req.provider, model=req.model)
    inject_curveball = req.options.get("curveball", True)

    # 1. Initial ledger
    await bus.emit(run_id, EventType.RUN_STARTED, detail="Building task ledger")
    await bus.emit(run_id, EventType.AGENT_STARTED, agent="orchestrator", detail="Planning")
    await bus.emit(run_id, EventType.LLM_CALL, agent="orchestrator", detail="initial plan")
    try:
        ledger = extract_json((await llm.ainvoke(
            [SystemMessage(content=PLAN_PROMPT), HumanMessage(content=req.input_text)]
        )).content)
    except json.JSONDecodeError:
        await bus.emit(run_id, EventType.RUN_ERROR, detail="Initial plan unparseable")
        await bus.close_run(run_id)
        return
    ledger.setdefault("facts", []); ledger.setdefault("guesses", []); ledger.setdefault("plan", [])
    progress: list[str] = []
    await bus.emit(
        run_id, EventType.AGENT_FINISHED, agent="orchestrator",
        detail=f"Ledger ready: {len(ledger['plan'])} steps",
        output=json.dumps(ledger, indent=2),
    )

    # 2. Execute-review loop
    steps_done = 0
    curveball_fired = False
    while ledger["plan"] and steps_done < MAX_STEPS:
        step = ledger["plan"].pop(0)
        worker, task = step.get("worker", "logistics"), step.get("task", "")
        if worker not in WORKERS:
            worker = "logistics"
        steps_done += 1

        await bus.emit(run_id, EventType.AGENT_STARTED, agent=worker, detail=task[:120])
        await bus.emit(run_id, EventType.LLM_CALL, agent=worker, detail=llm.__class__.__name__)
        result = await llm.ainvoke(
            [
                SystemMessage(content=f"{WORKERS[worker]} Be concise: max ~150 words."),
                HumanMessage(content=f"Event request:\n{req.input_text}\n\nKnown facts:\n{json.dumps(ledger['facts'])}\n\nYour task:\n{task}"),
            ]
        )
        output = result.content
        # Inject the curveball into the FIRST completed step's output
        if inject_curveball and not curveball_fired:
            output += CURVEBALL
            curveball_fired = True
        progress.append(f"[{worker}] {task}\n{output}")
        await bus.emit(run_id, EventType.AGENT_FINISHED, agent=worker, detail=f"{worker} step done", output=output)

        # Orchestrator reviews
        await bus.emit(run_id, EventType.AGENT_STARTED, agent="orchestrator", detail="Reviewing progress")
        await bus.emit(run_id, EventType.LLM_CALL, agent="orchestrator", detail="review")
        try:
            review = extract_json((await llm.ainvoke(
                [
                    SystemMessage(content=REVIEW_PROMPT),
                    HumanMessage(content=(
                        f"Ledger:\n{json.dumps(ledger, indent=2)}\n\n"
                        f"Latest worker output:\n{output}\n\n"
                        f"Remaining plan steps: {len(ledger['plan'])}"
                    )),
                ]
            )).content)
        except json.JSONDecodeError:
            review = {"status": "on_track", "new_facts": [], "revised_plan": None, "reason": "review unparseable; continuing"}

        ledger["facts"].extend(review.get("new_facts") or [])
        if review.get("status") == "replan" and review.get("revised_plan"):
            ledger["plan"] = review["revised_plan"]
            await bus.emit(
                run_id, EventType.REPLAN, agent="orchestrator",
                detail=f"RE-PLAN: {review.get('reason', '')} — {len(ledger['plan'])} new steps",
                revised_plan=ledger["plan"],
            )
            await bus.emit(run_id, EventType.AGENT_FINISHED, agent="orchestrator", detail="Plan revised")
        else:
            await bus.emit(run_id, EventType.AGENT_FINISHED, agent="orchestrator", detail=f"On track: {review.get('reason', '')}")

    # 3. Final synthesis
    await bus.emit(run_id, EventType.AGENT_STARTED, agent="orchestrator", detail="Final synthesis")
    await bus.emit(run_id, EventType.LLM_CALL, agent="orchestrator", detail="final plan")
    final = await llm.ainvoke(
        [
            SystemMessage(content=FINAL_PROMPT),
            HumanMessage(content=f"Facts:\n{json.dumps(ledger['facts'], indent=2)}\n\nProgress log:\n" + "\n\n".join(progress)),
        ]
    )
    await bus.emit(run_id, EventType.AGENT_FINISHED, agent="orchestrator", detail="Event plan ready", output=final.content)
    await bus.emit(run_id, EventType.RUN_FINISHED, detail=f"Done in {steps_done} steps (replanned: {curveball_fired})", result=final.content)
    await bus.close_run(run_id)