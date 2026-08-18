"""Pattern 1 — Simple Sequential Orchestration.

Business case: ReleaseNotesGen. Raw git log in, polished release notes out,
via a fixed three-stage relay. No LLM makes any routing decision; the
sequence is hardcoded. Cheapest, most predictable MAS pattern — the
baseline the other seven are measured against.
"""

from langchain_core.messages import HumanMessage, SystemMessage

from core.events import EventType, bus
from core.llm_factory import get_llm
from core.schemas import PatternInfo, RunRequest

INFO = PatternInfo(
    id="sequential",
    name="1 · Simple Sequential — ReleaseNotesGen",
    tagline="Fixed code-driven relay: Categorizer → Writer → Polisher",
    category="Linear workflow",
    business_case="Turn a raw git log into polished release notes",
)

STAGES = [
    (
        "categorizer",
        "You are a release-notes categorizer. Group the raw git commit lines "
        "into: Features, Fixes, Chores. Output the grouped list only.",
    ),
    (
        "writer",
        "You are a release-notes writer. Rewrite the grouped commits as "
        "user-facing release notes with a short intro. Clear, non-technical tone.",
    ),
    (
        "polisher",
        "You are an editor. Polish the release notes: tighten wording, fix "
        "grammar, add a one-line TL;DR at the top. Output markdown.",
    ),
]


async def run(run_id: str, req: RunRequest) -> None:
    llm = get_llm(provider=req.provider, model=req.model)
    await bus.emit(run_id, EventType.RUN_STARTED, detail="Sequential relay: 3 stages")

    artifact = req.input_text  # the flowing artifact, enriched stage by stage
    for agent, system_prompt in STAGES:
        await bus.emit(run_id, EventType.AGENT_STARTED, agent=agent)
        await bus.emit(run_id, EventType.LLM_CALL, agent=agent, detail=llm.__class__.__name__)
        response = await llm.ainvoke(
            [SystemMessage(content=system_prompt), HumanMessage(content=artifact)]
        )
        artifact = response.content
        await bus.emit(
            run_id,
            EventType.AGENT_FINISHED,
            agent=agent,
            detail=f"{agent} done",
            output=artifact,
        )

    await bus.emit(run_id, EventType.RUN_FINISHED, detail="Release notes ready", result=artifact)
    await bus.close_run(run_id)