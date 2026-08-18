"""Pattern 8 — Hierarchical Network.

Business case: NewsroomAI. Editor-in-Chief → Desk Editors → per-desk teams
(researcher → writer → fact-checker). The Chief only ever talks to desk
editors; each desk manages its own team autonomously and returns a
finished section. Two management levels — the structural difference from
a flat Supervisor network.
"""

import asyncio
import json

from langchain_core.messages import HumanMessage, SystemMessage

from core.events import EventType, bus
from core.json_utils import extract_json
from core.llm_factory import get_llm
from core.schemas import PatternInfo, RunRequest

INFO = PatternInfo(
    id="hierarchical",
    name="8 · Hierarchical Network — NewsroomAI",
    tagline="Editor-in-Chief → desk editors → autonomous desk teams → publication",
    category="Centralized orchestration (multi-level)",
    business_case="Autonomous newsroom producing a multi-section brief",
)

CHIEF_PLAN_PROMPT = (
    "You are Editor-in-Chief. Given a topic, commission exactly TWO desks with "
    "complementary angles (e.g., technology desk, business desk — choose what "
    "fits the topic). Respond ONLY with JSON (no fences): "
    '{"desks": [{"desk": "<short name>", "angle": "<one-line brief>"}]}'
)

DESK_PLAN_PROMPT = (
    "You are a desk editor. Break your assigned angle into (1) a research "
    "instruction and (2) a writing instruction. Respond ONLY with JSON (no "
    'fences): {"research_task": "<instruction>", "writing_task": "<instruction>"}'
)

CHIEF_FINAL_PROMPT = (
    "You are Editor-in-Chief. Assemble the desk sections into one publication "
    "in markdown: a headline, a 3-sentence executive summary, then each desk "
    "section under its own heading. Do not rewrite the sections; light edits only."
)


async def _run_desk(run_id: str, llm, desk: str, angle: str, topic: str) -> tuple[str, str]:
    editor = f"{desk}_editor"
    await bus.emit(run_id, EventType.AGENT_STARTED, agent=editor, detail=angle[:120])
    await bus.emit(run_id, EventType.LLM_CALL, agent=editor, detail="desk planning")
    try:
        plan = extract_json((await llm.ainvoke(
            [SystemMessage(content=DESK_PLAN_PROMPT), HumanMessage(content=f"Topic:\n{topic}\n\nYour angle:\n{angle}")]
        )).content)
    except json.JSONDecodeError:
        plan = {"research_task": f"Research: {angle}", "writing_task": f"Write a section on: {angle}"}
    await bus.emit(run_id, EventType.AGENT_FINISHED, agent=editor, detail="Team briefed", output=json.dumps(plan, indent=2))

    researcher = f"{desk}_researcher"
    await bus.emit(run_id, EventType.AGENT_STARTED, agent=researcher)
    await bus.emit(run_id, EventType.LLM_CALL, agent=researcher, detail="researching")
    research = await llm.ainvoke(
        [
            SystemMessage(content="You are a researcher. Produce concise bullet-point findings from your knowledge. Max ~150 words. Note uncertainty honestly."),
            HumanMessage(content=f"Topic:\n{topic}\n\nTask:\n{plan['research_task']}"),
        ]
    )
    await bus.emit(run_id, EventType.AGENT_FINISHED, agent=researcher, detail="Findings ready", output=research.content)

    writer = f"{desk}_writer"
    await bus.emit(run_id, EventType.AGENT_STARTED, agent=writer)
    await bus.emit(run_id, EventType.LLM_CALL, agent=writer, detail="writing")
    draft = await llm.ainvoke(
        [
            SystemMessage(content="You are a section writer. Turn the findings into a tight ~200-word section in markdown. Engaging but factual."),
            HumanMessage(content=f"Task:\n{plan['writing_task']}\n\nFindings:\n{research.content}"),
        ]
    )
    await bus.emit(run_id, EventType.AGENT_FINISHED, agent=writer, detail="Draft ready", output=draft.content)

    checker = f"{desk}_factcheck"
    await bus.emit(run_id, EventType.AGENT_STARTED, agent=checker)
    await bus.emit(run_id, EventType.LLM_CALL, agent=checker, detail="fact-checking")
    checked = await llm.ainvoke(
        [
            SystemMessage(content=(
                "You are a fact-checker. Compare the draft against the findings. Remove or "
                "soften any claim not supported by the findings. Return the corrected "
                "section only, followed by a one-line '_Fact-check note:_' if you changed anything."
            )),
            HumanMessage(content=f"Findings:\n{research.content}\n\nDraft:\n{draft.content}"),
        ]
    )
    await bus.emit(run_id, EventType.AGENT_FINISHED, agent=checker, detail="Section verified", output=checked.content)
    await bus.emit(run_id, EventType.HANDOFF, agent=editor, detail=f"→ chief: {desk} section delivered", target="chief")
    return desk, checked.content


async def run(run_id: str, req: RunRequest) -> None:
    llm = get_llm(provider=req.provider, model=req.model)
    topic = req.input_text

    await bus.emit(run_id, EventType.RUN_STARTED, detail="Chief commissioning desks")
    await bus.emit(run_id, EventType.AGENT_STARTED, agent="chief", detail="Commissioning")
    await bus.emit(run_id, EventType.LLM_CALL, agent="chief", detail="commissioning")
    try:
        desks = extract_json((await llm.ainvoke(
            [SystemMessage(content=CHIEF_PLAN_PROMPT), HumanMessage(content=topic)]
        )).content)["desks"][:2]
    except (json.JSONDecodeError, KeyError, TypeError):
        desks = [
            {"desk": "news", "angle": f"Report the essentials of: {topic}"},
            {"desk": "analysis", "angle": f"Analyze implications of: {topic}"},
        ]
    await bus.emit(
        run_id, EventType.AGENT_FINISHED, agent="chief",
        detail=f"{len(desks)} desks commissioned",
        output="\n".join(f"- {d['desk']}: {d['angle']}" for d in desks),
    )

    # Desks run in parallel, each managing its own team
    sections = await asyncio.gather(
        *[_run_desk(run_id, llm, d["desk"], d["angle"], topic) for d in desks]
    )

    await bus.emit(run_id, EventType.AGENT_STARTED, agent="chief", detail="Assembling publication")
    await bus.emit(run_id, EventType.LLM_CALL, agent="chief", detail="final assembly")
    publication = await llm.ainvoke(
        [
            SystemMessage(content=CHIEF_FINAL_PROMPT),
            HumanMessage(content="\n\n".join(f"## {desk} desk section\n\n{text}" for desk, text in sections)),
        ]
    )
    await bus.emit(run_id, EventType.AGENT_FINISHED, agent="chief", detail="Publication ready", output=publication.content)
    await bus.emit(run_id, EventType.RUN_FINISHED, detail="Publication assembled", result=publication.content)
    await bus.close_run(run_id)