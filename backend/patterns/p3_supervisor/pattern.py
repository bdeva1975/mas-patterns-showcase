"""Pattern 3 — Supervisor-Driven Network.

Business case: DiligenceBot. A supervisor decomposes "evaluate this company"
into subtasks for four specialists (financials, market, technology, team),
dispatches them IN PARALLEL, then synthesizes an investment memo. Workers
never communicate with each other — hub-and-spoke command.
"""

import asyncio
import json

from langchain_core.messages import HumanMessage, SystemMessage

from core.events import EventType, bus
from core.llm_factory import get_llm
from core.schemas import PatternInfo, RunRequest

INFO = PatternInfo(
    id="supervisor",
    name="3 · Supervisor Network — DiligenceBot",
    tagline="Supervisor decomposes, 4 specialists run in parallel, memo synthesized",
    category="Hub-and-spoke",
    business_case="Startup due-diligence investment memo",
)

WORKERS = {
    "financial_analyst": "You assess financial health and unit economics.",
    "market_analyst": "You assess market size, competition, and positioning.",
    "tech_analyst": "You assess technology stack, defensibility, and technical risk.",
    "team_analyst": "You assess founder/team track record and organizational risk.",
}

DECOMPOSE_PROMPT = (
    "You are a due-diligence supervisor. Given a company description, write ONE "
    "focused subtask instruction for each of these specialists: "
    f"{', '.join(WORKERS)}. "
    'Respond ONLY with a JSON object mapping specialist name to instruction, '
    "no markdown fences, no commentary."
)

SYNTHESIS_PROMPT = (
    "You are a due-diligence supervisor. Synthesize the specialist reports into "
    "an investment memo in markdown: Overview, Strengths, Risks, Open Questions, "
    "and a Verdict line (PURSUE / PASS / INVESTIGATE FURTHER). Be decisive."
)


async def _run_worker(run_id: str, llm, agent: str, instruction: str, company: str) -> tuple[str, str]:
    await bus.emit(run_id, EventType.AGENT_STARTED, agent=agent, detail=instruction[:120])
    await bus.emit(run_id, EventType.LLM_CALL, agent=agent, detail=llm.__class__.__name__)
    response = await llm.ainvoke(
        [
            SystemMessage(content=f"{WORKERS[agent]} Be concise: max ~200 words."),
            HumanMessage(content=f"Company:\n{company}\n\nYour subtask:\n{instruction}"),
        ]
    )
    await bus.emit(run_id, EventType.AGENT_FINISHED, agent=agent, detail=f"{agent} report ready", output=response.content)
    return agent, response.content


async def run(run_id: str, req: RunRequest) -> None:
    llm = get_llm(provider=req.provider, model=req.model)
    await bus.emit(run_id, EventType.RUN_STARTED, detail="Supervisor decomposing task")

    # 1. Supervisor decomposes into subtasks
    await bus.emit(run_id, EventType.AGENT_STARTED, agent="supervisor", detail="Decomposing")
    await bus.emit(run_id, EventType.LLM_CALL, agent="supervisor", detail="decomposition")
    decomposition = await llm.ainvoke(
        [SystemMessage(content=DECOMPOSE_PROMPT), HumanMessage(content=req.input_text)]
    )
    try:
        subtasks: dict[str, str] = json.loads(decomposition.content)
    except json.JSONDecodeError:
        subtasks = {agent: f"Assess this company from your specialty. {desc}" for agent, desc in WORKERS.items()}
        await bus.emit(run_id, EventType.RUN_ERROR, agent="supervisor", detail="Decomposition JSON invalid; using fallback subtasks")
    subtasks = {a: t for a, t in subtasks.items() if a in WORKERS} or {
        agent: f"Assess this company. {desc}" for agent, desc in WORKERS.items()
    }
    await bus.emit(run_id, EventType.AGENT_FINISHED, agent="supervisor", detail="Subtasks dispatched", output=json.dumps(subtasks, indent=2))

    # 2. Workers run in parallel — the pattern's signature moment
    results = await asyncio.gather(
        *[_run_worker(run_id, llm, agent, instruction, req.input_text) for agent, instruction in subtasks.items()]
    )
    reports = "\n\n".join(f"## {agent} report\n\n{text}" for agent, text in results)

    # 3. Supervisor synthesizes
    await bus.emit(run_id, EventType.AGENT_STARTED, agent="supervisor", detail="Synthesizing memo")
    await bus.emit(run_id, EventType.LLM_CALL, agent="supervisor", detail="synthesis")
    memo = await llm.ainvoke([SystemMessage(content=SYNTHESIS_PROMPT), HumanMessage(content=reports)])
    await bus.emit(run_id, EventType.AGENT_FINISHED, agent="supervisor", detail="Memo ready", output=memo.content)

    await bus.emit(run_id, EventType.RUN_FINISHED, detail="Due diligence complete", result=memo.content)
    await bus.close_run(run_id)