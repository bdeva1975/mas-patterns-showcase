"""Pattern 2 — Chain-of-Agents.

Business case: ContractPipeline. A contract/clause text flows through four
specialists — Extractor → Risk Analyst → Compliance Checker → Summarizer.
Unlike Simple Sequential (where each stage REPLACES the artifact), each
link here APPENDS its analysis to a growing dossier that every later link
reads in full. One weak link degrades everything downstream — which is
exactly the trade-off this pattern teaches.
"""

from langchain_core.messages import HumanMessage, SystemMessage

from core.events import EventType, bus
from core.llm_factory import get_llm
from core.schemas import PatternInfo, RunRequest

INFO = PatternInfo(
    id="chain",
    name="2 · Chain-of-Agents — ContractPipeline",
    tagline="Specialists enrich a growing dossier: Extract → Risk → Compliance → Summary",
    category="Linear workflow",
    business_case="Multi-specialist legal contract review",
)

LINKS = [
    (
        "extractor",
        "You are a contract clause extractor. From the contract text, list every "
        "distinct clause/obligation as numbered items with a short label each "
        "(payment, liability, termination, IP, confidentiality, etc.).",
    ),
    (
        "risk_analyst",
        "You are a contract risk analyst. Read the dossier so far (original text "
        "+ extracted clauses). For each clause, flag risk level (LOW/MEDIUM/HIGH) "
        "with a one-line justification. Highlight the top 3 risks.",
    ),
    (
        "compliance_checker",
        "You are a compliance reviewer. Read the full dossier so far. Note any "
        "clauses that commonly conflict with standard commercial law principles "
        "(unlimited liability, one-sided indemnity, missing governing law, etc.). "
        "This is analysis, not legal advice.",
    ),
    (
        "summarizer",
        "You are drafting an executive brief. Read the ENTIRE dossier and produce "
        "a one-page markdown summary: key terms, top risks, compliance notes, "
        "and a recommended negotiation focus list.",
    ),
]


async def run(run_id: str, req: RunRequest) -> None:
    llm = get_llm(provider=req.provider, model=req.model)
    await bus.emit(run_id, EventType.RUN_STARTED, detail="Chain of 4 specialists")

    dossier = f"## Original contract text\n\n{req.input_text}"
    for agent, system_prompt in LINKS:
        await bus.emit(run_id, EventType.AGENT_STARTED, agent=agent)
        await bus.emit(run_id, EventType.LLM_CALL, agent=agent, detail=llm.__class__.__name__)
        response = await llm.ainvoke(
            [SystemMessage(content=system_prompt), HumanMessage(content=dossier)]
        )
        dossier += f"\n\n## {agent} analysis\n\n{response.content}"
        await bus.emit(
            run_id,
            EventType.AGENT_FINISHED,
            agent=agent,
            detail=f"{agent} appended to dossier",
            output=response.content,
        )

    await bus.emit(run_id, EventType.RUN_FINISHED, detail="Dossier complete", result=dossier)
    await bus.close_run(run_id)