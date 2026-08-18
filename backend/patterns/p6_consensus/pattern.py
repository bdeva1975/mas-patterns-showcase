"""Pattern 6 — Semantic Consensus.

Business case: SecondOpinion. A claim is independently assessed by panelists
running on DIFFERENT models (GPT + Claude + a contrarian-prompted GPT).
Round 2: each panelist reads the others' positions and may revise. A judge
then measures convergence and issues a consensus verdict with confidence —
or explicitly reports the disagreement. Cross-model diversity is the point:
it hedges against any single model's bias.
"""

import asyncio
import json

from langchain_core.messages import HumanMessage, SystemMessage

from core.events import EventType, bus
from core.llm_factory import get_llm
from core.schemas import PatternInfo, RunRequest
from core.json_utils import extract_json

INFO = PatternInfo(
    id="consensus",
    name="6 · Semantic Consensus — SecondOpinion",
    tagline="GPT vs Claude vs contrarian: independent verdicts → debate → consensus",
    category="Deliberative / agreement",
    business_case="Cross-model claim verification panel",
)

PANEL = [
    ("panelist_gpt", "openai", "You are a careful analyst. Assess the claim on the evidence you know."),
    ("panelist_claude", "anthropic", "You are a careful analyst. Assess the claim on the evidence you know."),
    (
        "panelist_contrarian",
        "openai",
        "You are a professional contrarian. Actively search for reasons the claim "
        "could be FALSE or misleading, steelman the opposing view, then assess honestly.",
    ),
]

VERDICT_SUFFIX = (
    "\n\nRespond ONLY with JSON (no fences): "
    '{"verdict": "TRUE" | "FALSE" | "MIXED" | "UNVERIFIABLE", '
    '"confidence": <0-100>, "reasoning": "<3-5 sentences>"}'
)

JUDGE_PROMPT = (
    "You are the panel judge. Given the panelists' final positions, produce a "
    "consensus report in markdown: the claim, a table of each panelist's verdict "
    "and confidence, points of agreement, points of disagreement, and a FINAL "
    "CONSENSUS line with overall confidence. If panelists genuinely disagree, "
    "say so explicitly — do not manufacture false agreement."
)


async def _assess(run_id: str, name: str, provider: str, persona: str, content: str, round_label: str):
    llm = get_llm(provider=provider)
    await bus.emit(run_id, EventType.AGENT_STARTED, agent=name, detail=round_label)
    await bus.emit(run_id, EventType.LLM_CALL, agent=name, detail=llm.__class__.__name__)
    response = await llm.ainvoke([SystemMessage(content=persona + VERDICT_SUFFIX), HumanMessage(content=content)])
    try:
        parsed = extract_json(response.content)
    except json.JSONDecodeError:
        parsed = {"verdict": "UNVERIFIABLE", "confidence": 0, "reasoning": response.content[:400]}
    await bus.emit(
        run_id, EventType.AGENT_FINISHED, agent=name,
        detail=f"{round_label}: {parsed['verdict']} ({parsed['confidence']}%)",
        output=json.dumps(parsed, indent=2),
    )
    return name, parsed


async def run(run_id: str, req: RunRequest) -> None:
    claim = req.input_text
    await bus.emit(run_id, EventType.RUN_STARTED, detail="Round 1: independent assessment")

    # Round 1 — independent, parallel, no cross-contamination
    r1 = await asyncio.gather(
        *[_assess(run_id, n, p, persona, f"Claim:\n{claim}", "round 1") for n, p, persona in PANEL]
    )
    positions = {name: parsed for name, parsed in r1}

    # Round 2 — each panelist sees the others and may revise
    await bus.emit(run_id, EventType.REPLAN, agent="moderator", detail="Round 2: panelists read each other and may revise")
    r2 = await asyncio.gather(
        *[
            _assess(
                run_id, n, p, persona,
                f"Claim:\n{claim}\n\nOther panelists' positions:\n"
                + "\n".join(f"- {o}: {v['verdict']} ({v['confidence']}%) — {v['reasoning']}" for o, v in positions.items() if o != n)
                + "\n\nRevise your assessment if warranted; hold firm if not.",
                "round 2",
            )
            for n, p, persona in PANEL
        ]
    )
    finals = {name: parsed for name, parsed in r2}

    # Judge — measure convergence, deliver consensus
    judge_llm = get_llm(provider=req.provider, model=req.model)
    await bus.emit(run_id, EventType.AGENT_STARTED, agent="judge", detail="Measuring convergence")
    await bus.emit(run_id, EventType.LLM_CALL, agent="judge", detail=judge_llm.__class__.__name__)
    report = await judge_llm.ainvoke(
        [
            SystemMessage(content=JUDGE_PROMPT),
            HumanMessage(content=f"Claim:\n{claim}\n\nFinal positions:\n{json.dumps(finals, indent=2)}"),
        ]
    )
    verdicts = [v["verdict"] for v in finals.values()]
    unanimous = len(set(verdicts)) == 1
    await bus.emit(run_id, EventType.AGENT_FINISHED, agent="judge", detail="Unanimous" if unanimous else f"Split: {', '.join(verdicts)}", output=report.content)

    await bus.emit(run_id, EventType.RUN_FINISHED, detail="Consensus report ready", result=report.content)
    await bus.close_run(run_id)