"""Pattern 5 — Tree-of-Thoughts.

Business case: PricingLab. Given a product description, generate several
candidate pricing strategies (branches), score each against the market
constraints, PRUNE the weak ones, deepen the survivors, and recommend.
This structures one mind's deliberation — branching and backtracking —
rather than a team of agents.
"""

import json

from langchain_core.messages import HumanMessage, SystemMessage

from core.events import EventType, bus
from core.llm_factory import get_llm
from core.schemas import PatternInfo, RunRequest

INFO = PatternInfo(
    id="tot",
    name="5 · Tree-of-Thoughts — PricingLab",
    tagline="Branch → score → prune → deepen: deliberate pricing strategy search",
    category="Cognitive / deliberation",
    business_case="Product pricing strategy exploration",
)

N_BRANCHES = 4
KEEP_TOP = 2

GENERATE_PROMPT = (
    f"You are a pricing strategist. Propose {N_BRANCHES} DISTINCT pricing "
    "strategies for the product (e.g., premium, penetration, freemium, tiered, "
    "usage-based — pick what fits). Respond ONLY with JSON (no fences): "
    '{"branches": [{"name": "<short name>", "thesis": "<2-3 sentence strategy>"}]}'
)

SCORE_PROMPT = (
    "You are a pricing evaluation panel. Score this strategy 0-10 for the given "
    "product on: revenue potential, adoption speed, competitive fit. Respond ONLY "
    'with JSON (no fences): {"score": <overall 0-10>, "rationale": "<one line>"}'
)

DEEPEN_PROMPT = (
    "You are a pricing strategist. Develop this surviving strategy in depth: "
    "concrete price points, tiers, launch sequencing, and the main risk with its "
    "mitigation. Markdown, ~250 words."
)

FINAL_PROMPT = (
    "You are the head of pricing. Compare the developed strategies and write a "
    "final recommendation in markdown: chosen strategy, why it beats the "
    "runner-up, and a 3-step rollout plan."
)


async def run(run_id: str, req: RunRequest) -> None:
    llm = get_llm(provider=req.provider, model=req.model)
    await bus.emit(run_id, EventType.RUN_STARTED, detail=f"Generating {N_BRANCHES} strategy branches")

    # 1. Branch generation
    await bus.emit(run_id, EventType.AGENT_STARTED, agent="generator")
    await bus.emit(run_id, EventType.LLM_CALL, agent="generator", detail="branching")
    raw = await llm.ainvoke([SystemMessage(content=GENERATE_PROMPT), HumanMessage(content=req.input_text)])
    try:
        branches = json.loads(raw.content)["branches"][:N_BRANCHES]
    except (json.JSONDecodeError, KeyError, TypeError):
        await bus.emit(run_id, EventType.RUN_ERROR, detail="Branch generation unparseable")
        await bus.close_run(run_id)
        return
    await bus.emit(
        run_id, EventType.AGENT_FINISHED, agent="generator",
        detail=f"{len(branches)} branches",
        output="\n".join(f"- {b['name']}: {b['thesis']}" for b in branches),
    )

    # 2. Score every branch
    scored = []
    for b in branches:
        agent = f"eval:{b['name'][:24]}"
        await bus.emit(run_id, EventType.AGENT_STARTED, agent=agent)
        await bus.emit(run_id, EventType.LLM_CALL, agent=agent, detail="scoring")
        verdict = await llm.ainvoke(
            [
                SystemMessage(content=SCORE_PROMPT),
                HumanMessage(content=f"Product:\n{req.input_text}\n\nStrategy: {b['name']} — {b['thesis']}"),
            ]
        )
        try:
            parsed = json.loads(verdict.content)
            score, rationale = float(parsed["score"]), parsed.get("rationale", "")
        except (json.JSONDecodeError, KeyError, ValueError, TypeError):
            score, rationale = 5.0, "unparseable verdict; neutral score"
        scored.append((score, b))
        await bus.emit(
            run_id, EventType.BRANCH_SCORED, agent=agent,
            detail=f"{b['name']}: {score}/10 — {rationale}",
            branch=b["name"], score=score,
        )
        await bus.emit(run_id, EventType.AGENT_FINISHED, agent=agent, detail=f"scored {score}/10")

    # 3. Prune, deepen survivors
    scored.sort(key=lambda x: x[0], reverse=True)
    survivors, pruned = scored[:KEEP_TOP], scored[KEEP_TOP:]
    if pruned:
        await bus.emit(
            run_id, EventType.REPLAN, agent="pruner",
            detail=f"Pruned {len(pruned)}: {', '.join(b['name'] for _, b in pruned)} | kept: {', '.join(b['name'] for _, b in survivors)}",
        )

    developed = []
    for score, b in survivors:
        agent = f"deepen:{b['name'][:22]}"
        await bus.emit(run_id, EventType.AGENT_STARTED, agent=agent)
        await bus.emit(run_id, EventType.LLM_CALL, agent=agent, detail="deepening")
        detail = await llm.ainvoke(
            [SystemMessage(content=DEEPEN_PROMPT), HumanMessage(content=f"Product:\n{req.input_text}\n\nStrategy: {b['name']} — {b['thesis']}")]
        )
        developed.append(f"## {b['name']} (scored {score}/10)\n\n{detail.content}")
        await bus.emit(run_id, EventType.AGENT_FINISHED, agent=agent, detail="developed", output=detail.content)

    # 4. Final recommendation
    await bus.emit(run_id, EventType.AGENT_STARTED, agent="recommender")
    await bus.emit(run_id, EventType.LLM_CALL, agent="recommender", detail="final comparison")
    final = await llm.ainvoke([SystemMessage(content=FINAL_PROMPT), HumanMessage(content="\n\n".join(developed))])
    await bus.emit(run_id, EventType.AGENT_FINISHED, agent="recommender", detail="Recommendation ready", output=final.content)

    await bus.emit(run_id, EventType.RUN_FINISHED, detail="ToT search complete", result=final.content)
    await bus.close_run(run_id)