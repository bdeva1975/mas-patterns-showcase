"""Pattern 4 — Hand-Off Orchestration.

Business case: TriageDesk. A frontline support agent handles the customer
message; if it detects the issue belongs to a specialist (billing, tech,
retention), it hands off the FULL conversation context to that peer. The
specialist may hand off again. No supervisor — control moves laterally,
decided by whoever currently holds the conversation.
"""

import json

from langchain_core.messages import HumanMessage, SystemMessage

from core.events import EventType, bus
from core.llm_factory import get_llm
from core.schemas import PatternInfo, RunRequest

INFO = PatternInfo(
    id="handoff",
    name="4 · Hand-Off — TriageDesk",
    tagline="Agents transfer control laterally: frontline → billing / tech / retention",
    category="Dynamic control transfer",
    business_case="Customer support triage with specialist escalation",
)

AGENTS = {
    "frontline": (
        "You are a frontline customer support agent for a SaaS product. Handle "
        "greetings and general questions yourself. Hand off billing/refund/invoice "
        "issues to 'billing', technical errors/bugs to 'tech', and cancellation/"
        "unhappy-customer cases to 'retention'."
    ),
    "billing": (
        "You are a billing specialist. Resolve invoice, refund, and payment issues. "
        "If the customer also threatens to cancel, hand off to 'retention'. If a "
        "technical fault caused the billing issue, hand off to 'tech'."
    ),
    "tech": (
        "You are a technical support specialist. Diagnose bugs and errors, give "
        "concrete steps. If the root cause is account/billing related, hand off to "
        "'billing'."
    ),
    "retention": (
        "You are a retention specialist. Empathize, address the core frustration, "
        "and make a reasonable retention offer. You are the last stop: do NOT hand off."
    ),
}

DECISION_SUFFIX = (
    "\n\nRespond ONLY with JSON (no fences): "
    '{"action": "answer" | "handoff", "target": "<agent name or null>", '
    '"reason": "<one line>", "message": "<your reply to the customer, or note for the next agent>"}'
)

MAX_HOPS = 4


async def run(run_id: str, req: RunRequest) -> None:
    llm = get_llm(provider=req.provider, model=req.model)
    await bus.emit(run_id, EventType.RUN_STARTED, detail="Conversation arrives at frontline")

    current = "frontline"
    transcript = f"Customer: {req.input_text}"

    for hop in range(MAX_HOPS):
        await bus.emit(run_id, EventType.AGENT_STARTED, agent=current)
        await bus.emit(run_id, EventType.LLM_CALL, agent=current, detail=llm.__class__.__name__)
        response = await llm.ainvoke(
            [
                SystemMessage(content=AGENTS[current] + DECISION_SUFFIX),
                HumanMessage(content=f"Conversation so far:\n{transcript}"),
            ]
        )
        try:
            decision = json.loads(response.content)
        except json.JSONDecodeError:
            decision = {"action": "answer", "target": None, "reason": "unparseable", "message": response.content}

        if (
            decision.get("action") == "handoff"
            and decision.get("target") in AGENTS
            and decision["target"] != current
            and hop < MAX_HOPS - 1
        ):
            target, reason = decision["target"], decision.get("reason", "")
            transcript += f"\n[{current} → {target}]: {decision.get('message', '')}"
            await bus.emit(
                run_id, EventType.HANDOFF, agent=current,
                detail=f"→ {target}: {reason}", target=target, reason=reason,
            )
            await bus.emit(run_id, EventType.AGENT_FINISHED, agent=current, detail=f"Handed off to {target}")
            current = target
            continue

        answer = decision.get("message", response.content)
        transcript += f"\n{current}: {answer}"
        await bus.emit(run_id, EventType.AGENT_FINISHED, agent=current, detail="Resolved", output=answer)
        await bus.emit(run_id, EventType.RUN_FINISHED, detail=f"Resolved by {current} after {hop} handoff(s)", result=answer)
        await bus.close_run(run_id)
        return

    await bus.emit(run_id, EventType.RUN_FINISHED, detail="Max hops reached", result=transcript)
    await bus.close_run(run_id)