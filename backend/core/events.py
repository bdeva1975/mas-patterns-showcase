"""In-process event bus for streaming agent activity to the UI.

Every pattern run gets a channel (an asyncio queue). Agents emit typed
events onto the channel; the FastAPI SSE endpoint drains it to the browser.
One shared vocabulary of events means one frontend timeline component
works for all eight patterns.
"""

import asyncio
import json
import time
import uuid
from enum import Enum
from typing import Any, AsyncIterator

from pydantic import BaseModel, Field


class EventType(str, Enum):
    RUN_STARTED = "run_started"
    AGENT_STARTED = "agent_started"
    LLM_CALL = "llm_call"
    TOOL_CALL = "tool_call"
    HANDOFF = "handoff"
    BRANCH_SCORED = "branch_scored"
    REPLAN = "replan"
    AGENT_FINISHED = "agent_finished"
    RUN_FINISHED = "run_finished"
    RUN_ERROR = "run_error"


class AgentEvent(BaseModel):
    event_type: EventType
    run_id: str
    agent: str = "system"
    detail: str = ""
    payload: dict[str, Any] = Field(default_factory=dict)
    ts: float = Field(default_factory=time.time)

    def to_sse(self) -> str:
        return self.model_dump_json()


class EventBus:
    """Registry of per-run queues. Single-process only — fine for a demo app."""

    def __init__(self) -> None:
        self._channels: dict[str, asyncio.Queue[AgentEvent | None]] = {}

    def create_run(self) -> str:
        run_id = uuid.uuid4().hex[:12]
        self._channels[run_id] = asyncio.Queue()
        return run_id

    async def emit(
        self,
        run_id: str,
        event_type: EventType,
        agent: str = "system",
        detail: str = "",
        **payload: Any,
    ) -> None:
        queue = self._channels.get(run_id)
        if queue is None:
            return  # run unknown or already closed; never crash a pattern over telemetry
        await queue.put(
            AgentEvent(
                event_type=event_type,
                run_id=run_id,
                agent=agent,
                detail=detail,
                payload=payload,
            )
        )

    async def close_run(self, run_id: str) -> None:
        queue = self._channels.get(run_id)
        if queue is not None:
            await queue.put(None)  # sentinel: stream is done

    async def subscribe(self, run_id: str) -> AsyncIterator[str]:
        """Yield SSE-ready JSON strings until the run closes."""
        queue = self._channels.get(run_id)
        if queue is None:
            yield json.dumps({"event_type": "run_error", "detail": f"unknown run_id {run_id}"})
            return
        try:
            while True:
                event = await queue.get()
                if event is None:
                    break
                yield event.to_sse()
        finally:
            self._channels.pop(run_id, None)


bus = EventBus()  # module-level singleton, imported by patterns and main.py