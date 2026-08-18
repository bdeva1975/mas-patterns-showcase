"""Shared API contracts for pattern runs."""

from typing import Any

from pydantic import BaseModel, Field


class RunRequest(BaseModel):
    """Body for POST /api/patterns/{pattern_id}/run."""

    input_text: str = Field(..., min_length=1, description="The task/query for the pattern")
    provider: str | None = Field(None, description="'openai' or 'anthropic'; None = env default")
    model: str | None = Field(None, description="Optional model override")
    options: dict[str, Any] = Field(default_factory=dict, description="Pattern-specific knobs")


class RunAccepted(BaseModel):
    """Immediate response: the run started; watch the SSE stream for events."""

    run_id: str
    stream_url: str


class PatternInfo(BaseModel):
    """Catalog entry shown on the frontend landing page."""

    id: str
    name: str
    tagline: str
    category: str
    business_case: str