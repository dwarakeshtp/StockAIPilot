"""Planner Copilot endpoint: questions answered by one grounded tool call."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends
from pydantic import BaseModel, Field

from src.api.deps import get_services
from src.services import Services
from src.services.copilot import CopilotAnswer

router = APIRouter(prefix="/copilot", tags=["copilot"])
Svc = Annotated[Services, Depends(get_services)]


class CopilotRequest(BaseModel):
    """A planner question, optionally about the item open in the dashboard."""

    question: str = Field(min_length=3, max_length=500,
                          examples=["What if lead time is 10 days?"])
    item_id: str | None = Field(default=None, examples=["FOODS_3_090"])


@router.post("/ask", response_model=CopilotAnswer)
def ask(body: CopilotRequest, services: Svc) -> CopilotAnswer:
    """Route the question to one tool (explain, what_if or list) and answer from its result.

    The answer is checked like the Critic's explanation (numeric grounding plus the
    recommended action and quantity) and falls back to a template when it fails.
    What-if questions store a what-if run; they never record a planner decision.
    """
    return services.copilot.ask(body.question, body.item_id)
