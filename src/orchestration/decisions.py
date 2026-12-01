"""Human-in-the-loop decisions on Critic recommendations.

Validation lives in :func:`build_decision`; persistence is the SQL
:class:`src.db.stores.SQLDecisionStore` used by the API.
"""

from __future__ import annotations

import uuid
from datetime import datetime
from enum import StrEnum

from pydantic import BaseModel, Field, ValidationError, model_validator

from src.agents.schemas import InventoryAction, PipelineResult
from src.utils.ids import utc_now

DEFAULT_APPROVAL_REASON = "Approved as recommended"
MIN_REASON_LENGTH = 3


class DecisionType(StrEnum):
    """Planner decision on a recommendation."""

    APPROVED = "APPROVED"
    MODIFIED = "MODIFIED"
    REJECTED = "REJECTED"


class Decision(BaseModel):
    """A planner's decision on one recommendation."""

    decision_id: str = Field(default_factory=lambda: uuid.uuid4().hex[:10])
    run_id: str
    item_id: str
    recommended_action: InventoryAction
    recommended_qty: int
    verdict: str
    decision: DecisionType
    final_qty: int = Field(ge=0)
    reason: str = ""
    reviewer: str = "planner"
    decided_at: datetime = Field(default_factory=utc_now)

    @model_validator(mode="after")
    def _consistent(self) -> Decision:
        self.reason = self.reason.strip()
        if self.decision == DecisionType.APPROVED and not self.reason:
            self.reason = DEFAULT_APPROVAL_REASON
        if len(self.reason) < MIN_REASON_LENGTH:
            raise ValueError(f"Please give a reason (at least {MIN_REASON_LENGTH} characters) "
                             f"when the decision is {self.decision.value}.")
        if self.decision == DecisionType.APPROVED and self.final_qty != self.recommended_qty:
            raise ValueError("APPROVED decisions must keep the recommended quantity.")
        if self.decision == DecisionType.REJECTED and self.final_qty != 0:
            raise ValueError("REJECTED decisions must have a final quantity of 0.")
        if self.decision == DecisionType.MODIFIED and self.final_qty == self.recommended_qty:
            raise ValueError("The final quantity equals the recommendation - choose APPROVED, "
                             "or change the quantity to modify it.")
        return self


def build_decision(
    result: PipelineResult,
    decision: DecisionType,
    reason: str = "",
    final_qty: int | None = None,
    reviewer: str = "planner",
) -> Decision:
    """Validate a planner decision on ``result``'s recommendation.

    Raises:
        ValueError: with a plain-language message when the decision is invalid.
    """
    rec = result.critic.recommendation
    qty = {DecisionType.APPROVED: rec.quantity, DecisionType.REJECTED: 0}.get(
        decision, final_qty if final_qty is not None else rec.quantity
    )
    try:
        return Decision(
            run_id=result.run_id,
            item_id=result.item_id,
            recommended_action=rec.action,
            recommended_qty=rec.quantity,
            verdict=result.critic.verdict.value,
            decision=decision,
            final_qty=qty,
            reason=reason,
            reviewer=reviewer,
        )
    except ValidationError as exc:
        messages = [e["msg"].removeprefix("Value error, ") for e in exc.errors()]
        raise ValueError(" ".join(messages)) from None
