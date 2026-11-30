"""Planner Copilot: answers planner questions by calling one tool over the stored runs.

The copilot is a small router agent:

1. **Plan** - the LLM picks one tool and its arguments, replying with JSON
   (``{"tool": ..., "args": {...}}``). Without an LLM, or when the reply is not a
   valid plan, a deterministic keyword parser picks the tool instead.
2. **Act** - the tool runs against the real services (stored runs, the what-if
   graph, the recommendation list). The LLM never computes numbers.
3. **Answer** - the LLM phrases the tool result. The answer must pass the same
   numeric grounding check as the Critic and must state the right action and
   quantity; otherwise a template answer is returned.

Tools:

* ``explain``   - why the latest recommendation for an item is what it is.
* ``what_if``   - re-plan an item under new assumptions (lead time, service level,
  demand change, on-hand stock); stored as a what-if run, never as a decision.
* ``list``      - recommendations filtered by risk level, action or decision status.
"""

from __future__ import annotations

import json
import re
from typing import Any, Literal

from pydantic import BaseModel, Field, ValidationError

from src.agents.grounding import check_decision_consistency, check_grounding
from src.agents.llm_client import LLMClient
from src.agents.prompts import compact_facts, facts_json
from src.agents.schemas import PipelineResult
from src.logging.logger import get_logger
from src.services.pipeline import PipelineService, UnknownItemError, UnknownRunError

logger = get_logger(__name__)

ToolName = Literal["explain", "what_if", "list"]
_ITEM_RE = re.compile(r"\bFOODS_\d_\d{3}\b", re.IGNORECASE)
_NUM = r"(\d+(?:\.\d+)?)"
MAX_LISTED = 8

PLAN_SYSTEM = (
    "You route questions from a store inventory planner to exactly one tool. "
    "Reply with ONE JSON object and nothing else: "
    '{"tool": "<name>", "args": {...}}. Tools:\n'
    '- "explain": why an item has its current recommendation. args: {"item_id": str}\n'
    '- "what_if": re-plan an item under new assumptions. args: {"item_id": str, '
    '"lead_time_days": number?, "service_level": number between 0.5 and 0.999?, '
    '"demand_multiplier": number (1.2 = +20% demand)?, "on_hand": number?}\n'
    '- "list": recommendations matching filters. args: {"risk_level": '
    '"LOW"|"MEDIUM"|"HIGH"?, "action": "HOLD"|"REORDER"|"EXPEDITE"?, '
    '"decision": "PENDING"|"APPROVED"|"MODIFIED"|"REJECTED"?}\n'
    "Use the current item when the question does not name one."
)

ANSWER_SYSTEM = (
    "You are the Planner Copilot of an inventory-planning system. Answer the planner's "
    "question in 2-4 plain sentences using ONLY the numbers in FACTS (rounding allowed). "
    "Never invent figures or causes. Always state the recommended action and order "
    "quantity when FACTS has them. No markdown, no lists."
)


class CopilotPlan(BaseModel):
    """The tool the copilot decided to call."""

    tool: ToolName
    args: dict[str, Any] = Field(default_factory=dict)


class CopilotAnswer(BaseModel):
    """What the copilot did and said."""

    question: str
    answer: str
    tool: ToolName
    args: dict[str, Any] = Field(default_factory=dict)
    plan_source: str = "rules"
    answer_source: str = "template"
    grounded: bool = True
    facts: dict[str, Any] = Field(default_factory=dict)
    run_id: str | None = None
    steps: list[str] = Field(default_factory=list)


class _WhatIfArgs(BaseModel):
    item_id: str
    lead_time_days: float | None = Field(default=None, gt=0, le=120)
    service_level: float | None = Field(default=None, gt=0.5, lt=1.0)
    demand_multiplier: float | None = Field(default=None, gt=0, le=10)
    on_hand: float | None = Field(default=None, ge=0)

    def overrides(self) -> dict[str, float]:
        return self.model_dump(exclude={"item_id"}, exclude_none=True)


def plan_with_rules(question: str, item_id: str | None) -> CopilotPlan:
    """Deterministic intent parser used without an LLM (and as the fallback)."""
    q = question.lower()
    named = _ITEM_RE.search(question)
    item = named.group(0).upper() if named else item_id

    overrides: dict[str, float] = {}
    if m := re.search(rf"lead[\s-]*time[^\d]{{0,25}}{_NUM}", q):
        overrides["lead_time_days"] = float(m.group(1))
    if m := re.search(rf"service[\s-]*level[^\d]{{0,25}}{_NUM}", q):
        value = float(m.group(1))
        overrides["service_level"] = value / 100 if value > 1 else value
    if m := re.search(rf"on[\s-]*hand[^\d]{{0,25}}{_NUM}", q):
        overrides["on_hand"] = float(m.group(1))
    if m := re.search(rf"demand[^\d%]{{0,30}}{_NUM}\s*%", q):
        pct = float(m.group(1)) / 100
        down = re.search(r"\b(drop|fall|decreas|lower|down|less|minus|reduc|declin|cut)", q)
        overrides["demand_multiplier"] = 1 - pct if down else 1 + pct
    elif m := re.search(rf"demand[^\d]{{0,30}}{_NUM}\s*x\b|\bx\s*{_NUM}", q):
        overrides["demand_multiplier"] = float(m.group(1) or m.group(2))
    if overrides and item:
        return CopilotPlan(tool="what_if", args={"item_id": item, **overrides})

    if re.search(r"\b(which|list|how many|show me|all items|all products)\b", q) and not named:
        args: dict[str, str] = {}
        if m := re.search(r"\b(high|medium|low)[\s-]*risk\b", q):
            args["risk_level"] = m.group(1).upper()
        if m := re.search(r"\b(expedite|reorder|hold)\w*\b", q):
            args["action"] = m.group(1).upper()
        if m := re.search(r"\b(pending|approved|modified|rejected)\b", q):
            args["decision"] = m.group(1).upper()
        return CopilotPlan(tool="list", args=args)
    return CopilotPlan(tool="explain", args={"item_id": item} if item else {})


def parse_plan(text: str | None) -> CopilotPlan | None:
    """Parse an LLM routing reply; ``None`` when it is not a valid plan."""
    if not text:
        return None
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end <= start:
        return None
    try:
        return CopilotPlan.model_validate(json.loads(text[start:end + 1]))
    except (json.JSONDecodeError, ValidationError):
        return None


class PlannerCopilot:
    """Routes a planner question to one tool and answers from its result."""

    def __init__(self, pipeline: PipelineService, llm: LLMClient) -> None:
        self.pipeline = pipeline
        self.llm = llm

    # ----------------------------------------------------------------- tools
    @staticmethod
    def _run_facts(r: PipelineResult) -> dict[str, Any]:
        inv, rec = r.inventory, r.critic.recommendation
        return {
            "item_id": r.item_id,
            "product_name": r.product_name or r.item_id,
            "recommended_action": inv.action.value,
            "order_quantity_units": inv.reorder_qty,
            "order_value": inv.order_value,
            "verdict": r.critic.verdict.value,
            "forecast_model": r.forecast.model_used,
            "forecast_7d_total_units": round(r.forecast.total_forecast, 1),
            "horizon_days": r.forecast.horizon,
            "mean_daily_demand": round(inv.mean_daily_demand, 1),
            "confidence_score": r.risk.confidence_score,
            "risk_level": r.risk.risk_level.value,
            "safety_stock": round(inv.safety_stock, 1),
            "reorder_point": round(inv.reorder_point, 1),
            "inventory_position": round(inv.inventory_position, 1),
            "days_of_cover": round(inv.days_of_cover, 1),
            "stockout_probability": inv.stockout_probability,
            "lead_time_days": inv.params.lead_time_days,
            "service_level": inv.service_level,
            "key_risks": rec.key_risks,
        }

    def _explain(self, args: dict[str, Any]) -> tuple[dict[str, Any], str, str | None]:
        item = args.get("item_id")
        if not item:
            raise ValueError("Select or name an item (e.g. FOODS_3_090) to explain.")
        r = self.pipeline.latest_for(item)
        facts = self._run_facts(r)
        rec = r.critic.recommendation
        text = f"{rec.headline}. {rec.rationale} Verdict: {facts['verdict'].replace('_', ' ')}."
        if rec.key_risks:
            text += f" Main risk: {rec.key_risks[0]}"
        return facts, text, r.run_id

    def _what_if(self, args: dict[str, Any]) -> tuple[dict[str, Any], str, str | None]:
        parsed = _WhatIfArgs.model_validate(args)
        overrides = parsed.overrides()
        if not overrides:
            raise ValueError("Tell me what to change: lead time, service level, demand or "
                             "on-hand stock.")
        base = self.pipeline.latest_for(parsed.item_id)
        new = self.pipeline.what_if(overrides, run_id=base.run_id)
        before, after = self._run_facts(base), self._run_facts(new)
        # Derived figures a planner (or the LLM) naturally quotes, so they are grounded too.
        derived: dict[str, float] = {
            "scenario_demand_units": round(after["mean_daily_demand"] * after["horizon_days"], 1)}
        if "demand_multiplier" in overrides:
            derived["demand_change_pct"] = round((overrides["demand_multiplier"] - 1) * 100, 1)
        if "service_level" in overrides:
            derived["service_level_pct"] = round(overrides["service_level"] * 100, 1)
        facts = {**after, **derived, "changes": overrides,
                 "before": {k: before[k] for k in (
                     "recommended_action", "order_quantity_units", "safety_stock",
                     "stockout_probability", "lead_time_days", "service_level")}}
        change = ", ".join(f"{k.replace('_', ' ')} {v:g}" for k, v in overrides.items())
        text = (
            f"With {change}, the plan for {after['product_name']} changes from "
            f"{before['recommended_action']} {before['order_quantity_units']} units to "
            f"{after['recommended_action']} {after['order_quantity_units']} units "
            f"(safety stock {before['safety_stock']:g} -> {after['safety_stock']:g}, "
            f"stockout probability {before['stockout_probability']:.0%} -> "
            f"{after['stockout_probability']:.0%}). Critic verdict: "
            f"{after['verdict'].replace('_', ' ')}. This is a scenario, not a decision."
        )
        return facts, text, new.run_id

    def _list(self, args: dict[str, Any]) -> tuple[dict[str, Any], str, str | None]:
        rows = self.pipeline.recommendations()
        filters = {"risk_level": "risk_level", "action": "action", "decision": "decision"}
        for arg, column in filters.items():
            if args.get(arg):
                rows = [r for r in rows if str(r[column]).upper() == str(args[arg]).upper()]
        rows.sort(key=lambda r: (-(r["stockout_probability"] or 0), r["item_id"]))
        listed = [{"item_id": r["item_id"], "product_name": r["product_name"],
                   "action": r["action"], "quantity": r["quantity"],
                   "risk_level": r["risk_level"], "decision": r["decision"]}
                  for r in rows[:MAX_LISTED]]
        facts = {"filters": {k: v for k, v in args.items() if v}, "matches": len(rows),
                 "items": listed}
        if not rows:
            return facts, "No recommendations match those filters.", None
        names = "; ".join(f"{r['product_name']} ({r['action']} {r['quantity']}, "
                          f"{r['risk_level']} risk, {r['decision']})" for r in listed)
        more = f" (showing {len(listed)})" if len(rows) > len(listed) else ""
        return facts, f"{len(rows)} item(s) match{more}: {names}.", None

    # ----------------------------------------------------------------- loop
    def _plan(self, question: str, item_id: str | None) -> tuple[CopilotPlan, str]:
        if self.llm.available:
            context = f"Current item: {item_id or 'none'}\nQuestion: {question}"
            plan = parse_plan(self.llm.complete(PLAN_SYSTEM, context))
            if plan is not None:
                if plan.tool != "list" and not plan.args.get("item_id") and item_id:
                    plan.args["item_id"] = item_id
                return plan, f"llm:{self.llm.last_provider}"
        return plan_with_rules(question, item_id), "rules"

    def _phrase(self, question: str, facts: dict[str, Any],
                tool: str) -> tuple[str | None, str | None, list[str]]:
        """LLM answer if it is grounded and consistent; else ``(None, None, problems)``."""
        if not self.llm.available:
            return None, None, []
        compact = compact_facts(facts)
        text = self.llm.complete(ANSWER_SYSTEM,
                                 f"QUESTION: {question}\nFACTS:{facts_json(compact)}")
        if not text:
            return None, None, ["no LLM reply"]
        ok, ungrounded = check_grounding(text, compact)
        problems = [f"unsupported numbers {ungrounded[:5]}"] if not ok else []
        if tool in ("explain", "what_if"):
            problems += check_decision_consistency(
                text, facts["recommended_action"], facts["order_quantity_units"])
        if problems:
            return None, None, problems
        return text, f"llm:{self.llm.last_provider}", []

    def ask(self, question: str, item_id: str | None = None) -> CopilotAnswer:
        """Answer ``question`` (about ``item_id`` unless it names another item)."""
        question = question.strip()
        plan, plan_source = self._plan(question, item_id)
        steps = [f"Plan ({plan_source}): call {plan.tool} with {plan.args or '{}'}."]
        tools = {"explain": self._explain, "what_if": self._what_if, "list": self._list}
        try:
            facts, template, run_id = tools[plan.tool](plan.args)
        except (UnknownRunError, UnknownItemError) as exc:
            item = plan.args.get("item_id") or "this item"
            message = (f"There is no recommendation yet for {item}. Run the agents for it "
                       "first.") if isinstance(exc, UnknownRunError) else f"Unknown item {item}."
            return CopilotAnswer(question=question, answer=message, tool=plan.tool,
                                 args=plan.args, plan_source=plan_source,
                                 steps=[*steps, f"Tool failed: {message}"])
        except (ValueError, ValidationError) as exc:
            message = str(exc).splitlines()[0]
            return CopilotAnswer(question=question, answer=message, tool=plan.tool,
                                 args=plan.args, plan_source=plan_source,
                                 steps=[*steps, f"Tool failed: {message}"])
        steps.append(f"Tool {plan.tool} returned {len(facts)} facts"
                     + (f" (run {run_id})." if run_id else "."))
        answer, source, problems = self._phrase(question, facts, plan.tool)
        if answer is None:
            answer, source = template, "template"
            steps.append("Answer: template" + (f" (LLM answer rejected: {'; '.join(problems)})"
                                               if problems else "."))
        else:
            steps.append(f"Answer: {source}, grounding and consistency checks passed.")
        logger.info("copilot_answered", tool=plan.tool, plan_source=plan_source,
                    answer_source=source)
        return CopilotAnswer(question=question, answer=answer, tool=plan.tool, args=plan.args,
                             plan_source=plan_source, answer_source=source,
                             grounded=not problems, facts=facts, run_id=run_id, steps=steps)
