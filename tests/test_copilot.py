"""Tests for the Planner Copilot (rule routing, tools, grounded LLM answers)."""

from __future__ import annotations

import json

import pytest

from src.agents.llm_client import LLMClient
from src.services.copilot import PlannerCopilot, parse_plan, plan_with_rules


class ScriptedLLM(LLMClient):
    """Returns the scripted replies in order."""

    provider = "fake"

    def __init__(self, *replies: str | None) -> None:
        self.replies = list(replies)
        self.prompts: list[str] = []

    def complete(self, system: str, user: str) -> str | None:
        self.prompts.append(user)
        return self.replies.pop(0) if self.replies else None


class NoLLM(ScriptedLLM):
    """No provider configured (template mode)."""

    @property
    def available(self) -> bool:
        return False


@pytest.mark.parametrize(("question", "tool", "args"), [
    ("What if lead time is 10 days?", "what_if", {"item_id": "FOODS_3_090", "lead_time_days": 10}),
    ("what if service level 98%", "what_if", {"item_id": "FOODS_3_090", "service_level": 0.98}),
    ("What if demand rises 20%?", "what_if", {"item_id": "FOODS_3_090", "demand_multiplier": 1.2}),
    ("What if demand drops 25%?", "what_if",
     {"item_id": "FOODS_3_090", "demand_multiplier": 0.75}),
    ("What if on hand is 0 for FOODS_3_120", "what_if", {"item_id": "FOODS_3_120", "on_hand": 0}),
    ("Why expedite?", "explain", {"item_id": "FOODS_3_090"}),
    ("Which high risk items are pending?", "list", {"risk_level": "HIGH", "decision": "PENDING"}),
    ("List all items to expedite", "list", {"action": "EXPEDITE"}),
])
def test_rule_router(question, tool, args) -> None:
    plan = plan_with_rules(question, "FOODS_3_090")
    assert plan.tool == tool
    assert plan.args == args


def test_parse_plan() -> None:
    assert parse_plan('```json\n{"tool": "list", "args": {}}\n```').tool == "list"
    assert parse_plan('{"tool": "delete_everything"}') is None
    assert parse_plan("I think you should explain") is None


@pytest.fixture()
def ran(services):
    item = services.repository.item_ids[0]
    return services, services.pipeline.run_item(item)


def test_rules_explain_what_if_and_list(ran) -> None:
    services, base = ran
    copilot = PlannerCopilot(services.pipeline, NoLLM())

    explain = copilot.ask("Why this recommendation?", base.item_id)
    assert explain.tool == "explain" and explain.answer_source == "template"
    assert base.critic.recommendation.headline in explain.answer

    what_if = copilot.ask("What if lead time is 14 days?", base.item_id)
    assert what_if.tool == "what_if" and what_if.run_id and what_if.run_id != base.run_id
    assert what_if.facts["changes"] == {"lead_time_days": 14.0}
    assert "scenario, not a decision" in what_if.answer
    assert services.pipeline.get_run(what_if.run_id).overrides == {"lead_time_days": 14.0}

    listed = copilot.ask("Which items should I review?")
    assert listed.tool == "list" and listed.facts["matches"] >= 1


def test_missing_run_is_explained(services) -> None:
    copilot = PlannerCopilot(services.pipeline, NoLLM())
    out = copilot.ask("Why?", services.repository.item_ids[0])
    assert "no recommendation yet" in out.answer.lower()


def test_llm_plan_and_grounded_answer(ran) -> None:
    services, base = ran
    inv = base.inventory
    action, qty = inv.action.value, inv.reorder_qty
    answer = (f"{action} {qty} units; risk is {base.risk.risk_level.value} with confidence "
              f"{base.risk.confidence_score:g} out of 100.")
    llm = ScriptedLLM(json.dumps({"tool": "explain", "args": {}}), answer)
    out = PlannerCopilot(services.pipeline, llm).ask("Why?", base.item_id)
    assert out.plan_source == "llm:fake" and out.args["item_id"] == base.item_id
    assert out.answer_source == "llm:fake" and out.answer == answer and out.grounded


def test_ungrounded_llm_answer_falls_back(ran) -> None:
    services, base = ran
    llm = ScriptedLLM("not json", "Order 98765 units right now.")
    out = PlannerCopilot(services.pipeline, llm).ask("Why?", base.item_id)
    assert out.plan_source == "rules"
    assert out.answer_source == "template" and not out.grounded
    assert any("rejected" in step for step in out.steps)
