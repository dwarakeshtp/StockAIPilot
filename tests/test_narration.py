"""Tests for the batched LLM write-up (one call per decision) and compact prompts."""

from __future__ import annotations

import json

import pytest
from factories import make_forecast, make_params, make_quality, make_risk

from src.agents.critic_agent import CriticAgent
from src.agents.inventory_agent import InventoryAgent
from src.agents.llm_client import LLMClient
from src.agents.narration import parse_sections
from src.agents.prompts import compact_facts, facts_json
from src.agents.schemas import Verdict
from src.orchestration.runner import PipelineRunner

SECTIONS = ("explanation", "forecast", "risk", "inventory")


class RecordingLLM(LLMClient):
    """Returns ``reply`` and records every prompt."""

    provider = "fake"

    def __init__(self, reply: str | None = None) -> None:
        self.reply = reply
        self.prompts: list[tuple[str, str]] = []

    def complete(self, system: str, user: str) -> str | None:
        self.prompts.append((system, user))
        return self.reply


def _with_llm(settings, **updates):
    return settings.model_copy(update={"llm": settings.llm.model_copy(update=updates)})


def _critic_run(settings, llm, **kwargs):
    forecast, risk = make_forecast(), make_risk()
    inventory = InventoryAgent(settings).run("X", forecast, risk, make_params(on_hand=120))
    out = CriticAgent(settings, llm=llm).run("X", forecast, risk, inventory, make_quality(),
                                             history_max=40, **kwargs)
    return out, forecast, risk, inventory


GOOD_REPLY = json.dumps({
    "explanation": "Hold X: inventory position 120 covers about 12 days; requires human approval.",
    "forecast": "The arima model expects about 70 units over the next 7 days.",
    "risk": "Confidence is 80 out of 100, so risk is LOW.",
    "inventory": "No order is needed because position 120 is above the reorder point.",
})


@pytest.mark.parametrize("text, expected", [
    ('{"explanation": "a", "risk": "b", "other": "c"}', {"explanation": "a", "risk": "b"}),
    ('```json\n{"explanation": "a"}\n```', {"explanation": "a"}),
    ('{"explanation": "a \\"q\\"", "risk": "cut off', {"explanation": 'a "q"'}),
    ("Plain text answer.", {"explanation": "Plain text answer."}),
    ('{"explanation": 3}', {}),
])
def test_parse_sections(text, expected) -> None:
    assert parse_sections(text, SECTIONS) == expected


def test_compact_facts_drops_none_and_rounds() -> None:
    facts = compact_facts({"a": 0.123456, "b": None, "c": [1.98765, {"d": None}], "e": True})
    assert facts == {"a": 0.123, "c": [1.988, {}], "e": True}
    assert facts_json(facts) == '{"a":0.123,"c":[1.988,{}],"e":true}'


def test_one_call_writes_explanation_and_every_narrative(settings) -> None:
    llm = RecordingLLM(GOOD_REPLY)
    out, forecast, risk, inventory = _critic_run(settings, llm)
    assert len(llm.prompts) == 1
    assert out.explanation_source == "llm:fake" and out.grounding_passed
    assert forecast.narrative.startswith("The arima model")
    assert risk.narrative.startswith("Confidence is 80")
    assert inventory.narrative.startswith("No order")
    user = llm.prompts[0][1]
    assert user.count('"recommended_action"') == 1  # shared facts are sent once
    assert "\n  " not in user  # compact JSON
    assert "INFO:" not in user


def test_ungrounded_section_is_dropped_alone(settings) -> None:
    reply = json.loads(GOOD_REPLY) | {"risk": "Confidence is 13.7 out of 100."}
    out, _, risk, inventory = _critic_run(settings, RecordingLLM(json.dumps(reply)))
    assert out.explanation_source == "llm:fake"
    assert risk.narrative is None
    assert inventory.narrative is not None


def test_only_requested_and_missing_narratives_are_asked_for(settings) -> None:
    llm = RecordingLLM(GOOD_REPLY)
    forecast, risk = make_forecast(), make_risk()
    risk.narrative = "already written"
    inventory = InventoryAgent(settings).run("X", forecast, risk, make_params(on_hand=120))
    CriticAgent(settings, llm=llm).run("X", forecast, risk, inventory, make_quality(),
                                       history_max=40, narrate=("risk", "inventory"))
    user = llm.prompts[0][1]
    assert '"inventory":' in user and '"risk":' not in user and '"forecast":' not in user
    assert risk.narrative == "already written" and forecast.narrative is None


def test_per_agent_mode_keeps_agent_calls(settings) -> None:
    per_agent = _with_llm(settings, narration="per_agent")
    llm = RecordingLLM(None)
    forecast, risk = make_forecast(), make_risk()
    InventoryAgent(per_agent, llm=llm).run("X", forecast, risk, make_params(on_hand=120))
    assert len(llm.prompts) == 1
    out, *_ = _critic_run(per_agent, llm)
    assert out.verdict != Verdict.NEEDS_REVISION
    assert '"explanation":' in llm.prompts[-1][1] and '"inventory":' not in llm.prompts[-1][1]


def test_pipeline_makes_one_llm_call_even_with_a_revision(settings, repository) -> None:
    critic = settings.critic.model_copy(update={"model_disagreement_threshold": -1.0})
    forced = settings.model_copy(update={"critic": critic})
    llm = RecordingLLM(None)
    runner = PipelineRunner(forced, repository=repository, llm=llm)
    result = runner.run_item(repository.item_ids[0])
    assert result.revision_count == 1
    assert len(llm.prompts) == 1
    runner.what_if(result, {"lead_time_days": 9})
    assert len(llm.prompts) == 2
    assert '"forecast":' not in llm.prompts[-1][1].split("Return JSON")[1]


def test_pipeline_sets_narratives_in_result(settings, repository) -> None:
    runner = PipelineRunner(settings, repository=repository, llm=RecordingLLM(
        json.dumps({"explanation": "Requires human approval.", "forecast": "Forecast text.",
                    "risk": "Risk text.", "inventory": "Inventory text."})))
    result = runner.run_item(repository.item_ids[0])
    assert result.forecast.narrative == "Forecast text."
    assert result.risk.narrative == "Risk text."
    assert result.inventory.narrative == "Inventory text."
    # The explanation never states the action, so it falls back to the template while
    # the grounded narratives from the same call are kept.
    assert result.critic.explanation_source == "template"
    assert any("recommended action" in step for step in result.critic.reasoning)
