"""Prompt templates for agent narratives and the Critic write-up.

Facts are sent as compact JSON (no indentation, ``None`` dropped, floats rounded)
because every character is billed as prompt tokens.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any

from src.utils.io import to_jsonable

FLOAT_DIGITS = 3

NARRATOR_SYSTEM = (
    "You are an analyst in a retail inventory-planning team. You explain results "
    "produced by deterministic models. Rules: use ONLY the numbers in the FACTS JSON "
    "(you may round them); never invent numbers, dates or causes; be concise and "
    "plain-spoken; no markdown headings; no bullet lists."
)

WRITEUP_SYSTEM = (
    "You are the Critic Agent of a demand-forecasting system, writing for a store inventory "
    "manager. Use ONLY numbers present in FACTS (rounding allowed); never invent figures, "
    "dates or causes; plain text, no markdown. Reply with one JSON object whose values are "
    "strings, using exactly the requested keys."
)

EXPLANATION_SPEC = (
    "4-6 sentences explaining the final recommendation: refer to the item by product_name, "
    "give the recommended action and quantity, the main reason, the key risks and any "
    "validation issues, and state that the decision requires human approval"
)


def _compact(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {k: _compact(v) for k, v in value.items() if v is not None}
    if isinstance(value, list):
        return [_compact(v) for v in value]
    if isinstance(value, float):
        return round(value, FLOAT_DIGITS)
    return value


def compact_facts(facts: Any) -> Any:
    """JSON-safe copy of ``facts`` without ``None`` values and with rounded floats."""
    return _compact(to_jsonable(facts))


def facts_json(facts: Any) -> str:
    """Compact JSON rendering of already-compacted ``facts``."""
    return json.dumps(facts, separators=(",", ":"), ensure_ascii=False)


def narrative_prompt(agent_role: str, task: str, facts: dict[str, Any]) -> str:
    """Build the user prompt for a single agent narrative."""
    return f"ROLE: {agent_role}\nTASK: {task}\nWrite 2-3 sentences.\nFACTS:{facts_json(facts)}"


def writeup_prompt(facts: dict[str, Any], sections: Mapping[str, str]) -> str:
    """Build one user prompt asking for every ``sections`` key (key -> what to write)."""
    keys = "\n".join(f'"{key}": {spec}' for key, spec in sections.items())
    return f"FACTS:{facts_json(facts)}\nReturn JSON with these keys:\n{keys}"
