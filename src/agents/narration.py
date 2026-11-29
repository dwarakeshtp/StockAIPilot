"""Single-call LLM write-up: agent narratives and the Critic explanation together.

One request replaces up to four (one per agent plus the Critic): the facts are
sent once, deduplicated, and the model returns a JSON object with one string
per requested section. Each section is grounding-checked on its own, so a bad
section falls back to its template without discarding the others.
"""

from __future__ import annotations

import json
import re
from collections.abc import Collection, Mapping
from dataclasses import dataclass, field
from typing import Any

from src.agents.grounding import check_grounding
from src.agents.llm_client import LLMClient
from src.agents.prompts import WRITEUP_SYSTEM, writeup_prompt

EXPLANATION = "explanation"
_PAIR_RE = re.compile(r'"(\w+)"\s*:\s*"((?:[^"\\]|\\.)*)"')


def parse_sections(text: str, keys: Collection[str]) -> dict[str, str]:
    """Extract the requested string sections from an LLM reply.

    Accepts a JSON object (optionally inside a code fence), salvages complete
    ``"key": "value"`` pairs from a truncated object, and treats a plain-text
    reply as the explanation.
    """
    body = text.strip()
    start, end = body.find("{"), body.rfind("}")
    if start != -1 and end > start:
        try:
            data = json.loads(body[start:end + 1])
        except json.JSONDecodeError:
            data = None
        if isinstance(data, dict):
            return {k: v.strip() for k, v in data.items()
                    if k in keys and isinstance(v, str) and v.strip()}
    if start != -1:
        sections: dict[str, str] = {}
        for key, raw in _PAIR_RE.findall(body[start:]):
            if key in keys:
                try:
                    value = json.loads(f'"{raw}"').strip()
                except json.JSONDecodeError:
                    continue
                if value:
                    sections[key] = value
        return sections
    return {EXPLANATION: body} if EXPLANATION in keys and body else {}


@dataclass
class WriteUp:
    """Grounded sections of one LLM write-up."""

    sections: dict[str, str] = field(default_factory=dict)
    rejected: dict[str, list[str]] = field(default_factory=dict)
    provider: str | None = None
    called: bool = False


def write_up(llm: LLMClient, facts: dict[str, Any], specs: Mapping[str, str]) -> WriteUp:
    """Ask ``llm`` for every section in ``specs`` in one call and keep grounded ones.

    Args:
        llm: Client to call (must be available).
        facts: Compacted facts; the only numbers the text may use.
        specs: Section key -> instruction (e.g. ``"2 sentences on ..."``).
    """
    text = llm.complete(WRITEUP_SYSTEM, writeup_prompt(facts, specs))
    result = WriteUp(called=True)
    if not text:
        return result
    for key, value in parse_sections(text, specs).items():
        passed, ungrounded = check_grounding(value, facts)
        if passed:
            result.sections[key] = value
        else:
            result.rejected[key] = ungrounded
    if result.sections:
        result.provider = llm.last_provider
    return result
