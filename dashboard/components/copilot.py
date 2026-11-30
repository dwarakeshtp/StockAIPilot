"""Planner Copilot chat panel (shared by the Review page and the Home assistant rail)."""

from __future__ import annotations

import streamlit as st

from dashboard.components.api_client import ApiError
from dashboard.components.cards import reason_card
from dashboard.components.state import api, product_label

EXAMPLES = (
    "Why this recommendation?",
    "What if lead time is 10 days?",
    "What if demand rises 20%?",
    "Which high risk items are pending?",
)
HISTORY_KEY = "copilot_history"


def _history() -> list[dict]:
    return st.session_state.setdefault(HISTORY_KEY, [])


def _ask(question: str, item_id: str | None) -> None:
    try:
        _history().append(api().ask_copilot(question, item_id))
    except ApiError as exc:
        _history().append({"question": question, "answer": f"Copilot unavailable: {exc.detail}",
                           "tool": "-", "steps": [], "answer_source": "error"})


def _render_answer(entry: dict) -> None:
    with st.chat_message("user"):
        st.markdown(entry["question"])
    with st.chat_message("assistant"):
        st.markdown(entry["answer"])
        source = entry.get("answer_source", "template")
        tool = entry.get("tool", "-")
        st.caption(f"Tool: `{tool}` · answer: {source}"
                   + (" · grounded" if entry.get("grounded", True) else " · LLM answer rejected"))
        if entry.get("steps"):
            with st.expander("How the copilot answered", expanded=False):
                reason_card("Copilot steps", entry["steps"],
                            chips=[(f"Tool · {tool}", "")])


def render_copilot(item_id: str | None, key: str, compact: bool = False) -> None:
    """Ask-and-answer panel; answers come from one tool call on the API."""
    target = product_label(item_id) if item_id else "all items"
    st.caption(f"Ask about {target}. Answers use only numbers from the agents' stored "
               "results; what-if questions create a scenario, never a decision.")
    cols = st.columns(1 if compact else 4)  # one per row in narrow panels: labels fit
    for i, example in enumerate(EXAMPLES):
        if cols[i % len(cols)].button(example, key=f"{key}_ex_{i}", use_container_width=True):
            _ask(example, item_id)
    with st.form(f"{key}_form", clear_on_submit=True, border=False):
        question = st.text_input("Ask the copilot",
                                 placeholder="e.g. What if service level is 98%?",
                                 label_visibility="collapsed")
        if st.form_submit_button("Ask", type="primary") and question.strip():
            _ask(question.strip(), item_id)
    history = _history()
    for entry in reversed(history[-1:] if compact else history[-3:]):
        _render_answer(entry)
