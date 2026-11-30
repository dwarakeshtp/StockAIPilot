"""Shared reasoning card: one look for every "how the agent got here" section."""

from __future__ import annotations

import html
import re
from collections.abc import Iterable

import streamlit as st

# Injected once, globally, by dashboard/app.py.
CARD_CSS = """
.cr-card{background:#fff;border:1px solid #e3eaf4;border-left:3px solid #286ff0;border-radius:12px;
  padding:10px 14px;margin:8px 0 6px}
.cr-card-head{display:flex;align-items:center;justify-content:space-between;gap:8px;flex-wrap:wrap;
  padding-bottom:7px;margin-bottom:3px;border-bottom:1px solid #edf1f6}
.cr-card-title{font-size:.86rem;font-weight:850;color:#142238}
.cr-chips{display:flex;gap:6px;flex-wrap:wrap}
.cr-chip{padding:3px 8px;border-radius:6px;font-size:10px;font-weight:800;letter-spacing:.3px;
  background:#eaf1ff;color:#286ff0}
.cr-chip.ok{background:#e6f7f0;color:#0b8a55}.cr-chip.bad{background:#fdecec;color:#c2343e}
.cr-intro{padding:7px 10px;margin:6px 0 4px;background:#f3f7ff;border:1px solid #dce8fb;
  border-radius:9px;color:#344861;font-size:.76rem;line-height:1.45}
.cr-step{display:flex;align-items:flex-start;gap:8px;padding:6px 0;border-bottom:1px solid #edf1f6;
  color:#344861;font-size:.79rem;line-height:1.45;overflow-wrap:anywhere}
.cr-step:last-child{border-bottom:0}
.cr-num{display:flex;align-items:center;justify-content:center;width:22px;height:22px;min-width:22px;
  border-radius:6px;background:#eaf1ff;color:#286ff0;font-size:10px;font-weight:900}
.cr-card.risk{border-left-color:#e8a33d}.cr-card.risk .cr-num{background:#fff4e5;color:#c57b13}
.cr-card.ai{border-left-color:#7c3aed}.cr-card.ai .cr-num{background:#f3e8ff;color:#7c3aed}
.cr-card.ok{border-left-color:#0b9b78}.cr-card.ok .cr-num{background:#e6f7f2;color:#0b8a55}
"""

Line = str | tuple[str, object]


def _rich(text: object) -> str:
    """HTML-escape ``text`` but keep ``**bold**`` and ``code`` markdown."""
    safe = html.escape(str(text).strip().removeprefix("- ").removeprefix("* "))
    safe = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", safe)
    return re.sub(r"`(.+?)`", r"<code>\1</code>", safe)


def _row(line: Line) -> str:
    if isinstance(line, tuple):
        label, detail = line
        return f"<b>{html.escape(str(label))}:</b> {_rich(detail)}"
    return _rich(line)


def reason_card(title: str, lines: Iterable[Line], *, variant: str = "",
                chips: list[tuple[str, str]] | None = None, bullets: bool = False,
                intro: str = "") -> None:
    """Render a titled card of numbered (or bulleted) steps.

    ``lines`` holds plain strings or ``(label, detail)`` pairs. ``variant`` is one of
    ``""`` (blue), ``"risk"`` (amber), ``"ai"`` (purple, LLM text) or ``"ok"`` (green).
    ``chips`` are ``(label, "" | "ok" | "bad")`` tags shown beside the title.
    """
    items = [ln for ln in lines if (ln if isinstance(ln, tuple) else str(ln).strip())]
    chip_html = "".join(f'<span class="cr-chip {cls}">{html.escape(label)}</span>'
                        for label, cls in chips or [])
    rows = "".join(
        f'<div class="cr-step"><span class="cr-num">{"•" if bullets else f"{i:02d}"}</span>'
        f'<div>{_row(line)}</div></div>'
        for i, line in enumerate(items, 1)
    )
    intro_html = f'<div class="cr-intro">{_rich(intro)}</div>' if intro else ""
    st.markdown(
        f'<div class="cr-card {variant}"><div class="cr-card-head">'
        f'<span class="cr-card-title">{html.escape(title)}</span>'
        f'<span class="cr-chips">{chip_html}</span></div>{intro_html}{rows}</div>',
        unsafe_allow_html=True,
    )


def narrative_card(title: str, text: str) -> None:
    """LLM-written narrative, one step per paragraph, in the purple AI style."""
    paragraphs = [p for p in re.split(r"\n+", text or "") if p.strip()]
    if paragraphs:
        reason_card(title, paragraphs, variant="ai", chips=[("AI narrative", "")])
