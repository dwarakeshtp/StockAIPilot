"""Shared reasoning card: one look for every "how the agent got here" section."""

from __future__ import annotations

import html
import re
from collections.abc import Iterable

import streamlit as st

from dashboard.components.formatting import MODEL_NAMES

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

/* Shared page banner (page_hero) */
.sp-page-hero{position:relative;overflow:hidden;display:flex;justify-content:space-between;align-items:center;
  gap:18px;padding:22px 26px;margin:0 0 18px;border-radius:18px;
  background:radial-gradient(circle at 86% 18%,var(--hero-glow),transparent 44%),
             linear-gradient(120deg,#0d1b2d 0%,#16325a 55%,var(--hero-end) 135%);
  box-shadow:0 10px 30px rgba(13,27,45,.18)}
.sp-page-hero::after{content:"";position:absolute;right:-60px;bottom:-95px;width:260px;height:260px;
  border-radius:50%;background:rgba(255,255,255,.05)}
.sp-page-hero-eyebrow{color:var(--hero-eye);font-size:.68rem;font-weight:850;letter-spacing:.14em;
  text-transform:uppercase}
.sp-page-hero-title{color:#fff;font-size:1.8rem;line-height:1.1;font-weight:900;letter-spacing:-.04em;
  margin-top:5px}
.sp-page-hero-sub{color:#c9d3e3;font-size:.84rem;margin-top:7px;max-width:680px;line-height:1.5}
.sp-page-hero-badge{position:relative;z-index:1;display:inline-flex;align-items:center;gap:7px;
  padding:8px 13px;border-radius:99px;background:rgba(255,255,255,.1);border:1px solid rgba(255,255,255,.25);
  color:#eef4fb;font-size:.72rem;font-weight:800;white-space:nowrap}
.sp-page-hero-badge b{width:8px;height:8px;border-radius:50%;background:var(--hero-dot);
  box-shadow:0 0 0 4px color-mix(in srgb,var(--hero-dot) 25%,transparent)}
@media(max-width:850px){.sp-page-hero{align-items:flex-start;flex-direction:column}
  .sp-page-hero-title{font-size:1.45rem}}
"""

Line = str | tuple[str, object]

# (glow, gradient end, eyebrow colour, badge dot) per banner tone.
HERO_TONES = {
    "blue": ("rgba(33,212,232,.28)", "#286ff0", "#7fd8ff", "#3ee08f"),
    "violet": ("rgba(133,80,215,.38)", "#5b4bd6", "#c4b5fd", "#a78bfa"),
    "green": ("rgba(52,211,153,.30)", "#0b9877", "#86efcf", "#3ee08f"),
    "amber": ("rgba(245,158,11,.30)", "#c2410c", "#fcd38d", "#fbbf24"),
}


def page_hero(eyebrow: str, title: str, subtitle: str, badge: str = "",
              tone: str = "blue") -> None:
    """The dark gradient banner that opens every main page."""
    glow, end, eye, dot = HERO_TONES.get(tone, HERO_TONES["blue"])
    badge_html = (f'<div class="sp-page-hero-badge"><b></b>{html.escape(badge)}</div>'
                  if badge else "")
    st.markdown(
        f'<div class="sp-page-hero" style="--hero-glow:{glow};--hero-end:{end};'
        f'--hero-eye:{eye};--hero-dot:{dot}"><div>'
        f'<div class="sp-page-hero-eyebrow">{html.escape(eyebrow)}</div>'
        f'<div class="sp-page-hero-title">{html.escape(title)}</div>'
        f'<div class="sp-page-hero-sub">{html.escape(subtitle)}</div></div>{badge_html}</div>',
        unsafe_allow_html=True,
    )


# Display names shared by every table header and model label.
_ACRONYMS = {"mae": "MAE", "rmse": "RMSE", "mape": "MAPE", "wape": "WAPE", "id": "ID",
             "sku": "SKU", "llm": "LLM", "eta": "ETA", "utc": "UTC", "moq": "MOQ", "qty": "Qty"}


def pretty_label(name: object) -> str:
    """``"item_id"`` -> ``"Item ID"``, ``"stockout_days"`` -> ``"Stockout days"``."""
    text = str(name)
    if text in MODEL_NAMES:
        return MODEL_NAMES[text]
    if text == "n":
        return "Days"  # metric sample size: days scored
    if "_" not in text and not text.islower():
        return text  # already a display label
    words = [_ACRONYMS.get(w.lower(), w.lower()) for w in text.split("_") if w]
    if not words:
        return text
    first = words[0]
    words[0] = first if first.isupper() else first[:1].upper() + first[1:]
    return " ".join(words)


def pretty_table(frame):
    """Copy of ``frame`` with readable column headers (and model-name index labels)."""
    out = frame.rename(columns=pretty_label)
    if out.index.dtype == object:  # only model names; item codes etc. stay as they are
        out.index = [MODEL_NAMES.get(str(i), i) for i in out.index]
    if out.index.name:
        out.index.name = pretty_label(out.index.name)
    return out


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


def explain_panel(summary: str, steps: Iterable[Line], *, key: str,
                  technical: Iterable[str] = (), narrative: str = "") -> None:
    """Business-friendly "how the AI got here": summary, plain steps, optional tech detail."""
    reason_card("How the AI reached this, step by step", steps,
                intro=f"**In short:** {summary}", chips=[("Plain-language summary", "ok")])
    technical = [t for t in technical if str(t).strip()]
    if (technical or narrative) and st.toggle(
            "Show technical details", key=key,
            help="The agent's own notes and AI write-up, with model and statistical terms."):
        if technical:
            reason_card("Agent notes (technical)", technical, bullets=True)
        narrative_card("AI write-up", narrative)


def narrative_card(title: str, text: str) -> None:
    """LLM-written narrative, one step per paragraph, in the purple AI style."""
    paragraphs = [p for p in re.split(r"\n+", text or "") if p.strip()]
    if paragraphs:
        reason_card(title, paragraphs, variant="ai", chips=[("AI narrative", "")])
