"""Item Analysis: one product header, then the Forecast, Risk and Inventory workspaces as tabs."""

from __future__ import annotations

import html
import runpy
from pathlib import Path

import streamlit as st

from dashboard.components.cards import page_hero
from dashboard.components.state import get_product, selected_result

SECTIONS = Path(__file__).resolve().parents[1] / "sections"
TABS = ((":material/show_chart: Forecast", "forecast"),
        (":material/shield: Risk & uncertainty", "risk"),
        (":material/inventory_2: Inventory & what-if", "inventory"))
# Colours carry meaning only: action, risk level and Critic verdict.
TONES = {
    "HOLD": ("#159b62", "#e7f6ef"), "REORDER": ("#286ff0", "#eaf1ff"),
    "EXPEDITE": ("#dc454f", "#fdecee"),
    "LOW": ("#0f7a4d", "#e7f6ef"), "MEDIUM": ("#a35f06", "#fff4e5"), "HIGH": ("#c0313b", "#fdecee"),
    "APPROVED": ("#0f7a4d", "#e7f6ef"), "APPROVED_WITH_WARNINGS": ("#a35f06", "#fff4e5"),
    "NEEDS_HUMAN_REVIEW": ("#c0313b", "#fdecee"), "NEEDS_REVISION": ("#6b46c1", "#f1edff"),
}

st.markdown("""
<style>
.ia-head{display:flex;align-items:center;gap:16px;background:linear-gradient(110deg,#fff,#f5f8ff);
  border:1px solid #e1e8f2;border-left:4px solid #286ff0;border-radius:15px;padding:15px 20px;
  margin:0 0 14px;box-shadow:0 3px 12px #12284b08}
.ia-icon{width:50px;height:50px;min-width:50px;border-radius:13px;background:#eaf1ff;display:grid;
  place-items:center;font-size:24px}
.ia-body{flex:1;min-width:0}
.ia-eyebrow{font-size:10px;font-weight:850;letter-spacing:1.3px;color:#286ff0}
.ia-name{font-size:20px;font-weight:850;color:#101b30;letter-spacing:-.4px}
.ia-meta{display:flex;flex-wrap:wrap;gap:6px;margin-top:6px}
.ia-meta span{padding:3px 9px;background:#edf3fc;color:#425875;border-radius:6px;font-size:11px;font-weight:700}
.ia-status{display:flex;flex-direction:column;align-items:flex-end;gap:6px}
.ia-pills{display:flex;gap:6px;flex-wrap:wrap;justify-content:flex-end}
.ia-pill{padding:4px 11px;border-radius:999px;font-size:11px;font-weight:850;letter-spacing:.3px}
.ia-note{font-size:10.5px;color:#9aa6b7}
@media(max-width:800px){.ia-head{flex-wrap:wrap}.ia-status{align-items:flex-start}}
</style>
""", unsafe_allow_html=True)

page_hero("StockPilot AI · Agent workspaces", "Item Analysis",
          "Forecast, risk and inventory reasoning for one product, agent by agent.",
          badge="Forecast · Risk · Inventory", tone="blue")
result = selected_result()
if result is None:
    st.info("No agent results for this item yet. Use **Run item** or **Run all** in the sidebar.")
    st.stop()

product = get_product(result.item_id)
action = result.inventory.action.value
risk = result.risk.risk_level.value
verdict = result.critic.verdict.value


def _pill(text: str, key: str) -> str:
    color, soft = TONES.get(key, ("#52647b", "#eef2f7"))
    return f'<span class="ia-pill" style="color:{color};background:{soft}">{html.escape(text)}</span>'


st.markdown(
    f"""
    <div class="ia-head">
      <div class="ia-icon">🛒</div>
      <div class="ia-body">
        <div class="ia-eyebrow">SELECTED PRODUCT</div>
        <div class="ia-name">{html.escape(product.name)}</div>
        <div class="ia-meta"><span>{html.escape(product.department)}</span>
          <span>Sold per {html.escape(product.unit)}</span><span>{html.escape(product.item_id)}</span>
          <span>{"Perishable" if product.perishable else "Non-perishable"}</span></div>
      </div>
      <div class="ia-status">
        <div class="ia-pills">{_pill(action, action)}{_pill(risk + " RISK", risk)}
          {_pill(verdict.replace("_", " "), verdict)}</div>
        <div class="ia-note">Forecast from {result.forecast.forecast[0].date:%d %b %Y} ·
          {result.forecast.horizon} days</div>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

for tab, (_, name) in zip(st.tabs([label for label, _ in TABS]), TABS, strict=True):
    with tab:
        runpy.run_path(str(SECTIONS / f"{name}.py"), run_name=f"section_{name}")
