"""Inventory Planning Agent page with a polished planning workspace and What-if panel."""

from __future__ import annotations

import html

import pandas as pd
import streamlit as st

from dashboard.components.api_client import ApiError
from dashboard.components.cards import narrative_card, reason_card
from dashboard.components.charts import inventory_projection_figure
from dashboard.components.formatting import verdict_badge
from dashboard.components.state import (
    api,
    get_product,
    get_settings,
    selected_result,
    what_if_results,
)

st.markdown(
    """
    <style>
    .ip-hero{display:flex;align-items:center;gap:15px;padding:17px 20px;margin:0 0 18px;
      background:linear-gradient(110deg,#fff 0%,#f4f8ff 100%);border:1px solid #e2e9f4;
      border-left:4px solid #286ff0;border-radius:15px;box-shadow:0 4px 15px #12284b0a}
    .ip-icon{width:52px;height:52px;min-width:52px;display:flex;align-items:center;
      justify-content:center;background:#eaf1ff;border-radius:13px;font-size:25px}
    .ip-eyebrow{font-size:10px;font-weight:850;letter-spacing:1.4px;color:#286ff0}
    .ip-name{font-size:19px;font-weight:850;color:#101b30;letter-spacing:-.4px;margin-top:2px}
    .ip-meta{display:flex;flex-wrap:wrap;gap:7px;margin-top:7px}
    .ip-meta span{padding:4px 9px;background:#edf3fc;color:#425875;border-radius:6px;
      font-size:11px;font-weight:700}
    .ip-profile{font-size:12px;color:#718096;margin-top:8px;line-height:1.5}
    .ip-title{font-size:1.02rem;font-weight:850;color:#142238;letter-spacing:-.02em}
    .ip-sub{font-size:.72rem;color:#8290a4;font-weight:600}
    .ip-kpi{height:100%;min-height:112px;background:#fff;border:1px solid #e4eaf3;
      border-radius:14px;padding:13px 14px;box-shadow:0 3px 12px #12284b08}
    .ip-kpi-label{font-size:10px;font-weight:850;letter-spacing:.55px;color:#718096}
    .ip-kpi-value{font-size:1.48rem;font-weight:900;letter-spacing:-.04em;color:#142238;margin-top:8px}
    .ip-kpi-help{font-size:10px;color:#8a97a9;margin-top:5px;line-height:1.4}
    .ip-rec{display:flex;align-items:center;gap:16px;background:#fff;border:1px solid #e4eaf3;
      border-left:5px solid var(--accent);border-radius:14px;padding:14px 18px;
      box-shadow:0 3px 12px #12284b08;margin:10px 0 14px}
    .ip-rec-action{flex:none;padding:7px 14px;border-radius:999px;font-size:12px;font-weight:900;
      letter-spacing:.6px;color:var(--accent);background:var(--soft)}
    .ip-rec-body{flex:1;min-width:0}
    .ip-rec-head{font-size:15px;font-weight:850;color:#101b30;letter-spacing:-.2px}
    .ip-rec-why{font-size:12px;color:#66768c;margin-top:3px;line-height:1.45}
    .ip-rec-verdict{flex:none;padding:6px 12px;border-radius:999px;font-size:11px;font-weight:850;
      letter-spacing:.4px;color:var(--vcolor);background:var(--vsoft);border:1px solid var(--vborder)}
    .ip-bar{position:relative;height:6px;border-radius:99px;background:#edf1f7;margin-top:9px;max-width:420px}
    .ip-bar-fill{position:absolute;left:0;top:0;bottom:0;border-radius:99px;background:var(--accent);opacity:.85}
    .ip-bar-rop{position:absolute;top:-3px;width:2px;height:12px;background:#142238;border-radius:2px}
    .ip-bar-legend{font-size:10px;color:#8a97a9;margin-top:5px}
    .ip-kpis{display:grid;grid-template-columns:repeat(6,minmax(0,1fr));gap:12px;margin-bottom:6px}
    .ip-card{background:#fff;border:1px solid #e4eaf3;border-radius:14px;padding:13px 14px;
      box-shadow:0 3px 12px #12284b08;border-top:3px solid var(--tone)}
    .ip-card-top{display:flex;align-items:center;gap:8px}
    .ip-card-icon{width:26px;height:26px;border-radius:8px;display:grid;place-items:center;
      font-size:13px;background:var(--tsoft);color:var(--tone)}
    .ip-card-label{font-size:10px;font-weight:850;letter-spacing:.55px;color:#718096}
    .ip-card-value{font-size:1.5rem;font-weight:900;letter-spacing:-.04em;color:#142238;margin-top:9px}
    .ip-card-help{font-size:10.5px;color:#8a97a9;margin-top:3px;line-height:1.4}
    @media(max-width:1100px){.ip-kpis{grid-template-columns:repeat(3,minmax(0,1fr))}}
    @media(max-width:640px){.ip-kpis{grid-template-columns:repeat(2,minmax(0,1fr))}
      .ip-rec{flex-wrap:wrap}}
    .ip-callout{padding:12px 14px;border:1px solid #dce8fb;background:#f3f7ff;
      border-radius:12px;color:#536984;font-size:12px;line-height:1.6}
    .ip-section{margin:8px 0 10px}
    div[data-testid="stPlotlyChart"]{background:#fff;border:1px solid #e5eaf2;
      border-radius:15px;padding:8px;box-shadow:0 3px 12px #12284b08}
    div[data-testid="stDataFrame"]{border:1px solid #e5eaf2;border-radius:12px;overflow:hidden}
    div[data-testid="stForm"]{background:#fff;border:1px solid #e4eaf3;border-radius:15px;padding:15px}
    @media(max-width:750px){.ip-hero{align-items:flex-start}.ip-name{font-size:17px}}
    </style>
    """,
    unsafe_allow_html=True,
)

result = selected_result()
if result is None:
    st.info("No agent results for this item yet. Use **Run item** or **Run all** in the sidebar.")
    st.stop()

inv = result.inventory
p = inv.params
product = get_product(result.item_id)
safe_name = html.escape(product.name)
safe_id = html.escape(product.item_id)
safe_department = html.escape(product.department)
safe_unit = html.escape(product.unit)
safe_profile = html.escape(product.profile_note or "Product profile information unavailable")

st.markdown(
    f"""
    <div class="ip-hero">
      <div class="ip-icon">📦</div>
      <div>
        <div class="ip-eyebrow">CURRENT PRODUCT · INVENTORY WORKSPACE</div>
        <div class="ip-name">{safe_name}</div>
        <div class="ip-meta"><span>{safe_department}</span><span>Sold per {safe_unit}</span>
          <span>{safe_id}</span></div>
        <div class="ip-profile">{safe_profile}</div>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    '<div class="ip-title">Inventory planning</div>'
    '<div class="ip-sub">Replenishment recommendation, projected stock and planning assumptions</div>',
    unsafe_allow_html=True,
)

# Colours carry meaning only: action (green / blue / red) and Critic verdict.
ACTION_TONES = {"HOLD": ("#159b62", "#e7f6ef"), "REORDER": ("#286ff0", "#eaf1ff"),
                "EXPEDITE": ("#dc454f", "#fdecee")}
VERDICT_TONES = {"APPROVED": ("#0f7a4d", "#e7f6ef", "#c9ead9"),
                 "APPROVED_WITH_WARNINGS": ("#a35f06", "#fff4e5", "#f6dcb1"),
                 "NEEDS_HUMAN_REVIEW": ("#c0313b", "#fdecee", "#f5c7cb"),
                 "NEEDS_REVISION": ("#6b46c1", "#f1edff", "#dccff7")}
GREEN, AMBER, RED, BLUE, SLATE = (("#159b62", "#e7f6ef"), ("#c57b13", "#fff4e5"),
                                  ("#dc454f", "#fdecee"), ("#286ff0", "#eaf1ff"),
                                  ("#94a3b8", "#eef2f7"))

action = inv.action.value
accent, soft = ACTION_TONES.get(action, SLATE)
verdict = result.critic.verdict.value
vcolor, vsoft, vborder = VERDICT_TONES.get(verdict, ("#52647b", "#eef2f7", "#dfe5ee"))
# Stock bar: inventory position against the reorder point (scale = the larger x 1.25).
scale = max(inv.inventory_position, inv.reorder_point, 1) * 1.25
fill_pct = max(0.0, min(inv.inventory_position / scale, 1.0)) * 100
rop_pct = max(0.0, min(inv.reorder_point / scale, 1.0)) * 100
st.markdown(
    f"""
    <div class="ip-rec" style="--accent:{accent};--soft:{soft}">
      <div class="ip-rec-action">{html.escape(action)}</div>
      <div class="ip-rec-body">
        <div class="ip-rec-head">{html.escape(result.critic.recommendation.headline)}</div>
        <div class="ip-rec-why">{html.escape(result.critic.recommendation.rationale)}</div>
        <div class="ip-bar"><div class="ip-bar-fill" style="width:{fill_pct:.1f}%"></div>
          <div class="ip-bar-rop" style="left:{rop_pct:.1f}%"></div></div>
        <div class="ip-bar-legend">Stock position {inv.inventory_position:,.0f} · reorder
          point {inv.reorder_point:,.0f} (black mark)</div>
      </div>
      <div class="ip-rec-verdict" style="--vcolor:{vcolor};--vsoft:{vsoft};--vborder:{vborder}">
        {html.escape(verdict.replace("_", " "))}</div>
    </div>
    """,
    unsafe_allow_html=True,
)

stockout = inv.stockout_probability
stockout_tone = GREEN if stockout <= 0.1 else AMBER if stockout <= 0.3 else RED
cover_tone = RED if inv.days_of_cover < p.lead_time_days else (
    AMBER if inv.days_of_cover < p.lead_time_days + 7 else GREEN)
order_tone = BLUE if inv.reorder_qty > 0 else SLATE
cards = [
    ("🛡", "SAFETY STOCK", f"{inv.safety_stock:,.0f}", "Buffer for demand uncertainty", SLATE),
    ("⚑", "REORDER POINT", f"{inv.reorder_point:,.0f}", "Order when stock falls below", SLATE),
    ("▤", "STOCK POSITION", f"{inv.inventory_position:,.0f}", "On hand + on order", SLATE),
    ("＋", "SUGGESTED ORDER", f"{inv.reorder_qty:,}",
     "After pack size and MOQ" if inv.reorder_qty else "No order needed", order_tone),
    ("⚠", "STOCKOUT RISK", f"{stockout:.0%}", "Before new stock can arrive", stockout_tone),
    ("⏱", "DAYS OF COVER", f"{inv.days_of_cover:.1f}",
     f"Lead time {p.lead_time_days:g} days", cover_tone),
]
st.markdown(
    '<div class="ip-kpis">' + "".join(
        f'<div class="ip-card" style="--tone:{tone};--tsoft:{tsoft}">'
        f'<div class="ip-card-top"><div class="ip-card-icon">{icon}</div>'
        f'<div class="ip-card-label">{label}</div></div>'
        f'<div class="ip-card-value">{value}</div><div class="ip-card-help">{help_text}</div></div>'
        for icon, label, value, help_text, (tone, tsoft) in cards) + "</div>",
    unsafe_allow_html=True,
)

st.markdown("")
left, right = st.columns([3, 2], gap="large")
with left:
    st.markdown('<div class="ip-section"><span class="ip-title">Projected inventory position</span>'
                '<div class="ip-sub">Expected stock movement against replenishment thresholds</div></div>',
                unsafe_allow_html=True)
    st.plotly_chart(
        inventory_projection_figure(result),
        use_container_width=True,
        config={"displayModeBar": False, "responsive": True},
    )
with right:
    st.markdown('<div class="ip-section"><span class="ip-title">Planning assumptions</span>'
                '<div class="ip-sub">SIMULATED INPUTS · Inventory parameters used for this plan</div></div>',
                unsafe_allow_html=True)
    assumptions = pd.DataFrame({
        "Parameter": [
            "On-hand stock", "On-order quantity", "Open-order ETA",
            "Supplier lead time", "Lead-time variability", "Minimum order quantity",
            "Pack size", "Unit cost", "Target service level", "Review period",
        ],
        "Value": [
            f"{p.on_hand:,.0f} {safe_unit}", f"{p.on_order:,.0f} {safe_unit}",
            f"{p.on_order_eta_days} days", f"{p.lead_time_days:g} days",
            f"{p.lead_time_std:.2f} days", f"{p.moq} {safe_unit}",
            f"{p.pack_size} {safe_unit}", f"${p.unit_cost:.2f}",
            f"{inv.service_level:.0%}", f"{inv.review_period_days} days",
        ],
    })
    st.dataframe(assumptions, hide_index=True, use_container_width=True)
    st.markdown(
        f'<div class="ip-callout">Average daily demand: <b>{inv.mean_daily_demand:.1f}</b> {safe_unit}'
        f' · Adjusted demand variability: <b>{inv.adjusted_demand_std:.2f}</b>'
        f' · EOQ reference: <b>{inv.eoq:,.0f}</b> units</div>',
        unsafe_allow_html=True,
    )

with st.expander("How the Inventory Agent reached this plan", expanded=False):
    reason_card("Planning basis", [
        ("Demand basis", f"{inv.mean_daily_demand:.1f} units per day"),
        ("Lead-time demand", f"{inv.lead_time_demand:,.1f} units"),
        ("Inventory position", f"{inv.inventory_position:,.1f} units"),
    ])
    if inv.reasoning:
        reason_card("Agent reasoning", inv.reasoning)
    narrative_card("Inventory narrative", inv.narrative)

st.markdown("")
st.markdown('<div class="ip-title">What-if scenario planner</div>'
            '<div class="ip-sub">Explore how demand, supplier lead time and available stock change the replenishment plan.</div>',
            unsafe_allow_html=True)
settings = get_settings()
with st.form("what_if"):
    f = st.columns(4)
    lead_time = f[0].slider("Lead time (days)", 1, 21, int(round(p.lead_time_days)))
    service = f[1].slider("Service level", 0.80, 0.99,
                          float(settings.inventory.service_level), step=0.01)
    demand_mult = f[2].slider("Demand multiplier", 0.5, 3.0, 1.0, step=0.1,
                              help="For example, 1.5 represents a 50% demand increase.")
    on_hand = f[3].number_input("On-hand stock", min_value=0, value=int(p.on_hand), step=10)
    submitted = st.form_submit_button("Run what-if scenario", type="primary", use_container_width=True)

if submitted:
    overrides = {
        "lead_time_days": float(lead_time),
        "service_level": float(service),
        "demand_multiplier": float(demand_mult),
        "on_hand": float(on_hand),
    }
    with st.spinner("Re-planning inventory scenario..."):
        try:
            what_if_results()[result.item_id] = api().what_if(result.run_id, overrides)
        except ApiError as exc:
            st.error(f"What-if failed: {exc.detail}")

scenario = what_if_results().get(result.item_id)
if scenario is not None:
    s_inv = scenario.inventory
    st.markdown("#### Baseline vs. what-if")
    comparison = pd.DataFrame({
        "Metric": ["Recommended action", "Suggested order", "Safety stock", "Reorder point",
                   "Stockout probability", "Days of cover", "Critic verdict"],
        "Current plan": [inv.action.value, f"{inv.reorder_qty:,}", f"{inv.safety_stock:.1f}",
                         f"{inv.reorder_point:.1f}", f"{inv.stockout_probability:.0%}",
                         f"{inv.days_of_cover:.1f}", result.critic.verdict.value],
        "What-if plan": [s_inv.action.value, f"{s_inv.reorder_qty:,}", f"{s_inv.safety_stock:.1f}",
                         f"{s_inv.reorder_point:.1f}", f"{s_inv.stockout_probability:.0%}",
                         f"{s_inv.days_of_cover:.1f}", scenario.critic.verdict.value],
    })
    w1, w2 = st.columns([2, 3], gap="large")
    with w1:
        st.dataframe(comparison, hide_index=True, use_container_width=True)
        verdict_badge(scenario.critic.verdict)
    with w2:
        st.plotly_chart(
            inventory_projection_figure(scenario),
            use_container_width=True,
            config={"displayModeBar": False, "responsive": True},
            key="what_if_chart",
        )
    st.info(scenario.critic.explanation, icon=":material/gavel:")
