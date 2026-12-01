"""StockPilot Home dashboard with an accessible, colour-coded Recommended Actions table."""
from __future__ import annotations

import html

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from dashboard.components.api_client import ApiError
from dashboard.components.copilot import render_copilot
from dashboard.components.state import (
    api,
    get_daily_sales_total,
    get_product,
    results,
    selected_item,
)
from src.utils.clock import fmt_ist, now_ist

BLUE, PURPLE, GREEN = "#2874F0", "#9559E8", "#18A96B"
AMBER, RED, INK, MUTED, BORDER = "#C57B13", "#EF5757", "#111C31", "#52647B", "#E5EAF2"

st.markdown("""
<style>
[data-testid="stMainBlockContainer"] {
    position: relative !important;
    z-index: 1 !important;
    padding-top: 4.5rem !important;
}

@media (max-width: 950px) {
    [data-testid="stMainBlockContainer"] {
        padding-top: 4.25rem !important;
    }
}
.st-key-sp_demand_panel, .st-key-sp_health_panel,
.st-key-sp_recommendations_panel, .st-key-sp_assistant_panel,
.st-key-sp_status_panel {
  background:#fff !important; background-color:#fff !important;
  border:1px solid #e1e8f0 !important; border-radius:15px !important;
  padding:1rem !important; box-shadow:0 3px 12px rgba(18,40,75,.045) !important;
}
.st-key-sp_demand_panel > div, .st-key-sp_health_panel > div,
.st-key-sp_recommendations_panel > div, .st-key-sp_assistant_panel > div,
.st-key-sp_status_panel > div { background:transparent !important; }
[data-testid="stHorizontalBlock"] { gap:12px !important; }
[data-testid="stDataFrame"] { border:1px solid #e1e8f0; border-radius:10px; overflow:hidden; }
[data-testid="stPlotlyChart"] { width:100%; }
.sp-home-title { color:#101b30; font-size:2rem; font-weight:900; letter-spacing:-.04em; line-height:1.15; }
.sp-home-subtitle { color:#40536d; font-size:.91rem; font-weight:550; margin-top:.22rem; }
.sp-section-title { color:#142238; font-size:1rem; font-weight:850; }
.sp-section-sub { color:#52647b; font-size:.77rem; margin-top:.14rem; }
.sp-kpi-card {
  box-sizing:border-box; width:100%; min-height:112px; height:100%;
  display:flex; align-items:center; gap:13px; padding:15px 16px;
  background:#fff !important; border:1px solid #e2e8f0; border-top:3px solid var(--c);
  border-radius:14px; box-shadow:0 4px 14px rgba(18,40,75,.045);
  margin-bottom:22px;
}
.sp-kpi-icon {
  width:44px; height:44px; border-radius:12px; display:flex; background:var(--soft);
  align-items:center; justify-content:center; flex:0 0 44px; font-size:1.25rem;
}
.sp-kpi-label { color:#64748b; font-size:.66rem; font-weight:800; letter-spacing:.06em; text-transform:uppercase; }
.sp-kpi-value { color:#111c31; font-size:1.48rem; font-weight:900; line-height:1.22; margin-top:2px; }
.sp-kpi-foot { color:#7a8aa0; font-size:.69rem; font-weight:650; margin-top:2px; }
.sp-step-card {
  position:relative; box-sizing:border-box; width:100%; height:100%;
  display:flex; align-items:center; gap:11px; padding:10px 14px; margin:14px 0 22px;
  background:#fff !important; border:1px solid #e2e8f0; border-left:3px solid var(--c);
  border-radius:12px; box-shadow:0 2px 8px rgba(18,40,75,.03);
}
.sp-step-badge {
  margin-left:auto; padding:2px 8px; border-radius:999px;
  background:var(--soft); color:var(--c); font-size:.6rem; font-weight:900;
}
.sp-step-icon {
  width:34px; height:34px; border-radius:10px; background:var(--soft);
  display:flex; align-items:center; justify-content:center; font-size:1.05rem; flex:0 0 34px;
}
.sp-step-title { color:#142238; font-size:.82rem; font-weight:850; }
/* Whole card is clickable: an invisible page link covers it (in-app navigation). */
[class*="st-key-sp_step_"] { position:relative; }
[class*="st-key-sp_step_"] .sp-step-card { transition:box-shadow .15s, transform .15s; }
[class*="st-key-sp_step_"]:hover .sp-step-card {
  transform:translateY(-1px); box-shadow:0 6px 16px rgba(18,40,75,.09); border-color:var(--c);
}
.sp-step-go { color:var(--c); font-weight:900; font-size:.9rem; margin-left:6px;
  opacity:.35; transition:opacity .15s, transform .15s; }
[class*="st-key-sp_step_"]:hover .sp-step-go { opacity:1; transform:translateX(2px); }
[class*="st-key-sp_step_"] [data-testid="stElementContainer"]:has([data-testid="stPageLink"]) {
  position:absolute !important; inset:14px 0 6px 0; z-index:5; margin:0; width:auto !important;
}
[class*="st-key-sp_step_"] [data-testid="stPageLink"],
[class*="st-key-sp_step_"] [data-testid="stPageLink"] > div,
[class*="st-key-sp_step_"] [data-testid="stPageLink"] a {
  width:100%; height:100%; max-width:none;
}
[class*="st-key-sp_step_"] [data-testid="stPageLink"] a {
  display:block; opacity:0; cursor:pointer;
}
.sp-step-sub { color:#64748b; font-size:.71rem; margin-top:1px; }
.sp-assistant-note {
  background:#f1efff; border:1px solid #ded6ff; border-radius:11px;
  color:#29345d; font-size:.77rem; line-height:1.5;
  padding:.72rem .78rem; margin:.45rem 0 .65rem;
}
.sp-wf { margin:.55rem 0 .35rem; }
.sp-wf-row { position:relative; display:flex; gap:.6rem; align-items:center; padding:6px 0; }
.sp-wf-row:not(:last-child)::after {
  content:""; position:absolute; left:13px; top:32px; height:calc(100% - 20px);
  width:2px; background:#e3eaf4;
}
.sp-wf-dot {
  width:28px; height:28px; min-width:28px; border-radius:50%; display:flex;
  align-items:center; justify-content:center; background:var(--soft); color:var(--c);
  border:2px solid var(--c); font-size:.85rem; z-index:1;
}
.sp-wf-name { color:#142238; font-size:.77rem; font-weight:800; }
.sp-wf-meta { color:#7a8aa0; font-size:.66rem; font-weight:650; margin-top:1px; }
.sp-wf-pill {
  margin-left:auto; padding:2px 8px; border-radius:999px; font-size:.6rem; font-weight:850;
  background:var(--sbg); color:var(--s); white-space:nowrap;
}
div[data-testid="stSelectbox"] div[data-baseweb="select"] > div {
  background:#fff; border:1px solid #cbd5e1; min-height:42px; border-radius:10px;
}
div[data-testid="stSelectbox"] label { color:#40536d; font-size:.72rem; font-weight:700; }

/* Recommended Actions: polished compact table */
.sp-rec-wrap {
  margin-top:12px; border:1px solid #e2e9f2; border-radius:13px;
  overflow:hidden; background:#fff;
}
.sp-rec-table { width:100%; border-collapse:separate; border-spacing:0; table-layout:auto; }
.sp-rec-table thead th {
  background:#f3f6fb; color:#4c6079; text-align:left;
  padding:11px 12px; font-size:.68rem; font-weight:850;
  letter-spacing:.045em; text-transform:uppercase;
  border-bottom:1px solid #e2e9f2; white-space:nowrap;
}
.sp-rec-table tbody td {
  padding:12px; color:#263a54; font-size:.76rem;
  border-bottom:1px solid #edf1f6; vertical-align:middle;
}
.sp-rec-table tbody tr:last-child td { border-bottom:0; }
.sp-rec-table tbody tr:hover td { background:#f8fbff; }
.sp-rec-product { color:#172941; font-weight:800; font-size:.78rem; }
.sp-rec-sku {
  color:#62758e; font-size:.68rem; font-family:ui-monospace,SFMono-Regular,Consolas,monospace;
  background:#f3f6fa; border:1px solid #e5ebf2; border-radius:6px;
  padding:3px 6px; white-space:nowrap;
}
.sp-rec-badge {
  display:inline-flex; align-items:center; gap:5px;
  border-radius:999px; padding:5px 8px; font-size:.66rem;
  font-weight:850; white-space:nowrap; border:1px solid transparent;
}
.sp-rec-badge i { width:6px; height:6px; display:inline-block; border-radius:50%; background:currentColor; }
.sp-risk-low { color:#087a52; background:#eaf7f0; border-color:#ccebd9; }
.sp-risk-medium { color:#956000; background:#fff6df; border-color:#f3dfaa; }
.sp-risk-high { color:#b33c3c; background:#fff0ef; border-color:#f2cfcc; }
.sp-risk-default { color:#64748b; background:#f1f5f9; border-color:#e2e8f0; }
.sp-action-reorder { color:#235cae; background:#edf4ff; border-color:#d6e5ff; }
.sp-action-expedite { color:#a04d15; background:#fff1e7; border-color:#f6ddc9; }
.sp-action-hold { color:#64748b; background:#f3f5f8; border-color:#e3e8ee; }
.sp-action-default { color:#52647b; background:#f3f6fa; border-color:#e2e8f0; }
.sp-decision-pending { color:#956000; background:#fff6df; border-color:#f3dfaa; }
.sp-decision-approved { color:#087a52; background:#eaf7f0; border-color:#ccebd9; }
.sp-decision-rejected { color:#b33c3c; background:#fff0ef; border-color:#f2cfcc; }
.sp-impact { color:#435a75; font-size:.73rem; font-weight:650; white-space:nowrap; }
.sp-rec-empty { padding:17px; background:#f8fafc; color:#64748b; border:1px dashed #cbd5e1; border-radius:11px; font-size:.76rem; }
.sp-rec-legend { display:flex; align-items:center; flex-wrap:wrap; gap:7px; margin-top:11px; }
.sp-rec-legend-label { color:#718096; font-size:.66rem; margin-right:2px; }
.sp-rec-footer { color:#718096; font-size:.68rem; margin-top:8px; }
@media(max-width:950px) {
  .sp-home-title { font-size:1.55rem; }
  [data-testid="stMainBlockContainer"] { padding:.75rem !important; }
  .sp-kpi-card { min-height:100px; padding:12px; }
  .sp-rec-table thead th, .sp-rec-table tbody td { padding:9px 8px; }
  .sp-rec-table tbody td { font-size:.70rem; }
}
</style>
""", unsafe_allow_html=True)


def _money(value: float) -> str:
    if value >= 1_000_000:
        return f"${value / 1_000_000:.2f}M"
    if value >= 1_000:
        return f"${value / 1_000:.1f}K"
    return f"${value:,.2f}"


def _percent(value: float | None) -> str:
    return "—" if value is None or pd.isna(value) else f"{value:.1%}"


def _kpi(label: str, value: str, foot: str, symbol: str, fg: str, bg: str) -> None:
    st.markdown(
        f'<div class="sp-kpi-card" style="--c:{fg};--soft:{bg}">'
        f'<div class="sp-kpi-icon">{symbol}</div><div>'
        f'<div class="sp-kpi-label">{label}</div>'
        f'<div class="sp-kpi-value">{value}</div>'
        f'<div class="sp-kpi-foot">{foot}</div></div></div>',
        unsafe_allow_html=True,
    )


def _demand_figure(run_map: dict, days: int) -> go.Figure | None:
    # One aggregated call for the last `days` of history (ending at the forecast origin,
    # not today's date) instead of downloading every item's full history.
    actual_by_date: dict[pd.Timestamp, float] = {}
    forecast_by_date: dict[pd.Timestamp, float] = {}
    try:
        totals = get_daily_sales_total(tuple(sorted(run_map)), days)
        actual_by_date = {pd.Timestamp(d): float(u) for d, u in zip(
            totals["date"], totals["units"], strict=True)}
    except ApiError:
        pass
    # Only plot forecasts that start right after the shown history. Runs stored before a
    # data reload (e.g. a changed date_shift_weeks) keep their old dates and would
    # otherwise stretch the x-axis across years.
    last_actual = max(actual_by_date) if actual_by_date else None
    for run in run_map.values():
        for point in run.forecast.forecast:
            day = pd.Timestamp(point.date).normalize()
            if last_actual is not None and not (
                    last_actual < day <= last_actual + pd.Timedelta(days=60)):
                continue
            forecast_by_date[day] = forecast_by_date.get(day, 0.0) + float(point.yhat)
    if not actual_by_date and not forecast_by_date:
        return None
    dates = sorted(set(actual_by_date) | set(forecast_by_date))
    fig = go.Figure()
    if actual_by_date:
        fig.add_trace(go.Scatter(
            x=dates, y=[actual_by_date.get(day) for day in dates],
            name="Actual Demand", mode="lines+markers", connectgaps=False,
            line={"color": PURPLE, "width": 2.5}, marker={"size": 5},
        ))
    if forecast_by_date:
        fig.add_trace(go.Scatter(
            x=dates, y=[forecast_by_date.get(day) for day in dates],
            name="Forecast Demand", mode="lines+markers", connectgaps=False,
            line={"color": BLUE, "width": 3}, marker={"size": 6},
            fill="tozeroy", fillcolor="rgba(40,116,240,.08)",
        ))
    fig.update_layout(
        height=285, margin={"l": 8, "r": 8, "t": 12, "b": 8},
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font={"family": "Inter, Arial", "size": 11, "color": MUTED},
        legend={"orientation": "h", "y": -.24}, hovermode="x unified",
        yaxis_title="Units",
    )
    fig.update_xaxes(showgrid=False, linecolor=BORDER, tickformat="%d %b")
    fig.update_yaxes(gridcolor="#EDF1F6", zeroline=False)
    return fig


def _health_figure(recommendations: list[dict]) -> go.Figure | None:
    counts = {"Healthy": 0, "Watch": 0, "At Risk": 0}
    for row in recommendations:
        level = str(row.get("risk_level", "")).upper()
        if level == "HIGH":
            counts["At Risk"] += 1
        elif level == "MEDIUM":
            counts["Watch"] += 1
        else:
            counts["Healthy"] += 1
    if not recommendations:
        return None
    total = sum(counts.values())
    fig = go.Figure(go.Pie(
        labels=list(counts), values=list(counts.values()), hole=.7, sort=False,
        marker={"colors": [GREEN, AMBER, RED], "line": {"color": "#fff", "width": 3}},
        textinfo="none",
    ))
    fig.update_layout(
        height=270, showlegend=True,
        legend={"orientation": "v", "x": 1.0, "y": .5,
                "font": {"size": 11, "color": INK}},
        margin={"l": 0, "r": 40, "t": 8, "b": 8},
        paper_bgcolor="rgba(0,0,0,0)",
        annotations=[{
            "text": f"{total:,}<br><span style='font-size:11px'>Products</span>",
            "x": .39, "y": .5, "showarrow": False,
            "font": {"size": 22, "color": INK},
        }],
    )
    return fig


def _status_panel(run_map: dict) -> None:
    selected = st.session_state.get("selected_item")
    latest = run_map.get(selected) if selected else None
    if latest is None and run_map:
        latest = max(run_map.values(), key=lambda item: item.created_at)
    if latest is None:
        st.info("No workflow has run yet. Use Run item or Run all in the sidebar.")
        return
    by_node = {str(entry.node).lower(): entry for entry in latest.trace}
    rows = ""
    for label, key, icon, color, soft in [
        ("Demand Forecasting", "forecast", "📈", "#2874f0", "#eaf1ff"),
        ("Risk Analysis", "risk", "🛡️", "#8b5cf6", "#f2edff"),
        ("Inventory Planning", "inventory", "📦", "#0b9b78", "#e6f7f2"),
        ("Recommendations Ready", "critic", "🧐", "#d97706", "#fff4e5"),
    ]:
        entry = by_node.get(key)
        if entry is not None and entry.status == "success":
            pill, s, sbg = "Completed", "#0b8a55", "#e6f7f0"
        elif entry is not None:
            pill, s, sbg = "Failed", "#c2343e", "#fdecec"
        else:
            pill, s, sbg = "Not recorded", "#946200", "#fff4e5"
        meta = f"{entry.duration_ms / 1000:.2f} s" if entry is not None else "—"
        rows += (
            f'<div class="sp-wf-row" style="--c:{color};--soft:{soft};--s:{s};--sbg:{sbg}">'
            f'<div class="sp-wf-dot">{icon}</div><div><div class="sp-wf-name">{label}</div>'
            f'<div class="sp-wf-meta">{meta}</div></div>'
            f'<span class="sp-wf-pill">{pill}</span></div>'
        )
    st.markdown(f'<div class="sp-wf">{rows}</div>', unsafe_allow_html=True)
    st.caption(f"Latest run · {fmt_ist(latest.created_at, '%d %b %Y, %I:%M %p')}")


def _badge(text: str, css_class: str) -> str:
    safe = html.escape(text)
    return f'<span class="sp-rec-badge {css_class}"><i></i>{safe}</span>'


def _recommended_actions_table(recommendations: list[dict]) -> None:
    """Render a compact HTML table with semantic risk, action and decision badges."""
    if not recommendations:
        st.markdown(
            '<div class="sp-rec-empty">No recommendations yet. Use Run item or Run all in the sidebar.</div>',
            unsafe_allow_html=True,
        )
        return

    rows_html = []
    for row in recommendations:
        item_id = str(row["item_id"])
        product = get_product(item_id)
        product_name = str(row.get("product_name") or product.name)
        action_raw = str(row.get("action", "—")).replace("_", " ").strip()
        action = action_raw.title()
        quantity = int(row.get("quantity") or 0)
        risk_raw = str(row.get("risk_level", "—")).strip().upper()
        decision_raw = str(row.get("decision") or "PENDING").replace("_", " ").strip().upper()

        stockout = row.get("stockout_probability")
        cover = row.get("days_of_cover")
        if stockout is not None:
            impact = f"{float(stockout):.0%} stockout probability"
        elif cover is not None:
            impact = f"{float(cover):.1f} days cover"
        else:
            impact = _money(float(row.get("order_value") or 0))

        risk_class = {
            "LOW": "sp-risk-low",
            "MEDIUM": "sp-risk-medium",
            "HIGH": "sp-risk-high",
        }.get(risk_raw, "sp-risk-default")
        action_key = action_raw.lower().replace(" ", "_")
        action_class = {
            "reorder": "sp-action-reorder",
            "expedite": "sp-action-expedite",
            "hold": "sp-action-hold",
        }.get(action_key, "sp-action-default")
        decision_class = {
            "PENDING": "sp-decision-pending",
            "APPROVED": "sp-decision-approved",
            "REJECTED": "sp-decision-rejected",
        }.get(decision_raw, "sp-risk-default")

        rows_html.append(
            "<tr>"
            f'<td><div class="sp-rec-product">{html.escape(product_name)}</div></td>'
            f'<td><span class="sp-rec-sku">{html.escape(item_id)}</span></td>'
            f'<td>{_badge(risk_raw.title(), risk_class)}</td>'
            f'<td>{_badge(f"{action} · {quantity:,} units", action_class)}</td>'
            f'<td><span class="sp-impact">{html.escape(impact)}</span></td>'
            f'<td>{_badge(decision_raw.title(), decision_class)}</td>'
            "</tr>"
        )

    st.markdown(
        '<div class="sp-rec-wrap"><table class="sp-rec-table">'
        "<thead><tr>"
        "<th>Product</th><th>SKU</th><th>Risk</th>"
        "<th>Recommended action</th><th>Expected impact</th><th>Decision</th>"
        "</tr></thead><tbody>"
        + "".join(rows_html)
        + "</tbody></table></div>",
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div class="sp-rec-legend">'
        '<span class="sp-rec-legend-label">Risk:</span>'
        + _badge("Low", "sp-risk-low")
        + _badge("Medium", "sp-risk-medium")
        + _badge("High", "sp-risk-high")
        + '<span class="sp-rec-legend-label" style="margin-left:8px">Decision:</span>'
        + _badge("Pending", "sp-decision-pending")
        + _badge("Approved", "sp-decision-approved")
        + _badge("Rejected", "sp-decision-rejected")
        + "</div>",
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="sp-rec-footer">Recommendations are AI-generated; planner approval is required before execution.</div>',
        unsafe_allow_html=True,
    )


now = now_ist()
greeting = "Good morning" if now.hour < 12 else "Good afternoon" if now.hour < 17 else "Good evening"
head_col, filter_col = st.columns([4, 1.15], vertical_alignment="center")
with head_col:
    st.markdown(
        f'<div class="sp-home-title">{greeting}! 👋</div>'
        '<div class="sp-home-subtitle">Plan inventory smarter, reduce stockouts, and optimize replenishment with AI.</div>',
        unsafe_allow_html=True,
    )
with filter_col:
    selected_period = st.selectbox(
        "Demand history range", ["Last 7 Days", "Last 30 Days", "Last 90 Days"],
        index=1, key="home_demand_period", label_visibility="collapsed",
    )
period_days = {"Last 7 Days": 7, "Last 30 Days": 30, "Last 90 Days": 90}[selected_period]

steps = [
    ("Orchestrate", "Run end-to-end inventory workflow", "#EAF1FF", "#286FF0", "🎛️",
     "views/orchestrate.py"),
    ("Insights", "Track performance and take action", "#FFF2E7", "#C26A0A", "📊",
     "views/metrics.py"),
    ("AI Settings", "Review model and agent configuration", "#E6F7EF", "#0B8A55", "⚙️",
     "views/settings.py"),
]
step_columns = st.columns(3, gap="medium")
for number, (col, (title, subtitle, bg, fg, symbol, page)) in enumerate(
        zip(step_columns, steps, strict=True), 1):
    with col, st.container(key=f"sp_step_{number}"):
        st.markdown(
            f'<div class="sp-step-card" style="--c:{fg};--soft:{bg}">'
            f'<div class="sp-step-icon">{symbol}</div><div>'
            f'<div class="sp-step-title">{title}</div>'
            f'<div class="sp-step-sub">{subtitle}</div></div>'
            f'<span class="sp-step-badge">0{number}</span>'
            f'<span class="sp-step-go">→</span></div>',
            unsafe_allow_html=True,
        )
        st.page_link(page, label=f"Open {title}")

try:
    recommendations = api().recommendations()
    run_map = results()
except ApiError as exc:
    st.error(f"Unable to load dashboard data: {exc.detail}")
    st.stop()

run_values = list(run_map.values())
products_monitored = len(recommendations)
alerts = sum(str(row.get("risk_level", "")).upper() == "HIGH" for row in recommendations)
order_value = sum(float(row.get("order_value") or 0) for row in recommendations)

# Calculate portfolio accuracy from actual holdout observations.
accuracy = None
portfolio_wape = None

try:
    holdout = api().holdout()
    selected_metrics = (
        holdout.get("by_model", {}).get("agent_selected", {})
    )

    portfolio_wape = selected_metrics.get("wape")

    if portfolio_wape is not None:
        accuracy = max(0.0, 1.0 - float(portfolio_wape))

except (ApiError, TypeError, ValueError, KeyError):
    accuracy = None
    portfolio_wape = None


kpi_columns = st.columns(4, gap="medium")
kpi_items = [
    ("Products Monitored", f"{products_monitored:,}", f"{len(run_values)} latest agent runs", "📦", BLUE, "#EAF1FF"),
    ("Replenishment Alerts", f"{alerts:,}", "High-risk products", "🚨", RED, "#FFECEF"),
    ("Forecast Accuracy", _percent(accuracy), "1 − portfolio WAPE · holdout", "🎯", PURPLE, "#F4EDFF"),
    ("Proposed Order Value", _money(order_value), "Sum over latest recommendations · simulated", "💵", "#C26A0A", "#FFF3E4"),
]
for col, item in zip(kpi_columns, kpi_items, strict=False):
    with col:
        _kpi(*item)

main_col, rail_col = st.columns([3.15, 1], gap="small")
with main_col:
    demand_col, health_col = st.columns([1.5, 1], gap="small")
    with demand_col, st.container(key="sp_demand_panel"):
        st.markdown('<div class="sp-section-title">Demand Outlook</div>', unsafe_allow_html=True)
        st.markdown(
            f'<div class="sp-section-sub">Actual demand: {selected_period.lower()} · available forecast horizon</div>',
            unsafe_allow_html=True,
        )
        demand_fig = _demand_figure(run_map, period_days)
        if demand_fig is not None:
            st.plotly_chart(demand_fig, use_container_width=True, config={"displayModeBar": False})
        else:
            st.info("No demand history or forecast is available yet. Run the workflow to populate this chart.")
    with health_col, st.container(key="sp_health_panel"):
        st.markdown('<div class="sp-section-title">Inventory Health</div>', unsafe_allow_html=True)
        st.markdown('<div class="sp-section-sub">Risk distribution across monitored products</div>', unsafe_allow_html=True)
        health_fig = _health_figure(recommendations)
        if health_fig is not None:
            st.plotly_chart(health_fig, use_container_width=True, config={"displayModeBar": False})
        else:
            st.info("Risk distribution will appear when recommendations are available.")

    with st.container(key="sp_recommendations_panel"):
        st.markdown('<div class="sp-section-title">Recommended Actions</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="sp-section-sub">AI-suggested replenishment actions · planner approval required</div>',
            unsafe_allow_html=True,
        )
        _recommended_actions_table(recommendations)
        if recommendations:
            st.page_link("views/critic.py", label="Review all recommendations", icon=":material/arrow_forward:")

with rail_col:
    with st.container(key="sp_assistant_panel"):
        st.markdown('<div class="sp-section-title">✦ Planner Copilot</div>',
                    unsafe_allow_html=True)
        render_copilot(selected_item(), key="home_copilot", compact=True)
        st.page_link("views/analysis.py", label="Open item analysis",
                     icon=":material/trending_up:")

    with st.container(key="sp_status_panel"):
        st.markdown('<div class="sp-section-title">Workflow Status</div>', unsafe_allow_html=True)
        st.markdown('<div class="sp-section-sub">Latest agent execution</div>', unsafe_allow_html=True)
        _status_panel(run_map)
        st.page_link("views/trace.py", label="View execution trace", icon=":material/account_tree:")

st.caption(
    "StockPilot AI · The date selector filters historical demand in Demand Outlook. "
    "Forecast points show the available forecast horizon. Inventory inputs and unit costs are simulated."
)
