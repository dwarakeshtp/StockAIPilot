"""StockPilot Home dashboard with an accessible, colour-coded Recommended Actions table."""
from __future__ import annotations

from datetime import datetime, timedelta
import html
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from dashboard.components.api_client import ApiError
from dashboard.components.state import api, get_history, get_product, results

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
  display:flex; align-items:center; gap:13px; padding:17px 16px;
  background:#fff !important; border:1px solid #e1e8f0; border-radius:15px;
  box-shadow:0 3px 12px rgba(18,40,75,.045);
}
.sp-kpi-icon {
  width:44px; height:44px; border-radius:12px; display:flex;
  align-items:center; justify-content:center; flex:0 0 44px;
  font-size:1.25rem; font-weight:850;
}
.sp-kpi-label { color:#465a74; font-size:.75rem; font-weight:750; }
.sp-kpi-value { color:#111c31; font-size:1.48rem; font-weight:900; line-height:1.22; margin-top:2px; }
.sp-kpi-foot { color:#087a4b; font-size:.70rem; font-weight:650; margin-top:3px; }
.sp-step-card {
  box-sizing:border-box; width:100%; min-height:104px; height:100%;
  padding:10px; background:#fff !important; border:1px solid #e1e8f0;
  border-radius:15px; box-shadow:0 3px 12px rgba(18,40,75,.035);
}
.sp-step-inner {
  display:flex; align-items:center; gap:13px; min-height:82px;
  padding:12px 14px; border-radius:12px;
}
.sp-step-icon {
  width:44px; height:44px; border-radius:12px; background:#fff;
  display:flex; align-items:center; justify-content:center;
  font-size:1.25rem; font-weight:850; flex:0 0 44px;
}
.sp-step-title { color:#142238; font-size:.88rem; font-weight:850; }
.sp-step-sub { color:#40536d; font-size:.74rem; margin-top:4px; }
.sp-assistant-note {
  background:#f1efff; border:1px solid #ded6ff; border-radius:11px;
  color:#29345d; font-size:.77rem; line-height:1.5;
  padding:.72rem .78rem; margin:.45rem 0 .65rem;
}
.sp-status-row { display:flex; gap:.55rem; align-items:flex-start; margin:.7rem 0; }
.sp-status-check {
  width:22px; height:22px; border-radius:50%; background:#d9f5e7;
  color:#087a4b; display:flex; align-items:center; justify-content:center;
  font-weight:900; flex-shrink:0;
}
.sp-status-name { color:#142238; font-size:.77rem; font-weight:750; }
.sp-status-state { color:#087a4b; font-size:.70rem; font-weight:650; }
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
        f'<div class="sp-kpi-card"><div class="sp-kpi-icon" '
        f'style="color:{fg};background:{bg}">{symbol}</div><div>'
        f'<div class="sp-kpi-label">{label}</div>'
        f'<div class="sp-kpi-value">{value}</div>'
        f'<div class="sp-kpi-foot">{foot}</div></div></div>',
        unsafe_allow_html=True,
    )


def _demand_figure(run_map: dict, days: int) -> go.Figure | None:
    actual_by_date: dict[pd.Timestamp, float] = {}
    forecast_by_date: dict[pd.Timestamp, float] = {}
    cutoff = pd.Timestamp(datetime.now().date() - timedelta(days=days - 1))
    for item_id, run in run_map.items():
        try:
            history = get_history(item_id)
            if not history.empty and {"date", "units"}.issubset(history.columns):
                history = history.copy()
                history["date"] = pd.to_datetime(history["date"]).dt.normalize()
                history = history[history["date"] >= cutoff]
                for row in history.itertuples(index=False):
                    if pd.notna(row.units):
                        day = pd.Timestamp(row.date)
                        actual_by_date[day] = actual_by_date.get(day, 0.0) + float(row.units)
        except (ApiError, KeyError, ValueError, TypeError):
            pass
        for point in run.forecast.forecast:
            day = pd.Timestamp(point.date).normalize()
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
    nodes = {str(entry.node).lower() for entry in latest.trace}
    for label, key in [
        ("Demand Forecasting", "forecast"),
        ("Risk Analysis", "risk"),
        ("Inventory Planning", "inventory"),
        ("Recommendations Ready", "critic"),
    ]:
        complete = any(key in node for node in nodes)
        state = "Completed" if complete else "Not recorded"
        color = "#087a4b" if complete else "#946200"
        st.markdown(
            f'<div class="sp-status-row"><div class="sp-status-check">'
            f'{"✓" if complete else "·"}</div><div>'
            f'<div class="sp-status-name">{label}</div>'
            f'<div class="sp-status-state" style="color:{color}">{state}</div>'
            f'</div></div>', unsafe_allow_html=True,
        )
    st.caption(f"Latest run · {latest.created_at:%d %b %Y, %I:%M %p}")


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


now = datetime.now().astimezone()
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
    ("1. Orchestrate", "Run end-to-end inventory workflow", "#EAF1FF", "#286FF0", "▶"),
    ("2. AI Settings", "Review model and agent configuration", "#E6F7EF", "#159B62", "✣"),
    ("3. Monitor & Insights", "Track performance and take action", "#FFF2E7", "#A45E08", "▥"),
]
step_columns = st.columns(3, gap="small")
for col, (title, subtitle, bg, fg, symbol) in zip(step_columns, steps):
    with col:
        st.markdown(
            f'<div class="sp-step-card"><div class="sp-step-inner" style="background:{bg}">'
            f'<div class="sp-step-icon" style="color:{fg}">{symbol}</div><div>'
            f'<div class="sp-step-title">{title}</div>'
            f'<div class="sp-step-sub">{subtitle}</div></div></div></div>',
            unsafe_allow_html=True,
        )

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


kpi_columns = st.columns(4, gap="small")
kpi_items = [
    ("Products Monitored", f"{products_monitored:,}", f"{len(run_values)} latest agent runs", "⬡", BLUE, "#EAF1FF"),
    ("Replenishment Alerts", f"{alerts:,}", "High-risk products", "△", RED, "#FFECEF"),
    ("Forecast Accuracy", _percent(accuracy),"1 − portfolio WAPE · holdout", "◎", PURPLE, "#F4EDFF"),
    ("Inventory Value", _money(order_value), "Proposed order value · simulated", "▤", "#A45E08", "#FFF3E4"),
]
for col, item in zip(kpi_columns, kpi_items):
    with col:
        _kpi(*item)

main_col, rail_col = st.columns([3.15, 1], gap="small")
with main_col:
    demand_col, health_col = st.columns([1.5, 1], gap="small")
    with demand_col:
        with st.container(key="sp_demand_panel"):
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
    with health_col:
        with st.container(key="sp_health_panel"):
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
        st.markdown('<div class="sp-section-title">✦ AI Assistant</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="sp-assistant-note">Explore demand, inventory, and replenishment insights through the live analysis pages.</div>',
            unsafe_allow_html=True,
        )
        st.page_link("views/inventory.py", label="Products needing replenishment", icon=":material/search:")
        st.page_link("views/forecast.py", label="Demand forecast", icon=":material/trending_up:")
        st.page_link("views/risk.py", label="Inventory risks", icon=":material/assignment_late:")

    with st.container(key="sp_status_panel"):
        st.markdown('<div class="sp-section-title">Workflow Status</div>', unsafe_allow_html=True)
        st.markdown('<div class="sp-section-sub">Latest agent execution</div>', unsafe_allow_html=True)
        _status_panel(run_map)
        st.page_link("views/trace.py", label="View execution trace", icon=":material/account_tree:")

st.caption(
    "StockPilot AI · The date selector filters historical demand in Demand Outlook. "
    "Forecast points show the available forecast horizon. Inventory inputs and unit costs are simulated."
)
