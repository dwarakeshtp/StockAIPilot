"""Home dashboard matching the supplied StockPilot reference design.

All displayed metrics and chart points are sourced from existing API results.
The AI Assistant panel is a navigation shortcut panel; this backend does not
expose a conversational endpoint.
"""
from __future__ import annotations

from datetime import datetime
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from dashboard.components.api_client import ApiError
from dashboard.components.state import api, get_history, get_product, results

BLUE = "#2874F0"
PURPLE = "#9559E8"
GREEN = "#18A96B"
AMBER = "#F2A51A"
RED = "#EF5757"
INK = "#111C31"
MUTED = "#64748B"
BORDER = "#E5EAF2"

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
        f'<div class="sp-card"><div class="sp-kpi">'
        f'<div class="sp-kpi-icon" style="color:{fg};background:{bg}">{symbol}</div>'
        f'<div><div class="sp-kpi-label">{label}</div>'
        f'<div class="sp-kpi-value">{value}</div><div class="sp-kpi-foot">{foot}</div>'
        f'</div></div></div>',
        unsafe_allow_html=True,
    )

def _chart_layout(fig: go.Figure, height: int = 250) -> go.Figure:
    fig.update_layout(
        height=height, margin={"l": 8, "r": 8, "t": 8, "b": 8},
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font={"family": "Inter, Arial", "size": 10, "color": MUTED},
        legend={"orientation": "h", "y": -0.23}, hovermode="x unified",
    )
    fig.update_xaxes(showgrid=False, linecolor=BORDER)
    fig.update_yaxes(gridcolor="#EDF1F6", zeroline=False)
    return fig

def _demand_figure(run_map: dict) -> go.Figure | None:
    """Aggregate recent actuals and next-horizon forecasts by weekday."""
    actual = {day: 0.0 for day in range(7)}
    forecast = {day: 0.0 for day in range(7)}
    has_actual = False
    has_forecast = False

    for item_id, run in run_map.items():
        try:
            history = get_history(item_id)
            if not history.empty and {"date", "units"}.issubset(history.columns):
                recent = history.tail(7)
                for row in recent.itertuples(index=False):
                    actual_units = row.units
                    if pd.notna(actual_units):
                        actual[pd.Timestamp(row.date).weekday()] += float(actual_units)
                has_actual = True
        except (ApiError, KeyError, ValueError, TypeError):
            pass

        for point in run.forecast.forecast:
            forecast[pd.Timestamp(point.date).weekday()] += float(point.yhat)
            has_forecast = True

    if not has_actual and not has_forecast:
        return None

    labels = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    fig = go.Figure()
    if has_forecast:
        fig.add_trace(go.Scatter(
            x=labels, y=[forecast[i] for i in range(7)], name="Forecast Demand",
            mode="lines+markers", line={"color": BLUE, "width": 3},
            marker={"size": 7}, fill="tozeroy", fillcolor="rgba(40,116,240,.10)",
        ))
    if has_actual:
        fig.add_trace(go.Scatter(
            x=labels, y=[actual[i] for i in range(7)], name="Recent Actual Demand",
            mode="lines+markers", line={"color": PURPLE, "width": 2, "dash": "dash"},
            marker={"size": 6},
        ))
    fig.update_layout(yaxis_title="Units")
    return _chart_layout(fig, 245)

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
    fig = go.Figure(go.Pie(
        labels=list(counts), values=list(counts.values()), hole=.68, sort=False,
        marker={"colors": [GREEN, AMBER, RED], "line": {"color": "#fff", "width": 3}},
        textinfo="none",
    ))
    total = sum(counts.values())
    fig.update_layout(
        height=230, showlegend=True, legend={"orientation": "v", "x": 1.0, "y": .5},
        margin={"l": 0, "r": 42, "t": 4, "b": 4}, paper_bgcolor="rgba(0,0,0,0)",
        annotations=[{"text": f"{total:,}<br><span style='font-size:10px'>Products</span>",
                      "x": .39, "y": .5, "showarrow": False,
                      "font": {"size": 21, "color": INK}}],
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
    steps = [
        ("Demand Forecasting", "forecast"),
        ("Risk Analysis", "risk"),
        ("Inventory Planning", "inventory"),
        ("Recommendations Ready", "critic"),
    ]
    for label, key in steps:
        complete = any(key in node for node in nodes)
        st.markdown(
            f'<div class="sp-status"><div class="sp-status-icon">'
            f'{"✓" if complete else "·"}</div><div>'
            f'<div class="sp-status-name">{label}</div>'
            f'<div class="sp-status-state" style="color:{GREEN if complete else AMBER}">'
            f'{"Completed" if complete else "Not recorded"}</div></div></div>',
            unsafe_allow_html=True,
        )
    st.caption(f"Latest run · {latest.created_at:%d %b %Y, %I:%M %p}")

# Header
now = datetime.now().astimezone()
greeting = "Good morning" if now.hour < 12 else "Good afternoon" if now.hour < 17 else "Good evening"
title_col, date_col = st.columns([4, 1])
with title_col:
    st.markdown(
        f'<div class="sp-title">{greeting}! 👋</div>'
        '<div class="sp-subtitle">Plan inventory smarter, reduce stockouts, and optimize replenishment with AI.</div>',
        unsafe_allow_html=True,
    )
with date_col:
    st.markdown(
        '<div style="background:#fff;border:1px solid #e5eaf2;border-radius:11px;'
        'padding:.58rem .7rem;text-align:center;color:#34445c;font-size:.75rem">'
        '▣ &nbsp; Last 30 Days</div>',
        unsafe_allow_html=True,
    )

# Three-stage ribbon from the supplied design.
c1, a1, c2, a2, c3 = st.columns([1, .055, 1, .055, 1])
with c1:
    st.markdown('<div class="sp-step sp-step-blue"><div class="sp-step-icon">▷</div><div><b>1. Orchestrate</b><span>Run end-to-end inventory workflow</span></div></div>', unsafe_allow_html=True)
with a1:
    st.markdown('<div style="text-align:center;color:#b8c5d7;font-size:1.7rem;padding-top:.55rem">›</div>', unsafe_allow_html=True)
with c2:
    st.markdown('<div class="sp-step sp-step-green"><div class="sp-step-icon">☷</div><div><b>2. AI Settings</b><span>Review model and agent configuration</span></div></div>', unsafe_allow_html=True)
with a2:
    st.markdown('<div style="text-align:center;color:#b8c5d7;font-size:1.7rem;padding-top:.55rem">›</div>', unsafe_allow_html=True)
with c3:
    st.markdown('<div class="sp-step sp-step-amber"><div class="sp-step-icon">▥</div><div><b>3. Monitor &amp; Insights</b><span>Track performance and take action</span></div></div>', unsafe_allow_html=True)

try:
    recommendations = api().recommendations()
    run_map = results()
except ApiError as exc:
    st.error(f"Unable to load dashboard data: {exc.detail}")
    st.stop()

run_values = list(run_map.values())
products_monitored = len(recommendations)
alerts = sum(str(row.get("risk_level", "")).upper() == "HIGH" for row in recommendations)
pending = sum(str(row.get("decision", "")).upper() == "PENDING" for row in recommendations)
order_value = sum(float(row.get("order_value") or 0) for row in recommendations)
wapes = [float(row["wape"]) for row in recommendations if row.get("wape") is not None]
accuracy = 1 - (sum(wapes) / len(wapes)) if wapes else None

# Main content + right rail.
main, rail = st.columns([3.25, 1.05], gap="medium")
with main:
    kpis = st.columns(4, gap="small")
    with kpis[0]:
        _kpi("Products Monitored", f"{products_monitored:,}", f"{len(run_values)} latest agent runs", "⬡", BLUE, "#EAF1FF")
    with kpis[1]:
        _kpi("Replenishment Alerts", f"{alerts:,}", "High-risk products", "△", RED, "#FFECEF")
    with kpis[2]:
        _kpi("Forecast Accuracy", _percent(accuracy), "1 − mean selected-model WAPE", "◎", PURPLE, "#F4EDFF")
    with kpis[3]:
        _kpi("Inventory Value", _money(order_value), "Proposed order value · simulated", "▤", "#D18410", "#FFF3E4")

    chart_col, health_col = st.columns([1.65, 1], gap="small")
    with chart_col:
        st.markdown('<div class="sp-card"><div class="sp-card-title">Demand Outlook</div><div class="sp-card-sub">Recent actual demand vs. forecast by weekday</div>', unsafe_allow_html=True)
        demand = _demand_figure(run_map)
        if demand is not None:
            st.plotly_chart(demand, use_container_width=True, config={"displayModeBar": False})
        else:
            st.info("Run the workflow to populate demand outlook.")
        st.markdown("</div>", unsafe_allow_html=True)
    with health_col:
        st.markdown('<div class="sp-card"><div class="sp-card-title">Inventory Health</div><div class="sp-card-sub">Risk distribution across monitored products</div>', unsafe_allow_html=True)
        health = _health_figure(recommendations)
        if health is not None:
            st.plotly_chart(health, use_container_width=True, config={"displayModeBar": False})
        else:
            st.info("Risk distribution appears after the first run.")
        st.markdown("</div>", unsafe_allow_html=True)

    st.markdown('<div style="height:.3rem"></div><div class="sp-card"><div class="sp-card-title">◎ &nbsp; Recommended Actions</div><div class="sp-card-sub">AI-suggested actions to keep inventory optimized · planner approval required</div>', unsafe_allow_html=True)
    if recommendations:
        table_rows = []
        for row in recommendations:
            item_id = row["item_id"]
            action = str(row["action"]).replace("_", " ")
            qty = int(row.get("quantity") or 0)
            stockout = row.get("stockout_probability")
            cover = row.get("days_of_cover")
            impact = f"{float(stockout):.0%} stockout probability" if stockout is not None else (
                f"{float(cover):.1f} days cover" if cover is not None else _money(float(row.get("order_value") or 0))
            )
            table_rows.append({
                "Product": row.get("product_name") or get_product(item_id).name,
                "SKU": item_id,
                "Issue": str(row.get("risk_level", "—")).title(),
                "Recommended Action": f"{action} · {qty:,} units",
                "Expected Impact": impact,
                "Decision": str(row.get("decision") or "PENDING").replace("_", " ").title(),
            })
        frame = pd.DataFrame(table_rows)
        st.dataframe(
            frame, hide_index=True, use_container_width=True,
            column_config={
                "Product": st.column_config.TextColumn(width="medium"),
                "SKU": st.column_config.TextColumn(width="small"),
                "Issue": st.column_config.TextColumn(width="small"),
                "Recommended Action": st.column_config.TextColumn(width="medium"),
                "Expected Impact": st.column_config.TextColumn(width="medium"),
                "Decision": st.column_config.TextColumn(width="small"),
            },
        )
        st.page_link("views/critic.py", label="View all recommendations & review decisions", icon=":material/arrow_forward:")
    else:
        st.info("No recommendations yet. Use Run item or Run all in the sidebar.")
    st.markdown("</div>", unsafe_allow_html=True)

with rail:
    st.markdown('<div class="sp-card"><div class="sp-card-title">✦ &nbsp; AI Assistant</div><div class="sp-assistant-note">Explore demand, inventory, and replenishment insights through the live agent analysis pages.</div>', unsafe_allow_html=True)
    st.page_link("views/inventory.py", label="Which products need replenishment?", icon=":material/search:")
    st.page_link("views/forecast.py", label="How is demand trending?", icon=":material/trending_up:")
    st.page_link("views/risk.py", label="Show inventory risks", icon=":material/assignment_late:")
    st.markdown('<div class="sp-card-sub">Quick links open real analysis results. Conversational chat is not exposed by the current API.</div></div>', unsafe_allow_html=True)

    st.markdown('<div style="height:.45rem"></div><div class="sp-card"><div class="sp-card-title">◉ &nbsp; Workflow Status</div><div class="sp-card-sub">Latest agent execution</div>', unsafe_allow_html=True)
    _status_panel(run_map)
    st.page_link("views/trace.py", label="View execution trace", icon=":material/account_tree:")
    st.markdown("</div>", unsafe_allow_html=True)

st.caption("StockPilot AI · Forecast accuracy is 1 − mean selected-model WAPE. Inventory inputs and unit costs are simulated for this capstone proof of concept.")
