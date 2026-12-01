"""Plotly figure builders (pure functions - easy to unit test)."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go

from dashboard.components.formatting import PLOT_COLORS, model_label
from src.agents.schemas import AgentTraceEntry, PipelineResult

_LAYOUT = {"margin": {"l": 10, "r": 10, "t": 40, "b": 10}, "hovermode": "x unified",
           "legend": {"orientation": "h", "y": -0.15}}


def _stockout_spans(history: pd.DataFrame) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    if "is_suspected_stockout" not in history:
        return []
    spans, start = [], None
    for d, flag in zip(history["date"], history["is_suspected_stockout"], strict=True):
        if flag and start is None:
            start = d
        elif not flag and start is not None:
            spans.append((start, d))
            start = None
    if start is not None:
        spans.append((start, history["date"].iloc[-1]))
    return spans


def forecast_figure(
    history: pd.DataFrame,
    result: PipelineResult,
    history_days: int = 120,
    show_models: tuple[str, ...] = ("arima", "prophet"),
    actuals: pd.DataFrame | None = None,
) -> go.Figure:
    """History, selected forecast with interval band and other model forecasts."""
    hist = history.tail(history_days)
    fig = go.Figure()
    for start, end in _stockout_spans(hist):
        fig.add_vrect(x0=start, x1=end, fillcolor=PLOT_COLORS["stockout"], line_width=0,
                      annotation_text="suspected stockout", annotation_position="top left",
                      annotation_font_size=9)
    fig.add_trace(go.Scatter(x=hist["date"], y=hist["units"], name="Actual sales",
                             line={"color": PLOT_COLORS["actual"], "width": 1.5}))
    events = hist[hist["event_name"] != ""]
    if not events.empty:
        fig.add_trace(go.Scatter(x=events["date"], y=events["units"], mode="markers",
                                 name="Event day", text=events["event_name"],
                                 marker={"symbol": "star", "size": 9, "color": "#2CA02C"}))
    fc = pd.DataFrame([p.model_dump() for p in result.forecast.forecast])
    fig.add_trace(go.Scatter(
        x=list(fc["date"]) + list(fc["date"])[::-1],
        y=list(fc["upper"]) + list(fc["lower"])[::-1],
        fill="toself", fillcolor=PLOT_COLORS["band"], line={"width": 0},
        name="80% interval", hoverinfo="skip"))
    selected = result.forecast.model_used
    fig.add_trace(go.Scatter(x=fc["date"], y=fc["yhat"], name=f"Forecast ({model_label(selected)})",
                             mode="lines+markers",
                             line={"color": PLOT_COLORS.get(selected, "#0071CE"), "width": 3}))
    for model in show_models:
        if model == selected or model not in result.forecast.model_forecasts:
            continue
        mf = pd.DataFrame([p.model_dump() for p in result.forecast.model_forecasts[model]])
        fig.add_trace(go.Scatter(x=mf["date"], y=mf["yhat"], name=model_label(model),
                                 line={"color": PLOT_COLORS.get(model), "dash": "dot"}))
    if actuals is not None and not actuals.empty:
        window = actuals[actuals["date"] <= pd.Timestamp(fc["date"].max())]
        fig.add_trace(go.Scatter(x=window["date"], y=window["units"], mode="markers",
                                 name="Actual (hold-out)",
                                 marker={"color": "black", "symbol": "x", "size": 8}))
    fig.update_layout(title="Daily demand: history and 7-day forecast", yaxis_title="Units",
                      **_LAYOUT)
    return fig


def backtest_figure(result: PipelineResult) -> go.Figure:
    """Backtest actual vs predicted for the selected model across folds."""
    bt = pd.DataFrame([p.model_dump() for p in result.forecast.backtest])
    fig = go.Figure()
    if bt.empty:
        return fig
    fig.add_trace(go.Scatter(
        x=list(bt["date"]) + list(bt["date"])[::-1],
        y=list(bt["upper"]) + list(bt["lower"])[::-1], fill="toself",
        fillcolor=PLOT_COLORS["band"], line={"width": 0}, name="80% interval",
        hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=bt["date"], y=bt["actual"], name="Actual", mode="lines+markers",
                             line={"color": PLOT_COLORS["actual"]}))
    fig.add_trace(go.Scatter(x=bt["date"], y=bt["yhat"], name="Predicted",
                             line={"color": PLOT_COLORS.get(result.forecast.model_used,
                                                            "#0071CE")}))
    fig.update_layout(title=f"Rolling-origin backtest ({model_label(result.forecast.model_used)})",
                      **_LAYOUT)
    return fig


def anomaly_figure(history: pd.DataFrame, result: PipelineResult, days: int = 120) -> go.Figure:
    """Recent history with detected anomalies highlighted."""
    hist = history.tail(days)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=hist["date"], y=hist["units"], name="Actual sales",
                             line={"color": PLOT_COLORS["actual"]}))
    rolling = hist["units"].rolling(28, min_periods=7).mean()
    fig.add_trace(go.Scatter(x=hist["date"], y=rolling, name="28-day mean",
                             line={"color": "#0071CE", "dash": "dash"}))
    if result.risk.anomalies:
        an = pd.DataFrame([a.model_dump() for a in result.risk.anomalies])
        fig.add_trace(go.Scatter(
            x=an["date"], y=an["units"], mode="markers", name="Anomaly",
            marker={"color": PLOT_COLORS["anomaly"], "size": 11, "symbol": "circle-open",
                    "line": {"width": 2}},
            text=[f"{k} ({m}, z={s})" for k, m, s in zip(an["kind"], an["method"], an["score"],
                                                          strict=True)]))
    fig.update_layout(title="Demand anomalies (last 120 days)", **_LAYOUT)
    return fig


def confidence_gauge(score: float) -> go.Figure:
    """Gauge of the 0-100 confidence score: coloured bar, soft risk bands, band label."""
    bands = [(0, 45, "Low", "#dc454f", "#fdecee"),
             (45, 70, "Moderate", "#c57b13", "#fdf3e3"),
             (70, 100, "High", "#159b62", "#e6f6ee")]
    label, color = next((name, c) for lo, hi, name, c, _ in bands if score < hi or hi == 100)
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=score, domain={"x": [0, 1], "y": [0.12, 1]},
        number={"suffix": "<span style='font-size:.45em;color:#8491a3'> /100</span>",
                "valueformat": ".0f", "font": {"size": 46, "color": "#111c31",
                                               "family": "Inter, Arial"}},
        gauge={
            "shape": "angular",
            "axis": {"range": [0, 100], "tickvals": [0, 45, 70, 100], "tickwidth": 0,
                     "ticklen": 0, "tickfont": {"size": 11, "color": "#8491a3"}},
            "bar": {"color": color, "thickness": 0.42},
            "bgcolor": "#f1f4f9", "borderwidth": 0,
            "steps": [{"range": [lo, hi], "color": tint} for lo, hi, _, _, tint in bands],
            "threshold": {"line": {"color": color, "width": 3}, "thickness": 0.9,
                          "value": score},
        }))
    fig.add_annotation(
        x=0.5, y=0.02, xref="paper", yref="paper", showarrow=False,
        text=f"<b>{label} confidence</b>", font={"size": 13, "color": color},
        bgcolor="rgba(255,255,255,0)",
    )
    fig.update_layout(height=250, margin={"l": 28, "r": 28, "t": 18, "b": 8},
                      paper_bgcolor="rgba(0,0,0,0)", font={"family": "Inter, Arial"})
    return fig


COMPONENT_LABELS = {"accuracy": "Backtest accuracy", "precision": "Interval precision",
                    "agreement": "Model agreement", "data_quality": "Data quality"}


def components_figure(components: dict[str, float]) -> go.Figure:
    """Confidence components (0-1) as bars coloured green / amber / red by strength."""
    items = sorted(components.items(), key=lambda kv: kv[1])
    labels = [COMPONENT_LABELS.get(k, k.replace("_", " ").title()) for k, _ in items]
    values = [v for _, v in items]
    colors = ["#159b62" if v >= 0.7 else "#c57b13" if v >= 0.45 else "#dc454f" for v in values]
    fig = go.Figure(go.Bar(x=values, y=labels, orientation="h", marker_color=colors,
                           text=[f"{v:.0%}" for v in values], textposition="outside",
                           cliponaxis=False, hovertemplate="%{y}: %{x:.0%}<extra></extra>"))
    fig.update_layout(title="What drives the confidence score", height=240,
                      xaxis={"range": [0, 1.12], "tickformat": ".0%", "showgrid": True,
                             "gridcolor": "#eef2f7"},
                      yaxis={"automargin": True}, plot_bgcolor="rgba(0,0,0,0)",
                      paper_bgcolor="rgba(0,0,0,0)", margin={"l": 10, "r": 30, "t": 40, "b": 10})
    return fig


def inventory_projection_figure(result: PipelineResult) -> go.Figure:
    """Projected stock vs reorder point and safety stock."""
    inv = result.inventory
    proj = pd.DataFrame([p.model_dump() for p in inv.projected_stock])
    fig = go.Figure()
    fig.add_trace(go.Bar(x=proj["date"], y=proj["demand"], name="Forecast demand",
                         marker_color="rgba(0,113,206,0.35)"))
    fig.add_trace(go.Scatter(x=proj["date"], y=proj["stock"], name="Projected on-hand",
                             mode="lines+markers", line={"color": "#333", "width": 3}))
    if proj["arrivals"].sum() > 0:
        arr = proj[proj["arrivals"] > 0]
        fig.add_trace(go.Scatter(x=arr["date"], y=arr["stock"], mode="markers",
                                 name="Open order arrives",
                                 marker={"symbol": "triangle-up", "size": 14, "color": "green"}))
    fig.add_hline(y=inv.reorder_point, line_dash="dash", line_color="#E07B00",
                  annotation_text=f"Reorder point {inv.reorder_point:.0f}")
    fig.add_hline(y=inv.safety_stock, line_dash="dot", line_color="#7B3FBF",
                  annotation_text=f"Safety stock {inv.safety_stock:.0f}")
    fig.add_hline(y=0, line_color="#D62728", line_width=1)
    fig.update_layout(title="Projected stock without a new order", yaxis_title="Units",
                      **_LAYOUT)
    return fig


# One colour per agent, shared by the trace page's flow strip and timeline.
AGENT_STYLES: dict[str, tuple[str, str]] = {
    "data_pipeline": ("Data preparation", "#94a3b8"),
    "forecast_agent": ("Forecast Agent", "#286ff0"),
    "risk_agent": ("Risk Agent", "#8b5cf6"),
    "inventory_agent": ("Inventory Agent", "#0b9b78"),
    "critic_agent": ("Critic Agent", "#d97706"),
}


def format_duration(ms: float) -> str:
    """``67 ms`` below one second, ``11.1 s`` above."""
    return f"{ms:,.0f} ms" if ms < 1000 else f"{ms / 1000:,.1f} s"


def _share(fraction: float) -> str:
    return "<1%" if fraction < 0.005 else f"{fraction:.0%}"


def trace_timeline_figure(trace: list[AgentTraceEntry]) -> go.Figure:
    """Where the time went: one bar per step, coloured by agent, labelled with its duration.

    Bars show each step's own duration (not a Gantt offset), so quick steps stay visible
    next to slow model fitting or LLM calls.
    """
    if not trace:
        return go.Figure()
    total = sum(e.duration_ms for e in trace) or 1.0
    labels = [f"{e.step}. {e.node.replace('_', ' ').title()}" for e in trace]
    fig = go.Figure()
    seen: set[str] = set()
    for entry, label in zip(trace, labels, strict=True):
        name, color = AGENT_STYLES.get(entry.agent, (entry.agent, "#64748b"))
        fig.add_trace(go.Bar(
            y=[label], x=[entry.duration_ms / 1000], orientation="h", marker_color=color,
            name=name, legendgroup=name, showlegend=name not in seen,
            text=[f"{format_duration(entry.duration_ms)} · {_share(entry.duration_ms / total)}"],
            textposition="outside", cliponaxis=False,
            hovertemplate=(f"{label}<br>{name}<br>{format_duration(entry.duration_ms)}"
                           + (f"<br>LLM: {entry.llm_provider}" if entry.llm_provider else "")
                           + "<extra></extra>")))
        seen.add(name)
    longest = max(e.duration_ms for e in trace) / 1000
    fig.update_layout(
        title="Where the time goes", barmode="overlay", height=110 + 34 * len(trace),
        xaxis={"title": "seconds", "range": [0, longest * 1.25 or 1], "gridcolor": "#eef2f7"},
        yaxis={"autorange": "reversed", "categoryorder": "array", "categoryarray": labels},
        legend={"orientation": "h", "y": -0.22}, plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)", margin={"l": 10, "r": 30, "t": 40, "b": 10})
    return fig


def metrics_comparison_figure(frame: pd.DataFrame, metric: str) -> go.Figure:
    """Grouped bars of a metric per item and model."""
    fig = go.Figure()
    for model in frame["model"].unique():
        sub = frame[frame["model"] == model]
        fig.add_trace(go.Bar(x=sub["item_id"], y=sub[metric], name=model_label(model),
                             marker_color=PLOT_COLORS.get(model)))
    fig.update_layout(barmode="group", title=f"Backtest {metric.upper()} by item and model",
                      **_LAYOUT)
    return fig
