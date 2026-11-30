"""Insights: business-facing forecast, inventory and agent-quality analytics."""
from __future__ import annotations

import html

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from dashboard.components.state import api, get_product, results

st.markdown("""
<style>
.sp-cf{background:#fff;border:1px solid #e4eaf3;border-left:5px solid var(--accent);
  border-radius:14px;padding:15px 18px}
.sp-cf-top{display:flex;align-items:center;gap:8px;flex-wrap:wrap}
.sp-cf-pill{display:inline-block;padding:4px 11px;border-radius:999px;font-size:11px;
  font-weight:850;letter-spacing:.35px}
.sp-cf-qty{margin-left:auto;font-size:12px;font-weight:700;color:#52647b}
.sp-cf-head{font-size:16px;font-weight:850;color:#101b30;margin-top:10px}
.sp-cf-why{font-size:12.5px;color:#5d6d83;margin-top:3px;line-height:1.5}
.sp-cf-label{font-size:10px;font-weight:850;letter-spacing:.7px;color:#8a97a9;margin:14px 0 6px}
.sp-cf-quote{background:#f5f8fe;border-left:3px solid #c9d8f5;border-radius:8px;
  padding:10px 13px;font-size:12.5px;color:#344861;line-height:1.6}
.sp-cf-finding{display:flex;gap:10px;padding:9px 12px;margin:6px 0;border:1px solid #e6ebf3;
  border-left:4px solid var(--c);border-radius:10px;background:#fff}
.sp-cf-ficon{color:var(--c);font-weight:900;font-size:13px;line-height:1.5}
.sp-cf-fmeta{font-size:10.5px;color:#8a97a9}
.sp-cf-fmeta code{font-size:10.5px;background:#f1f4f9;color:#425875;padding:1px 6px;border-radius:5px}
.sp-cf-fmsg{font-size:12.5px;color:#26364d;line-height:1.5}
.sp-cf-clean{font-size:12.5px;color:#0f7a4d;background:#e7f6ef;border-radius:10px;padding:9px 12px}
[data-testid="stMainBlockContainer"]{max-width:100%!important;padding:1.25rem 1.4rem 1.7rem!important}
@media (max-width:850px){[data-testid="stMainBlockContainer"]{padding:1rem .9rem 1.5rem!important}}

/* Hero banner */
.sp-insights-hero{position:relative;overflow:hidden;display:flex;justify-content:space-between;align-items:center;gap:18px;
 padding:24px 28px;margin:0 0 6px;border-radius:18px;
 background:radial-gradient(circle at 85% 15%,rgba(133,80,215,.38),transparent 45%),
            linear-gradient(120deg,#0d1b2d 0%,#1b2f58 55%,#5b4bd6 135%);
 box-shadow:0 10px 30px rgba(13,27,45,.18)}
.sp-insights-hero::after{content:"";position:absolute;right:-70px;bottom:-100px;width:280px;height:280px;border-radius:50%;
 background:rgba(255,255,255,.05)}
.sp-insights-eyebrow{color:#c4b5fd;font-size:.68rem;font-weight:850;letter-spacing:.14em;text-transform:uppercase}
.sp-insights-title{color:#fff;font-size:1.85rem;line-height:1.1;font-weight:900;letter-spacing:-.04em;margin-top:5px}
.sp-insights-sub{color:#c9d3e3;font-size:.84rem;margin-top:7px}
.sp-insights-tag{position:relative;z-index:1;display:inline-flex;align-items:center;gap:7px;padding:8px 13px;border-radius:99px;
 background:rgba(255,255,255,.1);border:1px solid rgba(196,181,253,.45);color:#e9e3ff;font-size:.72rem;font-weight:800;white-space:nowrap}
.sp-insights-tag b{width:8px;height:8px;border-radius:50%;background:#a78bfa;box-shadow:0 0 0 4px rgba(167,139,250,.25)}

/* Section headers */
.sp-insights-sechead{display:flex;align-items:center;gap:11px;margin:26px 0 11px}
.sp-insights-secico{width:34px;height:34px;min-width:34px;border-radius:11px;display:flex;align-items:center;justify-content:center;
 font-size:1rem;color:#fff;background:linear-gradient(135deg,var(--accent),var(--accent2));
 box-shadow:0 4px 12px color-mix(in srgb,var(--accent) 35%,transparent)}
.sp-insights-section{color:#111c31;font-size:1.05rem;font-weight:850;letter-spacing:-.02em}
.sp-insights-help{color:#64748b;font-size:.74rem;margin-top:1px}

/* KPI cards */
.sp-insights-card{position:relative;height:100%;padding:14px 15px 13px;border:1px solid #e4eaf1;border-top:3px solid var(--accent,#2874f0);
 border-radius:14px;background:#fff;box-shadow:0 3px 12px rgba(18,40,75,.045);transition:transform .15s,box-shadow .15s}
.sp-insights-card:hover{transform:translateY(-2px);box-shadow:0 10px 24px rgba(18,40,75,.09)}
.sp-insights-cardhead{display:flex;align-items:center;gap:10px;margin-bottom:8px}
.sp-insights-icon{width:36px;height:36px;min-width:36px;border-radius:11px;display:flex;align-items:center;justify-content:center;
 color:#fff;font-size:1rem;font-weight:800;
 background:linear-gradient(135deg,var(--accent,#2874f0),color-mix(in srgb,var(--accent,#2874f0) 55%,#fff));
 box-shadow:0 4px 12px color-mix(in srgb,var(--accent,#2874f0) 30%,transparent)}
.sp-insights-label{color:#64748b;font-size:.66rem;font-weight:800;text-transform:uppercase;letter-spacing:.07em}
.sp-insights-value{color:#111c31;font-size:1.5rem;font-weight:900;letter-spacing:-.03em;margin-top:2px}
.sp-insights-caption{color:#7b899d;font-size:.68rem;margin-top:3px}
.sp-insights-callout{padding:12px 14px;background:linear-gradient(120deg,#f0f6ff,#f6f1ff);border:1px solid #dce8f8;
 border-left:4px solid #286ff0;border-radius:12px;color:#456184;font-size:.75rem;line-height:1.5}
.sp-insights-empty{padding:16px;border:1px dashed #cbd5e1;border-radius:12px;background:#f8fafc;color:#64748b;font-size:.76rem}
.sp-impact-card{min-height:150px}
.sp-impact-chip{display:inline-flex;align-items:center;gap:6px;margin-top:9px;padding:5px 9px;border-radius:99px;font-size:.67rem;font-weight:800}
.sp-impact-chip span{font-weight:650}
.sp-insights-table-note{display:flex;gap:14px;font-size:.68rem;color:#718096;margin-top:8px}
.sp-insights-sub-title{font-size:.86rem;font-weight:850;color:#17263d;margin:16px 0 2px}
.sp-insights-sub-help{font-size:.7rem;color:#64748b;margin-bottom:8px}
.sp-insights-panel-title{display:flex;align-items:center;gap:8px;font-size:.82rem;font-weight:850;color:#17263d;margin-bottom:4px}
.sp-insights-panel-title i{width:8px;height:8px;border-radius:50%;background:var(--accent,#286ff0);font-style:normal}
.sp-insights-snapshot{display:inline-flex;align-items:center;gap:8px;margin-top:10px;padding:6px 12px;border-radius:99px;
 background:#fff;border:1px solid #e4eaf1;color:#52647a;font-size:.7rem;font-weight:650}
.sp-insights-snapshot b{color:#17263d}
@media(max-width:850px){.sp-insights-hero{align-items:flex-start;flex-direction:column}.sp-insights-title{font-size:1.45rem}}
</style>
""", unsafe_allow_html=True)


# Colours carry meaning only: verdict, action and finding severity.
_VERDICT_TONES = {
    "APPROVED": ("Approved", "#0f7a4d", "#e7f6ef"),
    "APPROVED_WITH_WARNINGS": ("With warnings", "#a35f06", "#fff4e5"),
    "NEEDS_HUMAN_REVIEW": ("Human review", "#c0313b", "#fdecee"),
    "NEEDS_REVISION": ("Revision", "#6b46c1", "#f1edff"),
}
_ACTION_TONES = {"HOLD": ("#159b62", "#e7f6ef"), "REORDER": ("#286ff0", "#eaf1ff"),
                 "EXPEDITE": ("#dc454f", "#fdecee")}
_SEVERITY_TONES = {"CRITICAL": ("✖", "#c0313b"), "WARNING": ("▲", "#a35f06"),
                   "INFO": ("ℹ", "#286ff0")}


def _recommendation_card(result) -> None:
    """Recommendation, Critic verdict, explanation and findings for one product."""
    critic, rec = result.critic, result.critic.recommendation
    v_label, v_color, v_soft = _VERDICT_TONES.get(critic.verdict.value,
                                                  (critic.verdict.value, "#52647b", "#eef2f7"))
    a_color, a_soft = _ACTION_TONES.get(rec.action.value, ("#52647b", "#eef2f7"))
    pill = '<span class="sp-cf-pill" style="color:{};background:{}">{}</span>'
    source = ("LLM, fact-checked" if critic.explanation_source.startswith("llm")
              else "Template")
    findings = "".join(
        f'<div class="sp-cf-finding" style="--c:{color}">'
        f'<span class="sp-cf-ficon">{icon}</span><div>'
        f'<div class="sp-cf-fmeta">{html.escape(issue.severity)} · '
        f'<code>{html.escape(issue.rule)}</code> · {html.escape(issue.agent.replace("_", " "))}'
        f'</div><div class="sp-cf-fmsg">{html.escape(issue.message)}</div></div></div>'
        for issue in critic.issues
        for icon, color in [_SEVERITY_TONES.get(issue.severity, ("•", "#52647b"))]
    ) or '<div class="sp-cf-clean">✓ No Critic findings for this product.</div>'
    st.markdown(
        f"""
        <div class="sp-cf" style="--accent:{v_color}">
          <div class="sp-cf-top">
            {pill.format(a_color, a_soft, html.escape(rec.action.value))}
            {pill.format(v_color, v_soft, html.escape(v_label.upper()))}
            <span class="sp-cf-qty">{rec.quantity:,} units · ${rec.order_value:,.2f}</span>
          </div>
          <div class="sp-cf-head">{html.escape(rec.headline)}</div>
          <div class="sp-cf-why">{html.escape(rec.rationale)}</div>
          <div class="sp-cf-label">WHY · {source}</div>
          <div class="sp-cf-quote">{html.escape(critic.explanation)}</div>
          <div class="sp-cf-label">CRITIC FINDINGS · {len(critic.issues)}</div>
          {findings}
        </div>
        """,
        unsafe_allow_html=True,
    )


def _section(title: str, help_text: str, icon: str = "◉",
             accent: str = "#286ff0", accent2: str = "#8b5cf6") -> None:
    st.markdown(
        f'<div class="sp-insights-sechead"><div class="sp-insights-secico" '
        f'style="--accent:{accent};--accent2:{accent2}">{icon}</div><div>'
        f'<div class="sp-insights-section">{title}</div>'
        f'<div class="sp-insights-help">{help_text}</div></div></div>',
        unsafe_allow_html=True,
    )


def _kpi(col, icon: str, label: str, value: str, note: str,
         accent: str = "#2874f0", soft: str = "#eaf1ff") -> None:
    with col:
        st.markdown(
            f'<div class="sp-insights-card" style="--accent:{accent}">'
            f'<div class="sp-insights-cardhead"><div class="sp-insights-icon">{icon}</div>'
            f'<div class="sp-insights-label">{label}</div></div>'
            f'<div class="sp-insights-value">{value}</div>'
            f'<div class="sp-insights-caption">{note}</div></div>',
            unsafe_allow_html=True,
        )


def _fmt(value, kind: str = "number") -> str:
    if pd.isna(value):
        return "—"
    if kind == "percent":
        return f"{float(value):.1%}"
    if kind == "integer":
        return f"{float(value):,.0f}"
    return f"{float(value):,.2f}"


def _impact_status(delta: float, lower_is_better: bool):
    """Classify the business outcome of agentic minus naive."""
    if abs(delta) < 1e-9:
        return "→", "Unchanged", "neutral"
    improved = (delta < 0) if lower_is_better else (delta > 0)
    return ("↓" if delta < 0 else "↑",
            "Improved" if improved else "Needs attention",
            "good" if improved else "bad")


def _impact_card(col, icon, title, primary, baseline, delta_text,
                 delta, lower_is_better, accent):
    arrow, status, tone = _impact_status(delta, lower_is_better)
    palettes = {
        "good": ("#087a52", "#eaf7f0", "#c9ead8"),
        "bad": ("#b54735", "#fff1ee", "#f5d0c8"),
        "neutral": ("#64748b", "#f1f5f9", "#e2e8f0"),
    }
    fg, bg, border = palettes[tone]
    with col:
        st.markdown(
            f'<div class="sp-insights-card sp-impact-card" style="--accent:{accent}">'
            f'<div class="sp-insights-cardhead">'
            f'<div class="sp-insights-icon">{icon}</div>'
            f'<div class="sp-insights-label">{title}</div></div>'
            f'<div class="sp-insights-value">{primary}</div>'
            f'<div class="sp-insights-caption">Naive baseline: {baseline}</div>'
            f'<div class="sp-impact-chip" style="color:{fg};background:{bg};border:1px solid {border}">'
            f'<strong>{arrow} {delta_text}</strong><span>{status}</span></div></div>',
            unsafe_allow_html=True,
        )



def _impact_chart(field: str, title: str, agentic: dict, naive: dict,
                  unit: str = "units") -> go.Figure:
    """Compact, readable Agentic-vs-Naive comparison chart."""
    agentic_value = float(agentic[field])
    naive_value = float(naive[field])
    is_percent = unit == "percent"

    def label(value: float) -> str:
        return f"{value:.1%}" if is_percent else f"{value:,.0f} {unit}"

    fig = go.Figure()
    fig.add_trace(go.Bar(
        y=["Agentic policy", "Naive baseline"],
        x=[agentic_value, naive_value],
        orientation="h",
        marker=dict(
            color=["#159B62", "#C3CEDB"],
            line=dict(width=0),
        ),
        text=[label(agentic_value), label(naive_value)],
        textposition="outside",
        textfont=dict(size=12, color="#17263d"),
        cliponaxis=False,
        hovertemplate="%{y}<br>%{x:,.2f}<extra></extra>",
    ))
    fig.update_layout(
        height=188,
        margin=dict(l=8, r=58, t=7, b=30),
        bargap=0.48,
        showlegend=False,
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, Arial, sans-serif", size=10, color="#52647A"),
        xaxis=dict(
            showgrid=True,
            gridcolor="#E9EEF4",
            zeroline=False,
            tickformat=".0%" if is_percent else ",.0f",
            ticksuffix="" if is_percent else "",
            title=None,
            tickfont=dict(size=9, color="#687B91"),
        ),
        yaxis=dict(
            showgrid=False,
            zeroline=False,
            autorange="reversed",
            tickfont=dict(size=10, color="#334860"),
        ),
    )
    if is_percent:
        fig.update_xaxes(tickformat=".0%")
    return fig


st.markdown("""
<div class="sp-insights-hero">
  <div>
    <div class="sp-insights-eyebrow">StockPilot AI · Business intelligence</div>
    <div class="sp-insights-title">Insights & Performance</div>
    <div class="sp-insights-sub">Understand forecast quality, inventory impact and AI agent reliability.</div>
  </div>
  <div class="sp-insights-tag"><b></b>Evaluation workspace</div>
</div>
""", unsafe_allow_html=True)

try:
    all_results = results()
except Exception as exc:
    all_results = {}
    st.warning(f"Latest pipeline results could not be loaded: {exc}")

try:
    ev = api().evaluation_summary()
except Exception as exc:
    ev = None
    st.warning(f"Evaluation summary could not be loaded: {exc}")

rows = []
for result in all_results.values():
    for model_name, metric_result in result.forecast.metrics_by_model.items():
        rows.append({
            "item_id": result.item_id,
            "product": get_product(result.item_id).name,
            "model": model_name,
            "selected": model_name == result.forecast.model_used,
            **metric_result.model_dump(),
        })
frame = pd.DataFrame(rows)

sim = ev.get("inventory_simulation") if ev else None
scen = ev.get("scenario_evaluation") if ev else None
holdout = ev.get("holdout_accuracy") if ev else None
rolling = ev.get("rolling_holdout") if ev else None
# Out-of-sample accuracy of the agent-selected model (rolling hold-out), when evaluated.
# Backtest scores are what the agent used to *pick* the model, so they are optimistic.
oos = (rolling or {}).get("by_model", {}).get("agent_selected")

product_count = len(all_results)
avg_selected_wape = oos.get("wape") if oos else (
    frame.loc[frame["selected"], "wape"].mean()
    if not frame.empty and frame["selected"].any() else None
)
avg_confidence = (
    sum(float(r.risk.confidence_score) for r in all_results.values()) / product_count
    if product_count else None
)
fill_rate = None
if sim and "agentic" in sim.get("totals", {}):
    fill_rate = sim["totals"]["agentic"].get("fill_rate")

_section("Executive overview", "A quick read of the latest product runs and available evaluation results.",
         "▦", "#286ff0", "#21d4e8")
kpis = st.columns(4, gap="small")
_kpi(kpis[0], "▦", "Products analyzed", f"{product_count:,}", "Latest pipeline results")
_kpi(kpis[1], "◎", "Selected-model WAPE",
     _fmt(avg_selected_wape, "percent") if avg_selected_wape is not None else "—",
     ("Out-of-sample · rolling hold-out" if oos else "Backtest (optimistic)")
     if avg_selected_wape is not None else "Run pipeline to calculate",
     "#805ad5", "#f1edff")
_kpi(kpis[2], "◉", "Agentic fill rate",
     _fmt(fill_rate, "percent") if fill_rate is not None else "—",
     "Inventory simulation" if fill_rate is not None else "Evaluation data not generated",
     "#0b9877", "#e7f7f2")
_kpi(kpis[3], "✧", "Average confidence",
     f"{avg_confidence:.0f}/100" if avg_confidence is not None else "—",
     "Latest risk-agent results" if avg_confidence is not None else "No risk results",
     "#d97706", "#fff4e5")

if ev:
    generated = str(ev.get("generated_at", ""))[:19].replace("T", " ")
    st.markdown(
        f'<div class="sp-insights-snapshot">🗂 Evaluation snapshot <b>{generated or "Timestamp not provided"}</b>'
        f' · Source <b>{ev.get("data_source", "not reported")}</b></div>',
        unsafe_allow_html=True,
    )
else:
    st.markdown(
        '<div class="sp-insights-callout"><strong>Evaluation snapshot not available.</strong> '
        'Run <code>python scripts/run_evaluation.py</code> to generate hold-out accuracy, '
        'inventory simulation and Critic scenario evaluation.</div>',
        unsafe_allow_html=True,
    )

# Forecast intelligence: compact KPIs and a smaller model scorecard.
_section("Forecast intelligence",
         "Accuracy on sales the models never saw (rolling hold-out) when evaluated; "
         "otherwise backtest scores.", "📈", "#805ad5", "#c084fc")
if not frame.empty:
    metric_cols = ["mae", "rmse", "mape", "wape"]
    selected_rows = frame[frame["selected"]]
    if oos:
        selected_avg = pd.Series({c: oos.get(c) for c in metric_cols})
        card_note = "Out-of-sample · lower is better"
    else:
        selected_avg = (selected_rows[metric_cols].mean() if not selected_rows.empty
                        else frame[metric_cols].mean())
        card_note = "Backtest (optimistic) · lower is better"
    metric_cards = st.columns(4, gap="small")
    metric_info = [
        ("◎", "Average WAPE", "wape", "percent", "#2874f0"),
        ("◈", "Average MAPE", "mape", "percent", "#805ad5"),
        ("⌁", "Average MAE", "mae", "number", "#0b9877"),
        ("▥", "Average RMSE", "rmse", "number", "#d97706"),
    ]
    for col, (icon, label, metric, kind, accent) in zip(metric_cards, metric_info, strict=False):
        value = selected_avg.get(metric)
        shown = _fmt(value, kind) if value is not None else "—"
        _kpi(col, icon, label, shown, card_note, accent, "#f1f5f9")

    left, right = st.columns([1.4, 1], gap="medium")
    with left:
        st.markdown('<div class="sp-insights-panel-title" style="--accent:#805ad5"><i></i>'
                    'Backtest scores (used to pick the model)</div>', unsafe_allow_html=True)
        summary = frame.groupby("model")[metric_cols].mean().sort_values("wape")
        st.dataframe(
            summary.style.format(
                {"mae": "{:.2f}", "rmse": "{:.2f}", "mape": "{:.1%}", "wape": "{:.1%}"},
                na_rep="—",
            ).highlight_min(subset=["mae", "rmse", "wape"], color="#e5f4eb"),
            use_container_width=True,
            height=min(240, 76 + 34 * len(summary)),
        )
        st.caption("In-sample: averages of each product's backtest, which the Forecast Agent "
                   "used to choose its model, so the chosen model looks best here by "
                   "construction. Judge accuracy by the out-of-sample results.")
    with right:
        st.markdown('<div class="sp-insights-panel-title" style="--accent:#286ff0"><i></i>'
                    'Forecast Agent selections</div>', unsafe_allow_html=True)
        selected_counts = pd.Series([r.forecast.model_used for r in all_results.values()]).value_counts()
        st.bar_chart(selected_counts, horizontal=True, height=145, color="#286ff0")
        if not selected_counts.empty:
            st.caption(f"Most selected: **{selected_counts.index[0]}**")
else:
    st.markdown(
        '<div class="sp-insights-empty">No latest pipeline metrics are available yet. '
        'Run one or more products from the sidebar to populate model comparisons and selections.</div>',
        unsafe_allow_html=True,
    )

# Hold-out evaluation remains unchanged in functionality.
if holdout:
    _section("Out-of-sample model validation", "Performance on the seven days after the forecast origin, using M5 actuals.",
             "◎", "#286ff0", "#8b5cf6")
    holdout_frame = pd.DataFrame(holdout.get("by_model", {})).T
    if not holdout_frame.empty:
        cols = [c for c in ["mae", "rmse", "mape", "wape"] if c in holdout_frame.columns]
        st.dataframe(
            holdout_frame[cols].style.format(
                {c: ("{:.1%}" if c in ("mape", "wape") else "{:.2f}") for c in cols},
                na_rep="—",
            ).highlight_min(subset=[c for c in ["mae", "rmse", "wape"] if c in cols], color="#e5f4eb"),
            use_container_width=True,
        )

# Inventory impact: concise decision KPIs plus compact supporting charts.
_section(
    "Inventory impact",
    "See the outcome first, then compare the agentic replenishment policy with the naive baseline.",
    "📦", "#0b9877", "#34d399",
)
if sim and {"agentic", "naive"}.issubset(sim.get("totals", {})):
    totals = sim["totals"]
    agentic, naive = totals["agentic"], totals["naive"]
    metric_specs = [
        ("stockout_days", "Stockout days", "days", True, "⚑", "#2874f0"),
        ("fill_rate", "Fill rate", "percent", False, "✓", "#0b9877"),
        ("avg_inventory", "Average inventory", "units", True, "▦", "#805ad5"),
        ("lost_units", "Lost sales", "units", True, "↘", "#d97706"),
    ]

    # First row: quick decision-ready KPI summary.
    cards = st.columns(4, gap="small")
    available_specs = [
        spec for spec in metric_specs
        if spec[0] in agentic and spec[0] in naive
    ]
    for col, (field, label, kind, lower_is_better, icon, accent) in zip(cards, available_specs, strict=False):
        actual, baseline = float(agentic[field]), float(naive[field])
        delta = actual - baseline
        if kind == "percent":
            primary = f"{actual:.1%}"
            baseline_text = f"{baseline:.1%}"
            delta_text = f"{abs(delta) * 100:.1f} pp"
        elif kind == "days":
            primary = f"{actual:,.0f} days"
            baseline_text = f"{baseline:,.0f} days"
            delta_text = f"{abs(delta):,.0f} days"
        else:
            primary = f"{actual:,.0f} units"
            baseline_text = f"{baseline:,.0f} units"
            delta_text = f"{abs(delta):,.0f} units"
        _impact_card(
            col, icon, label, primary, baseline_text,
            delta_text, delta, lower_is_better, accent
        )

    st.markdown(
        '<div class="sp-insights-table-note">'
        '<strong style="color:#087a52">Green</strong> = favourable outcome'
        '&nbsp; · &nbsp; <strong style="color:#b54735">Red</strong> = needs attention'
        '&nbsp; · &nbsp; <strong style="color:#64748b">Grey</strong> = unchanged'
        '</div>',
        unsafe_allow_html=True,
    )

    # Second row: visual comparisons remain available, but are compact and readable.
    st.markdown(
        '<div class="sp-insights-sub-title">Policy comparison</div>'
        '<div class="sp-insights-sub-help">'
        'Green bars show the agentic policy; slate bars show the naive baseline.</div>',
        unsafe_allow_html=True,
    )
    chart_specs = [
        ("stockout_days", "Stockout days", "days"),
        ("fill_rate", "Fill rate", "percent"),
        ("avg_inventory", "Average inventory", "units"),
        ("lost_units", "Lost sales", "units"),
    ]
    chart_specs = [
        spec for spec in chart_specs
        if spec[0] in agentic and spec[0] in naive
    ]
    chart_rows = [st.columns(2, gap="medium") for _ in range((len(chart_specs) + 1) // 2)]
    for index, (field, title, unit) in enumerate(chart_specs):
        col = chart_rows[index // 2][index % 2]
        with col, st.container(border=True):
            st.markdown(
                f'<div class="sp-insights-panel-title" style="--accent:#159b62"><i></i>{title}</div>',
                unsafe_allow_html=True,
            )
            st.plotly_chart(
                _impact_chart(field, title, agentic, naive, unit),
                use_container_width=True,
                config={"displayModeBar": False, "responsive": True},
            )

    by_item = pd.DataFrame(sim.get("by_item", []))
    if not by_item.empty:
        with st.expander("Explore product-level inventory results", expanded=False):
            st.dataframe(by_item, hide_index=True, use_container_width=True)
else:
    st.markdown(
        '<div class="sp-insights-empty">Inventory simulation is not available in the evaluation snapshot.</div>',
        unsafe_allow_html=True,
    )

# Agent quality and governance.
_section("Agent reliability & governance", "Measure issue detection and recommendation validation from injected Critic scenarios.",
         "⚖", "#dc454f", "#f97316")
if scen:
    scenario_cols = st.columns(5, gap="small")
    scenario_metrics = [
        ("Detection recall", scen.get("recall"), "Expected issues surfaced", "◎", "#286ff0"),
        ("Detection precision", scen.get("precision"), "Flag quality", "◈", "#805ad5"),
        ("Verdict match", scen.get("verdict_accuracy"), "Expected verdict agreement", "⚖", "#0b9877"),
        ("Grounding pass", scen.get("grounding_pass_rate"), "Grounded recommendation checks", "✓", "#159b62"),
        ("Scenarios", scen.get("n_scenarios"), "Injected test scenarios", "▦", "#d97706"),
    ]
    for col, (label, value, note, icon, accent) in zip(scenario_cols, scenario_metrics, strict=False):
        shown = f"{value:.0%}" if isinstance(value, (int, float)) and label != "Scenarios" else (f"{int(value):,}" if value is not None else "—")
        _kpi(col, icon, label, shown, note, accent)
    without_critic = scen.get("recall_without_critic")
    if without_critic is not None:
        st.info(f"Detection recall with the full agentic workflow: {scen['recall']:.1%}; Risk Agent alone: {without_critic:.1%}. Difference: {scen['recall'] - without_critic:+.1%}.")
    st.caption(f"Strict precision: {scen.get('strict_precision', 'not reported')}")
    scenario_rows = pd.DataFrame(scen.get("scenarios", []))
    if not scenario_rows.empty:
        with st.expander("Inspect scenario-level results", expanded=False):
            st.dataframe(scenario_rows, hide_index=True, use_container_width=True)
else:
    st.markdown('<div class="sp-insights-empty">Critic scenario evaluation is not available. Generate the evaluation snapshot to inspect recall, precision, verdict matching and grounding checks.</div>', unsafe_allow_html=True)

# Product drill-down.
_section("Product performance explorer", "Inspect forecast quality, risk confidence and inventory recommendation for an individual product.",
         "🔎", "#d97706", "#f59e0b")
if all_results:
    item_ids = list(all_results.keys())
    labels = {item_id: f"{get_product(item_id).name} ({item_id})" for item_id in item_ids}
    selected_id = st.selectbox("Choose a product", item_ids, format_func=lambda item: labels[item], key="insights_product")
    product_result = all_results[selected_id]
    product = get_product(selected_id)
    p1, p2, p3, p4 = st.columns(4, gap="small")
    _kpi(p1, "◈", "Selected model", str(product_result.forecast.model_used).upper(), product.name)
    _kpi(p2, "◎", "Risk level", str(product_result.risk.risk_level.value).upper(), "Risk Agent assessment", "#805ad5", "#f1edff")
    _kpi(p3, "✓", "Confidence", f"{product_result.risk.confidence_score:.0f}/100", "Forecast confidence", "#0b9877", "#e7f7f2")
    _kpi(p4, "▦", "Reorder quantity", f"{product_result.inventory.reorder_qty:,}", "Units recommended", "#d97706", "#fff4e5")
    if product_result.forecast.metrics_by_model:
        product_metrics = pd.DataFrame({
            name: metrics.model_dump()
            for name, metrics in product_result.forecast.metrics_by_model.items()
        }).T
        with st.expander("View this product's model metrics", expanded=False):
            st.dataframe(product_metrics.style.format(
                {"mae": "{:.2f}", "rmse": "{:.2f}", "mape": "{:.1%}", "wape": "{:.1%}"},
                na_rep="—",
            ), use_container_width=True)
    with st.expander("View recommendation and Critic findings", expanded=False):
        _recommendation_card(product_result)
else:
    st.caption("Run the pipeline to enable product-level insights.")

st.markdown(
    '<div class="sp-insights-help" style="margin-top:16px">Metrics are sourced from the latest '
    'pipeline results and the saved evaluation snapshot. Inventory inputs are simulated in this capstone.</div>',
    unsafe_allow_html=True,
)
