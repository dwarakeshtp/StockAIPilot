"""Insights: business-facing forecast, inventory and agent-quality analytics."""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from dashboard.components.charts import metrics_comparison_figure
from dashboard.components.state import api, get_product, results

st.markdown("""
<style>
[data-testid="stMainBlockContainer"]{max-width:100%!important;padding:1.25rem 1.5rem 2rem!important}
.sp-insights-hero{display:flex;justify-content:space-between;align-items:center;gap:16px;padding:3px 0 16px;margin-bottom:15px;border-bottom:1px solid #e2e8f0}
.sp-insights-eyebrow{color:#2874f0;font-size:.67rem;font-weight:850;letter-spacing:.13em;text-transform:uppercase;margin-bottom:5px}
.sp-insights-title{color:#142238;font-size:1.72rem;line-height:1.1;font-weight:900;letter-spacing:-.04em}
.sp-insights-sub{color:#64748b;font-size:.82rem;margin-top:5px}
.sp-insights-tag{padding:7px 11px;border-radius:99px;background:#eff6ff;border:1px solid #dbeafe;color:#285b9a;font-size:.69rem;font-weight:800;white-space:nowrap}
.sp-insights-section{color:#17263d;font-size:1rem;font-weight:850;margin:19px 0 3px}
.sp-insights-help{color:#718096;font-size:.73rem;margin-bottom:10px}
.sp-insights-card{height:100%;padding:13px 14px;border:1px solid #e2e8f0;border-radius:13px;background:#fff;box-shadow:0 3px 12px rgba(18,40,75,.035)}
.sp-insights-cardhead{display:flex;align-items:center;gap:9px;margin-bottom:8px}
.sp-insights-icon{width:32px;height:32px;border-radius:10px;display:flex;align-items:center;justify-content:center;background:var(--soft);color:var(--accent);font-size:1rem}
.sp-insights-label{color:#718096;font-size:.68rem;font-weight:700}
.sp-insights-value{color:#1b2c45;font-size:1.35rem;font-weight:900;margin-top:3px}
.sp-insights-caption{color:#718096;font-size:.66rem;margin-top:3px}
.sp-insights-callout{padding:12px 14px;background:#f0f6ff;border:1px solid #dce8f8;border-radius:11px;color:#456184;font-size:.75rem;line-height:1.5}
.sp-insights-empty{padding:17px;border:1px dashed #cbd5e1;border-radius:12px;background:#f8fafc;color:#64748b;font-size:.78rem}
@media(max-width:850px){.sp-insights-hero{align-items:flex-start;flex-direction:column}.sp-insights-title{font-size:1.4rem}}
</style>
""", unsafe_allow_html=True)


def _section(title: str, help_text: str) -> None:
    st.markdown(
        f'<div class="sp-insights-section">{title}</div>'
        f'<div class="sp-insights-help">{help_text}</div>',
        unsafe_allow_html=True,
    )


def _kpi(col, icon: str, label: str, value: str, note: str,
         accent: str = "#2874f0", soft: str = "#eaf1ff") -> None:
    with col:
        st.markdown(
            f'<div class="sp-insights-card">'
            f'<div class="sp-insights-cardhead"><div class="sp-insights-icon" '
            f'style="--accent:{accent};--soft:{soft}">{icon}</div>'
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


def _comparison_chart(agentic, naive, field: str, title: str, percent: bool = False):
    labels = ["Agentic policy", "Naive policy"]
    vals = [float(agentic[field]), float(naive[field])]
    fig = go.Figure(go.Bar(
        x=labels, y=vals, marker_color=["#2874f0", "#a8b6c8"],
        text=[_fmt(v, "percent" if percent else "number") for v in vals],
        textposition="outside",
    ))
    fig.update_layout(
        title=title, height=285, showlegend=False,
        margin={"l": 12, "r": 12, "t": 48, "b": 12},
        yaxis={"ticksuffix": "%" if percent else "", "rangemode": "tozero"},
        plot_bgcolor="white", paper_bgcolor="white",
        font={"color": "#52647c"},
    )
    if percent:
        fig.update_yaxes(tickformat=".0%")
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})


st.markdown("""
<div class="sp-insights-hero">
  <div>
    <div class="sp-insights-eyebrow">StockPilot AI · Business intelligence</div>
    <div class="sp-insights-title">Insights & Performance</div>
    <div class="sp-insights-sub">Understand forecast quality, inventory impact and AI agent reliability.</div>
  </div>
  <div class="sp-insights-tag">◉ Evaluation workspace</div>
</div>
""", unsafe_allow_html=True)

# Fetch both sources independently: evaluation results should remain visible even
# when no latest interactive pipeline runs are present in the current session.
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

# Build latest-run model metrics, preserving the real model results.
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

# Executive overview. Every displayed value is derived from current run/evaluation data.
product_count = len(all_results)
model_count = frame["model"].nunique() if not frame.empty else 0
avg_selected_wape = (
    frame.loc[frame["selected"], "wape"].mean()
    if not frame.empty and frame["selected"].any() else None
)
avg_confidence = (
    sum(float(r.risk.confidence_score) for r in all_results.values()) / product_count
    if product_count else None
)
fill_rate = None
critic_match = scen.get("verdict_accuracy") if scen else None
if sim and "agentic" in sim.get("totals", {}):
    fill_rate = sim["totals"]["agentic"].get("fill_rate")

_section("Executive overview", "A quick read of the latest product runs and available evaluation results.")
kpis = st.columns(4, gap="small")
_kpi(kpis[0], "▦", "Products analyzed", f"{product_count:,}", "Latest pipeline results", "#2874f0", "#eaf1ff")
_kpi(kpis[1], "◎", "Selected-model WAPE",
     _fmt(avg_selected_wape, "percent") if avg_selected_wape is not None else "—",
     "Average across latest runs" if avg_selected_wape is not None else "Run the pipeline to calculate", "#805ad5", "#f1edff")
_kpi(kpis[2], "◉", "Agentic fill rate",
     _fmt(fill_rate, "percent") if fill_rate is not None else "—",
     "Inventory simulation" if fill_rate is not None else "Evaluation data not generated", "#0b9877", "#e7f7f2")
_kpi(kpis[3], "✧", "Average confidence",
     f"{avg_confidence:.0f}/100" if avg_confidence is not None else "—",
     "Latest risk-agent results" if avg_confidence is not None else "No risk results available", "#d97706", "#fff4e5")

if ev:
    generated = str(ev.get("generated_at", ""))[:19].replace("T", " ")
    st.caption(f"Evaluation snapshot · {generated or 'Timestamp not provided'} · Source: {ev.get('data_source', 'not reported')}")
else:
    st.markdown(
        '<div class="sp-insights-callout"><strong>Evaluation snapshot not available.</strong> '
        'Run <code>python scripts/run_evaluation.py</code> to generate hold-out accuracy, '
        'inventory simulation and Critic scenario evaluation.</div>',
        unsafe_allow_html=True,
    )

# Forecast analytics.
_section("Forecast intelligence", "Compare model errors and see which model the Forecast Agent selected.")
if not frame.empty:
    left, right = st.columns([1.15, 1.85], gap="large")
    with left:
        metric_cols = ["mae", "rmse", "mape", "wape"]
        summary = frame.groupby("model")[metric_cols].mean().sort_values("mae")
        selected_avg = frame.loc[frame["selected"], metric_cols].mean()
        if not selected_avg.isna().all():
            summary.loc["Agent-selected average"] = selected_avg
        st.markdown("**Model scorecard**")
        st.dataframe(
            summary.style.format({"mae": "{:.2f}", "rmse": "{:.2f}", "mape": "{:.1%}", "wape": "{:.1%}"}, na_rep="—")
            .highlight_min(subset=["mae", "rmse", "wape"], color="#d9f2e4"),
            use_container_width=True,
        )
        counts = pd.Series([r.forecast.model_used for r in all_results.values()]).value_counts()
        st.markdown("**Forecast Agent model selections**")
        st.bar_chart(counts, horizontal=True, height=175)
    with right:
        selected_metric = st.segmented_control(
            "Compare error metric", ["wape", "mae", "rmse", "mape"],
            default="wape", key="insights_metric",
        )
        st.plotly_chart(
            metrics_comparison_figure(frame, selected_metric or "wape"),
            use_container_width=True, config={"displayModeBar": False},
        )
else:
    st.markdown(
        '<div class="sp-insights-empty">No latest pipeline metrics are available yet. '
        'Run one or more products from the sidebar to populate model comparisons and selections.</div>',
        unsafe_allow_html=True,
    )

# Hold-out evaluation.
if holdout:
    _section("Out-of-sample model validation", "Performance on the seven days after the forecast origin, using M5 actuals.")
    holdout_frame = pd.DataFrame(holdout.get("by_model", {})).T
    if not holdout_frame.empty:
        cols = [c for c in ["mae", "rmse", "mape", "wape"] if c in holdout_frame.columns]
        st.dataframe(
            holdout_frame[cols].style.format(
                {c: ("{:.1%}" if c in ("mape", "wape") else "{:.2f}") for c in cols},
                na_rep="—",
            ).highlight_min(subset=[c for c in ["mae", "rmse", "wape"] if c in cols], color="#d9f2e4"),
            use_container_width=True,
        )

# Inventory policy impact.
_section("Inventory impact", "Compare the agentic safety-stock / reorder-point policy with the naive fixed-reorder baseline.")
if sim and {"agentic", "naive"}.issubset(sim.get("totals", {})):
    totals = sim["totals"]
    agentic, naive = totals["agentic"], totals["naive"]
    metric_specs = [
        ("stockout_days", "Stockout days", False),
        ("fill_rate", "Fill rate", True),
        ("avg_inventory", "Average inventory (units)", False),
        ("lost_units", "Lost sales (units)", False),
    ]
    chart_cols = st.columns(2, gap="medium")
    for idx, (field, title, percent) in enumerate(metric_specs):
        if field not in agentic or field not in naive:
            continue
        with chart_cols[idx % 2]:
            _comparison_chart(agentic, naive, field, title, percent)
    delta_cols = st.columns(4, gap="small")
    for col, (field, label, kind) in zip(delta_cols, [
        ("stockout_days", "Stockout-day difference", "integer"),
        ("fill_rate", "Fill-rate difference", "percent"),
        ("avg_inventory", "Average inventory difference", "integer"),
        ("lost_units", "Lost-sales difference", "integer"),
    ]):
        delta = float(agentic[field]) - float(naive[field])
        with col:
            st.metric(label, _fmt(delta, kind), help="Agentic policy minus naive policy. Negative is favourable for stockouts, inventory and lost sales; positive is favourable for fill rate.")
    by_item = pd.DataFrame(sim.get("by_item", []))
    if not by_item.empty:
        with st.expander("View product-level inventory simulation", expanded=False):
            st.dataframe(by_item, hide_index=True, use_container_width=True)
else:
    st.markdown('<div class="sp-insights-empty">Inventory simulation is not available in the evaluation snapshot.</div>', unsafe_allow_html=True)

# Agent quality and governance.
_section("Agent reliability & governance", "Measure issue detection and recommendation validation from injected Critic scenarios.")
if scen:
    scenario_cols = st.columns(5, gap="small")
    scenario_metrics = [
        ("Detection recall", scen.get("recall"), "Expected issues surfaced"),
        ("Detection precision", scen.get("precision"), "Flag quality"),
        ("Verdict match", scen.get("verdict_accuracy"), "Expected verdict agreement"),
        ("Grounding pass", scen.get("grounding_pass_rate"), "Grounded recommendation checks"),
        ("Scenarios", scen.get("n_scenarios"), "Injected test scenarios"),
    ]
    for col, (label, value, note) in zip(scenario_cols, scenario_metrics):
        shown = f"{value:.0%}" if isinstance(value, (int, float)) and label != "Scenarios" else (f"{int(value):,}" if value is not None else "—")
        _kpi(col, "✓", label, shown, note, "#0b9877", "#e7f7f2")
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

# Product drill-down using latest per-product PipelineResult objects.
_section("Product performance explorer", "Inspect forecast quality, risk confidence and inventory recommendation for an individual product.")
if all_results:
    item_ids = list(all_results.keys())
    labels = {item_id: f"{get_product(item_id).name} ({item_id})" for item_id in item_ids}
    selected_id = st.selectbox(
        "Choose a product", item_ids, format_func=lambda item: labels[item],
        key="insights_product",
    )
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
        st.markdown(f"**Recommendation:** {product_result.critic.recommendation.headline}")
        st.write(product_result.critic.explanation)
        st.write(f"**Critic verdict:** {product_result.critic.verdict.value}")
        if product_result.critic.issues:
            st.write("**Validation findings**")
            for issue in product_result.critic.issues:
                st.write(f"- {issue}")
        else:
            st.success("No Critic issues recorded for this product.")
else:
    st.caption("Run the pipeline to enable product-level insights.")

st.markdown(
    '<div class="sp-insights-help" style="margin-top:20px">Metrics are sourced from the latest '
    'pipeline results and the saved evaluation snapshot. Inventory inputs are simulated in this capstone.</div>',
    unsafe_allow_html=True,
)
