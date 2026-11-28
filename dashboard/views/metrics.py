"""Insights: business-facing forecast, inventory and agent-quality analytics."""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from dashboard.components.charts import metrics_comparison_figure
from dashboard.components.state import api, get_product, results

st.markdown("""
<style>

/* ===== Insights: Streamlit Deploy toolbar overlap fix ===== */

[data-testid="stMainBlockContainer"] {
    max-width: 100% !important;
    padding: 1.25rem 1.4rem 1.7rem !important;
}

@media (max-width: 850px) {
    [data-testid="stMainBlockContainer"] {
        padding: 1rem .9rem 1.5rem !important;
    }
}

.sp-insights-hero{display:flex;justify-content:space-between;align-items:center;gap:16px;padding:7px 0 12px;margin:0 0 12px;min-height:86px;border-bottom:1px solid #e2e8f0}
.sp-insights-eyebrow{display:block;overflow:visible;color:#2874f0;font-size:.66rem;line-height:1.45;font-weight:850;letter-spacing:.13em;text-transform:uppercase;margin:0 0 5px;padding-top:2px}
.sp-insights-title{color:#142238;font-size:1.65rem;line-height:1.1;font-weight:900;letter-spacing:-.04em}
.sp-insights-sub{color:#64748b;font-size:.8rem;margin-top:5px}
.sp-insights-tag{padding:6px 10px;border-radius:99px;background:#eff6ff;border:1px solid #dbeafe;color:#285b9a;font-size:.68rem;font-weight:800;white-space:nowrap}
.sp-insights-section{color:#17263d;font-size:1.02rem;font-weight:900;margin:18px 0 3px;letter-spacing:-.01em}
.sp-insights-help{color:#5f7188;font-size:.74rem;margin-bottom:9px}
.sp-insights-card{height:100%;padding:10px 11px;border:1px solid #e4eaf1;border-radius:12px;background:#fff;box-shadow:0 2px 8px rgba(18,40,75,.025)}
.sp-insights-cardhead{display:flex;align-items:center;gap:8px;margin-bottom:6px}
.sp-insights-icon{width:29px;height:29px;border-radius:9px;display:flex;align-items:center;justify-content:center;background:var(--soft,#f0f4f9);color:var(--accent,#2874f0);font-size:.95rem}
.sp-insights-label{color:#52647a;font-size:.7rem;font-weight:800}
.sp-insights-value{color:#263b55;font-size:1.18rem;font-weight:850;margin-top:2px}
.sp-insights-caption{color:#5f7188;font-size:.67rem;margin-top:3px}
.sp-insights-callout{padding:10px 12px;background:#f0f6ff;border:1px solid #dce8f8;border-radius:10px;color:#456184;font-size:.73rem;line-height:1.45}
.sp-insights-empty{padding:14px;border:1px dashed #cbd5e1;border-radius:11px;background:#f8fafc;color:#64748b;font-size:.76rem}
.sp-impact-card{min-height:132px;padding:11px 12px}
.sp-impact-chip{display:inline-flex;align-items:center;gap:6px;margin-top:8px;padding:5px 8px;border-radius:8px;font-size:.66rem;font-weight:800}
.sp-impact-chip span{font-weight:650}
.sp-insights-table-note{font-size:.67rem;color:#718096;margin-top:5px}
@media(max-width:850px){.sp-insights-hero{align-items:flex-start;flex-direction:column}.sp-insights-title{font-size:1.38rem}}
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
            f'<div class="sp-insights-card sp-impact-card">'
            f'<div class="sp-insights-cardhead">'
            f'<div class="sp-insights-icon" style="--accent:{accent};--soft:#f0f4f9">{icon}</div>'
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
            color=["#25845D", "#A9B8C9"],
            line=dict(color=["#1F704F", "#94A6BA"], width=0.6),
        ),
        text=[label(agentic_value), label(naive_value)],
        textposition="outside",
        textfont=dict(size=11, color="#344861"),
        cliponaxis=False,
        hovertemplate="%{y}<br>%{x:,.2f}<extra></extra>",
    ))
    fig.update_layout(
        height=188,
        margin=dict(l=8, r=58, t=7, b=30),
        bargap=0.48,
        showlegend=False,
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
        font=dict(family="Arial, sans-serif", size=10, color="#52647A"),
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
  <div class="sp-insights-tag">◉ Evaluation workspace</div>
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

product_count = len(all_results)
avg_selected_wape = (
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

_section("Executive overview", "A quick read of the latest product runs and available evaluation results.")
kpis = st.columns(4, gap="small")
_kpi(kpis[0], "▦", "Products analyzed", f"{product_count:,}", "Latest pipeline results")
_kpi(kpis[1], "◎", "Selected-model WAPE",
     _fmt(avg_selected_wape, "percent") if avg_selected_wape is not None else "—",
     "Average across latest runs" if avg_selected_wape is not None else "Run pipeline to calculate",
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
    st.caption(f"Evaluation snapshot · {generated or 'Timestamp not provided'} · Source: {ev.get('data_source', 'not reported')}")
else:
    st.markdown(
        '<div class="sp-insights-callout"><strong>Evaluation snapshot not available.</strong> '
        'Run <code>python scripts/run_evaluation.py</code> to generate hold-out accuracy, '
        'inventory simulation and Critic scenario evaluation.</div>',
        unsafe_allow_html=True,
    )

# Forecast intelligence: compact KPIs and a smaller model scorecard.
_section("Forecast intelligence", "Model accuracy and forecasting error metrics.")
if not frame.empty:
    metric_cols = ["mae", "rmse", "mape", "wape"]
    selected_rows = frame[frame["selected"]]
    selected_avg = selected_rows[metric_cols].mean() if not selected_rows.empty else frame[metric_cols].mean()
    metric_cards = st.columns(4, gap="small")
    metric_info = [
        ("◎", "Average WAPE", "wape", "percent", "#2874f0"),
        ("◈", "Average MAPE", "mape", "percent", "#805ad5"),
        ("⌁", "Average MAE", "mae", "number", "#0b9877"),
        ("▥", "Average RMSE", "rmse", "number", "#d97706"),
    ]
    for col, (icon, label, metric, kind, accent) in zip(metric_cards, metric_info):
        value = selected_avg.get(metric)
        shown = _fmt(value, kind) if value is not None else "—"
        _kpi(col, icon, label, shown, "Lower error is better", accent, "#f1f5f9")

    left, right = st.columns([1.4, 1], gap="medium")
    with left:
        st.markdown("**Model comparison**")
        summary = frame.groupby("model")[metric_cols].mean().sort_values("wape")
        st.dataframe(
            summary.style.format(
                {"mae": "{:.2f}", "rmse": "{:.2f}", "mape": "{:.1%}", "wape": "{:.1%}"},
                na_rep="—",
            ).highlight_min(subset=["mae", "rmse", "wape"], color="#e5f4eb"),
            use_container_width=True,
            height=min(240, 76 + 34 * len(summary)),
        )
        st.caption("Averages across latest available product runs. Lower error is better.")
    with right:
        st.markdown("**Forecast Agent selections**")
        selected_counts = pd.Series([r.forecast.model_used for r in all_results.values()]).value_counts()
        st.bar_chart(selected_counts, horizontal=True, height=145, color="#7897bd")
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
    _section("Out-of-sample model validation", "Performance on the seven days after the forecast origin, using M5 actuals.")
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
    "See the outcome first, then compare the agentic replenishment policy with the naive baseline."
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
    for col, (field, label, kind, lower_is_better, icon, accent) in zip(cards, available_specs):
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
        '<div style="font-size:.84rem;font-weight:850;color:#263b55;margin:14px 0 7px">'
        'Policy comparison</div>'
        '<div style="font-size:.69rem;color:#64748b;margin-bottom:8px">'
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
        with col:
            with st.container(border=True):
                st.markdown(
                    f'<div style="font-size:.78rem;font-weight:850;color:#263b55;margin-bottom:2px">{title}</div>',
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

# Product drill-down.
_section("Product performance explorer", "Inspect forecast quality, risk confidence and inventory recommendation for an individual product.")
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
    '<div class="sp-insights-help" style="margin-top:16px">Metrics are sourced from the latest '
    'pipeline results and the saved evaluation snapshot. Inventory inputs are simulated in this capstone.</div>',
    unsafe_allow_html=True,
)
