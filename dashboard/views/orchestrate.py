"""Orchestrate page: visual command centre for the existing four-agent LangGraph workflow."""
from __future__ import annotations

import html
import streamlit as st

from dashboard.components.state import (
    demo_items, get_product, results, run_pipeline, selected_item, selected_result,
)

# The page follows the real graph: data preparation -> Forecast -> Risk -> Inventory -> Critic.
# No agent execution or backend behaviour is reimplemented here.
st.markdown("""
<style>
[data-testid="stMainBlockContainer"] {
    max-width: 100% !important;
    padding: 1.2rem 1.5rem 2rem !important;
}
.sp-orch-hero {
    display:flex; align-items:center; justify-content:space-between; gap:16px;
    padding:4px 0 15px; border-bottom:1px solid #e2e8f0; margin-bottom:18px;
}
.sp-orch-eyebrow {
    color:#2874f0; font-size:.68rem; font-weight:850; letter-spacing:.13em;
    text-transform:uppercase; margin-bottom:5px;
}
.sp-orch-title {
    color:#122039; font-size:1.75rem; line-height:1.1; font-weight:900;
    letter-spacing:-.04em;
}
.sp-orch-subtitle { color:#52647b; font-size:.84rem; margin-top:5px; }
.sp-orch-runpill {
    display:inline-flex; align-items:center; gap:7px; padding:7px 11px;
    background:#eaf8f0; color:#087a4b; border:1px solid #c6ecd7;
    border-radius:999px; font-size:.72rem; font-weight:800; white-space:nowrap;
}
.sp-orch-dot { width:7px; height:7px; background:#16a36a; border-radius:50%; }
.sp-orch-section {
    color:#142238; font-size:.98rem; font-weight:850; margin:5px 0 3px;
}
.sp-orch-muted { color:#64748b; font-size:.74rem; margin-bottom:10px; }
.sp-orch-product {
    display:flex; align-items:center; gap:12px; padding:13px 15px;
    background:#fff; border:1px solid #e1e8f0; border-radius:13px;
    box-shadow:0 3px 12px rgba(18,40,75,.035); margin-bottom:12px;
}
.sp-orch-product-icon {
    width:39px; height:39px; display:flex; align-items:center; justify-content:center;
    border-radius:11px; background:#eaf1ff; color:#2874f0; font-size:1.2rem;
}
.sp-orch-product-name { color:#142238; font-size:.94rem; font-weight:850; }
.sp-orch-product-meta { color:#64748b; font-size:.71rem; margin-top:2px; }
.sp-orch-product-code {
    margin-left:auto; color:#42617f; background:#f1f5f9; border:1px solid #e2e8f0;
    border-radius:7px; padding:4px 7px; font-size:.67rem; font-weight:750;
}
.sp-orch-prep {
    padding:9px 12px; border-radius:10px; background:#f1f6ff;
    border:1px solid #d9e7ff; color:#315b91; font-size:.73rem;
    font-weight:700; margin:9px 0 12px;
}
.sp-orch-prep span { color:#64748b; font-weight:500; }
.sp-agent-card {
    min-height:170px; height:100%; padding:12px 11px; border-radius:13px;
    background:#fff; border:1px solid #dfe7f1; border-top:3px solid var(--agent);
    box-shadow:0 4px 13px rgba(18,40,75,.045); box-sizing:border-box;
}
.sp-agent-head { display:flex; align-items:center; gap:8px; margin-bottom:9px; }
.sp-agent-icon {
    width:32px; height:32px; border-radius:10px; background:var(--soft);
    display:flex; align-items:center; justify-content:center; font-size:1rem;
}
.sp-agent-name { color:#142238; font-size:.76rem; font-weight:850; line-height:1.2; }
.sp-agent-status {
    display:inline-flex; align-items:center; gap:5px; margin-top:5px;
    color:var(--status); font-size:.63rem; font-weight:800;
}
.sp-agent-status i { width:6px; height:6px; border-radius:50%; background:var(--status); }
.sp-agent-output { color:#40536d; font-size:.71rem; line-height:1.45; min-height:48px; }
.sp-agent-foot {
    border-top:1px solid #edf1f6; margin-top:9px; padding-top:7px;
    display:flex; justify-content:space-between; gap:5px;
    color:#718096; font-size:.63rem;
}
.sp-agent-arrow {
    color:#8aa0ba; text-align:center; font-size:1.15rem; font-weight:900;
    padding-top:57px;
}
.sp-kpi {
    background:#fff; border:1px solid #e2e8f0; border-radius:13px;
    padding:13px 14px; min-height:86px; box-shadow:0 3px 12px rgba(18,40,75,.035);
}
.sp-kpi-label { color:#64748b; font-size:.70rem; font-weight:700; }
.sp-kpi-value { color:#142238; font-size:1.3rem; font-weight:900; margin-top:5px; }
.sp-outcome {
    background:linear-gradient(110deg,#eef5ff,#f5f3ff);
    border:1px solid #dce7fa; border-radius:13px; padding:13px 15px;
    color:#293e5c; font-size:.79rem; line-height:1.55;
}
.sp-outcome strong { color:#142238; }
.sp-trace-row {
    display:flex; align-items:center; gap:9px; padding:8px 0;
    border-bottom:1px solid #edf1f6;
}
.sp-trace-node {
    width:25px; height:25px; display:flex; align-items:center; justify-content:center;
    border-radius:8px; background:#eaf1ff; color:#2874f0; font-size:.7rem; font-weight:900;
}
.sp-trace-name { color:#23344d; font-size:.74rem; font-weight:750; }
.sp-trace-meta { color:#718096; font-size:.66rem; margin-left:auto; }
@media(max-width:900px) {
    .sp-orch-title { font-size:1.4rem; }
    .sp-agent-card { min-height:150px; padding:9px; }
}
</style>
""", unsafe_allow_html=True)


def _safe(value: object) -> str:
    return html.escape(str(value))


def _agent_card(title: str, icon: str, color: str, soft: str, status: str,
                output: str, duration: str, detail: str) -> None:
    st.markdown(
        f"""
        <div class="sp-agent-card" style="--agent:{color};--soft:{soft};--status:{'#0b9660' if status == 'Completed' else '#8794a7'}">
          <div class="sp-agent-head">
            <div class="sp-agent-icon">{icon}</div>
            <div>
              <div class="sp-agent-name">{title}</div>
              <div class="sp-agent-status"><i></i>{status}</div>
            </div>
          </div>
          <div class="sp-agent-output">{output}</div>
          <div class="sp-agent-foot"><span>{detail}</span><span>{duration}</span></div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _trace_for(result, node_names: tuple[str, ...]):
    return [entry for entry in result.trace if entry.node in node_names]


st.markdown(
    """
    <div class="sp-orch-hero">
      <div>
        <div class="sp-orch-eyebrow">StockPilot AI · Workflow command centre</div>
        <div class="sp-orch-title">Orchestrate</div>
        <div class="sp-orch-subtitle">Coordinate forecasting, risk assessment, inventory planning and recommendation review.</div>
      </div>
      <div class="sp-orch-runpill"><span class="sp-orch-dot"></span> LangGraph workflow</div>
    </div>
    """,
    unsafe_allow_html=True,
)

item_id = selected_item()
if item_id:
    product = get_product(item_id)
    st.markdown(
        f"""
        <div class="sp-orch-product">
          <div class="sp-orch-product-icon">▦</div>
          <div>
            <div class="sp-orch-product-name">{_safe(product.name)}</div>
            <div class="sp-orch-product-meta">{_safe(product.department)} · Selected product</div>
          </div>
          <div class="sp-orch-product-code">{_safe(item_id)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
else:
    st.info("Choose a product from the sidebar controls to begin.")

run_left, run_right, run_note = st.columns([1.05, 1.05, 1.5], vertical_alignment="center")
with run_left:
    if st.button("▶  Run selected product", type="primary", use_container_width=True,
                 disabled=not item_id, key="orch_run_selected"):
        run_pipeline([item_id])
        st.rerun()
with run_right:
    if st.button("▦  Run demo portfolio", use_container_width=True,
                 key="orch_run_portfolio"):
        run_pipeline(demo_items())
        st.rerun()
with run_note:
    st.caption("Runs the existing four-agent workflow. Portfolio mode processes the 12 demo items.")

result = selected_result()
all_results = results()

st.markdown('<div class="sp-orch-section">Agent execution flow</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="sp-orch-muted">Real pipeline sequence · data preparation feeds the four specialist agents</div>',
    unsafe_allow_html=True,
)

if result:
    prep_entries = _trace_for(result, ("ingest", "clean", "features"))
    forecast_entries = _trace_for(result, ("forecast",))
    risk_entries = _trace_for(result, ("risk",))
    inventory_entries = _trace_for(result, ("inventory",))
    critic_entries = _trace_for(result, ("critic",))

    prep_ms = sum(t.duration_ms for t in prep_entries)
    st.markdown(
        f'<div class="sp-orch-prep">01&nbsp; DATA PREPARATION &nbsp;·&nbsp; '
        f'{len(prep_entries)} stages &nbsp;·&nbsp; {prep_ms / 1000:.2f}s '
        f'<span> — ingest history, clean observations and build forecast features</span></div>',
        unsafe_allow_html=True,
    )

    forecast_output = (
        f"<strong>{_safe(result.forecast.model_used.upper())}</strong> selected · "
        f"{result.forecast.total_forecast:,.0f} units forecast · "
        f"{result.forecast.horizon}-day horizon"
    )
    risk_output = (
        f"<strong>{_safe(result.risk.risk_level.value)}</strong> risk · "
        f"{result.risk.confidence_score:.0f}/100 confidence · "
        f"{result.risk.recent_anomaly_count} recent anomalies"
    )
    inventory_output = (
        f"<strong>{_safe(result.inventory.action.value)}</strong> · "
        f"{result.inventory.reorder_qty:,} units · "
        f"{result.inventory.days_of_cover:.1f} days cover"
    )
    critic_output = (
        f"<strong>{_safe(result.critic.verdict.value.replace('_', ' '))}</strong> · "
        f"{len(result.critic.issues)} validation findings · "
        f"{'Grounding passed' if result.critic.grounding_passed else 'Grounding check failed'}"
    )
    cards = [
        ("Forecast Agent", "◈", "#2874f0", "#eaf1ff", forecast_entries,
         forecast_output, "Demand model", "02"),
        ("Risk & Uncertainty", "⬡", "#8b5cf6", "#f2edff", risk_entries,
         risk_output, "Confidence & anomalies", "03"),
        ("Inventory Planning", "▤", "#0b9b78", "#e6f7f2", inventory_entries,
         inventory_output, "Replenishment policy", "04"),
        ("Critic & Approval", "✓", "#d97706", "#fff4e5", critic_entries,
         critic_output, "Validation & review", "05"),
    ]
    cols = st.columns([1, .12, 1, .12, 1, .12, 1], gap="small")
    for index, (title, icon, color, soft, entries, output, detail, step) in enumerate(cards):
        col_index = index * 2
        with cols[col_index]:
            duration = f"{sum(t.duration_ms for t in entries) / 1000:.2f}s" if entries else "—"
            _agent_card(title, icon, color, soft,
                        "Completed" if entries else "Not run",
                        output, duration, detail)
        if index < 3:
            with cols[col_index + 1]:
                st.markdown('<div class="sp-agent-arrow">›</div>', unsafe_allow_html=True)

    st.markdown('<div class="sp-orch-section" style="margin-top:20px">Latest workflow outcome</div>',
                unsafe_allow_html=True)
    kpis = st.columns(4, gap="small")
    kpi_values = [
        ("Forecast volume", f"{result.forecast.total_forecast:,.0f} units"),
        ("Risk confidence", f"{result.risk.confidence_score:.0f}/100"),
        ("Reorder quantity", f"{result.inventory.reorder_qty:,} units"),
        ("Order value", f"${result.inventory.order_value:,.2f}"),
    ]
    for col, (label, value) in zip(kpis, kpi_values):
        with col:
            st.markdown(
                f'<div class="sp-kpi"><div class="sp-kpi-label">{label}</div>'
                f'<div class="sp-kpi-value">{value}</div></div>',
                unsafe_allow_html=True,
            )

    st.markdown(
        f'<div class="sp-outcome"><strong>{_safe(result.critic.recommendation.headline)}</strong><br>'
        f'{_safe(result.critic.explanation)}</div>',
        unsafe_allow_html=True,
    )

    left, right = st.columns([1.25, 1], gap="large")
    with left:
        st.markdown("**Execution timeline**")
        if result.trace:
            for entry in result.trace:
                label = entry.node.replace("_", " ").title()
                st.markdown(
                    f'<div class="sp-trace-row"><div class="sp-trace-node">{entry.step:02}</div>'
                    f'<div class="sp-trace-name">{_safe(label)}</div>'
                    f'<div class="sp-trace-meta">{entry.duration_ms:,.0f} ms · {_safe(entry.status)}</div></div>',
                    unsafe_allow_html=True,
                )
        else:
            st.caption("No trace entries were recorded for this run.")
    with right:
        st.markdown("**Next actions**")
        st.caption("Review the Critic's validation findings and record the planner decision.")
        st.page_link("views/critic.py", label="Open human review", icon=":material/rule:")
        st.page_link("views/trace.py", label="Explore full agent trace", icon=":material/account_tree:")
        if result.revision_count:
            st.warning(f"Forecast revised {result.revision_count} time(s) after Critic feedback.")
        if result.critic.recommendation.requires_human_review:
            st.info("Human approval is required before treating this recommendation as a final decision.")
else:
    st.markdown(
        """
        <div class="sp-orch-prep">01&nbsp; DATA PREPARATION &nbsp;·&nbsp;
        <span>History ingestion → cleaning → feature engineering</span></div>
        """,
        unsafe_allow_html=True,
    )
    cols = st.columns([1, .12, 1, .12, 1, .12, 1], gap="small")
    placeholders = [
        ("Forecast Agent", "◈", "#2874f0", "#eaf1ff", "Demand model selection and 7-day forecast", "Model & forecast"),
        ("Risk & Uncertainty", "⬡", "#8b5cf6", "#f2edff", "Confidence scoring and anomaly detection", "Risk signals"),
        ("Inventory Planning", "▤", "#0b9b78", "#e6f7f2", "Safety stock, reorder point and quantity", "Replenishment"),
        ("Critic & Approval", "✓", "#d97706", "#fff4e5", "13 validation rules and recommendation review", "Decision checks"),
    ]
    for index, (title, icon, color, soft, output, detail) in enumerate(placeholders):
        with cols[index * 2]:
            _agent_card(title, icon, color, soft, "Awaiting run", output, "—", detail)
        if index < 3:
            with cols[index * 2 + 1]:
                st.markdown('<div class="sp-agent-arrow">›</div>', unsafe_allow_html=True)
    st.info("Select a product and run the workflow to populate live agent outputs, timings and the execution timeline.")

    prior_runs = len(all_results)
    st.caption(f"{prior_runs} product result(s) currently available in this session. Run the demo portfolio to analyze all demo products.")
