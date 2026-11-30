"""Execution Trace — business-friendly LangGraph observability workspace."""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any

import streamlit as st

from dashboard.components.cards import reason_card
from dashboard.components.charts import AGENT_STYLES, format_duration, trace_timeline_figure
from dashboard.components.state import get_product, selected_result, what_if_results

TRACE_DIR = Path("outputs/traces")


def _short(value: Any, limit: int = 150) -> str:
    rendered = json.dumps(value, ensure_ascii=False, default=str) if isinstance(value, (dict, list)) else str(value)
    return rendered if len(rendered) <= limit else rendered[: limit - 1] + "…"


def _highlights(payload: dict[str, Any], limit: int = 4) -> list[tuple[str, str]]:
    preferred = (
        "status", "action", "verdict", "risk_level", "model_used", "quantity",
        "reorder_qty", "confidence_score", "forecast_horizon", "message",
        "summary", "recommendation", "result",
    )
    keys = [key for key in preferred if key in payload]
    keys += [key for key in payload if key not in keys]
    return [(str(key).replace("_", " ").title(), _short(payload[key])) for key in keys[:limit]]


def _render_preview(title: str, payload: dict[str, Any], icon: str) -> None:
    if not payload:
        st.caption(f"{icon} {title}: no summary fields were recorded.")
        return
    reason_card(f"{icon} {title}", _highlights(payload), bullets=True)


def _history_files() -> list[Path]:
    if not TRACE_DIR.exists():
        return []
    return sorted(TRACE_DIR.glob("*.json"), key=lambda path: path.stat().st_mtime, reverse=True)


st.markdown(
    """
    <style>
    .tr-product{display:flex;align-items:center;gap:15px;padding:16px 20px;margin-bottom:18px;
      background:linear-gradient(110deg,#fff,#f4f8ff);border:1px solid #e2e9f4;
      border-left:4px solid #286ff0;border-radius:15px;box-shadow:0 4px 15px #12284b0a}
    .tr-product-icon{width:50px;height:50px;min-width:50px;display:flex;align-items:center;
      justify-content:center;background:#eaf1ff;border-radius:13px;font-size:24px}
    .tr-eyebrow{font-size:10px;font-weight:850;letter-spacing:1.35px;color:#286ff0}
    .tr-product-name{font-size:19px;font-weight:850;color:#101b30;margin-top:2px}
    .tr-product-meta{display:flex;flex-wrap:wrap;gap:7px;margin-top:7px}
    .tr-product-meta span{padding:4px 9px;background:#edf3fc;color:#425875;border-radius:6px;font-size:11px;font-weight:700}
    .tr-product-profile{font-size:12px;color:#718096;margin-top:7px}
    .tr-hero{padding:15px 19px;margin-bottom:17px;background:linear-gradient(110deg,#fff,#f6f9ff);border:1px solid #e2e9f4;border-radius:14px}
    .tr-title{font-size:1.7rem;font-weight:900;letter-spacing:-.04em;color:#101b30}
    .tr-sub{font-size:.8rem;color:#718096;margin-top:4px}
    .tr-kpi{height:100%;min-height:106px;padding:13px 14px;background:#fff;border:1px solid #e4eaf3;border-top:3px solid var(--accent);border-radius:14px;box-shadow:0 3px 12px #12284b08}
    .tr-kpi-label{font-size:10px;font-weight:850;letter-spacing:.6px;color:#718096}
    .tr-kpi-value{font-size:1.45rem;font-weight:900;color:#142238;margin-top:8px}
    .tr-kpi-help{font-size:10px;color:#8290a4;margin-top:4px}
    .tr-section{font-size:1.02rem;font-weight:850;color:#142238;letter-spacing:-.02em}
    .tr-note{font-size:.72rem;color:#8290a4;margin-top:3px}
    div[data-testid="stPlotlyChart"]{background:#fff;border:1px solid #e5eaf2;border-radius:15px;padding:8px;box-shadow:0 3px 12px #12284b08}
    div[data-testid="stExpander"]{border:1px solid #e4eaf3;border-radius:12px;background:#fff}
    .tr-flow{display:flex;flex-wrap:wrap;align-items:stretch;row-gap:14px;margin:12px 0 8px}
    .tr-step{flex:1 1 0;min-width:124px;padding:14px 14px 13px;background:#fff;
      border:1px solid #e4eaf3;border-top:3px solid var(--c);border-radius:13px;
      box-shadow:0 2px 10px #12284b08}
    .tr-step-top{display:flex;align-items:center;justify-content:space-between;margin-bottom:10px}
    .tr-step-no{font-size:10px;font-weight:850;letter-spacing:.8px;color:#9aa6b7}
    .tr-step-ok{width:22px;height:22px;border-radius:50%;display:grid;place-items:center;
      font-size:12px;font-weight:900;color:var(--c);background:color-mix(in srgb,var(--c) 14%,#fff)}
    .tr-step-name{font-size:13.5px;font-weight:850;color:#142238;line-height:1.2}
    .tr-step-time{font-size:11.5px;color:#64748b;font-weight:650;margin-top:3px}
    .tr-step-llm{display:inline-block;margin-top:6px;font-size:10px;font-weight:800;color:#b45309;
      background:#fff4e5;border-radius:999px;padding:2px 8px}
    .tr-step-err{border-color:#f5c7cb;background:#fdecee}
    .tr-step-err .tr-step-ok{color:#c0313b;background:#fbd9dc}
    .tr-link{flex:0 0 22px;height:2px;background:#d6dee9;position:relative;align-self:center}
    .tr-link::after{content:"";position:absolute;right:-1px;top:-3px;border:4px solid transparent;
      border-left:6px solid #d6dee9;border-right:0}
    .tr-loop{flex:0 0 auto;align-self:center;margin:0 10px;font-size:10.5px;font-weight:850;color:#b45309;
      background:#fff4e5;border:1px dashed #f6dcb1;border-radius:999px;padding:5px 11px}
    .tr-chips{display:flex;flex-wrap:wrap;gap:8px;margin:4px 0 2px}
    .tr-chip{font-size:11.5px;color:#425875;background:#fff;border:1px solid #e2e9f4;
      border-radius:999px;padding:4px 11px}
    .tr-chip b{color:#142238}
    .tr-chip code{font-size:11px;background:transparent;color:#2457a7;padding:0}
    </style>
    """,
    unsafe_allow_html=True,
)

# Do not call require_result(): it renders the legacy product heading and duplicates
# the business-focused product card below.
result = selected_result()
if result is None:
    st.info("No agent results for this item yet. Use **Run item** or **Run all** in the sidebar.")
    st.stop()

product = get_product(result.item_id)
safe_name = html.escape(product.name)
safe_department = html.escape(product.department)
safe_unit = html.escape(product.unit)
safe_profile = html.escape(product.profile_note or "Demand and inventory workflow trace")

st.markdown(
    f"""
    <div class="tr-product">
      <div class="tr-product-icon">📦</div>
      <div>
        <div class="tr-eyebrow">PRODUCT CONTEXT · WORKFLOW OBSERVABILITY</div>
        <div class="tr-product-name">{safe_name}</div>
        <div class="tr-product-meta"><span>{safe_department}</span><span>Sold per {safe_unit}</span></div>
        <div class="tr-product-profile">{safe_profile}</div>
      </div>
    </div>
    <div class="tr-hero">
      <div class="tr-eyebrow">LANGGRAPH / EXECUTION MONITORING</div>
      <div class="tr-title">Execution trace</div>
      <div class="tr-sub">Understand what each agent received, what it produced and how the workflow progressed.</div>
    </div>
    """,
    unsafe_allow_html=True,
)

options = {"Latest pipeline run": result}
if result.item_id in what_if_results():
    options["Latest what-if run"] = what_if_results()[result.item_id]
run_label = st.radio("Execution", list(options), horizontal=True) if len(options) > 1 else "Latest pipeline run"
run = options[run_label]
trace = run.trace

total_ms = sum(entry.duration_ms for entry in trace)
success_count = sum(entry.status == "success" for entry in trace)
error_count = sum(entry.status == "error" for entry in trace)
warning_count = sum(bool(entry.error) or entry.status != "success" for entry in trace)
llm_count = sum(bool(entry.llm_provider) for entry in trace)

kpis = [
    ("WORKFLOW STEPS", str(len(trace)), "Recorded agent activities", "#2874F0", "🔵"),
    ("COMPLETED", str(success_count), "Steps completed successfully", "#18A66A", "🟢"),
    ("ATTENTION", str(warning_count), "Warnings or unsuccessful steps", "#D99A22", "🟡"),
    ("ERRORS", str(error_count), "Steps marked as errors", "#DC4B55", "🔴"),
    ("TOTAL DURATION", f"{total_ms / 1000:.2f}s", f"{llm_count} step{'' if llm_count == 1 else 's'} used an LLM provider", "#2874F0", "🔵"),
]
cols = st.columns(5, gap="medium")
for col, (label, value, helper, accent, symbol) in zip(cols, kpis, strict=True):
    with col:
        st.markdown(
            f'<div class="tr-kpi" style="--accent:{accent}"><div class="tr-kpi-label">{symbol} {label}</div>'
            f'<div class="tr-kpi-value">{value}</div><div class="tr-kpi-help">{helper}</div></div>',
            unsafe_allow_html=True,
        )

st.markdown("")
llm_steps = [e for e in trace if e.llm_provider]
st.markdown(
    '<div class="tr-chips">'
    f'<span class="tr-chip">Run <code>{html.escape(run.run_id)}</code></span>'
    f'<span class="tr-chip">Created <b>{run.created_at:%Y-%m-%d %H:%M}</b> UTC</span>'
    f'<span class="tr-chip">Forecast revisions <b>{run.revision_count}</b></span>'
    f'<span class="tr-chip">LLM <b>{html.escape(llm_steps[0].llm_provider) if llm_steps else "template only"}</b></span>'
    '</div>', unsafe_allow_html=True)

# Flow strip: every step in order, coloured by agent; a repeated node marks the Critic loop.
chips, seen_nodes = [], set()
for i, entry in enumerate(trace):
    name, color = AGENT_STYLES.get(entry.agent, (entry.agent, "#64748b"))
    if entry.node in seen_nodes and entry.node == "forecast":
        chips.append('<span class="tr-loop">↺ Critic asked for a revision</span>')
    elif i:
        chips.append('<span class="tr-link"></span>')
    seen_nodes.add(entry.node)
    ok = entry.status == "success"
    llm = (f'<span class="tr-step-llm">LLM · {html.escape(entry.llm_provider)}</span>'
           if entry.llm_provider else "")
    chips.append(
        f'<div class="tr-step{"" if ok else " tr-step-err"}" style="--c:{color}" title="{html.escape(name)}">'
        f'<div class="tr-step-top"><span class="tr-step-no">STEP {entry.step:02d}</span>'
        f'<span class="tr-step-ok">{"✓" if ok else "✖"}</span></div>'
        f'<div class="tr-step-name">{html.escape(entry.node.replace("_", " ").title())}</div>'
        f'<div class="tr-step-time">{format_duration(entry.duration_ms)}</div>{llm}</div>')
st.markdown("")
st.markdown('<div class="tr-section">Workflow</div><div class="tr-note">Each step in the order it ran, '
            'coloured by agent.</div>', unsafe_allow_html=True)
st.markdown(f'<div class="tr-flow">{"".join(chips)}</div>', unsafe_allow_html=True)
st.markdown("")
st.markdown('<div class="tr-section">Workflow timeline</div><div class="tr-note">How long each step took '
            '(seconds and share of the run). Model fitting and the LLM write-up usually dominate.</div>',
            unsafe_allow_html=True)
if trace:
    st.plotly_chart(trace_timeline_figure(trace), use_container_width=True,
                    config={"displayModeBar": False, "responsive": True})
else:
    st.info("No execution steps were recorded for this run.")

st.markdown("")
st.markdown('<div class="tr-section">Step-by-step inspection</div><div class="tr-note">Start with quick summaries, compare inputs and outputs, or inspect the full technical payload.</div>', unsafe_allow_html=True)
view_mode = st.segmented_control("View mode", ["Summary", "Detailed", "Technical"],
                                default="Summary", key="trace_view_mode")
control_left, control_right = st.columns([1, 5], vertical_alignment="center")
with control_left:
    if st.button("Expand all" if not st.session_state.get("trace_expand_all", False) else "Collapse all",
                 use_container_width=True):
        st.session_state["trace_expand_all"] = not st.session_state.get("trace_expand_all", False)
        st.rerun()
with control_right:
    st.caption("Summary shows highlights by default · Detailed compares Input → Output · Technical exposes raw JSON.")
expand_all = st.session_state.get("trace_expand_all", False)

for entry in trace:
    status_icon = "✅" if entry.status == "success" else "❌"
    provider = f" · LLM: {entry.llm_provider}" if entry.llm_provider else ""
    agent_name = AGENT_STYLES.get(entry.agent, (entry.agent.replace("_", " ").title(), ""))[0]
    title = (f"{status_icon}  Step {entry.step} · **{entry.node.replace('_', ' ').title()}** · "
             f"{agent_name} · {format_duration(entry.duration_ms)}{provider}")
    expanded = expand_all or (view_mode != "Summary" and entry.status == "error")
    with st.expander(title, expanded=expanded):
        if view_mode == "Summary":
            st.markdown("**Quick summary**")
            inp, out = st.columns(2, gap="medium")
            with inp:
                _render_preview("Input highlights", entry.input_summary, "↘")
            with out:
                _render_preview("Output highlights", entry.output_summary, "↗")
            if entry.error:
                st.error(entry.error)
            if entry.reasoning:
                with st.popover("View agent reasoning"):
                    reason_card("Agent reasoning", entry.reasoning)
        elif view_mode == "Detailed":
            left, right = st.columns(2, gap="medium")
            with left:
                if entry.input_summary:
                    reason_card("Input → received", [
                        (str(key).replace("_", " ").title(), _short(value, 350))
                        for key, value in entry.input_summary.items()], bullets=True)
                else:
                    st.caption("No input summary recorded.")
            with right:
                if entry.output_summary:
                    reason_card("Output → produced", [
                        (str(key).replace("_", " ").title(), _short(value, 350))
                        for key, value in entry.output_summary.items()], bullets=True)
                else:
                    st.caption("No output summary recorded.")
            if entry.reasoning:
                reason_card("Agent reasoning", entry.reasoning)
            if entry.error:
                st.error(entry.error)
        else:
            st.markdown("**Technical execution details**")
            st.caption(f"Agent: {entry.agent} · Provider: {entry.llm_provider or 'Not recorded'}")
            left, right = st.columns(2, gap="medium")
            with left:
                st.markdown("**Input JSON**")
                st.json(entry.input_summary, expanded=True)
            with right:
                st.markdown("**Output JSON**")
                st.json(entry.output_summary, expanded=True)
            if entry.reasoning:
                reason_card("Reasoning trace", entry.reasoning)
            if entry.error:
                st.error(entry.error)
        st.caption(f"Started {entry.started_at} · Finished {entry.finished_at}")

st.markdown("")
st.markdown('<div class="tr-section">Previous traces</div><div class="tr-note">Browse locally persisted trace records from earlier executions.</div>', unsafe_allow_html=True)
history_files = _history_files()
if history_files:
    labels = [f"{path.name} · {path.stat().st_size / 1024:.1f} KB" for path in history_files]
    selected_file_label = st.selectbox("Saved trace", labels, key="previous_trace_file")
    selected_file = history_files[labels.index(selected_file_label)]
    try:
        historical_text = selected_file.read_text(encoding="utf-8")
        historical_payload = json.loads(historical_text)
        st.caption(f"Saved file: {selected_file.name}")
        st.caption(f"{len(historical_payload)} recorded step(s)" if isinstance(historical_payload, list)
                   else f"Stored fields: {', '.join(list(historical_payload)[:8])}" if isinstance(historical_payload, dict)
                   else "Saved trace record")
        with st.expander("Preview previous trace", expanded=False):
            st.json(historical_payload, expanded=False)
        st.download_button("Download selected previous trace", historical_text,
                           file_name=selected_file.name, mime="application/json")
    except (OSError, json.JSONDecodeError) as exc:
        st.warning(f"Could not read this saved trace: {exc}")
else:
    st.info("No previous trace files were found in outputs/traces/. Historical browsing will populate as trace JSON files are persisted.")

if run.trace_path and Path(run.trace_path).exists():
    trace_json = Path(run.trace_path).read_text(encoding="utf-8")
    download_name = Path(run.trace_path).name
else:
    trace_json = json.dumps([entry.model_dump(mode="json") for entry in trace], indent=2)
    download_name = f"{run.run_id}.json"

st.markdown("")
st.download_button("Download current execution trace (JSON)", trace_json,
                   file_name=download_name, mime="application/json", type="primary")
