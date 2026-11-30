"""Orchestrate page: visual command centre for the existing four-agent LangGraph workflow."""
from __future__ import annotations

import html

import streamlit as st

from dashboard.components.state import (
    MAX_BATCH,
    all_items,
    demo_items,
    get_product,
    product_label,
    results,
    run_pipeline,
    selected_item,
    selected_result,
)

st.markdown("""
<style>
[data-testid="stMainBlockContainer"] { max-width:100% !important; padding:1.2rem 1.5rem 2rem !important; }
.sp-orch-hero { display:flex; align-items:center; justify-content:space-between; gap:16px; padding:4px 0 15px; border-bottom:1px solid #e2e8f0; margin-bottom:18px; }
.sp-orch-eyebrow { color:#2874f0; font-size:.68rem; font-weight:850; letter-spacing:.13em; text-transform:uppercase; margin-bottom:5px; }
.sp-orch-title { color:#122039; font-size:1.75rem; line-height:1.1; font-weight:900; letter-spacing:-.04em; }
.sp-orch-subtitle { color:#52647b; font-size:.84rem; margin-top:5px; }
.sp-orch-runpill { display:inline-flex; align-items:center; gap:7px; padding:7px 11px; background:#eaf8f0; color:#087a4b; border:1px solid #c6ecd7; border-radius:999px; font-size:.72rem; font-weight:800; white-space:nowrap; }
.sp-orch-dot { width:7px; height:7px; background:#16a36a; border-radius:50%; }
.sp-orch-section { color:#142238; font-size:.98rem; font-weight:850; margin:5px 0 3px; }
.sp-orch-muted { color:#64748b; font-size:.74rem; margin-bottom:10px; }
.sp-orch-product { display:flex; align-items:center; gap:12px; padding:13px 15px; background:#fff; border:1px solid #e1e8f0; border-radius:13px; box-shadow:0 3px 12px rgba(18,40,75,.035); margin-bottom:12px; }
.sp-orch-product-icon { width:39px; height:39px; display:flex; align-items:center; justify-content:center; border-radius:11px; background:#eaf1ff; color:#2874f0; font-size:1.2rem; }
.sp-orch-product-name { color:#142238; font-size:.94rem; font-weight:850; }
.sp-orch-product-meta { color:#64748b; font-size:.71rem; margin-top:2px; }
.sp-orch-product-code { margin-left:auto; color:#42617f; background:#f1f5f9; border:1px solid #e2e8f0; border-radius:7px; padding:4px 7px; font-size:.67rem; font-weight:750; }
.sp-orch-prep { display:flex; align-items:center; gap:12px; padding:10px 14px; margin:9px 0 12px; background:#fff; border:1px solid #e2e8f0; border-left:4px solid #64748b; border-radius:12px; box-shadow:0 3px 12px rgba(18,40,75,.035); }
.sp-orch-prep-icon { width:34px; height:34px; min-width:34px; display:flex; align-items:center; justify-content:center; border-radius:10px; background:#f1f5f9; font-size:1rem; }
.sp-orch-prep-title { color:#142238; font-size:.8rem; font-weight:850; }
.sp-orch-prep-sub { color:#64748b; font-size:.7rem; margin-top:1px; }
.sp-orch-prep-meta { margin-left:auto; display:flex; gap:6px; flex-wrap:wrap; justify-content:flex-end; }
.sp-agent-card { position:relative; display:flex; flex-direction:column; min-height:196px; height:100%; padding:13px 14px; border-radius:14px; background:#fff; border:1px solid #e2e8f0; border-top:3px solid var(--c); box-shadow:0 4px 14px rgba(18,40,75,.045); box-sizing:border-box; }
.sp-agent-step { position:absolute; top:11px; right:12px; color:var(--c); background:var(--soft); border-radius:999px; padding:2px 8px; font-size:.6rem; font-weight:900; }
.sp-agent-head { display:flex; align-items:center; gap:10px; margin-bottom:10px; padding-right:34px; }
.sp-agent-icon { width:40px; height:40px; min-width:40px; border-radius:11px; background:var(--soft); display:flex; align-items:center; justify-content:center; font-size:1.15rem; }
.sp-agent-name { color:#142238; font-size:.8rem; font-weight:850; line-height:1.2; }
.sp-agent-status { display:inline-flex; align-items:center; gap:5px; margin-top:4px; padding:2px 8px; border-radius:999px; background:var(--sbg); color:var(--s); font-size:.6rem; font-weight:850; }
.sp-agent-status i { width:6px; height:6px; border-radius:50%; background:var(--s); }
.sp-agent-label { color:#64748b; font-size:.62rem; font-weight:800; letter-spacing:.06em; text-transform:uppercase; }
.sp-agent-value { color:#142238; font-size:1.25rem; font-weight:900; line-height:1.2; margin-top:2px; }
.sp-agent-help { color:#52647b; font-size:.7rem; line-height:1.45; margin-top:3px; flex:1; }
.sp-agent-foot { border-top:1px solid #edf1f6; margin-top:10px; padding-top:8px; display:grid; grid-template-columns:1fr auto; align-items:center; gap:6px 8px; color:#52647b; font-size:.64rem; font-weight:700; }
.sp-agent-foot .sp-step-bar { grid-column:1 / -1; }
.sp-agent-arrow { display:flex; align-items:center; justify-content:center; height:196px; }
.sp-agent-arrow span { width:26px; height:26px; display:flex; align-items:center; justify-content:center; border-radius:50%; background:#fff; border:1px solid #dbe3ee; color:#64748b; font-size:.85rem; font-weight:900; box-shadow:0 2px 6px rgba(18,40,75,.06); }
.sp-kpi { display:flex; gap:12px; align-items:center; background:#fff; border:1px solid #e2e8f0; border-top:3px solid var(--c); border-radius:13px; padding:13px 14px; box-shadow:0 3px 12px rgba(18,40,75,.04); }
.sp-kpi-icon { width:40px; height:40px; min-width:40px; display:flex; align-items:center; justify-content:center; border-radius:11px; background:var(--soft); color:var(--c); font-size:1.1rem; font-weight:900; }
.sp-kpi-label { color:#64748b; font-size:.66rem; font-weight:800; letter-spacing:.06em; text-transform:uppercase; }
.sp-kpi-value { color:#142238; font-size:1.35rem; font-weight:900; line-height:1.2; margin-top:2px; }
.sp-kpi-help { color:#7a8aa0; font-size:.68rem; font-weight:600; margin-top:1px; }
.sp-outcome { display:flex; gap:14px; align-items:flex-start; margin:12px 0 16px; padding:15px 17px; background:linear-gradient(110deg,#ffffff,#f5f8ff); border:1px solid #dfe7f3; border-left:4px solid var(--c); border-radius:14px; box-shadow:0 4px 14px rgba(18,40,75,.04); }
.sp-outcome-icon { width:44px; height:44px; min-width:44px; display:flex; align-items:center; justify-content:center; border-radius:12px; background:var(--soft); font-size:1.3rem; }
.sp-outcome-tags { display:flex; flex-wrap:wrap; gap:6px; margin-bottom:6px; }
.sp-tag { padding:3px 9px; border-radius:999px; font-size:.62rem; font-weight:850; letter-spacing:.05em; background:var(--soft); color:var(--c); }
.sp-outcome-head { color:#142238; font-size:.95rem; font-weight:850; margin-bottom:4px; }
.sp-outcome-text { color:#3b4f6b; font-size:.79rem; line-height:1.6; }
.sp-panel { background:#fff; border:1px solid #e2e8f0; border-radius:14px; padding:14px 16px; box-shadow:0 3px 12px rgba(18,40,75,.035); }
.sp-panel-head { display:flex; justify-content:space-between; align-items:center; margin-bottom:6px; }
.sp-panel-title { color:#142238; font-size:.9rem; font-weight:850; }
.sp-panel-meta { color:#64748b; font-size:.68rem; font-weight:700; background:#f1f5f9; border-radius:999px; padding:3px 9px; }
.sp-step { position:relative; display:grid; grid-template-columns:28px 92px 1fr 88px; align-items:center; gap:10px; padding:7px 0; }
.sp-step:not(:last-child)::after { content:""; position:absolute; left:13px; top:31px; height:calc(100% - 22px); width:2px; background:#e3eaf4; }
.sp-step-dot { width:28px; height:28px; display:flex; align-items:center; justify-content:center; border-radius:50%; background:var(--soft); color:var(--c); border:2px solid var(--c); font-size:.62rem; font-weight:900; z-index:1; }
.sp-step-name { color:#23344d; font-size:.76rem; font-weight:800; }
.sp-step-bar { height:7px; background:#f1f5f9; border-radius:999px; overflow:hidden; }
.sp-step-bar span { display:block; height:100%; background:var(--c); border-radius:999px; opacity:.75; }
.sp-step-meta { text-align:right; color:#52647b; font-size:.68rem; font-weight:700; }
.sp-step-meta.err { color:#c2343e; }
.sp-callout { display:flex; gap:9px; align-items:flex-start; padding:10px 12px; margin-top:10px; border-radius:11px; font-size:.75rem; line-height:1.45; background:var(--soft); color:#2a3b55; border:1px solid var(--line); }
.sp-callout b { color:var(--c); }
@media(max-width:900px) { .sp-orch-title { font-size:1.4rem; } .sp-agent-card { min-height:180px; padding:10px; } }
</style>
""", unsafe_allow_html=True)


def _safe(value: object) -> str:
    return html.escape(str(value))


def _agent_card(step: str, title: str, icon: str, color: str, soft: str, status: str,
                label: str, value: str, helper: str, duration: str, share: float) -> None:
    """Agent card in the same style as the outcome KPIs: icon, status, result, timing."""
    done = status == "Completed"
    s_color, s_bg = ("#0b8a55", "#e6f7f0") if done else ("#64748b", "#f1f5f9")
    st.markdown(
        f'<div class="sp-agent-card" style="--c:{color};--soft:{soft};--s:{s_color};--sbg:{s_bg}">'
        f'<span class="sp-agent-step">{step}</span>'
        f'<div class="sp-agent-head"><div class="sp-agent-icon">{icon}</div><div>'
        f'<div class="sp-agent-name">{_safe(title)}</div>'
        f'<div class="sp-agent-status"><i></i>{_safe(status)}</div></div></div>'
        f'<div class="sp-agent-label">{_safe(label)}</div>'
        f'<div class="sp-agent-value">{_safe(value)}</div>'
        f'<div class="sp-agent-help">{_safe(helper)}</div>'
        f'<div class="sp-agent-foot"><span>Run time</span><span>{_safe(duration)}</span>'
        f'<div class="sp-step-bar" style="--c:{color}"><span style="width:{max(share, 0):.0f}%">'
        f'</span></div></div></div>',
        unsafe_allow_html=True,
    )


ARROW = '<div class="sp-agent-arrow"><span>›</span></div>'


def _prep_strip(meta: str) -> None:
    """Data-preparation banner above the agent cards."""
    st.markdown(
        '<div class="sp-orch-prep"><div class="sp-orch-prep-icon">🧹</div><div>'
        '<div class="sp-orch-prep-title">01 · Data preparation</div>'
        '<div class="sp-orch-prep-sub">Ingest history → clean observations → build forecast '
        f'features</div></div><div class="sp-orch-prep-meta">{meta}</div></div>',
        unsafe_allow_html=True,
    )


def _trace_for(result, node_names: tuple[str, ...]):
    return [entry for entry in result.trace if entry.node in node_names]


st.markdown("""
<div class="sp-orch-hero">
  <div>
    <div class="sp-orch-eyebrow">StockPilot AI · Workflow command centre</div>
    <div class="sp-orch-title">Orchestrate</div>
    <div class="sp-orch-subtitle">Coordinate forecasting, risk assessment, inventory planning and recommendation review.</div>
  </div>
  <div class="sp-orch-runpill"><span class="sp-orch-dot"></span> LangGraph workflow</div>
</div>
""", unsafe_allow_html=True)

item_id = selected_item()
if item_id:
    product = get_product(item_id)
    st.markdown(f"""
    <div class="sp-orch-product">
      <div class="sp-orch-product-icon">▦</div>
      <div><div class="sp-orch-product-name">{_safe(product.name)}</div>
      <div class="sp-orch-product-meta">{_safe(product.department)} · Selected product</div></div>
      <div class="sp-orch-product-code">{_safe(item_id)}</div>
    </div>
    """, unsafe_allow_html=True)
else:
    st.info("Choose a product from the sidebar controls to begin.")

# Batch execution control: the planner picks exactly which products to run.
# Single-item runs use "Run item" in the sidebar.
PICK_KEY = "orch_products"
options = all_items()
if PICK_KEY not in st.session_state:
    st.session_state[PICK_KEY] = demo_items()[:MAX_BATCH]


def _set_selection(ids: list[str]) -> None:
    st.session_state[PICK_KEY] = ids[:MAX_BATCH]


picked = st.multiselect(
    "Products to run",
    options,
    key=PICK_KEY,
    format_func=product_label,
    max_selections=MAX_BATCH,
    placeholder="Search by product name or code ...",
    help=f"Up to {MAX_BATCH} products per run from the dashboard. Use POST /jobs or "
         "scripts/run_pipeline.py for larger batches.",
)
run_col, demo_col, clear_col, note_col = st.columns([1.6, 1, 0.7, 2.7],
                                                    vertical_alignment="center")
with run_col:
    if st.button(f"Run pipeline for {len(picked)} product{'s' if len(picked) != 1 else ''}",
                 type="primary", use_container_width=True, disabled=not picked,
                 key="orch_run_products"):
        run_pipeline(list(picked))
        st.rerun()
demo_col.button(f"Demo products ({len(demo_items())})", use_container_width=True,
                on_click=_set_selection, args=(demo_items(),), key="orch_pick_demo")
clear_col.button("Clear", use_container_width=True, on_click=_set_selection, args=([],),
                 key="orch_pick_clear")
note_col.caption(f"{len(options):,} products available · each runs Forecast, Risk, Inventory "
                 f"Planning and Critic (max {MAX_BATCH} per run).")

result = selected_result()
all_results = results()

st.markdown('<div class="sp-orch-section">Agent execution flow</div>', unsafe_allow_html=True)
st.markdown('<div class="sp-orch-muted">Real pipeline sequence · data preparation feeds the four specialist agents</div>', unsafe_allow_html=True)

if result:
    prep_entries = _trace_for(result, ("ingest", "clean", "features"))
    forecast_entries = _trace_for(result, ("forecast",))
    risk_entries = _trace_for(result, ("risk",))
    inventory_entries = _trace_for(result, ("inventory",))
    critic_entries = _trace_for(result, ("critic",))
    prep_ms = sum(t.duration_ms for t in prep_entries)
    _prep_strip(
        f'<span class="sp-tag" style="--c:#52647b;--soft:#f1f5f9">{len(prep_entries)} stages</span>'
        f'<span class="sp-tag" style="--c:#0b8a55;--soft:#e6f7f0">{prep_ms / 1000:.2f} s</span>'
    )
    fc_, rk_, iv_, cr_ = result.forecast, result.risk, result.inventory, result.critic
    cards = [
        ("02", "Forecast Agent", "📈", "#2874f0", "#eaf1ff", forecast_entries, "Selected model",
         fc_.model_used.upper(), f"{fc_.total_forecast:,.0f} units over the next {fc_.horizon} days"),
        ("03", "Risk & Uncertainty", "🛡️", "#8b5cf6", "#f2edff", risk_entries, "Risk level",
         rk_.risk_level.value, f"{rk_.confidence_score:.0f}/100 confidence · "
         f"{rk_.recent_anomaly_count} recent anomalies"),
        ("04", "Inventory Planning", "📦", "#0b9b78", "#e6f7f2", inventory_entries, "Action",
         iv_.action.value, f"{iv_.reorder_qty:,} units · {iv_.days_of_cover:.1f} days of cover"),
        ("05", "Critic & Approval", "🧐", "#d97706", "#fff4e5", critic_entries, "Verdict",
         cr_.verdict.value.replace("_", " "),
         f"{len(cr_.issues)} finding{'' if len(cr_.issues) == 1 else 's'} · "
         + ("grounding passed" if cr_.grounding_passed else "grounding failed")),
    ]
    agent_ms = [sum(t.duration_ms for t in card[5]) for card in cards]
    longest = max(agent_ms) or 1
    cols = st.columns([1, .1, 1, .1, 1, .1, 1], gap="small")
    for index, (step, title, icon, color, soft, entries, label, value, helper) in enumerate(cards):
        with cols[index * 2]:
            _agent_card(step, title, icon, color, soft, "Completed" if entries else "Not run",
                        label, value, helper,
                        f"{agent_ms[index] / 1000:.2f} s" if entries else "—",
                        agent_ms[index] / longest * 100)
        if index < 3:
            cols[index * 2 + 1].markdown(ARROW, unsafe_allow_html=True)

    st.markdown('<div class="sp-orch-section" style="margin-top:20px">Latest workflow outcome</div>', unsafe_allow_html=True)
    fc, risk, inv, critic = result.forecast, result.risk, result.inventory, result.critic
    rec = critic.recommendation
    kpis = st.columns(4, gap="small")
    kpi_values = [
        ("Forecast volume", f"{fc.total_forecast:,.0f} units", f"Next {fc.horizon} days · {fc.model_used}", "📈", "#2874f0", "#eaf1ff"),
        ("Risk confidence", f"{risk.confidence_score:.0f}/100", f"{risk.risk_level.value.title()} risk", "🛡️", "#8b5cf6", "#f2edff"),
        ("Reorder quantity", f"{inv.reorder_qty:,} units", f"{inv.action.value} · {inv.days_of_cover:.1f} days of cover", "📦", "#0b9b78", "#e6f7f2"),
        ("Order value", f"${inv.order_value:,.2f}", "Simulated unit costs", "💵", "#d97706", "#fff4e5"),
    ]
    for col, (label, value, helper, icon, color, soft) in zip(kpis, kpi_values, strict=True):
        col.markdown(
            f'<div class="sp-kpi" style="--c:{color};--soft:{soft}"><div class="sp-kpi-icon">{icon}</div>'
            f'<div><div class="sp-kpi-label">{label}</div><div class="sp-kpi-value">{_safe(value)}</div>'
            f'<div class="sp-kpi-help">{_safe(helper)}</div></div></div>',
            unsafe_allow_html=True,
        )

    action_style = {"HOLD": ("⏸️", "#0b9b78", "#e6f7f2"), "REORDER": ("🛒", "#2874f0", "#eaf1ff"),
                    "EXPEDITE": ("🚚", "#c2343e", "#fdecec")}
    verdict_style = {"APPROVED": ("#0b8a55", "#e6f7f0"), "APPROVED_WITH_WARNINGS": ("#b7791f", "#fff4e5"),
                     "NEEDS_REVISION": ("#b7791f", "#fff4e5"), "NEEDS_HUMAN_REVIEW": ("#c2343e", "#fdecec")}
    a_icon, a_color, a_soft = action_style.get(rec.action.value, ("📋", "#2874f0", "#eaf1ff"))
    v_color, v_soft = verdict_style.get(critic.verdict.value, ("#52647b", "#f1f5f9"))
    st.markdown(
        f'<div class="sp-outcome" style="--c:{a_color};--soft:{a_soft}">'
        f'<div class="sp-outcome-icon">{a_icon}</div><div>'
        f'<div class="sp-outcome-tags"><span class="sp-tag">{rec.action.value}</span>'
        f'<span class="sp-tag" style="--c:{v_color};--soft:{v_soft}">{critic.verdict.value.replace("_", " ")}</span>'
        f'<span class="sp-tag" style="--c:#52647b;--soft:#f1f5f9">{rec.risk_level.value} RISK</span></div>'
        f'<div class="sp-outcome-head">{_safe(rec.headline)}</div>'
        f'<div class="sp-outcome-text">{_safe(critic.explanation)}</div></div></div>',
        unsafe_allow_html=True,
    )

    left, right = st.columns([1.35, 1], gap="large")
    with left:
        if result.trace:
            step_color = {"forecast": ("#2874f0", "#eaf1ff"), "risk": ("#8b5cf6", "#f2edff"),
                          "inventory": ("#0b9b78", "#e6f7f2"), "critic": ("#d97706", "#fff4e5")}
            longest = max(e.duration_ms for e in result.trace) or 1
            total = sum(e.duration_ms for e in result.trace) / 1000
            rows = ""
            for entry in result.trace:
                color, soft = step_color.get(entry.node, ("#64748b", "#f1f5f9"))
                ok = entry.status == "success"
                width = max(entry.duration_ms / longest * 100, 2)
                rows += (
                    f'<div class="sp-step" style="--c:{color};--soft:{soft}">'
                    f'<div class="sp-step-dot">{entry.step:02}</div>'
                    f'<div class="sp-step-name">{_safe(entry.node.replace("_", " ").title())}</div>'
                    f'<div class="sp-step-bar"><span style="width:{width:.0f}%"></span></div>'
                    f'<div class="sp-step-meta{"" if ok else " err"}">'
                    f'{entry.duration_ms:,.0f} ms {"✓" if ok else "✗"}</div></div>'
                )
            st.markdown(
                f'<div class="sp-panel"><div class="sp-panel-head"><span class="sp-panel-title">'
                f'Execution timeline</span><span class="sp-panel-meta">{len(result.trace)} steps · '
                f'{total:.1f} s total</span></div>{rows}</div>',
                unsafe_allow_html=True,
            )
        else:
            st.caption("No trace entries were recorded for this run.")
    with right, st.container(border=True):
        st.markdown('<div class="sp-panel-title">Next actions</div>'
                    '<div class="sp-kpi-help" style="margin:3px 0 8px">Review the Critic\'s '
                    'findings and record the planner decision.</div>', unsafe_allow_html=True)
        st.page_link("views/critic.py", label="Open human review", icon=":material/rule:")
        st.page_link("views/trace.py", label="Explore full agent trace", icon=":material/account_tree:")
        if result.revision_count:
            st.markdown(
                '<div class="sp-callout" style="--c:#b7791f;--soft:#fff8eb;--line:#f6deb0">🔁'
                f'<div><b>Forecast revised {result.revision_count}×</b> after Critic feedback; '
                f'final model: {_safe(fc.model_used)}.</div></div>', unsafe_allow_html=True)
        if rec.requires_human_review:
            st.markdown(
                '<div class="sp-callout" style="--c:#c2343e;--soft:#fff5f5;--line:#f8d4d6">👤'
                '<div><b>Human approval required</b> before this recommendation becomes a '
                'final decision.</div></div>', unsafe_allow_html=True)
        else:
            st.markdown(
                '<div class="sp-callout" style="--c:#0b8a55;--soft:#f0fbf6;--line:#c9eedb">✅'
                '<div><b>Ready for approval.</b> The Critic found no blocking issues.</div></div>',
                unsafe_allow_html=True)
else:
    _prep_strip('<span class="sp-tag" style="--c:#52647b;--soft:#f1f5f9">Awaiting run</span>')
    cols = st.columns([1, .1, 1, .1, 1, .1, 1], gap="small")
    placeholders = [
        ("02", "Forecast Agent", "📈", "#2874f0", "#eaf1ff", "Model & forecast",
         "Demand model selection and 7-day forecast"),
        ("03", "Risk & Uncertainty", "🛡️", "#8b5cf6", "#f2edff", "Risk signals",
         "Confidence scoring and anomaly detection"),
        ("04", "Inventory Planning", "📦", "#0b9b78", "#e6f7f2", "Replenishment",
         "Safety stock, reorder point and quantity"),
        ("05", "Critic & Approval", "🧐", "#d97706", "#fff4e5", "Decision checks",
         "14 validation rules and recommendation review"),
    ]
    for index, (step, title, icon, color, soft, label, helper) in enumerate(placeholders):
        with cols[index * 2]:
            _agent_card(step, title, icon, color, soft, "Awaiting run", label, "—", helper, "—", 0)
        if index < 3:
            cols[index * 2 + 1].markdown(ARROW, unsafe_allow_html=True)
    st.info("Select a product and run the workflow to populate live agent outputs, timings and the execution timeline.")
    st.caption(f"{len(all_results)} product result(s) currently available in this session. Run the pipeline for the required number of products.")
