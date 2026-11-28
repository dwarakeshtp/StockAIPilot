"""Critic Agent & Human Approval — decision workspace."""

from __future__ import annotations

import html
import pandas as pd
import streamlit as st

from dashboard.components.api_client import ApiError
from dashboard.components.formatting import (
    SEVERITY_ICONS, action_badge, risk_badge, verdict_badge,
)
from dashboard.components.state import api, get_product, product_label, selected_result
from src.orchestration.decisions import DecisionType


st.markdown(
    """
    <style>
    .ra-product{display:flex;align-items:center;gap:15px;padding:16px 20px;margin-bottom:18px;
      background:linear-gradient(110deg,#fff,#f4f8ff);border:1px solid #e2e9f4;
      border-left:4px solid #286ff0;border-radius:15px;box-shadow:0 4px 15px #12284b0a}
    .ra-product-icon{width:52px;height:52px;min-width:52px;display:flex;align-items:center;
      justify-content:center;background:#eaf1ff;border-radius:13px;font-size:25px}
    .ra-eyebrow{font-size:10px;font-weight:850;letter-spacing:1.35px;color:#286ff0}
    .ra-product-name{font-size:19px;font-weight:850;color:#101b30;margin-top:2px}
    .ra-meta{display:flex;flex-wrap:wrap;gap:7px;margin-top:7px}
    .ra-meta span{padding:4px 9px;background:#edf3fc;color:#425875;border-radius:6px;
      font-size:11px;font-weight:700}
    .ra-profile{font-size:12px;color:#718096;margin-top:7px;line-height:1.5}
    .ra-title{font-size:1.08rem;font-weight:900;letter-spacing:-.025em;color:#142238}
    .ra-sub{font-size:.74rem;color:#8290a4;font-weight:600;margin-top:3px}
    .ra-panel{background:#fff;border:1px solid #e4eaf3;border-radius:15px;
      padding:15px 17px;box-shadow:0 3px 12px #12284b08;height:100%}
    .ra-panel-label{color:#718096;font-size:10px;font-weight:850;letter-spacing:.8px}
    .ra-panel-value{color:#142238;font-size:1.25rem;font-weight:900;margin-top:7px}
    .ra-explanation{background:linear-gradient(110deg,#f1f6ff,#fbfdff);border:1px solid #dce8fb;
      border-radius:13px;padding:14px 16px;color:#344861;font-size:.84rem;line-height:1.65}
    .ra-issue{padding:11px 13px;margin:7px 0;border:1px solid #e6ebf3;border-radius:11px;
      background:#fff;font-size:.8rem;line-height:1.5}
    .ra-issue strong{color:#142238}
    div[data-testid="stDataFrame"]{border:1px solid #e5eaf2;border-radius:12px;overflow:hidden}
    div[data-testid="stForm"]{background:#fff;border:1px solid #e2e9f4;border-radius:15px;padding:17px}
    .ra-decision-note{font-size:12px;color:#65758b;line-height:1.55;margin-bottom:10px}
    @media(max-width:750px){.ra-product{align-items:flex-start}.ra-product-name{font-size:17px}}
    </style>
    """,
    unsafe_allow_html=True,
)

result = selected_result()
if result is None:
    st.info("No agent results for this item yet. Use **Run item** or **Run all** in the sidebar.")
    st.stop()

critic = result.critic
rec = critic.recommendation
product = get_product(result.item_id)
safe_name = html.escape(product.name)
safe_id = html.escape(product.item_id)
safe_dept = html.escape(product.department)
safe_unit = html.escape(product.unit)
safe_profile = html.escape(product.profile_note or "Product profile information unavailable")

st.markdown(
    f"""
    <div class="ra-product">
      <div class="ra-product-icon">🛒</div>
      <div>
        <div class="ra-eyebrow">CURRENT PRODUCT · DECISION WORKSPACE</div>
        <div class="ra-product-name">{safe_name}</div>
        <div class="ra-meta"><span>{safe_dept}</span><span>Sold per {safe_unit}</span>
          <span>{safe_id}</span></div>
        <div class="ra-profile">{safe_profile}</div>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown('<div class="ra-title">Review &amp; approval</div>'
            '<div class="ra-sub">Validate the AI recommendation, inspect findings and record the planner decision.</div>',
            unsafe_allow_html=True)
st.markdown("")

# Executive recommendation panel.
with st.container(border=True):
    status_cols = st.columns([1.3, 1.3, 1.2, 3.5], vertical_alignment="center")
    with status_cols[0]:
        verdict_badge(critic.verdict)
    with status_cols[1]:
        action_badge(rec.action)
    with status_cols[2]:
        risk_badge(rec.risk_level)
    with status_cols[3]:
        st.caption(f"Run ID · {result.run_id}")
    st.markdown(f"### {rec.headline}")
    st.write(rec.rationale)

    m1, m2, m3 = st.columns(3)
    with m1:
        st.markdown(
            f'<div class="ra-panel"><div class="ra-panel-label">RECOMMENDED QUANTITY</div>'
            f'<div class="ra-panel-value">{rec.quantity:,} units</div></div>',
            unsafe_allow_html=True,
        )
    with m2:
        st.markdown(
            f'<div class="ra-panel"><div class="ra-panel-label">ORDER VALUE</div>'
            f'<div class="ra-panel-value">${rec.order_value:,.2f}</div></div>',
            unsafe_allow_html=True,
        )
    with m3:
        st.markdown(
            f'<div class="ra-panel"><div class="ra-panel-label">AI CONFIDENCE</div>'
            f'<div class="ra-panel-value">{rec.confidence_score:.0f}/100</div></div>',
            unsafe_allow_html=True,
        )
    st.markdown("")
    st.markdown("**Grounded recommendation explanation**")
    st.markdown(critic.explanation, unsafe_allow_html=False)
    st.caption(f"Explanation source: {critic.explanation_source}")
    if not critic.grounding_passed:
        st.warning(
            "The generated explanation did not pass grounding validation. "
            f"Unsupported numbers: {', '.join(critic.ungrounded_numbers[:5])}. "
            "A template explanation was used instead."
        )
    if result.revision_count:
        st.success(
            f"The Critic requested {result.revision_count} forecast revision(s). "
            f"The final forecast model is {result.forecast.model_used}.",
            icon=":material/autorenew:",
        )
    if rec.key_risks:
        st.markdown("**Key risks to consider**")
        for item in rec.key_risks:
            st.markdown(f"- {item}")

# Validation section with severity overview.
st.markdown("")
st.markdown('<div class="ra-title">Validation &amp; control checks</div>'
            '<div class="ra-sub">Findings raised by the Critic Agent across its validation rules.</div>',
            unsafe_allow_html=True)
counts = critic.issue_counts
severity_cols = st.columns(3)
for col, severity, color in zip(
    severity_cols, ("CRITICAL", "WARNING", "INFO"), ("#dc454f", "#c57b13", "#286ff0"),
    strict=True,
):
    with col:
        st.markdown(
            f'<div class="ra-panel"><div class="ra-panel-label" style="color:{color}">'
            f'{severity} FINDINGS</div><div class="ra-panel-value">{counts[severity]}</div></div>',
            unsafe_allow_html=True,
        )

if critic.issues:
    for issue in critic.issues:
        hint = f" · Suggested revision: {issue.revision_hint.value}" if issue.revision_hint else ""
        st.markdown(
            f'<div class="ra-issue">{SEVERITY_ICONS[issue.severity]} '
            f'<strong>{html.escape(issue.severity)}</strong> · '
            f'<code>{html.escape(issue.rule)}</code> · {html.escape(issue.agent)}<br>'
            f'{html.escape(issue.message)}{html.escape(hint)}</div>',
            unsafe_allow_html=True,
        )
else:
    st.success("All configured validation checks passed. No findings were raised.")

with st.expander("Critic reasoning and validation context", expanded=False):
    for step in critic.reasoning:
        st.markdown(f"- {step}")

# Human decision form: preserves the existing DecisionType and API contract.
st.markdown("")
st.markdown('<div class="ra-title">Planner decision</div>'
            '<div class="ra-sub">Your decision is recorded separately from the AI recommendation.</div>',
            unsafe_allow_html=True)
st.markdown(
    '<div class="ra-decision-note">Choose whether to approve, modify or reject the proposed '
    'replenishment. A reason is required for modified or rejected decisions.</div>',
    unsafe_allow_html=True,
)
with st.form("decision"):
    choice = st.radio("Decision", [d.value for d in DecisionType], horizontal=True)
    qty = st.number_input(
        "Final quantity (only used when MODIFIED)",
        min_value=0,
        value=int(rec.quantity),
        step=max(result.inventory.params.pack_size, 1),
        help=f"Recommended: {rec.quantity} units. APPROVED keeps it, REJECTED sets it to 0.",
    )
    reason = st.text_area(
        "Decision reason",
        placeholder="e.g. Supplier confirmed a shorter lead time",
        help="Optional for APPROVED; required for MODIFIED and REJECTED.",
    )
    reviewer = st.text_input("Reviewer", value="planner")
    submitted = st.form_submit_button("Submit planner decision", type="primary",
                                      use_container_width=True)
    if submitted:
        try:
            decision = api().record_decision(
                result.run_id, DecisionType(choice), reason.strip(),
                final_qty=int(qty), reviewer=reviewer or "planner",
            )
            st.success(
                f"Recorded {decision.decision.value} for "
                f"{product_label(decision.item_id)} (final quantity {decision.final_qty})."
            )
        except ApiError as exc:
            st.error(f"Decision not recorded: {exc.detail}")

# Decision audit trail and purchase-order export.
history = api().decisions()
st.markdown("")
st.markdown('<div class="ra-title">Decision history</div>'
            '<div class="ra-sub">Audit trail of planner decisions recorded by StockPilot.</div>',
            unsafe_allow_html=True)
if history:
    df = pd.DataFrame([d.model_dump(mode="json") for d in history])
    df.insert(0, "product", df["item_id"].map(lambda i: get_product(i).name))
    columns = [
        "decided_at", "product", "item_id", "recommended_action", "recommended_qty",
        "verdict", "decision", "final_qty", "reason", "reviewer",
    ]
    st.dataframe(df[columns].iloc[::-1], hide_index=True, use_container_width=True)

    po_csv = api().po_draft_csv()
    if len(po_csv.strip().splitlines()) > 1:
        st.download_button(
            "Download approved purchase-order draft (CSV)",
            po_csv,
            file_name="po_draft.csv",
            mime="text/csv",
        )
else:
    st.caption("No planner decisions have been recorded yet.")
