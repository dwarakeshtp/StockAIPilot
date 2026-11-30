"""Critic Agent & Human Approval — decision workspace."""

from __future__ import annotations

import html
import re

import pandas as pd
import streamlit as st

from dashboard.components.api_client import ApiError
from dashboard.components.copilot import render_copilot
from dashboard.components.formatting import (
    SEVERITY_ICONS,
    action_badge,
    risk_badge,
    verdict_badge,
)
from dashboard.components.state import (
    ITEM_KEY,
    api,
    get_product,
    product_label,
    selected_result,
)
from src.orchestration.decisions import DecisionType

VERDICT_ORDER = {"NEEDS_HUMAN_REVIEW": 0, "APPROVED_WITH_WARNINGS": 1, "APPROVED": 2}
BULK_REASON = "Approved from the inbox (Critic verdict allowed bulk approval)"


def _rich(text: str) -> str:
    """HTML-escape ``text`` but keep ``**bold**`` and ``code`` markdown."""
    safe = html.escape(str(text).strip().removeprefix("- ").removeprefix("* "))
    safe = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", safe)
    return re.sub(r"`(.+?)`", r"<code>\1</code>", safe)


def _reason_card(title: str, lines: list[str], *, variant: str = "",
                 chips: list[tuple[str, str]] | None = None, bullets: bool = False) -> None:
    """Numbered reasoning card in the same style as the agent reasoning sections."""
    chip_html = "".join(f'<span class="cr-chip {cls}">{html.escape(label)}</span>'
                        for label, cls in chips or [])
    rows = "".join(
        f'<div class="cr-step"><span class="cr-num">{"•" if bullets else f"{i:02d}"}</span>'
        f'<div>{_rich(line)}</div></div>'
        for i, line in enumerate((ln for ln in lines if str(ln).strip()), 1)
    )
    st.markdown(
        f'<div class="cr-card {variant}"><div class="cr-card-head">'
        f'<span class="cr-card-title">{html.escape(title)}</span>'
        f'<span class="cr-chips">{chip_html}</span></div>{rows}</div>',
        unsafe_allow_html=True,
    )


def _open_item(item_id: str) -> None:
    """Callback: select ``item_id`` for detailed review (runs before the rerun)."""
    st.session_state[ITEM_KEY] = item_id


def _render_inbox(recs: list[dict]) -> None:
    """Pending recommendations, riskiest first, with bulk approval of clean ones."""
    pending = [r for r in recs if r["decision"] == "PENDING"]
    st.markdown('<div class="ra-title">Approval inbox</div>'
                f'<div class="ra-sub">{len(pending)} pending of {len(recs)} recommendations · '
                'items needing human review are listed first.</div>', unsafe_allow_html=True)
    if not pending:
        st.success("Nothing is waiting for a decision.", icon=":material/task_alt:")
        return
    pending.sort(key=lambda r: (VERDICT_ORDER.get(r["verdict"], 3),
                                -(r["stockout_probability"] or 0)))
    frame = pd.DataFrame([{
        "approve": False, "product": r["product_name"], "item_id": r["item_id"],
        "verdict": r["verdict"], "action": r["action"], "quantity": r["quantity"],
        "order_value": r["order_value"], "risk": r["risk_level"],
        "stockout_probability": r["stockout_probability"],
    } for r in pending])
    edited = st.data_editor(
        frame, hide_index=True, use_container_width=True, key="inbox_editor",
        disabled=[c for c in frame.columns if c != "approve"],
        column_config={
            "approve": st.column_config.CheckboxColumn(
                "Approve", help="Bulk approval is limited to recommendations the Critic "
                                "approved. NEEDS_HUMAN_REVIEW items must be reviewed one by one."),
            "order_value": st.column_config.NumberColumn("Order value", format="$%.2f"),
            "stockout_probability": st.column_config.ProgressColumn(
                "Stockout risk", min_value=0.0, max_value=1.0, format="percent"),
        },
    )
    run_ids = {r["item_id"]: r["run_id"] for r in pending}
    picked = edited[edited["approve"]]
    blocked = picked[picked["verdict"] == "NEEDS_HUMAN_REVIEW"]
    approve_col, pick_col, open_col = st.columns([1.2, 2, 0.8], vertical_alignment="bottom")
    if approve_col.button(f"Approve selected ({len(picked)})", type="primary",
                          disabled=picked.empty, use_container_width=True):
        if not blocked.empty:
            st.error("Open these items for individual review instead of bulk approval: "
                     + ", ".join(blocked["product"]))
        else:
            failed = []
            for item_id in picked["item_id"]:
                try:
                    api().record_decision(run_ids[item_id], DecisionType.APPROVED, BULK_REASON)
                except ApiError as exc:
                    failed.append(f"{item_id}: {exc.detail}")
            for message in failed:
                st.error(message)
            if not failed:
                st.rerun()
    choice = pick_col.selectbox("Review one item in detail", list(run_ids),
                                format_func=product_label, key="inbox_pick")
    open_col.button("Open", on_click=_open_item, args=(choice,), use_container_width=True)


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
    .cr-card{background:#fff;border:1px solid #e3eaf4;border-radius:12px;padding:10px 14px;margin:8px 0 4px}
    .cr-card-head{display:flex;align-items:center;justify-content:space-between;gap:8px;
      flex-wrap:wrap;padding-bottom:7px;margin-bottom:3px;border-bottom:1px solid #edf1f6}
    .cr-card-title{font-size:.86rem;font-weight:850;color:#142238}
    .cr-chips{display:flex;gap:6px;flex-wrap:wrap}
    .cr-chip{padding:3px 8px;border-radius:6px;font-size:10px;font-weight:800;letter-spacing:.3px;
      background:#eaf1ff;color:#286ff0}
    .cr-chip.ok{background:#e6f7f0;color:#0b8a55}.cr-chip.bad{background:#fdecec;color:#c2343e}
    .cr-step{display:flex;align-items:flex-start;gap:8px;padding:6px 0;border-bottom:1px solid #edf1f6;
      color:#344861;font-size:.79rem;line-height:1.45}
    .cr-step:last-child{border-bottom:0}
    .cr-num{display:flex;align-items:center;justify-content:center;width:22px;height:22px;min-width:22px;
      border-radius:6px;background:#eaf1ff;color:#286ff0;font-size:10px;font-weight:900}
    .cr-card.risk .cr-num{background:#fff4e5;color:#c57b13}
    .cr-card.risk{border-left:3px solid #e8a33d}
    .cr-card.explain{border-left:3px solid #286ff0}
    @media(max-width:750px){.ra-product{align-items:flex-start}.ra-product-name{font-size:17px}}
    </style>
    """,
    unsafe_allow_html=True,
)

recommendations = api().recommendations()
_render_inbox(recommendations)
st.divider()

result = selected_result()
if result is None:
    st.info("No agent results for this item yet. Use **Run item** or **Run all** in the sidebar.")
    st.stop()
current_decision = next((r for r in recommendations if r["run_id"] == result.run_id
                         and r["decision"] != "PENDING"), None)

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
    paragraphs = [p for p in re.split(r"\n+", critic.explanation) if p.strip()]
    _reason_card(
        "Grounded recommendation explanation", paragraphs, variant="explain",
        chips=[(f"Source · {critic.explanation_source}", ""),
               ("Grounding passed", "ok") if critic.grounding_passed
               else ("Grounding failed", "bad")],
    )
    if not critic.grounding_passed:
        detail = next((step.removeprefix("Fallback detail: ") for step in critic.reasoning
                       if step.startswith("Fallback detail: ")), "")
        st.warning("The LLM explanation failed validation, so a template explanation is "
                   f"shown instead. {detail}")
    if result.revision_count:
        st.success(
            f"The Critic requested {result.revision_count} forecast revision(s). "
            f"The final forecast model is {result.forecast.model_used}.",
            icon=":material/autorenew:",
        )
    if rec.key_risks:
        _reason_card("Key risks to consider", rec.key_risks, variant="risk",
                     chips=[(f"{len(rec.key_risks)} risk(s)", "")], bullets=True)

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
    _reason_card("How the Critic reached its verdict", critic.reasoning,
                 chips=[(f"{len(critic.reasoning)} step(s)", "")])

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
st.markdown('<div class="ra-title">Ask the Planner Copilot</div>'
            '<div class="ra-sub">Questions are answered by one tool call on the stored agent '
            'results; numbers are checked before an answer is shown.</div>',
            unsafe_allow_html=True)
render_copilot(result.item_id, key="review_copilot")
st.markdown("")

if current_decision is not None:
    st.info(f"This recommendation was already **{current_decision['decision']}** "
            f"(final quantity {current_decision['final_qty']}). Re-run the item to get a new "
            "recommendation to decide on.", icon=":material/lock:")
else:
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
