"""Critic Agent & Human Approval — decision workspace."""

from __future__ import annotations

import html
import re

import pandas as pd
import streamlit as st

from dashboard.components.api_client import ApiError
from dashboard.components.cards import page_hero, reason_card
from dashboard.components.copilot import render_copilot
from dashboard.components.formatting import model_label
from dashboard.components.state import (
    ITEM_KEY,
    api,
    get_product,
    product_label,
    selected_result,
)
from src.orchestration.decisions import DecisionType
from src.utils.clock import fmt_ist

VERDICT_ORDER = {"NEEDS_HUMAN_REVIEW": 0, "APPROVED_WITH_WARNINGS": 1, "APPROVED": 2}
FLASH_KEY = "inbox_flash"
BULK_REASON = "Approved from the inbox (Critic verdict allowed bulk approval)"

# (table label, text colour, soft background, border) - colours carry meaning only.
VERDICTS = {
    "NEEDS_HUMAN_REVIEW": ("🔴 Human review", "#c0313b", "#fdecee", "#f5c7cb"),
    "NEEDS_REVISION": ("🟣 Revision", "#6b46c1", "#f1edff", "#dccff7"),
    "APPROVED_WITH_WARNINGS": ("🟠 With warnings", "#a35f06", "#fff4e5", "#f6dcb1"),
    "APPROVED": ("🟢 Approved", "#0f7a4d", "#e7f6ef", "#c9ead9"),
}
ACTIONS = {"HOLD": ("#159b62", "#e7f6ef"), "REORDER": ("#286ff0", "#eaf1ff"),
           "EXPEDITE": ("#dc454f", "#fdecee")}
RISKS = {"LOW": ("#0f7a4d", "#e7f6ef"), "MEDIUM": ("#a35f06", "#fff4e5"),
         "HIGH": ("#c0313b", "#fdecee")}
SEVERITIES = {"CRITICAL": ("✖", "#c0313b", "#fdecee"), "WARNING": ("▲", "#a35f06", "#fff4e5"),
              "INFO": ("ℹ", "#286ff0", "#eaf1ff")}
DECISION_LABELS = {"APPROVED": "✅ Approve", "MODIFIED": "✏️ Modify quantity",
                   "REJECTED": "⛔ Reject"}
DECISION_ICONS = {"APPROVED": "✅", "MODIFIED": "✏️", "REJECTED": "⛔"}


def _pill(text: str, color: str, soft: str) -> str:
    return (f'<span class="ra-pill" style="color:{color};background:{soft}">'
            f'{html.escape(text)}</span>')


def _open_item(item_id: str) -> None:
    """Callback: select ``item_id`` for detailed review (runs before the rerun)."""
    st.session_state[ITEM_KEY] = item_id


def _render_inbox(recs: list[dict]) -> None:
    """Pending recommendations, riskiest first, with bulk approval of clean ones."""
    pending = [r for r in recs if r["decision"] == "PENDING"]
    st.markdown('<div class="ra-title">Approval inbox</div>'
                f'<div class="ra-sub">{len(pending)} pending of {len(recs)} recommendations · '
                'items needing human review are listed first.</div>', unsafe_allow_html=True)
    counts = {v: sum(r["verdict"] == v for r in pending) for v in VERDICTS}
    value = sum(float(r["order_value"] or 0) for r in pending)
    chips = "".join(
        f'<div class="ra-chip" style="--c:{c};--s:{soft};--b:{border}"><b>{counts[v]}</b>'
        f'{html.escape(label.split(" ", 1)[1])}</div>'
        for v, (label, c, soft, border) in VERDICTS.items() if counts[v])
    st.markdown(f'<div class="ra-chips">{chips}<div class="ra-chip ra-chip-plain"><b>'
                f'${value:,.0f}</b>pending order value</div></div>', unsafe_allow_html=True)
    flash = st.session_state.pop(FLASH_KEY, None)
    if flash:
        approved, skipped, failed = flash
        if approved:
            st.success(f"Approved {len(approved)}: {', '.join(approved)}.",
                       icon=":material/task_alt:")
        if skipped:
            st.info(f"Skipped {len(skipped)} needing human review: {', '.join(skipped)}.",
                    icon=":material/person:")
        for message in failed:
            st.error(f"Not approved · {message}")
    if not pending:
        st.success("Nothing is waiting for a decision.", icon=":material/task_alt:")
        return
    pending.sort(key=lambda r: (VERDICT_ORDER.get(r["verdict"], 3),
                                -(r["stockout_probability"] or 0)))
    frame = pd.DataFrame([{
        "approve": False, "product": r["product_name"], "item_id": r["item_id"],
        "critic": VERDICTS.get(r["verdict"], (r["verdict"],))[0], "verdict": r["verdict"],
        "action": r["action"], "quantity": r["quantity"], "order_value": r["order_value"],
        "risk": r["risk_level"].title(), "stockout_probability": r["stockout_probability"],
    } for r in pending])
    edited = st.data_editor(
        frame, hide_index=True, use_container_width=True, key="inbox_editor",
        disabled=[c for c in frame.columns if c != "approve"],
        column_order=["approve", "product", "critic", "action", "quantity", "order_value",
                      "risk", "stockout_probability", "item_id"],
        column_config={
            "approve": st.column_config.CheckboxColumn(
                "Approve", width="small",
                help="Bulk approval is limited to recommendations the Critic approved. "
                     "Items needing human review must be opened one by one."),
            "product": st.column_config.TextColumn("Product", width="medium"),
            "critic": st.column_config.TextColumn("Critic verdict"),
            "action": st.column_config.TextColumn("Action", width="small"),
            "quantity": st.column_config.NumberColumn("Qty", width="small"),
            "order_value": st.column_config.NumberColumn("Order value", format="$%.2f"),
            "risk": st.column_config.TextColumn("Risk", width="small"),
            "stockout_probability": st.column_config.ProgressColumn(
                "Stockout risk", min_value=0.0, max_value=1.0, format="percent"),
            "item_id": st.column_config.TextColumn("Code", width="small"),
        },
    )
    run_ids = {r["item_id"]: r["run_id"] for r in pending}
    picked = edited[edited["approve"]]
    blocked = picked[picked["verdict"] == "NEEDS_HUMAN_REVIEW"]
    eligible = picked[picked["verdict"] != "NEEDS_HUMAN_REVIEW"]
    label = (f"Approve {len(eligible)} of {len(picked)} selected" if not blocked.empty
             else f"Approve selected ({len(picked)})")
    approve_col, pick_col, open_col = st.columns([1.2, 2, 0.8], vertical_alignment="bottom")
    if approve_col.button(label, type="primary", disabled=eligible.empty,
                          use_container_width=True):
        approved, failed = [], []
        for item_id, name in zip(eligible["item_id"], eligible["product"], strict=True):
            try:
                api().record_decision(run_ids[item_id], DecisionType.APPROVED, BULK_REASON)
                approved.append(name)
            except ApiError as exc:
                failed.append(f"{name}: {exc.detail}")
        st.session_state[FLASH_KEY] = (approved, list(blocked["product"]), failed)
        # Row checks are stored by position; clear them so they don't land on other rows.
        st.session_state.pop("inbox_editor", None)
        st.rerun()
    if not blocked.empty:
        names = ", ".join(html.escape(n) for n in blocked["product"])
        st.markdown(
            '<div class="ra-skip">👤 <div><b>Needs human review, will be skipped:</b> '
            f'{names}. Open each one below to review it individually.</div></div>',
            unsafe_allow_html=True,
        )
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
    .ra-skip{display:flex;gap:9px;align-items:flex-start;margin-top:10px;padding:10px 13px;
      border-radius:11px;background:#fff8eb;border:1px solid #f6deb0;color:#4a3a1a;
      font-size:.8rem;line-height:1.5}
    .ra-skip b{color:#9a5b05}
    .ra-decision-note{font-size:12px;color:#65758b;line-height:1.55;margin-bottom:10px}
    .ra-chips{display:flex;flex-wrap:wrap;gap:8px;margin:10px 0 12px}
    .ra-chip{display:flex;align-items:center;gap:7px;padding:6px 12px;border-radius:999px;
      font-size:12px;font-weight:700;color:var(--c);background:var(--s);border:1px solid var(--b)}
    .ra-chip b{font-size:14px;font-weight:900}
    .ra-chip-plain{--c:#425875;--s:#fff;--b:#e2e9f4}
    .ra-pill{display:inline-block;padding:5px 11px;border-radius:999px;font-size:11px;
      font-weight:850;letter-spacing:.35px}
    .ra-rec{background:#fff;border:1px solid #e4eaf3;border-left:5px solid var(--accent);
      border-radius:15px;padding:16px 20px;box-shadow:0 3px 12px #12284b08;margin:10px 0 12px}
    .ra-rec-top{display:flex;align-items:center;gap:8px;flex-wrap:wrap}
    .ra-rec-run{margin-left:auto;font-size:10.5px;color:#9aa6b7}
    .ra-rec-head{font-size:18px;font-weight:850;color:#101b30;letter-spacing:-.3px;margin-top:10px}
    .ra-rec-why{font-size:13px;color:#5d6d83;margin-top:4px;line-height:1.5}
    .ra-stats{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px;margin:12px 0}
    .ra-stat{background:#fff;border:1px solid #e4eaf3;border-radius:14px;padding:13px 15px;
      box-shadow:0 3px 12px #12284b08;display:flex;gap:11px;align-items:center}
    .ra-stat-icon{width:34px;height:34px;border-radius:10px;display:grid;place-items:center;
      font-size:16px;background:#eef3fb;color:#286ff0}
    .ra-stat-label{font-size:10px;font-weight:850;letter-spacing:.6px;color:#718096}
    .ra-stat-value{font-size:1.25rem;font-weight:900;color:#142238;letter-spacing:-.03em}
    .ra-sev{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px;margin:10px 0}
    .ra-sev-card{border-radius:14px;padding:12px 15px;border:1px solid #e4eaf3;background:#fff;
      display:flex;align-items:center;gap:12px}
    .ra-sev-card.on{background:var(--s);border-color:transparent}
    .ra-sev-icon{font-size:15px;font-weight:900;color:var(--c)}
    .ra-sev-num{font-size:1.35rem;font-weight:900;color:#142238}
    .ra-sev-label{font-size:10px;font-weight:850;letter-spacing:.6px;color:var(--c)}
    .ra-finding{display:flex;gap:12px;padding:11px 14px;margin:7px 0;background:#fff;
      border:1px solid #e6ebf3;border-left:4px solid var(--c);border-radius:11px}
    .ra-finding-icon{color:var(--c);font-weight:900;font-size:14px;line-height:1.5}
    .ra-finding-meta{font-size:10.5px;color:#8a97a9;margin-bottom:2px}
    .ra-finding-meta code{font-size:10.5px;background:#f1f4f9;color:#425875;padding:1px 6px;
      border-radius:5px}
    .ra-finding-msg{font-size:12.5px;color:#26364d;line-height:1.5}
    @media(max-width:900px){.ra-stats,.ra-sev{grid-template-columns:1fr}}
    @media(max-width:750px){.ra-product{align-items:flex-start}.ra-product-name{font-size:17px}}
    </style>
    """,
    unsafe_allow_html=True,
)

page_hero("StockPilot AI · Human in the loop", "Review & Approval",
          "Approve, modify or reject AI replenishment recommendations after checking the Critic's findings.",
          badge="Planner approval required", tone="amber")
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

# Recommendation banner: verdict colour on the edge, action / risk / verdict pills.
v_label, v_color, v_soft, _ = VERDICTS.get(critic.verdict.value,
                                           (critic.verdict.value, "#52647b", "#eef2f7", ""))
a_color, a_soft = ACTIONS.get(rec.action.value, ("#52647b", "#eef2f7"))
r_color, r_soft = RISKS.get(rec.risk_level.value, ("#52647b", "#eef2f7"))
st.markdown(
    f"""
    <div class="ra-rec" style="--accent:{v_color}">
      <div class="ra-rec-top">
        {_pill(rec.action.value, a_color, a_soft)}
        {_pill(rec.risk_level.value + " RISK", r_color, r_soft)}
        {_pill(v_label.split(" ", 1)[1].upper(), v_color, v_soft)}
        <span class="ra-rec-run">Run {html.escape(result.run_id)}</span>
      </div>
      <div class="ra-rec-head">{html.escape(rec.headline)}</div>
      <div class="ra-rec-why">{html.escape(rec.rationale)}</div>
    </div>
    <div class="ra-stats">
      <div class="ra-stat"><div class="ra-stat-icon">📦</div><div>
        <div class="ra-stat-label">RECOMMENDED QUANTITY</div>
        <div class="ra-stat-value">{rec.quantity:,} units</div></div></div>
      <div class="ra-stat"><div class="ra-stat-icon">$</div><div>
        <div class="ra-stat-label">ORDER VALUE</div>
        <div class="ra-stat-value">${rec.order_value:,.2f}</div></div></div>
      <div class="ra-stat"><div class="ra-stat-icon">◎</div><div>
        <div class="ra-stat-label">AI CONFIDENCE</div>
        <div class="ra-stat-value">{rec.confidence_score:.0f}/100</div></div></div>
    </div>
    """,
    unsafe_allow_html=True,
)
paragraphs = [p for p in re.split(r"\n+", critic.explanation) if p.strip()]
reason_card(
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
        f"The final forecast model is {model_label(result.forecast.model_used)}.",
        icon=":material/autorenew:",
    )
if rec.key_risks:
    reason_card("Key risks to consider", rec.key_risks, variant="risk",
                 chips=[(f"{len(rec.key_risks)} risk(s)", "")], bullets=True)

# Validation section with severity overview.
st.markdown("")
st.markdown('<div class="ra-title">Validation &amp; control checks</div>'
            '<div class="ra-sub">Findings raised by the Critic Agent across its validation rules.</div>',
            unsafe_allow_html=True)
counts = critic.issue_counts
st.markdown('<div class="ra-sev">' + "".join(
    f'<div class="ra-sev-card {"on" if counts[sev] else ""}" style="--c:{color};--s:{soft}">'
    f'<div class="ra-sev-icon">{icon}</div><div><div class="ra-sev-num">{counts[sev]}</div>'
    f'<div class="ra-sev-label">{sev} FINDINGS</div></div></div>'
    for sev, (icon, color, soft) in SEVERITIES.items()) + "</div>", unsafe_allow_html=True)

if critic.issues:
    for issue in critic.issues:
        icon, color, _ = SEVERITIES.get(issue.severity, ("•", "#52647b", ""))
        hint = (f" · suggested revision: {issue.revision_hint.value.replace('_', ' ').lower()}"
                if issue.revision_hint else "")
        st.markdown(
            f'<div class="ra-finding" style="--c:{color}"><div class="ra-finding-icon">{icon}'
            f'</div><div><div class="ra-finding-meta">{html.escape(issue.severity)} · '
            f'<code>{html.escape(issue.rule)}</code> · '
            f'{html.escape(issue.agent.replace("_", " "))}{html.escape(hint)}</div>'
            f'<div class="ra-finding-msg">{html.escape(issue.message)}</div></div></div>',
            unsafe_allow_html=True,
        )
else:
    st.success("All configured validation checks passed. No findings were raised.")

with st.expander("Critic reasoning and validation context", expanded=False):
    reason_card("How the Critic reached its verdict", critic.reasoning,
                 chips=[(f"{len(critic.reasoning)} step(s)", "")])

# Human decision form: preserves the existing DecisionType and API contract.
st.markdown("")
st.markdown('<div class="ra-title">Ask the Planner Copilot</div>'
            '<div class="ra-sub">Questions are answered by one tool call on the stored agent '
            'results; numbers are checked before an answer is shown.</div>',
            unsafe_allow_html=True)
render_copilot(result.item_id, key="review_copilot")
st.markdown("")
st.markdown('<div class="ra-title">Planner decision</div>'
            '<div class="ra-sub">Recorded separately from the AI recommendation. A reason is '
            'required to modify or reject.</div>', unsafe_allow_html=True)
st.markdown("")

if current_decision is not None:
    st.info(f"This recommendation was already **{current_decision['decision']}** "
            f"(final quantity {current_decision['final_qty']}). Re-run the item to get a new "
            "recommendation to decide on.", icon=":material/lock:")
else:
    with st.form("decision"):
        choice = st.radio("Decision", [d.value for d in DecisionType], horizontal=True,
                          format_func=lambda v: DECISION_LABELS.get(v, v))
        qty = st.number_input(
            "Final quantity (used when modifying)",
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
    df["product"] = df["item_id"].map(lambda i: get_product(i).name)
    df["decided_at"] = df["decided_at"].map(lambda t: fmt_ist(t, suffix=False))
    df["recommended"] = df["recommended_action"] + " " + df["recommended_qty"].astype(str)
    df["decision"] = df["decision"].map(lambda v: f"{DECISION_ICONS.get(v, '')} {v.title()}")
    st.dataframe(
        df.iloc[::-1], hide_index=True, use_container_width=True,
        column_order=["decided_at", "product", "recommended", "decision", "final_qty",
                      "reason", "reviewer"],
        column_config={
            "decided_at": st.column_config.TextColumn("Decided (IST)"),
            "product": st.column_config.TextColumn("Product"),
            "recommended": st.column_config.TextColumn("AI recommended"),
            "decision": st.column_config.TextColumn("Decision"),
            "final_qty": st.column_config.NumberColumn("Final qty"),
            "reason": st.column_config.TextColumn("Reason", width="large"),
            "reviewer": st.column_config.TextColumn("Reviewer"),
        },
    )

    po_csv = api().po_draft_csv()
    if len(po_csv.strip().splitlines()) > 1:
        st.download_button(
            "⬇ Download purchase-order draft (CSV)",
            po_csv,
            file_name="po_draft.csv",
            mime="text/csv",
        )
else:
    st.caption("No planner decisions have been recorded yet.")
