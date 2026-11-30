"""Risk & Uncertainty Agent — decision-focused risk workspace."""

from __future__ import annotations

import html

import pandas as pd
import streamlit as st

from dashboard.components.cards import narrative_card, reason_card
from dashboard.components.charts import anomaly_figure, components_figure, confidence_gauge
from dashboard.components.state import get_history, selected_result

st.markdown("""
<style>
.ra-hero{display:flex;justify-content:space-between;align-items:flex-end;gap:1rem;padding:.2rem 0 1rem;border-bottom:1px solid #e5eaf2;margin-bottom:1rem}
.ra-eyebrow{color:#286ff0;font-size:.68rem;font-weight:850;letter-spacing:.13em;text-transform:uppercase;margin-bottom:.35rem}
.ra-title{color:#0d1b2d;font-size:1.8rem;font-weight:900;letter-spacing:-.04em;line-height:1.15}
.ra-desc{color:#66758a;font-size:.86rem;font-weight:550;margin-top:.35rem}
.ra-pill{white-space:nowrap;padding:.4rem .7rem;border-radius:999px;background:#fff4e8;border:1px solid #f4d5b2;color:#9b5b11;font-size:.72rem;font-weight:800}
.ra-product{display:flex;align-items:center;gap:14px;background:linear-gradient(110deg,#fff,#f5f8ff);border:1px solid #e1e8f2;border-left:4px solid #286ff0;border-radius:14px;padding:14px 18px;margin-bottom:18px}
.ra-product-icon{width:48px;height:48px;border-radius:12px;background:#eaf1ff;display:flex;align-items:center;justify-content:center;font-size:23px}
.ra-small{font-size:.68rem;color:#286ff0;font-weight:850;letter-spacing:.12em}.ra-name{font-size:1.05rem;font-weight:850;color:#101b30}.ra-meta{font-size:.74rem;color:#718096;margin-top:3px}
.ra-kpi{background:#fff;border:1px solid #e5eaf2;border-radius:14px;padding:.8rem .95rem;min-height:102px;box-shadow:0 3px 12px rgba(18,40,75,.04)}
.ra-kpi-label{font-size:.7rem;color:#64748b;font-weight:750}.ra-kpi-value{font-size:1.35rem;color:#101b30;font-weight:900;margin-top:.45rem}.ra-kpi-help{font-size:.68rem;color:#8491a3;margin-top:2px}
.ra-section{font-size:1rem;font-weight:850;color:#142238;margin:.4rem 0 .55rem}
.ra-note{background:#f2f7ff;border:1px solid #dce8fb;border-radius:12px;padding:.8rem .9rem;color:#344861;font-size:.77rem;line-height:1.5}
div[data-testid="stPlotlyChart"],div[data-testid="stDataFrame"]{background:#fff;border:1px solid #e5eaf2;border-radius:14px;padding:.35rem;box-shadow:0 3px 12px rgba(18,40,75,.035)}
.ra-flag{display:flex;align-items:center;gap:8px;padding:8px 10px;border-radius:9px;background:#f6f8fc;margin:5px 0;color:#40536b;font-size:.76rem;font-weight:650}
.ra-dot{width:8px;height:8px;border-radius:50%;display:inline-block}
</style>
""", unsafe_allow_html=True)

result = selected_result()
if result is None:
    st.stop()

risk = result.risk
st.markdown("""
<div class="ra-hero"><div>
  <div class="ra-eyebrow">Risk intelligence / Decision support</div>
  <div class="ra-title">Risk analysis</div>
  <div class="ra-desc">Understand forecast reliability, demand anomalies and uncertainty before making inventory decisions.</div>
</div><div class="ra-pill">● Risk assessment ready</div></div>
""", unsafe_allow_html=True)

NEUTRAL,INK="#94a3b8","#101b30"
RISK_TONES={"LOW":"#159b62","MEDIUM":"#c57b13","HIGH":"#dc454f"}
risk_tone=RISK_TONES.get(risk.risk_level.value,"#94a3b8")
conf_tone="#159b62" if risk.confidence_score>=70 else "#c57b13" if risk.confidence_score>=45 else "#dc454f"
k1,k2,k3,k4=st.columns(4,gap="medium")
for col,label,value,helper,tone in [
    (k1,"CONFIDENCE SCORE",f"{risk.confidence_score:.0f}/100","How far to trust the forecast",conf_tone),
    (k2,"RISK LEVEL",risk.risk_level.value.title(),"Overall demand risk",risk_tone),
    (k3,"SAFETY-STOCK FACTOR",f"×{risk.uncertainty_multiplier:.2f}","Extra buffer for uncertainty","#94a3b8"),
    (k4,"RECENT ANOMALIES",str(risk.recent_anomaly_count),"Unusual days in the last 14",
     "#dc454f" if risk.recent_anomaly_count else "#159b62"),
]:
    with col:
        st.markdown(f'<div class="ra-kpi" style="border-top:3px solid {tone}"><div class="ra-kpi-label">{label}</div><div class="ra-kpi-value" style="color:{tone if tone != NEUTRAL else INK}">{value}</div><div class="ra-kpi-help">{helper}</div></div>',unsafe_allow_html=True)

st.markdown("")
left,right=st.columns([1,1.2],gap="medium")
with left:
    st.markdown('<div class="ra-section">Forecast confidence</div>',unsafe_allow_html=True)
    st.plotly_chart(confidence_gauge(risk.confidence_score),use_container_width=True,config={"displayModeBar":False,"responsive":True})
with right:
    st.markdown('<div class="ra-section">Confidence drivers</div>',unsafe_allow_html=True)
    st.plotly_chart(components_figure(risk.confidence_components),use_container_width=True,config={"displayModeBar":False,"responsive":True})

st.markdown('<div class="ra-section">Risk signals</div>',unsafe_allow_html=True)
signals=[("Recent demand spike",risk.spike_detected,"Recent sales materially above baseline"),("Recent demand drop",risk.drop_detected,"Recent sales materially below baseline"),("Forecast spike",risk.forecast_spike,"Forecast above recent demand pattern")]
signal_cols=st.columns(3,gap="medium")
for col,(label,active,detail) in zip(signal_cols,signals, strict=False):
    with col:
        color="#dc454f" if active else "#159b62"
        state="Detected" if active else "Not detected"
        st.markdown(f'<div class="ra-kpi"><div style="display:flex;align-items:center;gap:8px"><span class="ra-dot" style="background:{color}"></span><b style="color:#142238;font-size:.8rem">{html.escape(label)}</b></div><div style="font-size:.9rem;font-weight:850;color:{color};margin-top:9px">{state}</div><div class="ra-kpi-help">{detail}</div></div>',unsafe_allow_html=True)

st.markdown("")
st.markdown('<div class="ra-section">Demand anomaly timeline</div>',unsafe_allow_html=True)
st.plotly_chart(anomaly_figure(get_history(result.item_id),result),use_container_width=True,config={"displayModeBar":False,"responsive":True})

a,b=st.columns([1.15,.85],gap="medium")
with a:
    st.markdown(f'<div class="ra-section">Detected anomalies <span style="color:#8491a3;font-size:.75rem">({len(risk.anomalies)} in available window)</span></div>',unsafe_allow_html=True)
    if risk.anomalies:
        anomalies=pd.DataFrame([x.model_dump() for x in risk.anomalies]).rename(columns={"date":"Date","units":"Observed units","expected":"Expected units","score":"Anomaly score","method":"Detection method","kind":"Signal"})
        st.dataframe(anomalies,hide_index=True,use_container_width=True)
    else:
        st.success("No demand anomalies detected in the available history.")
with b:
    dq=result.data_quality
    st.markdown('<div class="ra-section">Data quality</div>',unsafe_allow_html=True)
    st.markdown(f'<div class="ra-kpi"><div class="ra-kpi-label">DATA QUALITY SCORE</div><div class="ra-kpi-value">{dq.score:.0%}</div><div class="ra-kpi-help">Based on the input data quality checks</div></div>',unsafe_allow_html=True)
    if dq.issues:
        reason_card("Data-quality issues",
                    [(str(issue.severity), issue.message) for issue in dq.issues],
                    variant="risk", chips=[(f"{len(dq.issues)} issue(s)", "")], bullets=True)
    else:
        st.caption("No data-quality issues reported.")
    st.markdown(f'<div class="ra-note">Recent 7-day demand is <b>{risk.recent_to_baseline_ratio:.2f}×</b> the prior 28-day baseline. Relative forecast interval width: <b>{risk.relative_interval_width:.2f}</b>.</div>',unsafe_allow_html=True)

# Replace opaque raw bullet dump with a short, human-readable explanation.
with st.expander("How the Risk Agent reached this assessment", expanded=False):
    reason_steps = [
        ("Forecast reliability", f"Confidence score: {risk.confidence_score:.0f}/100. This summarizes the confidence signals recorded by the workflow."),
        ("Demand pattern", f"Recent 7-day demand is {risk.recent_to_baseline_ratio:.2f}× the prior 28-day baseline."),
        ("Unusual activity", f"{risk.recent_anomaly_count} anomalies were counted in the recent 14-day window. Demand spike: {'detected' if risk.spike_detected else 'not detected'}; demand drop: {'detected' if risk.drop_detected else 'not detected'}."),
        ("Forecast uncertainty", f"Relative interval width is {risk.relative_interval_width:.2f}; the inventory uncertainty multiplier is ×{risk.uncertainty_multiplier:.2f}."),
        ("Data checks", f"Data-quality score: {result.data_quality.score:.0%}; {len(result.data_quality.issues)} issue(s) reported."),
        ("Final assessment", f"The Risk Agent assigned {risk.risk_level.value.lower()} risk based on the recorded signals."),
    ]
    reason_card(
        "Risk assessment, in plain language", reason_steps,
        intro="The Risk Agent checks how reliable the forecast appears, how wide its uncertainty "
              "range is, whether demand has changed unusually, and whether the underlying data "
              "has quality issues. These signals set the risk level and the uncertainty "
              "adjustment used by inventory planning.",
    )
    if risk.reasoning:
        reason_card("Additional agent notes", risk.reasoning, bullets=True)
    narrative_card("Risk narrative", risk.narrative)
