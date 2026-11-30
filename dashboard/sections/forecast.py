"""Forecast Agent page — demand planning workspace."""

from __future__ import annotations

import html

import pandas as pd
import streamlit as st

from dashboard.components.charts import backtest_figure, forecast_figure
from dashboard.components.formatting import pct
from dashboard.components.state import get_future_actuals, get_history, get_product, selected_result


def _metric_card(label: str, value: str, helper: str, accent: str) -> None:
    st.markdown(
        f'<div class="fc-kpi"><div class="fc-kpi-top"><span class="fc-kpi-label">{label}</span>'
        f'<span class="fc-kpi-dot" style="background:{accent}"></span></div>'
        f'<div class="fc-kpi-value">{value}</div><div class="fc-kpi-helper">{helper}</div></div>',
        unsafe_allow_html=True,
    )


def _reasoning_line(index: int, text: str) -> None:
    safe = html.escape(str(text))
    st.markdown(
        f'<div class="fc-reason"><span class="fc-reason-number">{index:02d}</span>'
        f'<div class="fc-reason-text">{safe}</div></div>',
        unsafe_allow_html=True,
    )


# Page styles
st.markdown("""
<style>
.fc-product-card{display:flex;align-items:center;gap:16px;padding:17px 21px;margin:0 0 22px;background:linear-gradient(110deg,#fff,#f5f8ff);border:1px solid #dfe7f3;border-left:4px solid #286ff0;border-radius:15px;box-shadow:0 4px 15px rgba(18,40,75,.045)}
.fc-product-icon{width:54px;height:54px;min-width:54px;display:flex;align-items:center;justify-content:center;background:#eaf1ff;border-radius:13px;color:#286ff0;font-size:25px}
.fc-product-content{min-width:0}.fc-product-label{color:#286ff0;font-size:10px;font-weight:850;letter-spacing:1.4px;margin-bottom:3px}
.fc-product-name{color:#101b30;font-size:19px;font-weight:850;letter-spacing:-.4px}
.fc-product-meta{display:flex;flex-wrap:wrap;gap:8px;margin-top:6px}.fc-product-meta span{padding:4px 9px;background:#edf3fc;color:#425875;border-radius:6px;font-size:11px;font-weight:700}
.fc-product-profile{color:#718096;font-size:12px;margin-top:8px;line-height:1.5}
.fc-hero{display:flex;justify-content:space-between;align-items:flex-end;gap:1rem;padding:.25rem 0 1.1rem;border-bottom:1px solid #e6ebf3;margin-bottom:1.15rem}
.fc-eyebrow{color:#286ff0;text-transform:uppercase;letter-spacing:.13em;font-size:.68rem;font-weight:850;margin-bottom:.35rem}
.fc-heading{color:#0d1b2d;font-size:1.85rem;font-weight:900;letter-spacing:-.045em;line-height:1.15}
.fc-description{color:#66758a;font-size:.88rem;font-weight:550;margin-top:.35rem}
.fc-live{white-space:nowrap;border:1px solid #bfe9d2;color:#087a4b;background:#ecfaf2;padding:.4rem .7rem;border-radius:999px;font-size:.72rem;font-weight:800}
.fc-kpi{background:#fff;border:1px solid #e5eaf2;border-radius:15px;padding:.85rem .95rem;min-height:116px;height:100%;box-shadow:0 3px 12px rgba(18,40,75,.045)}
.fc-kpi-top{display:flex;align-items:center;justify-content:space-between;gap:.4rem}.fc-kpi-label{color:#64748b;font-size:.74rem;font-weight:750}
.fc-kpi-dot{width:8px;height:8px;border-radius:50%;flex-shrink:0}.fc-kpi-value{color:#101b30;font-size:1.35rem;font-weight:900;letter-spacing:-.025em;margin-top:.62rem;line-height:1.2}
.fc-kpi-helper{color:#8491a3;font-size:.68rem;font-weight:600;margin-top:.35rem}
.fc-section-head{display:flex;align-items:center;justify-content:space-between;gap:.8rem;margin:.35rem 0 .35rem}
.fc-section-title{color:#142238;font-size:1rem;font-weight:850;letter-spacing:-.015em}.fc-section-note{color:#8491a3;font-size:.72rem;font-weight:600}
.fc-model-pill{display:inline-flex;align-items:center;gap:6px;padding:5px 9px;border-radius:999px;color:#2457a7;background:#edf4ff;border:1px solid #d9e7ff;font-size:.7rem;font-weight:800}
.fc-insight{border:1px solid #dce8fb;background:linear-gradient(110deg,#f2f7ff 0%,#fbfdff 100%);border-radius:13px;padding:.8rem .95rem;color:#344861;font-size:.78rem;line-height:1.55;font-weight:550}
.fc-insight strong{color:#173d76}
.fc-reason-wrap{background:#fff;border:1px solid #e3eaf4;border-radius:12px;padding:9px 13px;margin-top:5px}
.fc-reason-intro{font-size:.74rem;color:#64748b;line-height:1.4;margin:2px 0 6px}
.fc-reason{display:flex;align-items:flex-start;gap:8px;padding:5px 0;border-bottom:1px solid #edf1f6}
.fc-reason:last-child{border-bottom:0}.fc-reason-number{display:flex;align-items:center;justify-content:center;width:22px;height:22px;min-width:22px;border-radius:6px;background:#eaf1ff;color:#286ff0;font-size:10px;font-weight:900}
.fc-reason-text{font-size:.76rem;color:#344861;line-height:1.35;padding-top:2px}
.fc-reason-summary{padding:7px 9px;background:#f3f7ff;border:1px solid #dce8fb;border-radius:9px;color:#344861;font-size:.74rem;line-height:1.4;margin-bottom:7px}
div[data-testid="stPlotlyChart"]{background:#fff;border:1px solid #e5eaf2;border-radius:15px;padding:.35rem .45rem;box-shadow:0 3px 12px rgba(18,40,75,.035)}
div[data-testid="stDataFrame"]{border:1px solid #e5eaf2;border-radius:12px;overflow:hidden;background:#fff}
@media(max-width:800px){.fc-hero{align-items:flex-start;flex-direction:column}.fc-heading{font-size:1.5rem}}
</style>
""", unsafe_allow_html=True)

result = selected_result()
if result is None:
    st.info("No agent results for this item yet. Use **Run item** or **Run all** in the sidebar.")
    st.stop()

product = get_product(result.item_id)
fc = result.forecast
history = get_history(result.item_id)
product_type = "Perishable" if product.perishable else "Non-perishable"
st.markdown(
    f'<div class="fc-product-card"><div class="fc-product-icon">▦</div><div class="fc-product-content">'
    f'<div class="fc-product-label">CURRENT PRODUCT</div><div class="fc-product-name">{html.escape(product.name)}</div>'
    f'<div class="fc-product-meta"><span>{html.escape(product.department)}</span><span>Sold per {html.escape(product.unit)}</span>'
    f'<span>{html.escape(product.item_id)}</span><span>{product_type}</span></div>'
    f'<div class="fc-product-profile">{html.escape(product.profile_note or "Product profile information unavailable")}</div></div></div>',
    unsafe_allow_html=True,
)

model_name = str(fc.model_used).replace("_", " ").title()
revision_note = (
    f"Adjusted after Critic review · {str(fc.revision_applied).replace('_', ' ').title()}"
    if fc.revision_applied
    else "Critic revision declined (ensemble backtested worse)" if fc.revision_declined
    else "Selected from rolling-origin backtests"
)
st.markdown(
    f'<div class="fc-hero"><div><div class="fc-eyebrow">Demand intelligence / Forecast workspace</div>'
    f'<div class="fc-heading">Demand forecast</div><div class="fc-description">Understand expected demand, compare model accuracy and explore the next {fc.horizon} days.</div>'
    f'</div><div class="fc-live">● Forecast ready</div></div>', unsafe_allow_html=True,
)
k1,k2,k3,k4,k5=st.columns(5,gap="medium")
with k1:
    _metric_card("SELECTED MODEL",model_name,revision_note,"#286ff0")
with k2:
    _metric_card(f"{fc.horizon}-DAY DEMAND",f"{fc.total_forecast:,.0f}","Total predicted units","#159b62")
with k3:
    _metric_card("BACKTEST MAE",f"{fc.selected_metrics.mae:,.2f}","Lower is better","#8550d7")
with k4:
    _metric_card("MAPE / WAPE",f"{pct(fc.selected_metrics.mape)} / {pct(fc.selected_metrics.wape)}","Percentage forecast error","#c57b13")
with k5:
    _metric_card("SKILL VS NAIVE",pct(fc.skill_vs_naive),"Improvement over seasonal-naive baseline","#159b62")

st.markdown("")
chart_left,chart_right=st.columns([5,1.65],gap="medium")
with chart_left:
    st.markdown('<div class="fc-section-head"><div class="fc-section-title">Demand outlook</div><div class="fc-section-note">Historical sales + predicted demand</div></div>',unsafe_allow_html=True)
with chart_right:
    st.markdown(f'<div style="text-align:right;padding-top:.3rem"><span class="fc-model-pill">✦ {model_name} selected</span></div>',unsafe_allow_html=True)
with st.container(border=True):
    control_left,control_right=st.columns([3,2],vertical_alignment="center")
    with control_left:
        show=st.segmented_control("Compare models",["arima","prophet","ensemble","seasonal_naive"],selection_mode="multi",default=["arima","prophet"],key="forecast_overlay_models")
    with control_right:
        show_actuals=st.toggle("Overlay hold-out actuals",value=False,help="Show observed sales after the forecast origin for evaluation only.",key="forecast_show_actuals")
    actuals=get_future_actuals(result.item_id) if show_actuals else None
    st.plotly_chart(forecast_figure(history,result,show_models=tuple(show or []),actuals=actuals),use_container_width=True,config={"displayModeBar":False,"responsive":True})

st.markdown("")
left,right=st.columns([1.08,1],gap="medium")
with left:
    st.markdown('<div class="fc-section-head"><div class="fc-section-title">Backtest performance</div><div class="fc-section-note">Rolling-origin validation</div></div>',unsafe_allow_html=True)
    st.plotly_chart(backtest_figure(result),use_container_width=True,config={"displayModeBar":False,"responsive":True})
    st.caption(f"Validation setup · ARIMA order {fc.arima_order} · Model agreement {pct(fc.model_agreement_pct)}")
with right:
    st.markdown('<div class="fc-section-head"><div class="fc-section-title">Model scorecard</div><div class="fc-section-note">Lower error = better fit</div></div>',unsafe_allow_html=True)
    metrics=pd.DataFrame([{"model":m.replace("_"," ").title(),**v.model_dump()} for m,v in fc.metrics_by_model.items()]).set_index("model")
    st.dataframe(metrics.style.format({"mae":"{:.2f}","rmse":"{:.2f}","mape":"{:.1%}","wape":"{:.1%}","n":"{:.0f}"},na_rep="—").highlight_min(subset=["mae","rmse"],color="#d9f3e5"),use_container_width=True)
    st.markdown(f'<div class="fc-insight"><strong>Model selection</strong><br>{model_name} is the current forecast model. {revision_note}. The selected model achieved {fc.selected_metrics.mae:,.2f} MAE on the validation folds.</div>',unsafe_allow_html=True)

st.markdown("")
st.markdown('<div class="fc-section-head"><div class="fc-section-title">Daily demand plan</div><div class="fc-section-note">Point forecast and 80% prediction interval</div></div>',unsafe_allow_html=True)
daily=pd.DataFrame([p.model_dump() for p in fc.forecast]).rename(columns={"date":"Date","yhat":"Expected units","lower":"Lower estimate","upper":"Upper estimate"})
daily["Date"]=pd.to_datetime(daily["Date"]).dt.strftime("%a, %d %b")
for col in ["Expected units","Lower estimate","Upper estimate"]:
    daily[col]=daily[col].map(lambda value:f"{value:,.1f}")
st.dataframe(daily,hide_index=True,use_container_width=True)

# Clear, compact explanation of the forecast selection process.
st.markdown("")
with st.expander("How the AI arrived at this forecast", expanded=False):
    st.markdown("**Forecast selection, in plain language**")
    st.markdown(
        '<div class="fc-reason-summary">The system evaluates candidate forecasting models against '
        'held-out historical periods, selects the model with the strongest validation performance, '
        'then uses it to estimate demand for the next forecast horizon.</div>',
        unsafe_allow_html=True,
    )
    steps = [
        ("Historical demand", "The forecasting workflow uses the selected product's cleaned sales history as its input."),
        ("Model backtesting", "Candidate models are compared across rolling validation folds. MAE, RMSE, MAPE and WAPE describe their prediction errors."),
        ("Model selection", f"{model_name} is the selected model. {revision_note}."),
        ("Demand prediction", f"The selected model generates {fc.horizon} daily predictions, with lower and upper estimates forming the 80% prediction interval."),
    ]
    rows = "".join(
        f'<div class="fc-reason"><span class="fc-reason-number">{index:02d}</span>'
        f'<div class="fc-reason-text"><b>{html.escape(label)}:</b> {html.escape(detail)}</div></div>'
        for index, (label, detail) in enumerate(steps, 1)
    )
    st.markdown(f'<div class="fc-reason-wrap">{rows}</div>', unsafe_allow_html=True)
    if fc.reasoning:
        st.markdown("**Additional agent notes**")
        notes = "".join(
            f'<div class="fc-reason"><span class="fc-reason-number">{index:02d}</span>'
            f'<div class="fc-reason-text">{html.escape(str(step))}</div></div>'
            for index, step in enumerate(fc.reasoning, 1)
        )
        st.markdown(f'<div class="fc-reason-wrap">{notes}</div>', unsafe_allow_html=True)
    if fc.revision_applied:
        hint = str(fc.revision_applied).replace("_", " ").title()
        st.info(f"Critic revision applied: {hint}", icon=":material/autorenew:")
    if fc.revision_declined:
        st.info(f"The Critic asked for the ensemble, but it backtested worse, so the agent "
                f"kept {fc.model_used}.", icon=":material/do_not_disturb_on:")
    if fc.narrative:
        st.markdown("**Forecast narrative**")
        st.write(fc.narrative)
