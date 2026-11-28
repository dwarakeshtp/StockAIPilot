"""Read-only AI Configuration Studio for StockAIPilot."""
from __future__ import annotations

import html
import streamlit as st
from dashboard.components.state import get_settings, system_info

st.markdown("""
<style>
[data-testid="stMainBlockContainer"]{max-width:100%!important;padding:1.3rem 1.5rem 2rem!important}
.sp-hero{display:flex;justify-content:space-between;align-items:center;gap:14px;padding:4px 0 16px;margin-bottom:16px;border-bottom:1px solid #e2e8f0}
.sp-eye{color:#2874f0;font-size:.68rem;font-weight:850;letter-spacing:.13em;text-transform:uppercase}
.sp-title{color:#142238;font-size:1.7rem;font-weight:900;letter-spacing:-.04em}
.sp-sub{color:#64748b;font-size:.82rem;margin-top:4px}
.sp-status{padding:7px 11px;border-radius:99px;background:#effaf4;border:1px solid #ccebd9;color:#087a4b;font-size:.7rem;font-weight:800;white-space:nowrap}
.sp-sec{color:#17263d;font-size:1rem;font-weight:850;margin:18px 0 3px}
.sp-help{color:#718096;font-size:.73rem;margin-bottom:9px}
.sp-cardhead{display:flex;align-items:center;gap:9px;margin-bottom:9px}
.sp-ico{width:32px;height:32px;border-radius:10px;display:flex;align-items:center;justify-content:center;background:var(--soft);color:var(--accent);font-size:1rem}
.sp-ct{color:#20324b;font-size:.82rem;font-weight:850}
.sp-cs{color:#7b899d;font-size:.66rem;margin-top:2px}
.sp-kv{display:flex;justify-content:space-between;gap:10px;padding:7px 0;border-bottom:1px solid #edf1f6;color:#586b83;font-size:.73rem}
.sp-kv:last-child{border:0}
.sp-kv strong{color:#263953;text-align:right;font-weight:800}
.sp-val{font-size:1.3rem;color:#1b2c45;font-weight:900;margin:3px 0}
.sp-label{font-size:.68rem;color:#718096;font-weight:650}
.sp-note{padding:11px 13px;background:#f0f6ff;border:1px solid #dce8f8;border-radius:11px;color:#456184;font-size:.73rem;line-height:1.5}
.sp-weight{display:flex;align-items:center;gap:9px;margin:9px 0}
.sp-wlabel{min-width:105px;color:#52647c;font-size:.71rem;font-weight:700}
.sp-track{height:8px;flex:1;background:#edf1f6;border-radius:99px;overflow:hidden}
.sp-fill{height:100%;background:linear-gradient(90deg,#367cf5,#8b5cf6);border-radius:99px}
.sp-wval{min-width:34px;text-align:right;color:#253852;font-size:.71rem;font-weight:850}
@media(max-width:850px){.sp-hero{align-items:flex-start;flex-direction:column}.sp-title{font-size:1.4rem}}
</style>
""", unsafe_allow_html=True)

def esc(v):
    return html.escape(str(v))

def kv(label, value):
    st.markdown(f'<div class="sp-kv"><span>{esc(label)}</span><strong>{esc(value)}</strong></div>', unsafe_allow_html=True)

def head(icon, title, subtitle, accent="#2874f0", soft="#eaf1ff"):
    st.markdown(f'<div class="sp-cardhead"><div class="sp-ico" style="--accent:{accent};--soft:{soft}">{icon}</div><div><div class="sp-ct">{esc(title)}</div><div class="sp-cs">{esc(subtitle)}</div></div></div>', unsafe_allow_html=True)

def weight(label, value):
    pct=max(0,min(100,round(value*100)))
    st.markdown(f'<div class="sp-weight"><div class="sp-wlabel">{esc(label)}</div><div class="sp-track"><div class="sp-fill" style="width:{pct}%"></div></div><div class="sp-wval">{pct}%</div></div>', unsafe_allow_html=True)

st.markdown("""
<div class="sp-hero"><div><div class="sp-eye">StockPilot AI · Control plane</div>
<div class="sp-title">AI Configuration Studio</div>
<div class="sp-sub">Understand the models, forecasting rules, risk thresholds and inventory policies behind agent decisions.</div></div>
<div class="sp-status">● Effective configuration loaded</div></div>
""", unsafe_allow_html=True)

try:
    info=system_info()
    cfg=get_settings()
except Exception as exc:
    st.error(f"Unable to load application configuration: {exc}")
    st.stop()

llm, fc, risk, inv, critic, data = cfg.llm, cfg.forecast, cfg.risk, cfg.inventory, cfg.critic, cfg.data
provider=llm.provider.upper()
runtime_llm=info.get("llm") or "Not reported"
model=(llm.openrouter_model if llm.provider=="openrouter" else llm.cohere_model if llm.provider=="cohere" else "No external LLM configured")

# Headline metrics deliberately distinguish configured provider and runtime LLM.
cols=st.columns(3, gap="small")
metrics=[("🧠","Configured LLM provider",provider,"Runtime: "+str(runtime_llm)),
         ("📈","Forecast horizon",f"{fc.horizon} days","Demand planning window"),
         ("📦","Products in dataset",f'{info.get("items",data.n_items):,}',"Available from backend")]
for col,(ico,label,value,sub) in zip(cols,metrics):
    with col:
        with st.container(border=True):
            st.markdown(f'<div class="sp-cardhead"><div class="sp-ico" style="--accent:#2874f0;--soft:#eaf1ff">{ico}</div><div class="sp-ct">{label}</div></div><div class="sp-val">{esc(value)}</div><div class="sp-label">{esc(sub)}</div>',unsafe_allow_html=True)

st.markdown('<div class="sp-sec">Runtime & dataset</div><div class="sp-help">What the running backend is currently serving.</div>',unsafe_allow_html=True)
a,b,c=st.columns(3,gap="small")
with a:
    with st.container(border=True):
        head("◉","Data source","Active dataset metadata")
        kv("Source",info.get("data_source","—"))
        kv("Store / category",f'{info.get("store_id") or "—"} / {info.get("category") or "—"}')
        kv("Products",f'{info.get("items",0):,}')
with b:
    with st.container(border=True):
        head("◷","History window","Forecasting data context","#805ad5","#f1edff")
        kv("History start",info.get("history_start","—"))
        kv("History end",info.get("history_end","—"))
        kv("Forecast origin",info.get("forecast_origin","—"))
with c:
    with st.container(border=True):
        head("⚡","Runtime LLM","Effective backend description","#0b9877","#e7f7f2")
        kv("Runtime",runtime_llm)
        kv("Configured provider",provider)
        kv("Model",model)

st.markdown('<div class="sp-sec">AI model configuration</div><div class="sp-help">Controls AI-assisted narration and provider behaviour, separately from statistical forecasting.</div>',unsafe_allow_html=True)
a,b,c=st.columns(3,gap="small")
with a:
    with st.container(border=True):
        head("🧠","Provider & model","LLM connection settings")
        kv("Provider",provider); kv("Selected model",model)
        kv("Fallback enabled","Yes" if llm.enable_fallback else "No")
        kv("Agent narration","All agents" if llm.narrate_all_agents else "Selective")
        if llm.provider=="openrouter": kv("API credential","Configured" if llm.openrouter_api_key else "Not configured")
        elif llm.provider=="cohere": kv("API credential","Configured" if llm.cohere_api_key else "Not configured")
with b:
    with st.container(border=True):
        head("✧","Generation behaviour","Response parameters","#805ad5","#f1edff")
        kv("Temperature",f"{llm.temperature:.2f}")
        kv("Maximum tokens",f"{llm.max_tokens:,}")
        kv("Request timeout",f"{llm.timeout_seconds}s")
with c:
    with st.container(border=True):
        head("ⓘ","What this affects","Business interpretation","#0b9877","#e7f7f2")
        st.write("These parameters influence AI-generated explanations and narration. They do not independently choose the statistical forecasting model.")
        st.caption("Secret values are never displayed.")

st.markdown('<div class="sp-sec">Forecast intelligence</div><div class="sp-help">Parameters used to select and evaluate demand forecasting models.</div>',unsafe_allow_html=True)
a,b,c=st.columns(3,gap="small")
with a:
    with st.container(border=True):
        head("📈","Forecast window","Horizon and seasonality")
        kv("Forecast horizon",f"{fc.horizon} days")
        kv("Seasonal period",f"{fc.seasonal_period} days")
        kv("Prediction interval",f"{fc.interval_width:.0%}")
with b:
    with st.container(border=True):
        head("◷","Model evaluation","Backtesting configuration","#805ad5","#f1edff")
        kv("Backtest folds",fc.backtest_folds)
        kv("Selection metric",fc.selection_metric.upper())
        kv("ARIMA fit window",f"{fc.arima_fit_window} days")
with c:
    with st.container(border=True):
        head("⚙","Model parameters","Configured search space","#0b9877","#e7f7f2")
        kv("ARIMA order candidates",len(fc.arima_order_grid))
        kv("ARIMA seasonal order",fc.arima_seasonal_order)
        kv("Prophet uncertainty samples",fc.prophet_uncertainty_samples)

st.markdown('<div class="sp-sec">Risk & uncertainty</div><div class="sp-help">How forecast reliability and demand anomalies are assessed.</div>',unsafe_allow_html=True)
a,b=st.columns([1.05,1],gap="small")
with a:
    with st.container(border=True):
        head("◈","Confidence score composition","Configured contribution of each signal","#805ad5","#f1edff")
        weight("Accuracy",risk.weights.accuracy)
        weight("Precision",risk.weights.precision)
        weight("Model agreement",risk.weights.agreement)
        weight("Data quality",risk.weights.data_quality)
        total=risk.weights.accuracy+risk.weights.precision+risk.weights.agreement+risk.weights.data_quality
        if abs(total-1)<.001: st.caption(f"Weight total: {total:.0%} · balanced")
        else: st.warning(f"Configured weights total {total:.1%}; expected 100%.")
with b:
    with st.container(border=True):
        head("⚑","Anomaly & risk thresholds","Detection and confidence boundaries","#d97706","#fff4e5")
        kv("Anomaly lookback",f"{risk.lookback_days} days")
        kv("Z-score window",f"{risk.zscore_window} days")
        kv("Z-score threshold",risk.zscore_threshold)
        kv("IQR multiplier",risk.iqr_multiplier)
        kv("Demand spike ratio",f"{risk.spike_ratio}×")
        kv("Recent anomaly window",f"{risk.recent_anomaly_days} days")
        kv("High-risk threshold",risk.high_threshold)
        kv("Low-risk threshold",risk.low_threshold)

st.markdown('<div class="sp-sec">Inventory policy</div><div class="sp-help">Service and ordering assumptions used by replenishment recommendations.</div>',unsafe_allow_html=True)
a,b,c=st.columns(3,gap="small")
with a:
    with st.container(border=True):
        head("✓","Service target","Target demand coverage","#0b9877","#e7f7f2")
        st.markdown(f'<div class="sp-val">{inv.service_level:.0%}</div>',unsafe_allow_html=True)
        st.progress(float(inv.service_level))
        st.caption("Higher targets generally require more safety stock.")
with b:
    with st.container(border=True):
        head("▦","Review cycle","Inventory review frequency")
        st.markdown(f'<div class="sp-val">{inv.review_period_days} days</div>',unsafe_allow_html=True)
        st.caption("Number of days between planned inventory reviews.")
with c:
    with st.container(border=True):
        head("$","Ordering economics","Cost assumption","#805ad5","#f1edff")
        st.markdown(f'<div class="sp-val">${inv.ordering_cost:,.2f}</div>',unsafe_allow_html=True)
        st.caption("Ordering cost used by the inventory policy.")

st.markdown('<div class="sp-sec">Critic & governance</div><div class="sp-help">Validation limits used to challenge and revise agent recommendations.</div>',unsafe_allow_html=True)
a,b,c=st.columns(3,gap="small")
with a:
    with st.container(border=True):
        head("⚖","Revision policy","Feedback loop limits","#d97706","#fff4e5")
        kv("Maximum revisions",critic.max_revisions)
        kv("Model disagreement",f"{critic.model_disagreement_threshold:.0%}")
        kv("Maximum days of cover",critic.max_days_of_cover)
with b:
    with st.container(border=True):
        head("✓","Quality thresholds","Forecast and data checks")
        kv("WAPE threshold",f"{critic.wape_threshold:.0%}")
        kv("Minimum data quality",f"{critic.min_data_quality_score:.0%}")
        kv("Low confidence",critic.low_confidence_threshold)
with c:
    with st.container(border=True):
        head("⚑","Inventory safeguards","Recommendation checks","#0b9877","#e7f7f2")
        kv("Safety stock / lead-time cap",f"{critic.safety_stock_max_lt_multiple}×")
        kv("Large order trigger",f"{critic.large_order_days} days")
        kv("High stockout probability",f"{critic.high_stockout_probability:.0%}")

st.markdown('<div class="sp-sec">Configuration management</div>',unsafe_allow_html=True)
st.markdown("""
<div class="sp-note"><strong>Read-only configuration.</strong> These values reflect the
effective Pydantic configuration loaded from <code>config/settings.yaml</code> and supported
environment overrides. The current API does not expose an authenticated settings-update
endpoint. To change them, update the YAML or environment variables and restart the app.
Secret values are intentionally never shown.</div>
""",unsafe_allow_html=True)
