"""Read-only AI Configuration Studio for StockAIPilot."""
from __future__ import annotations

import html

import streamlit as st

from dashboard.components.state import get_settings, system_info

st.markdown("""
<style>
[data-testid="stMainBlockContainer"]{max-width:100%!important;padding:1.3rem 1.5rem 2rem!important}
/* Hero banner */
.sp-hero{position:relative;overflow:hidden;display:flex;justify-content:space-between;align-items:center;gap:18px;
 padding:24px 28px;margin-bottom:18px;border-radius:18px;
 background:radial-gradient(circle at 88% 20%,rgba(33,212,232,.28),transparent 42%),
            linear-gradient(120deg,#0d1b2d 0%,#16325a 55%,#286ff0 130%);
 box-shadow:0 10px 30px rgba(13,27,45,.18)}
.sp-hero::after{content:"";position:absolute;right:-60px;bottom:-90px;width:260px;height:260px;border-radius:50%;
 background:rgba(255,255,255,.05)}
.sp-eye{color:#7fd8ff;font-size:.68rem;font-weight:850;letter-spacing:.14em;text-transform:uppercase}
.sp-hero .sp-title{color:#fff;font-size:1.85rem;font-weight:900;letter-spacing:-.04em;margin-top:4px}
.sp-hero .sp-sub{color:#c4d2e2;font-size:.84rem;margin-top:6px;max-width:640px;line-height:1.5}
.sp-status{position:relative;z-index:1;display:inline-flex;align-items:center;padding:8px 13px;border-radius:99px;background:rgba(21,155,98,.18);
 border:1px solid rgba(80,220,150,.45);color:#7ff0b8;font-size:.72rem;font-weight:800;white-space:nowrap}
.sp-status b{display:inline-block;width:8px;height:8px;border-radius:50%;background:#3ee08f;margin-right:7px;
 box-shadow:0 0 0 4px rgba(62,224,143,.2)}
/* Section headers */
.sp-sechead{display:flex;align-items:center;gap:11px;margin:26px 0 11px}
.sp-secico{width:34px;height:34px;min-width:34px;border-radius:11px;display:flex;align-items:center;justify-content:center;
 font-size:1rem;color:#fff;background:linear-gradient(135deg,var(--accent),var(--accent2));
 box-shadow:0 4px 12px color-mix(in srgb,var(--accent) 35%,transparent)}
.sp-sec{color:#111c31;font-size:1.05rem;font-weight:850;letter-spacing:-.02em}
.sp-help{color:#718096;font-size:.74rem;margin-top:1px}
/* Cards: coloured top accent picked from the card header's tone */
[data-testid="stVerticalBlock"]:has(> [data-testid="stElementContainer"] .sp-cardhead){border-top:3px solid #286ff0!important;
 transition:transform .15s,box-shadow .15s}
[data-testid="stVerticalBlock"]:has(> [data-testid="stElementContainer"] .sp-cardhead):hover{transform:translateY(-2px);
 box-shadow:0 10px 24px rgba(18,40,75,.09)}
[data-testid="stVerticalBlock"]:has(> [data-testid="stElementContainer"] .sp-cardhead[data-tone="purple"]){border-top-color:#805ad5!important}
[data-testid="stVerticalBlock"]:has(> [data-testid="stElementContainer"] .sp-cardhead[data-tone="green"]){border-top-color:#0b9877!important}
[data-testid="stVerticalBlock"]:has(> [data-testid="stElementContainer"] .sp-cardhead[data-tone="amber"]){border-top-color:#d97706!important}
.sp-cardhead{display:flex;align-items:center;gap:10px;margin-bottom:10px}
.sp-ico{width:36px;height:36px;min-width:36px;border-radius:11px;display:flex;align-items:center;justify-content:center;
 background:var(--soft);color:var(--accent);font-size:1.05rem;font-weight:800;
 border:1px solid color-mix(in srgb,var(--accent) 18%,transparent)}
.sp-ct{color:#17263d;font-size:.86rem;font-weight:850}
.sp-cs{color:#7b899d;font-size:.68rem;margin-top:2px}
.sp-kv{display:flex;justify-content:space-between;align-items:center;gap:10px;padding:8px 0;
 border-bottom:1px dashed #e5eaf2;color:#586b83;font-size:.75rem}
.sp-kv:last-child{border:0}
.sp-kv strong{color:#1b2c45;text-align:right;font-weight:800;background:#f3f6fb;border:1px solid #e5eaf2;
 padding:3px 9px;border-radius:8px;font-size:.72rem;max-width:60%;overflow-wrap:anywhere}
.sp-val{font-size:1.55rem;color:#111c31;font-weight:900;letter-spacing:-.03em;margin:4px 0 2px}
.sp-label{font-size:.7rem;color:#718096;font-weight:650}
/* Headline KPI tiles */
.sp-kpi{display:flex;align-items:center;gap:14px;margin:0;padding:4px 0 8px}
.sp-kpi .sp-ico{width:50px;height:50px;min-width:50px;border-radius:14px;font-size:1.35rem;color:#fff;border:0;
 background:linear-gradient(135deg,var(--accent),var(--accent2));
 box-shadow:0 6px 16px color-mix(in srgb,var(--accent) 30%,transparent)}
.sp-kpi .sp-ct{font-size:.68rem;color:#64748b;font-weight:800;text-transform:uppercase;letter-spacing:.07em}
.sp-note{display:flex;gap:12px;padding:14px 16px;background:linear-gradient(120deg,#f0f6ff,#f6f1ff);
 border:1px solid #dce8f8;border-left:4px solid #286ff0;border-radius:12px;color:#456184;font-size:.76rem;line-height:1.55}
.sp-note-ico{font-size:1.2rem}
.sp-weight{display:flex;align-items:center;gap:10px;margin:11px 0}
.sp-wlabel{min-width:115px;color:#3c4f68;font-size:.74rem;font-weight:750}
.sp-track{height:10px;flex:1;background:#edf1f6;border-radius:99px;overflow:hidden}
.sp-fill{height:100%;background:linear-gradient(90deg,#367cf5,#8b5cf6);border-radius:99px}
.sp-wval{min-width:42px;text-align:center;color:#4c3a9a;background:#f1edff;border-radius:7px;padding:2px 0;
 font-size:.72rem;font-weight:850}
.sp-big{display:flex;align-items:baseline;gap:6px}
.sp-big .sp-val{font-size:2rem}
.sp-big span{color:#8491a3;font-size:.8rem;font-weight:700}
@media(max-width:850px){.sp-hero{align-items:flex-start;flex-direction:column}.sp-hero .sp-title{font-size:1.45rem}}
</style>
""", unsafe_allow_html=True)

def esc(v):
    return html.escape(str(v))

def kv(label, value):
    st.markdown(f'<div class="sp-kv"><span>{esc(label)}</span><strong>{esc(value)}</strong></div>', unsafe_allow_html=True)

TONES = {"#2874f0": "blue", "#805ad5": "purple", "#0b9877": "green", "#d97706": "amber"}

def section(icon, title, helptext, accent="#286ff0", accent2="#8b5cf6"):
    st.markdown(f'<div class="sp-sechead"><div class="sp-secico" style="--accent:{accent};--accent2:{accent2}">{icon}</div><div><div class="sp-sec">{esc(title)}</div><div class="sp-help">{esc(helptext)}</div></div></div>', unsafe_allow_html=True)

def head(icon, title, subtitle, accent="#2874f0", soft="#eaf1ff"):
    st.markdown(f'<div class="sp-cardhead" data-tone="{TONES.get(accent, "blue")}"><div class="sp-ico" style="--accent:{accent};--soft:{soft}">{icon}</div><div><div class="sp-ct">{esc(title)}</div><div class="sp-cs">{esc(subtitle)}</div></div></div>', unsafe_allow_html=True)

def weight(label, value):
    pct=max(0,min(100,round(value*100)))
    st.markdown(f'<div class="sp-weight"><div class="sp-wlabel">{esc(label)}</div><div class="sp-track"><div class="sp-fill" style="width:{pct}%"></div></div><div class="sp-wval">{pct}%</div></div>', unsafe_allow_html=True)

st.markdown("""
<div class="sp-hero"><div><div class="sp-eye">StockPilot AI · Control plane</div>
<div class="sp-title">AI Configuration Studio</div>
<div class="sp-sub">Understand the models, forecasting rules, risk thresholds and inventory policies behind agent decisions.</div></div>
<div class="sp-status"><b></b>Effective configuration loaded</div></div>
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
metrics=[("🧠","Configured LLM provider",provider,"Runtime: "+str(runtime_llm),"#286ff0","#21d4e8","blue"),
         ("📈","Forecast horizon",f"{fc.horizon} days","Demand planning window","#805ad5","#c084fc","purple"),
         ("📦","Products in dataset",f'{info.get("items",data.n_items):,}',"Available from backend","#0b9877","#34d399","green")]
for col,(ico,label,value,sub,acc,acc2,tone) in zip(cols,metrics, strict=False):
    with col, st.container(border=True):
        st.markdown(f'<div class="sp-cardhead sp-kpi" data-tone="{tone}"><div class="sp-ico" style="--accent:{acc};--accent2:{acc2}">{ico}</div><div><div class="sp-ct">{esc(label)}</div><div class="sp-val">{esc(value)}</div><div class="sp-label">{esc(sub)}</div></div></div>',unsafe_allow_html=True)

section("◉","Runtime & dataset","What the running backend is currently serving.","#286ff0","#21d4e8")
a,b,c=st.columns(3,gap="small")
with a, st.container(border=True):
    head("◉","Data source","Active dataset metadata")
    kv("Source",info.get("data_source","—"))
    kv("Store / category",f'{info.get("store_id") or "—"} / {info.get("category") or "—"}')
    kv("Products",f'{info.get("items",0):,}')
with b, st.container(border=True):
    head("◷","History window","Forecasting data context","#805ad5","#f1edff")
    kv("History start",info.get("history_start","—"))
    kv("History end",info.get("history_end","—"))
    kv("Forecast origin",info.get("forecast_origin","—"))
with c, st.container(border=True):
    head("⚡","Runtime LLM","Effective backend description","#0b9877","#e7f7f2")
    kv("Runtime",runtime_llm)
    kv("Configured provider",provider)
    kv("Model",model)

section("🧠","AI model configuration","Controls AI-assisted narration and provider behaviour, separately from statistical forecasting.","#805ad5","#c084fc")
a,b,c=st.columns(3,gap="small")
with a, st.container(border=True):
    head("🧠","Provider & model","LLM connection settings")
    kv("Provider",provider)
    kv("Selected model",model)
    kv("Fallback enabled","Yes" if llm.enable_fallback else "No")
    kv("Agent narration","All agents" if llm.narrate_all_agents else "Selective")
    if llm.provider=="openrouter":
        kv("API credential","Configured" if llm.openrouter_api_key else "Not configured")
    elif llm.provider=="cohere":
        kv("API credential","Configured" if llm.cohere_api_key else "Not configured")
with b, st.container(border=True):
    head("✧","Generation behaviour","Response parameters","#805ad5","#f1edff")
    kv("Temperature",f"{llm.temperature:.2f}")
    kv("Maximum tokens",f"{llm.max_tokens:,}")
    kv("Request timeout",f"{llm.timeout_seconds}s")
with c, st.container(border=True):
    head("ⓘ","What this affects","Business interpretation","#0b9877","#e7f7f2")
    st.write("These parameters influence AI-generated explanations and narration. They do not independently choose the statistical forecasting model.")
    st.caption("Secret values are never displayed.")

section("📈","Forecast intelligence","Parameters used to select and evaluate demand forecasting models.","#286ff0","#8b5cf6")
a,b,c=st.columns(3,gap="small")
with a, st.container(border=True):
    head("📈","Forecast window","Horizon and seasonality")
    kv("Forecast horizon",f"{fc.horizon} days")
    kv("Seasonal period",f"{fc.seasonal_period} days")
    kv("Prediction interval",f"{fc.interval_width:.0%}")
with b, st.container(border=True):
    head("◷","Model evaluation","Backtesting configuration","#805ad5","#f1edff")
    kv("Backtest folds",fc.backtest_folds)
    kv("Selection metric",fc.selection_metric.upper())
    kv("ARIMA fit window",f"{fc.arima_fit_window} days")
with c, st.container(border=True):
    head("⚙","Model parameters","Configured search space","#0b9877","#e7f7f2")
    kv("ARIMA order candidates",len(fc.arima_order_grid))
    kv("ARIMA seasonal order",fc.arima_seasonal_order)
    kv("Prophet uncertainty samples",fc.prophet_uncertainty_samples)

section("◈","Risk & uncertainty","How forecast reliability and demand anomalies are assessed.","#d97706","#f59e0b")
a,b=st.columns([1.05,1],gap="small")
with a, st.container(border=True):
    head("◈","Confidence score composition","Configured contribution of each signal","#805ad5","#f1edff")
    weight("Accuracy",risk.weights.accuracy)
    weight("Precision",risk.weights.precision)
    weight("Model agreement",risk.weights.agreement)
    weight("Data quality",risk.weights.data_quality)
    total=risk.weights.accuracy+risk.weights.precision+risk.weights.agreement+risk.weights.data_quality
    if abs(total-1)<.001:
        st.caption(f"Weight total: {total:.0%} · balanced")
    else:
        st.warning(f"Configured weights total {total:.1%}; expected 100%.")
with b, st.container(border=True):
    head("⚑","Anomaly & risk thresholds","Detection and confidence boundaries","#d97706","#fff4e5")
    kv("Anomaly lookback",f"{risk.lookback_days} days")
    kv("Z-score window",f"{risk.zscore_window} days")
    kv("Z-score threshold",risk.zscore_threshold)
    kv("IQR multiplier",risk.iqr_multiplier)
    kv("Demand spike ratio",f"{risk.spike_ratio}×")
    kv("Recent anomaly window",f"{risk.recent_anomaly_days} days")
    kv("High-risk threshold",risk.high_threshold)
    kv("Low-risk threshold",risk.low_threshold)

section("📦","Inventory policy","Service and ordering assumptions used by replenishment recommendations.","#0b9877","#34d399")
a,b,c=st.columns(3,gap="small")
with a, st.container(border=True):
    head("✓","Service target","Target demand coverage","#0b9877","#e7f7f2")
    st.markdown(f'<div class="sp-big"><div class="sp-val">{inv.service_level:.0%}</div><span>service level</span></div>',unsafe_allow_html=True)
    st.progress(float(inv.service_level))
    st.caption("Higher targets generally require more safety stock.")
with b, st.container(border=True):
    head("▦","Review cycle","Inventory review frequency")
    st.markdown(f'<div class="sp-big"><div class="sp-val">{inv.review_period_days}</div><span>days</span></div>',unsafe_allow_html=True)
    st.caption("Number of days between planned inventory reviews.")
with c, st.container(border=True):
    head("$","Ordering economics","Cost assumption","#805ad5","#f1edff")
    st.markdown(f'<div class="sp-big"><div class="sp-val">${inv.ordering_cost:,.2f}</div><span>per order</span></div>',unsafe_allow_html=True)
    st.caption("Ordering cost used by the inventory policy.")

section("⚖","Critic & governance","Validation limits used to challenge and revise agent recommendations.","#dc454f","#f97316")
a,b,c=st.columns(3,gap="small")
with a, st.container(border=True):
    head("⚖","Revision policy","Feedback loop limits","#d97706","#fff4e5")
    kv("Maximum revisions",critic.max_revisions)
    kv("Model disagreement",f"{critic.model_disagreement_threshold:.0%}")
    kv("Maximum days of cover",critic.max_days_of_cover)
with b, st.container(border=True):
    head("✓","Quality thresholds","Forecast and data checks")
    kv("WAPE threshold",f"{critic.wape_threshold:.0%}")
    kv("Minimum data quality",f"{critic.min_data_quality_score:.0%}")
    kv("Low confidence",critic.low_confidence_threshold)
with c, st.container(border=True):
    head("⚑","Inventory safeguards","Recommendation checks","#0b9877","#e7f7f2")
    kv("Safety stock / lead-time cap",f"{critic.safety_stock_max_lt_multiple}×")
    kv("Large order trigger",f"{critic.large_order_days} days")
    kv("High stockout probability",f"{critic.high_stockout_probability:.0%}")

section("⚙","Configuration management","Where these values come from and how to change them.","#52647b","#94a3b8")
st.markdown("""
<div class="sp-note"><div class="sp-note-ico">🔒</div><div><strong>Read-only configuration.</strong> These values reflect the
effective Pydantic configuration loaded from <code>config/settings.yaml</code> and supported
environment overrides. The current API does not expose an authenticated settings-update
endpoint. To change them, update the YAML or environment variables and restart the app.
Secret values are intentionally never shown.</div></div>
""",unsafe_allow_html=True)
