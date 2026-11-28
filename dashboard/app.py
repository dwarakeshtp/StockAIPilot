"""StockPilot AI Streamlit entry point with persistent accessible theme."""
from __future__ import annotations

import base64
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.environ.setdefault("MPLCONFIGDIR", str(Path("/tmp") / "mpl"))

import streamlit as st

BRAND_ICON_PATH = ROOT / "dashboard" / "assets" / "stockpilot_ai_icon.png"
BRAND_ICON_DATA = base64.b64encode(BRAND_ICON_PATH.read_bytes()).decode("ascii")

st.set_page_config(
    page_title="StockPilot AI",
    page_icon=str(BRAND_ICON_PATH),
    layout="wide",
    initial_sidebar_state="expanded",
)

# Global theme is registered before navigation and therefore applies to every page.
st.markdown("""
<style>
:root {
 --sp-navy:#0d1b2d; --sp-ink:#111c31; --sp-muted:#52647b; --sp-border:#e5eaf2;
 --sp-bg:#f6f8fc; --sp-blue:#286ff0; --sp-green:#159b62; --sp-amber:#c57b13;
 --sp-red:#dc454f; --sp-purple:#8550d7;
}
html,body,[data-testid="stAppViewContainer"]{background:var(--sp-bg);color:var(--sp-ink);}
[data-testid="stHeader"]{background:#f6f8fc!important;z-index:999!important;}
[data-testid="stMainBlockContainer"]{max-width:1800px;padding:4.5rem 1.35rem 2rem!important;position:relative;z-index:1;}
[data-testid="stSidebar"]{background:linear-gradient(180deg,#0c192a 0%,#132942 100%);border-right:1px solid #203650;}
[data-testid="stSidebar"]>div:first-child{padding:1rem .8rem 1.2rem;}
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p{color:#d5dfec;}
[data-testid="stSidebar"] [data-testid="stPageLink"] a{
 border-radius:10px;padding:.62rem .7rem;color:#e3ebf6!important;
 font-size:.88rem;font-weight:650;min-height:42px;
}
[data-testid="stSidebar"] [data-testid="stPageLink"] a:hover{background:#263d5b;color:#fff!important;}
[data-testid="stSidebar"] [data-testid="stPageLink"] a[aria-current="page"]{background:#304968;color:#fff!important;}
[data-testid="stSidebar"] [data-testid="stPageLink"] a span[data-testid="stIconMaterial"]{color:#a9d7ff!important;font-size:1.25rem!important;}
[data-testid="stSidebar"] hr{border-color:#40516a;}
[data-testid="stSidebar"] label{color:#e1e9f3!important;}
[data-testid="stSidebar"] .stButton button{border-radius:9px;border:1px solid #40536b;background:#172b43;color:#eef4fb;}
h1,h2,h3,h4{color:var(--sp-ink);letter-spacing:-.025em;}
h1{font-size:1.75rem!important;font-weight:850!important;}
h2{font-size:1.28rem!important;font-weight:800!important;}
h3{font-size:1.05rem!important;font-weight:750!important;}
p,label,[data-testid="stCaptionContainer"]{color:var(--sp-muted);}
[data-testid="stMetric"]{background:#fff;border:1px solid var(--sp-border);border-radius:15px;padding:.85rem 1rem;box-shadow:0 3px 12px rgba(18,40,75,.045);}
[data-testid="stMetricLabel"]{color:#52647b;font-size:.82rem;font-weight:650;}
[data-testid="stMetricValue"]{color:var(--sp-ink);font-weight:850;}
[data-testid="stVerticalBlockBorderWrapper"]>div{background:#fff;border-color:var(--sp-border)!important;border-radius:15px!important;}
[data-testid="stDataFrame"]{border:1px solid var(--sp-border);border-radius:11px;overflow:hidden;}
.stButton button,.stDownloadButton button,[data-testid="stFormSubmitButton"] button{border-radius:9px;font-weight:650;}
.stButton button[kind="primary"],[data-testid="stFormSubmitButton"] button[kind="primary"]{background:var(--sp-blue);border-color:var(--sp-blue);}
[data-testid="stTabs"] button[aria-selected="true"]{color:var(--sp-blue);border-bottom-color:var(--sp-blue);}
[data-testid="stAlert"]{border-radius:12px;}

/* StockPilot AI brand lockup */
.sp-brand{display:flex;align-items:center;gap:12px;padding:.3rem .2rem 1.15rem;}
.sp-brand-mark{
 width:58px;height:58px;min-width:58px;border-radius:16px;overflow:hidden;
 background:#07152f;display:flex;align-items:center;justify-content:center;
 box-shadow:0 5px 18px rgba(23,160,220,.2),0 0 0 1px rgba(71,190,255,.22);
}
.sp-brand-mark img{width:100%;height:100%;object-fit:cover;display:block;}
.sp-brand-copy{min-width:0;}
.sp-brand-name{color:#fff;font-size:1.13rem;font-weight:900;line-height:1.1;letter-spacing:-.025em;}
.sp-brand-name .sp-ai{color:#21d4e8;}
.sp-brand-sub{color:#c4d2e2;font-size:.72rem;line-height:1.35;margin-top:5px;}
.sp-nav-label{color:#b4c5d9;font-size:.72rem;font-weight:800;letter-spacing:.11em;margin:.4rem .2rem .45rem;}
.sp-sidebar-note{color:#b4c5d9;font-size:.74rem;line-height:1.6;border-top:1px solid #40516a;padding-top:.9rem;margin-top:1rem;}
.sp-title{font-size:2rem;font-weight:900;letter-spacing:-.04em;color:#0b1729;line-height:1.12;}
.sp-subtitle{font-size:.92rem;font-weight:600;color:#354761;margin-top:.3rem;}
.sp-filter{background:#fff;border:1px solid #cbd5e1;border-radius:11px;padding:.62rem .8rem;text-align:center;color:#17263d;font-size:.82rem;font-weight:800;box-shadow:0 2px 8px rgba(18,40,75,.06);}
.sp-step{display:flex;align-items:center;gap:.72rem;padding:.72rem .8rem;border-radius:14px;min-height:66px;}
.sp-step-icon{width:40px;height:40px;border-radius:11px;background:#fff;display:flex;align-items:center;justify-content:center;font-size:1.25rem;font-weight:800;flex-shrink:0;}
.sp-step b{display:block;color:#142238;font-size:.86rem;}
.sp-step span{display:block;color:#344861;font-size:.74rem;font-weight:600;margin-top:.14rem;}
.sp-step-blue{background:#eaf1ff;}.sp-step-blue .sp-step-icon{color:#286ff0;background:#dbe7ff;}
.sp-step-green{background:#e6f7ef;}.sp-step-green .sp-step-icon{color:#159b62;background:#d0f1e0;}
.sp-step-amber{background:#fff2e7;}.sp-step-amber .sp-step-icon{color:#a45e08;background:#ffe7c8;}
.sp-card{background:#fff;border:1px solid var(--sp-border);border-radius:15px;padding:.9rem 1rem;box-shadow:0 3px 12px rgba(18,40,75,.045);height:100%;}
.sp-card-title{font-size:.98rem;font-weight:850;color:#111c31;}
.sp-card-sub{font-size:.76rem;font-weight:600;color:#52647b;margin-top:.12rem;}
.sp-kpi{display:flex;align-items:center;gap:.65rem;}
.sp-kpi-icon{width:40px;height:40px;border-radius:11px;display:flex;align-items:center;justify-content:center;font-size:1.18rem;font-weight:800;flex-shrink:0;}
.sp-kpi-label{font-size:.75rem;color:#465a74;font-weight:750;}
.sp-kpi-value{font-size:1.42rem;font-weight:850;color:#101b30;line-height:1.2;margin-top:.1rem;}
.sp-kpi-foot{font-size:.69rem;color:#087a4b;font-weight:650;margin-top:.12rem;}
.sp-assistant-note{background:#f1efff;border:1px solid #ded6ff;color:#29345d;padding:.75rem .8rem;border-radius:11px;font-size:.76rem;font-weight:600;line-height:1.5;margin:.6rem 0;}
.sp-status{display:flex;gap:.55rem;align-items:flex-start;margin:.65rem 0;}
.sp-status-icon{height:22px;width:22px;border-radius:50%;background:#d9f5e7;color:#087a4b;display:flex;align-items:center;justify-content:center;font-weight:900;flex-shrink:0;}
.sp-status-name{font-size:.75rem;font-weight:750;color:#142238;}
.sp-status-state{font-size:.71rem;color:#087a4b;font-weight:650;}
@media(max-width:950px){[data-testid="stMainBlockContainer"]{padding:.75rem}.sp-title{font-size:1.45rem}}
</style>
""", unsafe_allow_html=True)

home = st.Page("views/overview.py", title="Home", icon=":material/dashboard:", default=True)
orchestrate = st.Page("views/orchestrate.py", title="1. Orchestrate", icon=":material/account_tree:")
settings = st.Page("views/settings.py", title="2. AI Settings", icon=":material/psychology:")
metrics = st.Page("views/metrics.py", title="3. Monitor & Insights", icon=":material/analytics:")
forecast = st.Page("views/forecast.py", title="Forecast Agent", icon=":material/insights:")
risk = st.Page("views/risk.py", title="Risk & Uncertainty", icon=":material/shield:")
inventory = st.Page("views/inventory.py", title="Inventory Planning", icon=":material/inventory_2:")
critic = st.Page("views/critic.py", title="Critic & Approval", icon=":material/verified_user:")
trace = st.Page("views/trace.py", title="Agent Trace", icon=":material/schema:")

navigation = st.navigation(
    [home, orchestrate, settings, metrics, forecast, risk, inventory, critic, trace],
    position="hidden",
)

from dashboard.components.state import render_sidebar  # noqa: E402

with st.sidebar:
    st.markdown(f"""
    <div class="sp-brand">
      <div class="sp-brand-mark">
        <img src="data:image/png;base64,{BRAND_ICON_DATA}" alt="StockPilot AI inventory growth logo">
      </div>
      <div class="sp-brand-copy">
        <div class="sp-brand-name">StockPilot <span class="sp-ai">AI</span></div>
        <div class="sp-brand-sub">AI-Powered Inventory &amp; Replenishment</div>
      </div>
    </div>
    <div class="sp-nav-label">WORKSPACE</div>
    """, unsafe_allow_html=True)
    st.page_link(home, label="Home", icon=":material/dashboard:")
    st.page_link(orchestrate, label="1. Orchestrate", icon=":material/account_tree:")
    st.page_link(settings, label="2. AI Settings", icon=":material/psychology:")
    st.page_link(metrics, label="3. Monitor & Insights", icon=":material/analytics:")
    st.divider()
    with st.expander("Agent details", expanded=False):
        st.page_link(forecast, label="Forecast Agent", icon=":material/insights:")
        st.page_link(risk, label="Risk & Uncertainty", icon=":material/shield:")
        st.page_link(inventory, label="Inventory Planning", icon=":material/inventory_2:")
        st.page_link(critic, label="Critic & Approval", icon=":material/verified_user:")
        st.page_link(trace, label="Agent Trace", icon=":material/schema:")
    st.markdown(
        '<div class="sp-sidebar-note">Demand &amp; inventory intelligence<br><br>'
        'Capstone proof of concept · Inventory inputs are simulated</div>',
        unsafe_allow_html=True,
    )

# Existing data controls remain active; state.py and API calls are not changed.
render_sidebar()
navigation.run()
