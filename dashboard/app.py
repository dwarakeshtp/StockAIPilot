"""StockPilot AI Streamlit entry point.

The visual theme is installed here, before navigation runs, so every page uses
the same colors, spacing, typography and component styling.
Run from repository root: streamlit run dashboard/app.py
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.environ.setdefault("MPLCONFIGDIR", str(Path("/tmp") / "mpl"))

import streamlit as st

st.set_page_config(
    page_title="StockPilot AI",
    page_icon=":material/inventory_2:",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
:root {
  --sp-navy:#0d1b2d; --sp-navy-soft:#172b43; --sp-ink:#111c31;
  --sp-muted:#64748b; --sp-border:#e5eaf2; --sp-bg:#f6f8fc;
  --sp-blue:#286ff0; --sp-green:#19ad70; --sp-amber:#f3ad27;
  --sp-red:#ef5b61; --sp-purple:#9658ed;
}
html, body, [data-testid="stAppViewContainer"] {background:var(--sp-bg); color:var(--sp-ink);}
[data-testid="stHeader"] {background:rgba(246,248,252,.96);}
[data-testid="stMainBlockContainer"] {max-width:1800px; padding:1rem 1.35rem 2rem;}
[data-testid="stSidebar"] {background:linear-gradient(180deg,#0c192a 0%,#132942 100%); border-right:1px solid #203650;}
[data-testid="stSidebar"] > div:first-child {padding:1rem .8rem 1.2rem;}
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {color:#c3cfdf;}
[data-testid="stSidebar"] [data-testid="stPageLink"] a {
  border-radius:10px; padding:.58rem .68rem; color:#e8eff9 !important;
  font-size:.86rem; font-weight:600;
}
[data-testid="stSidebar"] [data-testid="stPageLink"] a:hover {background:#263d5b;}
[data-testid="stSidebar"] [data-testid="stPageLink"] a[aria-current="page"] {
  background:#304968; color:#fff !important;
}
[data-testid="stSidebar"] hr {border-color:#31445d;}
[data-testid="stSidebar"] .stButton button {
  border-radius:9px; border:1px solid #40536b; background:#172b43; color:#eef4fb;
}
[data-testid="stSidebar"] label {color:#d5deea !important;}
h1,h2,h3,h4 {color:var(--sp-ink); letter-spacing:-.025em;}
h1 {font-size:1.75rem !important; font-weight:850 !important;}
h2 {font-size:1.28rem !important; font-weight:800 !important;}
h3 {font-size:1.05rem !important; font-weight:750 !important;}
p, label, [data-testid="stCaptionContainer"] {color:var(--sp-muted);}
[data-testid="stMetric"] {
  background:#fff; border:1px solid var(--sp-border); border-radius:15px;
  padding:.85rem 1rem; box-shadow:0 3px 12px rgba(18,40,75,.045);
}
[data-testid="stMetricLabel"] {color:#66758c; font-size:.78rem;}
[data-testid="stMetricValue"] {color:var(--sp-ink); font-weight:850;}
[data-testid="stVerticalBlockBorderWrapper"] > div {
  background:#fff; border-color:var(--sp-border) !important; border-radius:15px !important;
}
[data-testid="stDataFrame"] {border:1px solid var(--sp-border); border-radius:11px; overflow:hidden;}
.stButton button, .stDownloadButton button, [data-testid="stFormSubmitButton"] button {
  border-radius:9px; font-weight:650;
}
.stButton button[kind="primary"], [data-testid="stFormSubmitButton"] button[kind="primary"] {
  background:var(--sp-blue); border-color:var(--sp-blue);
}
[data-testid="stTabs"] button[aria-selected="true"] {color:var(--sp-blue); border-bottom-color:var(--sp-blue);}
[data-testid="stAlert"] {border-radius:12px;}
[data-testid="stPlotlyChart"] {border-radius:12px;}
.sp-brand {display:flex;align-items:center;gap:10px;padding:.25rem .2rem 1.15rem;}
.sp-brand-mark {width:37px;height:37px;border-radius:10px;background:linear-gradient(135deg,#19d3c3,#397df4);
  color:#082039;display:flex;align-items:center;justify-content:center;font-size:21px;font-weight:900;}
.sp-brand-name {color:#fff;font-size:1.08rem;font-weight:850;line-height:1.1;}
.sp-brand-sub {color:#b7c7db;font-size:.66rem;margin-top:4px;}
.sp-nav-label {color:#8fa4bf;font-size:.66rem;font-weight:800;letter-spacing:.11em;margin:.4rem .2rem .45rem;}
.sp-sidebar-note {color:#8fa2bb;font-size:.69rem;line-height:1.55;border-top:1px solid #31445d;padding-top:.9rem;margin-top:1rem;}
.sp-title {font-size:1.75rem;font-weight:850;letter-spacing:-.04em;color:#101b30;line-height:1.12;}
.sp-subtitle {font-size:.86rem;color:#52647d;margin-top:.25rem;}
.sp-step {display:flex;align-items:center;gap:.72rem;padding:.72rem .8rem;border-radius:14px;min-height:66px;}
.sp-step-icon {width:40px;height:40px;border-radius:11px;background:#fff;display:flex;align-items:center;justify-content:center;font-size:1.25rem;font-weight:800;flex-shrink:0;}
.sp-step b {display:block;color:#142238;font-size:.86rem;}
.sp-step span {display:block;color:#53657d;font-size:.69rem;margin-top:.12rem;}
.sp-step-blue {background:#eaf1ff;}.sp-step-blue .sp-step-icon{color:#286ff0;background:#dbe7ff;}
.sp-step-green {background:#e6f7ef;}.sp-step-green .sp-step-icon{color:#159b62;background:#d0f1e0;}
.sp-step-amber {background:#fff2e7;}.sp-step-amber .sp-step-icon{color:#c57b13;background:#ffe7c8;}
.sp-card {background:#fff;border:1px solid var(--sp-border);border-radius:15px;padding:.9rem 1rem;box-shadow:0 3px 12px rgba(18,40,75,.045);height:100%;}
.sp-card-title {font-size:.98rem;font-weight:850;color:#111c31;}
.sp-card-sub {font-size:.72rem;color:#71819a;margin-top:.1rem;}
.sp-kpi {display:flex;align-items:center;gap:.65rem;}
.sp-kpi-icon {width:40px;height:40px;border-radius:11px;display:flex;align-items:center;justify-content:center;font-size:1.18rem;font-weight:800;flex-shrink:0;}
.sp-kpi-label {font-size:.7rem;color:#61728b;font-weight:650;}
.sp-kpi-value {font-size:1.42rem;font-weight:850;color:#101b30;line-height:1.2;margin-top:.1rem;}
.sp-kpi-foot {font-size:.65rem;color:#15975e;margin-top:.1rem;}
.sp-assistant-note {background:#f1efff;border:1px solid #e8e3ff;color:#39416a;padding:.7rem .75rem;border-radius:11px;font-size:.72rem;line-height:1.45;margin:.55rem 0;}
.sp-status {display:flex;gap:.55rem;align-items:flex-start;margin:.65rem 0;}
.sp-status-icon {height:22px;width:22px;border-radius:50%;background:#d9f5e7;color:#11975d;display:flex;align-items:center;justify-content:center;font-weight:900;flex-shrink:0;}
.sp-status-name {font-size:.75rem;font-weight:750;color:#142238;}
.sp-status-state {font-size:.67rem;color:#15975e;}
@media(max-width:950px){[data-testid="stMainBlockContainer"]{padding:.75rem}.sp-title{font-size:1.45rem}}
</style>
""", unsafe_allow_html=True)

# All original analytical pages remain registered and available.
home = st.Page("views/overview.py", title="Home", icon=":material/home:", default=True)
orchestrate = st.Page("views/orchestrate.py", title="1. Orchestrate", icon=":material/play_arrow:")
settings = st.Page("views/settings.py", title="2. AI Settings", icon=":material/tune:")
metrics = st.Page("views/metrics.py", title="3. Monitor & Insights", icon=":material/monitoring:")
forecast = st.Page("views/forecast.py", title="Forecast Agent", icon=":material/insights:")
risk = st.Page("views/risk.py", title="Risk & Uncertainty", icon=":material/warning:")
inventory = st.Page("views/inventory.py", title="Inventory Planning", icon=":material/inventory_2:")
critic = st.Page("views/critic.py", title="Critic & Approval", icon=":material/gavel:")
trace = st.Page("views/trace.py", title="Agent Trace", icon=":material/account_tree:")

navigation = st.navigation(
    [home, orchestrate, settings, metrics, forecast, risk, inventory, critic, trace],
    position="hidden",
)

from dashboard.components.state import render_sidebar  # noqa: E402

with st.sidebar:
    st.markdown("""
    <div class="sp-brand">
      <div class="sp-brand-mark">▥</div>
      <div><div class="sp-brand-name">StockPilot AI</div>
      <div class="sp-brand-sub">AI-Powered Inventory &amp; Replenishment</div></div>
    </div>
    <div class="sp-nav-label">WORKSPACE</div>
    """, unsafe_allow_html=True)
    st.page_link(home, label="Home", icon=":material/home:")
    st.page_link(orchestrate, label="1. Orchestrate", icon=":material/play_arrow:")
    st.page_link(settings, label="2. AI Settings", icon=":material/tune:")
    st.page_link(metrics, label="3. Monitor & Insights", icon=":material/monitoring:")
    st.divider()
    with st.expander("Agent details", expanded=False):
        st.page_link(forecast, label="Forecast Agent")
        st.page_link(risk, label="Risk & Uncertainty")
        st.page_link(inventory, label="Inventory Planning")
        st.page_link(critic, label="Critic & Approval")
        st.page_link(trace, label="Agent Trace")
    st.markdown(
        '<div class="sp-sidebar-note">Demand &amp; inventory intelligence<br><br>'
        'Capstone proof of concept · Inventory inputs are simulated</div>',
        unsafe_allow_html=True,
    )

# Preserve the original product picker, search, Run item and Run all controls.
render_sidebar()
navigation.run()
