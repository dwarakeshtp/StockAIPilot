"""StockPilot AI Streamlit entry point with accessible, compact sidebar navigation."""
from __future__ import annotations

import base64
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.environ.setdefault("MPLCONFIGDIR", str(Path("/tmp") / "mpl"))

import streamlit as st  # noqa: E402 - after the sys.path setup above

from dashboard.components.cards import CARD_CSS  # noqa: E402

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
[data-testid="stSidebar"]{
 background:linear-gradient(180deg,#0b192b 0%,#11263f 55%,#152d49 100%)!important;
 border-right:1px solid #263f5c;
}
[data-testid="stSidebar"]>div:first-child{padding:1rem .8rem 1.2rem;}
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p{color:#d5dfec;}
[data-testid="stSidebar"] [data-testid="stPageLink"] a{
 border-radius:10px;padding:.68rem .78rem;color:#e3edf8!important;
 font-size:.9rem;font-weight:700;min-height:44px;border:1px solid transparent;
 transition:background .15s ease,border-color .15s ease;
}
[data-testid="stSidebar"] [data-testid="stPageLink"] a:hover{
 background:#263f5d!important;color:#fff!important;border-color:#3d6389;
}
[data-testid="stSidebar"] [data-testid="stPageLink"] a[aria-current="page"]{
 background:linear-gradient(90deg,#245fae,#1d477a)!important;color:#fff!important;
 border:1px solid #62a9f4!important;font-weight:800!important;
 box-shadow:inset 4px 0 0 #8ed0ff,0 3px 12px rgba(0,0,0,.14);
}
[data-testid="stSidebar"] [data-testid="stPageLink"] a span[data-testid="stIconMaterial"]{
 color:#a9d7ff!important;font-size:1.22rem!important;
}
[data-testid="stSidebar"] [data-testid="stPageLink"] a[aria-current="page"] span{color:#fff!important;}
[data-testid="stSidebar"] hr{border-color:#40516a;}
[data-testid="stSidebar"] label{color:#e1e9f3!important;}


/* Remove excess Streamlit block spacing inside System details */
[data-testid="stSidebar"] [data-testid="stExpander"] [data-testid="stExpanderDetails"] [data-testid="stVerticalBlock"] {
    gap: .22rem !important;
}
[data-testid="stSidebar"] [data-testid="stExpander"] [data-testid="stExpanderDetails"] [data-testid="stMarkdown"] {
    margin: 0 !important;
    padding: 0 !important;
}
[data-testid="stSidebar"] [data-testid="stExpander"] [data-testid="stExpanderDetails"] [data-testid="stMarkdownContainer"] p {
    margin: 0 !important;
    padding: 0 !important;
}
[data-testid="stSidebar"] .sp-system-details {
    display: flex;
    flex-direction: column;
    gap: 4px;
    margin: 0 !important;
    padding: 0 !important;
    color: #edf4ff !important;
    font-size: .76rem;
    line-height: 1.3 !important;
}
[data-testid="stSidebar"] .sp-system-details .sp-system-heading {
    color: #8fd0ff !important;
    font-size: .67rem;
    font-weight: 850;
    letter-spacing: .09em;
    margin: 5px 0 2px !important;
    padding: 0 !important;
    line-height: 1.2 !important;
}
[data-testid="stSidebar"] .sp-system-details .sp-system-row {
    margin: 0 !important;
    padding: 0 !important;
    line-height: 1.3 !important;
    color: #edf4ff !important;
    font-weight: 550;
}
[data-testid="stSidebar"] .sp-system-details .sp-system-row strong {
    color: #ffffff !important;
    font-weight: 750 !important;
}
[data-testid="stSidebar"] .sp-system-details code {
    background: #29435f !important;
    color: #ffffff !important;
    border: 1px solid #496987 !important;
    padding: 1px 4px !important;
    border-radius: 4px !important;
    font-size: .72rem !important;
}
[data-testid="stSidebar"] .sp-system-details .sp-system-note {
    color: #c9d9eb !important;
    font-size: .70rem;
    line-height: 1.3 !important;
    margin: 3px 0 0 !important;
    padding: 0 !important;
}

/* Readable technical metadata inside the dark sidebar */
[data-testid="stSidebar"] [data-testid="stCaptionContainer"],
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p,
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] code {
 color:#edf4ff!important;
 opacity:1!important;
 font-size:.78rem!important;
 font-weight:600!important;
 line-height:1.55!important;
}
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] code {
 background:#29435f!important;
 color:#ffffff!important;
 border:1px solid #496987!important;
 padding:2px 5px!important;
 border-radius:5px!important;
}
[data-testid="stSidebar"] [data-testid="stExpander"] [data-testid="stCaptionContainer"] {
 margin-bottom:.25rem!important;
}

[data-testid="stSidebar"] .stButton button{
 border-radius:9px;border:1px solid #40536b;background:#172b43;color:#eef4fb;
}
/* High-contrast Agent Hub expander heading */
[data-testid="stSidebar"] [data-testid="stExpander"]{border:0!important;margin-top:10px;}
[data-testid="stSidebar"] [data-testid="stExpander"] details{
 border:1px solid #496687!important;border-radius:11px!important;overflow:hidden;
}
[data-testid="stSidebar"] [data-testid="stExpander"] summary{
 background:#1b3552!important;color:#fff!important;padding:12px 13px!important;
 min-height:48px;font-size:.93rem!important;font-weight:800!important;
}
[data-testid="stSidebar"] [data-testid="stExpander"] summary p{
 color:#fff!important;font-size:.93rem!important;font-weight:800!important;
}
[data-testid="stSidebar"] [data-testid="stExpander"] summary:hover{background:#294967!important;}
[data-testid="stSidebar"] [data-testid="stExpander"] [data-testid="stExpanderDetails"] {
 background:#10243a!important;
 border-top:1px solid #496687!important;
}

[data-testid="stSidebar"] [data-testid="stExpander"] summary svg{color:#bfe2ff!important;}
[data-testid="stSidebar"] a:focus-visible,
[data-testid="stSidebar"] summary:focus-visible{
 outline:2px solid #73c6ff!important;outline-offset:3px;
}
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
/* Long labels wrap instead of being cut off with an ellipsis (e.g. narrow Copilot panel). */
.stButton button p{white-space:normal;overflow:visible;text-overflow:clip;line-height:1.3;}
button:is([kind="primary"],[kind="primaryFormSubmit"]){background:var(--sp-blue)!important;border-color:var(--sp-blue)!important;color:#fff!important;box-shadow:0 3px 10px rgba(40,111,240,.25);}
button:is([kind="primary"],[kind="primaryFormSubmit"]) p{color:#fff!important;font-weight:750;}
button:is([kind="primary"],[kind="primaryFormSubmit"]):is(:hover,:focus,:active){background:#1d5bd0!important;border-color:#1d5bd0!important;color:#fff!important;}
button:is([kind="primary"],[kind="primaryFormSubmit"]):disabled{background:#e8eef8!important;border-color:#c9d6ea!important;box-shadow:none;}
button:is([kind="primary"],[kind="primaryFormSubmit"]):disabled p{color:#5b6f8a!important;}
button:is([kind="secondary"],[kind="secondaryFormSubmit"]) p{color:var(--sp-ink)!important;}
[data-testid="stSidebar"] .stButton button p{color:#eef4fb!important;}
/* Tabs as a pill segmented control (Streamlit 1.67 react-aria tabs) */
[data-testid="stTabs"] [role="tablist"]{gap:4px;background:#fff;border:1px solid var(--sp-border)!important;border-radius:13px;padding:5px;width:fit-content;max-width:100%;box-shadow:0 3px 12px rgba(18,40,75,.05);margin-bottom:.6rem;}
[data-testid="stTabs"] [role="tablist"]::before,[data-testid="stTabs"] [role="tablist"]::after,[data-testid="stTabs"] .react-aria-SelectionIndicator{display:none!important;}
[data-testid="stTabs"] [data-testid="stTab"]{height:auto;padding:8px 18px;border-radius:9px;background:transparent;border:0!important;cursor:pointer;transition:background .15s,box-shadow .15s;}
[data-testid="stTabs"] [data-testid="stTab"] p{color:var(--sp-muted);font-weight:650;font-size:.9rem;}
[data-testid="stTabs"] [data-testid="stTab"]:hover{background:#f1f5fc;}
[data-testid="stTabs"] [data-testid="stTab"]:hover p{color:var(--sp-ink);}
[data-testid="stTabs"] [data-testid="stTab"][aria-selected="true"]{background:var(--sp-blue);box-shadow:0 3px 10px rgba(40,111,240,.25);}
[data-testid="stTabs"] [data-testid="stTab"][aria-selected="true"]:hover{background:#1d5bd0;}
[data-testid="stTabs"] [data-testid="stTab"][aria-selected="true"] p{color:#fff!important;font-weight:750;}
[data-testid="stAlert"]{border-radius:12px;}

/* StockPilot AI brand lockup */
.sp-brand{display:flex;align-items:center;gap:12px;padding:.3rem .2rem 1.1rem;}
.sp-brand-mark{
 width:54px;height:54px;min-width:54px;border-radius:15px;overflow:hidden;
 background:#07152f;display:flex;align-items:center;justify-content:center;
 box-shadow:0 5px 18px rgba(23,160,220,.2),0 0 0 1px rgba(71,190,255,.22);
}
.sp-brand-mark img{width:100%;height:100%;object-fit:cover;display:block;}
.sp-brand-copy{min-width:0;}
.sp-brand-name{color:#fff;font-size:1.12rem;font-weight:900;line-height:1.1;letter-spacing:-.025em;}
.sp-brand-name .sp-ai{color:#21d4e8;}
.sp-brand-sub{color:#c4d2e2;font-size:.70rem;line-height:1.35;margin-top:5px;}
.sp-nav-label{color:#8fb5d9!important;font-size:.69rem;font-weight:850;letter-spacing:.13em;margin:.35rem .25rem .5rem;}
.sp-sidebar-note{color:#afc2d8;font-size:.74rem;line-height:1.55;border-top:1px solid #354d69;padding-top:.85rem;margin-top:1rem;}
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
st.markdown(f"<style>{CARD_CSS}</style>", unsafe_allow_html=True)

# Three planner screens (Home inbox -> Review -> Item analysis) plus supporting pages.
home = st.Page("views/overview.py", title="Home", icon=":material/dashboard:", default=True)
critic = st.Page("views/critic.py", title="Review & Approval", icon=":material/verified_user:")
analysis = st.Page("views/analysis.py", title="Item Analysis", icon=":material/insights:")
trace = st.Page("views/trace.py", title="Execution Trace", icon=":material/schema:")
orchestrate = st.Page("views/orchestrate.py", title="Orchestrate", icon=":material/account_tree:")
metrics = st.Page("views/metrics.py", title="Insights", icon=":material/analytics:")
settings = st.Page("views/settings.py", title="AI Settings", icon=":material/psychology:")

navigation = st.navigation(
    [home, critic, analysis, trace, orchestrate, metrics, settings],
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
    st.page_link(critic, label="Review & Approval", icon=":material/verified_user:")
    st.page_link(analysis, label="Item Analysis", icon=":material/insights:")
    st.page_link(trace, label="Execution Trace", icon=":material/schema:")
    st.divider()
    st.page_link(orchestrate, label="Orchestrate", icon=":material/account_tree:")
    st.page_link(metrics, label="Insights", icon=":material/analytics:")
    st.page_link(settings, label="AI Settings", icon=":material/psychology:")
    st.markdown(
        '<div class="sp-sidebar-note">Demand &amp; inventory intelligence<br>'
        'AI-driven forecasting and replenishment</div>',
        unsafe_allow_html=True,
    )

# Product selection, search, run controls and system details are rendered here.
render_sidebar()
navigation.run()
