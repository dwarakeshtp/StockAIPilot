"""Item Analysis: the Forecast, Risk and Inventory agents' workspaces as tabs of one page."""

from __future__ import annotations

import runpy
from pathlib import Path

import streamlit as st

from dashboard.components.state import selected_result

SECTIONS = Path(__file__).resolve().parents[1] / "sections"
TABS = ((":material/show_chart: Forecast", "forecast"),
        (":material/shield: Risk & uncertainty", "risk"),
        (":material/inventory_2: Inventory & what-if", "inventory"))

if selected_result() is None:
    st.info("No agent results for this item yet. Use **Run item** or **Run all** in the sidebar.")
    st.stop()

for tab, (_, name) in zip(st.tabs([label for label, _ in TABS]), TABS, strict=True):
    with tab:
        runpy.run_path(str(SECTIONS / f"{name}.py"), run_name=f"section_{name}")
