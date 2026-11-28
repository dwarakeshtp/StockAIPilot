"""Orchestrate page: run the existing LangGraph workflow without replacing it."""
from __future__ import annotations

import streamlit as st

from dashboard.components.state import (
    demo_items, get_product, results, run_pipeline, selected_item, selected_result,
)

st.title("1. Orchestrate")
st.caption("Run the end-to-end demand forecasting, risk, inventory planning and critic workflow.")

item_id = selected_item()
if item_id:
    product = get_product(item_id)
    st.subheader(product.name)
    st.caption(f"Selected product: `{item_id}` · {product.department}")
else:
    st.info("Choose a product in the sidebar controls.")

left, right = st.columns(2)
with left:
    if st.button("▶ Run selected product", type="primary", use_container_width=True, disabled=not item_id):
        run_pipeline([item_id])
        st.rerun()
with right:
    if st.button("Run full demo portfolio", use_container_width=True):
        run_pipeline(demo_items())
        st.rerun()

result = selected_result()
if result:
    st.divider()
    st.subheader("Latest workflow result")
    cols = st.columns(4)
    cols[0].metric("Forecast model", result.forecast.model_used)
    cols[1].metric("Risk level", result.risk.risk_level.value)
    cols[2].metric("Recommendation", result.inventory.action.value)
    cols[3].metric("Critic verdict", result.critic.verdict.value)
    st.info(result.critic.explanation)
else:
    st.info("No result for the selected product yet. Run the workflow to see the agent outputs.")
