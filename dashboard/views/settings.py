"""Read-only view of the active backend and model configuration."""
from __future__ import annotations

import streamlit as st

from dashboard.components.state import get_settings, system_info

st.title("2. AI Settings")
st.caption("Review the configuration used by the forecasting and inventory agents.")

try:
    info = system_info()
    settings = get_settings()
except Exception as exc:
    st.error(f"Unable to load application settings: {exc}")
    st.stop()

a, b, c = st.columns(3)
a.metric("LLM Provider", str(info.get("llm", "Configured")))
b.metric("Forecast Horizon", f"{info.get('horizon_days', settings.forecast.horizon)} days")
c.metric("Products in Dataset", f"{info.get('items', 0):,}")

with st.container(border=True):
    st.subheader("Data & Model")
    st.write("**Data source:**", info.get("data_source", "—"))
    st.write("**Store / category:**", f"{info.get('store_id') or '—'} / {info.get('category') or '—'}")
    st.write("**Forecast origin:**", info.get("forecast_origin", "—"))
    st.write("**History range:**", f"{info.get('history_start', '—')} to {info.get('history_end', '—')}")

with st.container(border=True):
    st.subheader("Configuration")
    st.write("**LLM provider:**", settings.llm.provider)
    st.write("**Forecast horizon:**", f"{settings.forecast.horizon} days")
    st.write("**Inventory service level:**", f"{settings.inventory.service_level:.0%}")
    st.write("**Inventory review period:**", f"{settings.inventory.review_period_days} days review period")

st.info("Configuration is displayed read-only. The current backend does not expose an authenticated settings-update endpoint; edit config/settings.yaml and restart the app to change settings.")
