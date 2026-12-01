"""Shared semantic colour palette and badge helpers for StockPilot."""
from __future__ import annotations

import streamlit as st

from src.agents.schemas import InventoryAction, RiskLevel, Verdict

RISK_COLORS: dict[str, str] = {
    RiskLevel.LOW: "green",
    RiskLevel.MEDIUM: "orange",
    RiskLevel.HIGH: "red",
}
VERDICT_COLORS: dict[str, str] = {
    Verdict.APPROVED: "green",
    Verdict.APPROVED_WITH_WARNINGS: "orange",
    Verdict.NEEDS_REVISION: "violet",
    Verdict.NEEDS_HUMAN_REVIEW: "red",
}
ACTION_COLORS: dict[str, str] = {
    InventoryAction.REORDER: "blue",
    InventoryAction.EXPEDITE: "red",
    InventoryAction.HOLD: "gray",
}
SEVERITY_ICONS: dict[str, str] = {
    "CRITICAL": ":material/error:",
    "WARNING": ":material/warning:",
    "INFO": ":material/info:",
}
PLOT_COLORS: dict[str, str] = {
    "actual": "#9559E8",
    "arima": "#2874F0",
    "prophet": "#F2A51A",
    "ensemble": "#18A96B",
    "seasonal_naive": "#64748B",
    "band": "rgba(40,116,240,0.14)",
    "anomaly": "#EF5757",
    "stockout": "rgba(239,87,87,0.12)",
}


def verdict_badge(verdict: Verdict) -> None:
    st.badge(verdict.value.replace("_", " "), color=VERDICT_COLORS.get(verdict, "gray"))


def risk_badge(level: RiskLevel) -> None:
    st.badge(f"{level.value} risk", color=RISK_COLORS.get(level, "gray"))


def action_badge(action: InventoryAction) -> None:
    st.badge(action.value, color=ACTION_COLORS.get(action, "gray"))


def pct(value: float | None, digits: int = 0) -> str:
    return "-" if value is None else f"{value:.{digits}%}"


# Display names for forecast models, used everywhere a model is shown.
MODEL_NAMES = {"arima": "ARIMA", "prophet": "Prophet", "ensemble": "Ensemble",
               "seasonal_naive": "Same as last week", "agent_selected": "Agent-selected"}


def model_label(name: object) -> str:
    """``"seasonal_naive"`` -> ``"Same as last week"``; unknown names pass through."""
    return MODEL_NAMES.get(str(name), str(name))
