"""Controlled demand-shock evaluation using the real next-7-day holdout.

Recent history is perturbed before the pipeline runs; untouched future actuals
remain sealed from the agents and are used only after prediction for scoring.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.config.settings import Settings
from src.data.ingestion import SalesDataset
from src.data.repository import InMemoryRepository
from src.evaluation.metrics import compute_metrics
from src.orchestration.runner import PipelineRunner

SHOCKS = {"baseline": 1.0, "spike_2x": 2.0, "drop_50pct": 0.5}


def apply_recent_shock(
    sales: pd.DataFrame, item_id: str, factor: float, days: int = 7
) -> pd.DataFrame:
    """Return a copy with a deterministic multiplicative shock on one item's tail."""
    if factor <= 0 or days < 1:
        raise ValueError("factor must be positive and days must be at least 1")
    out = sales.copy()
    indexes = out.loc[out["item_id"] == item_id].sort_values("date").tail(days).index
    if len(indexes) < days:
        raise ValueError(f"{item_id} has fewer than {days} history rows")
    out.loc[indexes, "units"] = np.maximum(
        0, np.rint(out.loc[indexes, "units"].astype(float) * factor)
    )
    return out


def evaluate_demand_shocks(
    base: SalesDataset,
    base_params: pd.DataFrame,
    settings: Settings,
    max_items: int = 3,
    shock_days: int = 7,
) -> dict:
    """Compare baseline forecasts with forecasts after recent-history spike/drop shocks.

    Only items with at least seven real future actuals are evaluated. Agents
    receive perturbed history and a future calendar, never future actuals.
    """
    actuals = base.future_actuals
    if actuals is None or actuals.empty:
        return {
            "n_items": 0, "n_scenarios": 0, "scenarios": [],
            "reason": "No real future actuals are available for shock scoring.",
        }

    eligible = sorted(set(base.sales["item_id"]) & set(actuals["item_id"]))
    rows: list[dict] = []
    for item_id in eligible[:max_items]:
        item_actuals = actuals[actuals["item_id"] == item_id].sort_values("date")
        if len(item_actuals) < 7:
            continue

        for scenario, factor in SHOCKS.items():
            sales = (
                base.sales.copy()
                if factor == 1.0
                else apply_recent_shock(base.sales, item_id, factor, shock_days)
            )
            scenario_data = SalesDataset(
                sales=sales,
                future_calendar=base.future_calendar.copy(),
                source=f"{base.source}+{scenario}",
                future_actuals=None,
            )
            repo = InMemoryRepository(settings, dataset=scenario_data)
            repo.__dict__["inventory_params"] = base_params.copy()
            result = PipelineRunner(settings, repository=repo).run_item(item_id)

            forecast = pd.DataFrame([
                {"date": pd.Timestamp(point.date), "yhat": float(point.yhat)}
                for point in result.forecast.forecast
            ])
            scored = forecast.merge(item_actuals[["date", "units"]], on="date", how="inner").head(7)
            if scored.empty:
                continue

            metrics = compute_metrics(scored["units"], scored["yhat"])
            rows.append({
                "item_id": item_id,
                "scenario": scenario,
                "history_shock_factor": factor,
                "shock_days": shock_days,
                "model": result.forecast.model_used,
                "mae": metrics.mae,
                "rmse": metrics.rmse,
                "wape": metrics.wape,
                "n": metrics.n,
                "risk_signal_detected": bool(
                    result.risk.spike_detected or result.risk.drop_detected
                ),
                "risk_level": result.risk.risk_level.value,
            })

    baseline = {r["item_id"]: r for r in rows if r["scenario"] == "baseline"}
    for row in rows:
        base_row = baseline.get(row["item_id"])
        if row["scenario"] != "baseline" and base_row:
            denominator = max(float(base_row["mae"]), 1e-9)
            row["mae_change_vs_baseline_pct"] = round(
                (float(row["mae"]) - float(base_row["mae"])) / denominator * 100, 2
            )
        else:
            row["mae_change_vs_baseline_pct"] = 0.0

    return {
        "n_items": len({r["item_id"] for r in rows}),
        "n_scenarios": len(rows),
        "shock_days": shock_days,
        "holdout_days": 7,
        "scenarios": rows,
        "method": (
            "Perturb the last seven observed history days, rerun the full agent pipeline, "
            "and score its next-seven-day forecast against untouched real holdout actuals. "
            "Holdout actuals are not passed to agents."
        ),
    }
