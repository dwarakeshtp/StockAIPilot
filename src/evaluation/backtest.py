"""Rolling-origin backtesting for any :class:`BaseForecaster`.

For ``folds`` = k and ``horizon`` = h, the model is trained on data up to
``n - k*h`` and evaluated on the next ``h`` days, then the origin moves forward
by ``h`` days. This mimics weekly re-forecasting and never uses future data.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.data.cleaning import clean_item_sales
from src.data.features import build_features, build_future_frame
from src.evaluation.metrics import ForecastMetrics, compute_metrics
from src.models.base import BaseForecaster
from src.models.ensemble import average_forecasts

ForecasterFactory = Callable[[], BaseForecaster]


@dataclass
class BacktestResult:
    """Fold-level predictions and aggregate metrics of one model."""

    model_name: str
    predictions: pd.DataFrame  # fold, date, actual, yhat, lower, upper
    metrics: ForecastMetrics


def rolling_origin_backtest(
    factory: ForecasterFactory,
    raw_sales: pd.DataFrame,
    horizon: int,
    folds: int,
    regressors: Sequence[str] = (),
    model_name: str | None = None,
) -> BacktestResult:
    """Run a rolling-origin backtest.

    Args:
        factory: Callable returning a fresh, unfitted forecaster.
        raw_sales: Raw rows for exactly one item. Each fold is cleaned and
            feature-engineered after the chronological split.
        horizon: Days per fold.
        folds: Number of folds.
        regressors: Regressor columns passed to ``predict``.
        model_name: Optional display name (defaults to the forecaster's name).

    Returns:
        A :class:`BacktestResult`.

    Raises:
        ValueError: if the history is too short for the requested folds.
    """
    if horizon < 1 or folds < 1:
        raise ValueError("Horizon and folds must be positive")
    required = {"item_id", "date", "units", "sell_price", "event_name", "event_type", "snap"}
    missing = required - set(raw_sales.columns)
    if missing:
        raise ValueError(f"Raw sales is missing columns: {sorted(missing)}")
    if raw_sales.empty or raw_sales["item_id"].nunique(dropna=True) != 1:
        raise ValueError("Expected nonempty sales history for one item")

    raw = raw_sales.copy()
    raw["date"] = pd.to_datetime(raw["date"], errors="raise")
    if raw["date"].isna().any():
        raise ValueError("Raw sales contains invalid dates")
    raw = raw.sort_values("date", kind="stable").drop_duplicates("date", keep="last")
    item_id = raw["item_id"].dropna().iloc[0]
    dates = pd.date_range(raw["date"].min(), raw["date"].max(), freq="D")
    data = raw.set_index("date").reindex(dates)
    data.index.name = "date"
    data = data.reset_index()
    data["item_id"] = item_id
    n = len(data)
    if n <= folds * horizon + 30:
        raise ValueError("History too short for the requested backtest")
    frames = []
    name = model_name
    for fold, k in enumerate(range(folds, 0, -1), start=1):
        cutoff = n - k * horizon
        train_raw = data.iloc[:cutoff].copy()
        test_raw = data.iloc[cutoff : cutoff + horizon].copy()
        cleaned, _ = clean_item_sales(train_raw)
        train = build_features(cleaned)
        future_calendar = test_raw[["date", "event_name", "event_type", "snap"]].copy()
        future = build_future_frame(train, future_calendar, horizon)
        model = factory()
        name = name or model.name
        pred = model.fit(train).predict(future[["date", *regressors]])
        expected_dates = pd.DatetimeIndex(test_raw["date"])
        actual_dates = pd.DatetimeIndex(pd.to_datetime(pred["date"], errors="raise"))
        if len(actual_dates) != len(expected_dates) or not actual_dates.equals(expected_dates):
            raise ValueError("Forecast dates do not match validation dates")
        pred["fold_plausible"] = is_plausible(pred, train["units"])
        actual = pd.to_numeric(test_raw["units"], errors="coerce")
        pred["actual"] = actual.where(np.isfinite(actual) & (actual >= 0)).to_numpy()
        pred["fold"] = fold
        frames.append(pred)
    predictions = pd.concat(frames, ignore_index=True)
    return BacktestResult(
        model_name=name or "model",
        predictions=predictions,
        metrics=compute_metrics(predictions["actual"], predictions["yhat"]),
    )


def is_plausible(forecast: pd.DataFrame, history_units: pd.Series, factor: float = 10.0) -> bool:
    """Return whether a forecast is finite and within the existing sanity cap."""
    cap = factor * max(float(history_units.max()), 1.0)
    values = forecast[["yhat", "lower", "upper"]].to_numpy(dtype=float)
    return bool(np.isfinite(values).all() and forecast["yhat"].max() <= cap)


def ensemble_backtest(
    results: Sequence[BacktestResult], name: str = "ensemble", *,
    fallback: BacktestResult | None = None,
) -> BacktestResult:
    """Combine member backtests into an equal-weight ensemble without refitting."""
    if not results:
        raise ValueError("No backtest results to combine")
    base = results[0].predictions[["date", "fold", "actual"]].copy()
    frames = []
    for fold in sorted(base["fold"].unique()):
        members = []
        for result in results:
            part = result.predictions[result.predictions["fold"] == fold].copy()
            if part.empty:
                raise ValueError(f"Missing fold {fold} in {result.model_name} backtest")
            valid = "fold_plausible" not in part or bool(part["fold_plausible"].all())
            if fallback is None or valid:
                members.append(part)
        if not members:
            if fallback is None:
                raise ValueError(f"No valid ensemble members for fold {fold}")
            fallback_part = fallback.predictions[fallback.predictions["fold"] == fold].copy()
            if fallback_part.empty:
                raise ValueError(f"Missing fallback fold {fold}")
            members = [fallback_part]
        avg = average_forecasts(members)
        avg["fold"] = fold
        frames.append(avg)
    averaged = pd.concat(frames, ignore_index=True)
    merged = base.merge(averaged, on=["date", "fold"], how="left", validate="one_to_one")
    if merged[["yhat", "lower", "upper"]].isna().any().any():
        raise ValueError("Ensemble predictions do not cover all base dates")
    return BacktestResult(
        model_name=name,
        predictions=merged,
        metrics=compute_metrics(merged["actual"], merged["yhat"]),
    )
