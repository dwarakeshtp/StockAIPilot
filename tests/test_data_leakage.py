"""Regression tests for F1's forecast-origin data boundaries."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.evaluation.backtest import rolling_origin_backtest


class ProbeForecaster:
    name = "probe"

    def __init__(self, seen: list[pd.DataFrame]) -> None:
        self.seen = seen

    def fit(self, history: pd.DataFrame) -> "ProbeForecaster":
        self.seen.append(history.copy())
        return self

    def predict(self, future: pd.DataFrame) -> pd.DataFrame:
        yhat = future["price_ratio"].to_numpy() * 10.0
        return pd.DataFrame({"date": future["date"], "yhat": yhat,
                             "lower": yhat, "upper": yhat})


def test_validation_price_does_not_change_fold_prediction(synthetic_dataset) -> None:
    item = synthetic_dataset.item_ids[0]
    raw = synthetic_dataset.sales[synthetic_dataset.sales["item_id"] == item].copy()
    raw["units"] = 10.0
    raw["sell_price"] = 10.0
    mutated = raw.copy()
    cutoff = mutated["date"].max() - pd.Timedelta(days=6)
    mutated.loc[mutated["date"] >= cutoff, "sell_price"] = 5.0

    seen_a: list[pd.DataFrame] = []
    seen_b: list[pd.DataFrame] = []
    result_a = rolling_origin_backtest(lambda: ProbeForecaster(seen_a), raw, 7, 1,
                                       regressors=["price_ratio"])
    result_b = rolling_origin_backtest(lambda: ProbeForecaster(seen_b), mutated, 7, 1,
                                       regressors=["price_ratio"])

    np.testing.assert_allclose(result_a.predictions["yhat"], result_b.predictions["yhat"])
    pd.testing.assert_frame_equal(seen_a[0], seen_b[0])


def test_validation_units_are_scored_as_observed_actuals(synthetic_dataset) -> None:
    item = synthetic_dataset.item_ids[0]
    raw = synthetic_dataset.sales[synthetic_dataset.sales["item_id"] == item].copy()
    raw.loc[raw.index[-7:], "units"] = 0.0
    result = rolling_origin_backtest(lambda: ProbeForecaster([]), raw, 7, 1,
                                     regressors=["price_ratio"])
    assert result.metrics.n == 7
    assert (result.predictions["actual"] == 0).all()
