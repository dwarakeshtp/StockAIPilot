"""Tests for controlled demand-shock evaluation."""
from __future__ import annotations

import pandas as pd
import pytest

from src.evaluation.demand_shock_eval import apply_recent_shock


def test_apply_recent_shock_changes_only_target_tail() -> None:
    sales = pd.DataFrame({
        "item_id": ["A"] * 10 + ["B"] * 10,
        "date": list(pd.date_range("2025-01-01", periods=10))
                + list(pd.date_range("2025-01-01", periods=10)),
        "units": [10] * 20,
    })
    changed = apply_recent_shock(sales, "A", 2.0, days=3)
    assert changed.loc[changed.item_id == "A", "units"].tolist() == [10] * 7 + [20] * 3
    assert changed.loc[changed.item_id == "B", "units"].tolist() == [10] * 10
    assert sales["units"].tolist() == [10] * 20


def test_apply_recent_shock_rejects_short_history() -> None:
    sales = pd.DataFrame({"item_id": ["A"], "date": pd.to_datetime(["2025-01-01"]),
                          "units": [5]})
    with pytest.raises(ValueError, match="fewer than"):
        apply_recent_shock(sales, "A", 1.5, days=7)


@pytest.mark.parametrize("factor", [0, -1])
def test_apply_recent_shock_rejects_invalid_factor(factor: float) -> None:
    sales = pd.DataFrame({"item_id": ["A"], "date": pd.to_datetime(["2025-01-01"]),
                          "units": [5]})
    with pytest.raises(ValueError):
        apply_recent_shock(sales, "A", factor, days=1)
