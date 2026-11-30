"""Tests for the Phase 9 evaluation modules."""

from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd
import pytest

from src.data.cleaning import clean_item_sales
from src.data.features import build_features
from src.data.repository import DataRepository
from src.evaluation.holdout import (
    NAIVE,
    SELECTED,
    holdout_accuracy,
    rolling_holdout_points,
    rolling_origins,
    summarise_rolling,
    truncate_at_origin,
)
from src.evaluation.inventory_simulation import (
    SimulationResult,
    aggregate,
    compare_policies,
    naive_policy,
    policy_cost,
    simulate_policy,
)
from src.evaluation.report import render_report
from src.evaluation.scenario_eval import Scenario, detected_flags, evaluate_scenarios
from src.orchestration.runner import PipelineRunner


def test_simulate_policy_no_orders_depletes_stock() -> None:
    res = simulate_policy(np.full(10, 5.0), lead_time=2, initial_on_hand=20,
                          decide_order=lambda d, p: 0, policy_name="none")
    assert res.served == 20 and res.lost_units == 30
    assert res.stockout_days == 6
    assert res.fill_rate == pytest.approx(0.4)


def test_simulate_policy_order_arrives_after_lead_time() -> None:
    orders = {0: 50}
    res = simulate_policy(np.full(6, 10.0), lead_time=3, initial_on_hand=20,
                          decide_order=lambda d, p: orders.get(d, 0), policy_name="one")
    # Days 0-1 are served from stock, day 2 is short, the order lands on day 3.
    assert res.n_orders == 1
    assert res.stockout_days == 1
    assert res.lost_units == 10


def test_naive_policy_fixed_threshold() -> None:
    decide = naive_policy(avg_daily=10, trigger_days=7, cover_days=14, pack_size=12, moq=1)
    assert decide(0, 80) == 0
    assert decide(0, 70) == 144  # 140 rounded up to a pack of 12


def test_compare_policies_runs_on_item_history(item_sales) -> None:
    feats = build_features(clean_item_sales(item_sales)[0])
    params = {"lead_time_days": 3, "lead_time_std": 0.5, "pack_size": 6, "moq": 6}

    def fit_predict(train: pd.DataFrame, future: pd.DataFrame) -> np.ndarray:
        return np.full(len(future), train["units"].tail(28).mean())

    out = compare_policies(feats, params, demand_std=feats["units"].std(),
                           fit_predict=fit_predict, days=28)
    assert set(out) == {"agentic", "naive"}
    for res in out.values():
        assert res.days == 28
        assert 0 <= res.fill_rate <= 1
    totals = aggregate([out])
    assert totals["agentic"]["stockout_days"] == out["agentic"].stockout_days


@pytest.fixture
def pipeline_result(settings, repository):
    return PipelineRunner(settings, repository=repository).run_item(repository.item_ids[1])


def test_holdout_accuracy_uses_future_actuals(pipeline_result, repository) -> None:
    assert holdout_accuracy([pipeline_result], repository) == {}
    dates = pd.to_datetime([p.date for p in pipeline_result.forecast.forecast])
    actuals = pd.DataFrame({"date": dates, "item_id": pipeline_result.item_id, "units": 10.0})
    with_actuals = DataRepository(repository.settings, dataset=dataclasses.replace(
        repository.dataset, future_actuals=actuals))
    out = holdout_accuracy([pipeline_result], with_actuals)
    assert SELECTED in out["by_model"]
    assert out["by_model"][SELECTED]["n"] == 7
    assert out["by_item"][0]["item_id"] == pipeline_result.item_id


def test_detected_flags_include_critic_rules(pipeline_result) -> None:
    flags = detected_flags(pipeline_result)
    for issue in pipeline_result.critic.issues:
        if issue.severity in ("WARNING", "CRITICAL"):
            assert issue.rule in flags


def test_evaluate_scenarios_zero_stock(settings, repository) -> None:
    item = repository.item_ids[0]
    scenarios = [
        Scenario("zero_stock", item, "no stock", {"high_stockout_probability"},
                 {"APPROVED_WITH_WARNINGS", "NEEDS_HUMAN_REVIEW"},
                 params_fn=lambda p, m: {**p, "on_hand": 0, "on_order": 0},
                 acceptable_flags={"risk:spike", "excessive_order"}),
        Scenario("missing_item", "NOT_AN_ITEM", "skipped", set(), {"APPROVED"}),
    ]
    out = evaluate_scenarios(scenarios, repository.dataset, repository.inventory_params, settings)
    assert out["n_scenarios"] == 1
    assert out["recall"] == 1.0
    assert out["scenarios"][0]["action"] == "EXPEDITE"


def test_render_report_sections() -> None:
    summary = {
        "generated_at": "2026-01-01T00:00:00", "data_source": "test", "n_items": 1,
        "holdout_accuracy": {"by_model": {"arima": {"mae": 1.0, "rmse": 1.5, "mape": 0.2,
                                                    "wape": 0.1, "n": 7}}, "by_item": []},
        "demand_shock_evaluation": {
            "n_items": 1, "n_scenarios": 1,
            "scenarios": [{"item_id": "A", "scenario": "spike", "history_shock_factor": 2.0,
                           "model": "arima", "mae": 1.0, "rmse": 1.5, "wape": 0.1}],
        },
        "inventory_simulation": {
            "days": 56,
            "totals": {p: {"stockout_days": 1.0, "lost_units": 2.0, "fill_rate": 0.9,
                           "avg_inventory": 10.0, "n_orders": 3.0, "holding_cost": 1.0,
                           "ordering_cost": 75.0, "lost_sales_cost": 2.0, "total_cost": 78.0}
                       for p in ("agentic", "naive")},
            "by_item": [{"item_id": "A", "stockout_days_agentic": 1}],
            "cost_assumptions": {"ordering_cost_per_order": 25.0, "lost_sales_penalty": 1.0},
        },
        "rolling_holdout": {
            "n_origins": 2, "n_items": 1, "n_cases": 2, "origins": ["2026-01-01", "2026-01-08"],
            "by_model": {SELECTED: {"mae": 1.0, "rmse": 1.5, "mape": 0.2, "wape": 0.1, "n": 14}},
            "by_origin": [{"origin": "2026-01-01", "items": 1, "mae_selected": 1.0,
                           "mae_naive": 2.0, "win_rate": 1.0}],
            "wins": 1, "win_rate_vs_naive": 0.5,
        },
        "scenario_evaluation": {"n_scenarios": 1, "recall": 1.0, "precision": 1.0,
                                "verdict_accuracy": 1.0, "grounding_pass_rate": 1.0,
                                "scenarios": [{"scenario": "s", "item_id": "A",
                                               "verdict": "APPROVED"}]},
    }
    md = render_report(summary)
    for heading in ("# Evaluation Report", "## 1.", "### 1a.", "### 1b.", "## 2.", "## 3.",
                    "## 4. Critic rule coverage test", "## Limitations"):
        assert heading in md
    assert "Win rate of the agent-selected model vs seasonal-naive: 50%" in md
    assert "Total cost over the window" in md


def _sim(avg_inventory: float, n_orders: int, lost_units: float) -> SimulationResult:
    return SimulationResult(policy="p", days=73, total_demand=100.0, served=100.0 - lost_units,
                            lost_units=lost_units, stockout_days=0, fill_rate=1.0,
                            avg_inventory=avg_inventory, n_orders=n_orders)


def test_policy_cost_components() -> None:
    # 73 days = 0.2 years: holding = 100 units x 2.0 x 0.25 x 0.2 = 10.
    cost = policy_cost(_sim(100.0, 4, 5.0), unit_cost=2.0, holding_cost_rate=0.25,
                       ordering_cost=25.0, lost_sales_penalty=1.5)
    assert cost["holding_cost"] == pytest.approx(10.0)
    assert cost["ordering_cost"] == pytest.approx(100.0)
    assert cost["lost_sales_cost"] == pytest.approx(15.0)  # 5 units x 2.0 x 1.5
    assert cost["total_cost"] == pytest.approx(125.0)


def test_aggregate_sums_costs() -> None:
    sims = {"agentic": _sim(100.0, 4, 0.0), "naive": _sim(50.0, 1, 10.0)}
    costs = [{p: policy_cost(r, 2.0, 0.25, 25.0) for p, r in sims.items()} for _ in range(2)]
    totals = aggregate([sims, sims], costs)
    assert totals["agentic"]["total_cost"] == pytest.approx(2 * (10.0 + 100.0))
    assert totals["naive"]["ordering_cost"] == pytest.approx(50.0)
    assert "total_cost" not in aggregate([sims])["agentic"]


def test_rolling_origins_are_weekly_and_before_last_date() -> None:
    origins = rolling_origins(pd.Timestamp("2026-03-29"), 3)
    assert [str(o.date()) for o in origins] == ["2026-03-08", "2026-03-15", "2026-03-22"]


def test_truncate_at_origin_has_no_look_ahead(synthetic_dataset) -> None:
    origin = synthetic_dataset.last_date - pd.Timedelta(days=14)
    history, actuals = truncate_at_origin(synthetic_dataset, origin, horizon=7)
    assert history.last_date == origin
    assert history.future_actuals is None
    assert "units" not in history.future_calendar.columns
    assert actuals["date"].min() == origin + pd.Timedelta(days=1)
    assert actuals["date"].max() == origin + pd.Timedelta(days=7)
    assert set(history.future_calendar["date"]) == set(actuals["date"])


def test_summarise_rolling_win_rate() -> None:
    rows = []
    for origin, sel_err, naive_err in (("o1", 1.0, 3.0), ("o2", 2.0, 1.0)):
        for model, err in ((SELECTED, sel_err), (NAIVE, naive_err)):
            rows += [{"origin": origin, "item_id": "A", "model": model, "date": d,
                      "actual": 10.0, "yhat": 10.0 + err} for d in range(7)]
    out = summarise_rolling(pd.DataFrame(rows))
    assert out["n_cases"] == 2 and out["wins"] == 1
    assert out["win_rate_vs_naive"] == 0.5
    assert out["by_model"][SELECTED]["n"] == 14
    assert out["by_model"][SELECTED]["mae"] == pytest.approx(1.5)


def test_rolling_holdout_points_reruns_pipeline_and_reuses_cache(settings, repository) -> None:
    dataset = repository.dataset
    item = dataset.item_ids[0]
    calls: list[tuple[str, str]] = []
    points = rolling_holdout_points(dataset, repository.inventory_params, settings,
                                    item_ids=[item], n_origins=2,
                                    on_item=lambda o, i: calls.append((o, i)))
    assert len(calls) == 2
    assert set(points["model"]) >= {SELECTED, NAIVE}
    for origin, g in points.groupby("origin"):
        start = pd.Timestamp(origin)
        dates = pd.to_datetime(g["date"])
        assert dates.min() > start and dates.max() <= start + pd.Timedelta(days=7)
        truth = dataset.sales[(dataset.sales["item_id"] == item)
                              & dataset.sales["date"].isin(dates)]
        assert g[g["model"] == SELECTED]["actual"].sum() == pytest.approx(truth["units"].sum())
    assert summarise_rolling(points)["n_cases"] == 2

    calls.clear()
    again = rolling_holdout_points(dataset, repository.inventory_params, settings,
                                   item_ids=[item], n_origins=2, cached=points,
                                   on_item=lambda o, i: calls.append((o, i)))
    assert calls == []
    assert len(again) == len(points)


def test_rolling_holdout_points_records_failed_runs(settings, repository, monkeypatch) -> None:
    def boom(self, item_id, overrides=None):
        raise RuntimeError("node failed\ndetails")

    monkeypatch.setattr(PipelineRunner, "run_item", boom)
    failures: list[dict] = []
    points = rolling_holdout_points(repository.dataset, repository.inventory_params, settings,
                                    item_ids=[repository.item_ids[0]], n_origins=1,
                                    failures=failures)
    assert points.empty
    assert failures == [{"origin": failures[0]["origin"], "item_id": repository.item_ids[0],
                         "error": "node failed"}]


# --- No look-ahead guards -----------------------------------------------------------

class _RecordingForecaster:
    """Forecaster stub that records what it was trained on and asked to predict."""

    name = "recorder"
    seen: list[tuple[pd.Timestamp, pd.DataFrame]] = []

    def fit(self, train: pd.DataFrame):
        self._last = train["date"].max()
        return self

    def predict(self, future: pd.DataFrame) -> pd.DataFrame:
        _RecordingForecaster.seen.append((self._last, future.copy()))
        return future[["date"]].assign(yhat=1.0, lower=0.0, upper=2.0)


def test_backtest_folds_do_not_see_future_prices(item_sales) -> None:
    from src.evaluation.backtest import rolling_origin_backtest

    clean, _ = clean_item_sales(item_sales)
    feats = build_features(clean)
    feats.loc[feats.index[-14:], "sell_price"] *= 3  # a price jump inside the test folds
    feats["price_ratio"] = feats["sell_price"] / feats["sell_price"].rolling(28, 1).mean()
    _RecordingForecaster.seen = []
    rolling_origin_backtest(_RecordingForecaster, feats, horizon=7, folds=2,
                            regressors=("price_ratio",))
    for trained_until, future in _RecordingForecaster.seen:
        assert future["date"].min() > trained_until
        assert future["price_ratio"].nunique() == 1  # last known price carried forward
        history = feats[feats["date"] <= trained_until]["sell_price"]
        assert future["price_ratio"].iloc[0] == pytest.approx(
            history.iloc[-1] / history.tail(28).mean())


def test_simulation_refits_only_on_past_data(item_sales) -> None:
    from src.evaluation.inventory_simulation import causal_fit_predict

    clean, _ = clean_item_sales(item_sales)
    feats = build_features(clean)
    calls = []

    def fake(train: pd.DataFrame, future: pd.DataFrame) -> np.ndarray:
        calls.append((train["date"].max(), future))
        return np.ones(len(future))

    fit_predict = causal_fit_predict(item_sales, fake)
    block = feats.iloc[-7:]
    fit_predict(feats, block)  # even when handed the full frame, it only uses the past
    trained_until, future = calls[0]
    assert trained_until < block["date"].min()
    assert future["price_ratio"].nunique() == 1
