"""Speed-ups must not change results: fit reuse, seeded Prophet, caches and worker processes."""

from __future__ import annotations

import pickle

import numpy as np
import pandas as pd
import pytest

from src.agents.llm_client import OpenAICompatibleClient
from src.config.settings import PerformanceSettings
from src.data.cleaning import clean_item_sales
from src.data.features import PROPHET_REGRESSORS, build_features, build_future_frame
from src.models import ARIMAForecaster, ProphetForecaster
from src.orchestration.parallel import PipelinePool
from src.orchestration.runner import PipelineRunner


@pytest.fixture()
def features(item_sales) -> pd.DataFrame:
    clean, _ = clean_item_sales(item_sales)
    return build_features(clean)


def _forecast(model, features: pd.DataFrame) -> pd.DataFrame:
    future = pd.DataFrame({"date": pd.date_range(features["date"].max() + pd.Timedelta(days=1),
                                                 periods=7)})
    return model.predict(future)


def test_arima_reuses_selection_fit(features, monkeypatch) -> None:
    grid = [(1, 0, 1), (1, 1, 1)]
    fresh = ARIMAForecaster(order=None, order_grid=grid, fit_window=200)
    order = fresh.select_order(features)
    expected = _forecast(ARIMAForecaster(order=order, fit_window=200).fit(features), features)

    model = ARIMAForecaster(order_grid=grid, fit_window=200)
    model.order = model.select_order(features)
    calls = []
    original = ARIMAForecaster._fit_order
    monkeypatch.setattr(ARIMAForecaster, "_fit_order",
                        lambda self, *a, **k: calls.append(a) or original(self, *a, **k))
    pd.testing.assert_frame_equal(_forecast(model.fit(features), features), expected)
    assert calls == []
    assert model._selection_fits == {}


def test_arima_refits_on_different_history(features) -> None:
    model = ARIMAForecaster(order_grid=[(1, 0, 1)], fit_window=200)
    model.order = model.select_order(features)
    shorter = features.iloc[:-7]
    expected = _forecast(ARIMAForecaster(order=(1, 0, 1), fit_window=200).fit(shorter), shorter)
    pd.testing.assert_frame_equal(_forecast(model.fit(shorter), shorter), expected)


def test_prophet_seeded_intervals_are_reproducible(features) -> None:
    calendar = pd.DataFrame(columns=["date", "event_name", "event_type", "snap"])
    future = build_future_frame(features, calendar, 7)[["date", *PROPHET_REGRESSORS]]

    def predict() -> pd.DataFrame:
        model = ProphetForecaster(regressors=PROPHET_REGRESSORS, uncertainty_samples=50,
                                  random_seed=42)
        return model.fit(features).predict(future)

    np.random.seed(123)
    expected_next = np.random.rand()
    np.random.seed(123)
    first = predict()
    assert np.random.rand() == expected_next  # global generator left untouched
    pd.testing.assert_frame_equal(first, predict())


def test_llm_cache_is_bounded_and_client_pickles() -> None:
    client = OpenAICompatibleClient("openrouter", "k", "m", "http://x", cache_size=2)
    for key in ("a", "b", "c"):
        client._remember(key, key.upper())
    assert list(client._cache) == ["b", "c"]
    client._chat = object()
    restored = pickle.loads(pickle.dumps(client))
    assert restored._chat is None and list(restored._cache) == ["b", "c"]


def test_workers_for_batches() -> None:
    perf = PerformanceSettings(max_workers=3, min_batch_for_workers=4)
    assert perf.workers_for(3) == 1
    assert perf.workers_for(10) == 3
    assert PerformanceSettings(max_workers=8).workers_for(5) == 5
    assert PerformanceSettings(max_workers=1).workers_for(50) == 1


def test_worker_processes_match_sequential_run(settings, sqlite_repository) -> None:
    items = list(sqlite_repository.item_ids)
    sequential = PipelineRunner(settings, repository=sqlite_repository).run_items(items)

    perf = settings.performance.model_copy(update={"max_workers": 2, "min_batch_for_workers": 2})
    parallel_settings = settings.model_copy(update={"performance": perf})
    runner = PipelineRunner(parallel_settings, repository=sqlite_repository)
    seen = []
    try:
        assert runner.pool_for(len(items)) is not None
        parallel = runner.run_items(items, progress=lambda i, n, item: seen.append(i))
    finally:
        runner.close()
    assert seen == list(range(1, len(items) + 1))
    assert [r.item_id for r in parallel] == items
    for seq, par in zip(sequential, parallel, strict=True):
        assert par.forecast.forecast == seq.forecast.forecast
        assert par.risk.confidence_score == seq.risk.confidence_score
        assert par.critic.recommendation == seq.critic.recommendation


def test_batch_runs_in_process_when_workers_cannot_start(settings, sqlite_repository,
                                                         monkeypatch) -> None:
    def unavailable(self):
        raise OSError("no semaphores")

    monkeypatch.setattr(PipelinePool, "_pool", unavailable)
    perf = settings.performance.model_copy(update={"max_workers": 2, "min_batch_for_workers": 2})
    runner = PipelineRunner(settings.model_copy(update={"performance": perf}),
                            repository=sqlite_repository)
    items = list(sqlite_repository.item_ids)
    assert [r.item_id for r in runner.run_items(items)] == items


def test_in_memory_runner_never_uses_workers(settings, repository) -> None:
    perf = settings.performance.model_copy(update={"max_workers": 4, "min_batch_for_workers": 2})
    runner = PipelineRunner(settings.model_copy(update={"performance": perf}),
                            repository=repository)
    assert runner.pool_for(10) is None
