"""Forecast Agent: backtests ARIMA and Prophet, selects a model, forecasts 7 days.

Responsibilities
----------------
1. Backtest Seasonal-Naive (reference), ARIMA and Prophet with rolling origins.
2. Select ARIMA or Prophet by the configured metric (the naive model is only a
   yardstick for forecast skill; the ensemble is used on Critic request).
3. Refit on the full history and produce the horizon forecast with intervals.
4. Report MAE / RMSE / MAPE / WAPE, model agreement and reasoning steps.

Model runs are cached per item (bounded LRU) so a Critic-requested revision or a
re-run on unchanged data only re-selects.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from src.agents.base_agent import BaseAgent
from src.agents.llm_client import LLMClient
from src.agents.schemas import (
    BacktestPoint,
    ForecastOutput,
    ForecastPoint,
    RevisionHint,
    RevisionRequest,
)
from src.config.settings import Settings
from src.data.features import PROPHET_REGRESSORS
from src.evaluation.backtest import BacktestResult, ensemble_backtest, rolling_origin_backtest
from src.models import (
    ARIMAForecaster,
    BaseForecaster,
    ProphetForecaster,
    SeasonalNaiveForecaster,
    average_forecasts,
)

PRIMARY_MODELS: tuple[str, ...] = ("arima", "prophet")
ENSEMBLE_NAME = "ensemble"
NAIVE_NAME = "seasonal_naive"


@dataclass
class _ModelRun:
    backtests: dict[str, BacktestResult] = field(default_factory=dict)
    forecasts: dict[str, pd.DataFrame] = field(default_factory=dict)
    arima_order: tuple[int, int, int] | None = None
    invalid: set[str] = field(default_factory=set)


def is_plausible(forecast: pd.DataFrame, history_units: pd.Series, factor: float = 10.0) -> bool:
    """A forecast is plausible if finite and below ``factor`` x the historical maximum."""
    cap = factor * max(float(history_units.max()), 1.0)
    values = forecast[["yhat", "lower", "upper"]].to_numpy(dtype=float)
    return bool(np.isfinite(values).all() and forecast["yhat"].max() <= cap)


class ForecastAgent(BaseAgent):
    """Produces the 7-day demand forecast for one item."""

    name = "forecast_agent"
    role = "Forecast Agent - demand forecasting specialist"
    narrative_task = "Summarise the 7-day demand forecast and how reliable the chosen model was."

    def __init__(self, settings: Settings, llm: LLMClient | None = None) -> None:
        super().__init__(settings, llm)
        self._cache: OrderedDict[str, _ModelRun] = OrderedDict()

    def _arima(self, order: tuple[int, int, int] | None = None) -> ARIMAForecaster:
        cfg = self.settings.forecast
        return ARIMAForecaster(
            order=order,
            seasonal_order=cfg.arima_seasonal_order,
            seasonal_period=cfg.seasonal_period,
            order_grid=cfg.arima_order_grid,
            fit_window=cfg.arima_fit_window,
            interval_width=cfg.interval_width,
        )

    def _factories(self, holidays: pd.DataFrame, arima_order: tuple[int, int, int]) -> dict:
        cfg = self.settings.forecast
        return {
            NAIVE_NAME: lambda: SeasonalNaiveForecaster(cfg.seasonal_period, cfg.interval_width),
            "arima": lambda: self._arima(arima_order),
            "prophet": lambda: ProphetForecaster(
                holidays=holidays,
                regressors=PROPHET_REGRESSORS,
                interval_width=cfg.interval_width,
                uncertainty_samples=cfg.prophet_uncertainty_samples,
                random_seed=self.settings.data.random_seed,
            ),
        }

    def _cached(self, key: str) -> _ModelRun | None:
        run = self._cache.get(key)
        if run is not None:
            self._cache.move_to_end(key)
        return run

    def _remember(self, key: str, run: _ModelRun) -> None:
        limit = self.settings.performance.forecast_cache_size
        if limit <= 0:
            return
        self._cache[key] = run
        while len(self._cache) > limit:
            self._cache.popitem(last=False)

    def _run_models(
        self, item_id: str, features: pd.DataFrame, future: pd.DataFrame, holidays: pd.DataFrame
    ) -> _ModelRun:
        key = f"{item_id}:{features['date'].max()}:{len(features)}:{features['y'].sum():.1f}"
        cached = self._cached(key)
        if cached is not None:
            return cached
        cfg = self.settings.forecast
        arima = self._arima()
        arima_order = arima.select_order(features)
        arima.order = arima_order
        factories = self._factories(holidays, arima_order)
        run = _ModelRun(arima_order=arima_order)
        regressors = list(PROPHET_REGRESSORS)
        # The selector already holds the fit of the chosen order, so it is the final model.
        finals: dict[str, BaseForecaster] = {
            NAIVE_NAME: factories[NAIVE_NAME](), "arima": arima, "prophet": factories["prophet"](),
        }
        for name, final in finals.items():
            run.backtests[name] = rolling_origin_backtest(
                factories[name], features, cfg.horizon, cfg.backtest_folds, regressors,
                model_name=name,
            )
            forecast = final.fit(features).predict(future[["date", *regressors]])
            run.forecasts[name] = forecast
            if not is_plausible(forecast, features["units"]):
                run.invalid.add(name)
                self.logger.warning("implausible_forecast_excluded", item_id=item_id, model=name)
        members = [m for m in PRIMARY_MODELS if m not in run.invalid] or [NAIVE_NAME]
        run.backtests[ENSEMBLE_NAME] = ensemble_backtest(
            [run.backtests[m] for m in members], name=ENSEMBLE_NAME
        )
        run.forecasts[ENSEMBLE_NAME] = average_forecasts([run.forecasts[m] for m in members])
        self._remember(key, run)
        return run

    def _metric(self, result: BacktestResult) -> float:
        value = getattr(result.metrics, self.settings.forecast.selection_metric)
        return float("inf") if value is None or not np.isfinite(value) else float(value)

    def _select(self, run: _ModelRun,
                revision: RevisionRequest | None) -> tuple[str, list[str], bool]:
        """Pick the model; returns ``(model, reasoning notes, revision_declined)``.

        A Critic request for the ensemble is honoured only when the ensemble does not
        backtest worse than the current model by more than ``revision_tolerance``:
        a revision that makes the forecast worse is declined and the agent says why.
        Requests for an alternative model (raised for invalid forecasts) are always
        honoured.
        """
        valid = [m for m in PRIMARY_MODELS if m not in run.invalid]
        ranked = sorted(valid, key=lambda m: self._metric(run.backtests[m])) or [NAIVE_NAME]
        metric = self.settings.forecast.selection_metric.upper()
        notes = [
            f"Backtest {metric}: "
            + ", ".join(f"{m}={self._metric(run.backtests[m]):.2f}"
                        for m in (NAIVE_NAME, *PRIMARY_MODELS, ENSEMBLE_NAME))
        ]
        if run.invalid:
            notes.append(f"Excluded implausible forecasts from: {sorted(run.invalid)}.")
        if revision is None:
            notes.append(f"Selected {ranked[0]} (lowest backtest {metric} among ARIMA/Prophet).")
            return ranked[0], notes, False
        if revision.hint == RevisionHint.USE_ENSEMBLE:
            previous = (revision.previous_model if revision.previous_model in run.backtests
                        else ranked[0])
            current, ensemble = (self._metric(run.backtests[previous]),
                                 self._metric(run.backtests[ENSEMBLE_NAME]))
            tolerance = self.settings.forecast.revision_tolerance
            if previous != ENSEMBLE_NAME and ensemble > current * (1 + tolerance):
                notes.append(
                    f"Critic requested ensemble ({revision.reason}) - declined: ensemble "
                    f"backtest {metric} {ensemble:.2f} is worse than {previous} {current:.2f} "
                    f"(tolerance {tolerance:.0%}); keeping {previous}.")
                return previous, notes, True
            notes.append(f"Critic requested ensemble: {revision.reason} Accepted (ensemble "
                         f"backtest {metric} {ensemble:.2f} vs {previous} {current:.2f}).")
            return ENSEMBLE_NAME, notes, False
        alternatives = [m for m in (*ranked, ENSEMBLE_NAME) if m != revision.previous_model]
        notes.append(f"Critic requested alternative model ({revision.reason}); "
                     f"switching to {alternatives[0]}.")
        return alternatives[0], notes, False

    @staticmethod
    def narrative_facts(output: ForecastOutput) -> dict[str, Any]:
        """Facts behind the forecast narrative (keys shared with the Critic facts)."""
        metrics = output.selected_metrics
        return {
            "item_id": output.item_id,
            "forecast_model": output.model_used,
            "forecast_7d_total_units": round(output.total_forecast, 1),
            "mean_daily_demand": round(output.mean_daily_demand, 1),
            "backtest_mae": metrics.mae,
            "backtest_mape": metrics.mape,
            "backtest_wape": metrics.wape,
            "skill_vs_naive": output.skill_vs_naive,
            "arima_prophet_agreement": round(output.model_agreement_pct, 2),
            "horizon_days": output.horizon,
        }

    @staticmethod
    def _points(frame: pd.DataFrame) -> list[ForecastPoint]:
        return [
            ForecastPoint(date=r.date.date(), yhat=round(r.yhat, 3), lower=round(r.lower, 3),
                          upper=round(r.upper, 3))
            for r in frame.itertuples()
        ]

    def run(
        self,
        item_id: str,
        features: pd.DataFrame,
        future: pd.DataFrame,
        holidays: pd.DataFrame,
        revision: RevisionRequest | None = None,
    ) -> ForecastOutput:
        """Forecast demand for ``item_id``.

        Args:
            item_id: Item identifier.
            features: Feature frame (history) from :func:`build_features`.
            future: Regressor frame for the horizon from :func:`build_future_frame`.
            holidays: Prophet holidays frame.
            revision: Optional Critic request to change the selected model.

        Returns:
            A validated :class:`ForecastOutput`.
        """
        run = self._run_models(item_id, features, future, holidays)
        model_used, reasoning, declined = self._select(run, revision)
        reasoning.insert(0, f"ARIMA order selected by AIC: {run.arima_order} x "
                            f"{self.settings.forecast.arima_seasonal_order}"
                            f"[{self.settings.forecast.seasonal_period}].")
        selected = run.backtests[model_used]
        naive_mae = run.backtests[NAIVE_NAME].metrics.mae
        skill = None if not naive_mae else round(1 - selected.metrics.mae / naive_mae, 4)

        total_arima = float(run.forecasts["arima"]["yhat"].sum())
        total_prophet = float(run.forecasts["prophet"]["yhat"].sum())
        denom = max((total_arima + total_prophet) / 2, 1e-6)
        agreement = 1 - abs(total_arima - total_prophet) / denom
        agreement = 0.0 if run.invalid or not np.isfinite(agreement) else max(0.0, min(1.0,
                                                                                  agreement))
        reasoning.append(
            f"7-day totals: ARIMA={total_arima:.1f}, Prophet={total_prophet:.1f} "
            f"(agreement {agreement:.0%})."
        )
        if skill is not None:
            reasoning.append(f"Skill vs seasonal-naive (MAE): {skill:+.0%}.")

        backtest = [
            BacktestPoint(
                date=r.date.date(), fold=int(r.fold),
                actual=None if pd.isna(r.actual) else float(r.actual),
                yhat=round(r.yhat, 3), lower=round(r.lower, 3), upper=round(r.upper, 3),
            )
            for r in selected.predictions.itertuples()
        ]
        output = ForecastOutput(
            item_id=item_id,
            model_used=model_used,
            horizon=self.settings.forecast.horizon,
            forecast=self._points(run.forecasts[model_used]),
            model_forecasts={
                k: self._points(v) for k, v in run.forecasts.items() if k not in run.invalid
            },
            metrics_by_model={k: v.metrics for k, v in run.backtests.items()},
            selected_metrics=selected.metrics,
            skill_vs_naive=skill,
            model_agreement_pct=round(agreement, 4),
            arima_order=run.arima_order,
            backtest=backtest,
            revision_applied=revision.hint if revision and not declined else None,
            revision_declined=declined,
            reasoning=reasoning,
        )
        output.narrative = self.narrate_output(output)
        self.logger.info("forecast_completed", item_id=item_id, model=model_used,
                         mae=selected.metrics.mae, agreement=round(agreement, 3))
        return output
