"""Out-of-sample accuracy against real sales after the forecast origin.

Two views are provided:

* :func:`holdout_accuracy` - the **latest single window**: the saved pipeline
  results scored against the sealed next-7-day holdout (what the dashboard shows).
* :func:`rolling_holdout_points` / :func:`summarise_rolling` - a **rolling-origin
  hold-out**: the full agent pipeline is re-run at several earlier origins, each with
  the history truncated at the origin (so ARIMA order selection, backtests and model
  choice only see data up to the origin), and each model's 7-day forecast is scored
  against the real sales of the following days.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import pandas as pd

from src.agents.schemas import PipelineResult
from src.config.settings import Settings
from src.data.ingestion import FUTURE_CALENDAR_COLUMNS, SalesDataset
from src.data.repository import InMemoryRepository, Repository
from src.evaluation.metrics import compute_metrics
from src.orchestration.runner import PipelineRunner

SELECTED = "agent_selected"
NAIVE = "seasonal_naive"
POINT_COLUMNS = ["origin", "item_id", "model", "date", "actual", "yhat"]


def forecast_points(result: PipelineResult, actuals: pd.DataFrame, origin: str) -> list[dict]:
    """One row per model and forecast day that has an observed actual."""
    actual_map = dict(zip(pd.to_datetime(actuals["date"]).dt.date, actuals["units"],
                          strict=True))
    series = dict(result.forecast.model_forecasts)
    series[SELECTED] = result.forecast.forecast
    return [
        {"origin": origin, "item_id": result.item_id, "model": model, "date": p.date,
         "actual": float(actual_map[p.date]), "yhat": p.yhat}
        for model, points in series.items() for p in points if p.date in actual_map
    ]


def holdout_accuracy(results: Sequence[PipelineResult], repository: Repository) -> dict:
    """Compare each model's 7-day forecast with the observed sales (latest window only).

    Returns:
        ``{"by_model": {model: metrics}, "by_item": [rows]}`` or an empty dict when
        no future actuals are available.
    """
    frames = []
    for r in results:
        actuals = repository.future_actuals(r.item_id)
        if actuals is not None:
            frames += forecast_points(r, actuals, origin="latest")
    if not frames:
        return {}
    df = pd.DataFrame(frames)
    by_model = {
        model: compute_metrics(g["actual"], g["yhat"]).model_dump()
        for model, g in df.groupby("model")
    }
    by_item = []
    for item, g in df[df["model"] == SELECTED].groupby("item_id"):
        m = compute_metrics(g["actual"], g["yhat"])
        by_item.append({"item_id": item, "actual_7d": float(g["actual"].sum()),
                        "forecast_7d": round(float(g["yhat"].sum()), 1), **m.model_dump()})
    return {"by_model": by_model, "by_item": by_item}


def rolling_origins(last_date: pd.Timestamp, n_origins: int, step: int = 7) -> list[pd.Timestamp]:
    """``n_origins`` earlier origins, ``step`` days apart, oldest first.

    The most recent one is ``last_date - step``, so its scoring window ends at ``last_date``.
    """
    last = pd.Timestamp(last_date).normalize()
    return [last - pd.Timedelta(days=step * k) for k in range(n_origins, 0, -1)]


def truncate_at_origin(
    base: SalesDataset, origin: pd.Timestamp, horizon: int
) -> tuple[SalesDataset, pd.DataFrame]:
    """Split ``base`` at ``origin``: history up to it, actuals for the next ``horizon`` days.

    The returned dataset has no future actuals; its future calendar holds only
    calendar fields (events / SNAP are known in advance), never sales.
    """
    dates = pd.to_datetime(base.sales["date"])
    history = base.sales[dates <= origin].reset_index(drop=True)
    after = base.sales[(dates > origin) & (dates <= origin + pd.Timedelta(days=horizon))]
    calendar = (after[FUTURE_CALENDAR_COLUMNS].drop_duplicates("date")
                .sort_values("date").reset_index(drop=True))
    dataset = SalesDataset(sales=history, future_calendar=calendar,
                           source=f"{base.source}@{origin.date()}", future_actuals=None)
    return dataset, after[["date", "item_id", "units"]].reset_index(drop=True)


def rolling_holdout_points(
    base: SalesDataset,
    base_params: pd.DataFrame,
    settings: Settings,
    item_ids: Sequence[str] | None = None,
    n_origins: int = 4,
    step: int = 7,
    cached: pd.DataFrame | None = None,
    on_item: Callable[[str, str], None] | None = None,
    failures: list[dict] | None = None,
) -> pd.DataFrame:
    """Re-run the pipeline at each rolling origin and collect scored forecast points.

    Args:
        base: Full dataset (history up to the latest forecast origin).
        base_params: Inventory parameters (the forecast does not depend on them).
        settings: Settings used for every run.
        item_ids: Items to evaluate (default: all items of ``base``).
        n_origins: Number of earlier origins.
        step: Days between origins.
        cached: Previously computed points; ``(origin, item_id)`` pairs present
            there are reused instead of re-running the pipeline.
        on_item: Optional progress callback ``f(origin, item_id)``.
        failures: Optional list that receives ``{origin, item_id, error}`` for runs
            where the pipeline raised; those cases are skipped, not scored.

    Returns:
        DataFrame with :data:`POINT_COLUMNS` for the requested origins and items.
    """
    horizon = settings.forecast.horizon
    items = list(item_ids or base.item_ids)
    origins = rolling_origins(base.last_date, n_origins, step)
    labels = {str(o.date()) for o in origins}
    frames = []
    if cached is not None and not cached.empty:
        cached = cached.assign(origin=cached["origin"].astype(str))
        frames.append(cached[cached["origin"].isin(labels) & cached["item_id"].isin(items)])
    done = {(o, i) for f in frames for o, i in zip(f["origin"], f["item_id"], strict=True)}
    for origin in origins:
        label = str(origin.date())
        todo = [i for i in items if (label, i) not in done]
        if not todo:
            continue
        dataset, actuals = truncate_at_origin(base, origin, horizon)
        repo = InMemoryRepository(settings, dataset=dataset)
        repo.__dict__["inventory_params"] = base_params.copy()
        runner = PipelineRunner(settings, repository=repo)
        for item_id in todo:
            if on_item:
                on_item(label, item_id)
            try:
                result = runner.run_item(item_id)
            except Exception as exc:  # noqa: BLE001 - one failed run must not stop the eval
                if failures is not None:
                    failures.append({"origin": label, "item_id": item_id,
                                     "error": str(exc).splitlines()[0]})
                continue
            rows = forecast_points(result, actuals[actuals["item_id"] == item_id], label)
            frames.append(pd.DataFrame(rows, columns=POINT_COLUMNS))
    frames = [f for f in frames if not f.empty]
    if not frames:
        return pd.DataFrame(columns=POINT_COLUMNS)
    return pd.concat(frames, ignore_index=True)[POINT_COLUMNS]


def summarise_rolling(points: pd.DataFrame) -> dict:
    """Pooled per-model metrics, per-origin MAE and the selected-vs-naive win rate.

    A *case* is one item at one origin. The agent-selected model wins a case when its
    7-day MAE is strictly lower than the seasonal-naive MAE on the same days.
    """
    if points.empty:
        return {}
    by_model = {
        model: compute_metrics(g["actual"], g["yhat"]).model_dump()
        for model, g in points.groupby("model")
    }
    errors = points.assign(ae=(points["actual"] - points["yhat"]).abs())
    case_mae = errors.pivot_table(index=["origin", "item_id"], columns="model", values="ae",
                                  aggfunc="mean")
    cases = case_mae[[SELECTED, NAIVE]].dropna()
    wins = int((cases[SELECTED] < cases[NAIVE]).sum())
    by_origin = [
        {"origin": origin, "items": int(len(g)),
         "mae_selected": round(float(g[SELECTED].mean()), 3),
         "mae_naive": round(float(g[NAIVE].mean()), 3),
         "win_rate": round(float((g[SELECTED] < g[NAIVE]).mean()), 4)}
        for origin, g in cases.groupby(level="origin")
    ]
    return {
        "n_origins": int(points["origin"].nunique()),
        "n_items": int(points["item_id"].nunique()),
        "n_cases": int(len(cases)),
        "origins": sorted(points["origin"].astype(str).unique().tolist()),
        "by_model": by_model,
        "by_origin": by_origin,
        "wins": wins,
        "ties": int((cases[SELECTED] == cases[NAIVE]).sum()),
        "win_rate_vs_naive": round(wins / len(cases), 4) if len(cases) else 0.0,
    }
