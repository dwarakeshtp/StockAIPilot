"""Run the full evaluation suite and write outputs/evaluation/.

1. Hold-out accuracy of the 7-day forecasts vs real M5 sales:
   a. latest single window (saved results vs the sealed holdout, shown in the dashboard);
   b. rolling-origin hold-out (pipeline re-run on history truncated at earlier origins).
2. Controlled demand-shock forecast robustness (normal / spike / drop history).
3. Inventory policy simulation (agentic vs naive) over the last 56 days, incl. total cost.
4. Critic rule coverage test (injected anomalies / data issues / supply issues).

Rolling-origin runs are cached in outputs/evaluation/rolling_holdout_points.csv;
pass --refresh-holdout to recompute them after changing the pipeline.

Usage:
    python scripts/run_evaluation.py
    python scripts/run_evaluation.py --holdout-origins 6 --refresh-holdout
    python scripts/run_evaluation.py --skip-scenarios --skip-demand-shocks
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("MPLCONFIGDIR", str(Path("/tmp") / "mpl"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.config.settings import load_settings  # noqa: E402
from src.data.cleaning import clean_item_sales  # noqa: E402
from src.data.features import PROPHET_REGRESSORS, build_features, prophet_holidays  # noqa: E402
from src.data.repository import InMemoryRepository  # noqa: E402
from src.db.loader import init_db  # noqa: E402
from src.db.repository import SQLiteRepository  # noqa: E402
from src.evaluation.demand_shock_eval import evaluate_demand_shocks  # noqa: E402
from src.evaluation.holdout import (  # noqa: E402
    holdout_accuracy,
    rolling_holdout_points,
    summarise_rolling,
    truncate_at_origin,
)
from src.evaluation.inventory_simulation import (  # noqa: E402
    aggregate,
    causal_fit_predict,
    compare_policies,
    policy_cost,
)
from src.evaluation.report import render_report  # noqa: E402
from src.evaluation.scenario_eval import default_scenarios, evaluate_scenarios  # noqa: E402
from src.logging.logger import configure_logging  # noqa: E402
from src.models import ARIMAForecaster, ProphetForecaster  # noqa: E402
from src.orchestration.runner import PipelineRunner, load_latest_results  # noqa: E402
from src.utils.ids import utc_now  # noqa: E402
from src.utils.io import read_json, write_json  # noqa: E402


def _fit_predict_factory(model: str, arima_order, holidays, settings):
    cfg = settings.forecast

    def arima(train: pd.DataFrame, future: pd.DataFrame) -> np.ndarray:
        m = ARIMAForecaster(
            order=tuple(arima_order or (1, 0, 1)),
            seasonal_order=cfg.arima_seasonal_order,
            fit_window=cfg.arima_fit_window,
        )
        return m.fit(train).predict(future[["date"]])["yhat"].to_numpy()

    def prophet(train: pd.DataFrame, future: pd.DataFrame) -> np.ndarray:
        m = ProphetForecaster(holidays=holidays, uncertainty_samples=20)
        return m.fit(train).predict(future[["date", *PROPHET_REGRESSORS]])["yhat"].to_numpy()

    if model == "prophet":
        return prophet
    if model == "ensemble":
        return lambda tr, fu: (arima(tr, fu) + prophet(tr, fu)) / 2
    return arima


def run_rolling_holdout(item_ids: list[str], repo: SQLiteRepository, settings, n_origins: int,
                        refresh: bool) -> dict:
    """Rolling-origin hold-out over the evaluated items (cached per origin x item)."""
    out_dir = settings.outputs.evaluation_dir
    cache_path = out_dir / "rolling_holdout_points.csv"
    cached = None
    if cache_path.exists() and not refresh:
        cached = pd.read_csv(cache_path, parse_dates=["date"])
        cached["date"] = cached["date"].dt.date
    # Forecast accuracy does not depend on the LLM narrative, so runs stay offline and fast.
    run_settings = settings.model_copy(update={
        "llm": settings.llm.model_copy(update={"provider": "none"}),
        "outputs": settings.outputs.model_copy(update={"root": out_dir / "holdout_runs"}),
    })
    failures: list[dict] = []
    points = rolling_holdout_points(
        repo.to_dataset(item_ids), repo.inventory_params, run_settings, n_origins=n_origins,
        cached=cached, on_item=lambda o, i: print(f"  origin {o}: {i}", flush=True),
        failures=failures,
    )
    points.to_csv(cache_path, index=False)
    for f in failures:
        print(f"  FAILED origin {f['origin']} {f['item_id']}: {f['error']}", flush=True)
    return {**summarise_rolling(points), "step_days": 7,
            "horizon_days": settings.forecast.horizon, "failed_runs": failures}


def run_inventory_simulation(results, repo: SQLiteRepository, settings, days: int = 56,
                             lost_sales_penalty: float = 1.0) -> dict:
    """Simulate both policies for every item and cost them, without look-ahead.

    The window is the last ``days`` of history. Everything the agentic policy uses is
    estimated from data before the window: the model, ARIMA order, demand error and
    risk factor come from a pipeline run at the window start, and the weekly refits
    see only the sales known at each review date (see ``causal_fit_predict``).
    """
    item_ids = [r.item_id for r in results]
    base = repo.to_dataset(item_ids)
    window_origin = base.last_date - pd.Timedelta(days=days)
    start_data, _ = truncate_at_origin(base, window_origin, settings.forecast.horizon)
    start_repo = InMemoryRepository(settings, dataset=start_data)
    start_repo.__dict__["inventory_params"] = repo.inventory_params.copy()
    start_runner = PipelineRunner(settings.model_copy(update={
        "llm": settings.llm.model_copy(update={"provider": "none"}),
        "outputs": settings.outputs.model_copy(
            update={"root": settings.outputs.evaluation_dir / "holdout_runs"}),
    }), repository=start_repo)

    per_item, raw, costs = [], [], []
    for r in results:
        sales = repo.item_sales(r.item_id)
        clean, _ = clean_item_sales(sales)
        feats = build_features(clean)
        start = start_runner.run_item(r.item_id)  # sees only data before the window
        fit_predict = causal_fit_predict(sales, _fit_predict_factory(
            start.forecast.model_used, start.forecast.arima_order, prophet_holidays(feats),
            settings))
        params = repo.item_inventory_params(r.item_id)
        sigma = start.inventory.adjusted_demand_std  # backtest error x risk factor
        out = compare_policies(
            feats, params, sigma, fit_predict, days=days,
            service_level=settings.inventory.service_level,
            review_period=settings.inventory.review_period_days,
        )
        raw.append(out)
        cost = {
            policy: policy_cost(res, float(params["unit_cost"]),
                                float(params["holding_cost_rate"]),
                                settings.inventory.ordering_cost, lost_sales_penalty)
            for policy, res in out.items()
        }
        costs.append(cost)
        a, n = out["agentic"], out["naive"]
        per_item.append({
            "item_id": r.item_id, "model": start.forecast.model_used,
            "stockout_days_agentic": a.stockout_days, "stockout_days_naive": n.stockout_days,
            "fill_rate_agentic": a.fill_rate, "fill_rate_naive": n.fill_rate,
            "avg_inv_agentic": a.avg_inventory, "avg_inv_naive": n.avg_inventory,
            "orders_agentic": a.n_orders, "orders_naive": n.n_orders,
            "cost_agentic": cost["agentic"]["total_cost"],
            "cost_naive": cost["naive"]["total_cost"],
        })
        print(
            f"  {r.item_id}: stockout days agentic={a.stockout_days} naive={n.stockout_days}, "
            f"fill {a.fill_rate:.1%} vs {n.fill_rate:.1%}", flush=True
        )
    return {
        "days": days, "totals": aggregate(raw, costs), "by_item": per_item,
        "cost_assumptions": {
            "ordering_cost_per_order": settings.inventory.ordering_cost,
            "lost_sales_penalty": lost_sales_penalty,
            "holding": "avg inventory x unit_cost x holding_cost_rate x days / 365",
            "lost_sales": "lost units x unit_cost x lost_sales_penalty",
        },
    }


def main() -> int:
    """Entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-scenarios", action="store_true")
    parser.add_argument("--skip-simulation", action="store_true")
    parser.add_argument("--skip-demand-shocks", action="store_true")
    parser.add_argument("--skip-rolling-holdout", action="store_true")
    parser.add_argument("--holdout-origins", type=int, default=4,
                        help="Earlier 7-day forecast origins for the rolling hold-out")
    parser.add_argument("--refresh-holdout", action="store_true",
                        help="Ignore cached rolling hold-out runs")
    parser.add_argument("--lost-sales-penalty", type=float, default=1.0,
                        help="Lost-sales cost per unit as a multiple of unit cost")
    parser.add_argument("--shock-items", type=int, default=3)
    args = parser.parse_args()

    settings = load_settings()
    configure_logging(settings.outputs.logs_dir, level="WARNING")
    settings.ensure_output_dirs()
    init_db(settings, source=settings.database.init_source)
    repo = SQLiteRepository(settings)
    results = [r for r in load_latest_results(settings) if r.item_id in repo.item_ids]
    if not results:
        print("No saved results - running the pipeline first ...")
        runner = PipelineRunner(settings, repository=repo)
        try:
            results = runner.run_items()
        finally:
            runner.close()
        runner.save_results(results)

    t0 = time.perf_counter()
    summary_path = settings.outputs.evaluation_dir / "evaluation_summary.json"
    previous = read_json(summary_path) if summary_path.exists() else {}
    summary: dict = {
        "generated_at": utc_now(), "data_source": repo.source, "n_items": len(results),
        **{
            key: previous[key]
            for key in ("rolling_holdout", "inventory_simulation", "scenario_evaluation",
                        "demand_shock_evaluation")
            if key in previous
        },
    }

    print("1/4 Hold-out accuracy (latest window) ...")
    summary["holdout_accuracy"] = holdout_accuracy(results, repo)
    if not args.skip_rolling_holdout:
        print(f"1/4 Rolling-origin hold-out ({args.holdout_origins} origins) ...")
        summary["rolling_holdout"] = run_rolling_holdout(
            [r.item_id for r in results], repo, settings, args.holdout_origins,
            args.refresh_holdout,
        )

    if not args.skip_demand_shocks:
        print(f"2/4 Demand-shock robustness ({args.shock_items} items x 3 scenarios) ...")
        summary["demand_shock_evaluation"] = evaluate_demand_shocks(
            repo.to_dataset(), repo.inventory_params, settings, max_items=args.shock_items
        )

    if not args.skip_simulation:
        print("3/4 Inventory policy simulation (refits models weekly) ...")
        summary["inventory_simulation"] = run_inventory_simulation(
            results, repo, settings, lost_sales_penalty=args.lost_sales_penalty
        )

    if not args.skip_scenarios:
        print("4/4 Critic rule coverage test ...")
        scenario_settings = settings.model_copy(update={
            "outputs": settings.outputs.model_copy(
                update={"root": settings.outputs.evaluation_dir / "scenario_runs"}
            )
        })
        scenarios = default_scenarios()
        # Scenario items are chosen for their demand profile and need not be demo items.
        scenario_items = sorted({s.item_id for s in scenarios if repo.has_item(s.item_id)})
        summary["scenario_evaluation"] = evaluate_scenarios(
            scenarios, repo.to_dataset(scenario_items or None), repo.inventory_params,
            scenario_settings,
        )

    out_dir = settings.outputs.evaluation_dir
    path = write_json(summary_path, summary)
    if summary.get("holdout_accuracy"):
        pd.DataFrame(summary["holdout_accuracy"]["by_model"]).T.to_csv(
            out_dir / "holdout_by_model.csv"
        )
    if summary.get("rolling_holdout"):
        pd.DataFrame(summary["rolling_holdout"]["by_model"]).T.to_csv(
            out_dir / "rolling_holdout_by_model.csv"
        )
    if summary.get("demand_shock_evaluation"):
        pd.DataFrame(summary["demand_shock_evaluation"]["scenarios"]).to_csv(
            out_dir / "demand_shock_evaluation.csv", index=False
        )
    if summary.get("inventory_simulation"):
        pd.DataFrame(summary["inventory_simulation"]["by_item"]).to_csv(
            out_dir / "inventory_simulation.csv", index=False
        )
    if summary.get("scenario_evaluation"):
        pd.DataFrame(summary["scenario_evaluation"]["scenarios"]).to_csv(
            out_dir / "scenario_evaluation.csv", index=False
        )

    report = ROOT / "docs" / "evaluation_report.md"
    report.write_text(render_report(summary), encoding="utf-8")
    print(f"\nEvaluation written to {path} and {report} in {time.perf_counter() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
