"""Run the full evaluation suite and write outputs/evaluation/.

1. Hold-out accuracy of the 7-day forecasts vs real M5 sales.
2. Controlled demand-shock forecast robustness (normal / spike / drop history).
3. Inventory policy simulation (agentic vs naive) over the last 56 days.
4. Critic scenario evaluation (injected anomalies / data issues / supply issues).

Usage:
    python scripts/run_evaluation.py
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
from src.db.loader import init_db  # noqa: E402
from src.db.repository import SQLiteRepository  # noqa: E402
from src.evaluation.demand_shock_eval import evaluate_demand_shocks  # noqa: E402
from src.evaluation.holdout import holdout_accuracy  # noqa: E402
from src.evaluation.inventory_simulation import aggregate, compare_policies  # noqa: E402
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


def run_inventory_simulation(results, repo: SQLiteRepository, settings, days: int = 56) -> dict:
    """Simulate both policies for every item."""
    per_item, raw = [], []
    for r in results:
        clean, _ = clean_item_sales(repo.item_sales(r.item_id))
        feats = build_features(clean)
        holidays = prophet_holidays(feats)
        fit_predict = _fit_predict_factory(
            r.forecast.model_used, r.forecast.arima_order, holidays, settings
        )
        params = repo.item_inventory_params(r.item_id)
        sigma = r.forecast.selected_metrics.rmse * r.risk.uncertainty_multiplier
        out = compare_policies(
            feats, params, sigma, fit_predict, days=days,
            service_level=settings.inventory.service_level,
            review_period=settings.inventory.review_period_days,
        )
        raw.append(out)
        a, n = out["agentic"], out["naive"]
        per_item.append({
            "item_id": r.item_id, "model": r.forecast.model_used,
            "stockout_days_agentic": a.stockout_days, "stockout_days_naive": n.stockout_days,
            "fill_rate_agentic": a.fill_rate, "fill_rate_naive": n.fill_rate,
            "avg_inv_agentic": a.avg_inventory, "avg_inv_naive": n.avg_inventory,
            "orders_agentic": a.n_orders, "orders_naive": n.n_orders,
        })
        print(
            f"  {r.item_id}: stockout days agentic={a.stockout_days} naive={n.stockout_days}, "
            f"fill {a.fill_rate:.1%} vs {n.fill_rate:.1%}", flush=True
        )
    return {"days": days, "totals": aggregate(raw), "by_item": per_item}


def main() -> int:
    """Entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-scenarios", action="store_true")
    parser.add_argument("--skip-simulation", action="store_true")
    parser.add_argument("--skip-demand-shocks", action="store_true")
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
            for key in ("inventory_simulation", "scenario_evaluation", "demand_shock_evaluation")
            if key in previous
        },
    }

    print("1/4 Hold-out accuracy ...")
    summary["holdout_accuracy"] = holdout_accuracy(results, repo)

    if not args.skip_demand_shocks:
        print(f"2/4 Demand-shock robustness ({args.shock_items} items x 3 scenarios) ...")
        summary["demand_shock_evaluation"] = evaluate_demand_shocks(
            repo.to_dataset(), repo.inventory_params, settings, max_items=args.shock_items
        )

    if not args.skip_simulation:
        print("3/4 Inventory policy simulation (refits models weekly) ...")
        summary["inventory_simulation"] = run_inventory_simulation(results, repo, settings)

    if not args.skip_scenarios:
        print("4/4 Critic scenario evaluation ...")
        scenario_settings = settings.model_copy(update={
            "outputs": settings.outputs.model_copy(
                update={"root": settings.outputs.evaluation_dir / "scenario_runs"}
            )
        })
        summary["scenario_evaluation"] = evaluate_scenarios(
            default_scenarios(), repo.to_dataset(), repo.inventory_params, scenario_settings
        )

    out_dir = settings.outputs.evaluation_dir
    path = write_json(summary_path, summary)
    if summary.get("holdout_accuracy"):
        pd.DataFrame(summary["holdout_accuracy"]["by_model"]).T.to_csv(
            out_dir / "holdout_by_model.csv"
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
