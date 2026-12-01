"""Render evaluation_summary.json as a markdown report."""
from __future__ import annotations

import pandas as pd

from src.utils.clock import fmt_ist


def _table(df: pd.DataFrame, floatfmt: str = ".3f") -> str:
    """Markdown table without the optional tabulate dependency."""
    def cell(value: object) -> str:
        return format(value, floatfmt) if isinstance(value, float) else str(value)

    header = [df.index.name or "", *map(str, df.columns)]
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for row in df.itertuples(name=None):
        out.append("| " + " | ".join([str(row[0]), *(cell(v) for v in row[1:])]) + " |")
    return "\n".join(out)


def _metrics_table(by_model: dict) -> pd.DataFrame:
    df = pd.DataFrame(by_model).T[["mae", "rmse", "mape", "wape", "n"]]
    return df.sort_values("mae").astype({"n": int})


def _breakeven_penalty(agentic: pd.Series, naive: pd.Series, penalty: float) -> float | None:
    """Lost-sales penalty at which both policies cost the same (``None`` if undefined)."""
    if penalty <= 0:
        return None
    extra_fixed = (agentic["holding_cost"] + agentic["ordering_cost"]
                   - naive["holding_cost"] - naive["ordering_cost"])
    lost_value_per_penalty = (naive["lost_sales_cost"] - agentic["lost_sales_cost"]) / penalty
    if lost_value_per_penalty <= 0:
        return None
    return max(extra_fixed / lost_value_per_penalty, 0.0)


def _shock_summary(scenarios: list[dict]) -> pd.DataFrame:
    """One row per shock scenario: mean MAE change vs baseline and Risk detection rate."""
    df = pd.DataFrame(scenarios)
    agg = {}
    if "mae_change_vs_baseline_pct" in df.columns:
        agg["mean_mae_change_pct"] = ("mae_change_vs_baseline_pct", "mean")
    if "risk_signal_detected" in df.columns:
        agg["risk_detected_share"] = ("risk_signal_detected", "mean")
    if not agg:
        agg["items"] = ("item_id", "count")
    return df.groupby("scenario").agg(**agg)


def render_report(summary: dict) -> str:
    """Build the evaluation report markdown from an evaluation summary dict.

    Kept short on purpose: per-item and per-scenario detail lives in the CSV files
    under ``outputs/evaluation/``.
    """
    lines = [
        "# Evaluation Report", "",
        f"_Generated {fmt_ist(summary.get('generated_at'), '%Y-%m-%d %H:%M:%S')} on "
        f"{summary.get('n_items')} products. Regenerate with "
        "`python scripts/run_evaluation.py`; per-item detail is in `outputs/evaluation/`._", "",
        "## 1. Forecast accuracy", "",
        "Forecasts are scored against real sales the system never saw. MAE = average error in "
        "units per day (lower is better); WAPE = total error / total sales. "
        "`agent_selected` is the model the Forecast Agent chose.", "",
    ]
    rolling = summary.get("rolling_holdout")
    if rolling:
        lines += [
            "### 1a. Rolling hold-out (headline)", "",
            f"The agents are re-run at {rolling['n_origins']} weekly forecast dates "
            f"({', '.join(rolling['origins'])}) using only the history before each date "
            f"({rolling['n_items']} products x {rolling['n_origins']} dates = "
            f"{rolling['n_cases']} cases).", "",
            _table(_metrics_table(rolling["by_model"])), "",
            f"**Win rate of the agent-selected model vs seasonal-naive: "
            f"{rolling['win_rate_vs_naive']:.0%}** ({rolling['wins']} of {rolling['n_cases']} "
            "cases).", "",
        ]
        failed = rolling.get("failed_runs") or []
        if failed:
            listed = "; ".join(f"{f['item_id']} @ {f['origin']}" for f in failed)
            lines += [f"{len(failed)} run(s) failed and are excluded: {listed}.", ""]
        if rolling.get("by_origin"):
            lines += [_table(pd.DataFrame(rolling["by_origin"]).set_index("origin"), ".3f"), ""]

    holdout = summary.get("holdout_accuracy")
    if holdout:
        df = _metrics_table(holdout["by_model"])
        lines += [
            "### 1b. Latest week (dashboard view)", "",
            f"One week, {int(df['n'].max())} product-days: too small to rank models alone.", "",
            _table(df), "",
        ]

    shock = summary.get("demand_shock_evaluation")
    if shock:
        lines += ["## 2. Demand shocks", "",
                  "Recent history is scaled up or down to mimic a sudden demand change; the "
                  "forecast is then scored on real sales and compared with the unshocked run.",
                  ""]
        if shock.get("scenarios"):
            lines += [_table(_shock_summary(shock["scenarios"]), ".2f"), ""]
        else:
            lines += [shock.get("reason", "No shock scenarios were scored."), ""]

    sim = summary.get("inventory_simulation")
    if sim:
        totals = pd.DataFrame(sim["totals"]).T
        a, n = totals.loc["agentic"], totals.loc["naive"]
        lines += [
            "## 3. Inventory simulation", "",
            f"The last {sim['days']} days of real demand are replayed with the same starting "
            "stock. **Agentic:** the agents' safety stock and reorder policy, with the model, "
            "demand error and risk factor estimated only from data before the window and "
            "the forecast refit weekly on the sales known at each review date. **Naive:** a "
            "fixed reorder rule based on the average sales before the window. Unmet demand "
            "is lost.", "",
            _table(totals, ".2f"), "",
            f"Agentic: **{int(a['stockout_days'])} stockout days vs "
            f"{int(n['stockout_days'])}**, fill rate **{a['fill_rate']:.1%} vs "
            f"{n['fill_rate']:.1%}**, {int(a['n_orders'])} vs {int(n['n_orders'])} orders.", "",
        ]
        if "total_cost" in totals.columns:
            assume = sim.get("cost_assumptions", {})
            penalty = float(assume.get("lost_sales_penalty", 1.0))
            lines += [
                f"Total cost over the window: **agentic {a['total_cost']:,.0f} vs naive "
                f"{n['total_cost']:,.0f}**. Cost = holding + "
                f"{assume.get('ordering_cost_per_order', '?')} per order + lost units x unit "
                f"cost x {penalty:g}. Costs use simulated prices.", "",
            ]
            breakeven = _breakeven_penalty(a, n, penalty)
            if breakeven is not None:
                lines += [f"The agentic policy is cheaper whenever a lost sale costs more than "
                          f"**{breakeven:.2f}x unit cost**.", ""]

    scen = summary.get("scenario_evaluation")
    if scen:
        lines += [
            "## 4. Critic rule coverage test", "",
            f"{scen['n_scenarios']} scenarios inject known problems (demand spikes, data gaps, "
            "supply issues) and run the full workflow. The same team wrote the rules and the "
            "scenarios, so this shows the rules work end to end, not how well they catch "
            "new kinds of problems.", "",
            "| Metric | Value |", "|---|---|",
            f"| Problems caught | {scen['recall']:.0%} |",
            f"| Correct verdict | {scen['verdict_accuracy']:.0%} |",
            f"| LLM explanations passing the fact check | {scen['grounding_pass_rate']:.0%} |",
            f"| Caught by Risk Agent signals alone | {scen.get('recall_without_critic', 0):.0%} |",
            "",
        ]

    lines += [
        "## Limitations", "",
        f"* One store, one category, {summary.get('n_items')} products, a few consecutive weeks.",
        "* Stock levels, lead times and costs are simulated; M5 records sales, not true demand.",
        "* The backtest used for model choice selects the ARIMA order on the full history, "
        "which slightly flatters ARIMA there (the rolling hold-out above is not affected).",
        "* No look-ahead: hold-out and simulation forecasts use only data before each "
        "forecast date, with the last known price carried forward.",
        "",
    ]
    return "\n".join(lines)
