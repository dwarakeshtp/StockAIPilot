"""Render evaluation_summary.json as a markdown report."""
from __future__ import annotations

import pandas as pd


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


def render_report(summary: dict) -> str:
    """Build the evaluation report markdown from an evaluation summary dict."""
    lines = [
        "# Evaluation Report", "",
        f"_Generated {str(summary.get('generated_at', ''))[:19]} UTC from data source "
        f"`{summary.get('data_source')}` ({summary.get('n_items')} items). "
        "Regenerate with `python scripts/run_evaluation.py`._", "",
    ]

    lines += [
        "## 1. Forecast accuracy on unseen data", "",
        "Each model's 7-day forecast is compared with real M5 sales after the forecast origin. "
        "MAPE uses non-zero actuals; WAPE = sum|error| / sum(actual). `agent_selected` is the "
        "model chosen by the Forecast Agent (after any Critic revision).", "",
    ]
    rolling = summary.get("rolling_holdout")
    if rolling:
        df = _metrics_table(rolling["by_model"])
        lines += [
            "### 1a. Rolling-origin hold-out (headline)", "",
            f"The full agent pipeline is re-run at {rolling['n_origins']} earlier forecast "
            f"origins ({', '.join(rolling['origins'])}), {rolling.get('step_days', 7)} days "
            "apart. At each origin the history is truncated at the origin, so ARIMA order "
            "selection, backtests and model choice see no later data; forecasts are scored "
            "against the real sales of the following 7 days. Metrics are pooled over "
            f"{rolling['n_items']} items x {rolling['n_origins']} origins "
            f"({rolling['n_cases']} cases).", "",
            _table(df), "",
            f"**Win rate of the agent-selected model vs seasonal-naive: "
            f"{rolling['win_rate_vs_naive']:.0%}** ({rolling['wins']} of {rolling['n_cases']} "
            "item x origin cases with a strictly lower 7-day MAE).", "",
        ]
        failed = rolling.get("failed_runs") or []
        if failed:
            listed = "; ".join(f"{f['item_id']} @ {f['origin']}" for f in failed)
            lines += [
                f"**{len(failed)} item x origin run(s) failed and are excluded** ({listed}). "
                f"First error: `{failed[0]['error']}`. Excluding them can flatter the "
                "results, because failures cluster on unusual histories.", "",
            ]
        if rolling.get("by_origin"):
            lines += ["Per origin (mean of per-item MAE):", "",
                      _table(pd.DataFrame(rolling["by_origin"]).set_index("origin"), ".3f"), ""]

    holdout = summary.get("holdout_accuracy")
    if holdout:
        df = _metrics_table(holdout["by_model"])
        lines += [
            "### 1b. Latest single window (dashboard view)", "",
            "The saved pipeline results scored against the sealed next-7-day holdout: one "
            f"window, {int(df['n'].max())} item-days. This is what the dashboard shows; it is "
            "too small to rank models on its own.", "",
            _table(df), "",
        ]
        if holdout.get("by_item"):
            items = pd.DataFrame(holdout["by_item"]).set_index("item_id")
            lines += ["Per item (agent-selected model):", "",
                      _table(items[["actual_7d", "forecast_7d", "mae", "wape"]], ".2f"), ""]

    shock = summary.get("demand_shock_evaluation")
    if shock:
        lines += [
            "## 2. Demand-shock forecast robustness", "",
            shock.get("method",
                      "Controlled recent-history perturbation scored against real holdout."),
            "",
        ]
        if shock.get("scenarios"):
            shock_df = pd.DataFrame(shock["scenarios"]).set_index(["item_id", "scenario"])
            cols = [c for c in (
                "history_shock_factor", "model", "mae", "rmse", "wape",
                "risk_signal_detected", "risk_level", "mae_change_vs_baseline_pct",
            ) if c in shock_df.columns]
            lines += [
                f"Evaluated {shock['n_items']} items across {shock['n_scenarios']} "
                "item-scenarios. Positive MAE change means the shock-conditioned forecast "
                "performed worse than the same item's unmodified-history baseline.", "",
                _table(shock_df[cols], ".3f"), "",
            ]
        else:
            lines += [shock.get("reason", "No eligible shock scenarios were scored."), ""]

    sim = summary.get("inventory_simulation")
    if sim:
        totals = pd.DataFrame(sim["totals"]).T
        a, n = totals.loc["agentic"], totals.loc["naive"]
        cost_lines = []
        if "total_cost" in totals.columns:
            assume = sim.get("cost_assumptions", {})
            cost_lines = [
                f"Total cost over the window: **agentic {a['total_cost']:,.0f} vs naive "
                f"{n['total_cost']:,.0f}** (holding {a['holding_cost']:,.0f} vs "
                f"{n['holding_cost']:,.0f}; ordering {a['ordering_cost']:,.0f} vs "
                f"{n['ordering_cost']:,.0f}; lost sales {a['lost_sales_cost']:,.0f} vs "
                f"{n['lost_sales_cost']:,.0f}).", "",
                "Cost assumptions: holding = average inventory x unit cost x annual holding "
                "rate x days / 365; ordering = orders x "
                f"{assume.get('ordering_cost_per_order', '?')} per order; lost sales = lost "
                f"units x unit cost x {assume.get('lost_sales_penalty', 1.0)} (penalty "
                "multiplier, an assumption: 1.0 values a lost sale at purchase cost and "
                "ignores lost margin and goodwill). Unit costs and holding rates are simulated "
                "item parameters, so costs are in the simulated currency unit.", "",
            ]
            breakeven = _breakeven_penalty(a, n, float(assume.get("lost_sales_penalty", 1.0)))
            if breakeven is not None:
                cost_lines += [
                    f"Break-even lost-sales penalty: **{breakeven:.2f}x unit cost**. Above it "
                    "the agentic policy is cheaper in total; below it the naive rule is.", "",
                ]
        lines += [
            "## 3. Inventory policy simulation", "",
            f"Replay of the last {sim['days']} days of actual demand, all items, same starting "
            "stock and lead time for both policies. Unmet demand is lost.", "",
            "* **Agentic** - weekly refit of the selected model; safety stock / reorder point / "
            "order-up-to policy with the Risk Agent uncertainty multiplier.",
            "* **Naive** - fixed reorder rule based on average sales.", "",
            _table(totals, ".3f"), "",
            f"Agentic policy: **{int(a['stockout_days'])} stockout days vs "
            f"{int(n['stockout_days'])}**, fill rate **{a['fill_rate']:.1%} vs "
            f"{n['fill_rate']:.1%}**, orders placed {int(a['n_orders'])} vs "
            f"{int(n['n_orders'])}.", "",
            *cost_lines,
            _table(pd.DataFrame(sim["by_item"]).set_index("item_id"), ".3f"), "",
        ]

    scen = summary.get("scenario_evaluation")
    if scen and scen.get("scenarios"):
        rows = pd.DataFrame(scen["scenarios"]).set_index("scenario")
        cols = ["item_id", "expected_flags", "detected_flags", "unexpected", "action",
                "verdict", "verdict_ok"]
        lines += [
            "## 4. Critic rule coverage test", "",
            f"{scen['n_scenarios']} scenarios inject demand anomalies, data-quality problems "
            "and supply issues into real items and run the full LangGraph pipeline.", "",
            "> **Caveat:** this is a rule coverage test, not an independent accuracy estimate. "
            "The same authors wrote the Critic rules and the scenarios, each scenario targets a "
            "known rule, and the expected flags were set with the rules in mind. 100% here "
            "shows the rules fire end-to-end on the cases they were designed for; it says "
            "nothing about unseen kinds of problems.", "",
            "| Metric | Value |", "|---|---|",
            f"| Rule coverage (recall on designed scenarios) | {scen['recall']:.0%} |",
            f"| Detection precision (accepted side effects excluded) | {scen['precision']:.0%} |",
            f"| Strict precision | {scen.get('strict_precision', 0):.0%} |",
            f"| Verdict accuracy | {scen['verdict_accuracy']:.0%} |",
            f"| Grounding pass rate | {scen['grounding_pass_rate']:.0%} |",
            f"| Risk Agent signals-only recall | {scen.get('recall_without_critic', 0):.0%} |",
            "", _table(rows[[c for c in cols if c in rows.columns]]), "",
        ]

    lines += [
        "## Limitations", "",
        f"* **Scope:** one store and one category, {summary.get('n_items')} items. Results do not "
        "generalise to other stores or categories without re-running.",
        "* **Simulated inventory inputs:** M5 has no inventory data. Starting stock, lead "
        "times, MOQs, pack sizes, unit costs and holding rates are simulated, so the "
        "inventory simulation and costs compare policies under assumed conditions, not "
        "observed ones. M5 records sales, not latent demand (lost sales are not observed).",
        "* **ARIMA order look-ahead in backtests:** the Forecast Agent selects the ARIMA order "
        "on the full history and then runs the rolling backtest with that order, which "
        "slightly flatters ARIMA's backtest metrics (and therefore model selection). The "
        "rolling-origin hold-out (1a) does not have this issue: the order is re-selected on "
        "the truncated history at each origin.",
        "* **Safety-stock sigma** is the backtest RMSE of the selected model over only "
        "folds x horizon points (4 x 7 = 28 by default), so it is a noisy estimate of "
        "forecast error.",
        "* The rolling-origin hold-out covers a handful of consecutive weeks; seasonal effects "
        "outside those weeks are not tested.",
        "* Shock evaluation perturbs the final seven observed history days; it tests forecast "
        "response to a recent regime change, not the ability to predict an unknowable future "
        "shock.",
        "* The shock suite uses up to three demo items and one real seven-day holdout window; "
        "results are indicative, not statistically conclusive.",
        "",
    ]
    return "\n".join(lines)
