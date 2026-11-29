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


def render_report(summary: dict) -> str:
    """Build the evaluation report markdown from an evaluation summary dict."""
    lines = [
        "# Evaluation Report", "",
        f"_Generated {str(summary.get('generated_at', ''))[:19]} UTC from data source "
        f"`{summary.get('data_source')}` ({summary.get('n_items')} items). "
        "Regenerate with `python scripts/run_evaluation.py`._", "",
    ]

    holdout = summary.get("holdout_accuracy")
    if holdout:
        df = pd.DataFrame(holdout["by_model"]).T[["mae", "rmse", "mape", "wape", "n"]]
        df = df.sort_values("mae").astype({"n": int})
        lines += [
            "## 1. Forecast accuracy on unseen data", "",
            "Each model's 7-day forecast is compared with real M5 sales after the forecast "
            "origin. MAPE uses non-zero actuals; WAPE = sum|error| / sum(actual).", "",
            _table(df), "",
            f"Lowest MAE: **{df.index[0]}**. `agent_selected` is the model chosen by the "
            "Forecast Agent (after any Critic revision).", "",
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
            f"{n['fill_rate']:.1%}**.", "",
            _table(pd.DataFrame(sim["by_item"]).set_index("item_id"), ".3f"), "",
        ]

    scen = summary.get("scenario_evaluation")
    if scen:
        rows = pd.DataFrame(scen["scenarios"]).set_index("scenario")
        cols = ["item_id", "expected_flags", "detected_flags", "unexpected", "action",
                "verdict", "verdict_ok"]
        lines += [
            "## 4. Critic scenario evaluation", "",
            f"{scen['n_scenarios']} scenarios inject demand anomalies, data-quality problems "
            "and supply issues into real items and run the full LangGraph pipeline.", "",
            "| Metric | Value |", "|---|---|",
            f"| Detection recall | {scen['recall']:.0%} |",
            f"| Detection precision (accepted side effects excluded) | {scen['precision']:.0%} |",
            f"| Strict precision | {scen.get('strict_precision', 0):.0%} |",
            f"| Verdict accuracy | {scen['verdict_accuracy']:.0%} |",
            f"| Grounding pass rate | {scen['grounding_pass_rate']:.0%} |",
            f"| Risk Agent signals-only recall | {scen.get('recall_without_critic', 0):.0%} |",
            "", _table(rows[[c for c in cols if c in rows.columns]]), "",
        ]

    lines += [
        "## Limitations", "",
        "* Shock evaluation perturbs the final seven observed history days; it tests forecast "
        "response to a recent regime change, not the ability to predict an unknowable future "
        "shock.",
        "* The shock suite uses up to three demo items and one real seven-day holdout window; "
        "results are indicative, not statistically conclusive.",
        "* M5 records sales, not latent demand. Inventory positions, lead times, MOQs and costs "
        "are simulated because M5 has no inventory data.",
        "* One store and one category are represented in this capstone evaluation.", "",
    ]
    return "\n".join(lines)
