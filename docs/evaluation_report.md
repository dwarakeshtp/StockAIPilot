# Evaluation Report

_Generated 2026-11-30T18:07:26 UTC on 20 products. Regenerate with `python scripts/run_evaluation.py`; per-item detail is in `outputs/evaluation/`._

## 1. Forecast accuracy

Forecasts are scored against real sales the system never saw. MAE = average error in units per day (lower is better); WAPE = total error / total sales. `agent_selected` is the model the Forecast Agent chose.

### 1a. Rolling hold-out (headline)

The agents are re-run at 4 weekly forecast dates (2026-04-26, 2026-05-03, 2026-05-10, 2026-05-17) using only the history before each date (20 products x 4 dates = 80 cases).

|  | mae | rmse | mape | wape | n |
|---|---|---|---|---|---|
| ensemble | 6.489 | 9.199 | 0.470 | 0.285 | 560 |
| arima | 6.508 | 9.376 | 0.450 | 0.286 | 560 |
| agent_selected | 6.657 | 9.516 | 0.483 | 0.292 | 560 |
| prophet | 7.238 | 10.000 | 0.525 | 0.318 | 560 |
| seasonal_naive | 7.991 | 11.273 | 0.570 | 0.351 | 560 |

**Win rate of the agent-selected model vs seasonal-naive: 66%** (53 of 80 cases).

| origin | items | mae_selected | mae_naive | win_rate |
|---|---|---|---|---|
| 2026-04-26 | 20 | 6.066 | 6.879 | 0.600 |
| 2026-05-03 | 20 | 7.429 | 7.336 | 0.550 |
| 2026-05-10 | 20 | 6.162 | 8.629 | 0.800 |
| 2026-05-17 | 20 | 6.971 | 9.121 | 0.700 |

### 1b. Latest week (dashboard view)

One week, 140 product-days: too small to rank models alone.

|  | mae | rmse | mape | wape | n |
|---|---|---|---|---|---|
| ensemble | 7.461 | 11.777 | 0.823 | 0.355 | 140 |
| agent_selected | 7.547 | 12.312 | 0.857 | 0.359 | 140 |
| prophet | 7.592 | 12.016 | 0.782 | 0.361 | 140 |
| arima | 7.908 | 12.478 | 0.894 | 0.376 | 140 |
| seasonal_naive | 8.950 | 15.350 | 0.799 | 0.426 | 140 |

## 2. Demand shocks

Recent history is scaled up or down to mimic a sudden demand change; the forecast is then scored on real sales and compared with the unshocked run.

| scenario | mean_mae_change_pct | risk_detected_share |
|---|---|---|
| baseline | 0.00 | 0.00 |
| drop_50pct | -3.39 | 1.00 |
| spike_2x | 116.72 | 1.00 |

## 3. Inventory simulation

The last 56 days of real demand are replayed with the same starting stock. **Agentic:** the agents' safety stock and reorder policy, with the model, demand error and risk factor estimated only from data before the window and the forecast refit weekly on the sales known at each review date. **Naive:** a fixed reorder rule based on the average sales before the window. Unmet demand is lost.

|  | stockout_days | lost_units | fill_rate | avg_inventory | n_orders | holding_cost | ordering_cost | lost_sales_cost | total_cost |
|---|---|---|---|---|---|---|---|---|---|
| agentic | 19.00 | 259.70 | 0.99 | 2876.50 | 141.00 | 145.65 | 3525.00 | 418.32 | 4088.96 |
| naive | 75.00 | 2027.80 | 0.92 | 3657.00 | 80.00 | 151.28 | 2000.00 | 4142.86 | 6294.15 |

Agentic: **19 stockout days vs 75**, fill rate **99.0% vs 91.8%**, 141 vs 80 orders.

Total cost over the window: **agentic 4,089 vs naive 6,294**. Cost = holding + 25.0 per order + lost units x unit cost x 1. Costs use simulated prices.

The agentic policy is cheaper whenever a lost sale costs more than **0.41x unit cost**.

## 4. Critic rule coverage test

11 scenarios inject known problems (demand spikes, data gaps, supply issues) and run the full workflow. The same team wrote the rules and the scenarios, so this shows the rules work end to end, not how well they catch new kinds of problems.

| Metric | Value |
|---|---|
| Problems caught | 100% |
| Correct verdict | 100% |
| LLM explanations passing the fact check | 82% |
| Caught by Risk Agent signals alone | 18% |

## Limitations

* One store, one category, 20 products, a few consecutive weeks.
* Stock levels, lead times and costs are simulated; M5 records sales, not true demand.
* The backtest used for model choice selects the ARIMA order on the full history, which slightly flatters ARIMA there (the rolling hold-out above is not affected).
* No look-ahead: hold-out and simulation forecasts use only data before each forecast date, with the last known price carried forward.
