# Evaluation Report

_Generated 2026-11-30 16:29:26 UTC from data source `sqlite:m5_raw` (20 items). Regenerate with `python scripts/run_evaluation.py`._

## 1. Forecast accuracy on unseen data

Each model's 7-day forecast is compared with real M5 sales after the forecast origin. MAPE uses non-zero actuals; WAPE = sum|error| / sum(actual). `agent_selected` is the model chosen by the Forecast Agent (after any Critic revision).

### 1a. Rolling-origin hold-out (headline)

The full agent pipeline is re-run at 4 earlier forecast origins (2016-04-24, 2016-05-01, 2016-05-08, 2016-05-15), 7 days apart. At each origin the history is truncated at the origin, so ARIMA order selection, backtests and model choice see no later data; forecasts are scored against the real sales of the following 7 days. Metrics are pooled over 20 items x 4 origins (80 cases).

|  | mae | rmse | mape | wape | n |
|---|---|---|---|---|---|
| ensemble | 6.497 | 9.215 | 0.470 | 0.285 | 560 |
| arima | 6.508 | 9.376 | 0.450 | 0.286 | 560 |
| agent_selected | 6.722 | 9.597 | 0.484 | 0.295 | 560 |
| prophet | 7.254 | 10.031 | 0.527 | 0.319 | 560 |
| seasonal_naive | 7.991 | 11.273 | 0.570 | 0.351 | 560 |

**Win rate of the agent-selected model vs seasonal-naive: 66%** (53 of 80 item x origin cases with a strictly lower 7-day MAE).

Per origin (mean of per-item MAE):

| origin | items | mae_selected | mae_naive | win_rate |
|---|---|---|---|---|
| 2016-04-24 | 20 | 6.289 | 6.879 | 0.600 |
| 2016-05-01 | 20 | 7.424 | 7.336 | 0.550 |
| 2016-05-08 | 20 | 6.186 | 8.629 | 0.800 |
| 2016-05-15 | 20 | 6.987 | 9.121 | 0.700 |

### 1b. Latest single window (dashboard view)

The saved pipeline results scored against the sealed next-7-day holdout: one window, 140 item-days. This is what the dashboard shows; it is too small to rank models on its own.

|  | mae | rmse | mape | wape | n |
|---|---|---|---|---|---|
| ensemble | 7.458 | 11.783 | 0.822 | 0.355 | 140 |
| agent_selected | 7.551 | 12.331 | 0.856 | 0.359 | 140 |
| prophet | 7.605 | 12.045 | 0.783 | 0.362 | 140 |
| arima | 7.908 | 12.478 | 0.894 | 0.376 | 140 |
| seasonal_naive | 8.950 | 15.350 | 0.799 | 0.426 | 140 |

Per item (agent-selected model):

| item_id | actual_7d | forecast_7d | mae | wape |
|---|---|---|---|---|
| FOODS_1_018 | 61.00 | 65.00 | 4.60 | 0.53 |
| FOODS_1_042 | 23.00 | 26.60 | 1.74 | 0.53 |
| FOODS_2_197 | 121.00 | 153.90 | 5.16 | 0.30 |
| FOODS_3_064 | 195.00 | 192.60 | 4.88 | 0.17 |
| FOODS_3_080 | 113.00 | 129.10 | 5.09 | 0.32 |
| FOODS_3_090 | 387.00 | 323.90 | 20.65 | 0.37 |
| FOODS_3_120 | 136.00 | 345.60 | 31.27 | 1.61 |
| FOODS_3_148 | 28.00 | 39.40 | 2.56 | 0.64 |
| FOODS_3_252 | 301.00 | 269.30 | 8.64 | 0.20 |
| FOODS_3_282 | 135.00 | 147.30 | 2.24 | 0.12 |
| FOODS_3_295 | 142.00 | 170.00 | 9.68 | 0.48 |
| FOODS_3_351 | 55.00 | 73.40 | 4.44 | 0.57 |
| FOODS_3_455 | 29.00 | 59.30 | 4.33 | 1.05 |
| FOODS_3_501 | 178.00 | 176.90 | 9.18 | 0.36 |
| FOODS_3_519 | 118.00 | 141.50 | 7.08 | 0.42 |
| FOODS_3_555 | 125.00 | 148.00 | 5.75 | 0.32 |
| FOODS_3_586 | 238.00 | 271.10 | 7.21 | 0.21 |
| FOODS_3_587 | 238.00 | 221.90 | 3.49 | 0.10 |
| FOODS_3_681 | 171.00 | 135.20 | 6.98 | 0.29 |
| FOODS_3_714 | 149.00 | 127.00 | 6.07 | 0.29 |

## 2. Demand-shock forecast robustness

Perturb the last seven observed history days, rerun the full agent pipeline, and score its next-seven-day forecast against untouched real holdout actuals. Holdout actuals are not passed to agents.

Evaluated 3 items across 9 item-scenarios. Positive MAE change means the shock-conditioned forecast performed worse than the same item's unmodified-history baseline.

|  | history_shock_factor | model | mae | rmse | wape | risk_signal_detected | risk_level | mae_change_vs_baseline_pct |
|---|---|---|---|---|---|---|---|---|
| ('FOODS_1_018', 'baseline') | 1.000 | arima | 4.596 | 5.402 | 0.527 | False | MEDIUM | 0.000 |
| ('FOODS_1_018', 'spike_2x') | 2.000 | arima | 5.397 | 6.464 | 0.619 | True | HIGH | 17.410 |
| ('FOODS_1_018', 'drop_50pct') | 0.500 | arima | 4.757 | 5.460 | 0.546 | True | HIGH | 3.500 |
| ('FOODS_1_042', 'baseline') | 1.000 | arima | 1.739 | 2.063 | 0.529 | False | HIGH | 0.000 |
| ('FOODS_1_042', 'spike_2x') | 2.000 | arima | 1.724 | 2.029 | 0.525 | True | HIGH | -0.880 |
| ('FOODS_1_042', 'drop_50pct') | 0.500 | prophet | 1.841 | 2.183 | 0.560 | True | HIGH | 5.880 |
| ('FOODS_2_197', 'baseline') | 1.000 | arima | 5.156 | 6.479 | 0.298 | False | LOW | 0.000 |
| ('FOODS_2_197', 'spike_2x') | 2.000 | arima | 22.359 | 22.779 | 1.294 | True | HIGH | 333.630 |
| ('FOODS_2_197', 'drop_50pct') | 0.500 | arima | 4.145 | 4.710 | 0.240 | True | HIGH | -19.610 |

## 3. Inventory policy simulation

Replay of the last 56 days of actual demand, all items, same starting stock and lead time for both policies. Unmet demand is lost.

* **Agentic** - weekly refit of the selected model; safety stock / reorder point / order-up-to policy with the Risk Agent uncertainty multiplier.
* **Naive** - fixed reorder rule based on average sales.

|  | stockout_days | lost_units | fill_rate | avg_inventory | n_orders | holding_cost | ordering_cost | lost_sales_cost | total_cost |
|---|---|---|---|---|---|---|---|---|---|
| agentic | 9.000 | 136.200 | 0.995 | 2981.100 | 139.000 | 156.730 | 3475.000 | 287.000 | 3918.730 |
| naive | 75.000 | 2027.800 | 0.918 | 3657.000 | 80.000 | 151.280 | 2000.000 | 4142.860 | 6294.150 |

Agentic policy: **9 stockout days vs 75**, fill rate **99.5% vs 91.8%**, orders placed 139 vs 80.

Total cost over the window: **agentic 3,919 vs naive 6,294** (holding 157 vs 151; ordering 3,475 vs 2,000; lost sales 287 vs 4,143).

Cost assumptions: holding = average inventory x unit cost x annual holding rate x days / 365; ordering = orders x 25.0 per order; lost sales = lost units x unit cost x 1.0 (penalty multiplier, an assumption: 1.0 values a lost sale at purchase cost and ignores lost margin and goodwill). Unit costs and holding rates are simulated item parameters, so costs are in the simulated currency unit.

Break-even lost-sales penalty: **0.38x unit cost**. Above it the agentic policy is cheaper in total; below it the naive rule is.

| item_id | model | stockout_days_agentic | stockout_days_naive | fill_rate_agentic | fill_rate_naive | avg_inv_agentic | avg_inv_naive | orders_agentic | orders_naive | cost_agentic | cost_naive |
|---|---|---|---|---|---|---|---|---|---|---|---|
| FOODS_1_018 | arima | 0 | 0 | 1.000 | 1.000 | 59.800 | 142.500 | 6 | 3 | 151.470 | 78.500 |
| FOODS_1_042 | arima | 0 | 1 | 1.000 | 0.969 | 46.100 | 32.400 | 6 | 3 | 151.130 | 79.380 |
| FOODS_2_197 | arima | 1 | 12 | 0.995 | 0.789 | 119.100 | 86.400 | 8 | 4 | 223.460 | 657.920 |
| FOODS_3_064 | arima | 0 | 0 | 1.000 | 1.000 | 136.300 | 279.400 | 7 | 5 | 179.030 | 133.250 |
| FOODS_3_080 | arima | 0 | 0 | 1.000 | 1.000 | 122.400 | 163.600 | 6 | 4 | 155.120 | 106.840 |
| FOODS_3_090 | prophet | 1 | 7 | 0.992 | 0.923 | 357.600 | 361.500 | 8 | 4 | 239.740 | 361.420 |
| FOODS_3_120 | arima | 2 | 16 | 0.976 | 0.647 | 438.000 | 124.800 | 6 | 4 | 383.600 | 2724.680 |
| FOODS_3_148 | arima | 0 | 0 | 1.000 | 1.000 | 54.100 | 79.000 | 5 | 4 | 126.270 | 101.850 |
| FOODS_3_252 | arima | 0 | 0 | 1.000 | 1.000 | 204.200 | 279.100 | 7 | 5 | 183.070 | 136.030 |
| FOODS_3_282 | arima | 2 | 8 | 0.978 | 0.907 | 155.000 | 129.800 | 6 | 4 | 206.520 | 300.990 |
| FOODS_3_295 | arima | 0 | 0 | 1.000 | 1.000 | 120.600 | 341.300 | 7 | 4 | 177.410 | 106.810 |
| FOODS_3_351 | arima | 0 | 0 | 1.000 | 1.000 | 65.800 | 122.400 | 5 | 4 | 126.540 | 102.860 |
| FOODS_3_455 | arima | 1 | 0 | 0.997 | 1.000 | 51.700 | 107.200 | 7 | 4 | 180.770 | 106.620 |
| FOODS_3_501 | arima | 0 | 0 | 1.000 | 1.000 | 160.100 | 300.800 | 7 | 4 | 178.190 | 106.000 |
| FOODS_3_519 | ensemble | 1 | 12 | 0.979 | 0.597 | 84.000 | 40.100 | 12 | 4 | 311.260 | 275.910 |
| FOODS_3_555 | arima | 0 | 10 | 1.000 | 0.840 | 153.100 | 109.800 | 8 | 4 | 206.400 | 297.850 |
| FOODS_3_586 | arima | 0 | 0 | 1.000 | 1.000 | 204.400 | 358.300 | 7 | 4 | 183.550 | 114.980 |
| FOODS_3_587 | arima | 1 | 0 | 0.995 | 1.000 | 157.600 | 378.400 | 6 | 3 | 170.360 | 98.370 |
| FOODS_3_681 | prophet | 0 | 1 | 1.000 | 0.995 | 114.600 | 100.400 | 8 | 6 | 202.860 | 156.470 |
| FOODS_3_714 | arima | 0 | 8 | 1.000 | 0.847 | 176.600 | 119.800 | 7 | 3 | 181.980 | 247.420 |

## 4. Critic rule coverage test

11 scenarios inject demand anomalies, data-quality problems and supply issues into real items and run the full LangGraph pipeline.

> **Caveat:** this is a rule coverage test, not an independent accuracy estimate. The same authors wrote the Critic rules and the scenarios, each scenario targets a known rule, and the expected flags were set with the rules in mind. 100% here shows the rules fire end-to-end on the cases they were designed for; it says nothing about unseen kinds of problems.

| Metric | Value |
|---|---|
| Rule coverage (recall on designed scenarios) | 100% |
| Detection precision (accepted side effects excluded) | 100% |
| Strict precision | 69% |
| Verdict accuracy | 100% |
| Grounding pass rate | 91% |
| Risk Agent signals-only recall | 18% |

| scenario | item_id | expected_flags | detected_flags | unexpected | action | verdict | verdict_ok |
|---|---|---|---|---|---|---|---|
| clean_baseline | FOODS_3_252 | - | - | - | HOLD | APPROVED | True |
| demand_spike | FOODS_3_586 | risk:spike | risk:spike | - | HOLD | APPROVED | True |
| demand_drop | FOODS_3_064 | risk:drop | risk:drop | - | HOLD | APPROVED | True |
| data_gaps | FOODS_3_714 | data_quality | data_quality | - | HOLD | APPROVED_WITH_WARNINGS | True |
| noisy_history | FOODS_3_252 | forecast_accuracy | forecast_accuracy | - | HOLD | APPROVED_WITH_WARNINGS | True |
| intermittent_item | FOODS_3_519 | forecast_accuracy, model_disagreement, revision | forecast_accuracy, high_stockout_probability, model_disagreement, revision, risk:spike | - | EXPEDITE | NEEDS_HUMAN_REVIEW | True |
| long_lead_time | FOODS_3_282 | high_stockout_probability | excessive_order, high_stockout_probability | - | EXPEDITE | APPROVED_WITH_WARNINGS | True |
| zero_stock | FOODS_3_587 | high_stockout_probability | high_stockout_probability, risk:spike | - | EXPEDITE | APPROVED_WITH_WARNINGS | True |
| huge_moq | FOODS_3_455 | excessive_order | excessive_order, high_stockout_probability | - | EXPEDITE | APPROVED_WITH_WARNINGS | True |
| late_open_order | FOODS_3_120 | stockout_before_open_order | stockout_before_open_order | - | HOLD | NEEDS_HUMAN_REVIEW | True |
| overstocked | FOODS_3_090 | - | - | - | HOLD | APPROVED | True |

## Limitations

* **Scope:** one store and one category, 20 items. Results do not generalise to other stores or categories without re-running.
* **Simulated inventory inputs:** M5 has no inventory data. Starting stock, lead times, MOQs, pack sizes, unit costs and holding rates are simulated, so the inventory simulation and costs compare policies under assumed conditions, not observed ones. M5 records sales, not latent demand (lost sales are not observed).
* **ARIMA order look-ahead in backtests:** the Forecast Agent selects the ARIMA order on the full history and then runs the rolling backtest with that order, which slightly flatters ARIMA's backtest metrics (and therefore model selection). The rolling-origin hold-out (1a) does not have this issue: the order is re-selected on the truncated history at each origin.
* **Safety-stock sigma** is the backtest RMSE of the selected model over only folds x horizon points (4 x 7 = 28 by default), so it is a noisy estimate of forecast error.
* The rolling-origin hold-out covers a handful of consecutive weeks; seasonal effects outside those weeks are not tested.
* Shock evaluation perturbs the final seven observed history days; it tests forecast response to a recent regime change, not the ability to predict an unknowable future shock.
* The shock suite uses up to three demo items and one real seven-day holdout window; results are indicative, not statistically conclusive.
