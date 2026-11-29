# Evaluation Report

_Generated 2026-11-28 14:04:04 UTC from data source `sqlite:m5_processed` (12 items). Regenerate with `python scripts/run_evaluation.py`._

## 1. Forecast accuracy on unseen data

Each model's 7-day forecast is compared with real M5 sales after the forecast origin. MAPE uses non-zero actuals; WAPE = sum|error| / sum(actual).

|  | mae | rmse | mape | wape | n |
|---|---|---|---|---|---|
| agent_selected | 8.572 | 14.600 | 1.094 | 0.358 | 84 |
| ensemble | 8.622 | 13.968 | 1.064 | 0.360 | 84 |
| prophet | 8.772 | 14.123 | 1.008 | 0.367 | 84 |
| arima | 9.078 | 14.876 | 1.144 | 0.380 | 84 |
| seasonal_naive | 10.167 | 18.285 | 0.939 | 0.425 | 84 |

Lowest MAE: **agent_selected**. `agent_selected` is the model chosen by the Forecast Agent (after any Critic revision).

Per item (agent-selected model):

| item_id | actual_7d | forecast_7d | mae | wape |
|---|---|---|---|---|
| FOODS_3_064 | 195.00 | 192.60 | 4.88 | 0.17 |
| FOODS_3_090 | 387.00 | 323.90 | 20.65 | 0.37 |
| FOODS_3_120 | 136.00 | 345.60 | 31.27 | 1.61 |
| FOODS_3_148 | 28.00 | 39.40 | 2.56 | 0.64 |
| FOODS_3_252 | 301.00 | 269.30 | 8.64 | 0.20 |
| FOODS_3_282 | 135.00 | 147.30 | 2.24 | 0.12 |
| FOODS_3_351 | 55.00 | 73.40 | 4.44 | 0.57 |
| FOODS_3_455 | 29.00 | 59.30 | 4.33 | 1.05 |
| FOODS_3_519 | 118.00 | 141.50 | 7.08 | 0.42 |
| FOODS_3_586 | 238.00 | 271.10 | 7.21 | 0.21 |
| FOODS_3_587 | 238.00 | 221.90 | 3.49 | 0.10 |
| FOODS_3_714 | 149.00 | 127.00 | 6.07 | 0.29 |

## 2. Demand-shock forecast robustness

Perturb the last seven observed history days, rerun the full agent pipeline, and score its next-seven-day forecast against untouched real holdout actuals. Holdout actuals are not passed to agents.

Evaluated 3 items across 9 item-scenarios. Positive MAE change means the shock-conditioned forecast performed worse than the same item's unmodified-history baseline.

|  | history_shock_factor | model | mae | rmse | wape | risk_signal_detected | risk_level | mae_change_vs_baseline_pct |
|---|---|---|---|---|---|---|---|---|
| ('FOODS_3_064', 'baseline') | 1.000 | arima | 4.876 | 7.304 | 0.175 | False | LOW | 0.000 |
| ('FOODS_3_064', 'spike_2x') | 2.000 | arima | 15.377 | 17.098 | 0.552 | True | HIGH | 215.340 |
| ('FOODS_3_064', 'drop_50pct') | 0.500 | arima | 7.628 | 9.380 | 0.274 | True | HIGH | 56.440 |
| ('FOODS_3_090', 'baseline') | 1.000 | prophet | 20.645 | 25.628 | 0.373 | False | MEDIUM | 0.000 |
| ('FOODS_3_090', 'spike_2x') | 2.000 | prophet | 37.971 | 44.689 | 0.687 | True | HIGH | 83.920 |
| ('FOODS_3_090', 'drop_50pct') | 0.500 | ensemble | 21.352 | 29.841 | 0.386 | True | HIGH | 3.420 |
| ('FOODS_3_120', 'baseline') | 1.000 | arima | 31.272 | 38.784 | 1.610 | False | MEDIUM | 0.000 |
| ('FOODS_3_120', 'spike_2x') | 2.000 | ensemble | 57.220 | 62.777 | 2.945 | True | HIGH | 82.980 |
| ('FOODS_3_120', 'drop_50pct') | 0.500 | arima | 21.381 | 26.750 | 1.101 | True | HIGH | -31.630 |

## 3. Inventory policy simulation

Replay of the last 56 days of actual demand, all items, same starting stock and lead time for both policies. Unmet demand is lost.

* **Agentic** - weekly refit of the selected model; safety stock / reorder point / order-up-to policy with the Risk Agent uncertainty multiplier.
* **Naive** - fixed reorder rule based on average sales.

|  | stockout_days | lost_units | fill_rate | avg_inventory | n_orders |
|---|---|---|---|---|---|
| agentic | 8.000 | 130.200 | 0.992 | 2085.300 | 83.000 |
| naive | 51.000 | 1590.800 | 0.905 | 2379.800 | 48.000 |

Agentic policy: **8 stockout days vs 51**, fill rate **99.2% vs 90.5%**.

| item_id | model | stockout_days_agentic | stockout_days_naive | fill_rate_agentic | fill_rate_naive | avg_inv_agentic | avg_inv_naive | orders_agentic | orders_naive |
|---|---|---|---|---|---|---|---|---|---|
| FOODS_3_064 | arima | 0 | 0 | 1.000 | 1.000 | 136.300 | 279.400 | 7 | 5 |
| FOODS_3_090 | prophet | 1 | 7 | 0.992 | 0.923 | 357.600 | 361.500 | 8 | 4 |
| FOODS_3_120 | arima | 2 | 16 | 0.976 | 0.647 | 438.000 | 124.800 | 6 | 4 |
| FOODS_3_148 | arima | 0 | 0 | 1.000 | 1.000 | 54.100 | 79.000 | 5 | 4 |
| FOODS_3_252 | arima | 0 | 0 | 1.000 | 1.000 | 204.200 | 279.100 | 7 | 5 |
| FOODS_3_282 | arima | 2 | 8 | 0.978 | 0.907 | 155.000 | 129.800 | 6 | 4 |
| FOODS_3_351 | arima | 0 | 0 | 1.000 | 1.000 | 65.800 | 122.400 | 5 | 4 |
| FOODS_3_455 | arima | 1 | 0 | 0.997 | 1.000 | 51.700 | 107.200 | 7 | 4 |
| FOODS_3_519 | ensemble | 1 | 12 | 0.979 | 0.597 | 84.000 | 40.100 | 12 | 4 |
| FOODS_3_586 | arima | 0 | 0 | 1.000 | 1.000 | 204.400 | 358.300 | 7 | 4 |
| FOODS_3_587 | arima | 1 | 0 | 0.995 | 1.000 | 157.600 | 378.400 | 6 | 3 |
| FOODS_3_714 | arima | 0 | 8 | 1.000 | 0.847 | 176.600 | 119.800 | 7 | 3 |

## 4. Critic scenario evaluation

11 scenarios inject demand anomalies, data-quality problems and supply issues into real items and run the full LangGraph pipeline.

| Metric | Value |
|---|---|
| Detection recall | 100% |
| Detection precision (accepted side effects excluded) | 100% |
| Strict precision | 69% |
| Verdict accuracy | 100% |
| Grounding pass rate | 100% |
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

* Shock evaluation perturbs the final seven observed history days; it tests forecast response to a recent regime change, not the ability to predict an unknowable future shock.
* The shock suite uses up to three demo items and one real seven-day holdout window; results are indicative, not statistically conclusive.
* M5 records sales, not latent demand. Inventory positions, lead times, MOQs and costs are simulated because M5 has no inventory data.
* One store and one category are represented in this capstone evaluation.
