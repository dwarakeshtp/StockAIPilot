# Evaluation Report

_Generated 2026-11-30 18:55:48 UTC from data source `sqlite:m5_processed` (12 items). Regenerate with `python scripts/run_evaluation.py`._

## 1. Forecast accuracy on unseen data

Each model's 7-day forecast is compared with real M5 sales after the forecast origin. MAPE uses non-zero actuals; WAPE = sum|error| / sum(actual).

|  | mae | rmse | mape | wape | n |
|---|---|---|---|---|---|
| agent_selected | 8.578 | 14.627 | 1.094 | 0.359 | 84 |
| ensemble | 8.624 | 13.978 | 1.064 | 0.361 | 84 |
| prophet | 8.796 | 14.159 | 1.008 | 0.368 | 84 |
| arima | 9.078 | 14.876 | 1.144 | 0.380 | 84 |
| seasonal_naive | 10.167 | 18.285 | 0.939 | 0.425 | 84 |

Lowest MAE: **agent_selected**. `agent_selected` is the model chosen by the Forecast Agent (after any Critic revision).

Per item (agent-selected model):

| item_id | actual_7d | forecast_7d | mae | wape |
|---|---|---|---|---|
| FOODS_3_064 | 195.00 | 192.60 | 4.88 | 0.17 |
| FOODS_3_090 | 387.00 | 320.70 | 20.72 | 0.37 |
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
| ('FOODS_3_090', 'baseline') | 1.000 | prophet | 20.724 | 25.808 | 0.375 | False | MEDIUM | 0.000 |
| ('FOODS_3_090', 'spike_2x') | 2.000 | prophet | 38.384 | 45.042 | 0.694 | True | HIGH | 85.210 |
| ('FOODS_3_090', 'drop_50pct') | 0.500 | ensemble | 21.133 | 29.534 | 0.382 | True | HIGH | 1.970 |
| ('FOODS_3_120', 'baseline') | 1.000 | arima | 31.272 | 38.784 | 1.610 | False | MEDIUM | 0.000 |
| ('FOODS_3_120', 'spike_2x') | 2.000 | ensemble | 57.185 | 62.745 | 2.943 | True | HIGH | 82.870 |
| ('FOODS_3_120', 'drop_50pct') | 0.500 | arima | 21.381 | 26.750 | 1.101 | True | HIGH | -31.630 |

## Limitations

* Shock evaluation perturbs the final seven observed history days; it tests forecast response to a recent regime change, not the ability to predict an unknowable future shock.
* The shock suite uses up to three demo items and one real seven-day holdout window; results are indicative, not statistically conclusive.
* M5 records sales, not latent demand. Inventory positions, lead times, MOQs and costs are simulated because M5 has no inventory data.
* One store and one category are represented in this capstone evaluation.
