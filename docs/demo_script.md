# Demo Script (about 9 minutes)

**Setup:** run `scripts/dev.sh` (API on :8000, dashboard on :8501). Optionally add an
OpenRouter or Cohere key to `.env` beforehand so explanations and copilot answers come from
the LLM; otherwise templates and the rule-based copilot router are used. Run **Run all**
once before presenting so every page has results.

## 1. Problem and data (1 min) - Home

* "A store planner must decide every week what to reorder for hundreds of SKUs. Forecasts
  alone are not enough: they need risk, policy and a sanity check."
* Point to the sidebar: M5 Walmart data, store CA_1, FOODS (1,437 SKUs loaded, 20 demo
  items led by 12 curated profiles). Inventory inputs are **simulated**, which is labelled.
* Click **Run all**: four agents run for the demo items as a background job.
* Walk the KPI row, Demand Outlook, Inventory Health and the Recommended Actions table.

## 2. Forecast Agent (1.5 min) - Item Analysis > Forecast, White Sandwich Bread (`FOODS_3_064`)

* The chart shows history, suspected stockout spans, events, the 7-day forecast with its
  80% band, and overlays for ARIMA, Prophet and naive.
* Toggle **Overlay hold-out actuals** to show the real next-week sales on the forecast band.
* The backtest chart and metrics table (MAE / RMSE / MAPE / WAPE per model) show why ARIMA
  was selected and its skill versus naive.

## 3. Risk Agent (1 min) - Item Analysis > Risk & uncertainty

* The confidence gauge and its four components (accuracy, interval precision, model
  agreement, data quality).
* Switch to Hass Avocado (`FOODS_3_519`) (intermittent): low confidence, HIGH risk,
  anomalies flagged.

## 4. Inventory Agent and what-if (1.5 min) - Item Analysis > Inventory & what-if, Ground Beef (`FOODS_3_120`)

* EXPEDITE: the projected stock line crosses zero before the lead time ends; SS, ROP and
  order quantity are shown with their formulas.
* What-if: set lead time to 12 days and service level to 0.98, then run the scenario. The
  side-by-side table shows safety stock and order quantity rising, and the Critic
  re-validates the result.

## 5. Critic, copilot and human decision (2.5 min) - Review & Approval

* The **approval inbox** lists pending items, those needing human review first. Bulk
  approval is only allowed for items the Critic approved.
* Bananas (`FOODS_3_090`): **NEEDS_HUMAN_REVIEW**. The open order arrives after the projected
  stockout, so the Critic escalates even though the Inventory Agent said HOLD. Read the
  explanation aloud.
* Hass Avocado (`FOODS_3_519`): the Critic asked the Forecast Agent to **revise**. Backtest
  WAPE was 62% and ARIMA and Prophet disagreed by about 70%, so it requested the ensemble;
  the agent accepted because the ensemble backtested no worse. The issues remain (the order
  relies on a low-confidence forecast), so it escalates to a human.
* **Planner Copilot:** ask "Why this recommendation?", then "What if lead time is 10 days?".
  Open "How the copilot answered" to show the plan, the tool call and the grounding check.
* Record a decision: **Modify**, a new quantity, reason "Expedite open order instead". It
  appears in the decision history; a second decision on the same run is refused. Download
  the PO draft CSV.

## 6. Agent trace (30 s) - Execution Trace

* The timeline of nodes, including the forecast → critic → forecast loop for Hass Avocado.
  Expand a step to show its inputs, outputs, reasoning and the LLM provider. Download the
  JSON.

## 7. Evaluation (1 min) - Insights

* Rolling-origin hold-out (4 weekly origins, 80 cases): agent-selected MAE 6.72 vs 7.99 for
  seasonal-naive, better on 66% of cases. Be honest: plain ARIMA (6.51) and the ensemble
  (6.50) are slightly better than per-item selection.
* Inventory simulation (56 days): 9 vs 75 stockout days, fill rate 99.5% vs 91.8%; total
  simulated cost 3,919 vs 6,294 despite 139 vs 80 orders.
* Critic rule coverage test: 11 designed scenarios, all flagged with acceptable verdicts;
  the Risk Agent's signals alone would catch 18%. Same authors wrote rules and scenarios.

**Closing line:** "Numbers come from code, words from the LLM, and nothing reaches the
planner unchecked."
