# Final Report

## 1. Problem

Store replenishment needs more than a forecast. A planner must know how far to trust it,
what the inventory policy implies, and whether the order makes business sense. Spreadsheet
rules ignore uncertainty and lead times; ML forecasts are opaque. This POC tests whether a
small team of AI agents, with a Critic and a human in the loop, can produce recommendations
that are both **better** and **explainable**.

## 2. Solution

Four agents run in a LangGraph workflow over Walmart M5 data (store CA_1, FOODS): Forecast,
Risk, Inventory and a Critic that checks the others and can send the forecast back once.
A planner approves, modifies or rejects each recommendation in a Streamlit dashboard, with a
Planner Copilot for questions and what-if scenarios. All numbers come from code; the
optional LLM only writes explanations, which are fact-checked.

Details: [architecture.md](architecture.md) · [dataset.md](dataset.md).

## 3. Results

Source: [evaluation_report.md](evaluation_report.md) (20 products).

**Forecast accuracy** (re-run at 4 weekly forecast dates, scored on real sales):

| Model | MAE (lower is better) |
|---|---|
| Ensemble | 6.49 |
| ARIMA | 6.51 |
| Agent-selected | 6.66 |
| Seasonal-naive baseline | 7.99 |

The agents beat the baseline by 17% and in 66% of cases, but per-product model selection
did not beat simply using ARIMA or the ensemble.

**Inventory** (56-day replay of real demand, simulated stock and costs; the agents' settings
come only from data before the window):

| | Agentic | Simple reorder rule |
|---|---|---|
| Stockout days | **19** | 75 |
| Fill rate | **99.0%** | 91.8% |
| Orders placed | 141 | **80** |
| Total cost | **4,089** | 6,294 |

Far fewer stockouts at lower total cost, at the price of more frequent orders.

**Critic:** all 11 designed test scenarios were caught with the right verdict. Because the
same team wrote the rules and the scenarios, this shows the rules work end to end, not how
well they catch unseen problems.

## 4. Qualitative review

### 4.1 Explainability

| Question a planner asks | Where the answer is |
|---|---|
| Why this model? | Item Analysis > Forecast: backtest scores per model |
| Why this quantity? | Item Analysis > Inventory: safety stock, reorder point, stock projection |
| Can I trust it? | Confidence score, risk level and Critic findings |
| What happened inside? | Execution Trace: every step with inputs, outputs and reasoning |
| What if things change? | What-if panel and Planner Copilot |

### 4.2 Agent collaboration

* **Hand-offs work:** forecast error lowers confidence, which raises safety stock and the
  order quantity.
* **Feedback loop:** for Hass Avocado the models disagreed by about 70%, so the Critic asked
  for the ensemble. Problems remained, so it escalated to a human instead of looping.
* **Catching what one agent misses:** for Bananas the Inventory Agent said HOLD because an
  order was on the way; the Critic saw it arrives *after* stock runs out and escalated.
* **Weakness:** the Critic is rule-based, so new kinds of problems need new rules.

### 4.3 Demo feedback

Fill in after the presentation:

| Reviewer | Understood the recommendation? (1-5) | Trust (1-5) | Most useful page | Suggestions |
|---|---|---|---|---|
| | | | | |

## 5. Limitations and next steps

* Inventory data is simulated, and M5 records sales, not true demand.
* One store, one category, 20 evaluated products: results are directional.
* Free LLM tiers are rate-limited; explanations fall back to templates.
* Next: a global ML model (e.g. LightGBM), more stores, weather and promotions, a real ERP
  stock feed, and learning from planner decisions.

## 6. Conclusion

Cooperating agents with a Critic and a human decision step cut simulated stockouts from 75
to 19 days at lower total cost, and every recommendation comes with a traceable,
fact-checked explanation. Per-product model choice did not beat always using plain ARIMA,
which points to inventory policy and validation, not model selection, as where the agents
add most value.
