# Demo Script and Qualitative Review

## Demo (about 9 minutes)

**Before you start:** run `scripts/dev.sh`, open http://localhost:8501 and click **Run all**
once so every page has results. Add an LLM key to `.env` for LLM-written explanations
(optional).

| # | Page | Show | Say |
|---|---|---|---|
| 1 | Home | KPIs, recommended actions, the "simulated inventory" badge | "Planners reorder hundreds of products weekly. Forecasts alone aren't enough." |
| 2 | Item Analysis > Forecast (White Sandwich Bread) | Forecast band, hold-out overlay, backtest table | "Each model is tested on past weeks; the best one is picked." |
| 3 | Item Analysis > Risk (Hass Avocado) | Confidence gauge, HIGH risk, anomalies | "Low confidence means bigger safety stock." |
| 4 | Item Analysis > Inventory (Ground Beef) | EXPEDITE, stock projection; what-if with lead time 12 days | "Every number has a formula; what-if re-checks the plan." |
| 5 | Review & Approval | Approval inbox, riskiest first | "The Critic decides what needs a human." |
| 6 | Review & Approval (Bananas) | NEEDS_HUMAN_REVIEW explanation | "Inventory said HOLD, but the open order arrives after stock runs out. The Critic caught it." |
| 7 | Review & Approval (Hass Avocado) | Revision loop | "Models disagreed, so the Critic sent the forecast back once, then escalated." |
| 8 | Review & Approval | Copilot: "What if lead time is 10 days?"; record a MODIFY decision; download the PO | "Answers come from the agents' numbers and are fact-checked." |
| 9 | Execution Trace | Forecast → Critic → Forecast loop, step details | "Everything is traceable." |
| 10 | Insights | Results | "19 vs 75 stockout days at lower cost; forecasts 17% better than baseline." |

**Closing line:** "Numbers come from code, words from the LLM, and nothing reaches the
planner unchecked."

The slides are in
[`presentation/StockPilot_AI_Presentation.pptx`](presentation/StockPilot_AI_Presentation.pptx).

## Qualitative review

Complements the numbers in [evaluation_report.md](evaluation_report.md) and the
[final report](report/StockPilot_AI_Final_Report.pdf).

### Explainability

| Question a planner asks | Where the answer is |
|---|---|
| Why this model? | Item Analysis > Forecast: backtest scores per model |
| Why this quantity? | Item Analysis > Inventory: safety stock, reorder point, stock projection |
| Can I trust it? | Confidence score, risk level and Critic findings |
| What happened inside? | Execution Trace: every step with inputs, outputs and reasoning |
| What if things change? | What-if panel and Planner Copilot |

### Agent collaboration

* **Hand-offs work:** forecast error lowers confidence, which raises safety stock and the
  order quantity.
* **Feedback loop:** for Hass Avocado the models disagreed by about 70%, so the Critic asked
  for the ensemble. Problems remained, so it escalated to a human instead of looping.
* **Catching what one agent misses:** for Bananas the Inventory Agent said HOLD because an
  order was on the way; the Critic saw it arrives *after* stock runs out and escalated.
* **Weakness:** the Critic is rule-based, so new kinds of problems need new rules.

### Demo feedback

Fill in after the presentation:

| Reviewer | Understood the recommendation? (1-5) | Trust (1-5) | Most useful page | Suggestions |
|---|---|---|---|---|
| | | | | |
