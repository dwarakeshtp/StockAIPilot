# Demo Script (about 9 minutes)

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
| 10 | Insights | Results | "10 vs 75 stockout days at lower cost; forecasts 17% better than baseline." |

**Closing line:** "Numbers come from code, words from the LLM, and nothing reaches the
planner unchecked."

## Slide outline (10 slides)

1. **Title:** StockPilot AI: agentic demand forecasting and reorder recommendations.
2. **Problem:** weekly reorder decisions, uncertainty, and the cost of stockouts vs
   overstock.
3. **Scope:** one store, FOODS, 7-day horizon, human approval.
4. **Data:** M5, stockout-aware cleaning, simulated inventory (say so clearly).
5. **Architecture:** diagram from [architecture.md](architecture.md).
6. **The agents and the Critic loop:** workflow diagram plus one line per agent.
7. **Trust by design:** fact-checked LLM text, 14 Critic rules, traces, Planner Copilot.
8. **Live demo** (table above).
9. **Results:** forecast accuracy, stockouts and cost, Critic coverage, with the honest
   caveats.
10. **Limitations, next steps, Q&A.**
