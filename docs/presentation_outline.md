# Presentation Outline (10-12 slides)

1. **Title.** StockPilot AI: Agentic Demand Forecasting & Reorder Recommendations (team,
   course).
2. **Problem.** Weekly replenishment decisions across hundreds of SKUs. Spreadsheet rules
   ignore uncertainty, and ML forecasts are opaque. Cost of stockouts vs overstock.
3. **Objective and scope.** POC: one store (CA_1), FOODS (20 demo SKUs, 12 curated), 7-day horizon,
   rule-based SS/ROP/ROQ, human approval.
4. **Data.** M5 Walmart dataset; item profile table; censored-demand handling; simulated
   inventory (be explicit). Source: `docs/dataset.md`.
5. **Architecture.** Layered diagram from `docs/architecture.md` section 1.
6. **Agent workflow.** LangGraph diagram with the Critic revision loop and human decision
   (section 2).
7. **The four agents.** One row each: input, output, technique (table from
   `agent_design.md`).
8. **Trust by design.** Grounding check, template fallback, 14 Critic rules, verdicts,
   trace, Planner Copilot with grounded tool calls. Show a trace screenshot.
9. **Live demo.** Follow `docs/demo_script.md`: Home, Item Analysis (forecast, what-if),
   Review & Approval (inbox, copilot, decision), Trace.
10. **Results.** Rolling hold-out MAE 6.72 vs 7.99 for naive (better on 66% of cases; plain
    ARIMA and the ensemble are slightly better still); stockout days 9 vs 75, fill rate 99.5%
    vs 91.8%, total simulated cost 3,919 vs 6,294; Critic rule coverage 100% on designed
    scenarios (Risk signals alone: 18%).
11. **Lessons and limitations.** Exploding ARIMA caught by sanity checks; sales ≠ demand;
    simulated inventory; free LLM rate limits.
12. **Future work and Q&A.** Global ML model, multi-store, weather and promotions, ERP feed,
    learning from planner decisions.

Screenshots to capture: Home KPIs, approval inbox, copilot answer, forecast chart with interval, inventory projection
plus what-if comparison, Critic verdict card, trace timeline, metrics page.
