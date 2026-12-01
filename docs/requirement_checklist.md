# Requirement Checklist

| Requirement | Status | Where |
|---|---|---|
| **Scope** | | |
| POC, one category, one store | ✅ | FOODS, CA_1 ([dataset.md](dataset.md)) |
| Sales forecasting and inventory recommendations | ✅ | `src/agents/` |
| Dashboard | ✅ | `dashboard/` |
| **Data** | | |
| Walmart sales data, cleaned | ✅ | M5; `src/data/cleaning.py` (stockout-aware) |
| Train/test split | ✅ | Rolling backtest and real hold-out (`src/evaluation/`) |
| Data quality validation | ✅ | `src/data/quality.py`, Critic `data_quality` rule |
| **Agents** | | |
| Forecast Agent: load data, forecast, output values | ✅ | `forecast_agent.py` (ARIMA, Prophet, ensemble) |
| Risk Agent: confidence, anomalies, risk score | ✅ | `risk_agent.py`, `confidence.py`, `anomaly.py` |
| Inventory Agent: safety stock, reorder quantity, stockout risk | ✅ | `inventory_agent.py`, `src/inventory/` |
| Critic Agent: validate, summarise, explain | ✅ | `critic_agent.py`, 14 rules in `validation_rules.py` |
| Agent workflow, reasoning logs, saved outputs | ✅ | LangGraph (`src/orchestration/`), traces, SQLite |
| **ML** | | |
| Baseline model | ✅ | Seasonal-naive |
| Forecast evaluation (MAE, RMSE) | ✅ | `src/evaluation/metrics.py` |
| **Dashboard** | | |
| Forecast and inventory views | ✅ | Item Analysis page |
| Agent trace | ✅ | Execution Trace page |
| Performance metrics | ✅ | Insights page |
| **Evaluation** | | |
| Forecast accuracy, inventory KPIs, stockout simulation | ✅ | [evaluation_report.md](evaluation_report.md) |
| Explainability and collaboration review | ✅ | [demo_script.md](demo_script.md#qualitative-review) |
| Demo feedback | ⬜ | Template in [demo_script.md](demo_script.md#demo-feedback) (fill in after the demo) |
| **Deliverables** | | |
| Architecture and workflow diagrams | ✅ | [architecture.md](architecture.md) |
| Dataset documentation | ✅ | [dataset.md](dataset.md) |
| Working prototype and demo | ✅ | `scripts/dev.sh`, [demo_script.md](demo_script.md) |
| Final report | ✅ | [StockPilot_AI_Final_Report.pdf](report/StockPilot_AI_Final_Report.pdf) |
| Presentation deck | ✅ | [StockPilot_AI_Presentation.pptx](presentation/StockPilot_AI_Presentation.pptx) |
| **Stretch goals** | | |
| Demand shock detection | ✅ | Spike / drop detection in the Risk Agent |
| LLM-powered explanations | ✅ | OpenRouter / Cohere, fact-checked |
| Planner Copilot (extra) | ✅ | `src/services/copilot.py` |
| Weather data, multi-store | ⬜ | Future work |
