# StockPilot AI

Agentic demand forecasting and reorder recommendations for retail, built as a capstone
proof of concept on Walmart's M5 sales data.

Four AI agents forecast next week's demand for each product, judge how much to trust it,
plan the reorder, and check each other's work. A planner then approves, changes or
rejects each recommendation in a dashboard.

## Prerequisites

* **Python 3.11+** and `pip`
* About 1 GB of disk space if you load the full M5 dataset (optional)
* **Optional:** an [OpenRouter](https://openrouter.ai) or [Cohere](https://dashboard.cohere.com)
  API key for LLM-written explanations. Without one, built-in templates are used.

Main dependencies (installed from `requirements.txt`):

| Purpose | Libraries |
|---|---|
| Agents and LLM | LangGraph, LangChain (OpenAI-compatible client) |
| Forecasting | statsmodels (ARIMA), Prophet, pandas, NumPy, SciPy |
| Backend and data | FastAPI, Uvicorn, SQLAlchemy (SQLite), pydantic |
| Dashboard | Streamlit, Plotly |
| Quality | pytest, ruff |

## Steps to run

```bash
# 1. Install
python -m venv .venv
source .venv/bin/activate              # Windows (Git Bash): source .venv/Scripts/activate
pip install -r requirements.txt

# 2. (Optional) add an LLM key
cp .env.example .env                   # then set LLM_PROVIDER and the API key

# 3. (Optional) load the full FOODS category (1,437 products) instead of the 12-product sample
python scripts/init_db.py --download --source raw

# 4. Start the API (:8000) and dashboard (:8501)
scripts/dev.sh
```

Open http://localhost:8501 and click **Run all** in the sidebar. To run the two parts
separately: `uvicorn src.api.main:app --port 8000` and `streamlit run dashboard/app.py`.

Other commands:

```bash
python scripts/run_pipeline.py --items FOODS_3_090   # run the agents from the command line
python scripts/run_evaluation.py                     # regenerate docs/evaluation_report.md
pytest                                               # run the tests (offline)
ruff check src tests scripts dashboard               # lint
```

## Code flow

```
Dashboard ──HTTP──► FastAPI ──► Services ──► LangGraph workflow ──► SQLite
(Streamlit)        (src/api)   (src/services)  (src/orchestration)   (runs, decisions)

LangGraph workflow, per product:
  ingest ─► clean ─► features ─► Forecast ─► Risk ─► Inventory ─► Critic ─► result
                                    ▲                               │
                                    └──── revise once if needed ────┘
```

1. **Load:** on first start, `init_db` loads M5 sales into SQLite.
2. **Request:** clicking *Run all* calls `POST /jobs`; the job service runs each product
   through the LangGraph workflow (in parallel for 4+ products).
3. **Prepare data:** `ingest` reads the product's sales, `clean` fills gaps and masks likely
   stockouts, `features` adds calendar and price features.
4. **Agents:**
   * **Forecast** backtests ARIMA, Prophet and a seasonal-naive baseline, picks the best,
     and forecasts 7 days.
   * **Risk** scores confidence (0-100) and sets LOW / MEDIUM / HIGH risk.
   * **Inventory** computes safety stock, reorder point and order quantity: HOLD, REORDER or
     EXPEDITE.
   * **Critic** runs 14 checks. It approves, sends the forecast back once for revision, or
     escalates to a human. It then writes the explanation with the LLM (fact-checked) or a
     template.
5. **Save:** the result and a step-by-step trace are stored in SQLite and
   `outputs/traces/`.
6. **Decide:** the planner reviews it in the dashboard; `POST /decisions` records the
   decision, and approved quantities flow into the purchase-order draft.

All numbers come from code; the LLM only phrases explanations, and any text whose numbers,
action or quantity don't match the facts is replaced by a template.

## Important modules

| Path | What it does |
|---|---|
| `config/settings.yaml` | All tunable settings: horizon, service level, Critic thresholds, LLM |
| `src/orchestration/graph.py` | The LangGraph workflow, including the Critic revision loop |
| `src/orchestration/runner.py` | Runs the workflow for one or many products; saves traces |
| `src/agents/forecast_agent.py` | Forecast Agent: backtest, model choice, 7-day forecast |
| `src/agents/risk_agent.py` | Risk Agent: confidence score, anomalies, risk level |
| `src/agents/inventory_agent.py` | Inventory Agent: safety stock, reorder point, order quantity |
| `src/agents/critic_agent.py`, `validation_rules.py` | Critic Agent and its 14 rules |
| `src/agents/llm_client.py`, `grounding.py` | LLM access with fallback; fact-checking of LLM text |
| `src/services/copilot.py` | Planner Copilot: answers questions with one tool call |
| `src/services/pipeline.py`, `decisions.py`, `jobs.py` | Business logic used by the API |
| `src/api/` | FastAPI app and routers ([API reference](docs/api.md)) |
| `src/data/`, `src/db/` | Data cleaning, features, SQLite loading and queries |
| `src/models/`, `src/inventory/` | Forecasting models; inventory formulas |
| `src/evaluation/` | Backtests, hold-out, inventory simulation, evaluation report |
| `dashboard/` | Streamlit app: pages in `views/`, agent tabs in `sections/` |
| `scripts/` | `init_db`, `run_pipeline`, `run_evaluation`, `dev.sh` |
| `tests/` | pytest suite on synthetic data (no network) |

## Using the dashboard

* **Home:** KPIs, recommended actions and the Planner Copilot.
* **Review & Approval:** approval inbox (riskiest first), Critic findings, and approve /
  modify / reject.
* **Item Analysis:** forecast, risk and inventory details, plus what-if scenarios.
* **Planner Copilot:** ask *"Why this recommendation?"* or *"What if lead time is 10
  days?"*.
* **Execution Trace**, **Insights** (results) and **AI Settings**.

## Results

On 20 products, scored on real sales the system had not seen
([full report](docs/evaluation_report.md)):

* **Forecasts** are 16% more accurate than a "same as last week" baseline and win in 66% of
  cases. Plain ARIMA is about as good, so automatic model selection adds little.
* **Inventory** (56-day simulation): 9 stockout days instead of 75, at lower total cost
  (3,919 vs 6,294), although it places more orders.

## Documentation

* [Architecture](docs/architecture.md): how the system and agents work
* [API](docs/api.md): endpoints with examples
* [Dataset](docs/dataset.md): data, cleaning and simulated inventory
* [Evaluation report](docs/evaluation_report.md) and [final report](docs/final_report.md)
* [Demo script](docs/demo_script.md) · [Requirement checklist](docs/requirement_checklist.md)

## Limitations

* M5 has no stock data, so on-hand stock, lead times and costs are **simulated**.
* One store (CA_1), one category (FOODS) and a 7-day horizon.
* No authentication; built as a proof of concept, not for production.
