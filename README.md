# StockPilot AI - Agentic Demand Forecasting & Inventory Reorder Recommendations

A capstone proof of concept in which four cooperating AI agents, orchestrated with
**LangGraph**, turn Walmart (M5) daily sales history into **7-day demand forecasts** and
**explainable reorder recommendations**. A planner reviews each recommendation (Approve /
Modify / Reject) in a **Streamlit** dashboard.

It is built like a small production system with three tiers:

* **Data layer:** the M5 CSVs are loaded into **SQLite** at initialisation, covering the
  whole CA_1 FOODS category (1,437 items, 2.79M daily rows). Agents read through a
  repository, never from files.
* **API layer:** a **FastAPI** backend exposes data, forecasting, inventory,
  agent-workflow, background-job, decision, evaluation and Planner Copilot endpoints.
* **Presentation:** a **Streamlit** dashboard that talks to the API over HTTP.

```
Ingestion -> Cleaning -> Feature Engineering -> Forecast Agent -> Risk & Uncertainty Agent
          -> Inventory Planning Agent -> Critic Agent --(revise once)--> Forecast Agent
                                                    \-> API -> Dashboard + human decision
```

| Agent | Responsibility | Core technique |
|---|---|---|
| Forecast Agent | Train ARIMA, Prophet and a seasonal-naive baseline; backtest; choose a model; 7-day forecast with 80% interval; declines a Critic revision that would backtest worse | statsmodels SARIMAX, Prophet, rolling-origin backtest (MAE / RMSE / MAPE / WAPE) |
| Risk & Uncertainty Agent | Confidence score 0-100, anomaly / spike / drop detection, risk level | Weighted accuracy + interval precision + model agreement + data quality |
| Inventory Planning Agent | Safety stock, reorder point, order quantity, stockout probability, stock projection | Normal-approximation SS with lead-time variance, order-up-to policy, pack / MOQ rounding |
| Critic Agent | 14 validation rules, verdict, revision request, grounded business explanation | Rule engine + LLM explanation checked for grounded numbers and the right action / quantity, with template fallback |

Every agent returns a **pydantic** model. Every step is written to a **JSON trace**, and the
LLM is optional: with no API key the system runs fully deterministic and uses template
explanations.

## Quick start

Requirements: Python 3.11+ (tested on 3.11 and 3.14).

```bash
git clone <this-repo> && cd StockAIPilot
python -m venv .venv && source .venv/bin/activate   # Windows (Git Bash): source .venv/Scripts/activate
pip install -r requirements.txt

python scripts/init_db.py --download --source raw   # optional: whole category from raw M5 (~450 MB download)
scripts/dev.sh                                      # API on :8000 and dashboard on :8501
```

Or start the two tiers separately:

```bash
uvicorn src.api.main:app --port 8000     # API docs: http://localhost:8000/docs
streamlit run dashboard/app.py           # talks to STOCKPILOT_API_URL (default http://localhost:8000)
```

On its first start the API creates `data/db/stockpilot.db`. If the raw M5 CSVs are in
`data/raw/`, it loads the whole CA_1 FOODS category (about 10 s). Otherwise it loads the
committed 12-item seed (`data/processed/`), so a fresh clone works without downloads. The
simulated inventory parameters (`data/simulated/`) and the product catalog
(`data/reference/`, illustrative food names for the anonymised M5 item codes) are committed
too.

In the dashboard, click **Run all** to run the agents for the demo items as a background
job (the 12 curated catalogue profiles, plus a demand-profile mix up to `data.n_items` when
the full category is loaded; batches of 4 or more items run in parallel worker
processes), or use **Search products** to analyse any other SKU. One click runs at most
50 products; use `POST /jobs` or `scripts/run_pipeline.py` for more. The API reference with
curl examples is in [docs/api.md](docs/api.md).

The dashboard is organised around the planner's workflow:

* **Home** - KPIs, recommended actions and the Planner Copilot.
* **Review & Approval** - an **approval inbox** (pending items, riskiest first, with bulk
  approval of Critic-approved items), the selected recommendation with its validation
  findings, the copilot, and the decision form. One decision per run: re-run an item to
  decide again (a re-run supersedes older decisions, also in the PO draft).
* **Item Analysis** - the Forecast, Risk and Inventory/what-if workspaces as tabs.
* **Execution Trace**, **Orchestrate**, **Insights** and **AI Settings** (the backend's
  effective settings, read from `GET /system/config`).

### Planner Copilot

Ask questions such as "Why this recommendation?", "What if lead time is 10 days?", "What
if demand rises 20%?" or "Which high risk items are pending?". The copilot
(`src/services/copilot.py`, `POST /copilot/ask`) routes the question to one tool -
`explain`, `what_if` or `list` - with the LLM (or a keyword parser when no LLM is
configured), runs it on the stored agent results, and answers. The answer passes the same
numeric grounding check as the Critic and must state the right action and quantity, or a
template answer is shown. What-if questions create a scenario run, never a decision.

> **Upgrading an existing database?** Product names and the curated demo set changed. Run
> `python scripts/init_db.py --source raw --rebuild` (runs and decisions are kept).

<details>
<summary>pip blocked on your network? Use conda-forge instead</summary>

```bash
# micromamba / mamba / conda all work
micromamba create -p ./.venv -c conda-forge python=3.11 pandas numpy pyarrow scipy statsmodels \
  prophet pydantic pydantic-settings pyyaml python-dotenv structlog streamlit plotly pytest \
  pytest-cov ruff langgraph langchain-core langchain-openai sqlalchemy fastapi uvicorn httpx
```
</details>

## Enable the LLM (optional)

```bash
cp .env.example .env
# then edit .env:
LLM_PROVIDER=openrouter            # or cohere
OPENROUTER_API_KEY=sk-or-...       # free models end with ":free"
OPENROUTER_MODEL=meta-llama/llama-3.3-70b-instruct:free
COHERE_API_KEY=...                 # optional second provider (fallback)
```

Both providers are called through OpenAI-compatible endpoints with `langchain-openai`.
Fallbacks run in order: primary provider, then the secondary provider (if
`LLM_ENABLE_FALLBACK=true`), then deterministic templates. Any LLM text that contains a
number not present in the agent facts is rejected (grounding check), and the Critic's
explanation must also state the recommended action and quantity; otherwise the template is
used. The same checks apply to Planner Copilot answers.

Token usage is kept low: once the Critic's verdict is final, a single call writes the
explanation and the Forecast, Risk and Inventory narratives together (`llm.narration:
batched`). Facts are sent once, as compact JSON, and nothing is generated for drafts the
Critic sends back for revision. That is 1 call per item instead of about 4, and about 56%
fewer prompt tokens. Identical prompts are served from an in-memory LRU cache. Set
`llm.narration: per_agent` to restore one call per agent.

## Performance

Forecasting dominates run time (ARIMA order selection and backtests). The speed-ups below
leave every number unchanged; they are configured in the `performance` section of
`config/settings.yaml`:

* The ARIMA fit from order selection is reused as the final model, and parameter standard
  errors (never used) are skipped.
* Batches of 4 or more items run in worker processes, up to 4 by default
  (`STOCKPILOT_MAX_WORKERS`, 1 = sequential). The 12 seed items take about 10 s instead of
  about 30 s. If workers cannot start, the batch runs in-process.
* Model runs are cached per item, so Critic revisions and re-runs on unchanged data skip
  refitting.
* Prophet intervals are sampled with a fixed seed, so confidence scores are reproducible.

## Command line

```bash
python scripts/init_db.py                          # create / load the database (idempotent)
python scripts/init_db.py --source raw --rebuild   # reload from the raw CSVs (runs and decisions kept)
python scripts/run_pipeline.py                     # demo items -> pipeline_runs table
python scripts/run_pipeline.py --items FOODS_3_090 FOODS_3_202
python scripts/run_evaluation.py                   # rolling hold-out, inventory simulation + cost, Critic coverage
python scripts/run_evaluation.py --refresh-holdout # re-run cached rolling hold-out runs after pipeline changes
pytest                                             # unit, integration, API and dashboard tests
ruff check src tests scripts dashboard
```

The same workflows over HTTP:

```bash
curl -s -X POST localhost:8000/jobs -H 'content-type: application/json' -d '{"all_demo": true}'
curl -s localhost:8000/recommendations
curl -s -X POST localhost:8000/forecasts/FOODS_3_090
curl -s -X POST localhost:8000/copilot/ask -H 'content-type: application/json'   -d '{"question": "What if lead time is 10 days?", "item_id": "FOODS_3_090"}'
```

Rebuild the 12-item parquet seed from raw M5 (optional):

```bash
python scripts/build_subset.py --download          # Kaggle CLI or public GitHub mirror
```

## Results (20 SKUs, CA_1 / FOODS)

Full numbers and caveats: [docs/evaluation_report.md](docs/evaluation_report.md), regenerated
by `scripts/run_evaluation.py`.

* **Rolling-origin hold-out (headline):** the pipeline is re-run on history truncated at 4
  weekly origins and scored on the real next 7 days (20 items x 4 origins = 80 cases, 560
  points). The agent-selected model has MAE 6.72 vs 7.99 for seasonal-naive (WAPE 29.5% vs
  35.1%) and beats naive on 66% of cases. It does **not** beat plain ARIMA (6.51) or the
  ensemble (6.50), so model selection by backtest adds little over always using ARIMA.
* **Inventory simulation (56 days, actual demand, simulated stock and costs):** 9 stockout
  days vs 75 for a naive fixed-reorder rule (fill rate 99.5% vs 91.8%), with 139 vs 80
  orders. Total cost (holding + 25 per order + lost sales at unit cost) is **3,919 vs
  6,294**; the agentic policy is cheaper whenever a lost sale costs more than 0.38x unit cost.
* **Critic rule coverage test (11 designed scenarios):** every scenario raised its target
  flag and got an acceptable verdict. The same team wrote the rules and the scenarios, so
  this shows the rules fire end to end. It is not an independent accuracy estimate.

## Project layout

```
config/settings.yaml        all tunable parameters (horizon, service level, critic thresholds, database, api)
data/                       raw M5 (gitignored) / db (SQLite, gitignored) / processed seed / simulated / reference
src/
  config/                   pydantic settings + .env overrides
  db/                       SQLite engine, schema, loader (init_db), SQLiteRepository, run/decision/job stores
  api/                      FastAPI app, schemas, routers (system, items, runs, jobs, decisions, evaluation, copilot)
  services/                 pipeline, job, decision, evaluation and Planner Copilot services used by the API
  data/                     ingestion (M5 / parquet / synthetic), quality, cleaning, features, Repository protocol
  models/                   BaseForecaster, ARIMA, Prophet, seasonal-naive, ensemble
  evaluation/               metrics, backtest, hold-out, inventory simulation, scenario eval, report
  inventory/                safety stock / ROP / ROQ / stockout formulas
  agents/                   schemas, LLM client, grounding, prompts, 4 agents, critic rules
  orchestration/            LangGraph state, graph, tracing, runner, human decisions
  logging/                  structlog JSON logging
dashboard/                  Streamlit app (7 pages; agent workspaces in sections/) + components (api_client, state, charts, formatting, copilot)
scripts/                    init_db / dev.sh / download / build subset / run pipeline / run evaluation
tests/                      pytest suite (synthetic data, no network)
docs/                       architecture, API, agent design, dataset, roadmap, evaluation, final report, demo script
notebooks/                  EDA and forecasting experiments
outputs/                    traces, logs, evaluation (generated)
```

## Documentation

* [Architecture, sequence and ER diagrams](docs/architecture.md)
* [HTTP API reference](docs/api.md)
* [Agent design](docs/agent_design.md)
* [Dataset](docs/dataset.md)
* [Implementation roadmap](docs/roadmap.md)
* [Evaluation report](docs/evaluation_report.md)
* [Final report](docs/final_report.md)
* [Demo script](docs/demo_script.md) and [presentation outline](docs/presentation_outline.md)
* [Requirement checklist](docs/requirement_checklist.md)

## Limitations

* M5 has no inventory data. On-hand stock, open orders, lead times, MOQs and costs are
  **simulated** (seeded) and labelled as such in the UI and in Critic issues.
* M5 records sales, not demand. Long zero streaks on otherwise active items are treated as
  suspected stockouts and excluded from training.
* One store and one category (all 1,437 FOODS SKUs are in the database; 12 curated demo
  profiles; the other product names are synthetic labels) and a 7-day horizon, as scoped
  for a POC.
* The Planner Copilot makes one tool call per question and has no conversation memory.
* No authentication on the API. In-process agent runs are serialised (one at a time); only
  multi-item jobs fan out to worker processes. Postgres,
  Docker and scheduled runs are natural next steps; only the SQLAlchemy URL would change for
  Postgres.
