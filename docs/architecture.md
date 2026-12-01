# Architecture

## 1. System overview

Three tiers: a Streamlit dashboard calls a FastAPI backend, which runs the agents and stores
everything in SQLite.

```mermaid
flowchart LR
    UI["Streamlit dashboard"] -->|HTTP| API["FastAPI<br/>src/api"]
    API --> SVC["Services<br/>pipeline · jobs · decisions · copilot"]
    SVC --> G["LangGraph workflow<br/>src/orchestration"]
    G --> AG["4 agents<br/>src/agents"]
    AG --> LLM["LLM (optional)<br/>OpenRouter / Cohere"]
    G --> DB[("SQLite<br/>sales · runs · decisions")]
    SVC --> DB
```

Design principles:

* **Numbers from code, words from the LLM.** Every figure is computed deterministically.
  The LLM only phrases explanations, and a check rejects any text whose numbers, action or
  quantity don't match the facts.
* **Typed hand-offs.** Agents exchange pydantic models (`ForecastOutput`, `RiskOutput`,
  `InventoryOutput`, `CriticOutput`), never free text.
* **Thin API.** Routers translate HTTP to service calls; rules live in services, so the
  API, scripts and tests share them.
* **Swappable parts.** Critic rules, forecasters, data sources and LLM providers are
  plug-in classes. Postgres would only need a different database URL.

## 2. Agent workflow

```mermaid
flowchart LR
    S((start)) --> ingest --> clean --> features --> forecast --> risk --> inventory --> critic
    critic -- "needs revision (max once)" --> forecast
    critic -- "final verdict" --> E((end)) --> H{{"Planner: approve / modify / reject"}}
```

* Each step is traced (inputs, outputs, reasoning, timing) to `outputs/traces/<run_id>.json`
  and shown on the Execution Trace page. If a step fails, the partial trace is still saved.
  Example: [sample_trace.json](sample_trace.json), a real run for Hass Avocado where the
  Critic sent the forecast back once (11 steps).
* **What-if** reuses the stored forecast and risk, and re-runs only `inventory -> critic`
  with new assumptions.
* **Batches** of 4 or more products run in parallel worker processes.

## 3. The agents

### Forecast Agent

Scores **ARIMA** and **Prophet** on a rolling backtest (4 folds × 7 days; MAE, RMSE, MAPE,
WAPE) and keeps the one with the lower MAE. A **seasonal-naive** model ("same as last week")
is backtested too, as a yardstick for forecast skill; it is used only if both ARIMA and
Prophet produce implausible forecasts. It returns a 7-day forecast with an 80% interval. If the Critic asks it to switch to the ensemble, it
agrees only when the ensemble backtests no more than 5% worse.

### Risk & Uncertainty Agent

Scores confidence from 0 to 100:

```
confidence = 100 × (0.4 accuracy + 0.3 interval precision + 0.2 model agreement
                    + 0.1 data quality) − 5 per recent anomaly (max 15)
```

Below 45 is HIGH risk, 70 or above is LOW. A recent demand spike or drop, or a forecast well
above recent demand, raises the risk one level. Risk inflates safety stock: ×1.0 (LOW), ×1.2 (MEDIUM), ×1.4 (HIGH).

### Inventory Planning Agent

| Quantity | Formula |
|---|---|
| Safety stock | z × √(L·σ² + μ²·σL²) |
| Reorder point | μ·L + safety stock |
| Order quantity | μ·(L + 7) + safety stock − inventory position, rounded to pack size and MOQ |

μ = mean forecast demand, σ = backtest RMSE × risk factor, L = lead time, z from the 95%
service level. If the inventory position is at or below the reorder point, it orders:
**EXPEDITE** when stock would run out before a new order could arrive, otherwise **REORDER**.
Above the reorder point it says **HOLD** (the Critic still escalates a HOLD whose stock runs
out before an open order arrives).

### Critic Agent

Runs 14 rules over all outputs and gives a verdict:

| Verdict | When |
|---|---|
| NEEDS_REVISION | A fixable forecast issue (e.g. models disagree); sends the Forecast Agent back once |
| NEEDS_HUMAN_REVIEW | A critical issue, or a risky combination (e.g. HOLD but stock runs out before the open order arrives) |
| APPROVED_WITH_WARNINGS | Only warnings |
| APPROVED | No issues |

Rules cover forecast sanity, accuracy, model disagreement, skill vs baseline, missing
backtest data, oversized orders, safety stock size, stockout risk, low-confidence large
orders and data quality (full list: `src/agents/validation_rules.py`). The Critic then
writes the explanation: one LLM call (or a template) covering its verdict and the other
agents' narratives.

### Planner Copilot

Answers planner questions with **one tool call** on the stored results:

| Tool | Example question |
|---|---|
| `explain` | "Why this recommendation?" |
| `what_if` | "What if lead time is 10 days?" (runs the what-if workflow; never records a decision) |
| `list` | "Which high-risk items are pending?" |

The LLM chooses the tool (a keyword parser does it when there is no LLM). Answers pass the
same checks as the Critic's explanation, or fall back to a template.

## 4. Data and storage

On first start, `init_db` loads M5 into SQLite: the whole CA_1 FOODS category from
`data/raw/` (1,437 products) if present, otherwise the committed 12-product sample. All
dates are shifted to 2026 on load (see [dataset.md](dataset.md)).

| Table | Holds |
|---|---|
| `items`, `calendar`, `daily_sales`, `prices` | Product master and sales history |
| `sales_holdout` | Real sales after the forecast date (evaluation only) |
| `inventory_positions` | Simulated stock, lead times, pack sizes, costs |
| `pipeline_runs` | Every agent run (full result as JSON) |
| `decisions` | Planner decisions (one per run) |
| `jobs` | Background batch runs |

Rebuilding (`scripts/init_db.py --rebuild`) reloads the data and keeps runs and decisions.

## 5. When things go wrong

| Situation | Behaviour |
|---|---|
| LLM unavailable, or its text fails the checks | Second provider, then a template |
| Unstable ARIMA or failing Prophet | Implausible models are excluded; the others continue |
| No usable recent sales | Safety stock uses a fallback estimate; the Critic escalates to a human |
| One product fails in a batch | The batch continues; the job is marked `partial` |
| API not running | The dashboard shows how to start it |
| Invalid or duplicate decision | Clear 400 / 409 message in the decision form |
