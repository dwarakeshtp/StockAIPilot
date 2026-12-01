<div align="center">

<img src="dashboard/assets/stockpilot_ai_icon.png" alt="StockPilot AI logo" width="96">

# StockPilot AI

**Four AI agents that forecast demand, plan reorders and check each other's work,<br>
so a store planner only has to make the final call.**

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![LangGraph](https://img.shields.io/badge/LangGraph-agents-1C3C3C?logo=langchain&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-backend-009688?logo=fastapi&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-dashboard-FF4B4B?logo=streamlit&logoColor=white)
![SQLite](https://img.shields.io/badge/SQLite-data-003B57?logo=sqlite&logoColor=white)

<sub>Capstone proof of concept · Walmart M5 sales data (dates moved to 2026) · store CA_1 · FOODS</sub>

</div>

---

## ✨ At a glance

| | |
|---|---|
| 📈 **Forecast** | Backtests ARIMA and Prophet, keeps the more accurate one and forecasts the next 7 days |
| 🛡️ **Risk** | Scores how far to trust that forecast: 0-100 confidence, LOW / MEDIUM / HIGH risk |
| 📦 **Inventory** | Turns it into an order: safety stock, reorder point, **HOLD · REORDER · EXPEDITE** |
| 🧐 **Critic** | Runs 14 checks, sends the forecast back once if needed, or escalates to a human |
| 💬 **Copilot** | Answers *"Why?"* and *"What if lead time is 10 days?"* from the agents' own numbers |

> [!TIP]
> **Numbers come from code, words from the LLM.** The optional LLM only writes
> explanations, and every one is fact-checked against the real numbers before you see it.

## 🔄 Code flow

> **Sales in → a reviewed reorder plan out.** Four AI agents pass the baton; a human makes the final call.

```mermaid
flowchart LR
    A["📊<br/>Sales"] --> B["🧹<br/>Clean"] --> C["📈<br/>Forecast"] --> D["🛡️<br/>Risk"] --> E["📦<br/>Order"] --> F{"🧐<br/>Critic"}
    F -. "not convinced? try again" .-> C
    F --> G(["👤<br/>You decide"])

    classDef step fill:#EAF1FF,stroke:#286FF0,color:#0D1B2D,stroke-width:2px
    classDef check fill:#FFF4E5,stroke:#D97706,color:#0D1B2D,stroke-width:2px
    classDef human fill:#E6F7F2,stroke:#0B9B78,color:#0D1B2D,stroke-width:2px
    class A,B,C,D,E step
    class F check
    class G human
```

**In plain words:** clean the sales history → predict demand → size the safety buffer → work out
how much to order → a critic double-checks (and sends it back once if needed) → you approve,
tweak or reject.

## 🧰 Prerequisites

* **Python 3.11+** and `pip`
* *Optional:* an [OpenRouter](https://openrouter.ai) or [Cohere](https://dashboard.cohere.com)
  API key for LLM explanations (templates are used without one)
* *Optional:* ~1 GB of disk for the full M5 dataset

<details>
<summary><b>Main dependencies</b> (installed from <code>requirements.txt</code>)</summary>

| Purpose | Libraries |
|---|---|
| Agents and LLM | LangGraph, LangChain (OpenAI-compatible client) |
| Forecasting | statsmodels (ARIMA), Prophet, pandas, NumPy, SciPy |
| Backend and data | FastAPI, Uvicorn, SQLAlchemy (SQLite), pydantic |
| Dashboard | Streamlit, Plotly |
| Quality | pytest, ruff |

</details>

## 🚀 Steps to run

```bash
# 1 · Install
python -m venv .venv
source .venv/bin/activate              # Windows (Git Bash): source .venv/Scripts/activate
pip install -r requirements.txt

# 2 · (Optional) add an LLM key
cp .env.example .env                   # then set LLM_PROVIDER and the API key

# 3 · (Optional) load the full FOODS category (1,437 products) instead of the 12-product sample
python scripts/init_db.py --download --source raw

# 4 · Start the API (:8000) and dashboard (:8501)
scripts/dev.sh
```

Open **http://localhost:8501** and click **Run all** in the sidebar. 🎉

> [!IMPORTANT]
> **Already have a database from an earlier version?** Rebuild it once to get the 2026
> dates and current product names (runs and decisions are kept):
> `python scripts/init_db.py --source raw --rebuild` (or `--source processed` for the sample).

<details>
<summary><b>More commands</b></summary>

```bash
uvicorn src.api.main:app --port 8000                 # API only (docs at /docs)
streamlit run dashboard/app.py                       # dashboard only
python scripts/run_pipeline.py --items FOODS_3_090   # run the agents from the command line
python scripts/run_evaluation.py                     # regenerate docs/evaluation_report.md
pytest                                               # tests (offline)
ruff check src tests scripts dashboard               # lint
```

</details>

## 🗺️ Important modules

| Path | What it does |
|---|---|
| `config/settings.yaml` | All tunable settings: horizon, service level, Critic thresholds, LLM |
| `src/orchestration/graph.py` | The LangGraph workflow, including the Critic revision loop |
| `src/orchestration/runner.py` | Runs the workflow for one or many products; saves traces |
| `src/agents/forecast_agent.py` | Forecast Agent: backtest, model choice, 7-day forecast |
| `src/agents/risk_agent.py` | Risk Agent: confidence score, anomalies, risk level |
| `src/agents/inventory_agent.py` | Inventory Agent: safety stock, reorder point, order quantity |
| `src/agents/critic_agent.py` · `validation_rules.py` | Critic Agent and its 14 rules |
| `src/agents/llm_client.py` · `grounding.py` | LLM access with fallback; fact-checking of LLM text |
| `src/services/copilot.py` | Planner Copilot: answers questions with one tool call |
| `src/services/` | Business logic behind the API (pipeline, jobs, decisions) |
| `src/api/` | FastAPI app and routers ([API reference](docs/api.md)) |
| `src/data/` · `src/db/` | Cleaning, features, SQLite loading and queries |
| `src/models/` · `src/inventory/` | Forecasting models; inventory formulas |
| `src/evaluation/` | Backtests, hold-out, inventory simulation, evaluation report |
| `dashboard/` | Streamlit app: pages in `views/`, agent tabs in `sections/` |
| `scripts/` · `tests/` | Setup and run scripts · pytest suite on synthetic data |

## 🖥️ The dashboard

| Page | What you do there |
|---|---|
| 🏠 **Home** | See KPIs and recommended actions; ask the Planner Copilot |
| ✅ **Review & Approval** | Work through the approval inbox (riskiest first), read the Critic's findings, decide |
| 🔍 **Item Analysis** | Dig into forecast, risk and inventory; try what-if scenarios |
| 🧭 **Execution Trace** | Follow every agent step, inputs, outputs and reasoning |
| 🎛️ **Orchestrate** | Choose products, run the agents and watch each one's status |
| 📊 **Insights** · ⚙️ **AI Settings** | Evaluation results · the backend's live settings |

<p align="center">
  <img src="docs/images/dashboard/home.png" alt="Home: KPIs, demand outlook, inventory health, recommended actions and the Planner Copilot" width="100%">
  <br><sub><b>Home</b> · KPIs, demand outlook, inventory health, recommended actions and the Planner Copilot</sub>
</p>

<table>
  <tr>
    <td width="50%" align="center">
      <img src="docs/images/dashboard/review.png" alt="Review and Approval: approval inbox sorted by risk">
      <br><sub><b>Review & Approval</b> · approval inbox, riskiest first, with bulk approval</sub>
    </td>
    <td width="50%" align="center">
      <img src="docs/images/dashboard/analysis.png" alt="Item Analysis: forecast KPIs and the 7-day forecast chart">
      <br><sub><b>Item Analysis</b> · model choice, backtest error and the 7-day forecast</sub>
    </td>
  </tr>
  <tr>
    <td width="50%" align="center">
      <img src="docs/images/dashboard/trace.png" alt="Execution Trace: every workflow step including the Critic revision loop">
      <br><sub><b>Execution Trace</b> · every step, including the Critic's revision loop</sub>
    </td>
    <td width="50%" align="center">
      <img src="docs/images/dashboard/orchestrate.png" alt="Orchestrate: pick products and see each agent's result">
      <br><sub><b>Orchestrate</b> · pick products, run the agents, see each agent's result</sub>
    </td>
  </tr>
  <tr>
    <td colspan="2" align="center">
      <img src="docs/images/dashboard/insights.png" alt="Insights: forecast accuracy and model selection results" width="70%">
      <br><sub><b>Insights</b> · out-of-sample accuracy, backtest scores and model selections</sub>
    </td>
  </tr>
</table>

<sub>Screenshots show the 20 demo products with Hass Avocado selected. Inventory inputs are simulated.</sub>

## 📊 Results

Scored on 20 products against real sales the system had not seen
([full report](docs/evaluation_report.md)):

| | Agents | Simple baseline |
|---|:---:|:---:|
| Forecast error (MAE, 4 weekly origins) | **6.66** | 7.99 |
| Stockout days (56-day simulation) | **19** | 75 |
| Total simulated cost | **4,089** | 6,294 |

Forecasts are 17% more accurate than the baseline, but always using plain ARIMA (6.51) or the
ARIMA-Prophet ensemble (6.49) would be slightly better, so automatic model choice adds nothing
here. The inventory policy prevents most stockouts at lower total cost, at the price of more
frequent orders. Stock levels and costs are simulated.

## 📚 Documentation

[Architecture](docs/architecture.md) · [API](docs/api.md) · [Dataset](docs/dataset.md) ·
[Evaluation](docs/evaluation_report.md) · [Final report (PDF)](docs/report/StockPilot_AI_Final_Report.pdf) ·
[Slides](docs/presentation/StockPilot_AI_Presentation.pptx) ·
[Demo script and qualitative review](docs/demo_script.md) · [Requirements](docs/requirement_checklist.md) ·
[Sample agent trace](docs/sample_trace.json) ·
[Capstone report (PDF)](docs/report/StockPilot_AI_Final_Report.pdf) ·
[Presentation (PDF)](docs/presentation/StockPilot_AI_Presentation.pdf) ·
[Presentation (PowerPoint)](docs/presentation/StockPilot_AI_Presentation.pptx)

## ⚠️ Limitations

> [!NOTE]
> M5 has no stock data, so **on-hand stock, lead times and costs are simulated**. The scope
> is one store (CA_1), one category (FOODS) and a 7-day horizon. There is no authentication;
> this is a proof of concept, not a production system.
