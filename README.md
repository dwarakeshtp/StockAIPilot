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

<sub>Capstone proof of concept · Walmart M5 sales data · store CA_1 · FOODS</sub>

</div>

---

## ✨ At a glance

| | |
|---|---|
| 📈 **Forecast** | Picks the best model (ARIMA, Prophet or an ensemble) and forecasts the next 7 days |
| 🛡️ **Risk** | Scores how far to trust that forecast: 0-100 confidence, LOW / MEDIUM / HIGH risk |
| 📦 **Inventory** | Turns it into an order: safety stock, reorder point, **HOLD · REORDER · EXPEDITE** |
| 🧐 **Critic** | Runs 14 checks, sends the forecast back once if needed, or escalates to a human |
| 💬 **Copilot** | Answers *"Why?"* and *"What if lead time is 10 days?"* from the agents' own numbers |

> [!TIP]
> **Numbers come from code, words from the LLM.** The optional LLM only writes
> explanations, and every one is fact-checked against the real numbers before you see it.

## 🔄 Code flow

```mermaid
%%{init: {"flowchart": {"curve": "basis", "nodeSpacing": 40, "rankSpacing": 50}} }%%
flowchart TB
    M5[/"📂 M5 sales CSV"/] -->|"① init_db"| DB

    subgraph FRONT["🖥️ Front end"]
        UI["Dashboard<br/><sub>Streamlit · :8501</sub>"]
    end

    subgraph BACK["⚡ Back end"]
        API["API<br/><sub>FastAPI · :8000</sub>"]
    end

    subgraph WF["④ 🧠 LangGraph workflow · per product · parallel for 4+"]
        direction LR
        D["🧹 Clean &<br/>features"] --> F["📈 Forecast"] --> R["🛡️ Risk"] --> I["📦 Inventory"] --> C{"🧐 Critic"}
        C -. "revise once" .-> F
    end

    subgraph STORE["🗄️ Storage"]
        direction LR
        DB[("SQLite<br/><sub>sales · runs · decisions</sub>")]
        TR[["📝 outputs/traces/"]]
    end

    UI -->|"② POST /jobs"| API
    API -->|"③"| D
    C -->|"⑤ save"| DB
    C -->|"⑤ trace"| TR
    DB -->|"results"| UI
    UI --> P(["👤 Planner<br/><sub>approve · modify · reject</sub>"])
    P -->|"⑥"| PO[/"🧾 Purchase-order draft"/]

    classDef data   fill:#F3F4F6,stroke:#6B7280,color:#111827
    classDef ui     fill:#F3E8FF,stroke:#7C3AED,color:#1E1B4B
    classDef agent  fill:#EAF1FF,stroke:#286FF0,color:#0D1B2D
    classDef critic fill:#FFF4E5,stroke:#D97706,color:#0D1B2D
    classDef store  fill:#ECFEFF,stroke:#0891B2,color:#083344
    classDef human  fill:#E6F7F2,stroke:#0B9B78,color:#0D1B2D
    class M5,PO data
    class UI,API ui
    class D,F,R,I agent
    class C critic
    class DB,TR store
    class P human

    style FRONT fill:transparent,stroke:#7C3AED,stroke-dasharray:4 3
    style BACK  fill:transparent,stroke:#7C3AED,stroke-dasharray:4 3
    style WF    fill:#F8FAFF,stroke:#286FF0,stroke-width:2px
    style STORE fill:transparent,stroke:#0891B2,stroke-dasharray:4 3
```

| # | Stage | What happens |
|:-:|-------|--------------|
| ① | 📂 **Load** | On first start, M5 sales are loaded into SQLite (`init_db`). |
| ② | ▶️ **Run** | *Run all* calls `POST /jobs`; each product runs through the workflow (in parallel for 4+ products). |
| ③ | 🧹 **Prepare** | Sales are cleaned (gaps filled, likely stockouts masked); calendar and price features are added. |
| ④ | 🤖 **Agents** | Forecast → Risk → Inventory → Critic, with at most **one** revision loop. |
| ⑤ | 💾 **Save** | The result and a step-by-step trace go to SQLite and `outputs/traces/`. |
| ⑥ | ✅ **Decide** | The planner approves, modifies or rejects; approved quantities flow into the purchase-order draft. |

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
| 📊 **Insights** · ⚙️ **AI Settings** | Evaluation results · the backend's live settings |

## 📊 Results

Scored on 20 products against real sales the system had not seen
([full report](docs/evaluation_report.md)):

| | Agents | Simple baseline |
|---|:---:|:---:|
| Forecast error (MAE, 4 weekly origins) | **6.72** | 7.99 |
| Stockout days (56-day simulation) | **9** | 75 |
| Total simulated cost | **3,919** | 6,294 |

Forecasts are 16% more accurate than the baseline, though plain ARIMA is about as good. The
inventory policy prevents most stockouts at lower total cost, at the price of more frequent
orders.

## 📚 Documentation

[Architecture](docs/architecture.md) · [API](docs/api.md) · [Dataset](docs/dataset.md) ·
[Evaluation](docs/evaluation_report.md) · [Final report](docs/final_report.md) ·
[Demo script](docs/demo_script.md) · [Requirements](docs/requirement_checklist.md)

## ⚠️ Limitations

> [!NOTE]
> M5 has no stock data, so **on-hand stock, lead times and costs are simulated**. The scope
> is one store (CA_1), one category (FOODS) and a 7-day horizon. There is no authentication;
> this is a proof of concept, not a production system.
