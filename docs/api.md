# API

The FastAPI backend is the only way into the data and agents; the dashboard uses it too.

```bash
uvicorn src.api.main:app --port 8000   # interactive docs: http://127.0.0.1:8000/docs
```

All requests and responses are JSON. Full schemas are in the interactive docs.

> Use `127.0.0.1` rather than `localhost`: on Windows, `localhost` tries IPv6 first and
> each new connection to the API can stall for about 2 seconds.

## Endpoints

| Area | Method and path | What it does |
|---|---|---|
| System | `GET /health` | Is the API up and the database loaded? |
| | `GET /system/info` | Data source, products, history window, LLM in use |
| | `GET /system/config` | Effective settings (API keys masked) |
| | `GET /system/graph` | Agent workflow as a Mermaid diagram |
| Products | `GET /items?search=milk` | Search products by code or name (or `item_ids=...` for specific codes) |
| | `GET /items/{item_id}` | Product details and latest run |
| | `GET /items/{item_id}/history` | Cleaned daily sales |
| | `GET /items/{item_id}/sales` | Raw daily sales with price and calendar |
| | `GET /items/{item_id}/actuals` | Real sales after the forecast date (evaluation only) |
| | `GET /calendar/future` | Events and SNAP days in the forecast week |
| | `GET /sales/daily-total?item_ids=...&days=30` | Units sold per day, summed over products (Home demand chart) |
| | `GET`/`PUT /items/{item_id}/inventory` | Read or update stock position (an update marks it as real, not simulated) |
| Agents | `POST /runs` | Run all four agents for one product |
| | `GET /runs` | List of stored runs |
| | `GET /runs/latest?item_ids=...` | Latest result per product |
| | `GET /runs/{run_id}` | One run with every agent output |
| | `GET /runs/{run_id}/trace` | Step-by-step agent trace |
| | `POST /runs/{run_id}/what-if` | Re-plan with new assumptions (lead time, service level, demand, on-hand stock) |
| | `POST /forecasts/{item_id}` | Forecast and risk only, nothing stored |
| Jobs | `POST /jobs` | Run many products in the background (returns 202 and a job id) |
| | `GET /jobs` | Recent jobs |
| | `GET /jobs/{job_id}` | Job progress |
| Decisions | `GET /recommendations` | Latest recommendation per product with its decision status |
| | `POST /decisions` | Approve, modify or reject a run (one decision per run) |
| | `GET /decisions` | Decision history |
| | `GET /decisions/latest` | Most recent decision per product |
| | `GET /purchase-orders/draft` | Purchase-order CSV from approved and modified decisions |
| Copilot | `POST /copilot/ask` | Answer a planner question with one grounded tool call |
| Evaluation | `GET /evaluation/summary` | Latest evaluation results (after `run_evaluation.py`) |
| | `GET /evaluation/tables/{name}` | One evaluation table (`holdout_by_model`, `inventory_simulation`, `scenario_evaluation`) |
| | `GET /evaluation/holdout` | Hold-out accuracy of the latest stored runs |

## Examples

```bash
# Run the demo products in the background, then fetch recommendations
curl -s -X POST 127.0.0.1:8000/jobs -H 'content-type: application/json' -d '{"all_demo": true}'
curl -s 127.0.0.1:8000/recommendations

# What if the supplier needs 10 days?
curl -s -X POST 127.0.0.1:8000/runs/$RUN_ID/what-if -H 'content-type: application/json' \
  -d '{"overrides": {"lead_time_days": 10, "service_level": 0.98}}'

# Record a decision
curl -s -X POST 127.0.0.1:8000/decisions -H 'content-type: application/json' \
  -d '{"run_id": "'$RUN_ID'", "decision": "MODIFIED", "final_qty": 288, "reason": "Case discount"}'

# Ask the copilot
curl -s -X POST 127.0.0.1:8000/copilot/ask -H 'content-type: application/json' \
  -d '{"question": "What if demand rises 20%?", "item_id": "FOODS_3_090"}'
```

## Decision rules

* **APPROVED** keeps the recommended quantity.
* **MODIFIED** needs a different quantity and a reason.
* **REJECTED** sets the quantity to 0 and needs a reason.
* One decision per run. To decide again, re-run the product; the older decision then no
  longer counts toward the purchase order.

## Errors

| Code | Meaning |
|---|---|
| 400 | Decision breaks a rule (the message says which) |
| 404 | Unknown product, run or job |
| 409 | This run already has a decision |
| 422 | Invalid request (e.g. unknown what-if setting) |
| 503 | Database not loaded yet |
