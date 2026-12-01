"""Shared dashboard state: API access, cached results and sidebar controls.

All data comes from the FastAPI backend through :mod:`dashboard.components.api_client`.
"""
from __future__ import annotations

import html
import importlib
import logging
import threading
import time

import pandas as pd
import streamlit as st

from dashboard.components.api_client import ApiError, StockPilotClient, get_client
from src.agents.schemas import PipelineResult
from src.config.settings import Settings
from src.data.catalog import Product, fallback_product

RESULTS_KEY = "results"
WHATIF_KEY = "what_if_results"
ITEM_KEY = "selected_item"
EXTRA_ITEMS_KEY = "extra_items"
PRODUCTS_KEY = "products"
SEARCH_PICK_KEY = "search_pick"
JOB_POLL_SECONDS = 1.0
JOB_MAX_POLLS = 300  # 5 minutes; batches are capped at MAX_BATCH items
# Largest batch the dashboard runs in one click (about 40 s with 4 workers). Bigger
# batches belong to `POST /jobs` or scripts/run_pipeline.py, not a blocking UI call.
MAX_BATCH = 50

# Libraries the other pages need. Importing them takes a few seconds the first time in
# a server process, so a background thread loads them while the first page is shown.
_WARM_MODULES = (
    "plotly.graph_objects",
    "pandas.io.formats.style",  # styled tables; also pulls in matplotlib
    "dashboard.components.charts",
    "dashboard.components.copilot",
    "src.orchestration.decisions",
)
_log = logging.getLogger(__name__)


def _warm_up() -> None:
    for name in _WARM_MODULES:
        try:
            importlib.import_module(name)
        except Exception:  # noqa: BLE001 - warming is best effort
            _log.warning("warm-up import failed: %s", name, exc_info=True)
    try:  # Plotly loads each trace type's validators on first use.
        import plotly.graph_objects as go
        go.Figure([go.Scatter(x=[0], y=[0]), go.Bar(x=[0], y=[0]), go.Pie(values=[1]),
                   go.Indicator(value=0)]).to_json()
    except Exception:  # noqa: BLE001
        _log.warning("warm-up figure failed", exc_info=True)


@st.cache_resource(show_spinner=False)
def start_warm_up() -> threading.Thread:
    """Start the background import warm-up once per server process."""
    thread = threading.Thread(target=_warm_up, name="dashboard-warm-up", daemon=True)
    thread.start()
    return thread


def get_settings() -> Settings:
    """The backend's effective settings (fetched from the API once per session).

    The UI never reads its own copy of the config, so what it shows always matches
    the backend that produced the results.
    """
    if "backend_settings" not in st.session_state:
        st.session_state["backend_settings"] = Settings.model_validate(api().config())
    return st.session_state["backend_settings"]


def api() -> StockPilotClient:
    """The API client."""
    return get_client()


def system_info() -> dict:
    """Backend info, fetched once per session."""
    if "system_info" not in st.session_state:
        st.session_state["system_info"] = api().system_info()
    return st.session_state["system_info"]


def _products() -> dict[str, Product]:
    return st.session_state.setdefault(PRODUCTS_KEY, {})


def _remember(rows: list[dict]) -> None:
    fields = set(Product.model_fields)
    for row in rows:
        _products()[row["item_id"]] = Product(**{k: v for k, v in row.items() if k in fields})


def demo_items() -> list[str]:
    """Demo item ids (cached per session)."""
    if "demo_items" not in st.session_state:
        page = api().items(demo_only=True, limit=500)
        _remember(page["items"])
        st.session_state["demo_items"] = [r["item_id"] for r in page["items"]]
    return st.session_state["demo_items"]


def all_items() -> list[str]:
    """Every item id, demo items first (fetched in pages once per session)."""
    if "all_items" not in st.session_state:
        ids: list[str] = []
        while True:
            page = api().items(limit=500, offset=len(ids))
            _remember(page["items"])
            ids += [r["item_id"] for r in page["items"]]
            if not page["items"] or len(ids) >= page["total"]:
                break
        st.session_state["all_items"] = ids
    return st.session_state["all_items"]


def get_product(item_id: str) -> Product:
    """Display metadata (name, department) for an item code."""
    product = _products().get(item_id)
    if product is None:
        try:
            _remember([api().item(item_id)["item"]])
            product = _products()[item_id]
        except ApiError:
            product = fallback_product(item_id)
    return product


def product_label(item_id: str) -> str:
    """Name plus item code, e.g. ``Bananas (FOODS_3_090)``."""
    return get_product(item_id).label


@st.cache_data(show_spinner=False, ttl=600)
def get_history(item_id: str) -> pd.DataFrame:
    """Cleaned daily history of an item (with stockout flags)."""
    return api().history(item_id)


@st.cache_data(show_spinner=False, ttl=600)
def get_daily_sales_total(item_ids: tuple[str, ...], days: int) -> pd.DataFrame:
    """Units sold per day summed over ``item_ids`` (one API call, cached)."""
    return api().daily_sales_total(list(item_ids), days)


@st.cache_data(show_spinner=False, ttl=600)
def get_future_actuals(item_id: str) -> pd.DataFrame | None:
    """Observed sales after the forecast origin (evaluation only)."""
    return api().actuals(item_id)


def results() -> dict[str, PipelineResult]:
    """Latest stored run per item, loaded from the API on first access."""
    if RESULTS_KEY not in st.session_state:
        runs = api().latest_runs()
        # Fetch display names for all result items in one call, not one call per item.
        missing = [i for i in runs if i not in _products()]
        if missing:
            _remember(api().items_by_id(missing))
        st.session_state[RESULTS_KEY] = runs
    return st.session_state[RESULTS_KEY]


def what_if_results() -> dict[str, PipelineResult]:
    """What-if results by item (session only; also stored server-side)."""
    return st.session_state.setdefault(WHATIF_KEY, {})


def store_results(new_results: list[PipelineResult]) -> None:
    """Merge freshly fetched results into the session."""
    current = results()
    for result in new_results:
        current[result.item_id] = result
        what_if_results().pop(result.item_id, None)


def selected_item() -> str | None:
    """Currently selected item id."""
    return st.session_state.get(ITEM_KEY)


def selected_result() -> PipelineResult | None:
    """Pipeline result of the selected item, if available."""
    item = selected_item()
    return results().get(item) if item else None


def run_pipeline(item_ids: list[str]) -> None:
    """Queue a background job and poll safely until it reaches a terminal state."""
    item_ids = list(dict.fromkeys(item_ids))
    if not item_ids:
        st.sidebar.warning("Select at least one product before running the pipeline.")
        return
    if len(item_ids) > MAX_BATCH:
        st.warning(f"Running the first {MAX_BATCH} of {len(item_ids)} products. Use "
                   "`POST /jobs` or `scripts/run_pipeline.py` for larger batches.")
        item_ids = item_ids[:MAX_BATCH]

    client = api()
    job = client.submit_job(item_ids)
    bar = st.progress(0.0, text="Job queued ...")
    job_id = job["job_id"]

    for _ in range(JOB_MAX_POLLS):
        if job["status"] not in ("queued", "running"):
            break
        time.sleep(JOB_POLL_SECONDS)
        job = client.job(job_id)
        total = int(job.get("total") or 0)
        done = min(int(job.get("done") or 0), total)
        if total > 0:
            # Items finish out of order in worker processes, so report counts only.
            progress = max(0.0, min(float(job.get("progress") or 0.0), 1.0))
            label = product_label(item_ids[0]) if total == 1 else f"{total} products"
            bar.progress(progress, text=f"Running agents for {label} · {done}/{total} done ...")

    if job["status"] in ("queued", "running"):
        bar.empty()
        st.sidebar.error(
            f"Pipeline job {job_id} is still running. Check the Jobs/API status before retrying."
        )
        return

    bar.progress(1.0 if job["status"] == "succeeded" else float(job.get("progress") or 0.0),
                 text="Completed" if job["status"] == "succeeded" else "Finished with errors")
    completed_ids = job.get("item_ids") or item_ids
    if completed_ids:
        store_results(list(client.latest_runs(completed_ids).values()))
    bar.empty()

    errors = job.get("errors") or []
    for error in errors:
        st.sidebar.error(str(error))
    if job["status"] != "succeeded" and not errors:
        st.sidebar.error(f"Pipeline job ended with status: {job['status']}")


def _pick_search_result() -> None:
    """Callback: add the picked search result to the product list and select it."""
    item = st.session_state.get(SEARCH_PICK_KEY)
    if item:
        extra = st.session_state.setdefault(EXTRA_ITEMS_KEY, [])
        if item not in extra:
            extra.append(item)
        st.session_state[ITEM_KEY] = item


def _render_search(total_items: int) -> None:
    query = st.text_input(
        "Search products",
        placeholder="e.g. FOODS_3_2 or milk",
        help=f"Search across all {total_items:,} available items.",
    )
    if not query:
        return
    page = api().items(search=query, limit=25)
    _remember(page["items"])
    ids = [r["item_id"] for r in page["items"]]
    if not ids:
        st.caption("No matching products.")
        return
    st.selectbox(
        f"{page['total']} match(es)",
        [None, *ids],
        key=SEARCH_PICK_KEY,
        format_func=lambda i: "Choose a product ..." if i is None else product_label(i),
        on_change=_pick_search_result,
    )


def _api_unavailable(exc: ApiError) -> None:
    with st.sidebar:
        st.error("Backend API unavailable", icon=":material/cloud_off:")
    st.error(f"**The StockPilot API is not reachable.** {exc.detail}")
    st.markdown("Start the API in another terminal, then reload this page:")
    st.code("uvicorn src.api.main:app --port 8000", language="bash")
    st.caption(
        "Or run both together with `scripts/dev.sh`. Set `STOCKPILOT_API_URL` if the "
        "API runs elsewhere."
    )
    st.stop()


def render_sidebar() -> None:
    """Compact controls with technical metadata available on demand."""
    start_warm_up()
    try:
        info = system_info()
        demo = demo_items()
    except ApiError as exc:
        _api_unavailable(exc)
        return

    items = demo + [i for i in st.session_state.get(EXTRA_ITEMS_KEY, []) if i not in demo]
    if not items:
        st.sidebar.warning("No products are available from the API.")
        return

    with st.sidebar:
        st.markdown('<div class="sp-nav-label">Controls</div>', unsafe_allow_html=True)
        if ITEM_KEY not in st.session_state or st.session_state[ITEM_KEY] not in items:
            st.session_state[ITEM_KEY] = items[0]

        st.selectbox("Product", items, key=ITEM_KEY, format_func=product_label)
        _render_search(info["items"])

        run_item_col, run_all_col = st.columns(2)
        if run_item_col.button(
            "Run item", help="Run all four agents for the selected product",
            type="primary", use_container_width=True,
        ):
            run_pipeline([st.session_state[ITEM_KEY]])
            st.rerun()

        if run_all_col.button(
            "Run all", help=f"Run the pipeline for all {len(demo)} demo products",
            use_container_width=True,
        ):
            run_pipeline(demo)
            st.rerun()

        st.divider()
        st.badge("Inventory inputs are simulated", color="orange", icon=":material/science:")

        with st.expander("System details", expanded=False):
            result_count = len(results())
            data_source = html.escape(str(info["data_source"]))
            history_start = html.escape(str(info["history_start"]))
            history_end = html.escape(str(info["history_end"]))
            forecast_origin = html.escape(str(info["forecast_origin"]))
            api_url = html.escape(str(api().base_url))
            llm_name = html.escape(str(info["llm"]))
            st.markdown(
                f"""<div class="sp-system-details">
<div class="sp-system-heading">DATA SOURCE</div>
<div class="sp-system-row"><strong>Source:</strong> <code>{data_source}</code></div>
<div class="sp-system-row"><strong>Items:</strong> {info["items"]:,} total · {len(demo)} demo</div>
<div class="sp-system-row"><strong>History:</strong> {history_start} – {history_end}</div>
<div class="sp-system-row"><strong>Forecast:</strong>
{forecast_origin} · {info["horizon_days"]} days</div>
<div class="sp-system-heading">BACKEND</div>
<div class="sp-system-row"><strong>API:</strong> <code>{api_url}</code></div>
<div class="sp-system-row"><strong>LLM:</strong> <code>{llm_name}</code></div>
<div class="sp-system-row"><strong>Results:</strong> {result_count} loaded</div>
<div class="sp-system-note">M5 product names are illustrative; item codes are anonymised.</div>
</div>""",
                unsafe_allow_html=True,
            )


def require_result() -> PipelineResult | None:
    """Return the selected result or render a hint when missing."""
    result = selected_result()
    if result is None:
        st.info(
            "No agent results for this item yet. Use **Run item** or **Run all** in the "
            "sidebar (or `POST /jobs` on the API)."
        )
        return None
    product = get_product(result.item_id)
    st.subheader(product.name)
    st.caption(
        f"{product.department} | sold per {product.unit} | item code "
        f"`{product.item_id}`" + (f" | {product.profile_note}" if product.profile_note else "")
    )
    return result
