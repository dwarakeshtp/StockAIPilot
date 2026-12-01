"""Dashboard tests: chart builders (pure functions) and a headless page smoke test."""

from __future__ import annotations

from pathlib import Path

import plotly.graph_objects as go
import pytest

from dashboard.components.charts import (
    anomaly_figure,
    backtest_figure,
    components_figure,
    confidence_gauge,
    forecast_figure,
    inventory_projection_figure,
    metrics_comparison_figure,
    trace_timeline_figure,
)
from src.data.cleaning import clean_item_sales
from src.orchestration.runner import PipelineRunner

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def pipeline_output(synthetic_dataset, tmp_path_factory):
    from src.config.settings import load_settings
    from src.data.repository import InMemoryRepository

    base = load_settings(load_env=False)
    tmp = tmp_path_factory.mktemp("dash")
    settings = base.model_copy(update={
        "forecast": base.forecast.model_copy(update={"backtest_folds": 2,
                                                     "arima_order_grid": [(1, 0, 1)]}),
        "llm": base.llm.model_copy(update={"provider": "none"}),
        "data": base.data.model_copy(update={"simulated_dir": tmp / "sim"}),
        "outputs": base.outputs.model_copy(update={"root": tmp / "out"}),
    })
    repo = InMemoryRepository(settings, dataset=synthetic_dataset)
    item = repo.item_ids[0]
    result = PipelineRunner(settings, repository=repo).run_item(item)
    history, _ = clean_item_sales(repo.item_sales(item))
    return result, history


def test_chart_builders_return_figures(pipeline_output) -> None:
    result, history = pipeline_output
    figures = [
        forecast_figure(history, result, show_models=("arima", "prophet", "ensemble")),
        backtest_figure(result),
        anomaly_figure(history, result),
        confidence_gauge(result.risk.confidence_score),
        components_figure(result.risk.confidence_components),
        inventory_projection_figure(result),
        trace_timeline_figure(result.trace),
    ]
    for fig in figures:
        assert isinstance(fig, go.Figure)
        assert len(fig.data) >= 1


def test_forecast_figure_contains_selected_model(pipeline_output) -> None:
    result, history = pipeline_output
    names = [t.name for t in forecast_figure(history, result).data]
    from dashboard.components.formatting import model_label

    assert f"Forecast ({model_label(result.forecast.model_used)})" in names
    assert "80% interval" in names


def test_metrics_comparison_figure() -> None:
    import pandas as pd

    frame = pd.DataFrame({"item_id": ["A", "A", "B", "B"], "model": ["arima", "prophet"] * 2,
                          "wape": [0.1, 0.2, 0.3, 0.4]})
    fig = metrics_comparison_figure(frame, "wape")
    assert len(fig.data) == 2


@pytest.fixture()
def api_backed_dashboard(services):
    """Point the dashboard's API client at an in-process API with one stored run."""
    from fastapi.testclient import TestClient

    from dashboard.components.api_client import set_client
    from src.api.main import create_app

    with TestClient(create_app(services=services)) as client:
        job = client.post("/jobs", json={"item_ids": [services.repository.item_ids[0]]}).json()
        services.jobs.wait(job["job_id"], timeout=300)
        set_client(client)
        yield client
    set_client(None)


def test_dashboard_pages_render_without_exceptions(api_backed_dashboard) -> None:
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(ROOT / "dashboard" / "app.py"), default_timeout=180).run()
    assert not at.exception, [e.value for e in at.exception]
    for page in ("views/analysis.py", "views/critic.py", "views/trace.py", "views/metrics.py",
                 "views/orchestrate.py", "views/settings.py"):
        at.switch_page(page).run()
        assert not at.exception, f"{page}: {[e.value for e in at.exception]}"


def test_dashboard_run_item_submits_a_job(api_backed_dashboard, services) -> None:
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(ROOT / "dashboard" / "app.py"), default_timeout=180).run()
    item = services.repository.item_ids[1]
    assert item not in services.pipeline.latest()
    at.sidebar.selectbox[0].set_value(item).run()
    next(b for b in at.sidebar.button if b.label == "Run item").click().run()
    assert not at.exception, [e.value for e in at.exception]
    assert item in services.pipeline.latest()
    assert any("Recommended Actions" in m.value for m in at.markdown)


def test_dashboard_shows_banner_when_api_is_down() -> None:
    import httpx
    from streamlit.testing.v1 import AppTest

    from dashboard.components.api_client import set_client

    set_client(httpx.Client(base_url="http://127.0.0.1:9", timeout=1))
    try:
        at = AppTest.from_file(str(ROOT / "dashboard" / "app.py"), default_timeout=60).run()
        assert not at.exception
        assert any("not reachable" in e.value for e in at.error)
    finally:
        set_client(None)


def test_review_page_inbox_copilot_and_decision_lock(api_backed_dashboard, services) -> None:
    from streamlit.testing.v1 import AppTest

    item = services.repository.item_ids[0]
    run = services.pipeline.latest()[item]
    at = AppTest.from_file(str(ROOT / "dashboard" / "app.py"), default_timeout=180).run()
    at.switch_page("views/critic.py").run()
    assert not at.exception, [e.value for e in at.exception]
    assert any("Approval inbox" in m.value for m in at.markdown)
    assert any(f"{1} pending" in m.value for m in at.markdown)

    next(b for b in at.button if b.label == "Why this recommendation?").click().run()
    assert not at.exception, [e.value for e in at.exception]
    assert any(run.critic.recommendation.headline in m.value for m in at.markdown)

    services.decisions.record(run.run_id, "APPROVED")
    at.switch_page("views/critic.py").run()
    assert any("already **APPROVED**" in i.value for i in at.info)
    assert any("Nothing is waiting" in s.value for s in at.success)


# Words a business reader should not have to decode in the plain-language steps.
_JARGON = ("ARIMA order", "AIC", "z =", "z-value", "std", "RMSE", "WAPE", "MAPE", "backtest",
           "multiplier", "interval width", "EOQ", "fold")


def test_plain_language_explanations(pipeline_output) -> None:
    from dashboard.components.explain import forecast_story, inventory_story, risk_story

    result, _ = pipeline_output
    stories = [forecast_story(result.forecast),
               risk_story(result.risk, result.data_quality),
               inventory_story(result.inventory)]
    for summary, steps in stories:
        assert summary and len(steps) >= 3
        text = " ".join([summary, *(f"{label} {detail}" for label, detail in steps)])
        assert not [word for word in _JARGON if word in text], text
    # The numbers come from the agents' own results.
    assert f"{result.risk.confidence_score:.0f}/100" in stories[1][0]
    assert f"{result.inventory.safety_stock:,.0f} units" in " ".join(d for _, d in stories[2][1])
