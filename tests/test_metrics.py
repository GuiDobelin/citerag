import asyncio

import pytest
from conftest import LISBON, HeldExecutor
from fastapi.testclient import TestClient
from prometheus_client.parser import text_string_to_metric_families
from pydantic import SecretStr
from starlette.routing import Mount, Route, Router
from test_api_stream import parse_sse
from test_usage import _generator, _response, _usage

from citerag.api import create_app, get_job_manager, get_keyring, get_rag, get_settings
from citerag.auth import KeyRing
from citerag.config import Settings
from citerag.jobs import JobManager
from citerag.llm import GenerationError
from citerag.metrics import UNMATCHED_ROUTE, Metrics, MetricsMiddleware, route_template
from citerag.models import Answer
from citerag.pipeline import observe_queries

TOKEN = "metrics-token-0123456789"
API_KEY = "sk-citerag-acme-key-0123456789"


def samples(text: str) -> dict[tuple[str, frozenset], float]:
    """The samples of an exposition, keyed by name and labels. Parsing it is the test that
    the output is valid."""
    return {
        (s.name, frozenset(s.labels.items())): s.value
        for family in text_string_to_metric_families(text)
        for s in family.samples
    }


def value(text: str, name: str, **labels: str) -> float | None:
    return samples(text).get((name, frozenset(labels.items())))


def names(text: str) -> set[str]:
    return {name for name, _ in samples(text)}


def make_client(rag, job_manager, metrics=None, settings: Settings | None = None) -> TestClient:
    app = create_app(ui=False, metrics=metrics or Metrics())
    app.dependency_overrides[get_rag] = lambda: rag
    app.dependency_overrides[get_job_manager] = lambda: job_manager
    app.dependency_overrides[get_keyring] = lambda: KeyRing()
    if settings is not None:
        app.dependency_overrides[get_settings] = lambda: settings
    return TestClient(app)


@pytest.fixture
def metrics_client(rag, job_manager):
    rag.ingest("lisbon.txt", LISBON.encode())
    return make_client(rag, job_manager)


def scrape(client) -> str:
    r = client.get("/metrics")
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/plain; version=")
    return r.text


# Enabling


def test_metrics_are_off_by_default(client):
    assert client.get("/metrics").status_code == 404


def test_citerag_metrics_enables_the_endpoint(monkeypatch, rag, job_manager):
    monkeypatch.setenv("CITERAG_METRICS", "true")
    get_settings.cache_clear()
    try:
        app = create_app(ui=False)
    finally:
        get_settings.cache_clear()
    app.dependency_overrides[get_job_manager] = lambda: job_manager
    assert TestClient(app).get("/metrics").status_code == 200
    assert "/metrics" not in TestClient(app).get("/openapi.json").json()["paths"]


def test_metrics_token_is_required_when_set(rag, job_manager):
    settings = Settings(metrics_token=SecretStr(TOKEN))
    client = make_client(rag, job_manager, settings=settings)
    assert client.get("/metrics").status_code == 401
    r = client.get("/metrics", headers={"Authorization": "Bearer wrong"})
    assert r.status_code == 401
    assert r.headers["www-authenticate"] == "Bearer"
    assert client.get("/metrics", headers={"Authorization": f"Bearer {TOKEN}"}).status_code == 200


def test_api_keys_do_not_grant_access_to_metrics(rag, job_manager):
    settings = Settings(metrics_token=SecretStr(TOKEN))
    client = make_client(rag, job_manager, settings=settings)
    client.app.dependency_overrides[get_keyring] = lambda: KeyRing.parse(f"acme:{API_KEY}")
    r = client.get("/metrics", headers={"Authorization": f"Bearer {API_KEY}"})
    assert r.status_code == 401


def test_startup_warns_when_metrics_are_open_and_the_api_is_not(rag, job_manager, caplog):
    client = make_client(rag, job_manager, settings=Settings(log_format="none"))
    client.app.dependency_overrides[get_keyring] = lambda: KeyRing.parse(f"acme:{API_KEY}")
    with client:
        pass
    assert "CITERAG_METRICS_TOKEN" in caplog.text


# HTTP


def test_requests_are_counted_by_route_template(metrics_client):
    metrics_client.get("/jobs/abc123")
    metrics_client.get("/jobs/def456")
    metrics_client.get("/health")
    text = scrape(metrics_client)
    labels = {"method": "GET", "route": "/jobs/{job_id}", "status": "404"}
    assert value(text, "citerag_http_requests_total", **labels) == 2
    assert value(text, "citerag_http_requests_total", method="GET", route="/health", status="200")
    count = "citerag_http_request_duration_seconds_count"
    assert value(text, count, method="GET", route="/jobs/{job_id}") == 2
    # No raw path ends up in a label.
    assert "abc123" not in text


def test_unknown_paths_and_methods_have_bounded_labels(metrics_client):
    metrics_client.get("/no/such/path/1")
    metrics_client.get("/no/such/path/2")
    metrics_client.request("BREW", "/health")
    text = scrape(metrics_client)
    unmatched = {"method": "GET", "route": UNMATCHED_ROUTE, "status": "404"}
    assert value(text, "citerag_http_requests_total", **unmatched) == 2
    other = {"method": "OTHER", "route": "/health", "status": "405"}
    assert value(text, "citerag_http_requests_total", **other) == 1
    assert "path/1" not in text and "BREW" not in text


def test_unhandled_errors_are_counted_as_500(rag, job_manager):
    def broken():
        raise RuntimeError("boom")

    client = make_client(rag, job_manager)
    client.app.dependency_overrides[get_rag] = broken
    r = TestClient(client.app, raise_server_exceptions=False).get("/documents")
    assert r.status_code == 500
    labels = {"method": "GET", "route": "/documents", "status": "500"}
    assert value(scrape(client), "citerag_http_requests_total", **labels) == 1


# Questions


def test_questions_are_counted_with_latencies(metrics_client):
    assert metrics_client.post("/query", json={"question": "Lisbon?"}).status_code == 200
    r = metrics_client.post("/query", json={"question": "Lisbon?", "mode": "keyword"})
    assert r.status_code == 200
    text = scrape(metrics_client)
    assert value(text, "citerag_questions_total", mode="hybrid", outcome="ok") == 1
    assert value(text, "citerag_questions_total", mode="keyword", outcome="ok") == 1
    assert value(text, "citerag_retrieval_duration_seconds_count", mode="hybrid") == 1
    assert value(text, "citerag_generation_duration_seconds_count", model="extractive") == 2
    # The extractive generator calls no model: no tokens, no cost.
    assert "citerag_tokens_total" not in names(text)
    assert "citerag_cost_usd_total" not in names(text)


def test_tokens_and_cost_are_counted_for_both_query_endpoints(metrics_client, rag):
    rag.generator = _generator(_response(_usage(1000, 200, cache_read_input_tokens=50)))
    metrics_client.post("/query", json={"question": "Lisbon?"})
    r = metrics_client.post("/query/stream", json={"question": "Lisbon?"})
    assert [event for event, _ in parse_sse(r.text)][-1] == "done"
    text = scrape(metrics_client)
    model = "claude-opus-5-5"
    assert value(text, "citerag_tokens_total", model=model, kind="input") == 2000
    assert value(text, "citerag_tokens_total", model=model, kind="output") == 400
    assert value(text, "citerag_tokens_total", model=model, kind="cache_read") == 100
    assert (model, "cache_creation") not in {
        (dict(labels).get("model"), dict(labels).get("kind"))
        for name, labels in samples(text)
        if name == "citerag_tokens_total"
    }
    cost = value(text, "citerag_cost_usd_total", model=model)
    assert cost == pytest.approx(2 * (1000 * 4 + 200 * 20 + 50 * 0.2) / 1e6)
    assert value(text, "citerag_questions_total", mode="hybrid", outcome="ok") == 2


def test_failed_questions_are_counted(metrics_client, rag):
    class Failing:
        name = "claude-opus-5-5"

        def generate(self, question, hits):
            raise GenerationError("The model API is down.")

    rag.generator = Failing()
    assert metrics_client.post("/query", json={"question": "Lisbon?"}).status_code == 502
    text = scrape(metrics_client)
    assert value(text, "citerag_questions_total", mode="hybrid", outcome="error") == 1
    # Only answered questions have a generation time.
    assert "citerag_generation_duration_seconds_count" not in names(text)
    labels = {"method": "POST", "route": "/query", "status": "502"}
    assert value(text, "citerag_http_requests_total", **labels) == 1


def test_tenants_are_not_a_label_by_default(metrics_client, rag):
    rag.tenant = "acme"
    metrics_client.post("/query", json={"question": "Lisbon?"})
    text = scrape(metrics_client)
    assert "acme" not in text
    assert value(text, "citerag_questions_total", mode="hybrid", outcome="ok") == 1


def test_tenant_label_can_be_enabled(rag, job_manager):
    rag.ingest("lisbon.txt", LISBON.encode())
    rag.tenant = "acme"
    rag.generator = _generator(_response(_usage(1000, 200)))
    client = make_client(rag, job_manager, metrics=Metrics(tenant_label=True))
    client.post("/query", json={"question": "Lisbon?"})
    text = scrape(client)
    assert value(text, "citerag_questions_total", mode="hybrid", outcome="ok", tenant="acme") == 1
    labels = {"model": "claude-opus-5-5", "kind": "input", "tenant": "acme"}
    assert value(text, "citerag_tokens_total", **labels) == 1000
    assert value(text, "citerag_cost_usd_total", model="claude-opus-5-5", tenant="acme")


def test_questions_outside_a_request_are_not_counted(rag):
    metrics = Metrics()
    rag.ingest("lisbon.txt", LISBON.encode())
    rag.ask("Lisbon?")  # e.g. the CLI
    assert "citerag_questions_total" not in names(metrics.render().decode())


def test_a_failing_observer_never_breaks_a_question(rag, caplog):
    def broken(event):
        raise ValueError("bad metric")

    rag.ingest("lisbon.txt", LISBON.encode())
    with observe_queries(broken):
        answer = rag.ask("Lisbon?")
        events = list(rag.ask_stream("Lisbon?"))
    assert isinstance(answer, Answer)
    assert events[-1].answer.answer
    assert caplog.text.count("Query observer failed") == 2


def test_observe_query_from_a_query_event():
    metrics = Metrics()
    event = {
        "tenant": "default",
        "mode": "vector",
        "outcome": "ok",
        "retrieval_ms": 40.0,
        "total_ms": 2040.0,
        "model": "claude-opus-5-5",
        "input_tokens": 10,
        "output_tokens": 0,
        "cache_creation_input_tokens": None,
        "cache_read_input_tokens": None,
        "cost_usd": None,
    }
    metrics.observe_query(event)
    text = metrics.render().decode()
    sum_name = "citerag_generation_duration_seconds_sum"
    assert value(text, sum_name, model="claude-opus-5-5") == pytest.approx(2.0)
    assert value(text, "citerag_retrieval_duration_seconds_sum", mode="vector") == 0.04
    assert value(text, "citerag_tokens_total", model="claude-opus-5-5", kind="input") == 10
    assert "citerag_cost_usd_total" not in names(text)


def test_question_failing_before_retrieval_has_no_latency_samples():
    metrics = Metrics()
    metrics.observe_query(
        {"tenant": "default", "mode": "hybrid", "outcome": "error", "retrieval_ms": None,
         "total_ms": 1.0, "model": None}
    )  # fmt: skip
    text = metrics.render().decode()
    assert value(text, "citerag_questions_total", mode="hybrid", outcome="error") == 1
    assert "citerag_retrieval_duration_seconds_count" not in names(text)


# Ingestion jobs


def test_job_gauges_follow_the_queue(rag):
    executor = HeldExecutor()
    manager = JobManager(executor=executor)
    client = make_client(rag, manager)
    for _ in range(2):
        r = client.post("/documents?wait=false", files={"file": ("l.txt", LISBON.encode())})
        assert r.status_code == 202
    text = scrape(client)
    assert value(text, "citerag_ingestion_queue_depth") == 2
    assert value(text, "citerag_ingestion_jobs", status="queued") == 2
    assert value(text, "citerag_ingestion_jobs", status="failed") == 0

    executor.run_all()
    text = scrape(client)
    assert value(text, "citerag_ingestion_queue_depth") == 0
    assert value(text, "citerag_ingestion_jobs", status="succeeded") == 2


def test_job_counts_include_every_status():
    manager = JobManager(executor=HeldExecutor())
    assert manager.counts() == {"queued": 0, "running": 0, "succeeded": 0, "failed": 0}


# Review follow-ups


def test_a_cancelled_request_is_counted_as_client_closed():
    async def cancelled(scope, receive, send):
        raise asyncio.CancelledError

    metrics = Metrics()
    middleware = MetricsMiddleware(cancelled, metrics)
    scope = {"type": "http", "method": "POST", "path": "/query", "headers": []}
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(middleware(scope, None, None))
    text = metrics.render().decode()
    labels = {"method": "POST", "route": UNMATCHED_ROUTE, "status": "499"}
    assert value(text, "citerag_http_requests_total", **labels) == 1


def test_route_fallback_matches_the_path_before_routing_rewrote_it():
    router = Router([Mount("/ui", app=Router([])), Route("/health", lambda r: None)])
    before = {"type": "http", "method": "GET", "path": "/ui/app.js", "root_path": ""}
    # What a mount leaves in the scope on Starlette versions without `scope["route"]`.
    after = {**before, "router": router, "path": "/app.js", "root_path": "/ui"}
    assert route_template(after, before) == "/ui"
    health = {"type": "http", "method": "GET", "path": "/health", "root_path": ""}
    assert route_template({**health, "router": router}, health) == "/health"


def test_explicit_arguments_do_not_read_the_settings(monkeypatch):
    monkeypatch.setenv("CITERAG_MODEL_PRICES", "{not json")
    get_settings.cache_clear()
    try:
        app = create_app(ui=False, metrics=Metrics())
    finally:
        get_settings.cache_clear()
    assert any(getattr(r, "path", None) == "/metrics" for r in app.routes)
