"""Prometheus metrics: HTTP traffic, questions, tokens, cost and ingestion jobs.

Each `Metrics` has its own registry, so several apps (or tests) in one process never share
counters. Label values are bounded: routes are templates (`/jobs/{job_id}`), never raw paths,
unknown methods become `OTHER`, and tenants are only a label when explicitly enabled, since
they can name customers.
"""

import time
from collections.abc import Mapping

from prometheus_client import CONTENT_TYPE_LATEST as CONTENT_TYPE
from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram, generate_latest
from starlette.routing import Match
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from citerag.jobs import JobStatus
from citerag.pipeline import observe_queries

__all__ = ["CONTENT_TYPE", "Metrics", "MetricsMiddleware"]

METHODS = frozenset({"GET", "HEAD", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"})
UNMATCHED_ROUTE = "<unmatched>"
CLIENT_CLOSED = 499

# Answers from a large model take seconds to a minute or more, well past the default buckets.
SLOW_BUCKETS = (0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 20, 30, 60, 120, 300)
FAST_BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10)

# Token fields of the `query` event, by the `kind` label they are counted under.
TOKEN_KINDS = {
    "input": "input_tokens",
    "output": "output_tokens",
    "cache_creation": "cache_creation_input_tokens",
    "cache_read": "cache_read_input_tokens",
}


class Metrics:
    """The metrics of one API process, exposed in the Prometheus text format by `render`.

    `tenant_label` adds a `tenant` label to the per-question metrics.
    """

    def __init__(self, tenant_label: bool = False) -> None:
        self.tenant_label = tenant_label
        self.registry = CollectorRegistry(auto_describe=True)
        tenant = ("tenant",) if tenant_label else ()
        r = self.registry
        self.http_requests = Counter(
            "citerag_http_requests",
            "HTTP requests by method, route template and status code.",
            ("method", "route", "status"),
            registry=r,
        )
        self.http_duration = Histogram(
            "citerag_http_request_duration_seconds",
            "Time to handle an HTTP request, until the last byte of a streamed answer.",
            ("method", "route"),
            buckets=SLOW_BUCKETS,
            registry=r,
        )
        self.questions = Counter(
            "citerag_questions",
            "Questions answered, by retrieval mode and outcome (ok, error, cancelled).",
            ("mode", "outcome", *tenant),
            registry=r,
        )
        self.retrieval_duration = Histogram(
            "citerag_retrieval_duration_seconds",
            "Time to retrieve the passages for a question, reranking included.",
            ("mode",),
            buckets=FAST_BUCKETS,
            registry=r,
        )
        self.generation_duration = Histogram(
            "citerag_generation_duration_seconds",
            "Time from retrieval to the complete answer, for answered questions.",
            ("model",),
            buckets=SLOW_BUCKETS,
            registry=r,
        )
        self.tokens = Counter(
            "citerag_tokens",
            "Tokens used by the answer model, by kind (input, output, cache_creation, cache_read).",
            ("model", "kind", *tenant),
            registry=r,
        )
        self.cost = Counter(
            "citerag_cost_usd",
            "Estimated cost of the answer model in USD, for models with a known price.",
            ("model", *tenant),
            registry=r,
        )
        self.jobs = Gauge(
            "citerag_ingestion_jobs",
            "Ingestion jobs retained in memory, by status.",
            ("status",),
            registry=r,
        )
        self.queue_depth = Gauge(
            "citerag_ingestion_queue_depth",
            "Ingestion jobs queued or running.",
            registry=r,
        )

    def observe_request(self, method: str, route: str, status: int, seconds: float) -> None:
        method = method if method in METHODS else "OTHER"
        self.http_requests.labels(method, route, str(status)).inc()
        self.http_duration.labels(method, route).observe(seconds)

    def observe_query(self, event: Mapping) -> None:
        """Count one question from the fields of its `query` log event."""
        tenant = (event["tenant"],) if self.tenant_label else ()
        mode = event["mode"]
        self.questions.labels(mode, event["outcome"], *tenant).inc()
        retrieval_ms = event.get("retrieval_ms")
        if retrieval_ms is not None:
            self.retrieval_duration.labels(mode).observe(retrieval_ms / 1000)
        model = event.get("model") or "none"
        if event["outcome"] == "ok" and retrieval_ms is not None:
            generation_ms = max(event["total_ms"] - retrieval_ms, 0.0)
            self.generation_duration.labels(model).observe(generation_ms / 1000)
        for kind, field in TOKEN_KINDS.items():
            tokens = event.get(field)
            if tokens:
                self.tokens.labels(model, kind, *tenant).inc(tokens)
        cost = event.get("cost_usd")
        if cost:
            self.cost.labels(model, *tenant).inc(cost)

    def set_jobs(self, counts: Mapping[JobStatus, int]) -> None:
        for status, count in counts.items():
            self.jobs.labels(status).set(count)
        self.queue_depth.set(counts.get("queued", 0) + counts.get("running", 0))

    def render(self) -> bytes:
        return generate_latest(self.registry)


def route_template(scope: Scope, request_scope: Scope | None = None) -> str:
    """The path template of the route that handled the request, or `UNMATCHED_ROUTE`.

    `request_scope` is a copy of the scope taken before routing, to match against on Starlette
    versions that don't record `scope["route"]` (routing rewrites the path inside mounts)."""
    route = scope.get("route")
    if route is None:
        router = scope.get("router")
        for candidate in getattr(router, "routes", ()):
            match, _ = candidate.matches(request_scope or scope)
            if match is not Match.NONE:
                route = candidate
                break
    path = getattr(route, "path", None)
    return path or UNMATCHED_ROUTE


class MetricsMiddleware:
    """Records every HTTP request in `metrics`, and every question asked while handling it.

    A request whose response never started is counted as 500 if it raised, and as
    `CLIENT_CLOSED` (499, nginx's code) if it was cancelled because the client went away."""

    def __init__(self, app: ASGIApp, metrics: Metrics) -> None:
        self.app = app
        self.metrics = metrics

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        started = time.perf_counter()
        request_scope = dict(scope)
        status: int | None = None

        async def send_with_status(message: Message) -> None:
            nonlocal status
            if message["type"] == "http.response.start":
                status = message["status"]
            await send(message)

        try:
            with observe_queries(self.metrics.observe_query):
                await self.app(scope, receive, send_with_status)
        except Exception:
            if status is None:
                status = 500
            raise
        finally:
            self.metrics.observe_request(
                scope["method"],
                route_template(scope, request_scope),
                CLIENT_CLOSED if status is None else status,
                time.perf_counter() - started,
            )
