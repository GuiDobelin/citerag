# Observability

## Logs

Set `CITERAG_LOG_FORMAT=json` to get one JSON object per line on stderr, ready for a log
collector (Loki, CloudWatch, Datadog, `docker logs | jq`). uvicorn's startup and access lines
use the same format. Every line has `timestamp` (UTC), `level`, `logger`, `message` and
`request_id`:

- **Request ids.** Each HTTP request gets an id, taken from an incoming `X-Request-ID` header
  when it is a plausible id (1–128 letters, digits, `.`, `_`, `:` or `-`) and generated
  otherwise. It is returned in the `X-Request-ID` response header and attached to every line
  logged while the request is handled, including streamed answers, so a user's report of a bad
  answer can be traced to its log lines.
- **One `query` event per question**, from `POST /query`, `POST /query/stream` and the CLI:

```json
{"timestamp": "2026-12-15T12:18:16.889+00:00", "level": "INFO", "logger": "citerag.pipeline",
 "message": "query ok", "request_id": "demo-1", "event": "query", "tenant": "default",
 "mode": "hybrid", "k": 5, "doc_filter": null, "reranked": false, "hits": 1,
 "retrieval_ms": 0.3, "total_ms": 1840.2, "outcome": "ok", "error": null,
 "model": "claude-opus-5-5", "citations": 1, "input_tokens": 2310, "output_tokens": 164,
 "cache_creation_input_tokens": 0, "cache_read_input_tokens": 0, "cost_usd": 0.01252}
```

`outcome` is `ok`, `error` (logged as a `WARNING`, with the exception type in `error`) or
`cancelled` when the client disconnected mid-stream; a streamed answer is logged once, when it
ends. `doc_filter` is the number of `doc_ids` the question was restricted to. Token and cost
fields are `null` when no model was called (the `extractive` generator, or no matching
passages). The question, the documents, the answer and API keys are never logged.

With the default `text` format the same lines read
`2026-12-15 12:18:16,889 INFO citerag.pipeline [demo-1] query ok`, without the fields.
`CITERAG_LOG_LEVEL=WARNING` keeps only failures.

If you configure logging yourself (`uvicorn --log-config`, gunicorn), set
`CITERAG_LOG_FORMAT=none` so citerag adds no handler of its own, and use
`citerag.logs.RequestIdFilter` and `citerag.logs.JSONFormatter` in yours to keep the request
ids. Unhandled exceptions (HTTP 500) are logged by the server outside the request, so their
traceback has no `request_id`.

## Metrics

Set `CITERAG_METRICS=true` to serve [Prometheus](https://prometheus.io/) metrics at
`GET /metrics`. The endpoint is off by default because it reveals traffic volume, and it does
not take API keys (it covers every tenant): set `CITERAG_METRICS_TOKEN` and scrape with that
token, or keep `/metrics` off the public network.

| Metric | Type | Labels |
|---|---|---|
| `citerag_http_requests_total` | counter | `method`, `route`, `status` |
| `citerag_http_request_duration_seconds` | histogram | `method`, `route` |
| `citerag_questions_total` | counter | `mode`, `outcome` (`ok`, `error`, `cancelled`) |
| `citerag_retrieval_duration_seconds` | histogram | `mode` |
| `citerag_generation_duration_seconds` | histogram | `model` (answered questions only) |
| `citerag_tokens_total` | counter | `model`, `kind` (`input`, `output`, `cache_creation`, `cache_read`) |
| `citerag_cost_usd_total` | counter | `model` (models with a known price) |
| `citerag_ingestion_jobs` | gauge | `status` (jobs retained in memory) |
| `citerag_ingestion_queue_depth` | gauge | (queued + running jobs) |

Labels stay bounded: `route` is the route template (`/jobs/{job_id}`, never the raw path, and
`<unmatched>` for unknown paths) and unusual HTTP methods are counted as `OTHER`. Tenant names
can identify customers, so they are only added as a `tenant` label to the question, token and
cost metrics with `CITERAG_METRICS_TENANT_LABEL=true`. Questions are counted from the same
data as the `query` log event, so the two always agree; the CLI is not counted. For a
streamed answer, the HTTP and generation durations run until the client has read the last
event. With a server-side fallback, the tokens and cost of every attempt are counted under the
model that gave the answer. Requests the client abandoned before a response started are
counted with status `499`.

Each process keeps its own metrics in memory, so with several replicas scrape every one (as
Prometheus does with service discovery) and aggregate with `sum by (...)`. Restarting a
process resets its counters, which `rate()` and `increase()` handle.

```yaml
# prometheus.yml
scrape_configs:
  - job_name: citerag
    authorization:
      credentials_file: /etc/prometheus/citerag-metrics-token  # CITERAG_METRICS_TOKEN
    static_configs:
      - targets: ["citerag:8000"]
```

Some queries for dashboards and alerts:

```promql
# p95 latency of answers over 5 minutes
histogram_quantile(0.95, sum by (le) (rate(citerag_http_request_duration_seconds_bucket{route="/query"}[5m])))

# Estimated spend per hour, by model
sum by (model) (increase(citerag_cost_usd_total[1h]))

# Share of questions that failed
sum(rate(citerag_questions_total{outcome="error"}[5m])) / sum(rate(citerag_questions_total[5m]))

# Ingestion backlog
citerag_ingestion_queue_depth
```
