# Troubleshooting

Short answers to the questions that come up most often when running citerag
for the first time. Use [Configuration](configuration.md) for the complete
setting list and [Authentication](api.md#authentication) for API-key details.

## Why is the first start or first question slow?

The default `CITERAG_EMBEDDER=fastembed` downloads the embedding model on the
first use. The download is a one-time cost; subsequent starts reuse the local
cache. Watch the startup logs and wait for the model download to finish. If you
need a fast offline smoke test, set `CITERAG_EMBEDDER=hash` (test only; it does
not provide useful semantic search).

## Why does the API return `401 Unauthorized`?

Authentication is enabled only when `CITERAG_API_KEYS` is non-empty. Its entries
use the `tenant:key` format, for example `default:my-secret`. Send the key as
`Authorization: Bearer my-secret` (or `X-API-Key: my-secret`), without the
tenant prefix; the key selects the tenant. A missing key, or a key copied with
surrounding whitespace, is rejected. The web UI calls the API too, so enter
the same key when it prompts you. If you intend to run without authentication,
leave `CITERAG_API_KEYS` empty and restart the service.

## Why can't citerag find an answer in documents I uploaded?

Check the ingestion job first: a failed upload or URL fetch never becomes
searchable. Then confirm the question is using the same tenant and that the
document is in the expected collection. If only some results are missing, look
at `CITERAG_TOP_K` and `CITERAG_RETRIEVAL_MODE` (`hybrid` is the default;
`vector` and `keyword` can behave differently). A reranker can also reorder
results, so try `CITERAG_RERANKER=none` while isolating the problem. Finally,
query with words that actually appear in the document and inspect the logs at
`CITERAG_LOG_LEVEL=DEBUG`.

## Why does Qdrant fail after I change the embedding model?

Existing vectors have the old model's dimension, while a new embedding model
expects a different one, so Qdrant rejects writes or searches. Re-ingest into a
new collection by setting `CITERAG_QDRANT_COLLECTION` to a fresh name (for
example `citerag_v2`), or delete the old collection before re-ingesting. The
same rule applies to the `memory` store: delete the data directory or point
`CITERAG_DATA_DIR` at a new location, because changing the model does not
re-embed already persisted documents.

## Why does an upload fail with `413` or `503`?

`413` means the file or downloaded URL exceeded `CITERAG_MAX_UPLOAD_MB`; raise
that limit or ingest a smaller file. `503` means the background queue reached
`CITERAG_MAX_PENDING_JOBS`; wait for jobs to finish or raise the limit (each
pending job holds its upload in memory). If a single tenant receives `429`,
it reached `CITERAG_MAX_PENDING_JOBS_PER_TENANT`; set it higher or serialize
that tenant's uploads.

## Why does URL ingestion fail or refuse my internal address?

Private and internal URLs are blocked by default. Set
`CITERAG_ALLOW_PRIVATE_URLS=true` only when you trust the target network, and
increase `CITERAG_URL_TIMEOUT` for slow remote pages. Check that the URL is
reachable from the container, not just your laptop, and use the same
`CITERAG_MAX_UPLOAD_MB` limit for the response size. A failed job is visible at
`/jobs` with its error detail.

## Why do answers use an extractive reply or fail with an Anthropic error?

`CITERAG_GENERATOR=claude` is the default and requires `ANTHROPIC_API_KEY`.
Set `CITERAG_GENERATOR=extractive` to run without an LLM (offline extractive
answers). For Claude, verify the key, `CITERAG_CLAUDE_MODEL`, and
`CITERAG_MAX_ANSWER_TOKENS`; an invalid model or exhausted quota leaves
retrieval working but the answer step failing. Use the extractive generator as a
quick connectivity check before debugging API credentials.

## Why is `/metrics` missing or returning `401`?

Prometheus metrics are opt-in: set `CITERAG_METRICS=true` and restart. If
`CITERAG_METRICS_TOKEN` is set, `/metrics` requires
`Authorization: Bearer <metrics-token>`; ordinary `CITERAG_API_KEYS` do not
grant metrics access. Remove `CITERAG_METRICS_TOKEN` to make `/metrics`
unauthenticated, or send the separate metrics token from your scraper.

## Why did my data disappear after a restart?

The default `CITERAG_STORE=memory` is file-backed only under
`CITERAG_DATA_DIR` (default `./data`). In Docker, mount that directory as a
persistent volume; an ephemeral container loses it. For Qdrant, confirm the
`CITERAG_QDRANT_URL` is reachable at startup and that the Qdrant service uses
a persistent volume. Also check that you restarted with the same tenant
settings, since collections and storage locations can be tenant-specific.

## How do I see what citerag is doing?

Set `CITERAG_LOG_LEVEL=DEBUG` for detailed request and retrieval logs, or
`CITERAG_LOG_FORMAT=json` for structured logs suitable for a collector. The
`/jobs` endpoint shows ingestion progress and errors, while `/metrics` exposes
Prometheus metrics when enabled. Keep `CITERAG_LOG_FORMAT=none` only when you
configure logging yourself; otherwise citerag's own diagnostics may disappear.
