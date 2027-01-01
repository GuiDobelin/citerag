# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.9.2] - 2027-01-01

### Added

- Documentation site built with MkDocs and Material for MkDocs (`mkdocs.yml`, pages in
  `docs/`): getting started, configuration, HTTP API, Python client, web UI, architecture,
  observability, evaluation and benchmark. `pip install -e ".[docs]"` and `mkdocs serve` to
  preview it; the `dev` extra includes it. A test builds it with `--strict`, so broken links
  and anchors fail CI (#118).
- Tests that fail when a setting has no row in the configuration table of the README or the
  docs, or when either documents a variable citerag doesn't read (#118).
- Troubleshooting page in the docs: slow first start, `401`, missing answers, changing the
  embedding model, `413`/`429`/`503` on upload, URL ingestion, Claude errors, `/metrics`,
  persistence and debug logs (#122).
- Deployment configs and guides for Render (`deploy/render.yaml` Blueprint) and Fly.io
  (`deploy/fly.toml`): one instance with a persistent disk at `/data`, `/health` check,
  secrets kept out of the files; a test checks both configs only use real settings (#120).
- A `Docs` workflow builds the site with `--strict` on pull requests that touch it and, on
  every push to `main`, publishes it to <https://guidobelin.github.io/citerag/>. Until GitHub
  Pages is enabled for the repository the deploy step is skipped with a warning.
  `Documentation` URL in the package metadata and a docs badge in the README (#119).
- Helm chart in `charts/citerag` and a "Kubernetes (Helm)" docs page: Deployment with
  startup/liveness/readiness probes on `/health`, non-root pod with all capabilities dropped,
  Service, optional Ingress, PersistentVolumeClaim for the `memory` store (kept on uninstall,
  `Recreate` strategy), chart-made Secret or `existingSecret` for `ANTHROPIC_API_KEY` and
  `CITERAG_API_KEYS`, `extraEnv` for any setting, external Qdrant for several replicas.
  Rendering fails with a clear message for more than one replica on the `memory` store, a
  Qdrant store without a URL, or `extraEnv` overriding a variable the chart manages. CI runs
  `helm lint` and `helm template` tests (#121).

### Fixed

- `CITERAG_MAX_ANSWER_TOKENS` (default 16000, the `max_tokens` of each answer) was missing
  from the configuration table (#118).
- The in-memory store returned chunks with equal scores in a platform-dependent order, because
  NumPy's unstable sort differs per CPU; the same query could get a different top-k on macOS
  and Linux. Ties (also scores equal up to float32 noise) now rank by insertion order,
  including at the k-th place, and NaN scores rank last; the reranker rounds its scores the
  same way. The offline benchmark's hybrid row changes accordingly (recall@3 0.744 → 0.718)
  and now matches on every platform (#116, reported by @AnkitPorwal04).

## [0.9.1] - 2026-12-25

### Added

- `citerag ask --usage` shows input/output token counts and the estimated cost for streamed
  and non-streamed answers; no extra output when the flag is absent or no model was called (#92,
  thanks @AnkitPorwal04).
- Python client: `citerag.client.Client` covers health, upload (path, bytes or file object),
  URL ingestion, documents, queries and background jobs (`wait_for_job`), returns the
  server's pydantic models and raises typed errors (`AuthenticationError`, `NotFoundError`,
  `RateLimitError`, `ServiceUnavailableError`, `APIConnectionError`) carrying the server's
  `detail`, request id and `Retry-After`. Base URLs with a path prefix are supported (#101).
- Streaming in the Python client: `Client.query_stream` yields `TextDelta`, `CitationEvent`
  and `Done`, raises `StreamError` for a mid-stream `error` event and closes the request when
  the stream is closed early. `AsyncClient` offers every method for asyncio and trio
  (`async with`, `async for`). Both share a small SSE parser (`citerag.sse`) that handles
  multi-line data, comments, CR/LF/CRLF and events split across chunks (#102).
- The web UI shows token usage and the estimated cost under each completed answer (#93,
  thanks @xbxfk-twh).
- Reproducible retrieval benchmark: a self-written corpus with 39 labelled questions in
  `benchmarks/` and `scripts/benchmark.py`, which scores vector, keyword and hybrid retrieval
  (optionally reranked) on a fresh in-memory index and prints a Markdown table. The offline
  results are in the README and kept current by a test (#54).
- The package ships a `py.typed` marker, so type checkers use citerag's annotations (#104,
  thanks @AnkitPorwal04).

### Fixed

- The web UI's usage line no longer breaks a completed answer when the usage is partial or
  malformed, and costs below $0.0001 show as `<$0.0001` instead of `~$0.0000` (#105, thanks
  @AnkitPorwal04).

## [0.9.0] - 2026-12-18

### Added

- Every answer from Claude now reports its token usage and an estimated cost in USD
  (`usage` in `POST /query` and in the `done` event of `POST /query/stream`), priced from a
  built-in table of Claude models. `CITERAG_MODEL_PRICES` adds or overrides prices; unknown
  models get `cost_usd: null`. With a server-side fallback, every attempt is counted at its
  own model's price (#89).
- Structured logging: `CITERAG_LOG_FORMAT=json` writes one JSON object per line (uvicorn's
  lines included), `none` leaves handlers to your own logging configuration, and
  `CITERAG_LOG_LEVEL` sets the level. Every HTTP request gets an id, from
  a valid incoming `X-Request-ID` or a new one, returned in the `X-Request-ID` header and
  attached to every line logged while handling it. Each question logs one `query` event with
  tenant, retrieval mode, `k`, hits, latencies, outcome, model, tokens and cost, but never the
  question, documents, answer or keys; streamed answers log when they end, also when the
  client disconnects (#90).
- Prometheus metrics at `GET /metrics` with `CITERAG_METRICS=true`: HTTP requests and latency
  by route template, questions by mode and outcome, retrieval and generation latency, tokens
  by kind, estimated cost in USD, and ingestion jobs by status with the queue depth. Tenant
  names are a label only with `CITERAG_METRICS_TENANT_LABEL=true`, and
  `CITERAG_METRICS_TOKEN` protects the endpoint with a bearer token. New dependency:
  `prometheus-client` (#91).

### Fixed

- Hybrid and keyword search over a shared Qdrant collection now see documents ingested or
  deleted by other processes (API replicas, `citerag ingest` while the API runs). Every write
  stores a new generation token in the collection metadata, and a process rebuilds its BM25
  index when the token changes. Qdrant servers older than 1.16 keep working as before, with a
  warning on the first write (#77).

### Changed

- The `qdrant` extra now requires `qdrant-client>=1.16`, and `docker-compose.yml` runs Qdrant
  v1.16.3 (was v1.15.4), the first versions with collection metadata.
- A streamed answer whose client disconnects now closes the model stream at once instead of
  when the generator is garbage-collected.

## [0.8.0] - 2026-12-11

### Added

- A minimal web UI at `/ui` (`/` redirects there): ask a question and watch the answer stream
  in, with `[n]` markers linked to the cited passages. Plain HTML, CSS and JavaScript shipped
  in the package, with no build step and a strict Content-Security-Policy. The page itself is
  public; its API calls use the key typed into it. `CITERAG_UI=false` turns it off (#78).
- A documents panel in the web UI: list the tenant's documents and delete them, and add files
  (picker or drag and drop, several at once) and URLs as background jobs, with each one's
  progress and the API's error message (#79).
- A Copy button under each finished answer that copies it with its numbered sources (#81).
- Ask about selected documents in the web UI: tick documents in the panel to restrict the
  next questions to them, and choose the retrieval mode and number of passages per question.
  Each question shows the options it was asked with (#80).
- `CITERAG_MAX_PENDING_JOBS_PER_TENANT`: an optional cap on one tenant's queued plus running
  ingestion jobs, so a burst from one tenant can't fill the shared queue. A tenant at its cap
  gets `429 Too Many Requests` with `Retry-After`; the global cap still answers `503` (#75).

## [0.7.0] - 2026-12-04

### Added

- API key authentication. When `CITERAG_API_KEYS` is set, every endpoint except `/health` and
  the OpenAPI docs requires a key, sent as `Authorization: Bearer <key>` or `X-API-Key`; a
  missing or wrong key gets `401`. Entries are `tenant:key` or `tenant:sha256:<hex>`, so the
  secret itself can stay out of the configuration, and a tenant may have several keys for
  rotation (#61, #66).
- `citerag keygen [TENANT]` makes a strong random key and prints the hashed entry for
  `CITERAG_API_KEYS` (#65, #67, thanks @Iamgs05).
- Per-tenant collections: each tenant gets its own index (`CITERAG_DATA_DIR/tenants/<tenant>`
  or the Qdrant collection `<collection>__<tenant>`), created on first use, while the embedding
  model, reranker and Claude client are loaded once and shared (#62, #68).
- Tenant-scoped ingestion jobs: jobs ingest into the caller's index, `GET /jobs` lists only
  the caller's jobs, and another tenant's job id returns `404` (#63, #70).
- Global `--tenant` CLI option and `CITERAG_TENANT` environment variable for `ingest`, `ask`,
  `list`, `delete`, `eval` and `keygen` (#64, #71).

### Changed

- The `default` tenant keeps `CITERAG_DATA_DIR` and `CITERAG_QDRANT_COLLECTION` unchanged, so
  existing indexes need no migration. Without `CITERAG_API_KEYS` the API stays open and uses
  the `default` tenant, as before.
- The FastAPI dependency `get_rag` now resolves the RAG of the caller's tenant through a
  lock-protected registry instead of an `lru_cache`, which also removes a race when the first
  requests arrive at the same time (#68).

## [0.6.0] - 2026-11-30

### Added

- Retrieval evaluation harness. `citerag.evaluation` loads a JSONL dataset of labelled questions
  (relevance by `source`, with optional `page` and `contains`), and computes recall@k, MRR@k
  and hit rate per question and on average with `evaluate()` (#52, #56).
- `ndcg_at_k` metric (binary relevance) in the evaluation report (#55, #57).
- `citerag eval DATASET` command: scores retrieval with `--mode vector|keyword|hybrid|all`,
  `--k` (defaults to `CITERAG_TOP_K`), `--details` per question and `--json` output, warns about
  sources that are not indexed, and notes when a reranker is active (#53, #58, #59).
- "Evaluation" section in the README: dataset format, metrics, exit codes and sample output (#59).

## [0.5.0] - 2026-11-23

### Added

- Background ingestion jobs. `citerag.jobs.JobManager` runs ingestion on a bounded thread pool,
  keeps job snapshots for a configurable time and fails queued jobs cleanly on shutdown (#40, #45).
- Asynchronous uploads: `POST /documents?wait=false` returns `202 Accepted` with a `Location`
  header pointing to `GET /jobs/{id}`, which reports `queued`, `running`, `succeeded` or
  `failed` with the result or error (#41, #47).
- Asynchronous URL ingestion with `"wait": false` in the body (or `?wait=false`) on
  `POST /documents/url`. Errors that need no network, such as a private IP literal, are still
  rejected synchronously (#42, #48).
- `GET /jobs` endpoint listing the known jobs (#43, #46).
- `CITERAG_JOB_WORKERS`, `CITERAG_JOB_TTL`, `CITERAG_MAX_JOBS` and `CITERAG_MAX_PENDING_JOBS`
  settings. A full queue or a shutting-down server answers `503` with `Retry-After` (#40, #47).
- "Background ingestion" section in the README with request/response examples (#44, #50).
- `pdf2chunks` added to the README's "Ecosystem" section (#49).

### Changed

- The API's lifespan now shuts the job manager down when the server stops (#47).

## [0.4.0] - 2026-11-13

### Added

- DOCX loader using only the standard library: paragraphs, tables and text
  boxes, with size and element limits to protect memory (#24, #30).
- `.markdown`, `.rst`, `.csv` and `.json` files are ingested as plain text (#28, #31).
- Ingest documents from a URL. `citerag.fetch.Fetcher` downloads web pages and remote files with
  SSRF protection: the resolved IP is checked and pinned, redirects are re-checked, private,
  loopback, link-local and other internal ranges are refused, and size and total-time limits
  apply. Available as `RAG.ingest_url()` (#25, #35).
- `POST /documents/url` endpoint and `citerag ingest` accepting http(s) URLs alongside files and
  folders (#26, #37).
- `CITERAG_ALLOW_PRIVATE_URLS` (default `false`) and `CITERAG_URL_TIMEOUT` (default `10`
  seconds) settings for URL ingestion (#35).
- Per-query retrieval mode: `mode` field on `POST /query` and `POST /query/stream`, and
  `--mode` option on `citerag ask` (#16, #21).
- `citerag list` and `citerag delete DOC_ID` commands to show and remove indexed documents (#5, #23).
- `html2md-clean` added to the README's "Ecosystem" section (#38).

### Changed

- The HTML loader skips page boilerplate (navigation, headers, footers, sidebars) and keeps
  paragraph structure (#27, #33, #36).
- `httpx` is now a runtime dependency (used by the URL fetcher).

### Fixed

- The BM25 tokenizer keeps combining marks inside words and no longer drops kana voicing
  marks (#29, #32).
- Fetched HTML is decoded once, so pages whose headers and `<meta>` tag both name a charset no
  longer gain a stray byte-order mark (#36).

## [0.3.0] - 2026-11-06

### Added

- Okapi BM25 keyword index over the ingested chunks, with Unicode-aware tokenization
  (accent folding for Latin, Greek and Cyrillic; per-character tokens for CJK) (#13, #17).
- Hybrid retrieval: BM25 and vector rankings merged with Reciprocal Rank Fusion. Select it with
  `CITERAG_RETRIEVAL_MODE` (`hybrid`, `vector` or `keyword`) and tune it with `CITERAG_RRF_K` (#14, #18).
- `RAG.documents()` and `RAG.delete()`, which keep the vector store and the keyword index in
  sync (#18).
- Optional cross-encoder reranking after first-stage retrieval. Enable it with
  `CITERAG_RERANKER=fastembed` (needs the `local` extra), and set `CITERAG_RERANK_MODEL` and
  `CITERAG_RERANK_CANDIDATES` (#15, #20).
- `bm25-tiny` added to the README's "Ecosystem" section (#19).

### Changed

- The default retrieval mode is now `hybrid`. Set `CITERAG_RETRIEVAL_MODE=vector` to keep the
  v0.2.0 behaviour. Use `vector` when several replicas, or the CLI and the API, write to a shared
  Qdrant, because the keyword index lives in memory in each process.
- **Custom vector stores:** the `VectorStore` protocol now requires a `chunks()` method, which
  is used to rebuild the keyword index at start-up.

## [0.2.0] - 2026-11-03

### Added

- Streaming answers: `RAG.ask_stream()` yields `TextDelta`, `CitationEvent` and a final
  `Done` event carrying the complete `Answer` (#1, #6).
- `POST /query/stream` endpoint that sends the same events as Server-Sent Events (#2, #8).
- `citerag ask` streams the answer to the terminal by default; `--no-stream` restores the
  previous behaviour (#3, #9).
- Streaming section in the README with a `fetch`-based SSE reader and an animated terminal
  demo generated offline by `scripts/make_demo.py` (#4, #11).
- "Ecosystem" section in the README linking related projects (#10).

### Changed

- **Custom generators:** the `Generator` protocol now requires a `stream(question, hits)`
  method. Generators written against v0.1.0 must add it before upgrading.

## [0.1.0] - 2026-10-22

### Added

- First public release: FastAPI service and `citerag` CLI to ingest PDF, Markdown, HTML and text
  files and answer questions with verifiable citations, using Claude or an offline extractive
  generator, with an in-process vector store or Qdrant.

[Unreleased]: https://github.com/GuiDobelin/citerag/compare/v0.9.2...HEAD
[0.9.2]: https://github.com/GuiDobelin/citerag/compare/v0.9.1...v0.9.2
[0.9.1]: https://github.com/GuiDobelin/citerag/compare/v0.9.0...v0.9.1
[0.9.0]: https://github.com/GuiDobelin/citerag/compare/v0.8.0...v0.9.0
[0.8.0]: https://github.com/GuiDobelin/citerag/compare/v0.7.0...v0.8.0
[0.7.0]: https://github.com/GuiDobelin/citerag/compare/v0.6.0...v0.7.0
[0.6.0]: https://github.com/GuiDobelin/citerag/compare/v0.5.0...v0.6.0
[0.5.0]: https://github.com/GuiDobelin/citerag/compare/v0.4.0...v0.5.0
[0.4.0]: https://github.com/GuiDobelin/citerag/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/GuiDobelin/citerag/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/GuiDobelin/citerag/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/GuiDobelin/citerag/releases/tag/v0.1.0
