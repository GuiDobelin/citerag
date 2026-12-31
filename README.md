# citerag

**Ask questions about your documents and get answers with citations you can check.**

[![CI](https://github.com/GuiDobelin/citerag/actions/workflows/ci.yml/badge.svg)](https://github.com/GuiDobelin/citerag/actions/workflows/ci.yml)
[![Docs](https://github.com/GuiDobelin/citerag/actions/workflows/docs.yml/badge.svg)](https://guidobelin.github.io/citerag/)
![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)

citerag is a self-hostable retrieval-augmented generation (RAG) service. Upload PDFs, Word (DOCX),
Markdown (`.md`, `.markdown`), reStructuredText (`.rst`), CSV, JSON, text or HTML files, then ask
questions over HTTP or from the command line. CSV and JSON are indexed as plain UTF-8 text. Every
answer points to the exact passage, file and page it came from, so you can verify it.

```text
$ citerag ask "What notice period does the contract require?"
Either party may terminate the agreement with 60 days' written notice. [1]

Sources:
  [1] services-agreement.pdf, p. 7: "Either party may terminate this Agreement upon sixty (60) days' written notice..."
```

<p align="center">
  <img src="https://raw.githubusercontent.com/GuiDobelin/citerag/main/docs/demo.svg" alt="citerag ingesting two Markdown files and streaming an answer with its sources" width="760">
</p>

<sub>The demo runs offline with the `extractive` generator; regenerate it with
`python scripts/make_demo.py`.</sub>

**Documentation:** <https://guidobelin.github.io/citerag/> has the guides below split into
pages. It is built from [`docs/`](docs/index.md) and published on every push to `main`; run
`pip install -e ".[docs]" && mkdocs serve` to browse it locally.

## Why citerag

- **Verifiable answers.** Uses Claude's built-in citations API: quotes are returned by the model
  against the retrieved passages, not pasted in afterwards.
- **Runs locally by default.** Embeddings are computed on your machine with
  [fastembed](https://github.com/qdrant/fastembed). Only the retrieved passages are sent to the LLM,
  and an offline `extractive` mode sends nothing at all.
- **Starts small, scales out.** Start with the built-in file-backed store; switch to
  [Qdrant](https://qdrant.tech) with one environment variable when you outgrow it.
- **Small and readable.** About 600 lines of typed Python, easy to fork and extend.

## Quickstart

### With Docker

```bash
git clone https://github.com/GuiDobelin/citerag && cd citerag
cp .env.example .env          # add your ANTHROPIC_API_KEY
docker compose up --build
```

Open http://localhost:8000 for the [web UI](#web-ui). The API is at http://localhost:8000,
with interactive docs at http://localhost:8000/docs.
Supported uploads are PDF, DOCX, Markdown, plain text and HTML. For Word files, the body text,
tables and text boxes are indexed; headers, footers, footnotes and comments are not (yet).

```bash
curl -F "file=@contract.pdf" http://localhost:8000/documents
curl -X POST http://localhost:8000/documents/url \
     -H "Content-Type: application/json" \
     -d '{"url": "https://docs.python.org/3/tutorial/venv.html"}'
curl -X POST http://localhost:8000/query \
     -H "Content-Type: application/json" \
     -d '{"question": "What notice period does the contract require?"}'
```

### With pip

```bash
pip install "citerag[local] @ git+https://github.com/GuiDobelin/citerag"
export ANTHROPIC_API_KEY=sk-ant-...

citerag ingest ./docs          # index a folder
citerag ingest https://docs.python.org/3/tutorial/venv.html   # or a web page
citerag ask "Summarise the refund policy"   # streams the answer; --no-stream waits for it
citerag list                   # show indexed documents and their ids
citerag delete DOC_ID          # remove a document
citerag eval qa.jsonl          # score retrieval on labelled questions (see Evaluation)
citerag keygen acme            # make an API key and its CITERAG_API_KEYS entry
citerag serve                  # start the API on :8000
```

No API key? Run `CITERAG_GENERATOR=extractive citerag ask "..."` to get the best-matching
passages back verbatim, with no LLM involved. Add `--usage` to `citerag ask` to show
the model's input/output token counts and estimated USD cost after the answer (also with
`--no-stream`). When the price is unknown the line says `cost unknown`; no usage line
is printed if no model was called.

## Web UI

`citerag serve` (or the Docker image) also serves a small web page at `/ui`, and `/` redirects
there. It is plain HTML, CSS and JavaScript shipped in the package: no build step, no
third-party scripts, and a strict Content-Security-Policy.

<p align="center">
  <img src="https://raw.githubusercontent.com/GuiDobelin/citerag/main/docs/web-ui.png" alt="The citerag web UI: a documents panel with one of two documents selected, and an answer restricted to it with numbered citations and the quoted passages" width="760">
</p>

- **Chat:** answers stream in as they are written; each `[n]` marker links to the exact
  passage it cites. Stop cancels an answer, and Copy copies it with its sources.
- **Documents:** add files (picker, or drop them anywhere on the page) and web pages. They are
  ingested as [background jobs](#background-ingestion) and each shows its progress or the
  API's error. Documents can be deleted from the list.
- **Ask about selected documents:** tick documents in the list to restrict the next questions
  to them (`doc_ids`); with none ticked, everything is searched. The row above the question box
  picks the retrieval mode (`hybrid`, `vector`, `keyword`, or the server's
  `CITERAG_RETRIEVAL_MODE`) and how many passages to retrieve (`top_k`, 1–50).
- **Authentication:** the page itself is public, but its API calls are not. When
  `CITERAG_API_KEYS` is set, type a key in the API key field; it is kept in `sessionStorage`
  for the tab and sent as a Bearer token. With several tenants, the key decides whose documents
  you see and search.

Set `CITERAG_UI=false` to turn the page off and serve only the API. (The screenshot uses the
offline extractive generator, so the answer quotes the passages verbatim.)

## API

| Method   | Path                  | Description                                          |
| -------- | --------------------- | ---------------------------------------------------- |
| `POST`   | `/documents`          | Upload a file (multipart `file`). Returns `doc_id`.  |
| `POST`   | `/documents/url`      | `{"url": "https://..."}`: fetch and index a page.    |
| `GET`    | `/documents`          | List indexed documents.                              |
| `GET`    | `/jobs`               | List background ingestion jobs (`?status=failed`).   |
| `GET`    | `/jobs/{job_id}`      | Status and result of one background ingestion job.   |
| `DELETE` | `/documents/{doc_id}` | Remove a document and its chunks.                    |
| `POST`   | `/query`              | `{"question": "...", "top_k": 5, "doc_ids": [...]}`  |
| `POST`   | `/query/stream`       | Same body as `/query`; streams Server-Sent Events.   |
| `GET`    | `/health`             | Liveness check.                                      |
| `GET`    | `/metrics`            | Prometheus metrics, with `CITERAG_METRICS=true`.     |

### Authentication

Set `CITERAG_API_KEYS` to require an API key on every endpoint except `/health`, `/metrics`
(see [Metrics](#metrics)) and the OpenAPI docs. Each entry is `tenant:key`, separated by commas or newlines, and a tenant may
have several keys for rotation. To keep the secret itself out of the configuration, give the
key's SHA-256 instead, as `tenant:sha256:<hex>`. `citerag keygen [TENANT]` (tenant defaults to
`--tenant`/`CITERAG_TENANT`, else `default`) makes a strong random key and prints it with that hashed entry:

```console
$ citerag keygen acme
key:    <give this to the client>
entry:  acme:sha256:<hex>
```

Add the entry to the server's configuration and send the key with each request:

```bash
export CITERAG_API_KEYS="acme:sha256:<hex>"   # the entry printed by keygen
curl -H "Authorization: Bearer <key>" http://localhost:8000/documents   # or -H "X-API-Key: <key>"
```

Without citerag installed, the same in Python:

```bash
KEY=$(python -c "import secrets; print(secrets.token_urlsafe(32))")
HASH=$(python -c "import hashlib, sys; print(hashlib.sha256(sys.argv[1].encode()).hexdigest())" "$KEY")
echo "key: $KEY  entry: acme:sha256:$HASH"
```

A missing or wrong key gets `401`. Plain-text keys must be at least 16 characters and cannot
contain commas (the separator); a hashed entry cannot be checked, so make sure it hashes a
strong random key like the one above. Tenant names are lowercase letters, digits, `-` and `_`,
and a malformed value stops the server at startup.
Without `CITERAG_API_KEYS` the API is open, as before, and everything goes to the `default`
tenant.

Each tenant has its own index: documents uploaded with one tenant's key cannot be listed,
retrieved, cited or deleted with another's. The `default` tenant keeps `CITERAG_DATA_DIR` and
`CITERAG_QDRANT_COLLECTION` as they are, so an existing index needs no migration; any other
tenant uses `CITERAG_DATA_DIR/tenants/<tenant>` or the Qdrant collection
`<CITERAG_QDRANT_COLLECTION>__<tenant>`, created on its first request. All tenants share the
same embedding model, reranker and Claude client, so adding one costs no extra memory for
models. Background jobs are private too: they ingest into the caller's index, `GET /jobs`
lists only the caller's jobs, and another tenant's job id gets the same `404` as an unknown one.

The CLI works on the index directly, without an API key, so it picks the tenant with the global
`--tenant` option (or `CITERAG_TENANT`), placed before the command; it defaults to `default`
and applies to `ingest`, `ask`, `list`, `delete`, `eval` and `keygen` (`serve` ignores it):

```bash
citerag --tenant acme ingest ./acme-docs
citerag --tenant acme ask "What is our refund policy?"
CITERAG_TENANT=acme citerag list
```

Both query endpoints accept an optional `mode` field: `vector`, `keyword`, or `hybrid`.
When omitted, the configured `CITERAG_RETRIEVAL_MODE` is used. The CLI supports the same
per-question override with `citerag ask "your question" --mode keyword`.

Example `/query` response:

```json
{
  "answer": "Either party may terminate the agreement with 60 days' written notice. [1]",
  "citations": [
    {
      "chunk_id": "9f2c41d07a3be2c1:14",
      "doc_id": "9f2c41d07a3be2c1",
      "source": "services-agreement.pdf",
      "page": 7,
      "quote": "Either party may terminate this Agreement upon sixty (60) days' written notice"
    }
  ],
  "model": "claude-opus-5-5",
  "usage": {
    "input_tokens": 6120,
    "output_tokens": 412,
    "cache_creation_input_tokens": 0,
    "cache_read_input_tokens": 0,
    "cost_usd": 0.03272
  }
}
```

`usage` reports the tokens Claude used for the answer and an estimate of what they cost in
USD, from a built-in table of Anthropic's first-party API prices (`citerag/pricing.py`). It is
`null` when no model was called (the `extractive` generator, or nothing indexed yet), and
`cost_usd` is `null` for a model the table doesn't know: citerag never guesses a price. Add or
override prices with `CITERAG_MODEL_PRICES`, for example when Claude runs on Bedrock or
Vertex AI, which bill at their own rates:

```bash
CITERAG_MODEL_PRICES='{"claude-opus-5-5": {"input": 4, "output": 20, "cache_read": 0.2}}'
```

Prices are USD per million tokens; `cache_write` and `cache_read` default to 1.25× and 0.1×
the input price. If Claude declines a question and the API answers it with a fallback model,
`usage` adds up both attempts, each at its own model's price (an attempt declined before any
output may not be billed, so the figure is then an upper bound). Treat it as an estimate: your
invoice is the source of truth.

### Streaming

`POST /query/stream` sends the answer as it is generated, as
[Server-Sent Events](https://developer.mozilla.org/en-US/docs/Web/API/Server-sent_events):

```bash
curl -N -X POST http://localhost:8000/query/stream \
     -H "Content-Type: application/json" \
     -d '{"question": "What notice period does the contract require?"}'
```

```text
event: delta
data: {"text": "Either party may terminate the agreement with 60 days' written notice."}

event: citation
data: {"index": 1, "citation": {"chunk_id": "9f2c41d07a3be2c1:14", "source": "services-agreement.pdf", "page": 7, ...}}

event: delta
data: {"text": " [1]"}

event: done
data: {"answer": "...", "citations": [...], "model": "claude-opus-5-5", "usage": {...}}
```

`done` has the same shape as the `/query` response and is always the last event. If generation
fails before the first event, the endpoint returns `502` like `/query`; if it fails after the
stream has started, an `event: error` with `{"detail": "..."}` is sent instead of `done`.

`EventSource` only supports `GET`, so in the browser read the stream with `fetch`:

```js
const res = await fetch("/query/stream", {
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify({ question: "What notice period does the contract require?" }),
});
if (!res.ok) throw new Error((await res.json()).detail); // e.g. 502 before the stream starts
const reader = res.body.pipeThrough(new TextDecoderStream()).getReader();
let buffer = "";
for (;;) {
  const { value, done } = await reader.read();
  if (done) break;
  buffer += value;
  const frames = buffer.split("\n\n");
  buffer = frames.pop(); // keep a partial frame for the next chunk
  for (const frame of frames) {
    const event = frame.match(/^event: (.*)$/m)?.[1];
    const data = JSON.parse(frame.match(/^data: (.*)$/m)?.[1] ?? "null");
    if (event === "delta") output.textContent += data.text;
    if (event === "done") showSources(data.citations);
    if (event === "error") showError(data.detail);
  }
}
```

From the command line, `citerag ask` streams by default; pass `--no-stream` to print the answer
only once it is complete.

### Background ingestion

Large files and slow web pages can take a while to index. Pass `wait=false` and the API
answers `202 Accepted` at once, with a job to poll in the `Location` header:

```bash
curl -i -X POST "http://localhost:8000/documents?wait=false" -F "file=@services-agreement.pdf"
```

```text
HTTP/1.1 202 Accepted
date: Thu, 19 Nov 2026 12:14:19 GMT
server: uvicorn
location: /jobs/b5cb2a357dbe4865b6d3519415647675
content-length: 214
content-type: application/json

{"id":"b5cb2a357dbe4865b6d3519415647675","kind":"file","source":"services-agreement.pdf","status":"queued","created_at":"2026-11-19T12:14:19.700695Z","started_at":null,"finished_at":null,"result":null,"error":null}
```

For a URL, send `"wait": false` in the body (or `?wait=false`, which takes precedence):

```bash
curl -X POST http://localhost:8000/documents/url \
     -H "Content-Type: application/json" \
     -d '{"url": "https://example.com/handbook", "wait": false}'
```

Then poll the job until its `status` is `succeeded` or `failed`:

```bash
curl http://localhost:8000/jobs/b5cb2a357dbe4865b6d3519415647675
```

```json
{
  "id": "b5cb2a357dbe4865b6d3519415647675",
  "kind": "file",
  "source": "services-agreement.pdf",
  "status": "succeeded",
  "created_at": "2026-11-19T12:14:19.700695Z",
  "started_at": "2026-11-19T12:14:19.700911Z",
  "finished_at": "2026-11-19T12:14:21.204004Z",
  "result": {"doc_id": "9f2c41d07a3be2c1", "source": "services-agreement.pdf", "chunks": 38},
  "error": null
}
```

A job goes `queued` → `running` → `succeeded` or `failed`. On success, `result` is exactly what
the synchronous call returns (`doc_id`, `source`, `chunks`). On failure, `result` is `null` and
`error` holds the message the synchronous call would have sent as its error `detail`, for
example `"No extractable text found in 'scan.pdf'."` or `"'intranet.local' resolves to a
non-public address (10.0.0.5). Set CITERAG_ALLOW_PRIVATE_URLS=true to allow internal hosts."`.
Unexpected errors are logged on the server and reported only as `"Internal error while
ingesting the document."`.

Problems that can be found without doing the work are still reported at once: a file over
`CITERAG_MAX_UPLOAD_MB` gets `413`, and an invalid URL, a non-http(s) scheme or a private IP
address written literally gets `400`. Whether a host *name* resolves to a private address is
only known when the job fetches it, so that shows up as a failed job. When
`CITERAG_MAX_PENDING_JOBS` jobs are already queued or running, or the server is shutting down,
the API answers `503` (with `Retry-After: 5` when the queue is full); jobs still queued at
shutdown are marked `failed`. The queue and its limits are shared by all tenants; set
`CITERAG_MAX_PENDING_JOBS_PER_TENANT` so one tenant can't fill it, and a tenant at its own cap
gets `429` (with `Retry-After: 5`) while the others can still submit.

`GET /jobs` lists the caller's jobs that this server process still remembers, newest first
(with API keys, each tenant sees only its own); filter with
`?status=queued|running|succeeded|failed`. Finished jobs are kept for `CITERAG_JOB_TTL` seconds
(or until `CITERAG_MAX_JOBS` are retained, oldest first), after which `GET /jobs/{job_id}`
returns `404`.

### Ingesting web pages

`POST /documents/url` and `citerag ingest` accept `http(s)://` URLs of web pages and of PDF,
DOCX, text or Markdown files; files, folders and URLs can be mixed in one `ingest` call. HTML
pages are reduced to their main content (navigation, footers and scripts are dropped), and the
final URL after redirects becomes the document's source in citations. The API answers 400 for
a blocked or invalid URL, 413 if the response exceeds `CITERAG_MAX_UPLOAD_MB`, 415 for an
unsupported content type, 422 if there is no text and 502 if the download fails. The CLI prints
those errors as `skipped` and moves on, exiting with status 1 only if nothing was indexed.

Fetching URLs on behalf of whoever can reach the API is a
[server-side request forgery][ssrf] risk, so by default citerag refuses any URL whose host
resolves to a private, loopback, link-local or otherwise non-public address (such as
`localhost`, `10.0.0.5` or the cloud metadata endpoint `169.254.169.254`). It checks every
redirect the same way and connects to the exact IP address it checked, so a DNS answer that
changes between the check and the request can't get around it. Proxy environment variables
are ignored for the same reason. To index pages on an internal network, for example a wiki
behind your VPN, set `CITERAG_ALLOW_PRIVATE_URLS=true`, and only on deployments where every
client is trusted.

[ssrf]: https://owasp.org/www-community/attacks/Server_Side_Request_Forgery

### Python client

`citerag.client.Client` wraps the API for Python applications. It returns the same pydantic
models as the server (`Answer`, `DocumentInfo`, `Job`) and raises the server's errors as
exceptions:

```python
from citerag.client import Client, NotFoundError

with Client("http://localhost:8000", api_key="...") as client:
    client.upload("handbook.pdf")  # a path, bytes or a binary file
    client.ingest_url("https://example.com/guide")

    answer = client.query("How many vacation days do I get?", top_k=5, mode="hybrid")
    print(answer.answer)
    for n, citation in enumerate(answer.citations, 1):
        print(f"[{n}] {citation.source}: {citation.quote}")

    job = client.upload("big-report.pdf", wait=False)  # index in the background
    job = client.wait_for_job(job, timeout=300)  # "succeeded" or "failed" (see job.error)

    try:
        client.delete_document("unknown")
    except NotFoundError as exc:
        print(exc.status_code, exc.detail, exc.request_id)
```

- `base_url` may include a path prefix (`https://example.com/citerag`) when the server runs
  behind a proxy; `api_key` is sent as `Authorization: Bearer`.
- Errors: `AuthenticationError` (401), `NotFoundError` (404), `RateLimitError` (429) and
  `ServiceUnavailableError` (503) are `APIError`s with `status_code`, `detail`, `request_id`
  and `retry_after`. 422 validation errors list each field in `detail`. Network failures and
  timeouts raise `APIConnectionError`; every error subclasses `CiteragError`.
- Pass `http_client=httpx.Client(...)` to configure proxies, TLS or retries yourself; the
  client then leaves closing it to you.

**Streaming.** `query_stream` reads `POST /query/stream` and yields the same events the CLI
prints: `TextDelta` pieces, a `CitationEvent` the first time each source is cited, and a
final `Done` with the complete `Answer`:

```python
from citerag.client import Client, StreamError
from citerag.models import CitationEvent, TextDelta

with Client("http://localhost:8000") as client:
    with client.query_stream("How many vacation days do I get?") as stream:
        try:
            for event in stream:
                if isinstance(event, TextDelta):
                    print(event.text, end="", flush=True)
                elif isinstance(event, CitationEvent):
                    print(f"\n  [{event.index}] {event.citation.source}")
        except StreamError as exc:  # generation failed after the answer had started
            print(f"\nInterrupted: {exc.detail}")
    print(stream.answer)  # the full Answer, once Done has arrived
```

Errors before the first event (bad model credentials, validation) are raised by
`query_stream` itself, like `query`. Leaving the `with` block, or `stream.close()`, ends the
request on the server, which also stops the model call. A connection that drops before `Done`
raises `APIConnectionError`.

**Async.** `AsyncClient` has the same methods, awaited, for FastAPI or other asyncio and trio
applications:

```python
from citerag.client import AsyncClient

async with AsyncClient("http://localhost:8000", api_key="...") as client:
    await client.upload("handbook.pdf")
    answer = await client.query("How many vacation days do I get?")

    async with await client.query_stream("And sick days?") as stream:
        async for event in stream:
            ...
```

## Configuration

All settings are environment variables (or entries in `.env`).

| Variable                   | Default                  | Notes                                            |
| -------------------------- | ------------------------ | ------------------------------------------------ |
| `ANTHROPIC_API_KEY`        |                          | Required for the `claude` generator.             |
| `CITERAG_GENERATOR`        | `claude`                 | `claude` or `extractive` (offline, no LLM).      |
| `CITERAG_CLAUDE_MODEL`     | `claude-opus-5-5`        | Any Claude model ID.                             |
| `CITERAG_CLAUDE_EFFORT`    | `medium`                 | `low` … `max`. Lower is faster and cheaper.      |
| `CITERAG_MAX_ANSWER_TOKENS` | `16000`              | Upper limit on tokens Claude may generate per answer (`max_tokens`). |
| `CITERAG_MODEL_PRICES`     |                          | JSON of model ID → prices in USD per million tokens, merged over the built-in table. See [API](#api). |
| `CITERAG_EMBEDDER`         | `fastembed`              | `fastembed` (local) or `hash` (tests only).      |
| `CITERAG_EMBEDDING_MODEL`  | `BAAI/bge-small-en-v1.5` | Any [fastembed model][models]. For non-English documents, pick a multilingual one. |
| `CITERAG_STORE`            | `memory`                 | `memory` (file-backed) or `qdrant`.              |
| `CITERAG_DATA_DIR`         | `./data`                 | Where the `memory` store persists (other tenants in `tenants/<tenant>`). |
| `CITERAG_QDRANT_URL`       |                          | e.g. `http://qdrant:6333`.                       |
| `CITERAG_QDRANT_COLLECTION` | `citerag`               | Collection of the `default` tenant; others use `<name>__<tenant>`. |
| `CITERAG_CHUNK_SIZE`       | `1000`                   | Characters per chunk.                            |
| `CITERAG_CHUNK_OVERLAP`    | `150`                    | Overlap between chunks.                          |
| `CITERAG_TOP_K`            | `5`                      | Chunks retrieved per question.                   |
| `CITERAG_RETRIEVAL_MODE`   | `hybrid`                 | `hybrid` (BM25 + vectors), `vector` or `keyword`. |
| `CITERAG_RRF_K`            | `60`                     | Reciprocal Rank Fusion constant for `hybrid`.    |
| `CITERAG_RERANKER`         | `none`                   | `none` or `fastembed` (local cross-encoder).     |
| `CITERAG_RERANK_MODEL`     | `Xenova/ms-marco-MiniLM-L-6-v2` | Any [fastembed reranker][rerankers]. Use `jinaai/jina-reranker-v2-base-multilingual` for non-English documents. |
| `CITERAG_RERANK_CANDIDATES` | `20`                    | Chunks the reranker rescores (at least `top_k`). |
| `CITERAG_MAX_UPLOAD_MB`    | `25`                     | Size limit for uploads and downloaded URLs.      |
| `CITERAG_API_KEYS`         |                          | `tenant:key` entries; empty means no authentication. See [Authentication](#authentication). |
| `CITERAG_UI`               | `true`                   | Serve the web UI at `/ui` (and redirect `/` to it). Its API calls still need a key. |
| `CITERAG_TENANT`           | `default`                | Tenant the CLI works on, like `--tenant`. Read from the environment only, not `.env`. |
| `CITERAG_ALLOW_PRIVATE_URLS` | `false`                | Allow URLs on private or internal addresses.     |
| `CITERAG_URL_TIMEOUT`      | `10`                     | Seconds allowed to download a URL, redirects included. |
| `CITERAG_JOB_WORKERS`      | `2`                      | Background ingestion jobs that run at the same time. |
| `CITERAG_JOB_TTL`          | `3600`                   | Seconds a finished job stays visible at `/jobs`. |
| `CITERAG_MAX_JOBS`         | `1000`                   | Jobs retained in memory; the oldest finished ones are dropped first. |
| `CITERAG_MAX_PENDING_JOBS` | `20`                     | Queued plus running jobs before new ones get `503`. Each holds its upload in memory. |
| `CITERAG_MAX_PENDING_JOBS_PER_TENANT` | unset          | Queued plus running jobs of one tenant before its new ones get `429`. Unset means no per-tenant cap. |
| `CITERAG_LOG_LEVEL`        | `INFO`                   | `DEBUG`, `INFO`, `WARNING`, `ERROR` or `CRITICAL`, for citerag and uvicorn. See [Observability](#observability). |
| `CITERAG_LOG_FORMAT`       | `text`                   | `text`, `json` (one JSON object per line) or `none` (keep your own logging configuration). |
| `CITERAG_METRICS`          | `false`                  | Serve Prometheus metrics at `GET /metrics`. See [Metrics](#metrics). |
| `CITERAG_METRICS_TOKEN`    | *(empty)*                | If set, `/metrics` requires `Authorization: Bearer <token>`. API keys don't grant access. |
| `CITERAG_METRICS_TENANT_LABEL` | `false`              | Add a `tenant` label to the question, token and cost metrics. |

[models]: https://qdrant.github.io/fastembed/examples/Supported_Models/
[rerankers]: https://qdrant.github.io/fastembed/examples/Supported_Models/#supported-rerank-cross-encoder-models

## How it works

```text
upload ─▶ load (PDF/DOCX/text/HTML) ─▶ chunk ─┬▶ embed (local) ─▶ vector store ─┐
                                              └▶ BM25 keyword index ────────────┤
                                                                                │
question ─▶ vector + keyword search ─▶ RRF ─▶ (rerank) ─▶ top-k chunks ◀────────┘
                                                            │
                                                            ▼
          Claude (each chunk sent as a citable document) ─▶ answer + quotes
```

Retrieval is **hybrid** by default. Vector search finds passages that mean the same thing as
the question; BM25 finds exact terms that embeddings tend to blur, such as error codes, names
or IDs. Each side returns `4 × top_k` candidates and the two rankings are merged with
[Reciprocal Rank Fusion][rrf] (`score = Σ 1 / (60 + rank)`), which only looks at positions, so
the two scores never need calibrating. The keyword index is kept in memory, built from the
store on the first query and rebuilt when another process changes a shared Qdrant collection.

[rrf]: https://plg.uwaterloo.ca/~gvcormac/cormacksigir09-rrf.pdf

Reranking is optional. With `CITERAG_RERANKER=fastembed`, a small cross-encoder reads the
question together with each of the best 20 candidates and reorders them before the top `k`
go to Claude. Embeddings compare the question and a passage that were encoded separately; a
cross-encoder sees both at once, so it is better at telling a passage that *answers* the
question from one that merely shares its words. It costs latency (about 0.3 s per question
for 20 full-size chunks on a laptop CPU with the default model), and the model (~90 MB) is
downloaded on first use.

Documents are identified by a hash of their content, so uploading the same file twice replaces
it instead of duplicating it.

## Scaling

- **More documents:** set `CITERAG_STORE=qdrant`. `docker compose --profile qdrant up` starts
  one alongside the API.
- **More traffic:** with Qdrant the vectors live outside the API, so you can run several
  replicas behind a load balancer, and ingest into the same Qdrant with the CLI while the API
  runs. Each process keeps its own BM25 index in memory; every write to the collection stores
  a new token in its metadata, and a process that sees the token change rebuilds its index
  from Qdrant before the next keyword or hybrid query. That needs Qdrant 1.16 or newer (the
  compose file uses it). The rebuild reads every chunk, so with a large collection and frequent
  ingestion it adds latency to the first query after each change; `CITERAG_RETRIEVAL_MODE=vector`
  avoids it. The file-backed `memory` store is for a single process: it is read once at start.
- **Background jobs:** jobs live in the memory of the API process that accepted them. They
  are lost on restart, and with several replicas each one only knows its own jobs, so poll
  `GET /jobs/{job_id}` through sticky sessions or on the same instance. The indexed documents
  themselves are in the store and are not affected.
- **Deploying:** there are guides for [Render](docs/deploy-render.md),
  [Fly.io](docs/deploy-fly.md) and [Kubernetes](docs/deploy-kubernetes.md) with the Helm chart
  in [`charts/citerag`](charts/citerag), which refuses several replicas on the `memory` store.
- **Costs:** lower `CITERAG_CLAUDE_EFFORT` or `CITERAG_TOP_K`, or use a smaller model.

## Observability

### Logs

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

### Metrics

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

## Evaluation

`citerag eval` measures how well retrieval finds the passages that answer your questions,
on your own corpus, without calling an LLM. Write a labelled dataset as JSON Lines, one
question per line:

```json
{"id": "summit", "question": "Which city hosts Web Summit?", "relevant": [{"source": "lisbon.txt", "contains": "Web Summit"}]}
{"question": "Revenue in 2025?", "relevant": [{"source": "report.pdf", "page": 3}]}
{"question": "Where are Python developers hired?", "relevant": ["berlin.md"]}
```

- `question` (required) is sent to retrieval as is.
- `relevant` (required, non-empty) lists the passages that answer it. `source` is the document
  name as `citerag list` shows it (the file name, or the final URL of a web page). `page`
  narrows it to one page of a PDF, and `contains` to the chunks that include a snippet
  (case and whitespace are ignored). Keep `contains` to a phrase: it must fit inside one
  chunk. A plain string such as `"berlin.md"` is shorthand for `{"source": "berlin.md"}`.
  Judging by source rather than chunk id keeps the dataset valid when you change the chunk
  size or re-ingest.
- `id` (optional, unique) names the question in reports.

Then score it against the index:

```bash
citerag eval qa.jsonl                    # configured mode and CITERAG_TOP_K
citerag eval qa.jsonl --k 2 --mode all --details
```

```text
warning: source 'madrid.txt' is not indexed.
Mode     Recall@2  MRR@2  nDCG@2  Hit rate@2
-------  --------  -----  ------  ----------
vector   0.750     0.750  0.750   0.750
keyword  0.750     0.750  0.750   0.750
hybrid   0.750     0.750  0.750   0.750

4 questions

Missed (vector):
  - madrid: retrieved [lisbon.txt, berlin.md]
...
```

All metrics look at the top `k` hits and are averaged over the questions:

| Metric | Meaning |
|---|---|
| Recall@k | Share of a question's relevant passages found by at least one hit |
| MRR@k | 1 / rank of the first relevant hit (0 if none) |
| nDCG@k | Rewards relevant hits near the top; binary relevance, each passage counted once |
| Hit rate@k | Share of questions with at least one relevant hit |

`--mode all` runs vector, keyword and hybrid retrieval side by side. If `CITERAG_RERANKER` is
set, the reranker is part of what is measured and the output says so. `--details` lists the
questions with no relevant hit and the sources retrieved instead. `--json` prints a JSON
array with one full report per mode (per-question scores and retrieved chunks included),
handy for tracking regressions in CI. A `source` that is not indexed only prints a warning
(it scores as a miss). A missing dataset file exits with status 1, and so does a malformed
line, with its line number in the message.

## Benchmark

[`benchmarks/`](benchmarks/) holds a small corpus anyone can rerun: ten self-written help
center pages for a fictional note-taking app (refunds, shipping, security, pricing, API,
offline sync and so on) and 39 labelled questions. Many questions are phrased differently
from the text that answers them ("SMS" for text messages, "nonprofits" for charities), and
several pages share numbers and terms ("30 days", "business days"), so neither exact keyword
matching nor a loose topic match is enough on its own.

`scripts/benchmark.py` indexes the corpus into a fresh in-memory store with 400-character
chunks, scores vector, keyword and hybrid retrieval with the [evaluation](#evaluation)
metrics at k = 3 and prints a Markdown table. Nothing is written to disk and no LLM is called.

```bash
pip install -e ".[local]"
python scripts/benchmark.py                   # FastEmbed BAAI/bge-small-en-v1.5
python scripts/benchmark.py --rerank          # also score each mode with the cross-encoder
python scripts/benchmark.py --embedder hash   # offline, no model download
python scripts/benchmark.py --misses          # list the questions each mode missed
```

The first FastEmbed run downloads the embedding model and, with `--rerank`, the reranker. The offline run below uses the hashing embedder, which has no notion of
meaning: its vector and hybrid rows are a lexical baseline, not a measure of semantic search.
It is fully deterministic on every platform (equal vector scores rank by indexing order),
and a test reruns it and checks that this table is current.

<!-- benchmark:hash -->
```text
Embedder: hash (offline, lexical baseline). Corpus: 10 documents, 43 chunks (size 400, overlap 50). 39 questions, k = 3.

| Retrieval | Recall@3 | MRR@3 | nDCG@3 | Hit rate@3 |
|---|---|---|---|---|
| vector | 0.564 | 0.462 | 0.488 | 0.564 |
| keyword | 0.846 | 0.692 | 0.732 | 0.846 |
| hybrid | 0.718 | 0.615 | 0.642 | 0.718 |
```
<!-- /benchmark:hash -->

With hashed vectors, BM25 alone does best and fusing it with a weak vector ranking costs
recall. The FastEmbed table (vector, hybrid and reranked rows with real embeddings) is not
published yet: it needs a run with the model downloaded, tracked in
[#54](https://github.com/GuiDobelin/citerag/issues/54). If you run it, the exact command and
your CPU are all a pull request needs.

## Roadmap

- [x] Background ingestion queue for large uploads
- [x] Hybrid search (BM25 + vectors with RRF)
- [x] Optional cross-encoder reranking
- [x] Streaming answers (SSE)
- [x] API keys and per-tenant collections (API, jobs and CLI)
- [x] Evaluation harness for retrieval quality
- [x] DOCX loader
- [x] Ingest web pages by URL
- [ ] Reproducible retrieval benchmark in this README (offline baseline done, FastEmbed numbers pending)
- [x] Minimal web UI (upload, chat with citations, ask about selected documents)
- [x] Observability: structured logs, Prometheus metrics, token usage and cost per question
- [x] Python client (sync and async, with streaming)
- [x] Documentation site and deploy guides (Render, Fly.io, Helm)

Ideas and pull requests are welcome. See [CONTRIBUTING.md](CONTRIBUTING.md).

## Ecosystem

Small, standalone tools built alongside citerag:

- [llm-cost](https://github.com/GuiDobelin/llm-cost): estimate token counts and API cost per
  model from the CLI or Python, including prompt-cache and long-context pricing.
- [bm25-tiny](https://github.com/GuiDobelin/bm25-tiny): Okapi BM25 / BM25+ keyword search in
  pure Python with no dependencies, with incremental updates, JSON persistence and a CLI.
- [html2md-clean](https://github.com/GuiDobelin/html2md-clean): turn web pages into clean
  Markdown with only the standard library, dropping navigation and boilerplate while keeping
  headings, lists, links, code and tables.
- [pdf2chunks](https://github.com/GuiDobelin/pdf2chunks): turn PDFs into JSONL chunks with page
  numbers and metadata, removing running headers, footers and hyphenation before chunking.
- [pii-redact](https://github.com/GuiDobelin/pii-redact): redact emails, phones, IBANs, cards
  and EN/PT/ES/DE national IDs with check-digit validation, as labels, masks or keyed
  pseudonyms, before text is ingested.
- [rag-eval-lite](https://github.com/GuiDobelin/rag-eval-lite): score any RAG pipeline from a
  JSONL file: recall, MRR, MAP and nDCG at k, plus answer faithfulness judged by Claude, with
  `--min` thresholds for CI gates.
- [citerag-mcp](https://github.com/GuiDobelin/citerag-mcp): an MCP server that lets Claude
  Desktop, Claude Code, Cursor and other MCP clients ask your citerag documents and get answers
  with numbered sources, with read-only and opt-in delete modes.
- [prompt-snapshot](https://github.com/GuiDobelin/prompt-snapshot): snapshot tests for LLM
  prompts: a pytest fixture that stores the exact prompt your code builds, fails with a readable
  diff and token delta when it changes, and a CLI with a prompt-size budget for CI.
- [embed-cache](https://github.com/GuiDobelin/embed-cache): a SQLite disk cache for embeddings
  that wraps any embedding function, so re-ingesting a corpus or rerunning a retrieval eval only
  embeds text it hasn't seen, with a per-model dimension check and a `stats`/`clear` CLI.
- [docs-linkcheck](https://github.com/GuiDobelin/docs-linkcheck): an offline checker for relative
  links and `#anchors` in Markdown, using GitHub or MkDocs heading rules. It catches renamed
  headings, moved files and case mismatches without the network, with GitHub annotations for CI
  and a pre-commit hook.

## Development

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest
ruff check . && ruff format --check .
```

If you change the CLI output, regenerate the README demo with `python scripts/make_demo.py`;
a test fails while `docs/demo.svg` is out of date.
Likewise, after changing retrieval, chunking or the files in `benchmarks/`, rerun
`python scripts/benchmark.py --embedder hash` and paste the output into the
[Benchmark](#benchmark) section and `docs/evaluation.md`; a test fails while either is out of date.

Tests use a fake LLM client and a hashing embedder, so they run offline and free.

The documentation site lives in `docs/` (`mkdocs serve` to preview, `mkdocs build --strict` is
run by the tests). Its pages repeat the README's guides, so update both when you change one;
a test fails if the configuration tables or the benchmark tables drift apart.

## License

[MIT](LICENSE)
