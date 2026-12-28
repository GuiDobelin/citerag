# HTTP API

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

## Authentication

Set `CITERAG_API_KEYS` to require an API key on every endpoint except `/health`, `/metrics`
(see [Metrics](observability.md#metrics)) and the OpenAPI docs. Each entry is `tenant:key`, separated by commas or newlines, and a tenant may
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

## Streaming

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

## Background ingestion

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

## Ingesting web pages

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
