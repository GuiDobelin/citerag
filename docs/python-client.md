# Python client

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
