"""Python clients for a running citerag server.

    from citerag.client import Client

    with Client("http://localhost:8000", api_key="...") as client:
        client.upload("handbook.pdf")
        answer = client.query("How many vacation days do I get?")
        print(answer.answer, answer.citations)

        with client.query_stream("And sick days?") as stream:
            for event in stream:
                if isinstance(event, TextDelta):
                    print(event.text, end="", flush=True)

`AsyncClient` has the same methods for asyncio (or trio) applications. Responses are the
same pydantic models the server returns (`Answer`, `DocumentInfo`, `Job`, and the stream's
`TextDelta` / `CitationEvent` / `Done`), and errors the server reports are raised as
`APIError` subclasses with its `detail`.
"""

import json
import math
import mimetypes
import os
import time
from collections.abc import AsyncIterator, Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from types import TracebackType
from typing import IO, Any, Self
from urllib.parse import quote

import anyio
import httpx
from pydantic import TypeAdapter, ValidationError

from citerag import __version__
from citerag.jobs import Job, JobStatus
from citerag.logs import REQUEST_ID_HEADER
from citerag.models import (
    Answer,
    CitationEvent,
    DocumentInfo,
    Done,
    RetrievalMode,
    StreamEvent,
    TextDelta,
)
from citerag.sse import ServerSentEvent, SSEDecoder, SSELineTooLongError

__all__ = [
    "APIConnectionError",
    "APIError",
    "AnswerStream",
    "AsyncAnswerStream",
    "AsyncClient",
    "AuthenticationError",
    "CiteragError",
    "Client",
    "JobTimeoutError",
    "NotFoundError",
    "RateLimitError",
    "ServiceUnavailableError",
    "StreamError",
]

DEFAULT_TIMEOUT = 60.0
# Long enough for a useful message from a proxy's HTML error page, short enough for a log.
MAX_TEXT_DETAIL = 500

_health = TypeAdapter(dict[str, Any])
_answer = TypeAdapter(Answer)
_document = TypeAdapter(DocumentInfo)
_documents = TypeAdapter(list[DocumentInfo])
_job = TypeAdapter(Job)
_jobs = TypeAdapter(list[Job])
_text_delta = TypeAdapter(TextDelta)
_citation_event = TypeAdapter(CitationEvent)
# Tells an explicit `timeout` apart from the default, which a caller's `http_client` overrides.
_DEFAULT_TIMEOUT: Any = object()


class CiteragError(Exception):
    """Base class of every error raised by the client."""


class APIConnectionError(CiteragError):
    """The server could not be reached, did not answer in time, or cut a stream short."""


class APIError(CiteragError):
    """The server answered with an error status (or an unexpected response)."""

    def __init__(
        self,
        status_code: int,
        detail: str,
        *,
        request_id: str | None = None,
        retry_after: float | None = None,
    ) -> None:
        self.status_code = status_code
        self.detail = detail
        self.request_id = request_id
        self.retry_after = retry_after
        message = f"{status_code}: {detail}"
        if request_id:
            message += f" (request id {request_id})"
        super().__init__(message)


class AuthenticationError(APIError):
    """401: the API key is missing or invalid."""


class NotFoundError(APIError):
    """404: the document or job does not exist (or belongs to another tenant)."""


class RateLimitError(APIError):
    """429: the tenant has too many ingestion jobs pending. See `retry_after`."""


class ServiceUnavailableError(APIError):
    """503: the server's job queue is full or it is shutting down. See `retry_after`."""


class StreamError(APIError):
    """An `error` event: generation failed after the stream had started.

    `status_code` is the stream's own (200), since the server had already sent it. Errors
    before the first event are raised by `query_stream` itself, with their real status
    (usually 502), like `query` raises them.
    """


class JobTimeoutError(CiteragError, TimeoutError):
    """A job did not finish within the time given to `Client.wait_for_job`."""

    def __init__(self, job: Job, timeout: float) -> None:
        self.job = job
        super().__init__(f"Job {job.id} still {job.status} after {timeout:g}s.")


_ERRORS: dict[int, type[APIError]] = {
    401: AuthenticationError,
    404: NotFoundError,
    429: RateLimitError,
    503: ServiceUnavailableError,
}

FileInput = str | os.PathLike[str] | bytes | IO[bytes]


class _BaseClient:
    """What `Client` and `AsyncClient` share: the URL, headers and timeout handling."""

    def __init__(
        self,
        base_url: str,
        api_key: str | None,
        timeout: float | httpx.Timeout | None,
        headers: Mapping[str, str] | None,
        has_http_client: bool,
    ) -> None:
        url = httpx.URL(base_url)
        if url.scheme not in ("http", "https") or not url.host:
            raise ValueError(f"base_url must be an http(s) URL, got {base_url!r}.")
        # A trailing slash, so relative paths are joined below the prefix instead of
        # replacing its last segment.
        self.base_url = url.copy_with(path=url.path.rstrip("/") + "/", query=None, fragment=None)
        self._headers = {"User-Agent": f"citerag-python/{__version__}", **(headers or {})}
        if api_key is not None:
            if not api_key.strip():
                raise ValueError("api_key is empty; pass None to send no key.")
            self._headers["Authorization"] = f"Bearer {api_key.strip()}"
        if has_http_client and timeout is not _DEFAULT_TIMEOUT:
            raise ValueError("Set the timeout on http_client instead of passing both.")
        self._timeout = DEFAULT_TIMEOUT if timeout is _DEFAULT_TIMEOUT else timeout
        self._owns_http = not has_http_client

    def __repr__(self) -> str:
        # Never the key.
        return f"{type(self).__name__}({str(self.base_url)!r})"


class Client(_BaseClient):
    """A synchronous client for the citerag REST API.

    `base_url` is where the server is reachable, including any path prefix it is mounted
    under behind a proxy. `api_key` is sent as a Bearer token. `timeout` is in seconds
    (default 60; for streams, the longest wait between two pieces of the answer). Pass
    `http_client` to bring your own configured `httpx.Client` (proxies, retries, timeouts, a
    test transport); the client then leaves closing it to you.
    """

    def __init__(
        self,
        base_url: str = "http://localhost:8000",
        api_key: str | None = None,
        *,
        timeout: float | httpx.Timeout | None = _DEFAULT_TIMEOUT,
        headers: Mapping[str, str] | None = None,
        http_client: httpx.Client | None = None,
    ) -> None:
        super().__init__(base_url, api_key, timeout, headers, http_client is not None)
        self._http = http_client if http_client is not None else httpx.Client(timeout=self._timeout)

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()

    def close(self) -> None:
        """Close the underlying HTTP client, if this client created it."""
        if self._owns_http:
            self._http.close()

    def health(self) -> dict[str, Any]:
        """The server's `/health` response: `{"status": "ok", "version": ...}`."""
        return _parse(_health, self._request("GET", "health"))

    def query(
        self,
        question: str,
        *,
        top_k: int | None = None,
        doc_ids: list[str] | None = None,
        mode: RetrievalMode | None = None,
    ) -> Answer:
        """Ask a question; `doc_ids` restricts the search to those documents."""
        body = _query_body(question, top_k, doc_ids, mode)
        return _parse(_answer, self._request("POST", "query", json=body))

    def query_stream(
        self,
        question: str,
        *,
        top_k: int | None = None,
        doc_ids: list[str] | None = None,
        mode: RetrievalMode | None = None,
    ) -> "AnswerStream":
        """Ask a question and stream the answer as it is generated.

        Iterate the returned `AnswerStream` for `TextDelta`, `CitationEvent` and, last, `Done`
        with the complete answer. Errors before the first event (retrieval, bad model
        credentials) are raised here; a failure later in the stream raises `StreamError`
        from the iteration. Use it in a `with` block, or call `close()`, to end the request
        when you stop reading early.
        """
        body = _query_body(question, top_k, doc_ids, mode)
        return AnswerStream(self._request("POST", "query/stream", json=body, stream=True))

    def documents(self) -> list[DocumentInfo]:
        """The indexed documents."""
        return _parse(_documents, self._request("GET", "documents"))

    def delete_document(self, doc_id: str) -> None:
        """Delete a document and its chunks. Raises `NotFoundError` if it does not exist."""
        self._request("DELETE", f"documents/{_segment(doc_id)}")

    def upload(
        self, file: FileInput, *, filename: str | None = None, wait: bool = True
    ) -> DocumentInfo | Job:
        """Upload and index a file: a path, bytes or a binary file object.

        The file type comes from the name, so `filename` is required for bytes and for file
        objects without a `name`. With `wait=False` the server indexes it in the background
        and this returns the `Job`; see `wait_for_job`.
        """
        with _upload_file(file, filename) as (data, name):
            return _document_or_job(self._request("POST", "documents", **_upload(data, name, wait)))

    def ingest_url(self, url: str, *, wait: bool = True) -> DocumentInfo | Job:
        """Have the server download and index a web page or document. With `wait=False`,
        returns the background `Job`."""
        response = self._request("POST", "documents/url", json={"url": url, "wait": wait})
        return _document_or_job(response)

    def jobs(self, status: JobStatus | None = None) -> list[Job]:
        """The caller's ingestion jobs, newest first, optionally only those in `status`."""
        params = _without_none(status=status)
        return _parse(_jobs, self._request("GET", "jobs", params=params))

    def job(self, job_id: str) -> Job:
        """One ingestion job. Raises `NotFoundError` once it has expired on the server."""
        return _parse(_job, self._request("GET", f"jobs/{_segment(job_id)}"))

    def wait_for_job(self, job: str | Job, *, timeout: float = 300.0, interval: float = 0.5) -> Job:
        """Poll a job until it has `succeeded` or `failed`, and return it.

        A failed job is returned, not raised: its `error` says why. Raises `JobTimeoutError`
        if it is still queued or running after `timeout` seconds.
        """
        job_id = _wait_arguments(job, timeout, interval)
        deadline = time.monotonic() + timeout
        while True:
            current = self.job(job_id)
            if current.status in ("succeeded", "failed"):
                return current
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise JobTimeoutError(current, timeout)
            time.sleep(min(interval, remaining))

    def _request(
        self, method: str, path: str, *, stream: bool = False, **kwargs: Any
    ) -> httpx.Response:
        url = self.base_url.join(path)
        request = self._http.build_request(method, url, headers=self._headers, **kwargs)
        with _transport_errors(request):
            response = self._http.send(request, stream=stream)
            if stream and not (response.is_success and _is_event_stream(response)):
                # Not a stream to hand out: read the body for the error detail and free the
                # connection.
                try:
                    response.read()
                finally:
                    response.close()
        _check(response, stream)
        return response


class AsyncClient(_BaseClient):
    """An asynchronous client for the citerag REST API, with the same methods as `Client`.

        async with AsyncClient("http://localhost:8000", api_key="...") as client:
            answer = await client.query("How many vacation days do I get?")
            async with await client.query_stream("And sick days?") as stream:
                async for event in stream:
                    ...

    Pass `http_client` to bring your own `httpx.AsyncClient`.
    """

    def __init__(
        self,
        base_url: str = "http://localhost:8000",
        api_key: str | None = None,
        *,
        timeout: float | httpx.Timeout | None = _DEFAULT_TIMEOUT,
        headers: Mapping[str, str] | None = None,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        super().__init__(base_url, api_key, timeout, headers, http_client is not None)
        self._http = (
            http_client if http_client is not None else httpx.AsyncClient(timeout=self._timeout)
        )

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        """Close the underlying HTTP client, if this client created it."""
        if self._owns_http:
            await self._http.aclose()

    async def health(self) -> dict[str, Any]:
        """The server's `/health` response: `{"status": "ok", "version": ...}`."""
        return _parse(_health, await self._request("GET", "health"))

    async def query(
        self,
        question: str,
        *,
        top_k: int | None = None,
        doc_ids: list[str] | None = None,
        mode: RetrievalMode | None = None,
    ) -> Answer:
        """Ask a question; `doc_ids` restricts the search to those documents."""
        body = _query_body(question, top_k, doc_ids, mode)
        return _parse(_answer, await self._request("POST", "query", json=body))

    async def query_stream(
        self,
        question: str,
        *,
        top_k: int | None = None,
        doc_ids: list[str] | None = None,
        mode: RetrievalMode | None = None,
    ) -> "AsyncAnswerStream":
        """Ask a question and stream the answer; see `Client.query_stream`. Use the stream in
        an `async with` block, or call `aclose()`, when you stop reading early."""
        body = _query_body(question, top_k, doc_ids, mode)
        response = await self._request("POST", "query/stream", json=body, stream=True)
        return AsyncAnswerStream(response)

    async def documents(self) -> list[DocumentInfo]:
        """The indexed documents."""
        return _parse(_documents, await self._request("GET", "documents"))

    async def delete_document(self, doc_id: str) -> None:
        """Delete a document and its chunks. Raises `NotFoundError` if it does not exist."""
        await self._request("DELETE", f"documents/{_segment(doc_id)}")

    async def upload(
        self, file: FileInput, *, filename: str | None = None, wait: bool = True
    ) -> DocumentInfo | Job:
        """Upload and index a file; see `Client.upload`. Files are read with blocking calls
        while the request is sent, as httpx does for multipart bodies."""
        with _upload_file(file, filename) as (data, name):
            response = await self._request("POST", "documents", **_upload(data, name, wait))
            return _document_or_job(response)

    async def ingest_url(self, url: str, *, wait: bool = True) -> DocumentInfo | Job:
        """Have the server download and index a web page or document. With `wait=False`,
        returns the background `Job`."""
        response = await self._request("POST", "documents/url", json={"url": url, "wait": wait})
        return _document_or_job(response)

    async def jobs(self, status: JobStatus | None = None) -> list[Job]:
        """The caller's ingestion jobs, newest first, optionally only those in `status`."""
        params = _without_none(status=status)
        return _parse(_jobs, await self._request("GET", "jobs", params=params))

    async def job(self, job_id: str) -> Job:
        """One ingestion job. Raises `NotFoundError` once it has expired on the server."""
        return _parse(_job, await self._request("GET", f"jobs/{_segment(job_id)}"))

    async def wait_for_job(
        self, job: str | Job, *, timeout: float = 300.0, interval: float = 0.5
    ) -> Job:
        """Poll a job until it has `succeeded` or `failed`; see `Client.wait_for_job`."""
        job_id = _wait_arguments(job, timeout, interval)
        deadline = time.monotonic() + timeout
        while True:
            current = await self.job(job_id)
            if current.status in ("succeeded", "failed"):
                return current
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise JobTimeoutError(current, timeout)
            await anyio.sleep(min(interval, remaining))

    async def _request(
        self, method: str, path: str, *, stream: bool = False, **kwargs: Any
    ) -> httpx.Response:
        url = self.base_url.join(path)
        request = self._http.build_request(method, url, headers=self._headers, **kwargs)
        with _transport_errors(request):
            response = await self._http.send(request, stream=stream)
            if stream and not (response.is_success and _is_event_stream(response)):
                try:
                    await response.aread()
                finally:
                    await response.aclose()
        _check(response, stream)
        return response


class AnswerStream:
    """The events of a streamed answer, from `Client.query_stream`.

    Iterating yields `TextDelta`, `CitationEvent` and finally `Done`; `answer` holds the
    complete `Answer` once `Done` has arrived. Raises `StreamError` if the server reports a
    failure mid-stream and `APIConnectionError` if the connection ends before `Done`.

    Read it to `Done` or close it (a `with` block does): until then it holds an HTTP
    connection, and a stream that is dropped unread keeps it out of the pool.
    """

    def __init__(self, response: httpx.Response) -> None:
        self.response = response
        self.answer: Answer | None = None
        self._events = self._iterate()

    def __iter__(self) -> Self:
        return self

    def __next__(self) -> StreamEvent:
        return next(self._events)

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()

    def close(self) -> None:
        """Stop reading: closes the response, which ends the request on the server."""
        self._events.close()
        self.response.close()

    def _iterate(self) -> Iterator[StreamEvent]:
        decoder = SSEDecoder()
        try:
            with _transport_errors(self.response.request):
                for chunk in self.response.iter_text():
                    for sse in _feed(decoder, chunk, self.response):
                        event = _stream_event(sse, self.response)
                        if isinstance(event, Done):
                            self.answer = event.answer
                            # Closed before handing out the last event, so a caller that
                            # stops here does not leave the connection open.
                            self.response.close()
                            yield event
                            return
                        if event is not None:
                            yield event
        finally:
            self.response.close()
        raise _ended_early(self.response)


class AsyncAnswerStream:
    """The events of a streamed answer, from `AsyncClient.query_stream`; see `AnswerStream`."""

    def __init__(self, response: httpx.Response) -> None:
        self.response = response
        self.answer: Answer | None = None
        self._events = self._iterate()

    def __aiter__(self) -> Self:
        return self

    async def __anext__(self) -> StreamEvent:
        return await anext(self._events)

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        """Stop reading: closes the response, which ends the request on the server."""
        await self._events.aclose()
        await self.response.aclose()

    async def _iterate(self) -> AsyncIterator[StreamEvent]:
        decoder = SSEDecoder()
        try:
            with _transport_errors(self.response.request):
                async for chunk in self.response.aiter_text():
                    for sse in _feed(decoder, chunk, self.response):
                        event = _stream_event(sse, self.response)
                        if isinstance(event, Done):
                            self.answer = event.answer
                            await self.response.aclose()
                            yield event
                            return
                        if event is not None:
                            yield event
        finally:
            await self.response.aclose()
        raise _ended_early(self.response)


@contextmanager
def _transport_errors(request: httpx.Request) -> Iterator[None]:
    """Network failures and timeouts as `APIConnectionError`."""
    try:
        yield
    except httpx.TimeoutException as exc:
        raise APIConnectionError(f"{request.method} {request.url} timed out.") from exc
    except httpx.TransportError as exc:
        raise APIConnectionError(f"Could not reach {request.url}: {exc}") from exc


def _check(response: httpx.Response, stream: bool) -> None:
    # Redirects are not followed (httpx's default), so a 3xx is an error too: treating it
    # as success would, for example, report a DELETE that never reached the server.
    if not response.is_success:
        raise _api_error(response)
    if stream and not _is_event_stream(response):
        raise _unexpected(response, "not an event stream")


def _is_event_stream(response: httpx.Response) -> bool:
    content_type = response.headers.get("Content-Type", "")
    return content_type.partition(";")[0].strip() == "text/event-stream"


def _feed(decoder: SSEDecoder, chunk: str, response: httpx.Response) -> list[ServerSentEvent]:
    try:
        return decoder.feed(chunk)
    except SSELineTooLongError as exc:
        raise _unexpected(response, str(exc).rstrip(".")) from exc


def _stream_event(sse: ServerSentEvent, response: httpx.Response) -> StreamEvent | None:
    """The model for one SSE event; None for event types this client does not know."""
    if sse.event == "error":
        # Always a StreamError, even with a body this client can't read (from a proxy, say),
        # so that `except StreamError` catches every mid-stream failure.
        try:
            data = json.loads(sse.data)
        except ValueError:
            data = None
        detail = data.get("detail") if isinstance(data, dict) else None
        raise StreamError(
            response.status_code,
            detail if isinstance(detail, str) and detail else "The answer could not be completed.",
            request_id=response.headers.get(REQUEST_ID_HEADER),
        )
    if sse.event not in ("delta", "citation", "done"):
        return None
    try:
        data = json.loads(sse.data)
        if sse.event == "delta":
            return _text_delta.validate_python(data)
        if sse.event == "citation":
            return _citation_event.validate_python(data)
        return Done(answer=_answer.validate_python(data))
    except (ValueError, ValidationError) as exc:
        raise _unexpected(response, f"invalid {sse.event!r} event") from exc


def _ended_early(response: httpx.Response) -> APIConnectionError:
    return APIConnectionError(
        f"The answer stream from {response.request.url} ended before the answer was complete."
    )


def _query_body(
    question: str, top_k: int | None, doc_ids: list[str] | None, mode: RetrievalMode | None
) -> dict[str, Any]:
    return _without_none(question=question, top_k=top_k, doc_ids=doc_ids, mode=mode)


@contextmanager
def _upload_file(file: FileInput, filename: str | None) -> Iterator[tuple[bytes | IO[bytes], str]]:
    """The data and file name to upload; a path is opened (and closed afterwards)."""
    if isinstance(file, str | os.PathLike):
        path = Path(file)
        with path.open("rb") as handle:
            yield handle, filename or path.name
        return
    if isinstance(file, bytes | bytearray | memoryview):
        if not filename:
            raise ValueError("filename is required when uploading bytes.")
        yield bytes(file), filename
        return
    name = filename or os.path.basename(getattr(file, "name", "") or "")
    if not name:
        raise ValueError("filename is required for a file object without a name.")
    yield file, name


def _upload(data: bytes | IO[bytes], filename: str, wait: bool) -> dict[str, Any]:
    # File objects are streamed in the multipart body rather than read into memory.
    content_type = mimetypes.guess_type(filename)[0] or "application/octet-stream"
    return {
        "params": {"wait": "true" if wait else "false"},
        "files": {"file": (filename, data, content_type)},
    }


def _wait_arguments(job: str | Job, timeout: float, interval: float) -> str:
    if timeout < 0 or interval <= 0:
        raise ValueError("timeout must be >= 0 and interval > 0.")
    return job.id if isinstance(job, Job) else job


def _without_none(**values: Any) -> dict[str, Any]:
    return {key: value for key, value in values.items() if value is not None}


def _segment(value: str) -> str:
    """`value` as a single path segment: `/`, `?` and `#` can't change the route."""
    if not value:
        raise ValueError("id must not be empty.")
    return quote(value, safe="")


def _document_or_job(response: httpx.Response) -> DocumentInfo | Job:
    # 202 means the server queued the work; 201 means it is already indexed.
    return _parse(_job if response.status_code == 202 else _document, response)


def _parse(adapter: TypeAdapter[Any], response: httpx.Response) -> Any:
    """Validate a successful response body with `adapter`."""
    try:
        return adapter.validate_json(response.content)
    except ValidationError as exc:
        raise _unexpected(response, f"{exc.error_count()} validation error(s)") from exc


def _unexpected(response: httpx.Response, problem: str) -> APIError:
    # Usually a base_url that points at something other than citerag.
    return APIError(
        response.status_code,
        f"Unexpected response from {response.request.url}: {problem}. "
        "Is base_url a citerag server?",
        request_id=response.headers.get(REQUEST_ID_HEADER),
    )


def _api_error(response: httpx.Response) -> APIError:
    cls = _ERRORS.get(response.status_code, APIError)
    return cls(
        response.status_code,
        _detail(response),
        request_id=response.headers.get(REQUEST_ID_HEADER),
        retry_after=_retry_after(response.headers.get("Retry-After")),
    )


def _detail(response: httpx.Response) -> str:
    """The server's error message: FastAPI's `detail`, validation errors joined, or text."""
    if response.is_redirect:
        location = response.headers.get("Location", "?")
        return f"Redirected to {location}; use the final URL as base_url."
    try:
        detail = response.json().get("detail")
    except (ValueError, AttributeError):
        detail = None
    if isinstance(detail, str) and detail:
        return detail
    if isinstance(detail, list) and detail:
        return "; ".join(_validation_message(item) for item in detail)
    text = response.text.strip()
    if text:
        return text[:MAX_TEXT_DETAIL] + ("…" if len(text) > MAX_TEXT_DETAIL else "")
    return response.reason_phrase or "Error"


def _validation_message(item: Any) -> str:
    """One entry of a 422 body: `body.question: String should have at least 1 character`."""
    if not isinstance(item, dict):
        return str(item)
    location = ".".join(str(part) for part in item.get("loc", ()))
    message = str(item.get("msg", item))
    return f"{location}: {message}" if location else message


def _retry_after(value: str | None) -> float | None:
    """`Retry-After` in seconds; the HTTP-date form is not used by citerag and is ignored."""
    if value is None:
        return None
    try:
        seconds = float(value)
    except ValueError:
        return None
    return seconds if math.isfinite(seconds) and seconds >= 0 else None
