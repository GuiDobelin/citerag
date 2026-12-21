"""A Python client for a running citerag server.

    from citerag.client import Client

    with Client("http://localhost:8000", api_key="...") as client:
        client.upload("handbook.pdf")
        answer = client.query("How many vacation days do I get?")
        print(answer.answer, answer.citations)

Responses are the same pydantic models the server returns (`Answer`, `DocumentInfo`, `Job`),
and errors the server reports are raised as `APIError` subclasses with its `detail`.
"""

import math
import mimetypes
import os
import time
from collections.abc import Mapping
from pathlib import Path
from types import TracebackType
from typing import IO, Any, Self
from urllib.parse import quote

import httpx
from pydantic import TypeAdapter, ValidationError

from citerag import __version__
from citerag.jobs import Job, JobStatus
from citerag.logs import REQUEST_ID_HEADER
from citerag.models import Answer, DocumentInfo, RetrievalMode

__all__ = [
    "APIConnectionError",
    "APIError",
    "AuthenticationError",
    "CiteragError",
    "Client",
    "JobTimeoutError",
    "NotFoundError",
    "RateLimitError",
    "ServiceUnavailableError",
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
# Tells an explicit `timeout` apart from the default, which a caller's `http_client` overrides.
_DEFAULT_TIMEOUT: Any = object()


class CiteragError(Exception):
    """Base class of every error raised by the client."""


class APIConnectionError(CiteragError):
    """The server could not be reached, or did not answer in time."""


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


class Client:
    """A synchronous client for the citerag REST API.

    `base_url` is where the server is reachable, including any path prefix it is mounted
    under behind a proxy. `api_key` is sent as a Bearer token. `timeout` is in seconds
    (default 60). Pass `http_client` to bring your own configured `httpx.Client` (proxies,
    retries, timeouts, a test transport); the client then leaves closing it to you.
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
        if http_client is not None and timeout is not _DEFAULT_TIMEOUT:
            raise ValueError("Set the timeout on http_client instead of passing both.")
        if timeout is _DEFAULT_TIMEOUT:
            timeout = DEFAULT_TIMEOUT
        self._owns_http = http_client is None
        self._http = http_client if http_client is not None else httpx.Client(timeout=timeout)

    def __repr__(self) -> str:
        # Never the key.
        return f"Client({str(self.base_url)!r})"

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
        body = _without_none(question=question, top_k=top_k, doc_ids=doc_ids, mode=mode)
        return _parse(_answer, self._request("POST", "query", json=body))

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
        if isinstance(file, str | os.PathLike):
            path = Path(file)
            with path.open("rb") as handle:
                return self._upload(handle, filename or path.name, wait)
        if isinstance(file, bytes | bytearray | memoryview):
            if not filename:
                raise ValueError("filename is required when uploading bytes.")
            return self._upload(bytes(file), filename, wait)
        name = filename or os.path.basename(getattr(file, "name", "") or "")
        if not name:
            raise ValueError("filename is required for a file object without a name.")
        return self._upload(file, name, wait)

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
        if timeout < 0 or interval <= 0:
            raise ValueError("timeout must be >= 0 and interval > 0.")
        job_id = job.id if isinstance(job, Job) else job
        deadline = time.monotonic() + timeout
        while True:
            current = self.job(job_id)
            if current.status in ("succeeded", "failed"):
                return current
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise JobTimeoutError(current, timeout)
            time.sleep(min(interval, remaining))

    def _upload(self, data: bytes | IO[bytes], filename: str, wait: bool) -> DocumentInfo | Job:
        # File objects are streamed in the multipart body rather than read into memory.
        content_type = mimetypes.guess_type(filename)[0] or "application/octet-stream"
        response = self._request(
            "POST",
            "documents",
            params={"wait": "true" if wait else "false"},
            files={"file": (filename, data, content_type)},
        )
        return _document_or_job(response)

    def _request(self, method: str, path: str, **kwargs: Any) -> httpx.Response:
        url = self.base_url.join(path)
        try:
            response = self._http.request(method, url, headers=self._headers, **kwargs)
        except httpx.TimeoutException as exc:
            raise APIConnectionError(f"{method} {url} timed out.") from exc
        except httpx.TransportError as exc:
            raise APIConnectionError(f"Could not reach {url}: {exc}") from exc
        # Redirects are not followed (httpx's default), so a 3xx is an error too: treating it
        # as success would, for example, report a DELETE that never reached the server.
        if not response.is_success:
            raise _api_error(response)
        return response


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
        # Usually a base_url that points at something other than citerag.
        raise APIError(
            response.status_code,
            f"Unexpected response from {response.request.url}: {exc.error_count()} "
            "validation error(s). Is base_url a citerag server?",
            request_id=response.headers.get(REQUEST_ID_HEADER),
        ) from exc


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
