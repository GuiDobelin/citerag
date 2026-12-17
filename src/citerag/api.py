import hmac
import json
import logging
import mimetypes
import threading
from collections.abc import AsyncIterator, Callable, Iterable, Iterator
from contextlib import asynccontextmanager
from functools import lru_cache
from itertools import chain
from pathlib import Path

import anyio
from fastapi import (
    APIRouter,
    Depends,
    FastAPI,
    File,
    HTTPException,
    Query,
    Request,
    UploadFile,
)
from fastapi.responses import JSONResponse, RedirectResponse, StreamingResponse
from fastapi.security import APIKeyHeader, HTTPAuthorizationCredentials, HTTPBearer
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool
from starlette.responses import Response
from starlette.types import Receive, Scope, Send

from citerag import __version__
from citerag.auth import DEFAULT_TENANT, KeyRing
from citerag.config import Settings
from citerag.fetch import BlockedURLError, ResponseTooLargeError, URLFetchError
from citerag.jobs import (
    Job,
    JobKind,
    JobManager,
    JobManagerClosedError,
    JobStatus,
    QueueFullError,
    TenantQueueFullError,
)
from citerag.llm import GenerationError
from citerag.loaders import UnsupportedFileError
from citerag.logs import RequestIdMiddleware, configure_logging
from citerag.metrics import CONTENT_TYPE, Metrics, MetricsMiddleware
from citerag.models import Answer, DocumentInfo, Done, RetrievalMode, StreamEvent
from citerag.pipeline import RAG
from citerag.tenants import RAGRegistry

logger = logging.getLogger(__name__)

SSE_HEADERS = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}

STREAM_DESCRIPTION = """Same body as `POST /query`, but the answer is streamed as
[Server-Sent Events](https://html.spec.whatwg.org/multipage/server-sent-events.html):

- `delta`: `{"text": "..."}`, a piece of the answer, in order.
- `citation`: `{"index": 1, "citation": {...}}`, a source cited for the first time.
- `done`: the complete answer, same shape as the `POST /query` response. Always last on success.
- `error`: `{"detail": "..."}`, sent instead of `done` if generation fails mid-stream.

Errors before the first event return a normal HTTP error (502 for generation failures).
"""


def sse_frame(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def sse_events(events: Iterable[StreamEvent]) -> Iterator[str]:
    """Encode stream events as SSE frames, ending with `done` or `error`. Errors become an
    `error` frame, because the response status (200) has already been sent when they happen."""
    try:
        for event in events:
            if isinstance(event, Done):
                yield sse_frame("done", event.answer.model_dump(mode="json"))
                return
            yield sse_frame(event.type, event.model_dump(mode="json", exclude={"type"}))
        logger.error("Answer stream ended without a Done event")
        yield sse_frame("error", {"detail": "The answer stream ended unexpectedly."})
    except GenerationError as exc:
        yield sse_frame("error", {"detail": str(exc)})
    except Exception:
        logger.exception("Unexpected error while streaming an answer")
        yield sse_frame("error", {"detail": "Internal server error."})


class AnswerStreamResponse(StreamingResponse):
    """An SSE response that closes the answer stream `events` once the response is over:
    sent in full, failed, or abandoned by the client, whichever way the server reports a
    disconnect (cancellation, or `ClientDisconnect` on ASGI 2.4 servers).

    Closing it here, in the request's own task, ends the model call at once and logs the
    `query` event with the request id, instead of whenever the generator is collected. The
    close runs in a worker thread, since it may close an HTTP connection to the model API.
    """

    def __init__(self, frames: Iterator[str], events: Iterator[StreamEvent]) -> None:
        super().__init__(frames, media_type="text/event-stream", headers=SSE_HEADERS)
        self.events = events

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            close = getattr(self.events, "close", None)
            if callable(close):
                with anyio.CancelScope(shield=True):
                    await run_in_threadpool(close)


WAIT_DESCRIPTION = (
    "Ingest before responding (201 with the document). With `false`, respond at once with "
    "202 and a job to poll at `GET /jobs/{id}`; errors found while ingesting are reported in "
    "the job instead of as an HTTP status."
)


class URLRequest(BaseModel):
    url: str = Field(
        min_length=1,
        max_length=2048,
        description="An http(s) URL of a web page or a PDF, DOCX, text or Markdown file.",
        examples=["https://example.com/guide"],
    )
    wait: bool = Field(
        default=True,
        description=WAIT_DESCRIPTION
        + " Checks that need no network (scheme, syntax) still fail with 400 right away.",
    )


class ErrorResponse(BaseModel):
    detail: str


def _error(description: str) -> dict:
    return {"model": ErrorResponse, "description": description}


URL_ERRORS = {
    400: _error("Invalid URL, or one that resolves to a private or internal address."),
    413: _error("The response is larger than `CITERAG_MAX_UPLOAD_MB`."),
    415: _error("The content type is not a supported document format."),
    # Listing 422 replaces FastAPI's default validation error response, so name both shapes.
    422: {
        "description": "Invalid request body, or a document with no extractable text.",
        "content": {
            "application/json": {
                "schema": {
                    "anyOf": [
                        {"$ref": "#/components/schemas/HTTPValidationError"},
                        {"$ref": "#/components/schemas/ErrorResponse"},
                    ]
                }
            }
        },
    },
    502: _error("The URL could not be fetched (network error, timeout or error status)."),
}


JOB_RESPONSES = {
    202: {
        "model": Job,
        "description": "Accepted (`wait=false`): the document is ingested in the background. "
        "Poll the job at the `Location` header until its status is `succeeded` or `failed`.",
        "headers": {"Location": {"description": "URL of the job.", "schema": {"type": "string"}}},
    },
    429: _error("The caller's tenant has too many ingestion jobs pending."),
    503: _error("Too many ingestion jobs are pending, or the server is shutting down."),
}


class QueryRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    top_k: int | None = Field(default=None, ge=1, le=50)
    doc_ids: list[str] | None = Field(
        default=None, description="Restrict the search to these documents."
    )
    mode: RetrievalMode | None = Field(
        default=None,
        description="Retrieval mode for this query; defaults to the server setting.",
    )


@lru_cache
def get_settings() -> Settings:
    return Settings()


@lru_cache
def get_keyring() -> KeyRing:
    return KeyRing.parse(get_settings().api_keys.get_secret_value())


bearer_scheme = HTTPBearer(auto_error=False, description="`Authorization: Bearer <key>`.")
api_key_scheme = APIKeyHeader(
    name="X-API-Key", auto_error=False, description="The key in an `X-API-Key` header."
)


def get_tenant(
    bearer: HTTPAuthorizationCredentials | None = Depends(bearer_scheme),
    api_key: str | None = Depends(api_key_scheme),
    keyring: KeyRing = Depends(get_keyring),
) -> str:
    """The tenant of the request's API key, or the default tenant when no keys are
    configured. A Bearer token takes precedence over `X-API-Key`."""
    if not keyring.enabled:
        return DEFAULT_TENANT
    key = bearer.credentials if bearer is not None else api_key
    if not key:
        raise HTTPException(401, "Missing API key.", headers={"WWW-Authenticate": "Bearer"})
    tenant = keyring.tenant_for(key)
    if tenant is None:
        raise HTTPException(401, "Invalid API key.", headers={"WWW-Authenticate": "Bearer"})
    return tenant


_registry: RAGRegistry | None = None
# Locked rather than `lru_cache`d, like the job manager below: two registries built by racing
# first requests would load the models twice and could hand out two RAGs for one index.
_registry_lock = threading.Lock()


def get_registry() -> RAGRegistry:
    """The process-wide registry of per-tenant RAGs, created on first use."""
    global _registry
    with _registry_lock:
        if _registry is None:
            _registry = RAGRegistry.from_settings(get_settings())
        return _registry


def get_rag(
    tenant: str = Depends(get_tenant), registry: RAGRegistry = Depends(get_registry)
) -> RAG:
    """The RAG over the calling tenant's own index."""
    return registry.get(tenant)


_job_manager: JobManager | None = None
# `lru_cache` may build two instances when requests race on the first call, and a job
# submitted to the one that isn't kept could never be found again, so use a lock instead.
_job_manager_lock = threading.Lock()


def get_job_manager() -> JobManager:
    """The process-wide job manager, created on first use."""
    global _job_manager
    with _job_manager_lock:
        if _job_manager is None:
            _job_manager = JobManager.from_settings(get_settings())
        return _job_manager


def close_job_manager() -> None:
    """Shut down the job manager if one was created; the next use creates a new one."""
    global _job_manager
    with _job_manager_lock:
        manager, _job_manager = _job_manager, None
    if manager is not None:
        # Queued jobs are marked failed and the server stops at once; the interpreter still
        # lets jobs that are already running finish before the process exits.
        manager.shutdown(wait=False)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings = app.dependency_overrides.get(get_settings, get_settings)()
    configure_logging(settings.log_level, settings.log_format)
    # Parse the API keys now, so a malformed CITERAG_API_KEYS stops the server at startup
    # instead of failing every request.
    keyring = app.dependency_overrides.get(get_keyring, get_keyring)()
    if not keyring.enabled:
        logger.warning("CITERAG_API_KEYS is not set: the API does not require authentication.")
    elif getattr(app.state, "metrics", None) and not settings.metrics_token.get_secret_value():
        logger.warning(
            "GET /metrics needs no credentials: set CITERAG_METRICS_TOKEN, or keep the endpoint"
            " off the public network."
        )
    yield
    close_job_manager()


def submit_job(
    request: Request,
    jobs: JobManager,
    tenant: str,
    kind: JobKind,
    source: str,
    fn: Callable[[], DocumentInfo],
) -> JSONResponse:
    """Queue an ingestion job of `tenant` and return the 202 response that points at it."""
    try:
        job = jobs.submit(kind, source, fn, tenant)
    except TenantQueueFullError as exc:
        # The caller's own quota, not the server's capacity: 429 rather than 503.
        raise HTTPException(429, str(exc), headers={"Retry-After": "5"}) from exc
    except QueueFullError as exc:
        raise HTTPException(503, str(exc), headers={"Retry-After": "5"}) from exc
    except JobManagerClosedError as exc:
        raise HTTPException(503, "The server is shutting down.") from exc
    # A path rather than an absolute URL: behind a proxy, the scheme and host this process
    # sees may not be the ones the client used.
    root = request.scope.get("root_path", "").rstrip("/")
    location = root + request.app.url_path_for("get_job", job_id=job.id)
    return JSONResponse(
        job.model_dump(mode="json"), status_code=202, headers={"Location": location}
    )


def ingest_logged(rag: RAG, url: str) -> DocumentInfo:
    """`rag.ingest_url` for a background job, logging upstream failures like the 502 path."""
    try:
        return rag.ingest_url(url)
    except (BlockedURLError, ResponseTooLargeError):
        raise
    except URLFetchError as exc:
        logger.warning("Could not fetch %r: %s", url, exc)
        raise


UI_DIR = Path(__file__).parent / "ui"

# The UI only loads its own files and talks to its own origin. Answers and quotes come from
# documents and the model, so the page renders them as text; the policy is the second line.
UI_HEADERS = {
    "Content-Security-Policy": (
        "default-src 'none'; script-src 'self'; style-src 'self'; connect-src 'self'; "
        "img-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'"
    ),
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
    # Revalidate (cheaply, by ETag) so an upgraded server never runs with stale scripts.
    "Cache-Control": "no-cache",
}

# Some systems map .js to text/plain, which browsers refuse to run as a module.
mimetypes.add_type("text/javascript", ".js")


class UIFiles(StaticFiles):
    """The web UI's static files, served with `UI_HEADERS`."""

    async def get_response(self, path: str, scope: Scope) -> Response:
        response = await super().get_response(path, scope)
        response.headers.update(UI_HEADERS)
        return response


def check_metrics_token(
    bearer: HTTPAuthorizationCredentials | None = Depends(bearer_scheme),
    settings: Settings = Depends(get_settings),
) -> None:
    """Require `Authorization: Bearer <CITERAG_METRICS_TOKEN>` when that token is set. API
    keys don't grant access: metrics cover every tenant."""
    expected = settings.metrics_token.get_secret_value()
    if not expected:
        return
    given = bearer.credentials if bearer is not None else ""
    if not hmac.compare_digest(given.encode(), expected.encode()):
        raise HTTPException(401, "Invalid metrics token.", headers={"WWW-Authenticate": "Bearer"})


def create_app(ui: bool | None = None, metrics: bool | Metrics | None = None) -> FastAPI:
    """Build the API. `ui` serves the web UI at /ui; it defaults to `CITERAG_UI`. `metrics`
    serves Prometheus metrics at /metrics, recorded in a new `Metrics` (or the one given); it
    defaults to `CITERAG_METRICS`."""
    app = FastAPI(
        title="citerag",
        version=__version__,
        description="Ask questions about your documents and get answers with verifiable citations.",
        lifespan=lifespan,
    )

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok", "version": __version__}

    # Every route below needs an API key when CITERAG_API_KEYS is set; /health stays open.
    api = APIRouter(
        dependencies=[Depends(get_tenant)],
        responses={401: _error("Missing or invalid API key.")},
    )

    @api.get("/jobs", response_model=list[Job])
    def list_jobs(
        status: JobStatus | None = None,
        tenant: str = Depends(get_tenant),
        job_manager: JobManager = Depends(get_job_manager),
    ) -> list[Job]:
        """The caller's ingestion jobs, newest first."""
        return job_manager.list(status, tenant)

    @api.get("/jobs/{job_id}", response_model=Job, responses={404: _error("Unknown job.")})
    def get_job(
        job_id: str,
        tenant: str = Depends(get_tenant),
        job_manager: JobManager = Depends(get_job_manager),
    ) -> Job:
        """The status of one of the caller's ingestion jobs. Finished jobs are kept for
        `CITERAG_JOB_TTL` seconds and only in the memory of the server process that accepted
        them."""
        # Another tenant's job is a 404 like an unknown one, so job ids can't be probed.
        job = job_manager.get(job_id, tenant)
        if job is None:
            raise HTTPException(404, "Job not found or expired.")
        return job

    @api.post("/documents", response_model=DocumentInfo, status_code=201, responses=JOB_RESPONSES)
    def upload(
        request: Request,
        file: UploadFile = File(...),
        wait: bool = Query(True, description=WAIT_DESCRIPTION),
        rag: RAG = Depends(get_rag),
        tenant: str = Depends(get_tenant),
        settings: Settings = Depends(get_settings),
        job_manager: JobManager = Depends(get_job_manager),
    ) -> DocumentInfo | JSONResponse:
        limit = settings.max_upload_mb * 1024 * 1024
        data = file.file.read(limit + 1)
        if len(data) > limit:
            raise HTTPException(413, f"File exceeds {settings.max_upload_mb} MB.")
        filename = file.filename or "upload.txt"
        if not wait:
            return submit_job(
                request, job_manager, tenant, "file", filename, lambda: rag.ingest(filename, data)
            )
        try:
            return rag.ingest(filename, data)
        except UnsupportedFileError as exc:
            raise HTTPException(415, str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc

    @api.post(
        "/documents/url",
        response_model=DocumentInfo,
        status_code=201,
        responses={**URL_ERRORS, **JOB_RESPONSES},
        summary="Ingest a URL",
    )
    def ingest_url(
        request: Request,
        body: URLRequest,
        wait: bool | None = Query(
            None, description="Same as `wait` in the body, which it overrides when given."
        ),
        rag: RAG = Depends(get_rag),
        tenant: str = Depends(get_tenant),
        job_manager: JobManager = Depends(get_job_manager),
    ) -> DocumentInfo | JSONResponse:
        """Download a web page or document and index it. The final URL, after redirects,
        becomes the document's `source`. Private and internal addresses are refused unless
        `CITERAG_ALLOW_PRIVATE_URLS=true`.

        With `"wait": false`, fetch errors (blocked address, too large, error status,
        timeout) are reported in the job with the same message as the 4xx/5xx detail."""
        # Uploads take `wait` as a query parameter, so accept it here too rather than silently
        # running synchronously for a client that sends it the same way.
        if not (body.wait if wait is None else wait):
            try:
                rag.fetcher.validate(body.url)
            except BlockedURLError as exc:
                raise HTTPException(400, str(exc)) from exc
            url = body.url.strip()
            return submit_job(
                request, job_manager, tenant, "url", url, lambda: ingest_logged(rag, url)
            )
        try:
            return rag.ingest_url(body.url)
        # The URL errors subclass ValueError, so they must be caught before the generic 422.
        except BlockedURLError as exc:
            raise HTTPException(400, str(exc)) from exc
        except ResponseTooLargeError as exc:
            raise HTTPException(413, str(exc)) from exc
        except URLFetchError as exc:
            logger.warning("Could not fetch %r: %s", body.url, exc)
            raise HTTPException(502, str(exc)) from exc
        except UnsupportedFileError as exc:
            raise HTTPException(415, str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc

    @api.get("/documents", response_model=list[DocumentInfo])
    def list_documents(rag: RAG = Depends(get_rag)) -> list[DocumentInfo]:
        return rag.documents()

    @api.delete("/documents/{doc_id}", status_code=204)
    def delete_document(doc_id: str, rag: RAG = Depends(get_rag)) -> None:
        if not rag.delete(doc_id):
            raise HTTPException(404, "Document not found.")

    @api.post("/query", response_model=Answer)
    def query(body: QueryRequest, rag: RAG = Depends(get_rag)) -> Answer:
        try:
            return rag.ask(body.question, body.top_k, body.doc_ids, body.mode)
        except GenerationError as exc:
            raise HTTPException(502, str(exc)) from exc

    @api.post(
        "/query/stream",
        response_class=StreamingResponse,
        description=STREAM_DESCRIPTION,
        responses={200: {"content": {"text/event-stream": {}}}},
    )
    def query_stream(body: QueryRequest, rag: RAG = Depends(get_rag)) -> StreamingResponse:
        # Retrieval and the first event run before the response starts, so errors that
        # happen up front (bad credentials, rate limits) still get a 502 like POST /query.
        events = rag.ask_stream(body.question, body.top_k, body.doc_ids, body.mode)
        try:
            first = [next(events)]
        except StopIteration:
            first = []
        except GenerationError as exc:
            raise HTTPException(502, str(exc)) from exc
        return AnswerStreamResponse(sse_events(chain(first, events)), events)

    app.include_router(api)
    app.add_middleware(RequestIdMiddleware)

    settings = get_settings()
    if metrics is None:
        metrics = settings.metrics
    if metrics is True:
        metrics = Metrics(tenant_label=settings.metrics_tenant_label)
    if isinstance(metrics, Metrics):
        app.state.metrics = registry = metrics

        @app.get("/metrics", include_in_schema=False, dependencies=[Depends(check_metrics_token)])
        def prometheus_metrics(job_manager: JobManager = Depends(get_job_manager)) -> Response:
            registry.set_jobs(job_manager.counts())
            return Response(registry.render(), media_type=CONTENT_TYPE)

        # Outermost, so it times the whole request and sees the final status.
        app.add_middleware(MetricsMiddleware, metrics=registry)

    if settings.ui if ui is None else ui:

        @app.get("/", include_in_schema=False)
        def root(request: Request) -> RedirectResponse:
            # A path under the proxy prefix, like the job `Location`: a relative "ui/" would
            # leave the prefix when the client asks for "/prefix" without a trailing slash.
            return RedirectResponse(request.scope.get("root_path", "").rstrip("/") + "/ui/")

        app.mount("/ui", UIFiles(directory=UI_DIR, html=True), name="ui")
    return app


app = create_app()
