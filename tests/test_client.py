"""The Python client, against the real API in process: no sockets, no model calls."""

import io
import json

import httpx
import pytest
from conftest import BERLIN, LISBON, HeldExecutor, InlineExecutor, make_fetcher
from fastapi import FastAPI
from fastapi.testclient import TestClient

from citerag import __version__
from citerag.api import create_app, get_job_manager, get_keyring, get_rag
from citerag.auth import KeyRing
from citerag.client import (
    APIConnectionError,
    APIError,
    AuthenticationError,
    CiteragError,
    Client,
    JobTimeoutError,
    NotFoundError,
    RateLimitError,
    ServiceUnavailableError,
)
from citerag.jobs import Job, JobManager
from citerag.models import Answer, DocumentInfo

KEY = "acme-key-0123456789abcdef"


def make_app(rag, jobs: JobManager, keyring: KeyRing | None = None) -> FastAPI:
    app = create_app(ui=False, metrics=False)
    app.dependency_overrides[get_rag] = lambda: rag
    app.dependency_overrides[get_job_manager] = lambda: jobs
    app.dependency_overrides[get_keyring] = lambda: keyring or KeyRing()
    return app


def in_process(app: FastAPI) -> httpx.Client:
    """An `httpx.Client` whose requests are served by `app` in process.

    Starlette's `TestClient` may be built on `httpx2` rather than `httpx`, so it can't be
    handed to `Client` directly: each request is replayed through it instead.
    """
    # Not following redirects, so the client sees them as a real server would send them.
    test_client = TestClient(app, follow_redirects=False)

    def handler(request: httpx.Request) -> httpx.Response:
        headers = [(k, v) for k, v in request.headers.multi_items() if k.lower() != "host"]
        served = test_client.request(
            request.method, str(request.url), headers=headers, content=request.content
        )
        return httpx.Response(
            served.status_code, headers=served.headers.multi_items(), content=served.content
        )

    return httpx.Client(transport=httpx.MockTransport(handler))


@pytest.fixture
def inline_jobs():
    manager = JobManager(executor=InlineExecutor())
    yield manager
    manager.shutdown()


@pytest.fixture
def api(rag, inline_jobs):
    """A `Client` talking to the app through Starlette's in-process transport."""
    with Client("http://testserver", http_client=in_process(make_app(rag, inline_jobs))) as c:
        yield c


def mock_client(handler, **kwargs) -> Client:
    return Client(
        "http://citerag.test",
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
        **kwargs,
    )


def test_health(api):
    assert api.health() == {"status": "ok", "version": __version__}


def test_upload_query_list_delete(api, tmp_path):
    path = tmp_path / "lisbon.txt"
    path.write_text(LISBON)

    doc = api.upload(path)
    assert isinstance(doc, DocumentInfo)
    assert doc.source == "lisbon.txt"
    assert [d.doc_id for d in api.documents()] == [doc.doc_id]

    answer = api.query("Where is Web Summit held?")
    assert isinstance(answer, Answer)
    assert answer.citations[0].doc_id == doc.doc_id

    api.delete_document(doc.doc_id)
    assert api.documents() == []
    with pytest.raises(NotFoundError) as info:
        api.delete_document(doc.doc_id)
    assert info.value.status_code == 404
    assert info.value.detail == "Document not found."


def test_upload_accepts_bytes_and_file_objects(api, tmp_path):
    assert api.upload(LISBON.encode(), filename="lisbon.txt").source == "lisbon.txt"

    path = tmp_path / "berlin.md"
    path.write_text(BERLIN)
    with path.open("rb") as handle:
        assert api.upload(handle).source == "berlin.md"

    renamed = api.upload(io.BytesIO(BERLIN.encode()), filename="renamed.txt")
    assert renamed.source == "renamed.txt"


def test_upload_needs_a_filename_for_anonymous_data(api):
    with pytest.raises(ValueError, match="filename is required"):
        api.upload(b"text")
    with pytest.raises(ValueError, match="filename is required"):
        api.upload(io.BytesIO(b"text"))


def test_query_options_are_sent_and_none_is_left_out(api):
    lisbon = api.upload(LISBON.encode(), filename="lisbon.txt")
    api.upload(BERLIN.encode(), filename="berlin.txt")

    answer = api.query("Which city is a capital?", top_k=1, doc_ids=[lisbon.doc_id], mode="keyword")

    assert {c.source for c in answer.citations} == {"lisbon.txt"}


def test_query_sends_only_given_fields():
    bodies = []

    def handler(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        return httpx.Response(200, json={"answer": "a", "citations": [], "model": "m"})

    mock_client(handler).query("q", top_k=2)

    assert bodies == [{"question": "q", "top_k": 2}]


def test_validation_errors_are_readable(api):
    with pytest.raises(APIError) as info:
        api.query("")

    assert info.value.status_code == 422
    assert "question" in info.value.detail
    assert "at least 1 character" in info.value.detail


def test_unsupported_file_is_a_415(api):
    with pytest.raises(APIError, match="415") as info:
        api.upload(b"\x89PNG", filename="photo.png")
    assert type(info.value) is APIError


def test_background_upload_returns_the_job_and_can_be_awaited(api):
    job = api.upload(LISBON.encode(), filename="lisbon.txt", wait=False)

    assert isinstance(job, Job)
    finished = api.wait_for_job(job)
    assert finished.status == "succeeded"
    assert finished.result.source == "lisbon.txt"
    assert api.job(job.id) == finished
    assert [j.id for j in api.jobs()] == [job.id]
    assert api.jobs(status="failed") == []


def test_a_failed_job_is_returned_with_its_error(api):
    job = api.upload(b"\x89PNG", filename="photo.png", wait=False)

    finished = api.wait_for_job(job.id)

    assert finished.status == "failed"
    assert finished.error


def test_wait_for_job_times_out(rag):
    executor = HeldExecutor()
    jobs = JobManager(executor=executor)
    api = Client("http://testserver", http_client=in_process(make_app(rag, jobs)))
    job = api.upload(LISBON.encode(), filename="lisbon.txt", wait=False)

    with pytest.raises(JobTimeoutError) as info:
        api.wait_for_job(job, timeout=0.05, interval=0.01)

    assert isinstance(info.value, TimeoutError)
    assert info.value.job.status == "queued"
    executor.run_all()
    assert api.wait_for_job(job, timeout=0).status == "succeeded"


@pytest.mark.parametrize(("timeout", "interval"), [(-1, 0.5), (1, 0), (1, -1)])
def test_wait_for_job_rejects_bad_arguments(api, timeout, interval):
    with pytest.raises(ValueError):
        api.wait_for_job("abc", timeout=timeout, interval=interval)


def test_unknown_job_is_not_found(api):
    with pytest.raises(NotFoundError, match="Job not found"):
        api.job("does-not-exist")


def test_ids_cannot_escape_their_path_segment():
    paths = []

    def handler(request: httpx.Request) -> httpx.Response:
        paths.append(request.url.raw_path.decode())
        return httpx.Response(204)

    client = mock_client(handler)
    client.delete_document("../jobs?x=1#y")

    assert paths == ["/documents/..%2Fjobs%3Fx%3D1%23y"]
    with pytest.raises(ValueError):
        client.delete_document("")


def test_ingest_url(rag, inline_jobs):
    def page(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, headers={"content-type": "text/plain"}, text=LISBON)

    rag.fetcher = make_fetcher(page)
    api = Client("http://testserver", http_client=in_process(make_app(rag, inline_jobs)))

    doc = api.ingest_url("https://example.com/lisbon.txt")
    assert doc.source == "https://example.com/lisbon.txt"

    job = api.ingest_url("https://example.com/again.txt", wait=False)
    assert isinstance(job, Job)
    assert api.wait_for_job(job).status == "succeeded"


def test_api_key_is_sent_as_bearer(rag, inline_jobs):
    app = make_app(rag, inline_jobs, KeyRing.parse(f"acme:{KEY}"))

    with pytest.raises(AuthenticationError) as info:
        Client("http://testserver", http_client=in_process(app)).documents()
    assert info.value.detail == "Missing API key."

    with pytest.raises(AuthenticationError, match="Invalid API key"):
        Client("http://testserver", "wrong-key", http_client=in_process(app)).documents()

    assert Client("http://testserver", KEY, http_client=in_process(app)).documents() == []


def test_the_key_never_appears_in_repr():
    assert KEY not in repr(Client("http://localhost:8000", KEY))


def test_empty_api_key_is_rejected():
    with pytest.raises(ValueError, match="api_key is empty"):
        Client(api_key="  ")


@pytest.mark.parametrize("url", ["localhost:8000", "ftp://example.com", "http://", "/api"])
def test_base_url_must_be_http(url):
    with pytest.raises(ValueError, match="base_url"):
        Client(url)


@pytest.mark.parametrize("prefix", ["http://testserver/citerag", "http://testserver/citerag/"])
def test_base_url_with_a_path_prefix(rag, inline_jobs, prefix):
    proxy = FastAPI()
    proxy.mount("/citerag", make_app(rag, inline_jobs))
    api = Client(prefix, http_client=in_process(proxy))

    assert api.health()["status"] == "ok"
    assert api.upload(LISBON.encode(), filename="lisbon.txt").source == "lisbon.txt"
    assert len(api.documents()) == 1


def test_queue_limits_map_to_typed_errors_with_retry_after(rag):
    tenant_capped = JobManager(executor=HeldExecutor(), max_pending_per_tenant=1)
    api = Client("http://testserver", http_client=in_process(make_app(rag, tenant_capped)))
    api.upload(LISBON.encode(), filename="a.txt", wait=False)
    with pytest.raises(RateLimitError) as info:
        api.upload(LISBON.encode(), filename="b.txt", wait=False)
    assert info.value.retry_after == 5

    full = JobManager(executor=HeldExecutor(), max_pending=1)
    api = Client("http://testserver", http_client=in_process(make_app(rag, full)))
    api.upload(LISBON.encode(), filename="a.txt", wait=False)
    with pytest.raises(ServiceUnavailableError) as info:
        api.upload(LISBON.encode(), filename="b.txt", wait=False)
    assert info.value.retry_after == 5


def test_errors_carry_the_request_id(api):
    with pytest.raises(NotFoundError) as info:
        api.job("missing")

    assert info.value.request_id
    assert info.value.request_id in str(info.value)


@pytest.mark.parametrize(
    ("response", "detail"),
    [
        (httpx.Response(500, text="Internal Server Error"), "Internal Server Error"),
        (httpx.Response(502, html="<h1>Bad gateway</h1>" + "x" * 600), "<h1>Bad gateway</h1>"),
        (httpx.Response(500), "Internal Server Error"),
        (httpx.Response(400, json={"detail": ""}), '{"detail":""}'),
        (httpx.Response(400, json=["not", "a", "dict"]), '["not","a","dict"]'),
    ],
)
def test_non_citerag_error_bodies(response, detail):
    with pytest.raises(APIError) as info:
        mock_client(lambda request: response).documents()

    assert info.value.detail.startswith(detail)
    assert len(info.value.detail) <= 501


def test_unexpected_success_body_is_an_api_error():
    client = mock_client(lambda request: httpx.Response(200, html="<html>login</html>"))

    with pytest.raises(APIError, match="Is base_url a citerag server"):
        client.documents()


@pytest.mark.parametrize("value", ["abc", "-1", "nan", "inf", "Wed, 21 Oct 2026 07:28:00 GMT"])
def test_unusable_retry_after_is_ignored(value):
    client = mock_client(lambda request: httpx.Response(503, headers={"Retry-After": value}))

    with pytest.raises(ServiceUnavailableError) as info:
        client.documents()

    assert info.value.retry_after is None


@pytest.mark.parametrize("error", [httpx.ConnectError("refused"), httpx.ReadTimeout("slow")])
def test_transport_errors_are_wrapped(error):
    def handler(request: httpx.Request) -> httpx.Response:
        raise error

    with pytest.raises(APIConnectionError) as info:
        mock_client(handler).health()

    assert isinstance(info.value, CiteragError)
    assert info.value.__cause__ is error


def test_headers_and_user_agent():
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.headers)
        return httpx.Response(200, json={"status": "ok"})

    mock_client(handler, api_key=KEY, headers={"X-Trace": "1"}).health()

    assert seen[0]["authorization"] == f"Bearer {KEY}"
    assert seen[0]["x-trace"] == "1"
    assert seen[0]["user-agent"] == f"citerag-python/{__version__}"


def test_close_only_closes_its_own_http_client():
    own = Client()
    own.close()
    assert own._http.is_closed

    shared = httpx.Client()
    with Client(http_client=shared):
        pass
    assert not shared.is_closed
    shared.close()


def test_redirects_are_errors_not_successes():
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request.method)
        return httpx.Response(301, headers={"Location": "https://citerag.test/documents/x"})

    with pytest.raises(APIError) as info:
        mock_client(handler).delete_document("x")

    assert info.value.status_code == 301
    assert "https://citerag.test/documents/x" in info.value.detail
    assert calls == ["DELETE"]


def test_non_json_health_is_an_api_error():
    client = mock_client(lambda request: httpx.Response(200, html="<html>hello</html>"))

    with pytest.raises(APIError, match="Is base_url a citerag server"):
        client.health()


def test_timeout_belongs_to_the_http_client_when_one_is_given():
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.extensions["timeout"])
        return httpx.Response(200, json={"status": "ok"})

    http = httpx.Client(transport=httpx.MockTransport(handler), timeout=300)
    Client("http://citerag.test", http_client=http).health()
    assert seen[0]["read"] == 300

    with pytest.raises(ValueError, match="timeout"):
        Client(http_client=http, timeout=5)
    assert Client(timeout=5)._http.timeout.read == 5
    assert Client()._http.timeout.read == 60


def test_file_objects_are_streamed_not_read_up_front(api, tmp_path):
    class Tracking(io.BytesIO):
        read_sizes: list = []

        def read(self, size=-1):
            self.read_sizes.append(size)
            return super().read(size)

    handle = Tracking(LISBON.encode())

    assert api.upload(handle, filename="lisbon.txt").source == "lisbon.txt"
    assert -1 not in handle.read_sizes
