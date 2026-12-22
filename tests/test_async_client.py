"""`AsyncClient`, against the real app through `httpx.ASGITransport`: no sockets, no model."""

import io

import httpx
import pytest
from conftest import BERLIN, LISBON, HeldExecutor, InlineExecutor
from test_api_stream import FailingGenerator, UpFrontFailingGenerator
from test_client import KEY, make_app
from test_client_stream import DONE, Body

from citerag import __version__
from citerag.auth import KeyRing
from citerag.client import (
    APIConnectionError,
    APIError,
    AsyncClient,
    AuthenticationError,
    JobTimeoutError,
    NotFoundError,
    StreamError,
)
from citerag.jobs import Job, JobManager
from citerag.llm import GenerationError
from citerag.models import Answer, CitationEvent, DocumentInfo, Done, TextDelta

pytestmark = pytest.mark.anyio


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture
def inline_jobs():
    manager = JobManager(executor=InlineExecutor())
    yield manager
    manager.shutdown()


def asgi(app) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app))


@pytest.fixture
async def api(rag, inline_jobs):
    async with AsyncClient("http://testserver", http_client=asgi(make_app(rag, inline_jobs))) as c:
        yield c


class AsyncBody(httpx.AsyncByteStream):
    """`Body` for async transports."""

    def __init__(self, body: Body) -> None:
        self.body = body

    async def __aiter__(self):
        for chunk in self.body:
            yield chunk

    async def aclose(self) -> None:
        self.body.close()


def scripted(body: Body) -> AsyncClient:
    def handler(request: httpx.Request) -> httpx.Response:
        stream = AsyncBody(body)
        return httpx.Response(200, headers={"Content-Type": "text/event-stream"}, stream=stream)

    return AsyncClient(
        "http://citerag.test", http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler))
    )


async def test_health(api):
    assert await api.health() == {"status": "ok", "version": __version__}


async def test_upload_query_list_delete(api, tmp_path):
    path = tmp_path / "lisbon.txt"
    path.write_text(LISBON)
    doc = await api.upload(path)
    assert isinstance(doc, DocumentInfo) and doc.source == "lisbon.txt"
    assert (await api.upload(io.BytesIO(BERLIN.encode()), filename="berlin.txt")).chunks
    assert {d.source for d in await api.documents()} == {"lisbon.txt", "berlin.txt"}

    answer = await api.query("Where is Web Summit held?", top_k=1, doc_ids=[doc.doc_id])
    assert isinstance(answer, Answer)
    assert [c.doc_id for c in answer.citations] == [doc.doc_id]

    await api.delete_document(doc.doc_id)
    with pytest.raises(NotFoundError):
        await api.delete_document(doc.doc_id)


async def test_upload_needs_a_filename_for_bytes(api):
    with pytest.raises(ValueError, match="filename"):
        await api.upload(b"text")


async def test_stream(api):
    await api.upload(LISBON.encode(), filename="lisbon.txt")
    async with await api.query_stream("Where is Web Summit held?") as stream:
        events = [event async for event in stream]
    assert isinstance(events[-1], Done) and stream.answer == events[-1].answer
    text = "".join(e.text for e in events if isinstance(e, TextDelta))
    assert text == stream.answer.answer
    assert [e.citation for e in events if isinstance(e, CitationEvent)] == stream.answer.citations


async def test_stream_errors(api, rag):
    await api.upload(LISBON.encode(), filename="lisbon.txt")
    rag.generator = FailingGenerator(GenerationError("Claude is overloaded."))
    stream = await api.query_stream("Where is Web Summit held?")
    assert await anext(stream) == TextDelta(text="Partial ")
    with pytest.raises(StreamError, match="Claude is overloaded."):
        await anext(stream)

    rag.generator = UpFrontFailingGenerator()
    with pytest.raises(APIError) as info:
        await api.query_stream("q")
    assert info.value.status_code == 502


async def test_closing_a_stream_early_closes_the_response():
    body = Body(b'event: delta\ndata: {"text": "a"}\n\n', DONE.encode())
    async with await scripted(body).query_stream("q") as stream:
        assert await anext(stream) == TextDelta(text="a")
    assert body.closed and body.sent == 1
    assert [event async for event in stream] == []


async def test_a_stream_cut_short_is_a_connection_error():
    body = Body(b'event: delta\ndata: {"text": "a"}\n\n')
    with pytest.raises(APIConnectionError, match="ended before"):
        [event async for event in await scripted(body).query_stream("q")]
    assert body.closed


async def test_background_upload_and_wait(rag):
    executor = HeldExecutor()
    manager = JobManager(executor=executor)
    async with AsyncClient("http://testserver", http_client=asgi(make_app(rag, manager))) as api:
        job = await api.upload(LISBON.encode(), filename="lisbon.txt", wait=False)
        assert isinstance(job, Job) and job.status == "queued"
        assert [j.id for j in await api.jobs("queued")] == [job.id]
        with pytest.raises(JobTimeoutError):
            await api.wait_for_job(job, timeout=0.05, interval=0.01)
        executor.run_all()
        assert (await api.wait_for_job(job.id, interval=0.01)).status == "succeeded"
        assert (await api.job(job.id)).result.source == "lisbon.txt"
    manager.shutdown()


async def test_api_key_is_required_and_sent(rag, inline_jobs):
    app = make_app(rag, inline_jobs, KeyRing.parse(f"acme:{KEY}"))
    async with AsyncClient("http://testserver", http_client=asgi(app)) as anonymous:
        with pytest.raises(AuthenticationError):
            await anonymous.documents()
    async with AsyncClient("http://testserver", api_key=KEY, http_client=asgi(app)) as api:
        assert await api.documents() == []


async def test_transport_errors_are_wrapped():
    def handler(request):
        raise httpx.ConnectError("refused")

    transport = httpx.MockTransport(handler)
    async with AsyncClient(
        "http://citerag.test", http_client=httpx.AsyncClient(transport=transport)
    ) as api:
        with pytest.raises(APIConnectionError, match="refused"):
            await api.health()


async def test_repr_and_ownership_of_the_http_client():
    own = httpx.AsyncClient()
    async with AsyncClient("http://citerag.test", api_key=KEY, http_client=own) as api:
        assert repr(api) == "AsyncClient('http://citerag.test/')"
    assert not own.is_closed
    await own.aclose()

    api = AsyncClient("http://citerag.test")
    await api.aclose()
    assert api._http.is_closed
