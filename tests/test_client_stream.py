"""`Client.query_stream`: against the real app in process, and against scripted SSE bodies."""

import httpx
import pytest
from conftest import LISBON, InlineExecutor
from test_api_stream import FailingGenerator, UpFrontFailingGenerator
from test_client import in_process, make_app

from citerag.client import APIConnectionError, APIError, Client, StreamError
from citerag.jobs import JobManager
from citerag.llm import GenerationError
from citerag.models import CitationEvent, Done, TextDelta

DONE = (
    'event: done\ndata: {"answer": "Lisbon. [1]", "model": "extractive", "citations": '
    '[{"chunk_id": "c", "doc_id": "d", "source": "lisbon.txt", "quote": "Lisbon"}]}\n\n'
)


@pytest.fixture
def inline_jobs():
    manager = JobManager(executor=InlineExecutor())
    yield manager
    manager.shutdown()


@pytest.fixture
def api(rag, inline_jobs):
    with Client("http://testserver", http_client=in_process(make_app(rag, inline_jobs))) as c:
        yield c


class Body(httpx.SyncByteStream):
    """A response body sent in the given chunks, that remembers being closed."""

    def __init__(self, *chunks: bytes | Exception) -> None:
        self.chunks = chunks
        self.sent = 0
        self.closed = False

    def __iter__(self):
        for chunk in self.chunks:
            if isinstance(chunk, Exception):
                raise chunk
            self.sent += 1
            yield chunk

    def close(self) -> None:
        self.closed = True


def scripted(body: Body, content_type: str = "text/event-stream") -> Client:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, headers={"Content-Type": content_type}, stream=body)

    return Client(
        "http://citerag.test", http_client=httpx.Client(transport=httpx.MockTransport(handler))
    )


def test_stream_yields_deltas_citations_and_the_final_answer(api):
    doc = api.upload(LISBON.encode(), filename="lisbon.txt")
    with api.query_stream("Where is Web Summit held?", top_k=2) as stream:
        events = list(stream)

    assert isinstance(events[-1], Done)
    assert sum(isinstance(e, Done) for e in events) == 1
    answer = events[-1].answer
    assert stream.answer == answer
    assert "".join(e.text for e in events if isinstance(e, TextDelta)) == answer.answer
    citations = [e for e in events if isinstance(e, CitationEvent)]
    assert [c.index for c in citations] == list(range(1, len(answer.citations) + 1))
    assert [c.citation for c in citations] == answer.citations
    assert answer.citations[0].doc_id == doc.doc_id


def test_stream_matches_the_non_streaming_answer(api):
    api.upload(LISBON.encode(), filename="lisbon.txt")
    with api.query_stream("Where is Web Summit held?") as stream:
        streamed = [e for e in stream if isinstance(e, Done)][0].answer
    assert streamed.answer == api.query("Where is Web Summit held?").answer


def test_a_mid_stream_error_event_raises_stream_error(api, rag):
    api.upload(LISBON.encode(), filename="lisbon.txt")
    rag.generator = FailingGenerator(GenerationError("Claude rate limit reached, retry later."))
    stream = api.query_stream("Where is Web Summit held?")
    assert next(stream) == TextDelta(text="Partial ")
    with pytest.raises(StreamError) as info:
        next(stream)
    assert info.value.status_code == 200
    assert info.value.detail == "Claude rate limit reached, retry later."
    assert info.value.request_id
    assert stream.answer is None
    assert stream.response.is_closed


def test_errors_before_the_first_event_are_raised_by_query_stream(api, rag):
    api.upload(LISBON.encode(), filename="lisbon.txt")
    rag.generator = UpFrontFailingGenerator()
    with pytest.raises(APIError) as info:
        api.query_stream("q")
    assert not isinstance(info.value, StreamError)
    assert info.value.status_code == 502
    assert info.value.detail == "Claude rejected the credentials."


def test_validation_errors_are_raised_before_streaming(api):
    with pytest.raises(APIError) as info:
        api.query_stream("q", top_k=0)
    assert info.value.status_code == 422
    assert "top_k" in info.value.detail


def test_closing_early_closes_the_response():
    body = Body(b'event: delta\ndata: {"text": "a"}\n\n', b'event: delta\ndata: {"text": "b"}\n\n')
    with scripted(body).query_stream("q") as stream:
        assert next(stream) == TextDelta(text="a")
    assert body.closed and body.sent == 1
    assert list(stream) == []


def test_close_before_reading_closes_the_response():
    body = Body(DONE.encode())
    stream = scripted(body).query_stream("q")
    stream.close()
    assert body.closed and body.sent == 0
    assert list(stream) == []


def test_the_response_is_closed_as_soon_as_done_arrives():
    body = Body(DONE.encode(), b"event: delta\ndata: {}\n\n")
    stream = scripted(body).query_stream("q")
    event = next(stream)
    assert isinstance(event, Done) and stream.answer == event.answer
    assert body.closed and body.sent == 1


def test_events_split_across_chunks_and_inside_utf8_characters():
    raw = ('event: delta\r\ndata: {"text": "Olá, "}\r\n\r\n' + DONE).encode()
    body = Body(*(raw[i : i + 1] for i in range(len(raw))))
    events = list(scripted(body).query_stream("q"))
    assert events[0] == TextDelta(text="Olá, ")
    assert isinstance(events[1], Done)


def test_unknown_events_and_comments_are_skipped():
    body = Body(b": ping\n\nevent: progress\ndata: 50%\n\n" + DONE.encode())
    assert [type(e) for e in scripted(body).query_stream("q")] == [Done]


def test_a_stream_that_ends_before_done_is_a_connection_error():
    body = Body(b'event: delta\ndata: {"text": "a"}\n\n', b"event: done\ndata: {")
    stream = scripted(body).query_stream("q")
    assert next(stream) == TextDelta(text="a")
    with pytest.raises(APIConnectionError, match="ended before the answer was complete"):
        next(stream)
    assert body.closed


def test_a_dropped_connection_is_a_connection_error():
    body = Body(b'event: delta\ndata: {"text": "a"}\n\n', httpx.RemoteProtocolError("peer closed"))
    stream = scripted(body).query_stream("q")
    next(stream)
    with pytest.raises(APIConnectionError, match="peer closed"):
        next(stream)


@pytest.mark.parametrize(
    "frame",
    [
        "event: delta\ndata: not json\n\n",
        'event: delta\ndata: {"txt": "a"}\n\n',
        'event: citation\ndata: {"index": 1}\n\n',
        'event: done\ndata: {"answer": 1}\n\n',
    ],
)
def test_malformed_events_are_api_errors(frame):
    with pytest.raises(APIError, match="invalid .* event"):
        list(scripted(Body(frame.encode())).query_stream("q"))


@pytest.mark.parametrize("data", ['{"detail": ""}', "[]", '"oops"', "upstream timeout", ""])
def test_error_events_without_a_detail_get_a_generic_one(data):
    with pytest.raises(StreamError, match="could not be completed"):
        list(scripted(Body(f"event: error\ndata: {data}\n\n".encode())).query_stream("q"))


def test_a_success_that_is_not_an_event_stream_is_an_api_error():
    body = Body(b'{"answer": "x"}')
    with pytest.raises(APIError, match="not an event stream"):
        scripted(body, content_type="application/json").query_stream("q")
    assert body.closed


def test_event_stream_content_type_parameters_are_accepted():
    body = Body(DONE.encode())
    stream = scripted(body, content_type="text/event-stream; charset=utf-8").query_stream("q")
    assert isinstance(next(stream), Done)


def test_a_line_that_never_ends_is_an_api_error(monkeypatch):
    monkeypatch.setattr("citerag.sse.MAX_LINE_LENGTH", 1000)
    body = Body(*[b"x" * 100] * 20)
    with pytest.raises(APIError, match="over 1000 characters"):
        list(scripted(body).query_stream("q"))
    assert body.closed
