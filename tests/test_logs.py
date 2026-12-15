import asyncio
import json
import logging
import sys

import pytest
from conftest import BERLIN, LISBON
from fastapi.testclient import TestClient
from pydantic import ValidationError
from starlette.requests import ClientDisconnect
from test_api_stream import parse_sse

from citerag.api import AnswerStreamResponse, create_app, get_keyring, get_rag, get_settings
from citerag.auth import KeyRing
from citerag.config import Settings
from citerag.llm import ExtractiveGenerator, GenerationError
from citerag.logs import (
    UVICORN_LOGGERS,
    CiteragHandler,
    JSONFormatter,
    RequestIdMiddleware,
    configure_logging,
    request_id,
    valid_request_id,
)
from citerag.models import Answer, Done, TextDelta, Usage
from citerag.store import MemoryStore

QUESTION = "Which city hosts Web Summit, zanzibar-canary?"
API_KEY = "sk-citerag-test-key-0123456789"


class JSONLines(logging.Handler):
    """Formats each record with `JSONFormatter` when it is emitted, like the real handler, so
    the request id is read while the request is still being handled."""

    def __init__(self) -> None:
        super().__init__()
        self.formatter = JSONFormatter()
        self.lines: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.lines.append(self.format(record))

    @property
    def records(self) -> list[dict]:
        return [json.loads(line) for line in self.lines]

    def events(self, name: str = "query") -> list[dict]:
        return [r for r in self.records if r.get("event") == name]


@pytest.fixture
def restore_logging():
    """Undo `configure_logging`: root handlers, the citerag level and uvicorn's loggers."""
    root = logging.getLogger()
    handlers = list(root.handlers)
    level = logging.getLogger("citerag").level
    uvicorn = {
        name: (list(logging.getLogger(name).handlers), logging.getLogger(name).propagate)
        for name in UVICORN_LOGGERS
    }
    yield
    root.handlers[:] = handlers
    logging.getLogger("citerag").setLevel(level)
    for name, (old, propagate) in uvicorn.items():
        logging.getLogger(name).handlers[:] = old
        logging.getLogger(name).propagate = propagate


@pytest.fixture
def logs():
    handler = JSONLines()
    logger = logging.getLogger("citerag")
    old_level = logger.level
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    yield handler
    logger.removeHandler(handler)
    logger.setLevel(old_level)


@pytest.fixture
def indexed(rag):
    rag.ingest("lisbon.txt", LISBON.encode())
    rag.ingest("berlin.md", BERLIN.encode())
    return rag


def make_client(rag, keyring: KeyRing | None = None, **settings) -> TestClient:
    app = create_app()
    app.dependency_overrides[get_rag] = lambda: rag
    app.dependency_overrides[get_keyring] = lambda: keyring or KeyRing()
    app.dependency_overrides[get_settings] = lambda: Settings(_env_file=None, **settings)
    return TestClient(app)


# --- formatter and request ids ---


def test_json_formatter_writes_one_object_per_line_with_extra_fields():
    record = logging.makeLogRecord(
        {"name": "citerag.x", "levelno": 20, "levelname": "INFO", "msg": "a\nb %s", "args": (1,)}
    )
    record.event, record.hits = "query", 3
    with request_id("abc"):
        line = JSONFormatter().format(record)

    assert "\n" not in line
    data = json.loads(line)
    assert data["level"] == "INFO" and data["logger"] == "citerag.x"
    assert data["message"] == "a\nb 1"
    assert data["request_id"] == "abc"
    assert data["event"] == "query" and data["hits"] == 3
    assert data["timestamp"].endswith("+00:00")


def test_json_formatter_has_a_null_request_id_outside_a_request_and_keeps_tracebacks():
    try:
        raise ValueError("boom")
    except ValueError:
        record = logging.getLogger("citerag.t").makeRecord(
            "citerag.t", logging.ERROR, __file__, 1, "failed", (), sys.exc_info()
        )
    data = json.loads(JSONFormatter().format(record))
    assert data["request_id"] is None
    assert "ValueError: boom" in data["exc_info"]


@pytest.mark.parametrize(
    "value", ["0f8e7a1c-2b3d-4e5f-8a9b-0c1d2e3f4a5b", "abc", "trace:1.2_x-y", "a" * 128]
)
def test_valid_request_ids_are_accepted(value):
    assert valid_request_id(value) == value


@pytest.mark.parametrize(
    "value", [None, "", "-", ".x", "a" * 129, "has space", "line\nbreak", 'quo"te', "ünï", "a,b"]
)
def test_invalid_request_ids_are_rejected(value):
    assert valid_request_id(value) is None


def test_every_response_gets_a_request_id(client):
    first = client.get("/health").headers["x-request-id"]
    second = client.get("/documents").headers["x-request-id"]
    assert len(first) == 32 and int(first, 16) >= 0
    assert first != second


def test_a_valid_incoming_request_id_is_echoed(client):
    r = client.get("/health", headers={"X-Request-ID": "lb-1234"})
    assert r.headers["x-request-id"] == "lb-1234"


def test_an_invalid_incoming_request_id_is_replaced(client):
    r = client.get("/health", headers={"X-Request-ID": "x" * 200})
    assert r.headers["x-request-id"] != "x" * 200
    assert len(r.headers["x-request-id"]) == 32


def test_error_responses_carry_the_request_id_too(client):
    r = client.delete("/documents/unknown", headers={"X-Request-ID": "req-404"})
    assert r.status_code == 404
    assert r.headers["x-request-id"] == "req-404"


# --- the query event ---


def test_query_logs_one_event_with_the_request_id(indexed, logs):
    client = make_client(indexed)
    r = client.post(
        "/query", json={"question": QUESTION, "top_k": 2}, headers={"X-Request-ID": "q-1"}
    )
    assert r.status_code == 200

    [event] = logs.events()
    assert event["request_id"] == "q-1"
    assert event["level"] == "INFO" and event["logger"] == "citerag.pipeline"
    assert event["message"] == "query ok" and event["outcome"] == "ok"
    assert event["tenant"] == "default"
    assert event["mode"] == "hybrid" and event["k"] == 2 and event["hits"] == 2
    assert event["doc_filter"] is None and event["reranked"] is False
    assert event["model"] == "extractive"
    assert event["citations"] == len(r.json()["citations"])
    assert 0 <= event["retrieval_ms"] <= event["total_ms"]
    # The extractive generator calls no model, so there is nothing to count.
    assert event["input_tokens"] is None and event["cost_usd"] is None


def test_query_event_never_contains_the_question_documents_answer_or_api_key(indexed, logs):
    keyring = KeyRing.parse(f"acme:{API_KEY}")
    client = make_client(indexed, keyring)
    headers = {"Authorization": f"Bearer {API_KEY}"}
    answer = client.post("/query", json={"question": QUESTION}, headers=headers).json()
    client.post("/query/stream", json={"question": QUESTION}, headers=headers)

    assert len(logs.events()) == 2
    text = "\n".join(logs.lines)
    for secret in ("zanzibar-canary", API_KEY, "Web Summit", answer["answer"][:40]):
        assert secret not in text


def test_query_event_reports_tokens_and_cost(indexed, logs):
    usage = Usage(
        input_tokens=1200,
        output_tokens=300,
        cache_read_input_tokens=50,
        cost_usd=0.0108,
    )

    class Priced(ExtractiveGenerator):
        name = "claude-opus-5-5"

        def generate(self, question, hits):
            return (
                super()
                .generate(question, hits)
                .model_copy(update={"model": self.name, "usage": usage})
            )

    indexed.generator = Priced()
    indexed.ask("capital of Portugal", mode="keyword", doc_ids=["a", "b"])

    [event] = logs.events()
    assert event["model"] == "claude-opus-5-5" and event["mode"] == "keyword"
    assert event["doc_filter"] == 2
    assert (event["input_tokens"], event["output_tokens"]) == (1200, 300)
    assert event["cache_read_input_tokens"] == 50
    assert event["cache_creation_input_tokens"] == 0
    assert event["cost_usd"] == 0.0108


def test_a_failed_question_is_logged_as_a_warning_without_the_message(indexed, logs):
    class Failing(ExtractiveGenerator):
        def generate(self, question, hits):
            raise GenerationError(f"upstream said no to {question}")

    indexed.generator = Failing()
    with pytest.raises(GenerationError):
        indexed.ask(QUESTION)

    [event] = logs.events()
    assert event["level"] == "WARNING" and event["outcome"] == "error"
    assert event["error"] == "GenerationError"
    assert event["hits"] is not None and event["citations"] is None
    assert "zanzibar" not in "\n".join(logs.lines)


def test_a_retrieval_error_is_logged_once(indexed, logs):
    with pytest.raises(ValueError):
        indexed.ask(QUESTION, k=0)
    [event] = logs.events()
    assert event["outcome"] == "error" and event["error"] == "ValueError"
    assert event["hits"] is None and event["retrieval_ms"] is None


def test_the_event_names_the_tenant_of_the_index(indexed, logs, tmp_path):
    acme = indexed.with_store(MemoryStore(tmp_path / "acme"), "acme")
    acme.ingest("lisbon.txt", LISBON.encode())
    acme.ask("capital")
    assert [e["tenant"] for e in logs.events()] == ["acme"]
    assert indexed.tenant == "default"
    # A RAG over another store without a tenant keeps its own.
    assert acme.with_store(MemoryStore()).tenant == "acme"


# --- streaming ---


def test_stream_logs_once_when_it_finishes_with_the_request_id(indexed, logs):
    client = make_client(indexed)
    r = client.post("/query/stream", json={"question": QUESTION}, headers={"X-Request-ID": "s-1"})
    assert parse_sse(r.text)[-1][0] == "done"
    assert r.headers["x-request-id"] == "s-1"

    [event] = logs.events()
    assert event["outcome"] == "ok" and event["request_id"] == "s-1"
    assert event["citations"] == len(parse_sse(r.text)[-1][1]["citations"])


def test_stream_closed_early_logs_a_cancelled_question_and_closes_the_generator(indexed, logs):
    closed = []

    class Slow(ExtractiveGenerator):
        def stream(self, question, hits):
            try:
                yield TextDelta(text="Lisbon")
                yield TextDelta(text=" hosts it.")
                yield Done(answer=Answer(answer="Lisbon hosts it.", citations=[], model="x"))
            finally:
                closed.append(True)

    indexed.generator = Slow()
    events = indexed.ask_stream(QUESTION)
    assert next(events) == TextDelta(text="Lisbon")
    assert logs.events() == []
    events.close()

    [event] = logs.events()
    assert event["outcome"] == "cancelled" and event["level"] == "INFO"
    assert event["model"] == "extractive" and event["citations"] is None
    assert closed == [True]


def test_stream_failing_midway_logs_an_error_once(indexed, logs):
    class Breaks(ExtractiveGenerator):
        def stream(self, question, hits):
            yield TextDelta(text="Lis")
            raise GenerationError("overloaded")

    indexed.generator = Breaks()
    client = make_client(indexed)
    frames = parse_sse(client.post("/query/stream", json={"question": QUESTION}).text)
    assert frames[-1][0] == "error"

    [event] = logs.events()
    assert event["outcome"] == "error" and event["error"] == "GenerationError"


def test_stream_ending_without_done_is_an_error(indexed, logs):
    class Truncated(ExtractiveGenerator):
        def stream(self, question, hits):
            yield TextDelta(text="Lis")

    indexed.generator = Truncated()
    assert list(indexed.ask_stream(QUESTION)) == [TextDelta(text="Lis")]
    [event] = logs.events()
    assert event["outcome"] == "error" and event["error"] == "RuntimeError"


def test_a_stream_consumed_up_to_done_logs_ok_once_closed(indexed, logs):
    events = indexed.ask_stream(QUESTION)
    for event in events:
        if isinstance(event, Done):
            break
    events.close()
    events.close()
    assert [e["outcome"] for e in logs.events()] == ["ok"]


@pytest.mark.parametrize("spec_version", ["2.3", "2.4"])
def test_the_answer_stream_is_closed_and_logged_when_the_client_disconnects(
    indexed, logs, spec_version
):
    """Through the real response: uvicorn (ASGI 2.3) reports a disconnect by cancelling the
    response, ASGI 2.4 servers by failing `send`; both must close the stream at once."""
    closed = []

    class Endless(ExtractiveGenerator):
        def stream(self, question, hits):
            try:
                while True:
                    yield TextDelta(text="more ")
            finally:
                closed.append(True)

    indexed.generator = Endless()
    events = indexed.ask_stream(QUESTION)
    frames = (f"{type(e).__name__}\n" for e in events)
    app = RequestIdMiddleware(AnswerStreamResponse(frames, events))
    scope = {
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": spec_version},
        "method": "POST",
        "path": "/query/stream",
        "headers": [(b"x-request-id", b"gone-1")],
    }
    bodies = []
    gone = asyncio.Event()

    async def receive():
        await gone.wait()
        return {"type": "http.disconnect"}

    async def send(message):
        if message["type"] == "http.response.body":
            if len(bodies) == 2:
                gone.set()
                if spec_version == "2.4":
                    raise OSError("connection reset")
                await asyncio.sleep(1)  # cancelled by the disconnect listener
            bodies.append(message["body"])

    async def serve():
        try:
            await asyncio.wait_for(app(scope, receive, send), timeout=5)
        except ClientDisconnect:
            assert spec_version == "2.4"

    asyncio.run(serve())

    assert bodies == [b"TextDelta\n"] * 2
    assert closed == [True]
    [event] = logs.events()
    assert event["outcome"] == "cancelled" and event["request_id"] == "gone-1"


# --- configuration ---


def test_configure_logging_json_writes_json_lines_to_stderr(restore_logging, capsys):
    configure_logging("info", "json")
    with request_id("cfg-1"):
        logging.getLogger("citerag.test").info("hello %s", "world", extra={"n": 1})
    logging.getLogger("citerag.test").debug("hidden")
    logging.getLogger("some.library").info("third-party info stays off")

    lines = capsys.readouterr().err.strip().splitlines()
    assert len(lines) == 1
    data = json.loads(lines[0])
    assert data["message"] == "hello world" and data["n"] == 1
    assert data["request_id"] == "cfg-1"


def test_configure_logging_text_includes_the_request_id(restore_logging, capsys):
    configure_logging("DEBUG", "text")
    logging.getLogger("citerag.test").debug("details")
    with request_id("txt-1"):
        logging.getLogger("citerag.test").warning("careful")

    err = capsys.readouterr().err
    assert "DEBUG citerag.test [-] details" in err
    assert "WARNING citerag.test [txt-1] careful" in err


def test_configure_logging_twice_replaces_its_handler(restore_logging):
    configure_logging("INFO", "text")
    configure_logging("WARNING", "json")
    ours = [h for h in logging.getLogger().handlers if isinstance(h, CiteragHandler)]
    assert len(ours) == 1 and isinstance(ours[0].formatter, JSONFormatter)
    assert logging.getLogger("citerag").level == logging.WARNING


def test_configure_logging_json_routes_uvicorn_through_the_root_logger(restore_logging):
    logging.getLogger("uvicorn.access").addHandler(logging.NullHandler())
    logging.getLogger("uvicorn.access").propagate = False
    configure_logging("INFO", "json")
    for name in UVICORN_LOGGERS:
        assert logging.getLogger(name).handlers == []
        assert logging.getLogger(name).propagate is True


def test_configure_logging_rejects_bad_values(restore_logging):
    with pytest.raises(ValueError, match="format"):
        configure_logging("INFO", "xml")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="level"):
        configure_logging("LOUD", "text")


def test_the_api_configures_logging_at_startup(indexed, restore_logging):
    with make_client(indexed, log_format="json", log_level="warning"):
        ours = [h for h in logging.getLogger().handlers if isinstance(h, CiteragHandler)]
        assert len(ours) == 1 and isinstance(ours[0].formatter, JSONFormatter)
        assert logging.getLogger("citerag").level == logging.WARNING


def test_log_settings_are_case_insensitive_and_validated(monkeypatch):
    monkeypatch.setenv("CITERAG_LOG_LEVEL", " debug ")
    monkeypatch.setenv("CITERAG_LOG_FORMAT", "JSON")
    s = Settings(_env_file=None)
    assert (s.log_level, s.log_format) == ("DEBUG", "json")

    monkeypatch.setenv("CITERAG_LOG_FORMAT", "xml")
    with pytest.raises(ValidationError):
        Settings(_env_file=None)


def test_log_settings_default_to_info_text(monkeypatch):
    monkeypatch.delenv("CITERAG_LOG_LEVEL", raising=False)
    monkeypatch.delenv("CITERAG_LOG_FORMAT", raising=False)
    s = Settings(_env_file=None)
    assert (s.log_level, s.log_format) == ("INFO", "text")


def test_json_formatter_drops_uvicorns_coloured_copy_of_the_message():
    record = logging.makeLogRecord({"msg": "Started", "color_message": "\x1b[1mStarted\x1b[0m"})
    assert "color_message" not in json.loads(JSONFormatter().format(record))


@pytest.mark.parametrize("fmt", ["text", "json"])
def test_serve_passes_the_log_level_and_sets_up_json_before_uvicorn(
    fmt, monkeypatch, restore_logging
):
    import uvicorn
    from typer.testing import CliRunner

    from citerag.cli import app

    calls = []
    monkeypatch.setattr(uvicorn, "run", lambda *a, **k: calls.append(k))
    env = {"CITERAG_LOG_LEVEL": "debug", "CITERAG_LOG_FORMAT": fmt}
    result = CliRunner().invoke(app, ["serve"], env=env)

    assert result.exit_code == 0, result.output
    [options] = calls
    assert options["log_level"] == "debug"
    ours = [h for h in logging.getLogger().handlers if isinstance(h, CiteragHandler)]
    if fmt == "json":
        # uvicorn must not install its text handlers over ours.
        assert options["log_config"] is None
        assert len(ours) == 1 and isinstance(ours[0].formatter, JSONFormatter)
    else:
        assert "log_config" not in options


def test_log_format_none_leaves_handlers_to_the_deployment(restore_logging):
    configure_logging("INFO", "text")
    configure_logging("DEBUG", "none")
    assert not [h for h in logging.getLogger().handlers if isinstance(h, CiteragHandler)]
    assert logging.getLogger("citerag").level == logging.DEBUG
    assert Settings(_env_file=None, log_format="NONE").log_format == "none"
