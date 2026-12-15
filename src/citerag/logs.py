"""Logging setup: plain text or one JSON object per line, with the id of the current request.

Log records can carry structured fields through `extra=`; the JSON format writes them as
top-level keys next to `timestamp`, `level`, `logger`, `message` and `request_id`.
"""

import json
import logging
import re
import sys
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import UTC, datetime
from typing import Literal

from starlette.datastructures import MutableHeaders
from starlette.types import ASGIApp, Message, Receive, Scope, Send

LogFormat = Literal["text", "json", "none"]

REQUEST_ID_HEADER = "X-Request-ID"
# Accept the ids proxies and tracers send (UUIDs, hex trace ids, `name.1234`), but nothing
# that could forge a log line or a header: no spaces, quotes or control characters.
# It starts with a letter or digit, so it can't be "-", the placeholder for "no request".
_REQUEST_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:-]{0,127}")

request_id_var: ContextVar[str | None] = ContextVar("citerag_request_id", default=None)

TEXT_FORMAT = "%(asctime)s %(levelname)s %(name)s [%(request_id)s] %(message)s"

# Attributes every `LogRecord` has; anything else on a record came from `extra=`. uvicorn
# adds `color_message`, a copy of the message with terminal colour codes.
_RECORD_ATTRS = set(vars(logging.makeLogRecord({}))) | {
    "message",
    "asctime",
    "request_id",
    "color_message",
}

# uvicorn's loggers have their own text handlers and don't propagate; in JSON mode they are
# routed through the root logger so that the whole output is JSON.
UVICORN_LOGGERS = ("uvicorn", "uvicorn.error", "uvicorn.access")


def new_request_id() -> str:
    return uuid.uuid4().hex


def valid_request_id(value: str | None) -> str | None:
    """`value` if it is acceptable as a request id, else None."""
    if value is not None and _REQUEST_ID.fullmatch(value):
        return value
    return None


@contextmanager
def request_id(value: str) -> Iterator[None]:
    """Attach `value` to every record logged in this context."""
    token = request_id_var.set(value)
    try:
        yield
    finally:
        request_id_var.reset(token)


class RequestIdFilter(logging.Filter):
    """Sets `record.request_id` to the current request's id ("-" outside a request)."""

    def filter(self, record: logging.LogRecord) -> bool:
        if getattr(record, "request_id", None) is None:
            record.request_id = request_id_var.get() or "-"
        return True


class JSONFormatter(logging.Formatter):
    """One JSON object per record, on a single line."""

    def format(self, record: logging.LogRecord) -> str:
        rid = getattr(record, "request_id", None) or request_id_var.get()
        data = {
            "timestamp": datetime.fromtimestamp(record.created, UTC).isoformat(
                timespec="milliseconds"
            ),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "request_id": None if rid == "-" else rid,
        }
        for key, value in vars(record).items():
            if key not in _RECORD_ATTRS and key not in data and not key.startswith("_"):
                data[key] = value
        if record.exc_info:
            data["exc_info"] = self.formatException(record.exc_info)
        if record.stack_info:
            data["stack_info"] = self.formatStack(record.stack_info)
        return json.dumps(data, ensure_ascii=False, default=str)


class _StderrHandler(logging.StreamHandler):
    """Writes to whatever `sys.stderr` is at the time, so a replaced stderr (test capture,
    a reloader) never leaves the handler writing to a closed stream."""

    def __init__(self) -> None:
        super().__init__(sys.stderr)

    @property  # type: ignore[override]
    def stream(self):
        return sys.stderr

    @stream.setter
    def stream(self, value) -> None:
        pass


class CiteragHandler(_StderrHandler):
    """The handler `configure_logging` installs; recognised so it is replaced, not added twice."""


def configure_logging(level: str = "INFO", fmt: LogFormat = "text") -> None:
    """Log citerag's records at `level` and above to stderr, as text or JSON lines.

    The handler goes on the root logger, so other libraries' warnings use the same format,
    but only the `citerag` logger's level is changed: third-party INFO chatter stays off.
    Calling it again replaces the previous handler. JSON routes uvicorn's loggers through the
    root logger for good; a later text configuration does not give them their handlers back.

    `none` only sets the level and installs no handler, for deployments that configure
    logging themselves (`uvicorn --log-config`, gunicorn); they can use `RequestIdFilter`
    and `JSONFormatter` in their own handlers.
    """
    if fmt not in ("text", "json", "none"):
        raise ValueError("log format must be 'text', 'json' or 'none'.")
    numeric = logging.getLevelName(level.upper())
    if not isinstance(numeric, int):
        raise ValueError(f"Unknown log level {level!r}.")

    root = logging.getLogger()
    for old in [h for h in root.handlers if isinstance(h, CiteragHandler)]:
        root.removeHandler(old)
    logging.getLogger("citerag").setLevel(numeric)
    if fmt == "none":
        return

    handler = CiteragHandler()
    handler.addFilter(RequestIdFilter())
    handler.setFormatter(JSONFormatter() if fmt == "json" else logging.Formatter(TEXT_FORMAT))
    root.addHandler(handler)

    if fmt == "json":
        for name in UVICORN_LOGGERS:
            uvicorn_logger = logging.getLogger(name)
            uvicorn_logger.handlers.clear()
            uvicorn_logger.propagate = True


class RequestIdMiddleware:
    """Gives every HTTP request an id, from a valid incoming `X-Request-ID` or a new one.

    The id is attached to every record logged while the request is handled (streamed
    responses included) and echoed in the response's `X-Request-ID` header.
    """

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        incoming = None
        for name, value in scope["headers"]:
            if name == b"x-request-id":
                incoming = value.decode("latin-1")
                break
        rid = valid_request_id(incoming) or new_request_id()

        async def send_with_id(message: Message) -> None:
            if message["type"] == "http.response.start":
                MutableHeaders(scope=message)[REQUEST_ID_HEADER] = rid
            await send(message)

        with request_id(rid):
            await self.app(scope, receive, send_with_id)
