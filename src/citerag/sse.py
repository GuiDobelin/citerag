"""An incremental parser for `text/event-stream` bodies, as the client receives them.

Follows the WHATWG event stream rules that matter for citerag's stream: lines end in LF, CR
or CRLF (also when a CRLF is split across two chunks), `:` starts a comment, a field's value
loses one leading space, several `data:` lines are joined with `\\n`, and a blank line ends
the event. `id` and `retry` are ignored, and an event left unfinished when the body ends is
dropped, as a browser would.
"""

import re
from dataclasses import dataclass

__all__ = ["SSEDecoder", "ServerSentEvent"]

_LINE_END = re.compile(r"\r\n|\r|\n")


@dataclass(frozen=True)
class ServerSentEvent:
    event: str
    data: str


class SSEDecoder:
    """Feed it decoded text in chunks of any size; it returns the events each chunk completes."""

    def __init__(self) -> None:
        self._tail = ""
        self._event = ""
        self._data: list[str] = []
        self._started = False
        # The last chunk ended in CR: an LF at the start of the next one is the same line end.
        self._skip_lf = False

    def feed(self, chunk: str) -> list[ServerSentEvent]:
        if not self._started and chunk:
            self._started = True
            chunk = chunk.removeprefix("﻿")
        if self._skip_lf and chunk:
            self._skip_lf = False
            chunk = chunk.removeprefix("\n")
        text = self._tail + chunk
        *lines, self._tail = _LINE_END.split(text)
        if text.endswith("\r"):
            self._skip_lf = True
        events = []
        for line in lines:
            event = self._line(line)
            if event is not None:
                events.append(event)
        return events

    def _line(self, line: str) -> ServerSentEvent | None:
        if not line:
            return self._dispatch()
        if line.startswith(":"):
            return None
        field, _, value = line.partition(":")
        value = value.removeprefix(" ")
        if field == "event":
            self._event = value
        elif field == "data":
            self._data.append(value)
        return None

    def _dispatch(self) -> ServerSentEvent | None:
        event = ServerSentEvent(self._event or "message", "\n".join(self._data))
        dispatch = bool(self._data)
        self._event, self._data = "", []
        return event if dispatch else None
