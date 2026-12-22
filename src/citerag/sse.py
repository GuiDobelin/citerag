"""An incremental parser for `text/event-stream` bodies, as the client receives them.

Follows the WHATWG event stream rules that matter for citerag's stream: lines end in LF, CR
or CRLF (also when a CRLF is split across two chunks), `:` starts a comment, a field's value
loses one leading space, several `data:` lines are joined with `\\n`, and a blank line ends
the event. `id` and `retry` are ignored, and an event left unfinished when the body ends is
dropped, as a browser would.
"""

import re
from dataclasses import dataclass

__all__ = ["MAX_LINE_LENGTH", "SSEDecoder", "SSELineTooLongError", "ServerSentEvent"]

_LINE_END = re.compile(r"\r\n|\r|\n")
# Far above any citerag event (a `done` event carries the whole answer and its quotes), low
# enough that a server that never ends a line cannot make the client buffer without limit.
MAX_LINE_LENGTH = 16 * 1024 * 1024


class SSELineTooLongError(ValueError):
    """A line grew past the decoder's `max_line_length` without ending."""


@dataclass(frozen=True)
class ServerSentEvent:
    event: str
    data: str


class SSEDecoder:
    """Feed it decoded text in chunks of any size; it returns the events each chunk completes.

    Only the new chunk is searched for line ends, so a long line sent in many small chunks
    costs linear time. A line longer than `max_line_length` raises `SSELineTooLongError`.
    """

    def __init__(self, max_line_length: int | None = None) -> None:
        self.max_line_length = MAX_LINE_LENGTH if max_line_length is None else max_line_length
        # The unfinished last line, in the pieces it arrived in.
        self._tail: list[str] = []
        self._tail_length = 0
        self._event = ""
        self._data: list[str] = []
        self._started = False
        # The last chunk ended in CR: an LF at the start of the next one is the same line end.
        self._skip_lf = False

    def feed(self, chunk: str) -> list[ServerSentEvent]:
        if not self._started and chunk:
            self._started = True
            chunk = chunk.removeprefix("\ufeff")
        if self._skip_lf and chunk:
            self._skip_lf = False
            chunk = chunk.removeprefix("\n")
        *lines, rest = _LINE_END.split(chunk)
        if lines:
            lines[0] = "".join(self._tail) + lines[0]
            self._tail, self._tail_length = [], 0
            self._skip_lf = chunk.endswith("\r")
        if rest:
            self._tail.append(rest)
            self._tail_length += len(rest)
        if max([self._tail_length, *map(len, lines)]) > self.max_line_length:
            raise SSELineTooLongError(
                f"An event stream line is over {self.max_line_length} characters."
            )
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
