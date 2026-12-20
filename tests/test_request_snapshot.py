"""Pins the exact request citerag sends to Claude.

Any change to the system prompt, the document blocks or the request options shows up as a
readable diff in review. After an intended change, regenerate the snapshot with:

    CITERAG_UPDATE_SNAPSHOTS=1 pytest tests/test_request_snapshot.py
"""

import json
import os
from pathlib import Path
from types import SimpleNamespace

from citerag.llm import ClaudeGenerator
from citerag.models import Chunk, Hit

SNAPSHOT = Path(__file__).parent / "snapshots" / "claude_request.txt"
UPDATE = os.environ.get("CITERAG_UPDATE_SNAPSHOTS") == "1"


class RecordingMessages:
    def __init__(self):
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(stop_reason="end_turn", model=kwargs["model"], content=[])


def render(request: dict) -> str:
    """The system prompt verbatim, then everything else as sorted, indented JSON."""
    rest = {key: value for key, value in request.items() if key != "system"}
    body = json.dumps(rest, indent=2, sort_keys=True, ensure_ascii=False)
    return f"## system\n{request['system']}\n\n## request\n{body}\n"


def sent_request() -> dict:
    hits = [
        Hit(
            chunk=Chunk(
                id="a:0",
                doc_id="a",
                source="handbook.pdf",
                page=3,
                text="Employees get 25 days of paid leave per year.",
            ),
            score=0.91,
        ),
        Hit(
            chunk=Chunk(
                id="b:4",
                doc_id="b",
                source="notes/onboarding.md",
                text="Leave requests go through the HR portal — at least two weeks ahead.",
            ),
            score=0.42,
        ),
    ]
    messages = RecordingMessages()
    client = SimpleNamespace(beta=SimpleNamespace(messages=messages))
    ClaudeGenerator(client=client).generate("How many vacation days do I get?", hits)
    (request,) = messages.calls
    return request


def test_claude_request_matches_snapshot():
    actual = render(sent_request())
    # Rewriting the snapshot in CI would make the test pass unconditionally.
    assert not (UPDATE and os.environ.get("CI")), (
        "CITERAG_UPDATE_SNAPSHOTS=1 is refused while CI is set; unset CI to update the snapshot"
    )
    if UPDATE:
        SNAPSHOT.parent.mkdir(exist_ok=True)
        SNAPSHOT.write_text(actual, encoding="utf-8", newline="\n")
    assert SNAPSHOT.exists(), (
        f"{SNAPSHOT.name} is missing; create it with CITERAG_UPDATE_SNAPSHOTS=1 pytest {__file__}"
    )
    expected = SNAPSHOT.read_text(encoding="utf-8")
    assert actual == expected, (
        "The request sent to Claude changed. If that was intended, regenerate the snapshot "
        "with CITERAG_UPDATE_SNAPSHOTS=1 and commit it."
    )
