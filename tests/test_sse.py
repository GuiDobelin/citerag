"""The client's SSE parser, on the edge cases of the event stream format."""

import pytest

from citerag.sse import ServerSentEvent, SSEDecoder, SSELineTooLongError


def feed_all(*chunks: str) -> list[ServerSentEvent]:
    decoder = SSEDecoder()
    return [event for chunk in chunks for event in decoder.feed(chunk)]


def test_one_event():
    assert feed_all('event: delta\ndata: {"text": "Hi"}\n\n') == [
        ServerSentEvent("delta", '{"text": "Hi"}')
    ]


def test_events_without_a_name_are_messages():
    assert feed_all("data: x\n\n") == [ServerSentEvent("message", "x")]


def test_multi_line_data_is_joined_with_newlines():
    assert feed_all("event: e\ndata: one\ndata:two\ndata:  three\n\n") == [
        ServerSentEvent("e", "one\ntwo\n three")
    ]


def test_comments_and_unknown_fields_are_ignored():
    body = ": keep-alive\nid: 7\nretry: 100\nevent: e\nfoo: bar\ndata: x\n\n:\n\n"
    assert feed_all(body) == [ServerSentEvent("e", "x")]


def test_a_field_without_a_colon_has_an_empty_value():
    assert feed_all("event: e\ndata\ndata\n\n") == [ServerSentEvent("e", "\n")]


@pytest.mark.parametrize("newline", ["\n", "\r", "\r\n"])
def test_every_line_ending(newline):
    body = f"event: a{newline}data: 1{newline}{newline}event: b{newline}data: 2{newline}{newline}"
    assert feed_all(body) == [ServerSentEvent("a", "1"), ServerSentEvent("b", "2")]


def test_crlf_split_across_chunks_is_one_line_end():
    # A CR at the end of a chunk followed by LF must not count as an extra blank line.
    assert feed_all("event: a\r", "\ndata: 1\r", "\n\r", "\n") == [ServerSentEvent("a", "1")]
    assert feed_all("data: 1\r", "", "\n\r\n") == [ServerSentEvent("message", "1")]


def test_lone_crs_across_chunks_still_end_lines():
    assert feed_all("data: 1\r", "\r") == [ServerSentEvent("message", "1")]


def test_events_split_at_every_character():
    body = 'event: delta\r\ndata: {"text": "Olá"}\r\n\r\nevent: done\ndata: {}\n\n'
    assert feed_all(*body) == [
        ServerSentEvent("delta", '{"text": "Olá"}'),
        ServerSentEvent("done", "{}"),
    ]


def test_an_event_without_data_is_not_dispatched_and_does_not_leak_its_name():
    assert feed_all("event: ping\n\ndata: x\n\n") == [ServerSentEvent("message", "x")]


def test_an_unfinished_event_at_the_end_is_dropped():
    decoder = SSEDecoder()
    assert decoder.feed("event: done\ndata: {}") == []
    assert decoder.feed("\n") == []


def test_a_leading_bom_is_ignored_only_at_the_start():
    assert feed_all("\ufeffdata: x\n\n") == [ServerSentEvent("message", "x")]
    assert feed_all("data: \ufeffx\n\n") == [ServerSentEvent("message", "\ufeffx")]


def test_a_line_over_the_limit_is_an_error_even_in_small_chunks():
    decoder = SSEDecoder(max_line_length=10)
    assert decoder.feed("data: 1234") == []
    with pytest.raises(SSELineTooLongError):
        decoder.feed("5")
    with pytest.raises(SSELineTooLongError):
        SSEDecoder(max_line_length=10).feed("data: 12345\n\n")
    assert SSEDecoder(max_line_length=10).feed("data: 1234\n\n") == [
        ServerSentEvent("message", "1234")
    ]


def test_a_long_line_in_tiny_chunks_is_reassembled():
    decoder = SSEDecoder()
    payload = "x" * 200_000
    events = [e for chunk in ("data: ", *payload, "\n\n") for e in decoder.feed(chunk)]
    assert events == [ServerSentEvent("message", payload)]
