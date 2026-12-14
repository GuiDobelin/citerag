import math
from types import SimpleNamespace

import pytest
from conftest import LISBON
from pydantic import ValidationError
from test_api_stream import parse_sse

from citerag.config import Settings
from citerag.llm import ClaudeGenerator, usage_of
from citerag.models import Chunk, Done, Hit
from citerag.pipeline import RAG
from citerag.pricing import DEFAULT_PRICES, ModelPrice, price_for


def _usage(input_tokens=1000, output_tokens=200, iterations=None, **cache):
    return SimpleNamespace(
        input_tokens=input_tokens, output_tokens=output_tokens, iterations=iterations, **cache
    )


def _response(usage, model="claude-opus-5-5"):
    return SimpleNamespace(
        stop_reason="end_turn",
        model=model,
        content=[SimpleNamespace(type="text", text="Lisbon.", citations=[])],
        usage=usage,
    )


def _hits():
    return [Hit(chunk=Chunk(id="a:0", doc_id="a", source="lisbon.txt", text=LISBON), score=1.0)]


class FakeMessages:
    def __init__(self, response):
        self.response = response

    def create(self, **kwargs):
        return self.response

    def stream(self, **kwargs):
        return FakeStream(self.response)


class FakeStream:
    def __init__(self, final):
        self.final = final

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def __iter__(self):
        return iter(())

    def get_final_message(self):
        return self.final


def _generator(response, **kwargs):
    client = SimpleNamespace(beta=SimpleNamespace(messages=FakeMessages(response)))
    return ClaudeGenerator(client=client, **kwargs)


# Prices


def test_cost_uses_input_output_and_cache_prices():
    price = DEFAULT_PRICES["claude-opus-5-5"]
    assert price.cost(1_000_000, 0) == pytest.approx(4.0)
    assert price.cost(0, 1_000_000) == pytest.approx(20.0)
    assert price.cost(0, 0, cache_read_input_tokens=1_000_000) == pytest.approx(0.2)
    # Cache writes default to 1.25x the input price.
    assert price.cost(0, 0, cache_creation_input_tokens=1_000_000) == pytest.approx(5.0)


def test_cache_read_defaults_to_a_tenth_of_input():
    assert ModelPrice(input=3, output=15).cost(0, 0, 0, 1_000_000) == pytest.approx(0.3)


def test_long_prompts_switch_to_the_long_context_price():
    haiku = DEFAULT_PRICES["claude-haiku-5-5"]
    assert haiku.cost(100_000, 1000) == pytest.approx((100_000 * 0.1 + 1000 * 0.5) / 1e6)
    assert haiku.cost(100_001, 1000) == pytest.approx((100_001 * 0.5 + 1000 * 2.5) / 1e6)
    # Cached tokens count towards the prompt length.
    assert haiku.cost(1, 0, cache_read_input_tokens=100_000) == pytest.approx(
        (0.5 + 100_000 * 0.05) / 1e6
    )


def test_price_lookup_matches_dated_snapshots_but_never_guesses():
    assert price_for("claude-opus-5-5", DEFAULT_PRICES) is DEFAULT_PRICES["claude-opus-5-5"]
    assert (
        price_for("claude-haiku-4-5-20251001", DEFAULT_PRICES) is DEFAULT_PRICES["claude-haiku-4-5"]
    )
    assert price_for("claude-opus-5-5-preview", DEFAULT_PRICES) is None
    assert price_for("some-other-model", DEFAULT_PRICES) is None


@pytest.mark.parametrize(
    "fields",
    [
        {"input": -1, "output": 1},
        {"input": math.nan, "output": 1},
        {"input": 1, "output": math.inf},
        {"input": 1, "output": 1, "cache_read": -0.1},
        {"input": 1, "output": 1, "currency": "EUR"},
        {"input": "cheap", "output": 1},
    ],
)
def test_invalid_prices_are_rejected(fields):
    with pytest.raises(ValidationError):
        ModelPrice(**fields)


@pytest.mark.parametrize(
    "fields",
    [
        {"long_context_threshold": 100_000},
        {"long_context": {"input": 2, "output": 2}},
    ],
)
def test_long_context_price_needs_threshold_and_price_together(fields):
    with pytest.raises(ValidationError, match="set together"):
        ModelPrice(input=1, output=1, **fields)


def test_empty_model_prices_variable_means_none(monkeypatch):
    monkeypatch.setenv("CITERAG_MODEL_PRICES", " ")
    assert Settings(_env_file=None).model_prices == {}


def test_model_prices_are_read_from_the_environment(monkeypatch):
    monkeypatch.setenv(
        "CITERAG_MODEL_PRICES", '{"my-proxy-model": {"input": 1.5, "output": 7, "cache_read": 0}}'
    )
    prices = Settings(_env_file=None).model_prices
    assert prices == {"my-proxy-model": ModelPrice(input=1.5, output=7, cache_read=0)}


def test_invalid_model_prices_fail_at_startup(monkeypatch):
    monkeypatch.setenv("CITERAG_MODEL_PRICES", '{"claude-opus-5-5": {"input": -4, "output": 20}}')
    with pytest.raises(ValidationError):
        Settings(_env_file=None)


def test_settings_prices_override_and_extend_the_built_in_table(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key-not-used")
    settings = Settings(
        _env_file=None,
        embedder="hash",
        model_prices={
            "claude-opus-5-5": ModelPrice(input=1, output=2),
            "proxy": ModelPrice(input=3, output=4),
        },
    )
    generator = RAG.models_from_settings(settings).generator
    assert isinstance(generator, ClaudeGenerator)
    assert generator._prices["claude-opus-5-5"] == ModelPrice(input=1, output=2)
    assert generator._prices["proxy"] == ModelPrice(input=3, output=4)
    assert generator._prices["claude-sonnet-5-5"] == DEFAULT_PRICES["claude-sonnet-5-5"]


# Usage of a response


def test_usage_of_a_plain_response():
    usage = usage_of(
        _response(_usage(1000, 200, cache_creation_input_tokens=None, cache_read_input_tokens=0)),
        "claude-opus-5-5",
        DEFAULT_PRICES,
    )
    assert usage.model_dump() == {
        "input_tokens": 1000,
        "output_tokens": 200,
        "cache_creation_input_tokens": 0,
        "cache_read_input_tokens": 0,
        "cost_usd": pytest.approx((1000 * 4 + 200 * 20) / 1e6),
    }


def test_usage_sums_every_attempt_of_a_fallback_at_each_models_price():
    iterations = [
        # The declined attempt on the requested model, which names no model.
        SimpleNamespace(type="message", model=None, input_tokens=900, output_tokens=30),
        SimpleNamespace(
            type="fallback_message",
            model="claude-opus-5",
            input_tokens=950,
            output_tokens=300,
            cache_creation_input_tokens=0,
            cache_read_input_tokens=100,
        ),
    ]
    # Top-level usage covers only the attempt that served the message.
    response = _response(_usage(950, 300, iterations=iterations), model="claude-opus-5")
    usage = usage_of(response, "claude-opus-5-5", DEFAULT_PRICES)
    assert (usage.input_tokens, usage.output_tokens, usage.cache_read_input_tokens) == (
        1850,
        330,
        100,
    )
    expected = (900 * 4 + 30 * 20) / 1e6 + (950 * 5 + 300 * 25 + 100 * 0.5) / 1e6
    assert usage.cost_usd == pytest.approx(expected)


def test_unknown_model_keeps_the_tokens_without_a_cost():
    usage = usage_of(_response(_usage(10, 5), model="mystery"), "mystery", DEFAULT_PRICES)
    assert (usage.input_tokens, usage.output_tokens, usage.cost_usd) == (10, 5, None)


def test_one_unknown_attempt_makes_the_whole_cost_unknown():
    iterations = [
        SimpleNamespace(type="message", model="claude-opus-5-5", input_tokens=1, output_tokens=1),
        SimpleNamespace(type="fallback_message", model="mystery", input_tokens=1, output_tokens=1),
    ]
    usage = usage_of(_response(_usage(1, 1, iterations=iterations)), "x", DEFAULT_PRICES)
    assert usage.cost_usd is None
    assert usage.input_tokens == 2


def test_response_without_usage_has_none():
    assert usage_of(SimpleNamespace(model="claude-opus-5-5"), "claude-opus-5-5", {}) is None


# Generators


def test_generate_reports_usage():
    answer = _generator(_response(_usage(1000, 200))).generate("q", _hits())
    assert answer.usage.input_tokens == 1000
    assert answer.usage.cost_usd == pytest.approx(0.008)


def test_stream_reports_usage_in_done():
    events = list(_generator(_response(_usage(1000, 200))).stream("q", _hits()))
    done = events[-1]
    assert isinstance(done, Done)
    assert done.answer.usage.output_tokens == 200


def test_stream_counts_every_attempt_of_a_fallback():
    iterations = [
        SimpleNamespace(type="message", model=None, input_tokens=900, output_tokens=0),
        SimpleNamespace(
            type="fallback_message", model="claude-opus-5", input_tokens=900, output_tokens=100
        ),
    ]
    final = _response(_usage(900, 100, iterations=iterations), model="claude-opus-5")
    done = list(_generator(final).stream("q", _hits()))[-1]
    assert done.answer.model == "claude-opus-5"
    assert (done.answer.usage.input_tokens, done.answer.usage.output_tokens) == (1800, 100)
    expected = 900 * 4 / 1e6 + (900 * 5 + 100 * 25) / 1e6
    assert done.answer.usage.cost_usd == pytest.approx(expected)


def test_custom_prices_are_used():
    generator = _generator(
        _response(_usage(1_000_000, 0)), prices={"claude-opus-5-5": ModelPrice(input=1, output=1)}
    )
    assert generator.generate("q", _hits()).usage.cost_usd == pytest.approx(1.0)


def test_no_model_call_means_no_usage(rag):
    generator = _generator(_response(_usage()))
    assert generator.generate("q", []).usage is None
    assert list(generator.stream("q", []))[-1].answer.usage is None
    rag.ingest("lisbon.txt", LISBON.encode())
    assert rag.ask("Lisbon?").usage is None  # extractive generator


# API


def test_query_endpoints_return_usage(client, rag):
    rag.ingest("lisbon.txt", LISBON.encode())
    rag.generator = _generator(_response(_usage(1000, 200)))

    body = client.post("/query", json={"question": "Lisbon?"}).json()
    assert body["usage"] == {
        "input_tokens": 1000,
        "output_tokens": 200,
        "cache_creation_input_tokens": 0,
        "cache_read_input_tokens": 0,
        "cost_usd": pytest.approx(0.008),
    }

    r = client.post("/query/stream", json={"question": "Lisbon?"})
    done = [data for event, data in parse_sse(r.text) if event == "done"]
    assert done[0]["usage"]["cost_usd"] == pytest.approx(0.008)


def test_extractive_answers_have_null_usage(client, rag):
    rag.ingest("lisbon.txt", LISBON.encode())
    assert client.post("/query", json={"question": "Lisbon?"}).json()["usage"] is None


@pytest.mark.parametrize("value", ["{not json", "[1, 2]"])
def test_malformed_model_prices_fail_at_startup(monkeypatch, value):
    monkeypatch.setenv("CITERAG_MODEL_PRICES", value)
    with pytest.raises(ValidationError):
        Settings(_env_file=None)
