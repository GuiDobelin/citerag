"""Prices of Claude models, to estimate what an answer cost.

Prices are in USD per million tokens, from Anthropic's first-party API price list. Claude on
Amazon Bedrock or Google Vertex AI is billed by those platforms at their own rates; override
the table with `CITERAG_MODEL_PRICES` when that applies.
"""

import re
from collections.abc import Mapping

from pydantic import BaseModel, ConfigDict, Field, model_validator

# Multipliers of the input price for prompt caching (5-minute writes, reads), used when a
# price leaves them out.
CACHE_WRITE_FACTOR = 1.25
CACHE_READ_FACTOR = 0.1

_DATE_SUFFIX = re.compile(r"-\d{8}$")


class ModelPrice(BaseModel):
    """What a model charges, in USD per million tokens."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    input: float = Field(ge=0)
    output: float = Field(ge=0)
    cache_write: float | None = Field(None, ge=0)
    cache_read: float | None = Field(None, ge=0)
    # Some models charge more once a prompt is longer than this many tokens (input, cache
    # writes and cache reads together); `long_context` then replaces this price.
    long_context_threshold: int | None = Field(None, ge=0)
    long_context: "ModelPrice | None" = None

    @model_validator(mode="after")
    def _long_context_needs_both_fields(self) -> "ModelPrice":
        if (self.long_context is None) != (self.long_context_threshold is None):
            raise ValueError("long_context and long_context_threshold must be set together.")
        return self

    def cost(
        self,
        input_tokens: int,
        output_tokens: int,
        cache_creation_input_tokens: int = 0,
        cache_read_input_tokens: int = 0,
    ) -> float:
        """The cost in USD of one request with these token counts."""
        prompt = input_tokens + cache_creation_input_tokens + cache_read_input_tokens
        if (
            self.long_context is not None
            and self.long_context_threshold is not None
            and prompt > self.long_context_threshold
        ):
            return self.long_context.cost(
                input_tokens, output_tokens, cache_creation_input_tokens, cache_read_input_tokens
            )
        cache_write = (
            self.input * CACHE_WRITE_FACTOR if self.cache_write is None else self.cache_write
        )
        cache_read = self.input * CACHE_READ_FACTOR if self.cache_read is None else self.cache_read
        return (
            input_tokens * self.input
            + output_tokens * self.output
            + cache_creation_input_tokens * cache_write
            + cache_read_input_tokens * cache_read
        ) / 1_000_000


def _price(input: float, output: float, cache_read: float | None = None) -> ModelPrice:
    return ModelPrice(input=input, output=output, cache_read=cache_read)


DEFAULT_PRICES: dict[str, ModelPrice] = {
    "claude-fable-5-1": _price(10, 50, cache_read=0.25),
    "claude-fable-5": _price(10, 50, cache_read=1),
    "claude-opus-5-5": _price(4, 20, cache_read=0.2),
    "claude-opus-5": _price(5, 25),
    "claude-opus-4-8": _price(5, 25),
    "claude-opus-4-7": _price(5, 25),
    "claude-opus-4-6": _price(5, 25),
    "claude-sonnet-5-5": _price(2, 10),
    "claude-sonnet-5": _price(2, 10),
    "claude-sonnet-4-6": _price(3, 15),
    "claude-haiku-5-5": ModelPrice(
        input=0.1, output=0.5, long_context_threshold=100_000, long_context=_price(0.5, 2.5)
    ),
    "claude-haiku-4-5": _price(1, 5),
}


def price_for(model: str, prices: Mapping[str, ModelPrice]) -> ModelPrice | None:
    """The price of `model`, also matching a dated snapshot id (`<model>-YYYYMMDD`) to its
    alias. None when the model is not in `prices`: an unknown model has no cost estimate."""
    if model in prices:
        return prices[model]
    return prices.get(_DATE_SUFFIX.sub("", model))
