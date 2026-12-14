from typing import Literal

from pydantic import BaseModel, Field

RetrievalMode = Literal["vector", "keyword", "hybrid"]


class Chunk(BaseModel):
    id: str
    doc_id: str
    source: str
    page: int | None = None
    text: str

    @property
    def label(self) -> str:
        return f"{self.source} (p. {self.page})" if self.page else self.source


class Hit(BaseModel):
    chunk: Chunk
    score: float


class Citation(BaseModel):
    chunk_id: str
    doc_id: str
    source: str
    page: int | None = None
    quote: str = Field(description="The exact passage from the source that supports the answer.")


class Usage(BaseModel):
    """Tokens a model call used, and what they cost.

    With a server-side fallback the counts add up every attempt, including the declined one.
    A request declined before any output may not be billed, so the cost is then an upper bound.
    """

    input_tokens: int
    output_tokens: int
    cache_creation_input_tokens: int = 0
    cache_read_input_tokens: int = 0
    cost_usd: float | None = Field(
        description="Estimated cost in USD, or null when a model's price is unknown."
    )


class Answer(BaseModel):
    answer: str
    citations: list[Citation]
    model: str
    usage: Usage | None = Field(
        None, description="Token usage and cost; null when no model was called."
    )


class DocumentInfo(BaseModel):
    doc_id: str
    source: str
    chunks: int


class TextDelta(BaseModel):
    """A piece of answer text, in generation order."""

    type: Literal["delta"] = "delta"
    text: str


class CitationEvent(BaseModel):
    """A source cited for the first time; `index` is the number used in `[n]` markers."""

    type: Literal["citation"] = "citation"
    index: int
    citation: Citation


class Done(BaseModel):
    """The complete answer. Always the last event of a stream."""

    type: Literal["done"] = "done"
    answer: Answer


StreamEvent = TextDelta | CitationEvent | Done
