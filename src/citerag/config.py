import json
from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

from citerag.models import RetrievalMode
from citerag.pricing import ModelPrice
from citerag.rerank import DEFAULT_RERANK_MODEL


class Settings(BaseSettings):
    """Runtime configuration, read from environment variables prefixed with CITERAG_."""

    model_config = SettingsConfigDict(env_prefix="CITERAG_", env_file=".env", extra="ignore")

    # Answer generation
    generator: Literal["claude", "extractive"] = "claude"
    claude_model: str = "claude-opus-5-5"
    claude_effort: Literal["low", "medium", "high", "xhigh", "max"] = "medium"
    max_answer_tokens: int = 16000
    # JSON object of model id -> {"input": ..., "output": ...} in USD per million tokens
    # (optionally "cache_write" and "cache_read"), merged over the built-in price table.
    model_prices: Annotated[dict[str, ModelPrice], NoDecode] = {}

    # Embeddings
    embedder: Literal["fastembed", "hash"] = "fastembed"
    embedding_model: str = "BAAI/bge-small-en-v1.5"

    # Vector store
    store: Literal["memory", "qdrant"] = "memory"
    data_dir: Path = Path("./data")
    qdrant_url: str | None = None
    qdrant_collection: str = "citerag"

    # Retrieval
    chunk_size: int = 1000
    chunk_overlap: int = 150
    top_k: int = 5
    retrieval_mode: RetrievalMode = "hybrid"
    rrf_k: int = Field(60, ge=0)
    reranker: Literal["none", "fastembed"] = "none"
    rerank_model: str = DEFAULT_RERANK_MODEL
    rerank_candidates: int = Field(20, ge=1)

    # API
    max_upload_mb: int = 25
    # `tenant:key` entries separated by commas or newlines; keys in plain text or as
    # `sha256:<hex>`. Empty means no authentication, with everything in the default tenant.
    api_keys: SecretStr = SecretStr("")
    # The web UI at /ui. It is static and holds no data: its API calls still need a key.
    ui: bool = True

    # URL ingestion. Private, loopback and link-local addresses are refused unless allowed.
    allow_private_urls: bool = False
    url_timeout: float = Field(10.0, gt=0)

    # Background ingestion jobs, kept in process memory
    job_workers: int = Field(2, ge=1)
    job_ttl: float = Field(3600.0, gt=0)
    max_jobs: int = Field(1000, ge=1)
    max_pending_jobs: int = Field(20, ge=1)
    max_pending_jobs_per_tenant: int | None = Field(None, ge=1)

    # Logging, configured when the API starts: `text` lines, one JSON object per line, or
    # `none` to leave handlers to the deployment's own logging configuration.
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"
    log_format: Literal["text", "json", "none"] = "text"

    # Prometheus metrics at GET /metrics, off by default: they reveal traffic volume. With a
    # token, scrapers must send `Authorization: Bearer <token>`. Tenant names are only a label
    # when `metrics_tenant_label` is on, since they can name customers.
    metrics: bool = False
    metrics_token: SecretStr = SecretStr("")
    metrics_tenant_label: bool = False

    @field_validator("model_prices", mode="before")
    @classmethod
    def _empty_means_no_prices(cls, value: object) -> object:
        # Decoded here rather than by the env source, so that `CITERAG_MODEL_PRICES=` (e.g.
        # from `${VAR:-}` in compose) means no extra prices instead of a JSON error.
        if isinstance(value, str):
            return json.loads(value) if value.strip() else {}
        return value

    @field_validator("log_level", mode="before")
    @classmethod
    def _upper(cls, value: object) -> object:
        # Accept `info` as well as `INFO`, like the logging module and uvicorn do.
        return value.strip().upper() if isinstance(value, str) else value

    @field_validator("log_format", mode="before")
    @classmethod
    def _lower(cls, value: object) -> object:
        return value.strip().lower() if isinstance(value, str) else value

    @field_validator("max_pending_jobs_per_tenant", mode="before")
    @classmethod
    def _empty_means_unset(cls, value: object) -> object:
        # An empty `CITERAG_MAX_PENDING_JOBS_PER_TENANT=` means no per-tenant cap, not an error.
        if isinstance(value, str) and not value.strip():
            return None
        return value
