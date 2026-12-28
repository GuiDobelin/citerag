# Configuration

All settings are environment variables (or entries in `.env`).

| Variable                   | Default                  | Notes                                            |
| -------------------------- | ------------------------ | ------------------------------------------------ |
| `ANTHROPIC_API_KEY`        |                          | Required for the `claude` generator.             |
| `CITERAG_GENERATOR`        | `claude`                 | `claude` or `extractive` (offline, no LLM).      |
| `CITERAG_CLAUDE_MODEL`     | `claude-opus-5-5`        | Any Claude model ID.                             |
| `CITERAG_CLAUDE_EFFORT`    | `medium`                 | `low` … `max`. Lower is faster and cheaper.      |
| `CITERAG_MAX_ANSWER_TOKENS` | `16000`              | Upper limit on tokens Claude may generate per answer (`max_tokens`). |
| `CITERAG_MODEL_PRICES`     |                          | JSON of model ID → prices in USD per million tokens, merged over the built-in table. See [API](api.md). |
| `CITERAG_EMBEDDER`         | `fastembed`              | `fastembed` (local) or `hash` (tests only).      |
| `CITERAG_EMBEDDING_MODEL`  | `BAAI/bge-small-en-v1.5` | Any [fastembed model][models]. For non-English documents, pick a multilingual one. |
| `CITERAG_STORE`            | `memory`                 | `memory` (file-backed) or `qdrant`.              |
| `CITERAG_DATA_DIR`         | `./data`                 | Where the `memory` store persists (other tenants in `tenants/<tenant>`). |
| `CITERAG_QDRANT_URL`       |                          | e.g. `http://qdrant:6333`.                       |
| `CITERAG_QDRANT_COLLECTION` | `citerag`               | Collection of the `default` tenant; others use `<name>__<tenant>`. |
| `CITERAG_CHUNK_SIZE`       | `1000`                   | Characters per chunk.                            |
| `CITERAG_CHUNK_OVERLAP`    | `150`                    | Overlap between chunks.                          |
| `CITERAG_TOP_K`            | `5`                      | Chunks retrieved per question.                   |
| `CITERAG_RETRIEVAL_MODE`   | `hybrid`                 | `hybrid` (BM25 + vectors), `vector` or `keyword`. |
| `CITERAG_RRF_K`            | `60`                     | Reciprocal Rank Fusion constant for `hybrid`.    |
| `CITERAG_RERANKER`         | `none`                   | `none` or `fastembed` (local cross-encoder).     |
| `CITERAG_RERANK_MODEL`     | `Xenova/ms-marco-MiniLM-L-6-v2` | Any [fastembed reranker][rerankers]. Use `jinaai/jina-reranker-v2-base-multilingual` for non-English documents. |
| `CITERAG_RERANK_CANDIDATES` | `20`                    | Chunks the reranker rescores (at least `top_k`). |
| `CITERAG_MAX_UPLOAD_MB`    | `25`                     | Size limit for uploads and downloaded URLs.      |
| `CITERAG_API_KEYS`         |                          | `tenant:key` entries; empty means no authentication. See [Authentication](api.md#authentication). |
| `CITERAG_UI`               | `true`                   | Serve the web UI at `/ui` (and redirect `/` to it). Its API calls still need a key. |
| `CITERAG_TENANT`           | `default`                | Tenant the CLI works on, like `--tenant`. Read from the environment only, not `.env`. |
| `CITERAG_ALLOW_PRIVATE_URLS` | `false`                | Allow URLs on private or internal addresses.     |
| `CITERAG_URL_TIMEOUT`      | `10`                     | Seconds allowed to download a URL, redirects included. |
| `CITERAG_JOB_WORKERS`      | `2`                      | Background ingestion jobs that run at the same time. |
| `CITERAG_JOB_TTL`          | `3600`                   | Seconds a finished job stays visible at `/jobs`. |
| `CITERAG_MAX_JOBS`         | `1000`                   | Jobs retained in memory; the oldest finished ones are dropped first. |
| `CITERAG_MAX_PENDING_JOBS` | `20`                     | Queued plus running jobs before new ones get `503`. Each holds its upload in memory. |
| `CITERAG_MAX_PENDING_JOBS_PER_TENANT` | unset          | Queued plus running jobs of one tenant before its new ones get `429`. Unset means no per-tenant cap. |
| `CITERAG_LOG_LEVEL`        | `INFO`                   | `DEBUG`, `INFO`, `WARNING`, `ERROR` or `CRITICAL`, for citerag and uvicorn. See [Observability](observability.md). |
| `CITERAG_LOG_FORMAT`       | `text`                   | `text`, `json` (one JSON object per line) or `none` (keep your own logging configuration). |
| `CITERAG_METRICS`          | `false`                  | Serve Prometheus metrics at `GET /metrics`. See [Metrics](observability.md#metrics). |
| `CITERAG_METRICS_TOKEN`    | *(empty)*                | If set, `/metrics` requires `Authorization: Bearer <token>`. API keys don't grant access. |
| `CITERAG_METRICS_TENANT_LABEL` | `false`              | Add a `tenant` label to the question, token and cost metrics. |

[models]: https://qdrant.github.io/fastembed/examples/Supported_Models/
[rerankers]: https://qdrant.github.io/fastembed/examples/Supported_Models/#supported-rerank-cross-encoder-models
