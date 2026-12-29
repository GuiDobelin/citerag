# Deploy on Fly.io

The checked-in [`deploy/fly.toml`](https://github.com/GuiDobelin/citerag/blob/main/deploy/fly.toml) describes one Fly Machine
with an HTTP service on port 8000, an HTTP health check on `/health`, and a
volume mounted at `/data` for the file-backed store.

## Prerequisites

- A Fly.io account and the `flyctl` CLI (`fly auth login`).
- This repository checked out locally.
- `ANTHROPIC_API_KEY` for Claude answers, or `CITERAG_GENERATOR=extractive` to
  run without an LLM.
- A strong `CITERAG_API_KEYS` value from `citerag keygen` or your own secret.

## Deploy

From the repository root:

```sh
fly launch --config deploy/fly.toml --no-deploy --ha=false
fly volumes create citerag_data --region iad --size 1
fly secrets set --config deploy/fly.toml \
  ANTHROPIC_API_KEY="<your Anthropic key>" \
  CITERAG_API_KEYS="default:<a-long-random-key>"
fly deploy --config deploy/fly.toml --ha=false
```

The `fly launch` step can be skipped after the app exists; adjust the app name
and `primary_region` in `deploy/fly.toml` for your account. `--ha=false` keeps
the app at a single Machine (see below). Set secrets with
`fly secrets set`, never in the committed TOML. Check the deployment with:

```sh
curl -fsS "https://<your-app>.fly.dev/health"
```

## Persistent storage and scaling

The default `CITERAG_STORE=memory` keeps data under `CITERAG_DATA_DIR=/data`,
which is mounted from the `citerag_data` volume. Keep **one Machine** when
using the memory store: a second Machine has its own volume and will not see
the first one's data. To run more than one Machine, set `CITERAG_STORE=qdrant`
and `CITERAG_QDRANT_URL` to an external Qdrant URL (for example Qdrant Cloud),
and re-ingest into that collection.

The container image includes the default embedding model, but the Machine
needs memory for FastEmbed and for the requests it serves. Start with a small
shared-cpu Machine and a 1 GB volume; raise memory or volume size as the
document collection grows. Fly volumes are tied to a region, so create the
volume in the same region as `primary_region`.
