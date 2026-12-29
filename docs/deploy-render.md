# Deploy on Render

The checked-in [`deploy/render.yaml`](https://github.com/GuiDobelin/citerag/blob/main/deploy/render.yaml) Blueprint creates
one Docker web service from the repository `Dockerfile`, with `/health` as the
health check and a persistent disk mounted at `/data`.

## Prerequisites

- A Render account and a Git repository containing this project.
- The repository's `deploy/render.yaml` on the branch Render deploys.
- `ANTHROPIC_API_KEY` for Claude answers, or plan to set
  `CITERAG_GENERATOR=extractive` to run without an LLM.
- A strong `CITERAG_API_KEYS` value (use `citerag keygen` locally to generate
  an entry). Leave it unset only if the service is not publicly reachable.

## Deploy

1. In Render, choose **New → Blueprint** and connect the repository.
2. Select the branch containing `deploy/render.yaml` and set **Blueprint Path**
   to `deploy/render.yaml` (Render looks for `render.yaml` at the repository
   root by default). Render previews the service and disk; apply the Blueprint.
3. Open the new service's **Environment** page and set the two secrets marked
   `sync: false` in the Blueprint:

   ```text
   ANTHROPIC_API_KEY=<your Anthropic key>
   CITERAG_API_KEYS=default:<a-long-random-key>
   ```

4. Wait for the deploy and health check to pass, then test:

   ```sh
   curl -fsS "https://<your-service>.onrender.com/health"
   ```

You can also use the Render CLI with the Blueprint file; keep secrets in the
Render dashboard rather than committing them.

## Persistent storage and scaling

The default `CITERAG_STORE=memory` is file-backed under `CITERAG_DATA_DIR=/data`.
Keep the service at **one instance** while using it, and keep the persistent
disk attached; otherwise requests land on another instance with a different
store. For horizontal scaling, switch to Qdrant: set `CITERAG_STORE=qdrant` and
`CITERAG_QDRANT_URL` to a managed Qdrant URL, then re-ingest the documents.

The Docker image downloads the default embedding model at build time, but the
process still needs enough memory for FastEmbed plus the files and search
results it holds. The starter plan and a small disk are a good first step;
increase memory and disk if uploads or documents grow, and remember Render
persistent disks are billed separately from the service.
