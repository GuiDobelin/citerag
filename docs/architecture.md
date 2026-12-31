# Architecture

## How it works

```text
upload ─▶ load (PDF/DOCX/text/HTML) ─▶ chunk ─┬▶ embed (local) ─▶ vector store ─┐
                                              └▶ BM25 keyword index ────────────┤
                                                                                │
question ─▶ vector + keyword search ─▶ RRF ─▶ (rerank) ─▶ top-k chunks ◀────────┘
                                                            │
                                                            ▼
          Claude (each chunk sent as a citable document) ─▶ answer + quotes
```

Retrieval is **hybrid** by default. Vector search finds passages that mean the same thing as
the question; BM25 finds exact terms that embeddings tend to blur, such as error codes, names
or IDs. Each side returns `4 × top_k` candidates and the two rankings are merged with
[Reciprocal Rank Fusion][rrf] (`score = Σ 1 / (60 + rank)`), which only looks at positions, so
the two scores never need calibrating. The keyword index is kept in memory, built from the
store on the first query and rebuilt when another process changes a shared Qdrant collection.

[rrf]: https://plg.uwaterloo.ca/~gvcormac/cormacksigir09-rrf.pdf

Reranking is optional. With `CITERAG_RERANKER=fastembed`, a small cross-encoder reads the
question together with each of the best 20 candidates and reorders them before the top `k`
go to Claude. Embeddings compare the question and a passage that were encoded separately; a
cross-encoder sees both at once, so it is better at telling a passage that *answers* the
question from one that merely shares its words. It costs latency (about 0.3 s per question
for 20 full-size chunks on a laptop CPU with the default model), and the model (~90 MB) is
downloaded on first use.

Documents are identified by a hash of their content, so uploading the same file twice replaces
it instead of duplicating it.

## Scaling

- **More documents:** set `CITERAG_STORE=qdrant`. `docker compose --profile qdrant up` starts
  one alongside the API.
- **More traffic:** with Qdrant the vectors live outside the API, so you can run several
  replicas behind a load balancer, and ingest into the same Qdrant with the CLI while the API
  runs. Each process keeps its own BM25 index in memory; every write to the collection stores
  a new token in its metadata, and a process that sees the token change rebuilds its index
  from Qdrant before the next keyword or hybrid query. That needs Qdrant 1.16 or newer (the
  compose file uses it). The rebuild reads every chunk, so with a large collection and frequent
  ingestion it adds latency to the first query after each change; `CITERAG_RETRIEVAL_MODE=vector`
  avoids it. The file-backed `memory` store is for a single process: it is read once at start.
- **Background jobs:** jobs live in the memory of the API process that accepted them. They
  are lost on restart, and with several replicas each one only knows its own jobs, so poll
  `GET /jobs/{job_id}` through sticky sessions or on the same instance. The indexed documents
  themselves are in the store and are not affected.
- **Deploying:** there are guides for [Render](deploy-render.md),
  [Fly.io](deploy-fly.md) and [Kubernetes](deploy-kubernetes.md) with the Helm chart in
  [`charts/citerag`](https://github.com/GuiDobelin/citerag/tree/main/charts/citerag), which
  refuses several replicas on the `memory` store.
- **Costs:** lower `CITERAG_CLAUDE_EFFORT` or `CITERAG_TOP_K`, or use a smaller model.
