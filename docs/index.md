# citerag

**Ask questions about your documents and get answers with citations you can check.**

citerag is a self-hostable retrieval-augmented generation (RAG) service. Upload PDFs, Word (DOCX),
Markdown (`.md`, `.markdown`), reStructuredText (`.rst`), CSV, JSON, text or HTML files, then ask
questions over HTTP, from the command line, from Python or in the browser. Every answer points to
the exact passage, file and page it came from, so you can verify it.

```text
$ citerag ask "What notice period does the contract require?"
Either party may terminate the agreement with 60 days' written notice. [1]

Sources:
  [1] services-agreement.pdf, p. 7: "Either party may terminate this Agreement upon sixty (60) days' written notice..."
```

![citerag ingesting two Markdown files and streaming an answer with its sources](demo.svg)

<small>The demo runs offline with the `extractive` generator; regenerate it with
`python scripts/make_demo.py`.</small>

## Why citerag

- **Verifiable answers.** Uses Claude's built-in citations API: quotes are returned by the model
  against the retrieved passages, not pasted in afterwards.
- **Runs locally by default.** Embeddings are computed on your machine with
  [fastembed](https://github.com/qdrant/fastembed). Only the retrieved passages are sent to the LLM,
  and an offline `extractive` mode sends nothing at all.
- **Starts small, scales out.** Start with the built-in file-backed store; switch to
  [Qdrant](https://qdrant.tech) with one environment variable when you outgrow it.
- **Small and readable.** Typed Python, easy to fork and extend.

## Where to go next

- [Getting started](getting-started.md): run it with Docker or pip and ask your first question.
- [Configuration](configuration.md): every environment variable and its default.
- [HTTP API](api.md) and [Python client](python-client.md): integrate citerag into your app.
- [Architecture](architecture.md): how retrieval works and how to scale it.
- [Observability](observability.md) and [Evaluation](evaluation.md): run it in production and
  measure retrieval quality.
