# Getting started

## With Docker

```bash
git clone https://github.com/GuiDobelin/citerag && cd citerag
cp .env.example .env          # add your ANTHROPIC_API_KEY
docker compose up --build
```

Open http://localhost:8000 for the [web UI](web-ui.md). The API is at http://localhost:8000,
with interactive docs at http://localhost:8000/docs.
Supported uploads are PDF, DOCX, Markdown, plain text and HTML. For Word files, the body text,
tables and text boxes are indexed; headers, footers, footnotes and comments are not (yet).

```bash
curl -F "file=@contract.pdf" http://localhost:8000/documents
curl -X POST http://localhost:8000/documents/url \
     -H "Content-Type: application/json" \
     -d '{"url": "https://docs.python.org/3/tutorial/venv.html"}'
curl -X POST http://localhost:8000/query \
     -H "Content-Type: application/json" \
     -d '{"question": "What notice period does the contract require?"}'
```

## With pip

```bash
pip install "citerag[local] @ git+https://github.com/GuiDobelin/citerag"
export ANTHROPIC_API_KEY=sk-ant-...

citerag ingest ./docs          # index a folder
citerag ingest https://docs.python.org/3/tutorial/venv.html   # or a web page
citerag ask "Summarise the refund policy"   # streams the answer; --no-stream waits for it
citerag list                   # show indexed documents and their ids
citerag delete DOC_ID          # remove a document
citerag eval qa.jsonl          # score retrieval on labelled questions (see Evaluation)
citerag keygen acme            # make an API key and its CITERAG_API_KEYS entry
citerag serve                  # start the API on :8000
```

No API key? Run `CITERAG_GENERATOR=extractive citerag ask "..."` to get the best-matching
passages back verbatim, with no LLM involved. Add `--usage` to `citerag ask` to show
the model's input/output token counts and estimated USD cost after the answer (also with
`--no-stream`). When the price is unknown the line says `cost unknown`; no usage line
is printed if no model was called.
