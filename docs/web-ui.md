# Web UI

`citerag serve` (or the Docker image) also serves a small web page at `/ui`, and `/` redirects
there. It is plain HTML, CSS and JavaScript shipped in the package: no build step, no
third-party scripts, and a strict Content-Security-Policy.

<p align="center">
  <img src="web-ui.png" alt="The citerag web UI: a documents panel with one of two documents selected, and an answer restricted to it with numbered citations and the quoted passages" width="760">
</p>

- **Chat:** answers stream in as they are written; each `[n]` marker links to the exact
  passage it cites. Stop cancels an answer, and Copy copies it with its sources.
- **Documents:** add files (picker, or drop them anywhere on the page) and web pages. They are
  ingested as [background jobs](api.md#background-ingestion) and each shows its progress or the
  API's error. Documents can be deleted from the list.
- **Ask about selected documents:** tick documents in the list to restrict the next questions
  to them (`doc_ids`); with none ticked, everything is searched. The row above the question box
  picks the retrieval mode (`hybrid`, `vector`, `keyword`, or the server's
  `CITERAG_RETRIEVAL_MODE`) and how many passages to retrieve (`top_k`, 1–50).
- **Authentication:** the page itself is public, but its API calls are not. When
  `CITERAG_API_KEYS` is set, type a key in the API key field; it is kept in `sessionStorage`
  for the tab and sent as a Bearer token. With several tenants, the key decides whose documents
  you see and search.

Set `CITERAG_UI=false` to turn the page off and serve only the API. (The screenshot uses the
offline extractive generator, so the answer quotes the passages verbatim.)
