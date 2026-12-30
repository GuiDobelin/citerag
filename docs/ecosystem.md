# Ecosystem

Small, standalone tools built alongside citerag:

- [llm-cost](https://github.com/GuiDobelin/llm-cost): estimate token counts and API cost per
  model from the CLI or Python, including prompt-cache and long-context pricing.
- [bm25-tiny](https://github.com/GuiDobelin/bm25-tiny): Okapi BM25 / BM25+ keyword search in
  pure Python with no dependencies, with incremental updates, JSON persistence and a CLI.
- [html2md-clean](https://github.com/GuiDobelin/html2md-clean): turn web pages into clean
  Markdown with only the standard library, dropping navigation and boilerplate while keeping
  headings, lists, links, code and tables.
- [pdf2chunks](https://github.com/GuiDobelin/pdf2chunks): turn PDFs into JSONL chunks with page
  numbers and metadata, removing running headers, footers and hyphenation before chunking.
- [pii-redact](https://github.com/GuiDobelin/pii-redact): redact emails, phones, IBANs, cards
  and EN/PT/ES/DE national IDs with check-digit validation, as labels, masks or keyed
  pseudonyms, before text is ingested.
- [rag-eval-lite](https://github.com/GuiDobelin/rag-eval-lite): score any RAG pipeline from a
  JSONL file: recall, MRR, MAP and nDCG at k, plus answer faithfulness judged by Claude, with
  `--min` thresholds for CI gates.
- [citerag-mcp](https://github.com/GuiDobelin/citerag-mcp): an MCP server that lets Claude
  Desktop, Claude Code, Cursor and other MCP clients ask your citerag documents and get answers
  with numbered sources, with read-only and opt-in delete modes.
- [prompt-snapshot](https://github.com/GuiDobelin/prompt-snapshot): snapshot tests for LLM
  prompts: a pytest fixture that stores the exact prompt your code builds, fails with a readable
  diff and token delta when it changes, and a CLI with a prompt-size budget for CI.
- [embed-cache](https://github.com/GuiDobelin/embed-cache): a SQLite disk cache for embeddings
  that wraps any embedding function, so re-ingesting a corpus or rerunning a retrieval eval only
  embeds text it hasn't seen, with a per-model dimension check and a `stats`/`clear` CLI.
- [docs-linkcheck](https://github.com/GuiDobelin/docs-linkcheck): an offline checker for relative
  links and `#anchors` in Markdown, using GitHub or MkDocs heading rules. It catches renamed
  headings, moved files and case mismatches without the network, with GitHub annotations for CI
  and a pre-commit hook.
