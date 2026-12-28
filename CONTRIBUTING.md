# Contributing

Thanks for helping out. Bug reports, ideas and pull requests are all welcome.

1. Open an issue first for anything bigger than a small fix, so we can agree on the approach.
2. Fork, create a branch, and set up the dev environment:
   ```bash
   python -m venv .venv && source .venv/bin/activate
   pip install -e ".[dev]"
   ```
3. Add tests for your change. Tests must run offline: use `HashEmbedder` and a fake LLM client
   (see `tests/test_pipeline.py`).
4. Make sure `pytest`, `ruff check .` and `ruff format --check .` pass. The web UI's
   JavaScript helpers are tested with `node --test tests/js/*.test.mjs`, which `pytest` also
   runs when Node.js is installed.
   The exact request sent to Claude (system prompt, document blocks, options) is pinned in
   `tests/snapshots/claude_request.txt`. If you change it on purpose, regenerate the file with
   `CITERAG_UPDATE_SNAPSHOTS=1 pytest tests/test_request_snapshot.py` and commit the diff.
   Documentation changes go in `docs/` (and the README section it repeats, if any). Preview
   them with `mkdocs serve`; `mkdocs build --strict` must pass (the tests run it).
5. Open a pull request describing what changed and why.

For the maintainer release checklist and package smoke checks, see [RELEASING.md](RELEASING.md).

Good first contributions are listed under the
[`good first issue`](https://github.com/GuiDobelin/citerag/labels/good%20first%20issue) label.
