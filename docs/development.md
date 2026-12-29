# Development

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest
ruff check . && ruff format --check .
```

Tests use a fake LLM client and a hashing embedder, so they run offline and free.

- If you change the CLI output, regenerate the demo with `python scripts/make_demo.py`;
  a test fails while `docs/demo.svg` is out of date.
- After changing retrieval, chunking or the files in `benchmarks/`, rerun
  `python scripts/benchmark.py --embedder hash` and paste the output into the
  [Benchmark](evaluation.md#benchmark) section of the README and of these docs; a test fails
  while either is out of date.

## Documentation

This site is built with [MkDocs](https://www.mkdocs.org/) and
[Material for MkDocs](https://squidfunk.github.io/mkdocs-material/) from the `docs/` folder.
The `docs` extra (included in `dev`) installs both:

```bash
pip install -e ".[docs]"
mkdocs serve          # live preview at http://127.0.0.1:8000
mkdocs build --strict # what the tests run: fails on broken links or missing pages
```

The `Docs` workflow (`.github/workflows/docs.yml`) runs the strict build on pull requests that
touch the site and publishes `main` to <https://guidobelin.github.io/citerag/>. A fork or a copy
of the repository needs GitHub Pages enabled once, with source "GitHub Actions" under
Settings → Pages; until then the workflow builds the site and skips the deploy with a warning.

A test also fails when a setting in `src/citerag/config.py` has no row in the
[Configuration](configuration.md) table.

See [CONTRIBUTING.md](https://github.com/GuiDobelin/citerag/blob/main/CONTRIBUTING.md) for how to
propose a change.
