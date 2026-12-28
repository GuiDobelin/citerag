# Releasing citerag

## Prepare and verify a release

1. Move the Unreleased changelog entries under the new version and release date in
   [CHANGELOG.md](CHANGELOG.md).
2. Set the same version in `pyproject.toml` and `src/citerag/__init__.py`. The release
   workflow requires these values and the Git tag `vX.Y.Z` to match.
3. In a clean checkout of the release candidate, run the normal development checks and
   a local package build:

   ```bash
   python -m pip install -e ".[dev]" build twine
   ruff check .
   ruff format --check .
   pytest -q
   python -m build
   python -m twine check --strict dist/*
   ```

   The CI `package` job also installs the wheel in a fresh virtual environment and
   checks `citerag --help`, `import citerag.client` and the installed UI and typing
   resources outside the source tree.
   No publish action, API key or running RAG service is needed for these checks.
4. Once the checks pass, the maintainer can create the matching tag and GitHub
   release with the changelog notes. The existing
   [release workflow](.github/workflows/release.yml) triggers on release publication;
   it verifies the version and rebuilds the source distribution and wheel.

## Enable PyPI Trusted Publishing

The GitHub release workflow already defines a PyPI publish job. Until the
maintainer registers a trusted publisher on PyPI, that job cannot publish the
package. Before publishing a release intended for PyPI, configure a pending
trusted publisher for the project:

- PyPI project: `citerag`
- Owner: `GuiDobelin`
- Repository: `citerag`
- Workflow: `release.yml`
- GitHub environment: `pypi`

Use [PyPI's Trusted Publishing documentation](https://docs.pypi.org/trusted-publishers/creating-a-project-through-oidc/)
for the pending publisher setup. If the project already exists on PyPI, add the
publisher in that project's settings instead. Configure the matching GitHub
environment and its protection rules as appropriate. The existing workflow
uses short-lived OIDC credentials; no PyPI upload token is required.

The regular pull-request CI package job is build-and-check only. It never
uploads artifacts to PyPI.
