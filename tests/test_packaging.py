"""Checks on the actual source distribution, without network access."""

import shutil
import tarfile
from pathlib import Path, PurePosixPath

from hatchling.builders.sdist import SdistBuilder


def test_sdist_excludes_local_files(tmp_path):
    root = Path(__file__).resolve().parents[1]
    project = tmp_path / "project"
    project.mkdir()
    # A throwaway source tree ensures the test exercises exclusions, even in CI
    # where these local folders may not exist. Nothing is created in the checkout.
    for filename in (".gitignore", "pyproject.toml", "README.md", "LICENSE"):
        shutil.copy2(root / filename, project / filename)
    shutil.copytree(
        root / "src", project / "src", ignore=shutil.ignore_patterns("__pycache__", "*.pyc")
    )

    local_files = (
        ".venv/local.txt",
        ".pytest_cache/local.txt",
        ".ruff_cache/local.txt",
        "data/local.txt",
        "src/citerag/__pycache__/local.pyc",
        ".env",
    )
    for relative in local_files:
        path = project / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("synthetic local-only content", encoding="utf-8")

    [sdist] = SdistBuilder(str(project)).build(
        directory=str(tmp_path / "dist"), versions=["standard"]
    )
    with tarfile.open(sdist, "r:gz") as archive:
        # The archive has a single name-version root directory.
        names = {
            PurePosixPath(*PurePosixPath(name).parts[1:]).as_posix() for name in archive.getnames()
        }

    for relative in local_files:
        assert relative not in names
    # Avoid a vacuous pass if the build omitted the project itself.
    assert {"pyproject.toml", "README.md", "src/citerag/client.py", "src/citerag/py.typed"} <= names
