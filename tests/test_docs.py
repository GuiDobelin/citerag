import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

from citerag.config import Settings

ROOT = Path(__file__).resolve().parent.parent
ROW = re.compile(r"^\| `(CITERAG_[A-Z0-9_]+)`", re.MULTILINE)
# Read by the CLI from the environment, not part of Settings.
CLI_ONLY = {"CITERAG_TENANT"}


def documented(page: str) -> set[str]:
    return set(ROW.findall((ROOT / page).read_text(encoding="utf-8")))


def settings_variables() -> set[str]:
    prefix = Settings.model_config["env_prefix"]
    names = set()
    for name, field in Settings.model_fields.items():
        alias = field.validation_alias
        names.add(alias.upper() if isinstance(alias, str) else f"{prefix}{name}".upper())
    return names


def test_settings_variables_follow_the_prefix():
    variables = settings_variables()
    assert "CITERAG_MAX_ANSWER_TOKENS" in variables
    assert all(v.startswith("CITERAG_") for v in variables)


@pytest.mark.parametrize("page", ["README.md", "docs/configuration.md"])
def test_every_setting_has_a_configuration_row(page):
    missing = settings_variables() - documented(page)
    assert not missing, f"Add a row to the configuration table in {page} for: {sorted(missing)}"


@pytest.mark.parametrize("page", ["README.md", "docs/configuration.md"])
def test_configuration_rows_name_real_settings(page):
    unknown = documented(page) - settings_variables() - CLI_ONLY
    assert not unknown, f"{page} documents variables citerag doesn't read: {sorted(unknown)}"


def test_docs_and_readme_document_the_same_variables():
    assert documented("README.md") == documented("docs/configuration.md")


def test_docs_build_without_warnings(tmp_path):
    pytest.importorskip("material", reason='needs the docs extra: pip install -e ".[docs]"')
    result = subprocess.run(
        [sys.executable, "-m", "mkdocs", "build", "--strict", "--site-dir", str(tmp_path)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        env={**os.environ, "NO_MKDOCS_2_WARNING": "1"},
    )
    assert result.returncode == 0, result.stderr
    assert (tmp_path / "index.html").exists()
    assert not (tmp_path / "demo").exists(), "docs/demo/ holds demo inputs, not pages"
