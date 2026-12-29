"""Static checks of the GitHub Actions workflows that publish things (docs, releases)."""

import re
import shlex
import tomllib
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
WORKFLOWS = ROOT / ".github" / "workflows"
PINNED = re.compile(r"^[\w.-]+/[\w.-]+(/[\w./-]+)?@[0-9a-f]{40}$")


def load(name: str) -> dict:
    return yaml.safe_load((WORKFLOWS / name).read_text(encoding="utf-8"))


def triggers(workflow: dict) -> dict:
    # YAML 1.1 reads the bare key `on` as the boolean True.
    return workflow.get("on", workflow.get(True))


@pytest.mark.parametrize("name", ["docs.yml", "release.yml"])
def test_publishing_workflows_pin_actions_by_commit(name):
    for job in load(name)["jobs"].values():
        for step in job["steps"]:
            if "uses" in step:
                assert PINNED.match(step["uses"]), f"{name}: {step['uses']} is not pinned to a SHA"


def test_docs_workflow_builds_pull_requests_and_deploys_main():
    docs = load("docs.yml")
    on = triggers(docs)
    assert on["push"]["branches"] == ["main"]
    assert "docs/**" in on["pull_request"]["paths"]
    build = docs["jobs"]["build"]
    strict = [s for s in build["steps"] if s.get("run", "").startswith("mkdocs build")]
    assert strict and "--strict" in strict[0]["run"]
    check = next(s for s in build["steps"] if s.get("id") == "pages")
    assert "pull_request" in check["if"]
    # Only a 404 (Pages not enabled) skips the deploy; any other error fails the run.
    assert "HTTP 404" in check["run"] and "exit 1" in check["run"]
    assert "continue-on-error" not in check
    gated = [s for s in build["steps"] if "uses" in s and "pages" in s["uses"]]
    assert len(gated) == 2
    assert all("steps.pages.outputs.enabled" in s["if"] for s in gated)
    assert "needs.build.outputs.deploy" in docs["jobs"]["deploy"]["if"]


def test_docs_workflow_installs_the_docs_extra():
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    extra = pyproject["project"]["optional-dependencies"]["docs"]
    steps = load("docs.yml")["jobs"]["build"]["steps"]
    install = next(s["run"] for s in steps if s.get("run", "").startswith("pip install"))
    assert shlex.split(install)[2:] == extra


def test_docs_workflow_permissions_are_least_privilege():
    docs = load("docs.yml")
    assert docs["permissions"] == {"contents": "read"}
    assert docs["jobs"]["build"]["permissions"] == {"contents": "read", "pages": "read"}
    assert docs["jobs"]["deploy"]["permissions"] == {"pages": "write", "id-token": "write"}
    # Deployments are never cancelled half-way; only pull request builds are.
    assert docs["concurrency"]["cancel-in-progress"] == "${{ github.event_name == 'pull_request' }}"
