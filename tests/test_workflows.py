"""Static checks of the GitHub Actions workflows that publish things (docs, releases)."""

import re
from pathlib import Path

import pytest
import yaml

WORKFLOWS = Path(__file__).resolve().parents[1] / ".github" / "workflows"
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
    configure = next(s for s in build["steps"] if s.get("id") == "pages")
    assert "github.event_name != 'pull_request'" in configure["if"]
    # A repository without Pages enabled skips the deploy instead of failing every push.
    assert configure["continue-on-error"] is True
    assert docs["jobs"]["deploy"]["if"] == "needs.build.outputs.deploy == 'true'"


def test_docs_workflow_permissions_are_least_privilege():
    docs = load("docs.yml")
    assert docs["permissions"] == {"contents": "read"}
    assert docs["jobs"]["build"]["permissions"] == {"contents": "read", "pages": "read"}
    assert docs["jobs"]["deploy"]["permissions"] == {"pages": "write", "id-token": "write"}
    assert docs["concurrency"]["cancel-in-progress"] is False
