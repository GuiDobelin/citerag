import json
import re

import pytest
from conftest import BERLIN, LISBON
from typer.testing import CliRunner

from citerag.cli import app
from citerag.pipeline import RAG

runner = CliRunner()


@pytest.fixture(autouse=True)
def offline_settings(tmp_path, monkeypatch):
    """Real `RAG.from_settings` over `tmp_path`, with offline models and no `.env`."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("CITERAG_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("CITERAG_EMBEDDER", "hash")
    monkeypatch.setenv("CITERAG_GENERATOR", "extractive")
    monkeypatch.setenv("CITERAG_STORE", "memory")
    monkeypatch.delenv("CITERAG_TENANT", raising=False)
    (tmp_path / "lisbon.txt").write_text(LISBON)
    (tmp_path / "berlin.txt").write_text(BERLIN)


def plain(text: str) -> str:
    """CLI output without colours, Rich's box borders or line wrapping: Rich forces colour
    under GITHUB_ACTIONS and wraps its error panel."""
    text = re.sub(r"\x1b\[[0-9;]*m", "", text)
    return " ".join(re.sub(r"[│╭╮╰╯─]", " ", text).split())


def cli(*args: str, env: dict | None = None):
    result = runner.invoke(app, list(args), env=env)
    assert result.exit_code == 0, result.output
    return result.stdout


def test_documents_are_only_listed_for_their_tenant():
    cli("--tenant", "acme", "ingest", "lisbon.txt")
    cli("ingest", "berlin.txt")

    assert "lisbon.txt" in cli("--tenant", "acme", "list")
    assert "berlin.txt" not in cli("--tenant", "acme", "list")
    assert "berlin.txt" in cli("list")
    assert "lisbon.txt" not in cli("list")
    assert cli("--tenant", "globex", "list") == "No documents indexed.\n"


def test_questions_are_only_answered_from_the_tenants_documents():
    cli("--tenant", "acme", "ingest", "lisbon.txt")

    own = cli("--tenant", "acme", "ask", "--no-stream", "Where is Web Summit held?")
    other = cli("--tenant", "globex", "ask", "--no-stream", "Where is Web Summit held?")
    assert "lisbon.txt" in own
    assert "lisbon.txt" not in other


def test_delete_only_reaches_the_tenants_index():
    cli("--tenant", "acme", "ingest", "lisbon.txt")
    [doc] = RAG.from_settings(tenant="acme").documents()
    doc_id = doc.doc_id

    result = runner.invoke(app, ["--tenant", "globex", "delete", doc_id])
    assert result.exit_code == 1
    assert doc_id in cli("--tenant", "acme", "list")
    cli("--tenant", "acme", "delete", doc_id)
    assert cli("--tenant", "acme", "list") == "No documents indexed.\n"


def test_eval_scores_the_tenants_index(tmp_path):
    cli("--tenant", "acme", "ingest", "lisbon.txt")
    dataset = tmp_path / "eval.jsonl"
    dataset.write_text(json.dumps({"question": "Web Summit", "relevant": ["lisbon.txt"]}) + "\n")

    acme = json.loads(cli("--tenant", "acme", "eval", str(dataset), "--json", "--mode", "keyword"))
    default = runner.invoke(app, ["eval", str(dataset), "--json", "--mode", "keyword"])
    assert acme[0]["recall"] == 1.0
    assert json.loads(default.stdout)[0]["recall"] == 0.0
    assert "not indexed" in default.stderr


def test_tenant_can_be_set_in_the_environment():
    cli("ingest", "lisbon.txt", env={"CITERAG_TENANT": "acme"})

    assert "lisbon.txt" in cli("--tenant", "acme", "list")
    assert "lisbon.txt" in cli("list", env={"CITERAG_TENANT": "acme"})
    # The option overrides the environment.
    assert "lisbon.txt" not in cli("--tenant", "default", "list", env={"CITERAG_TENANT": "acme"})


def test_tenants_use_the_same_directories_as_the_api(tmp_path):
    cli("--tenant", "acme", "ingest", "lisbon.txt")
    cli("ingest", "berlin.txt")

    assert (tmp_path / "data" / "tenants" / "acme" / "chunks.json").exists()
    assert (tmp_path / "data" / "chunks.json").exists()


@pytest.mark.parametrize("name", ["Acme", "../escape", "", "-x"])
def test_invalid_tenant_names_are_rejected(name):
    result = runner.invoke(app, ["--tenant", name, "list"])

    assert result.exit_code == 2
    assert "Invalid tenant name" in plain(result.output)
    assert "'--tenant'" in plain(result.output)


def test_invalid_tenant_in_the_environment_is_rejected():
    result = runner.invoke(app, ["list"], env={"CITERAG_TENANT": "Not Valid"})

    assert result.exit_code == 2
    assert "Invalid tenant name" in plain(result.output)


def test_help_mentions_the_tenant_option():
    result = runner.invoke(app, ["--help"])

    assert result.exit_code == 0
    assert "--tenant" in plain(result.stdout)
    assert "CITERAG_TENANT" in plain(result.stdout)


def test_keygen_defaults_to_the_global_tenant():
    from_option = cli("--tenant", "acme", "keygen")
    from_env = cli("keygen", env={"CITERAG_TENANT": "globex"})
    explicit = cli("--tenant", "acme", "keygen", "initech")

    assert "entry:  acme:sha256:" in from_option
    assert "entry:  globex:sha256:" in from_env
    assert "entry:  initech:sha256:" in explicit
    assert "entry:  default:sha256:" in cli("keygen")


def test_keygen_rejects_an_invalid_global_tenant():
    result = runner.invoke(app, ["--tenant", "Bad", "keygen"])
    assert result.exit_code == 2
    assert "Invalid tenant name" in plain(result.output)


def test_serve_starts_with_an_invalid_tenant_in_the_environment_and_warns(monkeypatch):
    import uvicorn

    calls = []
    monkeypatch.setattr(uvicorn, "run", lambda *a, **k: calls.append((a, k)))
    result = runner.invoke(app, ["serve"], env={"CITERAG_TENANT": "Not Valid"})

    assert result.exit_code == 0, result.output
    assert len(calls) == 1
    assert "--tenant is ignored by serve" in plain(result.stderr)


def test_serve_does_not_warn_for_the_default_tenant(monkeypatch):
    import uvicorn

    monkeypatch.setattr(uvicorn, "run", lambda *a, **k: None)
    result = runner.invoke(app, ["serve"])

    assert result.exit_code == 0
    assert result.stderr == ""
