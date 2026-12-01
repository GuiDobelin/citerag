import hashlib
import re

from typer.testing import CliRunner

from citerag.auth import KeyRing
from citerag.cli import app

runner = CliRunner()


def _keygen(*args: str) -> tuple[str, str]:
    result = runner.invoke(app, ["keygen", *args])
    assert result.exit_code == 0, result.output
    key_line, entry_line = result.stdout.splitlines()
    assert key_line.startswith("key:")
    assert entry_line.startswith("entry:")
    return key_line.split()[1], entry_line.split()[1]


def test_printed_hash_matches_printed_key():
    key, entry = _keygen()
    tenant, _, digest = entry.partition(":")
    assert tenant == "default"
    assert digest == "sha256:" + hashlib.sha256(key.encode()).hexdigest()


def test_two_runs_give_different_keys():
    first, _ = _keygen()
    second, _ = _keygen()
    assert first != second


def test_key_is_long_and_url_safe():
    key, _ = _keygen()
    assert len(key) >= 43
    assert re.fullmatch(r"[A-Za-z0-9_-]+", key)


def test_custom_tenant():
    _, entry = _keygen("acme")
    assert entry.startswith("acme:sha256:")


def test_entry_is_accepted_and_resolves_the_key():
    key, entry = _keygen("acme")
    ring = KeyRing.parse(entry)
    assert ring.tenant_for(key) == "acme"
    assert ring.tenant_for(key + "x") is None


def test_invalid_tenant_is_rejected_without_printing_a_key():
    # Only the exit code is checked: Rich wraps and colours the CLI error box (forced on in CI).
    for bad in ["Acme", "a b", "-acme", "x" * 64, "a:b", ""]:
        result = runner.invoke(app, ["keygen", "--", bad])
        assert result.exit_code == 2, bad
        assert "key:" not in result.output
        assert "entry:" not in result.output


def test_listed_in_help():
    result = runner.invoke(app, ["--help"])
    assert "keygen" in result.stdout
