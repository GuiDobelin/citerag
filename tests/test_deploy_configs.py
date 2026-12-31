import re
import tomllib
from pathlib import Path

import yaml
from test_docs import settings_variables

ROOT = Path(__file__).resolve().parents[1]


def test_render_blueprint_parses_and_only_uses_real_settings():
    config = yaml.safe_load((ROOT / "deploy" / "render.yaml").read_text(encoding="utf-8"))
    service = config["services"][0]
    assert service["type"] == "web"
    assert service["runtime"] == "docker"
    assert service["healthCheckPath"] == "/health"
    assert service["disk"]["mountPath"] == "/data"
    env = {item["key"]: item for item in service["envVars"]}
    for key in env:
        if key.startswith("CITERAG_"):
            assert key in settings_variables(), f"{key} is not a Settings field"
    for secret_key in ("ANTHROPIC_API_KEY", "CITERAG_API_KEYS"):
        assert env[secret_key].get("sync") is False
        assert "value" not in env[secret_key]
    dumped = yaml.safe_dump(config).lower()
    assert "sk-ant-" not in dumped
    assert "default:" not in dumped


def test_fly_config_parses_and_only_uses_real_settings():
    config = tomllib.loads((ROOT / "deploy" / "fly.toml").read_text(encoding="utf-8"))
    assert config["http_service"]["internal_port"] == 8000
    assert config["http_service"]["checks"][0]["path"] == "/health"
    assert config["mounts"]["destination"] == "/data"
    env = config["env"]
    for key in env:
        if key.startswith("CITERAG_"):
            assert key in settings_variables(), f"{key} is not a Settings field"
    assert "ANTHROPIC_API_KEY" not in env
    assert "CITERAG_API_KEYS" not in env
    text = (ROOT / "deploy" / "fly.toml").read_text(encoding="utf-8")
    assert not re.search(r"(?:sk-ant-|api[_-]?key\s*=\s*\"[^\"]+\")", text, re.I)


def test_deploy_guides_are_linked_from_nav():
    nav = yaml.safe_load((ROOT / "mkdocs.yml").read_text(encoding="utf-8"))
    deploy = next(
        section["Deploy"]
        for section in nav["nav"]
        if isinstance(section, dict) and "Deploy" in section
    )
    assert deploy == [
        {"Render": "deploy-render.md"},
        {"Fly.io": "deploy-fly.md"},
        {"Kubernetes (Helm)": "deploy-kubernetes.md"},
    ]
    for page in (next(iter(item.values())) for item in deploy):
        assert (ROOT / "docs" / page).is_file()
