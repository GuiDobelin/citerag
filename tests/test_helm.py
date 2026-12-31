"""Checks of the Helm chart in charts/citerag.

The rendering tests need the `helm` binary and are skipped without it, unless
CITERAG_REQUIRE_HELM=1 (set in CI) turns a missing binary into a failure.
"""

import base64
import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml
from test_docs import settings_variables

import citerag

ROOT = Path(__file__).resolve().parents[1]
CHART = ROOT / "charts" / "citerag"
QDRANT_VALUES = CHART / "ci" / "qdrant-values.yaml"

HELM = shutil.which("helm")
if HELM is None and os.environ.get("CITERAG_REQUIRE_HELM") == "1":
    raise RuntimeError("CITERAG_REQUIRE_HELM=1 but helm is not on PATH")
needs_helm = pytest.mark.skipif(HELM is None, reason="helm is not installed")


def helm(*args: str, check: bool = True) -> subprocess.CompletedProcess:
    result = subprocess.run([HELM, *args], capture_output=True, text=True, timeout=60, check=False)
    if check and result.returncode != 0:
        pytest.fail(f"helm {' '.join(args)} failed:\n{result.stdout}\n{result.stderr}")
    return result


def render(*args: str) -> dict[tuple[str, str], dict]:
    out = helm("template", "rag", str(CHART), *args).stdout
    docs = [doc for doc in yaml.safe_load_all(out) if doc]
    return {(doc["kind"], doc["metadata"]["name"]): doc for doc in docs}


def render_error(*args: str) -> str:
    result = helm("template", "rag", str(CHART), *args, check=False)
    assert result.returncode != 0, "rendering should have failed"
    return result.stderr


def deployment(manifests: dict) -> dict:
    return manifests[("Deployment", "rag-citerag")]


def container(manifests: dict) -> dict:
    return deployment(manifests)["spec"]["template"]["spec"]["containers"][0]


def env(manifests: dict) -> dict[str, dict]:
    return {item["name"]: item for item in container(manifests)["env"]}


def test_chart_app_version_matches_the_package():
    chart = yaml.safe_load((CHART / "Chart.yaml").read_text(encoding="utf-8"))
    assert chart["appVersion"] == citerag.__version__
    assert chart["name"] == "citerag"


def test_chart_only_mentions_real_settings_and_holds_no_secrets():
    files = [*CHART.rglob("*.yaml"), *CHART.rglob("*.tpl"), *CHART.rglob("*.txt")]
    text = "\n".join(path.read_text(encoding="utf-8") for path in files)
    for name in set(re.findall(r"\bCITERAG_[A-Z_]+\b", text)):
        assert name in settings_variables(), f"{name} is not a Settings field"
    values = yaml.safe_load((CHART / "values.yaml").read_text(encoding="utf-8"))
    assert values["secrets"] == {"anthropicApiKey": "", "apiKeys": ""}
    assert "sk-ant-" not in text


@needs_helm
@pytest.mark.parametrize("values", [[], ["-f", str(QDRANT_VALUES)]], ids=["default", "qdrant"])
def test_helm_lint(values):
    helm("lint", "--strict", str(CHART), *values)


@needs_helm
def test_default_values_render_one_hardened_pod_with_a_volume():
    manifests = render()
    kinds = sorted(kind for kind, _ in manifests)
    assert kinds == ["Deployment", "PersistentVolumeClaim", "Service", "ServiceAccount"]

    spec = deployment(manifests)["spec"]
    assert spec["replicas"] == 1
    assert spec["strategy"] == {"type": "Recreate"}
    pod = spec["template"]["spec"]
    assert pod["securityContext"]["runAsNonRoot"] is True
    assert pod["automountServiceAccountToken"] is False
    assert pod["volumes"] == [
        {"name": "data", "persistentVolumeClaim": {"claimName": "rag-citerag-data"}}
    ]

    main = container(manifests)
    assert main["image"] == f"citerag:{citerag.__version__}"
    assert main["securityContext"]["allowPrivilegeEscalation"] is False
    assert main["securityContext"]["capabilities"]["drop"] == ["ALL"]
    assert main["volumeMounts"] == [{"name": "data", "mountPath": "/data"}]
    for probe in ("startupProbe", "livenessProbe", "readinessProbe"):
        assert main[probe]["httpGet"] == {"path": "/health", "port": "http"}
    assert main["resources"]["limits"]["memory"]

    variables = env(manifests)
    assert variables["CITERAG_STORE"]["value"] == "memory"
    assert variables["CITERAG_DATA_DIR"]["value"] == "/data"
    assert "ANTHROPIC_API_KEY" not in variables
    assert "CITERAG_API_KEYS" not in variables

    claim = manifests[("PersistentVolumeClaim", "rag-citerag-data")]
    assert claim["spec"]["resources"]["requests"]["storage"] == "1Gi"
    assert claim["metadata"]["annotations"]["helm.sh/resource-policy"] == "keep"
    assert manifests[("Service", "rag-citerag")]["spec"]["ports"][0]["port"] == 8000


@needs_helm
def test_qdrant_values_render_replicas_without_a_volume():
    manifests = render("-f", str(QDRANT_VALUES))
    assert ("PersistentVolumeClaim", "rag-citerag-data") not in manifests
    assert ("Secret", "rag-citerag") not in manifests

    spec = deployment(manifests)["spec"]
    assert spec["replicas"] == 3
    assert "strategy" not in spec
    assert "volumes" not in spec["template"]["spec"]
    assert "volumeMounts" not in container(manifests)

    variables = env(manifests)
    assert variables["CITERAG_STORE"]["value"] == "qdrant"
    assert variables["CITERAG_QDRANT_URL"]["value"].startswith("http://qdrant.")
    assert variables["CITERAG_QDRANT_COLLECTION"]["value"] == "citerag"
    assert variables["CITERAG_LOG_FORMAT"]["value"] == "json"
    for name, key in (
        ("ANTHROPIC_API_KEY", "ANTHROPIC_API_KEY"),
        ("CITERAG_API_KEYS", "CITERAG_API_KEYS"),
    ):
        ref = variables[name]["valueFrom"]["secretKeyRef"]
        assert ref == {"name": "citerag-secrets", "key": key}

    assert manifests[("Service", "rag-citerag")]["spec"]["sessionAffinity"] == "ClientIP"
    ingress = manifests[("Ingress", "rag-citerag")]["spec"]
    assert ingress["ingressClassName"] == "nginx"
    assert ingress["tls"] == [{"hosts": ["citerag.example.com"], "secretName": "citerag-tls"}]
    backend = ingress["rules"][0]["http"]["paths"][0]["backend"]["service"]
    assert backend == {"name": "rag-citerag", "port": {"name": "http"}}


@needs_helm
def test_secret_values_create_a_secret_and_roll_the_pods_when_it_changes():
    args = ["--set", "secrets.anthropicApiKey=test-anthropic", "--set", "secrets.apiKeys=a:k1"]
    manifests = render(*args)
    secret = manifests[("Secret", "rag-citerag")]
    assert base64.b64decode(secret["data"]["ANTHROPIC_API_KEY"]) == b"test-anthropic"
    assert base64.b64decode(secret["data"]["CITERAG_API_KEYS"]) == b"a:k1"
    ref = env(manifests)["CITERAG_API_KEYS"]["valueFrom"]["secretKeyRef"]
    assert ref == {"name": "rag-citerag", "key": "CITERAG_API_KEYS"}

    annotations = deployment(manifests)["spec"]["template"]["metadata"]["annotations"]
    changed = render(*args[:3], "secrets.apiKeys=a:k2")
    changed_annotations = deployment(changed)["spec"]["template"]["metadata"]["annotations"]
    assert annotations["checksum/secret"] != changed_annotations["checksum/secret"]


@needs_helm
def test_only_the_configured_secret_key_is_referenced():
    manifests = render("--set", "secrets.apiKeys=a:k1")
    variables = env(manifests)
    assert "ANTHROPIC_API_KEY" not in variables
    assert set(manifests[("Secret", "rag-citerag")]["data"]) == {"CITERAG_API_KEYS"}


@needs_helm
def test_existing_secret_refs_are_required_and_can_be_turned_off():
    args = ["--set", "existingSecret=mine", "--set", "secretKeys.anthropicApiKey=claude"]
    variables = env(render(*args))
    # Not optional: a missing Secret or key blocks the pod instead of disabling auth.
    assert variables["ANTHROPIC_API_KEY"]["valueFrom"]["secretKeyRef"] == {
        "name": "mine",
        "key": "claude",
    }
    assert "optional" not in variables["CITERAG_API_KEYS"]["valueFrom"]["secretKeyRef"]

    variables = env(render("--set", "existingSecret=mine", "--set", "secretKeys.anthropicApiKey="))
    assert "ANTHROPIC_API_KEY" not in variables
    assert "CITERAG_API_KEYS" in variables


@needs_helm
def test_disabled_persistence_uses_an_empty_dir_and_an_existing_claim_is_reused():
    manifests = render("--set", "persistence.enabled=false")
    assert ("PersistentVolumeClaim", "rag-citerag-data") not in manifests
    volumes = deployment(manifests)["spec"]["template"]["spec"]["volumes"]
    assert volumes == [{"name": "data", "emptyDir": {}}]

    manifests = render("--set", "persistence.existingClaim=my-data")
    assert ("PersistentVolumeClaim", "rag-citerag-data") not in manifests
    volumes = deployment(manifests)["spec"]["template"]["spec"]["volumes"]
    assert volumes == [{"name": "data", "persistentVolumeClaim": {"claimName": "my-data"}}]


@needs_helm
def test_several_replicas_with_the_memory_store_fail_with_a_clear_message():
    error = render_error("--set", "replicaCount=2")
    assert "memory store only supports one replica" in error
    assert "store=qdrant" in error


@needs_helm
@pytest.mark.parametrize(
    ("args", "message"),
    [
        (["--set", "store=qdrant"], "store=qdrant needs qdrant.url"),
        (["--set", "store=postgres"], 'store must be "memory" or "qdrant"'),
        (
            ["--set", "extraEnv[0].name=CITERAG_STORE", "--set", "extraEnv[0].value=qdrant"],
            "extraEnv may not set CITERAG_STORE",
        ),
        (
            ["--set", "extraEnv[0].name=ANTHROPIC_API_KEY", "--set", "extraEnv[0].value=x"],
            "extraEnv may not set ANTHROPIC_API_KEY",
        ),
        (
            ["--set", "existingSecret=mine", "--set", "secrets.apiKeys=a:k1"],
            "set either existingSecret or secrets.anthropicApiKey/secrets.apiKeys, not both",
        ),
    ],
    ids=[
        "qdrant-without-url",
        "unknown-store",
        "managed-setting",
        "secret-in-plain-env",
        "existing-and-inline-secrets",
    ],
)
def test_invalid_values_fail_to_render(args, message):
    assert message in render_error(*args)
