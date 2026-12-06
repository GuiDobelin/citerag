import logging

import pytest
from conftest import LISBON, HeldExecutor
from fastapi.testclient import TestClient

from citerag.api import create_app, get_job_manager, get_keyring, get_rag
from citerag.auth import DEFAULT_TENANT, APIKeyConfigError, KeyRing, hash_key, validate_tenant
from citerag.config import Settings
from citerag.jobs import JobManager

ACME_KEY = "acme-key-0123456789abcdef"
GLOBEX_KEY = "globex-key-0123456789abcdef"


def test_parse_plain_and_hashed_keys():
    ring = KeyRing.parse(f"acme:{ACME_KEY}, globex:{hash_key(GLOBEX_KEY)}")
    assert ring.enabled
    assert ring.tenants == {"acme", "globex"}
    assert ring.tenant_for(ACME_KEY) == "acme"
    assert ring.tenant_for(GLOBEX_KEY) == "globex"
    assert ring.tenant_for(hash_key(GLOBEX_KEY)) is None  # the hash is not itself a key
    assert ring.tenant_for("nope-nope-nope-nope") is None
    assert ring.tenant_for("") is None


def test_parse_accepts_newlines_blank_entries_and_several_keys_per_tenant():
    other = "acme-rotated-key-0123456789"
    ring = KeyRing.parse(f"\n  acme : {ACME_KEY} \n\n,acme:{other},\n")
    assert ring.tenants == {"acme"}
    assert ring.tenant_for(ACME_KEY) == ring.tenant_for(other) == "acme"


def test_hashed_key_is_case_insensitive():
    ring = KeyRing.parse(f"acme:sha256:{hash_key(ACME_KEY).removeprefix('sha256:').upper()}")
    assert ring.tenant_for(ACME_KEY) == "acme"


def test_empty_spec_disables_authentication():
    for spec in ("", "  ", ",\n,"):
        assert not KeyRing.parse(spec).enabled


@pytest.mark.parametrize(
    "spec, message",
    [
        ("no-colon-here-0123456789", "expected 'tenant:key'"),
        (f"acme:{ACME_KEY[:18]},{ACME_KEY[18:]}", "cannot contain a comma"),
        ("acme:", "expected 'tenant:key'"),
        (f"Acme:{ACME_KEY}", "Invalid tenant name"),
        (f"../etc:{ACME_KEY}", "Invalid tenant name"),
        (f":{ACME_KEY}", "Invalid tenant name"),
        ("acme:short", "at least 16 characters"),
        ("acme:sha256:abc", "64 hex digits"),
        (f"acme:{ACME_KEY},globex:{ACME_KEY}", "tenants 'acme' and 'globex'"),
        (f"acme:{ACME_KEY},globex:{hash_key(ACME_KEY)}", "tenants 'acme' and 'globex'"),
    ],
)
def test_parse_rejects_invalid_entries(spec, message):
    with pytest.raises(APIKeyConfigError, match=message):
        KeyRing.parse(spec)


def test_parse_errors_do_not_reveal_the_key():
    secret = "supersecretvalue"
    with pytest.raises(APIKeyConfigError) as info:
        KeyRing.parse(f"Bad Tenant:{secret}")
    assert secret not in str(info.value)
    assert "entry 1" in str(info.value)


def test_same_key_twice_for_one_tenant_is_allowed():
    assert KeyRing.parse(f"acme:{ACME_KEY},acme:{hash_key(ACME_KEY)}").tenants == {"acme"}


@pytest.mark.parametrize("name", [DEFAULT_TENANT, "a", "team-1", "team_2", "x" * 63])
def test_valid_tenant_names(name):
    assert validate_tenant(name) == name


@pytest.mark.parametrize("name", ["", "A", "-team", "_team", "te am", "té", "x" * 64, "a/b"])
def test_invalid_tenant_names(name):
    with pytest.raises(ValueError):
        validate_tenant(name)


def test_settings_keep_the_keys_out_of_repr():
    settings = Settings(api_keys=f"acme:{ACME_KEY}")
    assert ACME_KEY not in repr(settings)
    assert settings.api_keys.get_secret_value() == f"acme:{ACME_KEY}"


@pytest.fixture
def secured(rag, job_manager):
    """A test client whose API requires the acme or globex key."""
    app = create_app()
    app.dependency_overrides[get_rag] = lambda: rag
    app.dependency_overrides[get_job_manager] = lambda: job_manager
    ring = KeyRing.parse(f"acme:{ACME_KEY},globex:{hash_key(GLOBEX_KEY)}")
    app.dependency_overrides[get_keyring] = lambda: ring
    return TestClient(app)


def upload(client, **headers):
    files = {"file": ("lisbon.txt", LISBON.encode(), "text/plain")}
    return client.post("/documents", files=files, headers=headers)


def test_one_tenant_at_its_job_cap_does_not_block_another(secured):
    jobs = JobManager(executor=HeldExecutor(), max_pending_per_tenant=1)
    secured.app.dependency_overrides[get_job_manager] = lambda: jobs
    files = {"file": ("lisbon.txt", LISBON.encode(), "text/plain")}

    def submit(key):
        return secured.post(
            "/documents", params={"wait": "false"}, files=files, headers={"X-API-Key": key}
        )

    assert submit(ACME_KEY).status_code == 202
    assert submit(ACME_KEY).status_code == 429
    assert submit(GLOBEX_KEY).status_code == 202


def test_health_and_docs_stay_public(secured):
    assert secured.get("/health").status_code == 200
    assert secured.get("/openapi.json").status_code == 200
    assert secured.get("/docs").status_code == 200


@pytest.mark.parametrize(
    "method, path",
    [
        ("get", "/documents"),
        ("post", "/documents"),
        ("post", "/documents/url"),
        ("delete", "/documents/abc"),
        ("post", "/query"),
        ("post", "/query/stream"),
        ("get", "/jobs"),
        ("get", "/jobs/abc"),
    ],
)
def test_every_other_route_requires_a_key(secured, method, path):
    response = secured.request(method, path)
    assert response.status_code == 401
    assert response.json() == {"detail": "Missing API key."}
    assert response.headers["www-authenticate"] == "Bearer"


def test_bearer_and_x_api_key_are_accepted(secured):
    assert upload(secured, authorization=f"Bearer {ACME_KEY}").status_code == 201
    assert secured.get("/documents", headers={"X-API-Key": ACME_KEY}).status_code == 200
    # The hashed entry authenticates with the original key.
    assert secured.get("/documents", headers={"X-API-Key": GLOBEX_KEY}).status_code == 200


@pytest.mark.parametrize(
    "headers",
    [
        {"authorization": "Bearer wrong-key-0123456789"},
        {"X-API-Key": "wrong-key-0123456789"},
        {"X-API-Key": hash_key(GLOBEX_KEY)},
        {"authorization": f"Bearer {ACME_KEY}x"},
    ],
)
def test_wrong_keys_are_rejected(secured, headers):
    response = secured.get("/documents", headers=headers)
    assert response.status_code == 401
    assert response.json() == {"detail": "Invalid API key."}
    assert response.headers["www-authenticate"] == "Bearer"


def test_bearer_takes_precedence_over_x_api_key(secured):
    headers = {"authorization": "Bearer wrong-key-0123456789", "X-API-Key": ACME_KEY}
    assert secured.get("/documents", headers=headers).status_code == 401


def test_other_authorization_schemes_count_as_missing(secured):
    response = secured.get("/documents", headers={"authorization": f"Basic {ACME_KEY}"})
    assert response.json() == {"detail": "Missing API key."}
    headers = {"authorization": f"Basic {ACME_KEY}", "X-API-Key": ACME_KEY}
    assert secured.get("/documents", headers=headers).status_code == 200


def test_open_api_without_keys(client):
    # The `client` fixture configures no keys: no header needed, as before.
    assert upload(client).status_code == 201


def test_openapi_lists_both_security_schemes(secured):
    spec = secured.get("/openapi.json").json()
    schemes = spec["components"]["securitySchemes"]
    assert schemes["HTTPBearer"]["scheme"] == "bearer"
    assert schemes["APIKeyHeader"]["in"] == "header"
    assert schemes["APIKeyHeader"]["name"] == "X-API-Key"
    assert "401" in spec["paths"]["/query"]["post"]["responses"]
    assert "security" not in spec["paths"]["/health"]["get"]


def test_startup_fails_on_malformed_keys(monkeypatch):
    monkeypatch.setattr("citerag.api.get_settings", lambda: Settings(api_keys="acme:short"))
    get_keyring.cache_clear()
    try:
        with pytest.raises(APIKeyConfigError), TestClient(create_app()):
            pass
    finally:
        get_keyring.cache_clear()


def test_startup_logs_when_authentication_is_off(monkeypatch, caplog):
    monkeypatch.setattr("citerag.api.get_settings", lambda: Settings(api_keys=""))
    get_keyring.cache_clear()
    try:
        with caplog.at_level(logging.WARNING, logger="citerag.api"), TestClient(create_app()):
            pass
    finally:
        get_keyring.cache_clear()
    assert "does not require authentication" in caplog.text
