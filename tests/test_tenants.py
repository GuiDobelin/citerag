import threading

import pytest
from conftest import BERLIN, LISBON, poll
from fastapi.testclient import TestClient

from citerag import pipeline
from citerag.api import create_app, get_job_manager, get_keyring, get_registry
from citerag.auth import KeyRing
from citerag.config import Settings
from citerag.embeddings import HashEmbedder
from citerag.fetch import FetchedDocument
from citerag.pipeline import RAG, store_for
from citerag.store import MemoryStore
from citerag.tenants import RAGRegistry

ACME_KEY = "acme-key-0123456789abcdef"
GLOBEX_KEY = "globex-key-0123456789abcdef"
ACME = {"X-API-Key": ACME_KEY}
GLOBEX = {"X-API-Key": GLOBEX_KEY}


def settings(tmp_path, **overrides) -> Settings:
    return Settings(
        embedder="hash", generator="extractive", data_dir=tmp_path, _env_file=None, **overrides
    )


class CountingEmbedder(HashEmbedder):
    created = 0

    def __init__(self, dim: int = 512) -> None:
        super().__init__(dim)
        CountingEmbedder.created += 1


@pytest.fixture
def counting_embedder(monkeypatch):
    CountingEmbedder.created = 0
    monkeypatch.setattr(pipeline, "HashEmbedder", CountingEmbedder)
    return CountingEmbedder


def test_registry_shares_models_and_separates_stores(tmp_path, counting_embedder):
    registry = RAGRegistry.from_settings(settings(tmp_path))
    acme, globex = registry.get("acme"), registry.get("globex")
    assert registry.get("acme") is acme
    assert acme.store is not globex.store
    assert acme.embedder is globex.embedder
    assert acme.generator is globex.generator
    assert acme.fetcher is globex.fetcher
    assert counting_embedder.created == 1
    assert registry.tenants() == ["acme", "globex"]


def test_registry_is_lazy(tmp_path, counting_embedder):
    registry = RAGRegistry.from_settings(settings(tmp_path))
    assert counting_embedder.created == 0
    assert registry.tenants() == []


@pytest.mark.parametrize("name", ["", "Acme", "../etc", "a/b", "x" * 64])
def test_registry_rejects_invalid_tenant_names(tmp_path, name):
    registry = RAGRegistry.from_settings(settings(tmp_path))
    with pytest.raises(ValueError, match="Invalid tenant name"):
        registry.get(name)
    assert registry.tenants() == []


def test_registry_builds_each_tenant_once_under_concurrency(tmp_path):
    builds: list[str] = []
    gate = threading.Barrier(8)

    def build(tenant: str) -> RAG:
        builds.append(tenant)
        return RAG.from_settings(settings(tmp_path), tenant)

    registry = RAGRegistry(build)
    results: list[RAG] = []

    def worker() -> None:
        gate.wait()
        results.append(registry.get("acme"))

    threads = [threading.Thread(target=worker) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert builds == ["acme"]
    assert all(r is results[0] for r in results)


def test_default_tenant_keeps_the_existing_index(tmp_path):
    # An index written before tenants existed lives directly in CITERAG_DATA_DIR.
    legacy = RAG.from_settings(settings(tmp_path))
    doc = legacy.ingest("lisbon.txt", LISBON.encode())
    registry = RAGRegistry.from_settings(settings(tmp_path))
    assert [d.doc_id for d in registry.get("default").documents()] == [doc.doc_id]
    assert registry.get("acme").documents() == []


def test_memory_store_paths(tmp_path):
    registry = RAGRegistry.from_settings(settings(tmp_path))
    registry.get("default").ingest("lisbon.txt", LISBON.encode())
    registry.get("acme").ingest("berlin.txt", BERLIN.encode())
    assert (tmp_path / "chunks.json").exists()
    assert (tmp_path / "tenants" / "acme" / "chunks.json").exists()


def test_store_failure_does_not_reload_the_models(tmp_path, counting_embedder, monkeypatch):
    registry = RAGRegistry.from_settings(settings(tmp_path))
    real = pipeline.MemoryStore

    def unreachable(path=None):
        if path is not None:
            raise ConnectionError("store down")
        return real()

    monkeypatch.setattr(pipeline, "MemoryStore", unreachable)
    for _ in range(3):
        with pytest.raises(ConnectionError):
            registry.get("acme")
    assert registry.tenants() == []
    monkeypatch.setattr(pipeline, "MemoryStore", real)
    assert registry.get("acme").documents() == []
    assert counting_embedder.created == 1


def test_with_store_keeps_settings_and_has_its_own_keyword_index(tmp_path):
    base = RAG.from_settings(settings(tmp_path, top_k=2, retrieval_mode="keyword", rrf_k=7))
    base.ingest("lisbon.txt", LISBON.encode())
    base.retrieve("Lisbon")  # builds base's keyword index
    other = base.with_store(MemoryStore())
    assert (other.top_k, other.retrieval_mode, other.rrf_k) == (2, "keyword", 7)
    assert other.retrieve("Lisbon") == []
    assert other._lock is not base._lock
    assert len(base.retrieve("Lisbon")) == 1


def test_tenant_index_persists_across_registries(tmp_path):
    first = RAGRegistry.from_settings(settings(tmp_path))
    doc = first.get("acme").ingest("berlin.txt", BERLIN.encode())
    assert (tmp_path / "tenants" / "acme" / "chunks.json").exists()
    restarted = RAGRegistry.from_settings(settings(tmp_path))
    assert [d.doc_id for d in restarted.get("acme").documents()] == [doc.doc_id]


def test_qdrant_collection_names(tmp_path):
    pytest.importorskip("qdrant_client")
    s = settings(tmp_path, store="qdrant", qdrant_collection="docs")
    assert store_for(s, "default", 8)._collection == "docs"
    assert store_for(s, "acme", 8)._collection == "docs__acme"


def test_store_for_validates_the_tenant(tmp_path):
    with pytest.raises(ValueError):
        store_for(settings(tmp_path), "../escape", 8)


@pytest.fixture
def tenants(tmp_path, job_manager):
    """A client whose API keys belong to two tenants, each with its own index on disk."""
    app = create_app()
    registry = RAGRegistry.from_settings(settings(tmp_path, chunk_size=200, top_k=3))
    app.dependency_overrides[get_registry] = lambda: registry
    app.dependency_overrides[get_job_manager] = lambda: job_manager
    ring = KeyRing.parse(f"acme:{ACME_KEY},globex:{GLOBEX_KEY}")
    app.dependency_overrides[get_keyring] = lambda: ring
    return TestClient(app)


def upload(client, name: str, text: str, headers: dict) -> str:
    files = {"file": (name, text.encode(), "text/plain")}
    response = client.post("/documents", files=files, headers=headers)
    assert response.status_code == 201, response.text
    return response.json()["doc_id"]


def test_tenants_only_list_their_own_documents(tenants):
    lisbon = upload(tenants, "lisbon.txt", LISBON, ACME)
    berlin = upload(tenants, "berlin.txt", BERLIN, GLOBEX)
    assert [d["doc_id"] for d in tenants.get("/documents", headers=ACME).json()] == [lisbon]
    assert [d["doc_id"] for d in tenants.get("/documents", headers=GLOBEX).json()] == [berlin]


@pytest.mark.parametrize("path", ["/query", "/query/stream"])
def test_tenants_only_query_their_own_documents(tenants, path):
    upload(tenants, "lisbon.txt", LISBON, ACME)
    question = {"question": "Where is Web Summit held?"}
    own = tenants.post(path, json=question, headers=ACME)
    other = tenants.post(path, json=question, headers=GLOBEX)
    assert own.status_code == other.status_code == 200
    assert "lisbon.txt" in own.text
    assert "lisbon.txt" not in other.text


def test_tenants_cannot_delete_each_others_documents(tenants):
    lisbon = upload(tenants, "lisbon.txt", LISBON, ACME)
    assert tenants.delete(f"/documents/{lisbon}", headers=GLOBEX).status_code == 404
    assert len(tenants.get("/documents", headers=ACME).json()) == 1
    assert tenants.delete(f"/documents/{lisbon}", headers=ACME).status_code == 204


def test_same_file_in_two_tenants_is_two_documents(tenants):
    acme_id = upload(tenants, "lisbon.txt", LISBON, ACME)
    globex_id = upload(tenants, "lisbon.txt", LISBON, GLOBEX)
    # Content-addressed ids match, but deleting one tenant's copy leaves the other's.
    assert acme_id == globex_id
    assert tenants.delete(f"/documents/{acme_id}", headers=ACME).status_code == 204
    assert len(tenants.get("/documents", headers=GLOBEX).json()) == 1


def test_background_upload_goes_to_the_callers_index(tenants):
    files = {"file": ("lisbon.txt", LISBON.encode(), "text/plain")}
    response = tenants.post("/documents?wait=false", files=files, headers=ACME)
    assert response.status_code == 202
    job_id = response.json()["id"]
    job = poll(TestClient(tenants.app, headers=ACME), job_id)
    assert job["status"] == "succeeded"
    assert len(tenants.get("/documents", headers=ACME).json()) == 1
    assert tenants.get("/documents", headers=GLOBEX).json() == []


def submit_upload(client, text: str, headers: dict) -> str:
    files = {"file": ("doc.txt", text.encode(), "text/plain")}
    response = client.post("/documents?wait=false", files=files, headers=headers)
    assert response.status_code == 202, response.text
    return response.json()["id"]


def test_tenants_only_list_their_own_jobs(tenants):
    acme_job = submit_upload(tenants, LISBON, ACME)
    globex_job = submit_upload(tenants, BERLIN, GLOBEX)
    poll(TestClient(tenants.app, headers=ACME), acme_job)
    poll(TestClient(tenants.app, headers=GLOBEX), globex_job)

    assert [j["id"] for j in tenants.get("/jobs", headers=ACME).json()] == [acme_job]
    assert [j["id"] for j in tenants.get("/jobs", headers=GLOBEX).json()] == [globex_job]
    succeeded = tenants.get("/jobs", params={"status": "succeeded"}, headers=GLOBEX).json()
    assert [j["id"] for j in succeeded] == [globex_job]


def test_another_tenants_job_is_not_found(tenants):
    job_id = submit_upload(tenants, LISBON, ACME)
    poll(TestClient(tenants.app, headers=ACME), job_id)

    other = tenants.get(f"/jobs/{job_id}", headers=GLOBEX)
    unknown = tenants.get("/jobs/0123456789abcdef0123456789abcdef", headers=GLOBEX)
    # Same status and body as an unknown id, so ids cannot be probed.
    assert other.status_code == unknown.status_code == 404
    assert other.json() == unknown.json()
    assert tenants.get(f"/jobs/{job_id}", headers=ACME).status_code == 200


def test_background_url_goes_to_the_callers_index_and_jobs(tenants, monkeypatch):
    # Tenants share one fetcher, so faking it for acme fakes it for everyone.
    fetcher = tenants.app.dependency_overrides[get_registry]().get("acme").fetcher
    monkeypatch.setattr(fetcher, "validate", lambda url: None)
    monkeypatch.setattr(
        fetcher,
        "fetch",
        lambda url: FetchedDocument(url=url, filename="page.txt", data=LISBON.encode()),
    )

    response = tenants.post(
        "/documents/url", json={"url": "https://example.com/page", "wait": False}, headers=ACME
    )
    assert response.status_code == 202, response.text
    job = poll(TestClient(tenants.app, headers=ACME), response.json()["id"])

    assert job["status"] == "succeeded"
    assert [d["source"] for d in tenants.get("/documents", headers=ACME).json()] == [
        "https://example.com/page"
    ]
    assert tenants.get("/documents", headers=GLOBEX).json() == []
    assert tenants.get("/jobs", headers=GLOBEX).json() == []


def test_without_api_keys_jobs_belong_to_the_default_tenant(rag, job_manager):
    app = create_app()
    app.dependency_overrides[get_registry] = lambda: RAGRegistry(lambda tenant: rag)
    app.dependency_overrides[get_job_manager] = lambda: job_manager
    app.dependency_overrides[get_keyring] = lambda: KeyRing()
    client = TestClient(app)

    job_id = submit_upload(client, LISBON, {})
    poll(client, job_id)

    assert [j["id"] for j in client.get("/jobs").json()] == [job_id]
    assert job_manager.list(tenant="default")[0].id == job_id
