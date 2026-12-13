import numpy as np
import pytest
from conftest import BERLIN, LISBON

from citerag.config import Settings
from citerag.embeddings import HashEmbedder
from citerag.llm import ExtractiveGenerator
from citerag.models import Chunk, Done
from citerag.pipeline import RAG
from citerag.store import MemoryStore

RARE = "Error code ZX-4471 means the flux capacitor overheated."


class BlindEmbedder:
    """Puts every text at the same point, so vector ranking ignores the words entirely."""

    dim = 4

    def embed(self, texts: list[str]) -> np.ndarray:
        return np.tile(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), (len(texts), 1))


def _rag(tmp_path, mode="hybrid", embedder=None, store=None) -> RAG:
    return RAG(
        embedder=embedder or HashEmbedder(),
        store=store or MemoryStore(tmp_path / "store"),
        generator=ExtractiveGenerator(),
        chunk_size=200,
        chunk_overlap=20,
        top_k=1,
        retrieval_mode=mode,
    )


def _ingest_corpus(rag: RAG) -> None:
    # The rare document is ingested last; with identical vectors the vector store keeps
    # insertion order, so a vector-only ranker returns a filler document first.
    for n in range(5):
        rag.ingest(f"filler{n}.txt", f"Filler document number {n} about trams.".encode())
    rag.ingest("lisbon.txt", LISBON.encode())
    rag.ingest("rare.txt", RARE.encode())


def test_hybrid_finds_a_rare_exact_term_the_vector_ranker_misses(tmp_path):
    question = "What does ZX-4471 mean?"
    vector = _rag(tmp_path / "v", "vector", BlindEmbedder())
    _ingest_corpus(vector)
    assert vector.retrieve(question)[0].chunk.source != "rare.txt"

    hybrid = _rag(tmp_path / "h", "hybrid", BlindEmbedder())
    _ingest_corpus(hybrid)
    assert hybrid.retrieve(question)[0].chunk.source == "rare.txt"
    assert hybrid.ask(question).citations[0].source == "rare.txt"


def test_vector_mode_reproduces_plain_vector_search(tmp_path):
    rag = _rag(tmp_path, "vector")
    rag.ingest("lisbon.txt", LISBON.encode())
    rag.ingest("berlin.md", BERLIN.encode())
    question = "Which city hosts Web Summit?"
    expected = rag.store.search(rag.embedder.embed([question])[0], 3)
    assert rag.retrieve(question, 3) == expected
    assert rag._keyword_index is None  # vector mode never builds the keyword index


def test_keyword_mode_uses_bm25_only(tmp_path):
    rag = _rag(tmp_path, "keyword", BlindEmbedder())
    _ingest_corpus(rag)
    assert rag.retrieve("ZX-4471")[0].chunk.source == "rare.txt"
    assert rag.retrieve("no shared words") == []


@pytest.mark.parametrize("mode", ["keyword", "hybrid"])
def test_deleting_a_document_removes_it_from_keyword_results(tmp_path, mode):
    rag = _rag(tmp_path, mode, BlindEmbedder())
    _ingest_corpus(rag)
    rare_id = next(d.doc_id for d in rag.documents() if d.source == "rare.txt")
    assert rag.delete(rare_id) is True
    assert rag.delete(rare_id) is False
    hits = rag.retrieve("ZX-4471", 10)
    assert all(h.chunk.doc_id != rare_id for h in hits)


def test_reingest_replaces_keyword_entries(tmp_path):
    rag = _rag(tmp_path, "keyword")
    rag.ingest("rare.txt", RARE.encode())
    rag.ingest("rare.txt", RARE.encode())
    assert len(rag._keywords()) == 1


def test_doc_ids_filter_applies_to_both_retrievers(tmp_path):
    rag = _rag(tmp_path, "hybrid", BlindEmbedder())
    _ingest_corpus(rag)
    lisbon_id = next(d.doc_id for d in rag.documents() if d.source == "lisbon.txt")
    hits = rag.retrieve("ZX-4471 trams", 10, doc_ids=[lisbon_id])
    assert hits and {h.chunk.doc_id for h in hits} == {lisbon_id}


def test_keyword_index_is_rebuilt_from_a_persisted_store(tmp_path):
    first = _rag(tmp_path, "vector", BlindEmbedder())
    _ingest_corpus(first)
    # A new process: the store loads from disk and the keyword index is rebuilt from it.
    restarted = _rag(tmp_path, "hybrid", BlindEmbedder())
    assert restarted._keyword_index is None  # built lazily, not on construction
    assert len(restarted._keywords()) == len(restarted.store.chunks())
    assert restarted.retrieve("ZX-4471")[0].chunk.source == "rare.txt"


def test_keyword_index_is_rebuilt_from_qdrant():
    pytest.importorskip("qdrant_client")
    from citerag.store import QdrantStore

    store = QdrantStore(":memory:", "test", BlindEmbedder.dim)
    chunk = Chunk(id="r:0", doc_id="r", source="rare.txt", text=RARE)
    store.add([chunk], BlindEmbedder().embed([RARE]))
    assert store.chunks() == [chunk]
    rag = RAG(BlindEmbedder(), store, ExtractiveGenerator(), top_k=1, retrieval_mode="keyword")
    assert rag.retrieve("ZX-4471")[0].chunk == chunk


class CountingStore(MemoryStore):
    """A MemoryStore that counts full reads, to see when the keyword index is rebuilt."""

    def __init__(self) -> None:
        super().__init__()
        self.full_reads = 0

    def chunks(self) -> list[Chunk]:
        self.full_reads += 1
        return super().chunks()


class SharedStore(CountingStore):
    """Stands in for a store shared between processes: `generation` moves on every write."""

    def __init__(self) -> None:
        super().__init__()
        self.writes = 0

    def add(self, chunks, vectors) -> None:
        super().add(chunks, vectors)
        self.writes += 1

    def delete(self, doc_id: str) -> bool:
        deleted = super().delete(doc_id)
        self.writes += deleted
        return deleted

    def generation(self) -> str:
        return str(self.writes)


@pytest.mark.parametrize("mode", ["keyword", "hybrid"])
def test_keyword_index_sees_writes_from_another_process(tmp_path, mode):
    store = SharedStore()
    api = _rag(tmp_path, mode, BlindEmbedder(), store)
    cli = _rag(tmp_path, mode, BlindEmbedder(), store)  # the same store, its own index
    api.ingest("lisbon.txt", LISBON.encode())
    assert not any(h.chunk.source == "rare.txt" for h in api.retrieve("ZX-4471", k=5))

    cli.ingest("rare.txt", RARE.encode())
    assert api.retrieve("ZX-4471")[0].chunk.source == "rare.txt"

    rare = next(d for d in cli.documents() if d.source == "rare.txt")
    assert cli.delete(rare.doc_id)
    assert not any(h.chunk.source == "rare.txt" for h in api.retrieve("ZX-4471", k=5))


def test_keyword_index_is_not_rebuilt_while_the_generation_is_unchanged(tmp_path):
    store = SharedStore()
    rag = _rag(tmp_path, "keyword", store=store)
    rag.ingest("lisbon.txt", LISBON.encode())
    for _ in range(3):
        rag.retrieve("tram")
    assert store.full_reads == 1


def test_memory_store_index_is_built_once(tmp_path):
    store = CountingStore()
    rag = _rag(tmp_path, "hybrid", store=store)
    rag.retrieve("tram")
    rag.ingest("lisbon.txt", LISBON.encode())
    for _ in range(3):
        rag.retrieve("tram")
    assert store.full_reads == 1  # later ingests update the index in place


def test_qdrant_keyword_index_sees_writes_from_another_process():
    pytest.importorskip("qdrant_client")
    from citerag.store import QdrantStore

    store = QdrantStore(":memory:", "test", BlindEmbedder.dim)
    assert store.generation() is None
    api = RAG(BlindEmbedder(), store, ExtractiveGenerator(), top_k=1, retrieval_mode="hybrid")
    cli = api.with_store(store)
    api.ingest("lisbon.txt", LISBON.encode())
    assert api.retrieve("ZX-4471")[0].chunk.source == "lisbon.txt"
    first = store.generation()

    cli.ingest("rare.txt", RARE.encode())
    assert store.generation() not in (None, first)
    assert api.retrieve("ZX-4471")[0].chunk.source == "rare.txt"

    after_ingest = store.generation()
    assert not store.delete("unknown")
    assert store.generation() == after_ingest  # nothing changed, nothing to rebuild
    rare = next(d for d in cli.documents() if d.source == "rare.txt")
    assert cli.delete(rare.doc_id)
    assert store.generation() != after_ingest
    assert api.retrieve("ZX-4471")[0].chunk.source == "lisbon.txt"


def test_qdrant_write_succeeds_when_the_server_has_no_collection_metadata(caplog):
    pytest.importorskip("qdrant_client")
    from citerag.store import QdrantStore

    store = QdrantStore(":memory:", "test", BlindEmbedder.dim)

    def unsupported(*args, **kwargs):
        raise RuntimeError("Unknown field: metadata")

    store._client.update_collection = unsupported
    chunk = Chunk(id="r:0", doc_id="r", source="rare.txt", text=RARE)
    with caplog.at_level("WARNING", logger="citerag.store"):
        store.add([chunk], BlindEmbedder().embed([RARE]))
        store.add([chunk], BlindEmbedder().embed([RARE]))
        assert store.delete("r")
    assert store.chunks() == []
    assert store.generation() is None
    # One warning per write whose change other processes won't see.
    assert len([r for r in caplog.records if "Qdrant 1.16" in r.getMessage()]) == 3


def test_keyword_search_survives_an_unreachable_store_once_the_index_is_built(tmp_path, caplog):
    store = SharedStore()
    rag = _rag(tmp_path, "keyword", store=store)
    rag.ingest("rare.txt", RARE.encode())
    cold = _rag(tmp_path, "keyword", store=store)
    assert rag.retrieve("ZX-4471")[0].chunk.source == "rare.txt"  # builds rag's index

    _unreachable(store)
    with pytest.raises(ConnectionError):
        cold.retrieve("ZX-4471")  # no index yet, nothing to fall back on
    with caplog.at_level("WARNING", logger="citerag.pipeline"):
        assert rag.retrieve("ZX-4471")[0].chunk.source == "rare.txt"
    assert "last keyword index" in caplog.text


def _unreachable(store) -> None:
    def generation():
        raise ConnectionError("store unreachable")

    store.generation = generation


def test_retrieval_mode_is_validated(tmp_path):
    with pytest.raises(ValueError):
        _rag(tmp_path, "semantic")


def test_settings_default_to_hybrid(monkeypatch, tmp_path):
    monkeypatch.delenv("CITERAG_RETRIEVAL_MODE", raising=False)
    assert Settings(_env_file=None).retrieval_mode == "hybrid"
    monkeypatch.setenv("CITERAG_RETRIEVAL_MODE", "vector")
    monkeypatch.setenv("CITERAG_EMBEDDER", "hash")
    monkeypatch.setenv("CITERAG_GENERATOR", "extractive")
    monkeypatch.setenv("CITERAG_DATA_DIR", str(tmp_path))
    rag = RAG.from_settings()
    assert rag.retrieval_mode == "vector"
    assert rag.rrf_k == 60


def test_constructing_rag_does_not_read_the_whole_store(tmp_path):
    store = MemoryStore(tmp_path / "store")
    calls = []
    store.chunks = lambda: calls.append(1) or []
    rag = _rag(tmp_path, "hybrid", store=store)
    assert calls == []  # e.g. `citerag ingest` never pays for the index
    rag.retrieve("anything")
    rag.retrieve("anything")
    assert calls == [1]


class FailingStore(MemoryStore):
    fail_on: str = ""

    def add(self, chunks, vectors):
        if self.fail_on == "add":
            raise OSError("disk full")
        super().add(chunks, vectors)

    def delete(self, doc_id):
        if self.fail_on == "delete":
            raise ConnectionError("store unreachable")
        return super().delete(doc_id)


def test_failed_store_add_does_not_leave_stale_keyword_hits(tmp_path):
    store = FailingStore(tmp_path / "store")
    rag = _rag(tmp_path, "keyword", BlindEmbedder(), store=store)
    rag.ingest("rare.txt", RARE.encode())
    assert rag.retrieve("ZX-4471")
    store.fail_on = "add"
    with pytest.raises(OSError):
        rag.ingest("rare.txt", RARE.encode())  # delete succeeded, add failed: doc is gone
    assert rag.retrieve("ZX-4471") == []


def test_failed_store_delete_keeps_keyword_hits(tmp_path):
    store = FailingStore(tmp_path / "store")
    rag = _rag(tmp_path, "keyword", BlindEmbedder(), store=store)
    doc = rag.ingest("rare.txt", RARE.encode())
    rag.retrieve("ZX-4471")
    store.fail_on = "delete"
    with pytest.raises(ConnectionError):
        rag.delete(doc.doc_id)
    store.fail_on = ""
    assert rag.retrieve("ZX-4471")[0].chunk.doc_id == doc.doc_id


@pytest.mark.parametrize("k", [0, -1])
def test_retrieve_rejects_non_positive_k(tmp_path, k):
    rag = _rag(tmp_path)
    rag.ingest("lisbon.txt", LISBON.encode())
    with pytest.raises(ValueError):
        rag.retrieve("Lisbon", k)


def test_rrf_k_is_validated_on_construction(tmp_path):
    with pytest.raises(ValueError):
        RAG(HashEmbedder(), MemoryStore(), ExtractiveGenerator(), rrf_k=-1)


def test_retrieve_rejects_invalid_per_query_mode(tmp_path):
    rag = _rag(tmp_path, "hybrid", BlindEmbedder())
    _ingest_corpus(rag)
    with pytest.raises(ValueError, match="mode must be one of"):
        rag.retrieve("ZX-4471", mode="semantic")


def test_retrieval_mode_can_be_overridden_per_query(tmp_path):
    rag = _rag(tmp_path, "hybrid", BlindEmbedder())
    _ingest_corpus(rag)
    question = "What does ZX-4471 mean?"
    default_answer = rag.ask(question)

    assert rag.retrieve(question, mode="vector")[0].chunk.source != "rare.txt"
    assert rag.retrieve(question, mode="keyword")[0].chunk.source == "rare.txt"
    assert rag.ask(question, mode="keyword").citations[0].source == "rare.txt"
    events = list(rag.ask_stream(question, mode="keyword"))
    assert isinstance(events[-1], Done)
    assert events[-1].answer.citations[0].source == "rare.txt"
    assert rag.ask(question).citations == default_answer.citations
    assert rag.retrieval_mode == "hybrid"
