import numpy as np
import pytest
from conftest import BERLIN, LISBON

from citerag import loaders
from citerag.chunking import split_text
from citerag.embeddings import HashEmbedder
from citerag.models import Chunk
from citerag.store import MemoryStore, QdrantStore


def test_split_text_respects_size_and_overlaps():
    text = " ".join(f"Sentence number {i} is here." for i in range(200))
    chunks = split_text(text, size=300, overlap=50)
    assert len(chunks) > 1
    assert all(len(c) <= 300 for c in chunks)
    assert chunks[0][-20:].split()[-1] in chunks[1]


def test_split_text_short_and_empty():
    assert split_text("hello", 100, 10) == ["hello"]
    assert split_text("   ", 100, 10) == []
    with pytest.raises(ValueError):
        split_text("x", 10, 10)


def test_html_loader_strips_tags_and_scripts():
    html = b"<html><script>evil()</script><body><h1>Title</h1><p>Body text</p></body></html>"
    [(page, text)] = loaders.load("page.html", html)
    assert page is None
    assert "Title" in text and "Body text" in text and "evil" not in text


def test_loader_rejects_unknown_type():
    with pytest.raises(loaders.UnsupportedFileError):
        loaders.load("image.png", b"\x89PNG")


@pytest.mark.parametrize("suffix", [".markdown", ".rst", ".csv", ".json"])
@pytest.mark.parametrize("uppercase", [False, True])
def test_plain_text_formats_preserve_contents_without_page_numbers(suffix, uppercase):
    suffix = suffix.upper() if uppercase else suffix
    content = 'Café, "éclair"\n{"tag": "literal"}\n'
    assert loaders.load("notes" + suffix, content.encode("utf-8")) == [(None, content)]
    assert loaders.load("empty" + suffix, b" \n\t") == []


def test_hash_embedder_is_normalised_and_similarity_makes_sense():
    e = HashEmbedder()
    v = e.embed(["capital of Portugal", LISBON, BERLIN])
    assert np.allclose(np.linalg.norm(v, axis=1), 1.0)
    assert v[0] @ v[1] > v[0] @ v[2]


def _chunks():
    return [
        Chunk(id="a:0", doc_id="a", source="lisbon.txt", text=LISBON),
        Chunk(id="b:0", doc_id="b", source="berlin.txt", text=BERLIN),
    ]


@pytest.mark.parametrize("kind", ["memory", "qdrant"])
def test_store_add_search_filter_delete(kind, tmp_path):
    e = HashEmbedder()
    store = MemoryStore(tmp_path) if kind == "memory" else QdrantStore(":memory:", "test", e.dim)
    chunks = _chunks()
    store.add(chunks, e.embed([c.text for c in chunks]))

    q = e.embed(["capital of Germany"])[0]
    assert store.search(q, 1)[0].chunk.doc_id == "b"
    assert [h.chunk.doc_id for h in store.search(q, 5, doc_ids=["a"])] == ["a"]
    assert {d.doc_id for d in store.documents()} == {"a", "b"}

    assert store.delete("a") is True
    assert store.delete("a") is False
    assert [d.doc_id for d in store.documents()] == ["b"]


def test_memory_store_persists_between_instances(tmp_path):
    e = HashEmbedder()
    chunks = _chunks()
    MemoryStore(tmp_path).add(chunks, e.embed([c.text for c in chunks]))
    reloaded = MemoryStore(tmp_path)
    assert len(reloaded.documents()) == 2
    assert reloaded.search(e.embed(["Lisbon trams"])[0], 1)[0].chunk.doc_id == "a"


def test_memory_store_reopens_after_its_last_document_is_deleted(tmp_path):
    e = HashEmbedder()
    chunks = [c for c in _chunks() if c.doc_id == "a"]
    store = MemoryStore(tmp_path)
    store.add(chunks, e.embed([c.text for c in chunks]))
    assert store.delete("a") is True
    reloaded = MemoryStore(tmp_path)
    assert reloaded.documents() == []
    assert reloaded.search(e.embed(["Lisbon trams"])[0], 1) == []


def _unit_store(rows: list[list[float]]) -> MemoryStore:
    store = MemoryStore()
    chunks = [Chunk(id=f"d:{i}", doc_id="d", source="d.txt", text=str(i)) for i in range(len(rows))]
    store.add(chunks, np.array(rows, dtype=np.float32))
    return store


def _ids(hits) -> list[str]:
    return [h.chunk.id for h in hits]


def test_memory_store_breaks_ties_by_insertion_order():
    # Scores for the query [1, 0]: 0.6, 0.8, 0.6, 0.8, 0.6, 0.0 (#116).
    rows = [[0.6, 0.8], [0.8, 0.6], [0.6, -0.8], [0.8, -0.6], [0.6, 0.8], [0.0, 1.0]]
    store = _unit_store(rows)
    q = np.array([1.0, 0.0], dtype=np.float32)
    assert _ids(store.search(q, 6)) == ["d:1", "d:3", "d:0", "d:2", "d:4", "d:5"]
    # Ties at the k-th place go to the chunk added first, too.
    assert _ids(store.search(q, 3)) == ["d:1", "d:3", "d:0"]
    assert _ids(store.search(q, 4)) == ["d:1", "d:3", "d:0", "d:2"]
    assert _ids(store.search(q, 10)) == ["d:1", "d:3", "d:0", "d:2", "d:4", "d:5"]
    assert store.search(q, 0) == []


def test_memory_store_ties_survive_float_noise_and_keep_raw_scores():
    # Scores that only differ by float32 rounding noise rank as equal, by insertion order.
    store = _unit_store([[0.0, 1.0], [2e-9, 1.0], [-2e-9, 1.0], [0.5, 1.0]])
    hits = store.search(np.array([1.0, 0.0], dtype=np.float32), 3)
    assert _ids(hits) == ["d:3", "d:0", "d:1"]
    assert hits[2].score == pytest.approx(2e-9)


def test_memory_store_ties_with_a_doc_filter():
    rows = [[1.0, 0.0]] * 4
    store = MemoryStore()
    chunks = [Chunk(id=f"{d}:0", doc_id=d, source=f"{d}.txt", text=d) for d in "abcd"]
    store.add(chunks, np.array(rows, dtype=np.float32))
    q = np.array([1.0, 0.0], dtype=np.float32)
    assert _ids(store.search(q, 2, doc_ids=["d", "b", "c"])) == ["b:0", "c:0"]
    assert _ids(store.search(q, 5, doc_ids=["c"])) == ["c:0"]


def test_memory_store_ranks_nan_scores_last():
    store = _unit_store([[np.nan, 0.0], [0.5, 0.0], [0.25, 0.0]])
    q = np.array([1.0, 0.0], dtype=np.float32)
    assert _ids(store.search(q, 1)) == ["d:1"]
    assert _ids(store.search(q, 2)) == ["d:1", "d:2"]
    assert _ids(store.search(q, 3)) == ["d:1", "d:2"]


@pytest.mark.parametrize("seed", range(20))
def test_memory_store_search_matches_a_pure_python_ranking(seed):
    from citerag.store import RANK_DECIMALS

    rng = np.random.default_rng(seed)
    # Few distinct values, so most scores are tied; the query [1, 0] scores each row exactly.
    values = rng.integers(-3, 4, size=200).astype(np.float32) / 4
    # Chunks outside the doc filter score -inf and must never come back.
    allowed = rng.random(200) >= 0.1
    store = MemoryStore()
    chunks = [
        Chunk(id=f"d:{i}", doc_id="d" if ok else "other", source="d.txt", text=str(i))
        for i, ok in enumerate(allowed)
    ]
    store.add(chunks, np.array([[v, 0.0] for v in values], dtype=np.float32))

    def rank(i: int) -> tuple[float, int]:
        return -round(float(values[i]), RANK_DECIMALS), i

    expected = [f"d:{i}" for i in sorted(np.flatnonzero(allowed).tolist(), key=rank)]
    q = np.array([1.0, 0.0], dtype=np.float32)
    for k in (1, 7, 50, 200, 300):
        assert _ids(store.search(q, k, doc_ids=["d"])) == expected[:k]
