import importlib.util
import re
from pathlib import Path

import pytest

from citerag.embeddings import HashEmbedder
from citerag.evaluation import load_dataset

ROOT = Path(__file__).resolve().parent.parent
README_TABLE = re.compile(
    r"<!-- benchmark:hash -->\n```text\n(.*?)\n```\n<!-- /benchmark:hash -->", re.DOTALL
)


@pytest.fixture(scope="module")
def bench():
    spec = importlib.util.spec_from_file_location("benchmark", ROOT / "scripts" / "benchmark.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def rag(bench):
    return bench.build_rag(HashEmbedder())


class ReverseReranker:
    """Ranks the first-stage candidates backwards, so reranked scores visibly differ."""

    def score(self, question, passages):
        return [float(i) for i in range(len(passages))]


def test_every_label_matches_a_chunk_of_the_corpus(bench, rag):
    cases = load_dataset(bench.QUESTIONS)
    chunks = rag.store.chunks()
    sources = {d.source for d in rag.documents()}
    for case in cases:
        for passage in case.relevant:
            assert passage.source in sources, case.id
            assert any(passage.matches(chunk) for chunk in chunks), case.id


def test_every_document_is_asked_about_and_ids_are_unique(bench, rag):
    cases = load_dataset(bench.QUESTIONS)
    ids = [case.id for case in cases]
    assert None not in ids and len(set(ids)) == len(ids)
    asked = {p.source for case in cases for p in case.relevant}
    assert asked == {d.source for d in rag.documents()}


def test_documents_split_into_several_chunks(rag):
    assert all(d.chunks >= 2 for d in rag.documents())


@pytest.mark.parametrize("page", ["README.md", "docs/evaluation.md"])
def test_published_table_matches_an_offline_run(bench, page):
    text = (ROOT / page).read_text(encoding="utf-8").replace("\r\n", "\n")
    match = README_TABLE.search(text)
    assert match, f"{page} is missing the <!-- benchmark:hash --> block"
    assert match.group(1) == bench.report("hash"), (
        "Benchmark results changed: rerun `python scripts/benchmark.py --embedder hash` "
        f"and update {page}."
    )


def test_rerank_adds_a_row_per_mode_and_restores_the_pipeline(bench, rag):
    cases = load_dataset(bench.QUESTIONS)
    reports = bench.run(rag, cases, k=2, reranker=ReverseReranker())
    assert [(r.mode, r.reranked) for r in reports] == [
        ("vector", False),
        ("keyword", False),
        ("hybrid", False),
        ("vector", True),
        ("keyword", True),
        ("hybrid", True),
    ]
    assert rag.reranker is None
    # The reverse reranker keeps the worst of the 20 candidates, so the top hits change.
    for plain, reranked in zip(reports[:3], reports[3:], strict=True):
        assert [c.retrieved for c in plain.results] != [c.retrieved for c in reranked.results]
    table = bench.markdown_table(reports).splitlines()
    assert table[0] == "| Retrieval | Recall@2 | MRR@2 | nDCG@2 | Hit rate@2 |"
    assert table[-1].startswith("| hybrid + rerank | ")
    assert len(table) == 2 + len(reports)


def test_rerank_restores_the_pipeline_when_scoring_fails(bench, rag):
    class Broken:
        def score(self, question, passages):
            raise RuntimeError("model crashed")

    with pytest.raises(RuntimeError):
        bench.run(rag, load_dataset(bench.QUESTIONS), reranker=Broken())
    assert rag.reranker is None


def test_cli_prints_the_offline_report_with_misses(bench, capsys):
    assert bench.main(["--embedder", "hash", "--k", "1", "--misses"]) == 0
    out = capsys.readouterr().out
    assert out.startswith("Embedder: hash (offline, lexical baseline). Corpus: 10 documents")
    assert "| keyword | " in out
    assert "Missed (hybrid): " in out


def test_cli_rejects_k_below_one(bench, capsys):
    with pytest.raises(SystemExit) as exc:
        bench.main(["--embedder", "hash", "--k", "0"])
    assert exc.value.code == 2
    assert "--k must be >= 1" in capsys.readouterr().err


def test_cli_rejects_a_model_with_the_hash_embedder(bench, capsys):
    with pytest.raises(SystemExit) as exc:
        bench.main(["--embedder", "hash", "--model", "intfloat/e5-small"])
    assert exc.value.code == 2
    assert "--model only applies to --embedder fastembed" in capsys.readouterr().err
