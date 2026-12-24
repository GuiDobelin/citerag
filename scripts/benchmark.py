"""Reproducible retrieval benchmark on the bundled corpus in benchmarks/.

Indexes benchmarks/corpus/ into a fresh in-memory store, runs every question of
benchmarks/questions.jsonl through vector, keyword and hybrid retrieval, and prints a Markdown
table of the scores. Nothing is written to disk and no LLM is called.

    python scripts/benchmark.py                   # FastEmbed (downloads the model once)
    python scripts/benchmark.py --rerank          # also score each mode with the reranker
    python scripts/benchmark.py --embedder hash   # offline: hashed bag-of-words vectors

The hash embedder has no notion of meaning, so its vector and hybrid rows are a lexical
baseline, not a measure of semantic search; the README table for it is checked by a test.
"""

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from citerag.config import Settings
from citerag.embeddings import Embedder, FastEmbedEmbedder, HashEmbedder
from citerag.evaluation import EvalCase, EvalReport, evaluate, load_dataset
from citerag.llm import ExtractiveGenerator
from citerag.pipeline import RAG, RETRIEVAL_MODES
from citerag.rerank import DEFAULT_RERANK_MODEL, FastEmbedReranker, Reranker
from citerag.store import MemoryStore

ROOT = Path(__file__).resolve().parent.parent
CORPUS = ROOT / "benchmarks" / "corpus"
QUESTIONS = ROOT / "benchmarks" / "questions.jsonl"
DEFAULT_MODEL = Settings.model_fields["embedding_model"].default
# Small chunks, so most documents split into several and retrieval has to pick the right one.
CHUNK_SIZE = 400
CHUNK_OVERLAP = 50
K = 3


def build_rag(
    embedder: Embedder, chunk_size: int = CHUNK_SIZE, chunk_overlap: int = CHUNK_OVERLAP
) -> RAG:
    """A RAG over a fresh in-memory store holding every document of the corpus."""
    rag = RAG(
        embedder,
        MemoryStore(),
        ExtractiveGenerator(),
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    paths = sorted(CORPUS.glob("*.md"))
    if not paths:
        raise FileNotFoundError(f"No documents in {CORPUS}.")
    for path in paths:
        rag.ingest(path.name, path.read_bytes())
    return rag


def run(
    rag: RAG, cases: Sequence[EvalCase], k: int = K, reranker: Reranker | None = None
) -> list[EvalReport]:
    """Score every retrieval mode, then every mode again with `reranker` if one is given."""
    reports = [evaluate(rag, cases, k=k, mode=mode) for mode in RETRIEVAL_MODES]
    if reranker is not None:
        rag.reranker = reranker
        try:
            reports += [evaluate(rag, cases, k=k, mode=mode) for mode in RETRIEVAL_MODES]
        finally:
            rag.reranker = None
    return reports


def markdown_table(reports: Sequence[EvalReport]) -> str:
    k = reports[0].k
    lines = [
        f"| Retrieval | Recall@{k} | MRR@{k} | nDCG@{k} | Hit rate@{k} |",
        "|---|---|---|---|---|",
    ]
    for r in reports:
        name = f"{r.mode} + rerank" if r.reranked else r.mode
        lines.append(f"| {name} | {r.recall:.3f} | {r.mrr:.3f} | {r.ndcg:.3f} | {r.hit_rate:.3f} |")
    return "\n".join(lines)


def summary(rag: RAG, cases: Sequence[EvalCase], embedder: str, k: int) -> str:
    docs = rag.documents()
    chunks = sum(d.chunks for d in docs)
    return (
        f"Embedder: {embedder}. Corpus: {len(docs)} documents, {chunks} chunks "
        f"(size {rag.chunk_size}, overlap {rag.chunk_overlap}). "
        f"{len(cases)} questions, k = {k}."
    )


def report(
    embedder_name: str,
    model: str = DEFAULT_MODEL,
    k: int = K,
    rerank_model: str | None = None,
    misses: bool = False,
) -> str:
    """The full benchmark output: a one-line summary, the table and, optionally, the misses."""
    if embedder_name == "hash":
        embedder: Embedder = HashEmbedder()
        label = "hash (offline, lexical baseline)"
    else:
        embedder = FastEmbedEmbedder(model)
        label = f"FastEmbed {model}"
    reranker = FastEmbedReranker(rerank_model) if rerank_model else None
    if rerank_model:
        label += f", reranker {rerank_model}"
    rag = build_rag(embedder)
    cases = load_dataset(QUESTIONS)
    reports = run(rag, cases, k=k, reranker=reranker)
    out = [summary(rag, cases, label, k), "", markdown_table(reports)]
    if misses:
        for r in reports:
            missed = [c.id or c.question for c in r.results if not c.hit]
            name = f"{r.mode} + rerank" if r.reranked else r.mode
            out.append(f"\nMissed ({name}): {', '.join(missed) if missed else 'none'}")
    return "\n".join(out)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--embedder", choices=("fastembed", "hash"), default="fastembed")
    parser.add_argument("--model", help=f"FastEmbed embedding model [default: {DEFAULT_MODEL}].")
    parser.add_argument("--k", type=int, default=K, help="Number of top hits to score.")
    parser.add_argument(
        "--rerank",
        nargs="?",
        const=DEFAULT_RERANK_MODEL,
        metavar="MODEL",
        help=f"Also score with a FastEmbed reranker [default model: {DEFAULT_RERANK_MODEL}].",
    )
    parser.add_argument("--misses", action="store_true", help="List missed question ids.")
    args = parser.parse_args(argv)
    if args.k < 1:
        parser.error("--k must be >= 1.")
    if args.model and args.embedder == "hash":
        parser.error("--model only applies to --embedder fastembed.")
    model = args.model or DEFAULT_MODEL
    print(report(args.embedder, model, args.k, args.rerank, args.misses))
    return 0


if __name__ == "__main__":
    sys.exit(main())
