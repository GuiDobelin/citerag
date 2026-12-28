# Evaluation and benchmark

## Evaluation

`citerag eval` measures how well retrieval finds the passages that answer your questions,
on your own corpus, without calling an LLM. Write a labelled dataset as JSON Lines, one
question per line:

```json
{"id": "summit", "question": "Which city hosts Web Summit?", "relevant": [{"source": "lisbon.txt", "contains": "Web Summit"}]}
{"question": "Revenue in 2025?", "relevant": [{"source": "report.pdf", "page": 3}]}
{"question": "Where are Python developers hired?", "relevant": ["berlin.md"]}
```

- `question` (required) is sent to retrieval as is.
- `relevant` (required, non-empty) lists the passages that answer it. `source` is the document
  name as `citerag list` shows it (the file name, or the final URL of a web page). `page`
  narrows it to one page of a PDF, and `contains` to the chunks that include a snippet
  (case and whitespace are ignored). Keep `contains` to a phrase: it must fit inside one
  chunk. A plain string such as `"berlin.md"` is shorthand for `{"source": "berlin.md"}`.
  Judging by source rather than chunk id keeps the dataset valid when you change the chunk
  size or re-ingest.
- `id` (optional, unique) names the question in reports.

Then score it against the index:

```bash
citerag eval qa.jsonl                    # configured mode and CITERAG_TOP_K
citerag eval qa.jsonl --k 2 --mode all --details
```

```text
warning: source 'madrid.txt' is not indexed.
Mode     Recall@2  MRR@2  nDCG@2  Hit rate@2
-------  --------  -----  ------  ----------
vector   0.750     0.750  0.750   0.750
keyword  0.750     0.750  0.750   0.750
hybrid   0.750     0.750  0.750   0.750

4 questions

Missed (vector):
  - madrid: retrieved [lisbon.txt, berlin.md]
...
```

All metrics look at the top `k` hits and are averaged over the questions:

| Metric | Meaning |
|---|---|
| Recall@k | Share of a question's relevant passages found by at least one hit |
| MRR@k | 1 / rank of the first relevant hit (0 if none) |
| nDCG@k | Rewards relevant hits near the top; binary relevance, each passage counted once |
| Hit rate@k | Share of questions with at least one relevant hit |

`--mode all` runs vector, keyword and hybrid retrieval side by side. If `CITERAG_RERANKER` is
set, the reranker is part of what is measured and the output says so. `--details` lists the
questions with no relevant hit and the sources retrieved instead. `--json` prints a JSON
array with one full report per mode (per-question scores and retrieved chunks included),
handy for tracking regressions in CI. A `source` that is not indexed only prints a warning
(it scores as a miss). A missing dataset file exits with status 1, and so does a malformed
line, with its line number in the message.

## Benchmark

[`benchmarks/`](https://github.com/GuiDobelin/citerag/tree/main/benchmarks) holds a small corpus anyone can rerun: ten self-written help
center pages for a fictional note-taking app (refunds, shipping, security, pricing, API,
offline sync and so on) and 39 labelled questions. Many questions are phrased differently
from the text that answers them ("SMS" for text messages, "nonprofits" for charities), and
several pages share numbers and terms ("30 days", "business days"), so neither exact keyword
matching nor a loose topic match is enough on its own.

`scripts/benchmark.py` indexes the corpus into a fresh in-memory store with 400-character
chunks, scores vector, keyword and hybrid retrieval with the [evaluation](#evaluation)
metrics at k = 3 and prints a Markdown table. Nothing is written to disk and no LLM is called.

```bash
pip install -e ".[local]"
python scripts/benchmark.py                   # FastEmbed BAAI/bge-small-en-v1.5
python scripts/benchmark.py --rerank          # also score each mode with the cross-encoder
python scripts/benchmark.py --embedder hash   # offline, no model download
python scripts/benchmark.py --misses          # list the questions each mode missed
```

The first FastEmbed run downloads the embedding model and, with `--rerank`, the reranker. The offline run below uses the hashing embedder, which has no notion of
meaning: its vector and hybrid rows are a lexical baseline, not a measure of semantic search.
It is fully deterministic on every platform (equal vector scores rank by indexing order),
and a test reruns it and checks that this table is current.

<!-- benchmark:hash -->
```text
Embedder: hash (offline, lexical baseline). Corpus: 10 documents, 43 chunks (size 400, overlap 50). 39 questions, k = 3.

| Retrieval | Recall@3 | MRR@3 | nDCG@3 | Hit rate@3 |
|---|---|---|---|---|
| vector | 0.564 | 0.462 | 0.488 | 0.564 |
| keyword | 0.846 | 0.692 | 0.732 | 0.846 |
| hybrid | 0.718 | 0.615 | 0.642 | 0.718 |
```
<!-- /benchmark:hash -->

With hashed vectors, BM25 alone does best and fusing it with a weak vector ranking costs
recall. The FastEmbed table (vector, hybrid and reranked rows with real embeddings) is not
published yet: it needs a run with the model downloaded, tracked in
[#54](https://github.com/GuiDobelin/citerag/issues/54). If you run it, the exact command and
your CPU are all a pull request needs.
