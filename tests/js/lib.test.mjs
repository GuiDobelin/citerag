// Unit tests for the web UI helpers: `node --test tests/js/*.test.mjs` (pytest runs them too).
import assert from "node:assert/strict";
import { test } from "node:test";

import {
  authHeaders,
  chunkCount,
  createSSEParser,
  describeQuery,
  describeUsage,
  errorMessage,
  formatCopyText,
  jobStatus,
  plural,
  pollJob,
  queryBody,
  scopeLabel,
  sourceHref,
  sourceLabel,
  splitMarkers,
} from "../../src/citerag/ui/lib.js";

function parseAll(chunks) {
  const events = [];
  const parser = createSSEParser((e) => events.push(e));
  for (const chunk of chunks) parser.push(chunk);
  parser.end();
  return events;
}

const BODY =
  'event: delta\ndata: {"text": "Lisbon"}\n\n' +
  'event: citation\ndata: {"index": 1}\n\n' +
  'event: done\ndata: {"answer": "Lisbon [1]"}\n\n';

test("parses complete frames", () => {
  assert.deepEqual(parseAll([BODY]), [
    { event: "delta", data: '{"text": "Lisbon"}' },
    { event: "citation", data: '{"index": 1}' },
    { event: "done", data: '{"answer": "Lisbon [1]"}' },
  ]);
});

test("gives the same events whatever the chunk boundaries", () => {
  const expected = parseAll([BODY]);
  for (let size = 1; size < 12; size++) {
    const chunks = [];
    for (let i = 0; i < BODY.length; i += size) chunks.push(BODY.slice(i, i + size));
    assert.deepEqual(parseAll(chunks), expected, `chunk size ${size}`);
  }
});

test("accepts CRLF and CR line endings, even split between chunks", () => {
  const crlf = BODY.replaceAll("\n", "\r\n");
  const expected = parseAll([BODY]);
  assert.deepEqual(parseAll([crlf]), expected);
  assert.deepEqual(parseAll(crlf.split("")), expected);
  assert.deepEqual(parseAll([BODY.replaceAll("\n", "\r")]), expected);
});

test("joins multi-line data, skips comments and defaults the event name", () => {
  const events = parseAll([": keep-alive\n\ndata: a\ndata:b\n\nevent: x\n\n"]);
  assert.deepEqual(events, [{ event: "message", data: "a\nb" }]);
});

test("discards an unterminated last frame", () => {
  assert.deepEqual(parseAll(['event: delta\ndata: {"text": "x"}\n']), []);
});

test("keeps unicode intact", () => {
  assert.deepEqual(parseAll(['data: {"text": "Zürich – 東京"}\n\n']), [
    { event: "message", data: '{"text": "Zürich – 東京"}' },
  ]);
});

test("splits known citation markers out of the text", () => {
  const known = (n) => n >= 1 && n <= 2;
  assert.deepEqual(splitMarkers("A [1] and B [2].", known), [
    { text: "A " },
    { marker: 1 },
    { text: " and B " },
    { marker: 2 },
    { text: "." },
  ]);
  assert.deepEqual(splitMarkers("[1][2]", known), [{ marker: 1 }, { marker: 2 }]);
});

test("leaves unknown or malformed markers as text", () => {
  const known = (n) => n === 1;
  assert.deepEqual(splitMarkers("see [3] and list[0] and [x] [1", known), [
    { text: "see [3] and list[0] and [x] [1" },
  ]);
  assert.deepEqual(splitMarkers("", known), []);
});

test("error messages use the API detail", () => {
  assert.equal(errorMessage(502, { detail: "Rate limited." }), "Rate limited.");
  assert.equal(
    errorMessage(422, { detail: [{ loc: ["body", "question"], msg: "Field required" }] }),
    "Field required",
  );
  assert.equal(errorMessage(500, null), "Request failed (HTTP 500).");
  assert.equal(errorMessage(500, { detail: "" }), "Request failed (HTTP 500).");
  assert.match(errorMessage(401, { detail: "Missing API key." }), /^Missing API key\. .*API key/);
});

test("source labels include the page when there is one", () => {
  assert.equal(sourceLabel({ source: "a.pdf", page: 3 }), "a.pdf, p. 3");
  assert.equal(sourceLabel({ source: "a.md", page: null }), "a.md");
});

test("only http(s) sources become links", () => {
  assert.equal(sourceHref("https://example.com/a b"), "https://example.com/a%20b");
  assert.equal(sourceHref("http://example.com"), "http://example.com/");
  assert.equal(sourceHref("javascript:alert(1)"), null);
  assert.equal(sourceHref("data:text/html,x"), null);
  assert.equal(sourceHref("contract.pdf"), null);
});

test("auth headers carry a trimmed Bearer key, or nothing", () => {
  assert.deepEqual(authHeaders(" k1 "), { Authorization: "Bearer k1" });
  assert.deepEqual(authHeaders(""), {});
  assert.deepEqual(authHeaders(null), {});
});

test("formats copied answer with numbered sources", () => {
  const citations = [
    { source: "a.pdf", page: 3 },
    { source: "b.md", page: null },
  ];
  assert.equal(
    formatCopyText("Answer [1][2].", citations),
    "Answer [1][2].\n\n[1] a.pdf, p. 3\n[2] b.md",
  );
});

test("formats copied answer from a citation Map in index order", () => {
  const citations = new Map([
    [2, { source: "b.md", page: null }],
    [1, { source: "a.pdf", page: 3 }],
  ]);
  assert.equal(
    formatCopyText("Answer [1][2].", citations),
    "Answer [1][2].\n\n[1] a.pdf, p. 3\n[2] b.md",
  );
});

test("formats copied answer without sources when there are no citations", () => {
  assert.equal(formatCopyText("No citations.", []), "No citations.");
  assert.equal(formatCopyText("No citations.", new Map()), "No citations.");
  assert.equal(formatCopyText("No citations."), "No citations.");
});

test("error messages mention Retry-After when it is a number of seconds", () => {
  const body = { detail: "Too many pending ingestion jobs." };
  assert.equal(
    errorMessage(429, body, "5"),
    "Too many pending ingestion jobs. Try again in 5 s.",
  );
  assert.equal(errorMessage(503, body, null), "Too many pending ingestion jobs.");
  // An HTTP date or junk is not worth a countdown.
  assert.equal(errorMessage(503, body, "Wed, 21 Oct 2026 07:28:00 GMT"), body.detail);
  assert.equal(errorMessage(503, body, "0"), body.detail);
  assert.equal(errorMessage(503, body, "1.5"), body.detail);
});

test("chunk counts are pluralised", () => {
  assert.equal(chunkCount(0), "0 chunks");
  assert.equal(chunkCount(1), "1 chunk");
  assert.equal(chunkCount(12), "12 chunks");
});

/** A fake job endpoint that walks through `states`, recording the sleeps between calls. */
function fakeJob(states) {
  const sleeps = [];
  let calls = 0;
  return {
    sleeps,
    get calls() {
      return calls;
    },
    getJob: async () => states[Math.min(calls++, states.length - 1)],
    sleep: async (ms) => {
      sleeps.push(ms);
    },
  };
}

test("polling follows a job until it succeeds, backing off", async () => {
  const result = { doc_id: "d1", source: "a.pdf", chunks: 3 };
  const fake = fakeJob([
    { status: "queued" },
    { status: "running" },
    { status: "running" },
    { status: "running" },
    { status: "running" },
    { status: "running" },
    { status: "succeeded", result },
  ]);
  const seen = [];
  const job = await pollJob(fake.getJob, {
    sleep: fake.sleep,
    onUpdate: (j) => seen.push(j.status),
  });
  assert.deepEqual(job, { status: "succeeded", result });
  assert.deepEqual(seen, ["queued", ...Array(5).fill("running"), "succeeded"]);
  assert.deepEqual(fake.sleeps, [500, 750, 1125, 1687.5, 2531.25, 3000]);
});

test("polling stops at a failed job without sleeping again", async () => {
  const fake = fakeJob([
    { status: "queued" },
    { status: "failed", error: "Unsupported file type" },
  ]);
  const job = await pollJob(fake.getJob, { sleep: fake.sleep });
  assert.equal(job.error, "Unsupported file type");
  assert.equal(fake.calls, 2);
  assert.deepEqual(fake.sleeps, [500]);
});

test("polling a job that is already finished makes one request", async () => {
  const fake = fakeJob([{ status: "succeeded", result: null }]);
  await pollJob(fake.getJob, { sleep: fake.sleep });
  assert.equal(fake.calls, 1);
  assert.deepEqual(fake.sleeps, []);
});

test("polling ends when a request fails or returns something else", async () => {
  const failing = async () => {
    throw new Error("Job not found or expired.");
  };
  await assert.rejects(pollJob(failing, { sleep: async () => {} }), /Job not found/);
  await assert.rejects(pollJob(async () => ({}), { sleep: async () => {} }), TypeError);
  await assert.rejects(pollJob(async () => null, { sleep: async () => {} }), TypeError);
});

test("polling can be aborted while waiting, with the real timer", async () => {
  const controller = new AbortController();
  const fake = fakeJob([{ status: "running" }]);
  const polling = pollJob(fake.getJob, { signal: controller.signal, delay: 60_000 });
  await new Promise((resolve) => setTimeout(resolve, 10));
  controller.abort(new Error("page closed"));
  await assert.rejects(polling, /page closed/);
  assert.equal(fake.calls, 1);
});

test("polling with an already aborted signal makes no request", async () => {
  const fake = fakeJob([{ status: "running" }]);
  await assert.rejects(pollJob(fake.getJob, { signal: AbortSignal.abort() }));
  assert.equal(fake.calls, 0);
});

test("job states read as pending, ok or an error with the server's message", () => {
  assert.deepEqual(jobStatus({ status: "queued" }), { state: "pending", message: "Queued…" });
  assert.deepEqual(jobStatus({ status: "running" }), { state: "pending", message: "Indexing…" });
  assert.deepEqual(
    jobStatus({ status: "succeeded", result: { doc_id: "d", source: "a.md", chunks: 1 } }),
    { state: "ok", message: "Indexed (1 chunk)." },
  );
  assert.deepEqual(jobStatus({ status: "failed", error: "No text could be extracted." }), {
    state: "error",
    message: "No text could be extracted.",
  });
  assert.deepEqual(jobStatus({ status: "succeeded", result: null }), {
    state: "ok",
    message: "Indexed.",
  });
  assert.deepEqual(jobStatus({ status: "failed", error: null }), {
    state: "error",
    message: "Ingestion failed.",
  });
});

test("polling starts from the job the 202 returned, waiting before the first request", async () => {
  const fake = fakeJob([{ status: "succeeded", result: null }]);
  const seen = [];
  const job = await pollJob(fake.getJob, {
    initial: { status: "queued" },
    sleep: fake.sleep,
    onUpdate: (j) => seen.push(j.status),
  });
  assert.equal(job.status, "succeeded");
  assert.deepEqual(seen, ["queued", "succeeded"]);
  assert.deepEqual(fake.sleeps, [500]);
  assert.equal(fake.calls, 1);
});

test("polling an initial job that already finished makes no request", async () => {
  const fake = fakeJob([{ status: "running" }]);
  const job = await pollJob(fake.getJob, { initial: { status: "failed", error: "x" } });
  assert.equal(job.error, "x");
  assert.equal(fake.calls, 0);
});

test("the query body omits every option left empty, so the server defaults apply", () => {
  assert.deepEqual(queryBody("Where?"), { question: "Where?" });
  assert.deepEqual(queryBody("Where?", { docIds: [], mode: "", topK: "  " }), {
    question: "Where?",
  });
});

test("the query body carries selected documents, mode and top_k", () => {
  assert.deepEqual(queryBody("Where?", { docIds: ["a", "b", "a"], mode: "keyword", topK: "7" }), {
    question: "Where?",
    doc_ids: ["a", "b"],
    mode: "keyword",
    top_k: 7,
  });
  assert.equal(queryBody("q", { topK: " 50 " }).top_k, 50);
  assert.equal(queryBody("q", { topK: 1 }).top_k, 1);
});

test("the query body rejects a top_k the API would refuse, and unknown modes", () => {
  for (const topK of ["0", "51", "2.5", "-1", "1e1", "abc", "0x10"]) {
    assert.throws(() => queryBody("q", { topK }), RangeError, topK);
  }
  assert.throws(() => queryBody("q", { mode: "semantic" }), RangeError);
});

test("plural adds an s unless there is exactly one", () => {
  assert.equal(plural(0, "passage"), "0 passages");
  assert.equal(plural(1, "passage"), "1 passage");
  assert.equal(plural(2, "document"), "2 documents");
});

test("scope labels count the selected documents", () => {
  assert.equal(scopeLabel(0), "All documents");
  assert.equal(scopeLabel(1), "1 selected document");
  assert.equal(scopeLabel(3), "3 selected documents");
});

test("a query's options are described next to the question, if any", () => {
  assert.equal(describeQuery({ question: "q" }), "");
  assert.equal(describeQuery({ question: "q", doc_ids: ["a"], top_k: 1 }), "1 document · 1 passage");
  assert.equal(
    describeQuery({ question: "q", doc_ids: ["a", "b"], mode: "hybrid", top_k: 5 }),
    "2 documents · hybrid · 5 passages",
  );
});

test("usage shows input and output tokens and the estimated cost in USD", () => {
  assert.equal(
    describeUsage({ input_tokens: 1532, output_tokens: 214, cost_usd: 0.01036 }),
    "1,532 + 214 tokens · ~$0.0104",
  );
});

test("usage distinguishes an unknown price from zero cost", () => {
  const counts = { input_tokens: 7, output_tokens: 0 };
  assert.equal(describeUsage({ ...counts, cost_usd: null }), "7 + 0 tokens · cost unknown");
  assert.equal(describeUsage({ ...counts, cost_usd: 0 }), "7 + 0 tokens · ~$0.0000");
});

test("usage omits a partial or malformed object without throwing", () => {
  const counts = { input_tokens: 7, output_tokens: 0 };
  for (const usage of [
    {},
    { input_tokens: 7 },
    { ...counts, input_tokens: null },
    { ...counts, input_tokens: "7" },
    { ...counts, output_tokens: NaN },
    { ...counts, output_tokens: Infinity },
    { ...counts, output_tokens: -1 },
    { ...counts, output_tokens: 0.5 },
    { ...counts, cost_usd: "0.0100" },
    { ...counts, cost_usd: true },
    { ...counts, cost_usd: {} },
    { ...counts, cost_usd: NaN },
    { ...counts, cost_usd: Infinity },
    { ...counts, cost_usd: -0.01 },
    "unknown",
  ]) {
    assert.equal(describeUsage(usage), "");
  }
  assert.equal(describeUsage(counts), "7 + 0 tokens · cost unknown");
});

test("usage shows a less-than label for tiny positive costs", () => {
  const counts = { input_tokens: 7, output_tokens: 0 };
  for (const cost_usd of [Number.MIN_VALUE, 0.000001, 0.00005, 0.00009999]) {
    assert.equal(describeUsage({ ...counts, cost_usd }), "7 + 0 tokens · <$0.0001");
  }
  assert.equal(describeUsage({ ...counts, cost_usd: 0.0001 }), "7 + 0 tokens · ~$0.0001");
});

test("answers without a model call have no usage line", () => {
  assert.equal(describeUsage(null), "");
  assert.equal(describeUsage(undefined), "");
});
