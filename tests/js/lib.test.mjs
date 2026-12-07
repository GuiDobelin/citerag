// Unit tests for the web UI helpers. Run with `node --test tests/js/` (pytest runs them too).
import assert from "node:assert/strict";
import { test } from "node:test";

import {
  authHeaders,
  createSSEParser,
  errorMessage,
  formatCopyText,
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
