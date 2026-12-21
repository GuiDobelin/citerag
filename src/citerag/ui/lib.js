// Pure helpers for the web UI, kept free of DOM access so they can be tested with `node --test`.

/**
 * An incremental Server-Sent Events parser. Feed it decoded text with `push` as it arrives;
 * `onEvent({event, data})` is called once per complete frame, even when a frame is split
 * across chunks. Call `end` when the stream closes: an unterminated last frame is then
 * discarded, as the SSE spec requires.
 */
export function createSSEParser(onEvent) {
  let buffer = "";
  let carry = ""; // a trailing "\r" that may be the first half of "\r\n"

  function dispatch(frame) {
    let event = "";
    const data = [];
    for (const line of frame.split("\n")) {
      if (line === "" || line.startsWith(":")) continue;
      const colon = line.indexOf(":");
      const field = colon < 0 ? line : line.slice(0, colon);
      let value = colon < 0 ? "" : line.slice(colon + 1);
      if (value.startsWith(" ")) value = value.slice(1);
      if (field === "event") event = value;
      else if (field === "data") data.push(value);
    }
    if (data.length) onEvent({ event: event || "message", data: data.join("\n") });
  }

  return {
    push(chunk) {
      let text = carry + chunk;
      carry = "";
      if (text.endsWith("\r")) {
        carry = "\r";
        text = text.slice(0, -1);
      }
      buffer += text.replace(/\r\n?/g, "\n");
      let end;
      while ((end = buffer.indexOf("\n\n")) >= 0) {
        const frame = buffer.slice(0, end);
        buffer = buffer.slice(end + 2);
        dispatch(frame);
      }
    },
    end() {
      // A held "\r" can't start a "\r\n" any more, so it is a line ending on its own.
      if (carry) this.push("\n");
      buffer = "";
    },
  };
}

/**
 * Split answer text into plain text and `[n]` citation markers. `known(n)` says whether
 * citation n exists; unknown numbers stay plain text.
 */
export function splitMarkers(text, known) {
  const parts = [];
  let last = 0;
  for (const match of text.matchAll(/\[(\d{1,4})\]/g)) {
    const n = Number(match[1]);
    if (!known(n)) continue;
    if (match.index > last) parts.push({ text: text.slice(last, match.index) });
    parts.push({ marker: n });
    last = match.index + match[0].length;
  }
  if (last < text.length) parts.push({ text: text.slice(last) });
  return parts;
}

/**
 * A readable message for a failed API response; `body` is the parsed JSON body or null and
 * `retryAfter` the raw `Retry-After` header, if any.
 */
export function errorMessage(status, body, retryAfter = null) {
  const detail = body && body.detail;
  let message;
  if (typeof detail === "string" && detail) {
    message = detail;
  } else if (Array.isArray(detail) && detail.length) {
    // FastAPI validation errors: [{loc: [...], msg: "..."}, ...]
    message = detail.map((d) => (d && d.msg) || String(d)).join("; ");
  } else {
    message = `Request failed (HTTP ${status}).`;
  }
  if (status === 401) message += " Enter a valid API key above.";
  const seconds = Number(retryAfter);
  if (retryAfter && Number.isInteger(seconds) && seconds > 0) {
    message += ` Try again in ${seconds} s.`;
  }
  return message;
}

/** "1 chunk", "12 chunks": `n` and `word`, with an "s" unless n is 1. */
export function plural(n, word) {
  return `${n} ${word}${n === 1 ? "" : "s"}`;
}

/** "1 chunk", "12 chunks". */
export function chunkCount(n) {
  return plural(n, "chunk");
}

export const JOB_DONE = new Set(["succeeded", "failed"]);

/**
 * Poll an ingestion job until it finishes, and return the finished job.
 *
 * `initial` is the job as the 202 response returned it, if known: it is reported first and
 * the first request waits one delay instead of asking again straight away.
 * `getJob()` fetches the job's current state (it throws if the request fails, which ends the
 * polling); `onUpdate(job)` is called for every state seen, including the first and the last.
 * The wait between requests starts at `delay` ms and grows by half up to `maxDelay`, so a
 * long ingestion does not hammer the server. `sleep(ms, signal)` is injectable for tests, and
 * aborting `signal` stops the polling with its reason.
 */
export async function pollJob(
  getJob,
  {
    initial = null,
    onUpdate = () => {},
    sleep = wait,
    signal = null,
    delay = 500,
    maxDelay = 3000,
  } = {},
) {
  let job = initial;
  for (;;) {
    signal?.throwIfAborted();
    if (job === null) job = await getJob();
    if (!job || typeof job.status !== "string") throw new TypeError("not a job");
    onUpdate(job);
    if (JOB_DONE.has(job.status)) return job;
    await sleep(delay, signal);
    delay = Math.min(delay * 1.5, maxDelay);
    job = null;
  }
}

function wait(ms, signal) {
  return new Promise((resolve, reject) => {
    if (signal?.aborted) return reject(signal.reason);
    const onAbort = () => {
      clearTimeout(timer);
      reject(signal.reason);
    };
    const timer = setTimeout(() => {
      signal?.removeEventListener("abort", onAbort);
      resolve();
    }, ms);
    signal?.addEventListener("abort", onAbort, { once: true });
  });
}

/** What a job's state means for the person who submitted it: `{state, message}`. */
export function jobStatus(job) {
  if (job.status === "succeeded") {
    const chunks = job.result ? ` (${chunkCount(job.result.chunks)})` : "";
    return { state: "ok", message: `Indexed${chunks}.` };
  }
  if (job.status === "failed") {
    return { state: "error", message: job.error || "Ingestion failed." };
  }
  return { state: "pending", message: job.status === "running" ? "Indexing…" : "Queued…" };
}

/** A label for a cited source: "source, p. N" or just the source. */
export function sourceLabel(citation) {
  return citation.page ? `${citation.source}, p. ${citation.page}` : citation.source;
}

/** Format an answer and its cited sources as plain text for copying. */
export function formatCopyText(answer, citations = []) {
  const entries =
    citations instanceof Map
      ? [...citations.entries()].sort((a, b) => a[0] - b[0])
      : citations.map((c, i) => [i + 1, c]);
  if (!entries.length) return answer;
  const sources = entries.map(([index, citation]) => `[${index}] ${sourceLabel(citation)}`);
  return `${answer}\n\n${sources.join("\n")}`;
}

/** The source as an http(s) URL to link to, or null for file names and other schemes. */
export function sourceHref(source) {
  let url;
  try {
    url = new URL(source);
  } catch {
    return null;
  }
  return url.protocol === "http:" || url.protocol === "https:" ? url.href : null;
}

export const RETRIEVAL_MODES = ["hybrid", "vector", "keyword"];
export const MAX_TOP_K = 50;

/**
 * The JSON body for `POST /query/stream`. Options left empty are omitted so the server's
 * defaults apply; in particular, no `doc_ids` means every document is searched.
 * `topK` is the raw text of the field. Throws a RangeError, with a message to show, for a
 * mode the API does not know or a `topK` that is not a whole number from 1 to 50.
 */
export function queryBody(question, { docIds = [], mode = "", topK = "" } = {}) {
  const body = { question };
  const ids = [...new Set(docIds)];
  if (ids.length) body.doc_ids = ids;
  if (mode) {
    if (!RETRIEVAL_MODES.includes(mode)) throw new RangeError(`Unknown retrieval mode "${mode}".`);
    body.mode = mode;
  }
  const k = String(topK ?? "").trim();
  if (k) {
    const n = Number(k);
    if (!/^\d+$/.test(k) || n < 1 || n > MAX_TOP_K) {
      throw new RangeError(`Passages must be a whole number from 1 to ${MAX_TOP_K}.`);
    }
    body.top_k = n;
  }
  return body;
}

/** "All documents", "1 selected document", "3 selected documents". */
export function scopeLabel(selected) {
  if (!selected) return "All documents";
  return `${selected} selected ${selected === 1 ? "document" : "documents"}`;
}

/** A short note of the options a query body sets, e.g. "2 documents · keyword · 5 passages". */
export function describeQuery(body) {
  const parts = [];
  const docs = body.doc_ids?.length;
  if (docs) parts.push(plural(docs, "document"));
  if (body.mode) parts.push(body.mode);
  if (body.top_k) parts.push(plural(body.top_k, "passage"));
  return parts.join(" · ");
}

/** Input and output tokens plus the estimate, or nothing for absent or malformed usage. */
export function describeUsage(usage) {
  if (!usage || typeof usage !== "object") return "";
  const { input_tokens: inputTokens, output_tokens: outputTokens, cost_usd: costUsd } = usage;
  if (!Number.isInteger(inputTokens) || inputTokens < 0 ||
      !Number.isInteger(outputTokens) || outputTokens < 0) return "";
  if (costUsd != null && (!Number.isFinite(costUsd) || costUsd < 0)) return "";

  const input = inputTokens.toLocaleString("en-US");
  const output = outputTokens.toLocaleString("en-US");
  let cost = "cost unknown";
  if (costUsd != null) {
    cost = costUsd > 0 && costUsd < 0.0001 ? "<$0.0001" : `~$${costUsd.toFixed(4)}`;
  }
  return `${input} + ${output} tokens · ${cost}`;
}

/** Request headers for the API, with the key as a Bearer token when one is set. */
export function authHeaders(apiKey) {
  const key = (apiKey || "").trim();
  return key ? { Authorization: `Bearer ${key}` } : {};
}
