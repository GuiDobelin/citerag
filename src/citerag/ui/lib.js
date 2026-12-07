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

/** A readable message for a failed API response; `body` is the parsed JSON body or null. */
export function errorMessage(status, body) {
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
  return message;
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

/** Request headers for the API, with the key as a Bearer token when one is set. */
export function authHeaders(apiKey) {
  const key = (apiKey || "").trim();
  return key ? { Authorization: `Bearer ${key}` } : {};
}
