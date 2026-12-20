// The chat page: asks POST /query/stream and renders the answer with its citations.
// Everything from the server or the documents is inserted as text, never as HTML.
import { apiKey, readError, request } from "./api.js";
import { initDocuments } from "./documents.js";
import {
  createSSEParser,
  describeQuery,
  describeUsage,
  formatCopyText,
  queryBody,
  scopeLabel,
  sourceHref,
  sourceLabel,
  splitMarkers,
} from "./lib.js";

const KEY_STORAGE = "citerag.apiKey";

const $ = (id) => document.getElementById(id);
const form = $("ask");
const question = $("question");
const submit = $("submit");
const conversation = $("conversation");
const mode = $("mode");
const topK = $("top-k");
const askError = $("ask-error");

let controller = null; // aborts the answer being streamed
let turns = 0;

function storage() {
  try {
    return window.sessionStorage;
  } catch {
    return null; // blocked by the browser's privacy settings
  }
}

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

/** One question/answer turn in the conversation, updated as events arrive. */
class Turn {
  constructor(text, options = "") {
    this.id = ++turns;
    this.text = "";
    this.citations = new Map();
    this.finished = false;
    const item = el("li");
    item.append(el("p", "question", text));
    if (options) item.append(el("p", "question-options", options));
    this.box = el("div", "answer streaming");
    this.body = el("div", "answer-text");
    this.sources = el("ol", "sources");
    this.box.append(this.body, this.sources);
    item.append(this.box);
    conversation.append(item);
    $("empty").hidden = true;
    item.scrollIntoView({ block: "end" });
  }

  anchor(n) {
    return `turn-${this.id}-source-${n}`;
  }

  render() {
    const parts = splitMarkers(this.text, (n) => this.citations.has(n));
    this.body.replaceChildren(
      ...parts.map((part) => {
        if (part.text !== undefined) return document.createTextNode(part.text);
        const link = el("a", "marker", `[${part.marker}]`);
        link.href = `#${this.anchor(part.marker)}`;
        link.title = sourceLabel(this.citations.get(part.marker));
        return link;
      }),
    );
  }

  addCitation(index, citation) {
    if (this.citations.has(index)) return;
    this.citations.set(index, citation);
    const item = el("li");
    item.id = this.anchor(index);
    item.value = index;
    const href = sourceHref(citation.source);
    const name = href ? el("a", "source-name", sourceLabel(citation)) : el("span", "source-name");
    if (href) {
      name.href = href;
      name.target = "_blank";
      name.rel = "noopener noreferrer";
    } else {
      name.textContent = sourceLabel(citation);
    }
    item.append(name, el("blockquote", "", citation.quote));
    this.sources.append(item);
  }

  handle(event) {
    if (this.finished) return;
    try {
      this.apply(event);
    } catch {
      // Bad JSON or an unexpected shape: say so rather than blaming the network.
      this.fail("The server sent a malformed event.");
      this.finished = true;
    }
    this.render();
  }

  apply({ event, data }) {
    const payload = JSON.parse(data);
    if (event === "delta") {
      this.text += payload.text;
    } else if (event === "citation") {
      this.addCitation(payload.index, payload.citation);
    } else if (event === "done") {
      // The final answer is authoritative: replace whatever was streamed.
      if (typeof payload.answer !== "string") throw new TypeError("done without an answer");
      payload.citations.forEach((citation, i) => this.addCitation(i + 1, citation));
      this.text = payload.answer;
      const usage = describeUsage(payload.usage);
      if (usage) this.box.append(el("p", "answer-usage", usage));
      this.finished = true;
      this.addCopyButton();
    } else if (event === "error") {
      this.fail(payload.detail || "The answer could not be completed.");
      this.finished = true;
    }
  }

  fail(message) {
    this.box.append(el("p", "error", message));
  }

  addCopyButton() {
    const button = el("button", "copy", "Copy");
    button.type = "button";
    // A title, not an aria-label, so screen readers still hear "Copied" / "Copy failed".
    button.title = "Copy answer and sources";
    let timer = null;
    button.addEventListener("click", async () => {
      try {
        // navigator.clipboard is undefined outside secure contexts (plain HTTP, not localhost).
        await navigator.clipboard.writeText(formatCopyText(this.text, this.citations));
        button.textContent = "Copied";
      } catch {
        button.textContent = "Copy failed";
      }
      clearTimeout(timer);
      timer = setTimeout(() => {
        button.textContent = "Copy";
      }, 1500);
    });
    this.box.append(button);
  }

  finish() {
    this.box.classList.remove("streaming");
  }
}

async function ask(body) {
  const turn = new Turn(body.question, describeQuery(body));
  controller = new AbortController();
  setBusy(true);
  try {
    const response = await request("query/stream", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
      signal: controller.signal,
    });
    if (!response.ok) {
      turn.fail(await readError(response));
      return;
    }
    const parser = createSSEParser((event) => turn.handle(event));
    const decoder = new TextDecoder();
    const reader = response.body.getReader();
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      parser.push(decoder.decode(value, { stream: true }));
    }
    parser.push(decoder.decode());
    parser.end();
    if (!turn.finished) turn.fail("The connection closed before the answer was complete.");
  } catch (error) {
    turn.fail(error.name === "AbortError" ? "Stopped." : `Network error: ${error.message}`);
  } finally {
    turn.finish();
    controller = null;
    setBusy(false);
  }
}

function setBusy(busy) {
  submit.textContent = busy ? "Stop" : "Ask";
  submit.classList.toggle("stop", busy);
}

form.addEventListener("submit", (event) => {
  event.preventDefault();
  if (controller) {
    controller.abort();
    return;
  }
  const text = question.value.trim();
  if (!text) return;
  let body;
  try {
    // A number field reports unparsable text (e.g. "1e") as an empty value.
    if (topK.validity.badInput) throw new RangeError("Passages must be a whole number.");
    body = queryBody(text, { docIds: documents.selectedIds(), mode: mode.value, topK: topK.value });
  } catch (error) {
    askError.textContent = error.message;
    askError.hidden = false;
    topK.focus();
    return;
  }
  askError.hidden = true;
  question.value = "";
  ask(body);
});

topK.addEventListener("input", () => {
  askError.hidden = true;
});

question.addEventListener("keydown", (event) => {
  // Enter sends, Shift+Enter adds a line, like most chat apps.
  // While an answer streams, Enter does nothing: only the Stop button aborts it.
  if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
    event.preventDefault();
    if (!controller) form.requestSubmit();
  }
});

apiKey.value = storage()?.getItem(KEY_STORAGE) ?? "";
apiKey.addEventListener("change", () => {
  const store = storage();
  if (!store) return;
  if (apiKey.value.trim()) store.setItem(KEY_STORAGE, apiKey.value.trim());
  else store.removeItem(KEY_STORAGE);
});

request("health")
  .then((r) => (r.ok ? r.json() : null))
  .then((health) => {
    if (health && health.version) $("version").textContent = `v${health.version}`;
  })
  .catch(() => {});

const scope = $("scope");
const clearSelection = $("clear-selection");
const documents = initDocuments({
  onSelect(count) {
    scope.textContent = scopeLabel(count);
    clearSelection.hidden = count === 0;
  },
});
clearSelection.addEventListener("click", () => documents.clearSelection());
question.focus();
