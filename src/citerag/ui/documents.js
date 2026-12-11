// The documents panel: lists the tenant's documents, selects the ones to ask about, deletes
// them, and adds files and URLs as background jobs (POST ...?wait=false, then GET /jobs/{id}
// until they finish).
import { ApiError, apiKey, requestJSON } from "./api.js";
import { chunkCount, jobStatus, pollJob, sourceHref } from "./lib.js";

const $ = (id) => document.getElementById(id);

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

function describe(error) {
  return error instanceof ApiError ? error.message : `Network error: ${error.message}`;
}

/** The source as a link when it is a web page, or as plain text. */
function sourceNode(source) {
  const href = sourceHref(source);
  if (!href) return el("span", "doc-source", source);
  const link = el("a", "doc-source", source);
  link.href = href;
  link.target = "_blank";
  link.rel = "noopener noreferrer";
  return link;
}

/**
 * Set up the panel. `onSelect(count)` is called whenever the number of selected documents
 * changes. Returns `selectedIds()`, the ids of the documents to restrict questions to (empty
 * means all of them), and `clearSelection()`.
 */
export function initDocuments({ onSelect = () => {} } = {}) {
  const panel = $("documents");
  const list = $("doc-list");
  const count = $("doc-count");
  const listError = $("doc-error");
  const uploads = $("uploads");
  const fileInput = $("files");
  const urlForm = $("add-url");
  const urlInput = $("url");

  let generation = 0; // ignores list responses that a newer refresh has overtaken
  // Ids of the documents questions are restricted to. Kept while the panel is closed, pruned
  // to the documents that still exist on every refresh, and cleared when the key (the
  // tenant) changes, since ids never carry over between tenants.
  let selected = new Set();

  function select(ids) {
    const changed = ids.size !== selected.size || [...ids].some((id) => !selected.has(id));
    selected = ids;
    if (changed) onSelect(selected.size);
  }

  async function refresh() {
    const mine = ++generation;
    let docs;
    try {
      docs = await requestJSON("documents");
    } catch (error) {
      if (mine !== generation) return;
      listError.textContent = describe(error);
      listError.hidden = false;
      list.replaceChildren();
      count.textContent = "";
      return;
    }
    if (mine !== generation) return;
    const existing = new Set(docs.map((doc) => doc.doc_id));
    select(new Set([...selected].filter((id) => existing.has(id))));
    listError.hidden = true;
    count.textContent = `(${docs.length})`;
    list.replaceChildren(...docs.map(documentRow));
    if (!docs.length) list.append(el("li", "hint", "No documents yet."));
  }

  function documentRow(doc) {
    const row = el("li", "doc");
    const pick = el("input");
    pick.type = "checkbox";
    pick.checked = selected.has(doc.doc_id);
    pick.setAttribute("aria-label", `Ask about ${doc.source}`);
    pick.title = "Ask only about the selected documents";
    pick.addEventListener("change", () => {
      const ids = new Set(selected);
      if (pick.checked) ids.add(doc.doc_id);
      else ids.delete(doc.doc_id);
      select(ids);
    });
    const remove = el("button", "secondary", "Delete");
    const problem = el("p", "error");
    remove.type = "button";
    remove.setAttribute("aria-label", `Delete ${doc.source}`);
    remove.addEventListener("click", async () => {
      if (!window.confirm(`Delete "${doc.source}" (${chunkCount(doc.chunks)}) from the index?`)) {
        return;
      }
      remove.disabled = true;
      problem.remove();
      try {
        await requestJSON(`documents/${encodeURIComponent(doc.doc_id)}`, { method: "DELETE" });
      } catch (error) {
        // A 404 means it is already gone; the refresh below shows that.
        if (!(error instanceof ApiError && error.status === 404)) {
          remove.disabled = false;
          problem.textContent = describe(error);
          row.append(problem);
          return;
        }
      }
      // Drop it from the selection now, even if the refresh below fails.
      if (selected.has(doc.doc_id)) {
        const ids = new Set(selected);
        ids.delete(doc.doc_id);
        select(ids);
      }
      refresh();
    });
    row.append(pick, sourceNode(doc.source), el("span", "doc-chunks", chunkCount(doc.chunks)), remove);
    return row;
  }

  /** A row in the uploads list showing one file or URL's progress. */
  function uploadRow(name) {
    const row = el("li", "upload pending");
    const status = el("span", "upload-status", "Uploading…");
    const dismiss = el("button", "dismiss", "×");
    dismiss.type = "button";
    dismiss.hidden = true;
    dismiss.setAttribute("aria-label", `Dismiss ${name}`);
    dismiss.addEventListener("click", () => row.remove());
    row.append(el("span", "upload-name", name), status, dismiss);
    uploads.append(row);
    return {
      set({ state, message }) {
        row.className = `upload ${state}`;
        status.textContent = message;
        dismiss.hidden = state === "pending";
      },
    };
  }

  /**
   * Submit one ingestion job and follow it in its row. Resolves once the job is accepted
   * (or refused), so callers can send several one after another; polling continues alone.
   */
  async function track(name, submit) {
    const row = uploadRow(name);
    // Jobs belong to a tenant: keep polling with the key the job was submitted with, even if
    // the field changes meanwhile, or the job would look missing.
    const key = apiKey.value;
    let job;
    try {
      job = await submit(key);
    } catch (error) {
      row.set({ state: "error", message: describe(error) });
      return;
    }
    pollJob(() => requestJSON(`jobs/${encodeURIComponent(job.id)}`, {}, key), {
      initial: job,
      onUpdate: (current) => row.set(jobStatus(current)),
    })
      .then((done) => {
        if (done.status === "succeeded") refresh();
      })
      .catch((error) => row.set({ state: "error", message: describe(error) }));
  }

  async function uploadFiles(files) {
    panel.open = true;
    // One upload at a time: each request carries a whole file, and the server queues them.
    for (const file of files) {
      const body = new FormData();
      body.append("file", file, file.name);
      await track(file.name, (key) =>
        requestJSON("documents?wait=false", { method: "POST", body }, key),
      );
    }
  }

  $("choose-files").addEventListener("click", () => fileInput.click());
  fileInput.addEventListener("change", () => {
    const files = [...fileInput.files];
    fileInput.value = ""; // so choosing the same file again fires "change"
    uploadFiles(files);
  });

  urlForm.addEventListener("submit", (event) => {
    event.preventDefault();
    const url = urlInput.value.trim();
    if (!url) return;
    urlInput.value = "";
    track(url, (key) =>
      requestJSON(
        "documents/url",
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ url, wait: false }),
        },
        key,
      ),
    );
  });

  // Files can be dropped anywhere on the page; without this the browser would open them
  // and leave the conversation.
  const hasFiles = (event) => event.dataTransfer?.types.includes("Files");
  document.addEventListener("dragover", (event) => {
    if (!hasFiles(event)) return;
    event.preventDefault();
    event.dataTransfer.dropEffect = "copy";
    document.body.classList.add("dragging");
  });
  document.addEventListener("dragleave", (event) => {
    if (!event.relatedTarget) document.body.classList.remove("dragging");
  });
  document.addEventListener("drop", (event) => {
    if (!hasFiles(event)) return;
    event.preventDefault();
    document.body.classList.remove("dragging");
    // A dropped folder shows up as a file that can't be read; say so instead of failing
    // with a network error. (Entries must be read now: the data is gone after the event.)
    const items = [...event.dataTransfer.items].filter((item) => item.kind === "file");
    const files = [];
    [...event.dataTransfer.files].forEach((file, i) => {
      if (items[i]?.webkitGetAsEntry?.()?.isDirectory) {
        const message = "Folders can't be added; drop the files in it.";
        uploadRow(file.name).set({ state: "error", message });
      } else {
        files.push(file);
      }
    });
    panel.open = true;
    uploadFiles(files);
  });

  // Load the list when the panel is opened, and again when the key (the tenant) changes.
  panel.addEventListener("toggle", () => {
    if (panel.open) refresh();
  });
  apiKey.addEventListener("change", () => {
    select(new Set());
    if (panel.open) refresh();
  });

  return {
    selectedIds: () => [...selected],
    clearSelection() {
      select(new Set());
      for (const box of list.querySelectorAll("input[type=checkbox]")) box.checked = false;
    },
  };
}
