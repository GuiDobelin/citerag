// Requests to the citerag API from the web UI, with the API key typed into the header.
import { authHeaders, errorMessage } from "./lib.js";

export const apiKey = document.getElementById("api-key");

// API paths are relative to the page, so the UI also works behind a proxy prefix.
export const apiUrl = (path) => new URL(`../${path}`, document.baseURI);

/**
 * `fetch` an API path with the API key: the one in the field, or `key` to keep using the key
 * a job was submitted with. Rejects only on network errors, like `fetch`.
 */
export function request(path, init = {}, key = apiKey.value) {
  return fetch(apiUrl(path), {
    ...init,
    headers: { ...(init.headers || {}), ...authHeaders(key) },
  });
}

/** An error whose message is the API's `detail`, ready to show. */
export class ApiError extends Error {
  constructor(message, status) {
    super(message);
    this.status = status;
  }
}

/** The message for a failed response; a 401 also moves the focus to the key field. */
export async function readError(response) {
  let body = null;
  try {
    body = await response.json();
  } catch {
    // not JSON (e.g. a proxy error page)
  }
  if (response.status === 401) apiKey.focus();
  return errorMessage(response.status, body, response.headers.get("Retry-After"));
}

/** `request` that resolves to the parsed JSON body (null for 204) or throws an ApiError. */
export async function requestJSON(path, init, key) {
  const response = await request(path, init, key);
  if (!response.ok) throw new ApiError(await readError(response), response.status);
  return response.status === 204 ? null : response.json();
}
