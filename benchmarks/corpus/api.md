# REST API

The Tidewell API lives at https://api.tidewell.example/v2 and speaks JSON. Create a personal
access token under Profile > Developer and send it in the Authorization header as a bearer
token. Tokens can be scoped to read-only access and given an expiry date.

## Rate limits

Each token can make 600 requests per minute, and each workspace 3000 requests per minute across
all of its tokens. When a limit is exceeded the API answers with status 429 and a Retry-After
header that says how many seconds to wait before trying again. Search endpoints count as five
requests each.

## Pagination

List endpoints return at most 100 items per page. The response includes a next_cursor field;
pass it as the cursor parameter to fetch the following page, and stop when it is null. Cursors
stay valid for 24 hours.

## Webhooks

Webhooks send a POST request to your URL when notes are created, updated or deleted. Every
delivery is signed with HMAC-SHA256 in the Tidewell-Signature header, so you can check that it
came from us. Failed deliveries are retried with exponential backoff for up to three days, and
a webhook that keeps failing for that long is disabled automatically.
