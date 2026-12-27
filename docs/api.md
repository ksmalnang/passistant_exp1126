# API Reference

PASsistant exposes a FastAPI HTTP API at the root path (there is no `/api`
version prefix). When the server is running locally, the interactive Swagger UI
is at `http://localhost:8000/docs`, ReDoc is at `http://localhost:8000/redoc`,
and the OpenAPI schema is at `http://localhost:8000/openapi.json`.

Start the server with:

```bash
uv run uvicorn src.api:app --reload --port 8000
```

## Conventions and access

- Chat endpoints (`POST /chat`, `POST /chat/stream`) accept JSON
  (`application/json`) with `message` and optional `thread_id`. Extra fields or
  non-JSON payloads (such as file attachments) are rejected with `422`.
- Document ingestion (`POST /documents`) accepts `multipart/form-data` with
  repeated `files` fields. All other request and response bodies are JSON
  unless stated otherwise.
- A `thread_id` may be omitted to create a chat session. Reuse the returned ID
  to continue that conversation. Sessions, checkpoints, and replay state are
  process-local. When the registry exceeds `SESSION_MAX_ACTIVE`, it evicts
  the least recently used idle sessions and their checkpoints and replay state.
- Document mutation, chunk mutation, and reindex endpoints (`POST /documents`,
  `DELETE /documents`, `POST /documents/{document_id}/chunks`,
  `PATCH /documents/{document_id}/chunks/{chunk_id}`,
  `DELETE /documents/{document_id}/chunks/{chunk_id}`, and all
  `/documents/.../reindex*` routes) require the `X-Admin-Key` header to match
  `ADMIN_API_KEY`. They return `403` when the key is missing, invalid, or not
  configured.
- Telegram webhook requests require Telegram support to be enabled and the
  `X-Telegram-Bot-Api-Secret-Token` header to match
  `TELEGRAM_WEBHOOK_SECRET_TOKEN`.
- Chat requests and admin document endpoints are rate-limited by client IP. The
  default is 20 requests per minute (`RATE_LIMIT_PER_MINUTE`), and `429`
  responses include a `Retry-After` header. WebSocket messages are checked
  against the same limiter. Chat cancellation remains available when this limit
  has been exhausted.
- Most errors use FastAPI's standard JSON shape: `{"detail":"..."}`. Security
  guardrail rejections (`prompt_injection`, `empty_message`, `message_too_long`,
  `guardrail_unavailable`) return `400`; `out_of_scope` and
  `unauthorized_data_request` verdicts return a short refusal response without
  invoking the RAG workflow; rate limits return `429`.
- The CORS middleware allows `GET`, `POST`, `PATCH`, `DELETE`, and `OPTIONS`, with
  `Content-Type`, `Authorization`, `X-Admin-Key`, `Last-Event-ID`, and
  `X-Request-ID` request headers, and exposes `X-Request-ID`, `Location`, and
  `Retry-After`. Wildcard origins (`*`) disable `allow_credentials` and are
  stripped when `APP_ENV=production`. WebSocket handshakes enforce the same
  allowed-origin policy when an `Origin` header is present.

## Endpoint summary

| Method | Path | Description | Access |
| --- | --- | --- | --- |
| `GET` | `/health` | API and dependency health | Public |
| `POST` | `/chat` | Text-only chat request (JSON) | Rate-limited |
| `POST` | `/chat/stream` | Chat response as Server-Sent Events (SSE, JSON body) | Rate-limited |
| `POST` | `/chat/{thread_id}/cancel` | Stop the current HTTP/SSE/WebSocket chat run | Public |
| `GET` | `/documents` | List indexed documents | Public |
| `POST` | `/documents` | OCR and ingest PDF/image files into the shared index | Admin key, rate-limited |
| `DELETE` | `/documents` | Delete indexed documents by `filename` query param | Admin key, rate-limited |
| `GET` | `/documents/{document_id}/chunks` | List chunks for one indexed document | Public |
| `GET` | `/documents/{document_id}/chunks/{chunk_id}` | Get one chunk by document and chunk ID | Public |
| `POST` | `/documents/{document_id}/chunks` | Create and embed a new chunk under an existing document | Admin key, rate-limited |
| `PATCH` | `/documents/{document_id}/chunks/{chunk_id}` | Partially update a chunk (auto re-embeds on text/breadcrumb change) | Admin key, rate-limited |
| `DELETE` | `/documents/{document_id}/chunks/{chunk_id}` | Delete a single chunk from an indexed document | Admin key, rate-limited |
| `POST` | `/documents/reindex` | Reindex cached documents by `filename` query param | Admin key, rate-limited |
| `POST` | `/documents/{document_id}/reindex` | Reindex one cached document | Admin key, rate-limited |
| `POST` | `/documents/reindex-jobs` | Start a bulk reindex job | Admin key, rate-limited |
| `GET` | `/documents/reindex-jobs/{job_id}` | Get bulk job status | Admin key, rate-limited |
| `DELETE` | `/documents/reindex-jobs/{job_id}` | Request bulk job cancellation | Admin key, rate-limited |
| `POST` | `/telegram/webhook` | Receive a Telegram update (when enabled) | Telegram secret |
| `WS` | `/ws/{thread_id}` | Stream chat events over WebSocket | Rate-limited |

## Chat

### `POST /chat`

Send a text message and receive the complete answer. Chat attachments and
personal student record lookup are unavailable. Use `POST /documents` to manage
documents in the shared retrieval index.

JSON body fields:

| Field | Type | Required | Description |
| --- | --- | --- | --- |
| `message` | string | Yes | User's message |
| `thread_id` | string | No | Existing conversation ID; omit to start a session |

Example:

```bash
curl -X POST http://localhost:8000/chat \
  -H 'Content-Type: application/json' \
  -d '{"message": "What are the requirements for graduation?", "thread_id": "my-thread-id"}'
```

A successful response is a `ChatResponse`:

```json
{
  "id": "message-uuid",
  "response": "The answer text...",
  "thread_id": "my-thread-id",
  "intent": "query_document",
  "documents_processed": 0,
  "citations": []
}
```

`documents_processed` is retained for response compatibility and is always `0`.

`citations` contains source details when documents support the answer. Citation
items may include `id`, `document_id`, `filename`, `title`, `section`, `page`,
`source_locations`, `score`, `chunk_id`, `snippet`, `formatted`, `is_cited`,
`origin`, and `neighbor_of`.
`formatted` is the ready-to-display IEEE-style reference string for that citation.
`is_cited` is `true` only when the response text references that citation's inline
marker (e.g. `[1]`). When a retrieved chunk was expanded as a ±1 document neighbor,
`origin` is `"neighbor"` and `neighbor_of` holds the parent seed's `chunk_id`.
Citation previews mask recognized personal identifiers before truncation.

Common responses include `400` when the input guard rejects a message, `422`
for invalid form data, `429` when the rate limit is exceeded, and `500` with
a client-safe message when chat processing fails. A request
stopped through the cancellation endpoint returns `409` with a cancellation
detail. Supply your own `thread_id` when starting a non-streaming request if
you need to stop it before its response arrives.

### `POST /chat/stream`

Uses the same JSON body fields as `/chat`, but returns `text/event-stream`.
Each SSE frame has an `id`, an `event` name, and a JSON `data` field. The JSON
payload is a `ChatStreamEvent`:

```json
{
  "event_id": "run-uuid:1",
  "event_type": "run.started",
  "thread_id": "my-thread-id",
  "run_id": "run-uuid",
  "timestamp": "2026-01-01T12:00:00Z",
  "sequence": 1,
  "data": {
    "message": "user request accepted",
    "resume_supported": true
  }
}
```

Event names and their `data` fields:

| Event | Data fields |
| --- | --- |
| `run.started` | `message`, `resume_supported` |
| `run.status` | `stage`, `label`, `meta` |
| `message.delta` | `text`, `index` |
| `run.completed` | `response`, `intent`, `documents_processed`, `citations` |
| `run.failed` | `code`, `message`, `retryable` |
| `run.cancelled` | `message`, `response` (empty string) |

The `meta` object in `run.status` may contain a numeric `chunk_count` after retrieval.
SSE and WebSocket send progress during processing. A successful run sends its
finalized and filtered text in one `message.delta` event just before `run.completed`.

Example request:

```bash
curl -N -X POST http://localhost:8000/chat/stream \
  -H 'Content-Type: application/json' \
  -d '{"message": "Summarize the academic calendar", "thread_id": "my-thread-id"}'
```

To resume an in-memory run, send the last received event ID using either the
`Last-Event-ID` header or the `last_event_id` query parameter (you may omit
`message` when resuming). Event IDs have
the form `<run_id>:<sequence>` and must match an event in the retained run
for the requested thread. An unavailable cursor returns a `run.failed` event
with code `RESUME_UNAVAILABLE`. To start a new run, omit the cursor and provide
a non-empty `message`. SSE responses include `Cache-Control: no-cache` and
`X-Accel-Buffering: no`.

### `POST /chat/{thread_id}/cancel` — Stop

Stop the current run for a thread, whether it was started through `/chat`,
`/chat/stream`, or `/ws/{thread_id}`. Use a separate HTTP request while the
original connection is still open. The optional `run_id` query parameter must
match the current run; streaming clients should always pass the ID received in
`run.started` to prevent a delayed Stop from cancelling the next turn.

```bash
curl -X POST "http://localhost:8000/chat/my-thread-id/cancel?run_id=run-uuid"
```

```json
{"thread_id": "my-thread-id", "run_id": "run-uuid", "status": "cancelled"}
```

The response waits for workflow cancellation and cleanup. All SSE/WebSocket
subscribers receive one terminal `run.cancelled` event with an empty
`data.response`. The original non-streaming `/chat` request
returns `409`. The thread remains usable: send the next message without a
resume cursor to start a new run. A cancelled run can still be replayed with
its last event ID until another run replaces it.

Repeated Stop requests are idempotent. If a run already completed or failed,
`200` returns its actual `completed` or `failed` status. A thread with no retained run
returns `404`; a mismatched `run_id` returns `409` without cancelling anything.
There is one active run per thread; simultaneous requests with the same prompt
subscribe to or await that run, while a different prompt on a busy thread
returns `409` on `/chat` or a `run.failed` event with code `RUN_IN_PROGRESS` on
SSE/WebSocket.

Cancellation is cooperative: synchronous work already running in worker threads
and requests already sent to an upstream provider may finish independently.
Their late results are not published as a completed chat response. Run state is
process-local, so cancellation requests must reach the same API worker as the
original run (use one worker or sticky routing).

## Documents

All document mutations (`POST /documents`, `DELETE /documents`, and reindex
endpoints) require `X-Admin-Key` and share the configured rate limit.

### `GET /documents`

Return a list of indexed documents:

```json
[
  {
    "document_id": "document-uuid",
    "filename": "handbook.pdf",
    "chunks": 42,
    "doc_title": "Academic Handbook"
  }
]
```

### `POST /documents`

Upload one or more files as repeated `files` form fields (up to
`UPLOAD_MAX_FILES`, default `10`, per request). Supported formats are
PDF, PNG, JPEG, GIF, and WEBP, verified by file magic bytes alongside declared
content type and extension. Filenames are sanitized to their basename. The
per-file limit is 50 MiB for PDFs and 10 MiB for images. Empty files and
excessive batches return `400`; unsupported or spoofed media types return `415`;
files that exceed their limits return `413`. The endpoint returns `201 Created`
with one result per file and continues processing the remaining files after a
failure. A file that produces zero indexable chunks or fails ingestion has
`success: false`, `status: "failed"`, and a client-safe `error`. Its OCR cache,
when available, can be used for reindexing.

```bash
curl -X POST http://localhost:8000/documents \
  -H 'X-Admin-Key: YOUR_ADMIN_API_KEY' \
  -F 'files=@handbook.pdf' \
  -F 'files=@calendar.png'
```

Each result includes `success`, `document_id`, `filename`, `document_type`, and
`status`. It may also include `document_title`, `parsed_pages`, `failed_pages`,
`ocr_warnings`, `quality_warning`, or `error`.

### `DELETE /documents`

Delete indexed content matching the `filename` query parameter. By default,
deletion also removes the OCR cache and original file. Set `keep_files=true` to
remove only the vectors and search cache. You can later delete the retained
files by sending a full delete for the same filename. Raw file storage retains a
filename record for this purpose when vectors are removed.

```bash
curl -X DELETE \
  'http://localhost:8000/documents?filename=handbook.pdf&keep_files=true' \
  -H 'X-Admin-Key: YOUR_ADMIN_API_KEY'
```

Returns `success`, `document_id`, and `filename`. Returns `404` when no matching
document exists and `409` if the document is currently locked.

## Document Chunks

Chunks are scoped to an existing indexed `document_id`. Read endpoints (`GET`)
are public like `GET /documents`; mutations (`POST`, `PATCH`, `DELETE`) require
`X-Admin-Key` and share the rate limiter.

Manual chunk mutations are written directly to Qdrant (invalidating the Redis
search cache and mirroring to Neo4j when graph sync is enabled) and do not alter
the persisted OCR cache. Reindexing that document from its OCR cache later will
overwrite manual chunk edits.

### `GET /documents/{document_id}/chunks`

Return ordered chunks for one indexed document. Optional query parameters:
`limit` (`1`–`200`, default `50`), `offset` (default `0`), and `page` (1-based
page filter). Returns `404` when no indexed chunks exist for `document_id`.

```bash
curl "http://localhost:8000/documents/document-uuid/chunks?limit=20&offset=0&page=1"
```

Response (`DocumentChunkListResponse`):

```json
{
  "document_id": "document-uuid",
  "filename": "handbook.pdf",
  "doc_title": "Academic Handbook",
  "document_type": "policy",
  "total": 1,
  "limit": 20,
  "offset": 0,
  "chunks": [
    {
      "chunk_id": "document-uuid:chunk:0",
      "document_id": "document-uuid",
      "filename": "handbook.pdf",
      "doc_title": "Academic Handbook",
      "document_type": "policy",
      "text": "Academic leave requires approval from the Dean.",
      "chunk_index": 0,
      "pages": [1],
      "source_locations": [{"page": 1}],
      "breadcrumb": "BAB II > Cuti Akademik",
      "token_count": 9,
      "start_char": 0,
      "end_char": 47
    }
  ]
}
```

### `GET /documents/{document_id}/chunks/{chunk_id}`

Return one indexed chunk (`ChunkResponse`). Returns `404` if the document or
chunk does not exist.

```bash
curl "http://localhost:8000/documents/document-uuid/chunks/document-uuid:chunk:0"
```

### `POST /documents/{document_id}/chunks`

Create and embed a new chunk under an existing indexed document, inheriting
`filename`, `doc_title`, and `document_type`. Returns `201 Created` with the
created `ChunkResponse`.

JSON body fields (`extra` fields are rejected with `422`):

| Field | Type | Required | Description |
| --- | --- | --- | --- |
| `text` | string | Yes | Non-empty chunk text |
| `pages` | list[int] | No | 1-based page numbers (defaults to `[1]`) |
| `breadcrumb` | string | No | Optional section heading breadcrumb |
| `chunk_index` | int | No | Non-negative index; appends after max existing index if omitted |

```bash
curl -X POST http://localhost:8000/documents/document-uuid/chunks \
  -H 'Content-Type: application/json' \
  -H 'X-Admin-Key: YOUR_ADMIN_API_KEY' \
  -d '{"text": "Maximum study load is 24 SKS.", "pages": [3], "breadcrumb": "BAB III"}'
```

Returns `404` if the target document is not indexed, `409` if the document is
locked or `chunk_index` collides with an existing chunk, and `422` for invalid
payloads.

### `PATCH /documents/{document_id}/chunks/{chunk_id}`

Partially update an existing chunk. At least one of `text`, `pages`,
`breadcrumb`, or `chunk_index` must be provided. Pass `"breadcrumb": null` (or
`""`) to clear the breadcrumb. Dense and BM25 vectors are recomputed only when
`text` or `breadcrumb` changes; metadata-only updates (`pages` or `chunk_index`)
replace the payload in place without calling the embedding provider.

```bash
curl -X PATCH http://localhost:8000/documents/document-uuid/chunks/document-uuid:chunk:0 \
  -H 'Content-Type: application/json' \
  -H 'X-Admin-Key: YOUR_ADMIN_API_KEY' \
  -d '{"text": "Updated rule text.", "pages": [1, 2]}'
```

Returns `200 OK` with the updated `ChunkResponse`, `404` when the document or
chunk is missing, `409` when locked or `chunk_index` collides, and `422` for
empty or invalid payloads.

### `DELETE /documents/{document_id}/chunks/{chunk_id}`

Delete one chunk from Qdrant, invalidate the search cache, and mirror the
removal to Neo4j. Deleting the last remaining chunk leaves the OCR cache and
raw file intact (similar to `DELETE /documents?keep_files=true`) and removes
the Neo4j `Document` node.

```bash
curl -X DELETE http://localhost:8000/documents/document-uuid/chunks/document-uuid:chunk:0 \
  -H 'X-Admin-Key: YOUR_ADMIN_API_KEY'
```

Returns `{"success": true, "document_id": "...", "chunk_id": "...", "remaining_chunks": 0}`.
Returns `404` if missing and `409` if the document is locked.

## Reindexing (admin)

Reindexing rebuilds the index from OCR cache without running OCR again.

### `POST /documents/reindex`

Reindex every cached document matching the `filename` query parameter. Accepts
the optional `rebuild_text` query parameter (default `false`) and returns a list
of per-document results (`document_id`, `filename`, `status`, `chunks`, and
optional `error`).

```bash
curl -X POST \
  'http://localhost:8000/documents/reindex?filename=handbook.pdf&rebuild_text=false' \
  -H 'X-Admin-Key: YOUR_ADMIN_API_KEY'
```

### `POST /documents/{document_id}/reindex`

Optional query parameter: `rebuild_text` (default `false`), which re-derives
page text from cached layout blocks before indexing.

```bash
curl -X POST \
  'http://localhost:8000/documents/document-uuid/reindex?rebuild_text=false' \
  -H 'X-Admin-Key: YOUR_ADMIN_API_KEY'
```

Returns `document_id`, `filename`, `status`, and `chunks`. Returns `404` when
OCR cache is missing, `409` when the document is locked, and `500` if
reindexing fails.

### Bulk reindex jobs

`POST /documents/reindex-jobs` accepts a JSON body and returns `202 Accepted`.
`document_ids: null` selects every document with an OCR cache.

```json
{
  "rebuild_text": false,
  "document_ids": ["document-uuid"]
}
```

Response:

```json
{
  "job_id": "job-uuid",
  "status": "queued",
  "total": 1
}
```

The response includes a `Location` header pointing to the job status endpoint.
Use `GET /documents/reindex-jobs/{job_id}` to read progress, including
`processed`, `succeeded`, `skipped_no_cache`, `failed`, and per-document
`results`. `DELETE` on the same path requests cancellation; the active document
is allowed to finish before the job stops. Unknown jobs return `404`; a job
that cannot be cancelled returns `409`.

## WebSocket chat

Connect to `ws://localhost:8000/ws/{thread_id}`. Send either a plain text
message or a JSON object with `message` and optional `last_event_id`:

```json
{
  "message": "What does the handbook say about exams?",
  "last_event_id": null
}
```

The server sends JSON-encoded `ChatStreamEvent` objects using the same event
names as `/chat/stream`. WebSocket chat currently accepts text only (no file
attachments). Rate-limit or input-guard rejections are returned as a
`run.failed` event.

Client disconnects stop socket delivery without sending further events or another
close frame. The chat run remains available for replay; reconnect with
`{"last_event_id": "..."}` (without needing to resend `message`) to resume the
buffered stream. The same cursor checks apply
to WebSocket and SSE. To stop generation explicitly,
call `POST /chat/{thread_id}/cancel?run_id=...` while keeping the socket open;
the socket receives `run.cancelled` and can then accept the next chat message.

## Health check

`GET /health` returns `status`, `version`, `environment`, and `redis` and
`qdrant` dependency statuses. The overall status is `degraded` when either
configured dependency is unhealthy; an unconfigured Redis dependency is
reported as `disabled`.

## Telegram webhook

When `TELEGRAM_ENABLED=true`, the API initializes the Telegram bot client during
startup and, if both `TELEGRAM_WEBHOOK_URL` and `TELEGRAM_WEBHOOK_SECRET_TOKEN`
are configured, registers the webhook with Telegram automatically. Telegram sends
its update JSON to `POST /telegram/webhook` with the
`X-Telegram-Bot-Api-Secret-Token` header. The endpoint acknowledges a valid
update with `{"ok": true}` and processes it in a background task. A disabled
integration returns `404`; an unset webhook secret returns `503`; an invalid
secret returns `403`.
