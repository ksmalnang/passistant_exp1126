# Retrieval Pipeline

## Overview

The retrieval pipeline transforms a user question into relevant document context through multiple stages: query processing, vector search, result ranking, and confidence scoring.

## Pipeline Stages

```mermaid
flowchart TD
    Q["User Question"] --> QP["1. Query Processing (skip Jev on turn 1, up to 3 variants)"]
    QP -->|"[original, rewritten, expanded]"| PS["2. Parallel Hybrid Search (Dense + BM25 -> Intra-query RRF)"]
    PS -->|"Cross-Query RRF + cap 4x top_k"| GP["3. Enrichment: GraphRAG (from fresh pool) + Follow-up Evidence"]
    GP --> RR["4. Joint Cross-Encoder Reranking"]
    RR -->|"top-k seeds + token budget"| CS["5. Confidence Gate (seeds only)"]
    CS -->|"non-empty seeds"| NE["6. Neighbor Expansion (+-1) + Contiguous Document Ordering"]
    NE --> OUT["Retrieved Context"]

    subgraph QP_SUB["Query Processing"]
        direction LR
        LLM_R["LLM Rewrite (Refinement vs Drill-Down)"]
        SYN["Synonym Expand"]
        SEM["Structural Numeral Normalize"]
    end

    subgraph PS_SUB["Parallel Hybrid Search"]
        direction LR
        E1["Embed + Dense"]
        B1["BM25 Sparse"]
        RRF["Intra-query RRF"]
    end
```

## 1. Query Processing

### Multi-Query Generation

For `query_document` intent, up to 3 query variants are generated:

| Variant | Source | Example |
|---------|--------|---------|
| Original | User input | "Kak, kalau aku telat bayar DPP, bisa ikut perwalian?" |
| Rewritten | LLM compression | "syarat perwalian pembayaran DPP" |
| Expanded | Synonym + normalization | "syarat perwalian pembayaran DPP" (with semester normalization) |

### Follow-Up Rewrite: Constraint Refinement vs Entity Drill-Down

Multi-turn follow-up queries are classified into two distinct modes:

- **Constraint refinement** (e.g., `"Kalau yang praktikum saja?"`, `"Berapa batas SKS-nya?"`): keeps active scope constraints from the previous turn (such as program or semester).
- **Entity drill-down** (e.g., `"Apa saja yang ada di Pilihan 2?"`, `"Isi Pasal 19 apa?"`, `"Jelaskan CPL03"`): targets the standalone definition or member list of a group, code, clause, or section mentioned in the previous answer. Over-constrained inherited `Semester X` clauses are omitted when the user did not repeat `"semester"`, and previous-turn summary-table chunks are not pinned via `carry_follow_up`.

### Structural Numeral Normalization

Documents mix Roman numerals (`"Semester V"`, `"Kelompok Pilihan II"`, `"Evaluasi Tahap I"`, `"Bab IV"`) with Arabic numerals (`"Semester 5"`, `"Pilihan 2"`). The query expander normalizes `1..10` ↔ `I..X` bidirectionally across academic structural labels (`semester`, `pilihan`, `tahap`, `bab`, `bagian`, `kelompok`, `studio`, `tingkat`):

- `"semester 5"` → `"semester V"` / `"pilihan 2"` → `"pilihan II"`
- `"semester V"` → `"semester 5"` / `"pilihan II"` → `"pilihan 2"`

### Synonym Expansion

Domain-specific Indonesian academic synonyms:
- "absen" → "ketidakhadiran"
- "tidak aktif" → "nonaktif"
- "cuti" → "cuti akademik"
- "drop out" → "dikeluarkan"

## 2. Ingestion Pipeline

### Document Processing Flow

```mermaid
flowchart LR
    PDF[PDF Upload] --> OCR[GLM-OCR]
    OCR -->|per-page| Text[Extracted Text]
    Text --> Split[Recursive Token Chunks]
    Split -->|chunks| Embed[Batch Embed]
    Embed --> Qdrant[(Qdrant)]
```

### OCR Cache (Reindex Without OCR)

Raw per-page OCR output is persisted at ingestion time so chunking, table
handling, and indexing can change and documents can be re-indexed without
paying for OCR again. Each document gets one directory:

    data/processed/ocr_cache/{document_id}/pages.json
    data/processed/ocr_cache/{document_id}/meta.json

- `pages.json` stores each page's layout blocks exactly as the OCR provider
  returned them (raw table HTML, labels, and bounding boxes) plus the final
  per-page extracted text, sorted by page index. Failed pages are kept with
  their status and error so page order survives the batch/retry paths.
  Markdown table conversion is lossy (rowspan/colspan are flattened), so
  `layout_details` is the source of truth.
- `meta.json` stores document and OCR metadata (filename, document type,
  number of pages, raw file name, raw file SHA-256, OCR provider/model, page
  status snapshot) and is written **last**: its presence is what marks a cache
  entry as complete. Both files are written atomically (temp file + rename).

The cache is written only by the knowledge-base ingestion path (`POST /upload`).
A cache write failure is logged and never fails ingestion. Set
`OCR_CACHE_ENABLED=false` to disable it. See
[Reindexing from Cache](#7-reindexing-from-cache) below.

### Recursive Token Chunking

Each ingested document is split into overlapping chunks measured with the
`cl100k_base` tiktoken encoding. Ordered separators (`\n\n`, `\n`, `. `, ` `, `""`)
preserve paragraph/sentence boundaries where possible. The recursive splitter
carries character spans through splitting and merging; it does not search for
chunk strings afterward, which would be ambiguous in repeated text. Actual
merged text is token-counted, so the final chunk stays within the token budget.

| Parameter | Default | Env Var |
|-----------|---------|---------|
| Chunk size | 1024 tokens | `CHUNK_SIZE_TOKENS` |
| Chunk overlap | 128 tokens | `CHUNK_OVERLAP_TOKENS` |
| Token encoding | `cl100k_base` | `CHUNK_ENCODING` |
| Separators | `["\n\n", "\n", ". ", " ", ""]` | `CHUNK_SEPARATORS` |

Overlap is a target: whole separator-delimited pieces are retained only while
they fit within that target. It can be smaller at paragraph/recursive boundaries.
`0 <= CHUNK_OVERLAP_TOKENS < CHUNK_SIZE_TOKENS` is validated at configuration load.
Literal tokenizer special-token strings in documents are counted as ordinary text.
The budget refers to `cl100k_base`, independently of the embedding provider's tokenizer.

Each chunk carries:
- `chunk_id` — `{document_id}:chunk:{index}`
- `text` — the chunk content
- `document_id`, `filename`, `doc_title`, `document_type`
- `chunk_type` — `"chunk"`
- `chunk_index` — zero-based position in the document
- `breadcrumb` — optional active Markdown/HTML section heading hierarchy (`"BAB IV > 4.2 Kurikulum > Pilihan 2"`) computed from document offsets without mutating `text`
- `start_char`, `end_char` — exact half-open source offsets
- `token_count`, `chunk_encoding`, `chunk_size_tokens`, `chunk_overlap_tokens`
- `source_locations` — list of `{"page": N}` objects (1-based page numbers
  derived from OCR page boundaries)

### Page Number Tracking

Page numbers are reconstructed from per-page OCR text lengths stored in
`DocumentUpload.ocr_page_status`. Each chunk's character span is mapped
against page boundaries so that chunks spanning multiple pages carry all
relevant page numbers.

Token overlap is never subtracted from character offsets. Retrieval context
renders these complete chunks rather than truncating each one at 2000 characters.
With ±1 expansion, up to `3 * RETRIEVAL_TOP_K` chunks can reach the generator;
the total context is larger than the seed token budget alone.

Migrate `.env` from `CHUNK_SIZE`/`CHUNK_OVERLAP` (characters) to the explicit token
settings above. Legacy names are not interpreted as token settings. Existing
Qdrant chunks remain unchanged until OCR-cache reindexing is requested; rebuilding
requires new embedding calls, but no OCR. Qdrant/Neo4j chunk identities are rebuilt
through the existing synchronization path.

### Embedding and Indexing

Chunks are embedded in batches (32 at a time by default) using the
configured embedding model. When hybrid retrieval (`rrf` or `reranker`)
is active, a BM25 sparse vector is also generated for each chunk.
When a chunk has an active section `breadcrumb`, the breadcrumb is prepended
to the dense embedding input, BM25 sparse input, cross-encoder reranker input
(`[breadcrumb]\ntext`), and generator citation header (`:: breadcrumb`), while
`payload["text"]` preserves the exact slice of the source document.
All vectors and metadata are upserted into Qdrant as individual points.

### Cache Invalidation

Indexing and deletion advance the search cache revision and clear existing
search keys. A lookup started under an older revision can only write to that
revision's keys. Requests bypass the search cache when Redis cannot read its
revision. Mutations also remove cache entries scoped to the document ID.

The same invalidation runs when a document is deleted
(`DELETE /documents?filename=...`), which also removes the OCR cache
directory and the raw file. Pass `?keep_files=true` to keep the cache and raw
file while still deleting vectors and cached search results.

During a later chat turn, prior evidence is checked against Qdrant before it
can appear as source context. The chunk text and pages must still match.

## 3. Search Strategies

### Pure Similarity (`RETRIEVAL_STRATEGY=similarity`)

- Dense cosine similarity only
- `score_threshold=0.2` minimum
- Candidate multiplier: 3x top_k

### RRF Hybrid (`RETRIEVAL_STRATEGY=rrf`)

- Dense + BM25 sparse vectors searched independently
- Fused with Reciprocal Rank Fusion (k=60)
- No absolute score threshold (relative filtering at 50% of top score)
- BM25 uses `Qdrant/bm25` model with stemmer enabled
- Final top-k seeds are packed within `RETRIEVAL_CONTEXT_TOKEN_BUDGET`, scored by the Confidence Gate, expanded with `±1` document neighbors within the remaining budget, and ordered into contiguous reading windows

### Reranker (`RETRIEVAL_STRATEGY=reranker`)

- First stage: direct `search_similar(..., rerank=True)` calls overfetch `RERANKER_CANDIDATE_MULTIPLIER * top_k` candidates; joint multi-query retrieval via `search_many(..., rerank=False)` requests `RETRIEVAL_CANDIDATE_MULTIPLIER * top_k` unranked hybrid candidates per variant directly without double-multiplying.
- Multi-query variants (up to `RETRIEVAL_MAX_QUERY_VARIANTS`, default 3: original, LLM rewrite, and deterministic synonym/semester expansion) are fused by `chunk_id` using Cross-Query Reciprocal Rank Fusion (`k=60`), retaining at most `RETRIEVAL_CANDIDATE_MULTIPLIER * top_k` fresh Qdrant candidates (default `4 * k`). First-turn queries with no prior conversation context skip the Jev follow-up classifier call.
- Optional GraphRAG seeds traversal strictly from the fresh Qdrant pool (`GRAPH_RAG_SEED_CHUNKS`) plus query entities, adding up to `GRAPH_RAG_MAX_EXTRA_CHUNKS` candidates hydrated from Qdrant.
- Eligible previous-turn evidence for a follow-up is revalidated against Qdrant and appended to the unified candidate pool (up to 2 chunks) without evicting fresh Qdrant or GraphRAG candidates.
- One cross-encoder call ranks the unified pool against the canonical query (OpenRouter provider primary, with automatic Jina AI fallback), keeping positive candidates with `reranker_score >= max(0.10, 0.25 * top_score)` (with a top-1 fallback when all positive scores are below `0.10`) up to `RETRIEVAL_TOP_K` seeds.
- Seeds are packed within `RETRIEVAL_CONTEXT_TOKEN_BUDGET` (default 8192) and evaluated by Confidence Scoring first. When zero seeds remain, neighbor expansion is skipped.
- For non-empty seeds, `expand_neighbors()` fetches each seed's `chunk_index - 1` / `chunk_index + 1` from Qdrant, packs neighbors of retained seeds within the remaining token budget, and orders consecutive chunks from the same document in natural reading order (`prev -> seed -> next`) grouped by best seed rank.
- Neighbors retain their own text, identity, filename, title, and source pages. They carry `origin="neighbor"` and `neighbor_of=<seed chunk_id>`, inherit their seed's context score for citation ranking, are labeled `(adjacent context - continuation only)` in the generator prompt header, and are not pinned as independent seeds on subsequent turns.

### Score Fields

- `retrieval_score` is the first-stage vector similarity or RRF score.
- `reranker_score` is present only when reranker mode scores the chunk.
- `final_score` is the final confidence score computed by the Confidence Scoring stage.

## 4. Confidence Scoring

A custom 5-component model evaluates the final retrieved context to assign a confidence level (High, Medium, Low) and determine if an honest fallback is required:
1. **Score Magnitude**: Checks if the top chunk's final score passes a baseline threshold.
2. **Margin**: Compares the top chunk to the rest to ensure it strongly stands out.
3. **Overlap**: Checks if semantic overlap across top results confirms the answer.
4. **Strong Hits**: Counts how many chunks cross a "strong" relevance threshold.
5. **Explicit Policy Rules**: Detects if the query relates to rigid academic rules and ensures policy documents are retrieved.

## 5. Configuration

| Parameter | Default | Description |
|-----------|---------|-------------|
| `RETRIEVAL_TOP_K` | 5 | Maximum seed chunks; `rrf` and `reranker` modes also add their ±1 document neighbors |
| `RETRIEVAL_STRATEGY` | similarity (code) / reranker | Ranking strategy |
| `RETRIEVAL_MAX_QUERY_VARIANTS` | 3 | Maximum query variants searched per turn |
| `RERANKER_CANDIDATE_MULTIPLIER` | 6 | First-stage overfetch ratio for standalone ranked searches |
| `RETRIEVAL_CANDIDATE_MULTIPLIER` | 4 | Fresh Qdrant candidate pool per final seed in joint reranker mode |
| `RETRIEVAL_CONTEXT_TOKEN_BUDGET` | 8192 | Chunk-text token budget for seeds and neighbors |
| `GRAPH_RAG_SEED_CHUNKS` | 3 | Top first-stage candidates used for graph traversal |
| `CHUNK_SIZE_TOKENS` | 1024 | Maximum tokens per chunk |
| `CHUNK_OVERLAP_TOKENS` | 128 | Target token overlap |
| `CHUNK_ENCODING` | cl100k_base | Tiktoken encoding for chunk measurement |
| `OCR_CACHE_ENABLED` | true | Persist raw per-page OCR output for reindexing |
| `OCR_CACHE_DIR` | `DATA_DIR/processed/ocr_cache` | OCR cache location |
| `FASTEMBED_CACHE_DIR` | unset | Optional FastEmbed cache directory (e.g. `fastembed_cache`) for BM25 and local reranker models |
| `REINDEX_JOB_TTL_SECONDS` | 86400 | TTL for async bulk reindex job records |
| `ADMIN_API_KEY` | unset | `X-Admin-Key` value required by reindex endpoints |

## 6. Caching

Search results are cached in Redis with key based on:
- Query text
- Document type filter
- Top-k and score threshold
- Retrieval strategy and reranker config
- BM25 settings
- Search cache revision


## 7. Reindexing from Cache

Reindexing rebuilds chunks and vectors from `pages.json` and never calls OCR.
It reuses the ingestion helper `_build_ocr_result_from_pages`, so the page
order, the `"\n\n"` page join, and page-number offsets are identical to a fresh
ingest. Reindex writes all replacement points before deleting the prior points.
If an upsert fails, the prior points stay in place and the service attempts to
remove any partially written replacements. A cache with no indexable text
produces a failed result for that document. Documents ingested before OCR
caching existed have no cache and must be re-uploaded.

If deleting the prior points fails twice, reindex reports a failure and keeps
the replacements searchable. Retrying reindex clears any remaining older points.

By default the cached per-page text is used. With `rebuild_text` (API) or
`--rebuild-text` (CLI), each page's text is re-derived from its cached layout
blocks with the current table conversion; pages that yield no block text fall
back to their cached text.

The CLI and the API share one service (`src/services/reindex.py`):

    uv run python scripts/reindex_from_ocr_cache.py --document-id <id>
    uv run python scripts/reindex_from_ocr_cache.py --filename "handbook.pdf"
    uv run python scripts/reindex_from_ocr_cache.py --all --rebuild-text

API endpoints (all require `X-Admin-Key` and the chat rate limit):

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/documents/{document_id}/reindex` | Reindex one document (404 without cache, 409 when locked) |
| POST | `/documents/reindex?filename=...` | Reindex every cached document with that filename |
| POST | `/documents/reindex-jobs` | Queue a bulk job (202 + `Location`; 409 when one is active) |
| GET | `/documents/reindex-jobs/{job_id}` | Job progress and per-document results |
| DELETE | `/documents/reindex-jobs/{job_id}` | Request cancellation |

Bulk jobs run sequentially in a single process. The worker periodically refreshes
the active job and its Redis TTL while processing documents. A stale queued or
running record with no local owner is reported as `failed` with error
`interrupted`.
