# GraphRAG: Qdrant + Neo4j

This document describes the graph-augmented retrieval path added to PASsistant.
The existing Qdrant retrieval pipeline remains the default and the fallback. The
graph is a derived representation of the same knowledge-base documents.

## Architecture

```mermaid
flowchart LR
    Q[User query] --> RW[Query rewrite variants]
    RW --> QD[Qdrant dense + BM25 + reranker]
    QD --> SEED[Seed chunks + scores]
    SEED --> N4J[Neo4j: chunk -> entities -> typed relationships]
    N4J --> EXTRA[Bounded graph chunks]
    SEED --> MERGE[Dedupe by chunk_id + Qdrant hydration]
    EXTRA --> MERGE
    MERGE --> RANK[Joint reranker against canonical query]
    RANK --> TOP[Top-k seeds + bounded neighbor context]
    TOP --> GEN[Grounded generation]
```

Qdrant remains the source of chunk text and direct evidence. Neo4j stores the
same chunks under the exact Qdrant `chunk_id`, plus academic entities and
relationships extracted from those chunks. Graph expansion only adds source
chunks; graph edges are never passed to the generator as standalone facts.

## Stable identity

- Qdrant payload `chunk_id` is the join key.
- Neo4j node `(:Chunk {chunk_id})` uses the same string.
- Re-indexing a document replaces its chunk nodes and prunes graph chunks that no
  longer exist in Qdrant (`GraphChunkIndexer.replace_document`).
- Deleting a document removes its graph chunks and then deletes orphan entities
  (`GraphIndexer.delete_document`).
- `GraphStore.consistency_report` compares the Qdrant chunk-id set with Neo4j and
  reports missing/orphaned chunks and mentions without provenance.

## Automatic synchronization

`GRAPH_SYNC_ENABLED=true` (default) synchronizes the graph whenever
`NEO4J_PASSWORD` is configured, independently of `GRAPH_RAG_ENABLED`. Disabling
graph expansion during retrieval no longer stops graph maintenance.

- Upload, OCR-cache reindex, and document-scoped chunk CRUD (`POST`, `PATCH`,
  `DELETE /documents/{document_id}/chunks...`) mirror the successfully written
  Qdrant chunks to Neo4j, preserving the exact `chunk_id` and source page.
  Deleting the last chunk of a document removes its `Document` node as well.
  Schema constraints are initialized automatically; an initial manual build is
  unnecessary.
- Document deletion removes the corresponding graph chunks, their sourced
  entity relationships, and orphan entities, including with `keep_files=true`.
- While the FastAPI server is running, a background pass starts at startup and
  repeats every `GRAPH_SYNC_INTERVAL_SECONDS` (default 60). It reads the current
  Qdrant collection, repairs missing/changed chunks, and removes graph documents
  no longer present there. This also catches changes made directly in Qdrant.
- Neo4j failure does not undo a successful Qdrant write or interrupt file/cache
  cleanup. Upload/reindex reports a graph issue; deletion and reconciliation log
  failures. A later background pass retries from Qdrant, including after restart.
  Failed Qdrant reads never authorize graph deletion.
- Unchanged chunks keep their existing extraction, including manually built LLM
  policy links. Changed/new chunks receive deterministic extraction only; sync
  does not call OCR, embedding, or LLM providers. Policy extraction for new text
  remains an explicit `--llm-extract` build.

Configure `NEO4J_URI`, `NEO4J_USER`, `NEO4J_PASSWORD`, and `NEO4J_DATABASE`, then
restart the API after upgrading (`uv sync --all-extras`). Set
`GRAPH_SYNC_ENABLED=false` to stop automatic maintenance. CLI/polling ingestion
still runs the immediate hooks; periodic repair requires the API server.

Use a dedicated Neo4j database for the configured `QDRANT_COLLECTION_NAME`.
Reconciliation treats that collection as authoritative for all graph documents;
do not share the database with graphs from other collections. In-process locks
coordinate reconciliation with API writes. Independent workers and direct
database writers are eventually reconciled on subsequent passes; there is no
cross-database transaction or distributed locking.

## Ontology

Entities:

| Type | Examples |
|---|---|
| Course | Keamanan Informasi (IF21W0803) |
| Program | Teknik Informatika |
| Semester | Semester 8 (alias: Semester VIII) |
| ElectiveGroup | Pilihan 2 (alias: Pilihan II) |
| GraduateLearningOutcome | CPL03 |
| AcademicPathway | Peminatan Rekayasa Teknologi Informasi |
| Regulation | Cuti Akademik |
| Requirement | Biaya administrasi cuti 5% dari DPP satu tahun |
| Deadline | 1 Juli - 30 September |
| Evaluation | Evaluasi Tahap I |
| Scholarship | KIP Kuliah |
| Organization | Fakultas Teknik |
| Role | Dekan, Wakil Rektor III |

Relationships are typed and bounded to the set in `ALLOWED_RELATIONSHIP_TYPES`:

`OFFERED_IN`, `PART_OF`, `REQUIRES`, `HAS_DEADLINE`, `APPLIES_TO`,
`EVALUATED_BY`, `PREREQUISITE_OF`, `REQUIRED_FOR`, `CONDITION_OF`, `GOVERNS`.

Every `(:Chunk)-[:MENTIONS]->(:Entity)` relationship stores the extraction
confidence and a source span. Every typed entity-to-entity relationship stores
`source_chunk_id`, an exact `evidence` quote, and `confidence`. The node model is
`(:Entity {entity_id, name, entity_type, normalized_name, aliases})`; entity
identity includes the type, so a Course and a Program with the same name are not
merged.

## Extraction

Two layers:

1. **Deterministic** (`src/graph/extraction.py`): course codes (`IF21Wxxxx`,
   `IF21Pxxxx`, and handbook codes `IF21[0-4]0[1-8]xx`), course titles and SKS
   from table rows, canonical Arabic-numeral `Semester` and `ElectiveGroup`
   entities (storing Roman-numeral forms in `aliases`), code-derived
   `Course -[:PART_OF]-> ElectiveGroup` memberships without blind chunk
   co-occurrence linking, `CPLxx` outcomes, academic pathways, and program
   mentions. This layer is idempotent and has no LLM cost.
2. **LLM policy extraction** (optional, cached): regulation, requirement,
   deadline, evaluation, scholarship, organization, and role entities plus typed
   relationships. The extractor treats the chunk as data, requires an exact
   evidence quote for every relationship, rejects unsupported relationship types,
   and drops relationships whose evidence is not present in the source chunk.
   Results are cached under
   `data/processed/graph_extraction/<collection>/<sha256>.json`, keyed by the
   chunk text and prompt version.

## Build

```bash
# Neo4j (Docker)
docker run -d --name neo4j -p 7474:7474 -p 7687:7687 \
  -e NEO4J_AUTH=neo4j/<password> neo4j:5-community

# deterministic graph (fast, no LLM)
uv run python scripts/build_kb_graph.py --collection passistant_eval_v1 --reset

# deterministic + policy graph (cached LLM extraction)
uv run python scripts/build_kb_graph.py --collection passistant_eval_v1 \
  --reset --llm-extract --max-llm-chunks 150
```

The script writes a manifest to
`data/processed/graph_manifests/<collection>.json` with chunk counts, entity and
relationship counts, extraction usage, and the consistency report.

## Query-time expansion

`RetrievalNode` runs Qdrant retrieval first. Graph candidate selection requires
`RETRIEVAL_STRATEGY=reranker`, `GRAPH_RAG_ENABLED=true`, and a configured Neo4j
password. Other retrieval strategies log a warning and use their Qdrant path.
`GraphExpander`:

1. Takes the top `GRAPH_RAG_SEED_CHUNKS` first-stage candidate ids (default 3)
   and finds their entities (bounded by
   `GRAPH_RAG_MAX_ENTITY_FREQUENCY` to skip generic entities).
2. Prefers entities named in the query (matching canonical `name`,
   `normalized_name`, or word-bounded `aliases` of at least 3 characters,
   suppressing shorter sub-span matches strictly contained inside a longer
   matched entity name) when any are found.
3. Traverses at most `GRAPH_RAG_MAX_HOPS` typed relationships in both directions
   (starting strictly from specific query entities when present, ordered by
   entity document frequency and confidence).
4. Proposes at most `GRAPH_RAG_MAX_EXTRA_CHUNKS` extra chunk ids (default 4),
   excluding every existing Qdrant candidate, ranked by IDF- and
   provenance-weighted entity scores (`query` > `hop-1` > `chunk` / `hop-2`).
5. Preserves all direct candidates. `RetrievalNode` hydrates proposed graph ids
   from Qdrant, dropping ids whose current text is missing. Graph chunks are
   marked `origin="graph"` and carry the shared entity names.
6. Returns the original seeds unchanged if Neo4j is unavailable, the query is
   routed away from graph expansion, or no reliable expansion is found.

In reranker mode, query variants return first-stage candidates without separate
reranker calls. The node merges and deduplicates them, retaining at most
`RETRIEVAL_CANDIDATE_MULTIPLIER * RETRIEVAL_TOP_K` Qdrant candidates (default
2 * k). After graph hydration, one reranker scores the entire pool against the
same canonical query and selects at most k seeds. Graph candidates have no
reserved final slots or fabricated relevance scores. With k=5 and the defaults,
the final reranker sees at most 10 direct + 4 graph candidates.

Neighbors are added after seed selection. `RETRIEVAL_CONTEXT_TOKEN_BUDGET`
(default 8192, measured with `CHUNK_ENCODING`) limits the total chunk-text tokens.
Whole chunks are packed in seed-first order, followed by neighbors whose parent
seed was retained. Prompt instructions, conversation history, and answer tokens
need their own room in the model context window. Confidence is calculated from
the retained seeds. Graph hydration failure retains direct candidates for joint
ranking; reranker failure follows the existing retrieval error path.

Limits: `GRAPH_RAG_MAX_ENTITIES`, `GRAPH_RAG_MAX_EXTRA_CHUNKS`,
`GRAPH_RAG_MAX_HOPS` (1-2), `GRAPH_RAG_TIMEOUT_SECONDS`, and
`GRAPH_RAG_ALLOWED_RELATIONSHIPS`. Cypher queries are parameterized; the only
dynamically interpolated value is a relationship type validated against the
allow-list.

## Routing

- `GRAPH_RAG_ROUTING=always`: expand every query (Candidate B).
- `GRAPH_RAG_ROUTING=multi_hop`: expand only relationship-heavy queries such as
  `dan`, `serta`, `beda`, `syarat`, `prosedur`, `bagaimana` (Candidate C).
- `GRAPH_RAG_ENABLED=false`: existing RAG only (Baseline A).

## Evaluation

All candidates use the same testset (`public_beta_v1_2.jsonl` for the final run),
the same RAGAS judge, `FactualCorrectness(mode="f1")`, and the same index.

```bash
# Baseline A: vector retrieval only
GRAPH_RAG_ENABLED=false uv run python -m src.eval evaluate \
  --dataset tests/fixtures/eval/public_beta_v1_1.jsonl --mode live \
  --run-name baseline_A --output-dir src/eval/reports

# Candidate B: graph expansion, same generation settings
GRAPH_RAG_ENABLED=true GRAPH_RAG_ROUTING=always uv run python -m src.eval evaluate \
  --dataset tests/fixtures/eval/public_beta_v1_1.jsonl --mode live \
  --run-name candidate_B --output-dir src/eval/reports
```

Graph-specific diagnostics are logged in `graph_trace` on the agent state:
seed entity count, expanded entity count, extra chunk count, elapsed milliseconds,
and the graph chunk ids.

Measured offline ablation of the previous reserved-slot design (2026-10-27,
65 baseline samples): graph expansion added
2.42 chunks on average to 53 samples, but because it reserves slots inside the fixed
top-k budget it displaced direct seeds. The lexical reference-coverage proxy moved from
0.7903 to 0.7833; no tested `max-extra`/routing setting improved it. GraphRAG is therefore
left disabled by default and is **not** claimed as a quality improvement. Full RAGAS
Candidate B/C scores are blocked pending a working judge quota; see
`experiments/archive/2026-10_rag_tuning/FINAL_RESULTS.md`.

## Limitations

- Neo4j is a derived store; automatic repair requires configured credentials and
  a running API server. `scripts/build_kb_graph.py` remains available for explicit
  rebuilds and optional LLM policy extraction.
- LLM extraction is sampled (`--max-llm-chunks`); chunks outside the sample only
  receive deterministic links. Increase the sample or rebuild before relying on
  policy graph coverage.
- The graph currently has no authorization layer beyond the public knowledge
  base; student-record data must never be indexed into it.
