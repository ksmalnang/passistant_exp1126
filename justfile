# PASsistant task runner (https://just.systems)
# Run `just` or `just --list` to view available recipes.

set shell := ["sh", "-eu", "-c"]
set windows-shell := ["powershell.exe", "-NoLogo", "-NoProfile", "-Command"]

# Show available recipes
[private]
default:
    @just --list --unsorted

# --- Setup & Dependencies ---

# Sync all dependencies (core, dev, and eval extras)
[group('setup')]
sync:
    uv sync --all-extras

# Sync locked production dependencies only (no dev extras)
[group('setup')]
sync-prod:
    uv sync --frozen --no-dev

# Sync all dependencies and bootstrap .env from .env.example if missing
[group('setup')]
setup: sync
    uv run python -c "import pathlib, shutil; p, ex = pathlib.Path('.env'), pathlib.Path('.env.example'); created = (not p.exists()) and ex.exists(); shutil.copyfile(ex, p) if created else None; print('Created .env from .env.example' if created else '.env already exists')"

# Refresh uv.lock from pyproject.toml
[group('setup')]
lock:
    uv lock

# --- Run / Interfaces ---

# Run FastAPI development server with hot reload
[group('run')]
api port="8000" host="127.0.0.1":
    uv run uvicorn src.api:app --reload --host {{host}} --port {{port}}

# Run FastAPI server without reload
[group('run')]
api-prod port="8000" host="0.0.0.0":
    uv run uvicorn src.api:app --host {{host}} --port {{port}}

# Launch the interactive CLI chatbot
[group('run')]
cli:
    uv run chatbot

# Run the Telegram bot in local polling mode
[group('run')]
telegram:
    uv run python -m src.telegram_bot.polling

# --- Quality ---

# Format Python code with Ruff
[group('quality')]
fmt:
    uv run ruff format .

# Check Python formatting without modifying files
[group('quality')]
fmt-check:
    uv run ruff format --check .

# Lint codebase with Ruff
[group('quality')]
lint *args:
    uv run ruff check . {{args}}

# Lint and auto-fix safe issues with Ruff
[group('quality')]
lint-fix:
    uv run ruff check --fix .

# Static type-check src/ with BasedPyright (src/eval/ excluded by pyproject.toml)
[group('quality')]
typecheck:
    uv run basedpyright src/

# Run all static checks (format check, lint, typecheck)
[group('quality')]
check: fmt-check lint typecheck

# --- Testing ---

# Run primary offline test suite (unit + API)
[group('test')]
test *args:
    uv run pytest tests/unit tests/api -q {{args}}

# Run unit tests
[group('test')]
test-unit *args:
    uv run pytest tests/unit -q {{args}}

# Run API tests
[group('test')]
test-api *args:
    uv run pytest tests/api -q {{args}}

# Run integration tests
[group('test')]
test-integration *args:
    uv run pytest tests/integration -q {{args}}

# Run smoke tests against a live local HTTP server
[group('test')]
test-smoke *args:
    uv run pytest tests/smoke -q {{args}}

# Run regression release-gate tests
[group('test')]
test-regression *args:
    uv run pytest tests/regression -q {{args}}

# Run opt-in live system tests (requires Qdrant, Redis, and LLM credentials)
[group('test')]
[unix]
test-system *args:
    PASSISTANT_SYSTEM_TESTS=1 uv run pytest tests/system {{args}}

# Run opt-in live system tests (requires Qdrant, Redis, and LLM credentials)
[group('test')]
[windows]
test-system *args:
    $env:PASSISTANT_SYSTEM_TESTS = "1"; uv run pytest tests/system {{args}}

# Run full pytest suite (system tests remain skipped unless PASSISTANT_SYSTEM_TESTS=1)
[group('test')]
test-all *args:
    uv run pytest {{args}}

# Run full offline verification (static checks + unit/API tests)
[group('test')]
verify: check test

# --- Infrastructure (Docker) ---

# Start local Qdrant vector database container
[group('infra')]
qdrant-up:
    docker run -d --name passistant-qdrant -p 6333:6333 -p 6334:6334 -v "{{justfile_directory()}}/qdrant_storage:/qdrant/storage" qdrant/qdrant:latest

# Start local Redis cache container
[group('infra')]
redis-up:
    docker run -d --name passistant-redis -p 6379:6379 redis:7-alpine

# Start local Neo4j container for GraphRAG
[group('infra')]
neo4j-up password="password":
    docker run -d --name passistant-neo4j -p 7474:7474 -p 7687:7687 -e NEO4J_AUTH=neo4j/{{password}} neo4j:5-community

# Stop and remove local PASsistant Docker containers
[group('infra')]
infra-down:
    -docker rm -f passistant-qdrant passistant-redis passistant-neo4j

# --- Indexing & GraphRAG ---

# Reindex documents from OCR cache (pass --all, --filename "...", --rebuild-text, etc.)
[group('data')]
reindex *args:
    uv run python scripts/reindex_from_ocr_cache.py {{args}}

# Reindex all OCR-cached documents
[group('data')]
reindex-all *args:
    uv run python scripts/reindex_from_ocr_cache.py --all {{args}}

# Build Neo4j knowledge graph from Qdrant chunks (pass --reset, --llm-extract, --collection, etc.)
[group('data')]
graph-build *args:
    uv run python scripts/build_kb_graph.py {{args}}

# Verify Qdrant chunk IDs match Neo4j Chunk nodes
[group('data')]
graph-check *args:
    uv run python scripts/check_graph_consistency.py {{args}}

# Run retrieval smoke test script against indexed Qdrant documents
[group('data')]
retrieval-smoke *args:
    uv run python scripts/run_retrieval_smoke_test.py {{args}}

# --- Evaluation (RAGAS) ---

# Validate an evaluation JSONL testset and print statistics
[group('eval')]
eval-validate dataset:
    uv run ragas-eval validate --dataset "{{dataset}}"

# Build a synthetic RAGAS testset from indexed Qdrant chunks
[group('eval')]
eval-build output size="20" *args:
    uv run ragas-eval build-dataset --output "{{output}}" --testset-size {{size}} {{args}}

# Run RAGAS evaluation in fixture mode (calls configured judge LLM)
[group('eval')]
eval-fixture dataset fixture *args:
    uv run ragas-eval evaluate --dataset "{{dataset}}" --mode fixture --fixture "{{fixture}}" {{args}}

# Run live RAGAS evaluation against the current Qdrant index
[group('eval')]
eval-live dataset *args:
    uv run ragas-eval evaluate --dataset "{{dataset}}" --mode live {{args}}

# Sweep retrieval strategies (similarity, rrf, reranker) and compare results
[group('eval')]
eval-sweep dataset *args:
    uv run ragas-eval sweep --dataset "{{dataset}}" {{args}}

# Compare existing evaluation report JSON files
[group('eval')]
eval-compare +reports:
    uv run ragas-eval compare {{reports}}

# --- Maintenance ---

# Remove local tool caches and temporary test scratch directories
[group('maintenance')]
clean:
    uv run python -c "import pathlib, shutil; targets = ('.pytest_cache', '.ruff_cache', '.mypy_cache', '.tmp_tests', '.tmp_eval_tests', '.tmp_pytest', '.tmp_probe'); [shutil.rmtree(p, ignore_errors=True) for t in targets if (p := pathlib.Path(t)).exists()]; print('Cleaned temporary caches')"
