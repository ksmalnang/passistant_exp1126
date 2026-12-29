# PASsistant task runner (https://just.systems)
# Run `just` to browse recipes, or `just doctor` to check your local setup.

set shell := ["sh", "-eu", "-c"]
set windows-shell := ["powershell.exe", "-NoLogo", "-NoProfile", "-Command"]

# Short aliases for everyday workflows
alias dev := api
alias f := fix
alias c := check
alias t := test
alias v := verify

# Show available recipes grouped by category
[private]
default:
    @echo "PASsistant — run 'just <recipe>' or 'just choose' (fzf)"
    @just --list --unsorted

# Interactive fuzzy recipe picker (requires fzf or $JUST_CHOOSER)
[group('setup')]
[no-exit-message]
choose:
    @just --choose

# --- Setup & Diagnostics ---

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
    @uv run python -c "import pathlib, shutil; p, ex = pathlib.Path('.env'), pathlib.Path('.env.example'); created = (not p.exists()) and ex.exists(); shutil.copyfile(ex, p) if created else None; print('Created .env from .env.example — remember to fill in your API keys.' if created else '.env already exists.')"

# Refresh uv.lock from pyproject.toml
[group('setup')]
lock:
    uv lock

# Check local toolchain, .env, .venv, and service connectivity
[group('setup')]
[no-exit-message]
doctor:
    @uv run python -c "import pathlib, platform, shutil, socket; from src.__version__ import __version__; tools = ('uv', 'just', 'docker'); files = (('.venv', pathlib.Path('.venv').is_dir()), ('.env', pathlib.Path('.env').is_file())); svcs = (('Qdrant', '127.0.0.1', 6333), ('Redis', '127.0.0.1', 6379), ('Neo4j', '127.0.0.1', 7687), ('API', '127.0.0.1', 8000)); ok = lambda b: '[OK]  ' if b else '[MISS]'; probe = lambda h, p: (s := socket.socket(), s.settimeout(0.5), rc := s.connect_ex((h, p)), s.close())[2] == 0; print(f'PASsistant v{__version__} (Python {platform.python_version()})'); print('Tools:'); [print(f'  {ok(bool(shutil.which(t)))} {t}') for t in tools]; print('Workspace:'); [print(f'  {ok(v)} {k}') for k, v in files]; print('Local services:'); [print(f'  {ok(probe(h, p))} {n:7s} ({h}:{p})') for n, h, p in svcs]"

# --- Run / Interfaces ---

# Run FastAPI dev server with hot reload (default: 127.0.0.1:8000)
[group('run')]
[no-exit-message]
api port="8000" host="127.0.0.1":
    @echo "Starting PASsistant API at http://{{host}}:{{port}} (Swagger: http://{{host}}:{{port}}/docs)"
    uv run uvicorn src.api:app --reload --host {{host}} --port {{port}}

# Run FastAPI server without reload (default: 0.0.0.0:8000)
[group('run')]
[no-exit-message]
api-prod port="8000" host="0.0.0.0":
    @echo "Starting PASsistant API (prod) at http://{{host}}:{{port}}"
    uv run uvicorn src.api:app --host {{host}} --port {{port}}

# Check live API /health endpoint
[group('run')]
[no-exit-message]
health port="8000":
    @uv run python -c "import json, socket, sys, httpx; url = 'http://127.0.0.1:{{port}}/health'; s = socket.socket(); s.settimeout(1.0); up = s.connect_ex(('127.0.0.1', int('{{port}}'))) == 0; s.close(); up or sys.exit(f'Unreachable: {url} — start the server with: just api'); r = httpx.get(url, timeout=3); print(f'HTTP {r.status_code} {url}'); print(json.dumps(r.json(), indent=2)); sys.exit(0 if r.is_success else 1)"

# Launch interactive CLI chatbot
[group('run')]
[no-exit-message]
cli:
    uv run chatbot

# Run Telegram bot in local polling mode
[group('run')]
[no-exit-message]
telegram:
    uv run python -m src.telegram_bot.polling

# --- Quality ---

# Auto-fix lint issues and format code with Ruff
[group('quality')]
[no-exit-message]
fix: lint-fix fmt

# Format Python code with Ruff
[group('quality')]
[no-exit-message]
fmt:
    uv run ruff format .

# Check Python formatting without modifying files
[group('quality')]
[no-exit-message]
fmt-check:
    uv run ruff format --check .

# Lint codebase with Ruff
[group('quality')]
[no-exit-message]
lint *args:
    uv run ruff check . {{args}}

# Lint and auto-fix safe issues with Ruff
[group('quality')]
[no-exit-message]
lint-fix:
    uv run ruff check --fix .

# Static type-check src/ with BasedPyright (src/eval/ excluded by pyproject.toml)
[group('quality')]
[no-exit-message]
typecheck:
    uv run basedpyright src/

# Run all static checks (format check, lint, typecheck)
[group('quality')]
[no-exit-message]
check: fmt-check lint typecheck

# --- Testing ---

# Run primary offline test suite (unit + API)
[group('test')]
[no-exit-message]
test *args:
    uv run pytest tests/unit tests/api -q {{args}}

# Run unit tests
[group('test')]
[no-exit-message]
test-unit *args:
    uv run pytest tests/unit -q {{args}}

# Run API tests
[group('test')]
[no-exit-message]
test-api *args:
    uv run pytest tests/api -q {{args}}

# Run integration tests
[group('test')]
[no-exit-message]
test-integration *args:
    uv run pytest tests/integration -q {{args}}

# Run smoke tests against a live local HTTP server
[group('test')]
[no-exit-message]
test-smoke *args:
    uv run pytest tests/smoke -q {{args}}

# Run regression release-gate tests
[group('test')]
[no-exit-message]
test-regression *args:
    uv run pytest tests/regression -q {{args}}

# Run opt-in live system tests (live Qdrant/Redis/LLM)
[group('test')]
[no-exit-message]
[unix]
test-system *args:
    PASSISTANT_SYSTEM_TESTS=1 uv run pytest tests/system {{args}}

# Run opt-in live system tests (live Qdrant/Redis/LLM)
[group('test')]
[no-exit-message]
[windows]
test-system *args:
    $env:PASSISTANT_SYSTEM_TESTS = "1"; uv run pytest tests/system {{args}}

# Run full pytest suite (system tests stay skipped unless PASSISTANT_SYSTEM_TESTS=1)
[group('test')]
[no-exit-message]
test-all *args:
    uv run pytest {{args}}

# Run full offline verification (check + unit/API tests)
[group('test')]
[no-exit-message]
verify: check test

# --- Infrastructure (Docker) ---

[private]
[unix]
_docker-up name *run_args:
    @if docker start {{name}} >/dev/null 2>&1; then echo "Started existing container '{{name}}'"; else docker run -d --name {{name}} {{run_args}} >/dev/null && echo "Created and started container '{{name}}'"; fi

[private]
[windows]
_docker-up name *run_args:
    @docker start {{name}} 2>$null | Out-Null; if ($LASTEXITCODE -eq 0) { Write-Host "Started existing container '{{name}}'" } else { docker run -d --name {{name}} {{run_args}} | Out-Null; if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }; Write-Host "Created and started container '{{name}}'" }

# Start core local infrastructure (Qdrant + Redis)
[group('infra')]
infra-up: qdrant-up redis-up

# Start or reuse local Qdrant container
[group('infra')]
qdrant-up:
    @just _docker-up passistant-qdrant -p 6333:6333 -p 6334:6334 -v "{{justfile_directory()}}/qdrant_storage:/qdrant/storage" qdrant/qdrant:latest
    @echo "  Qdrant dashboard: http://localhost:6333/dashboard"

# Start or reuse local Redis container
[group('infra')]
redis-up:
    @just _docker-up passistant-redis -p 6379:6379 redis:7-alpine
    @echo "  Redis endpoint:   redis://localhost:6379/0"

# Start or reuse local Neo4j container for GraphRAG
[group('infra')]
neo4j-up password="password":
    @just _docker-up passistant-neo4j -p 7474:7474 -p 7687:7687 -e NEO4J_AUTH=neo4j/{{password}} neo4j:5-community
    @echo "  Neo4j browser:    http://localhost:7474"

# Show running Docker containers (pass -a to include stopped containers)
[group('infra')]
infra-status *args:
    @docker ps {{args}} --format "table {{ '{{.Names}}\t{{.Image}}\t{{.Status}}\t{{.Ports}}' }}"

# Stop and remove local PASsistant Docker containers
[group('infra')]
infra-down:
    -docker rm -f passistant-qdrant passistant-redis passistant-neo4j

# --- Indexing & GraphRAG ---

# Reindex documents from OCR cache (e.g. --all, --filename "...", --rebuild-text)
[group('data')]
[no-exit-message]
reindex *args:
    uv run python scripts/reindex_from_ocr_cache.py {{args}}

# Reindex all OCR-cached documents
[group('data')]
[no-exit-message]
reindex-all *args:
    uv run python scripts/reindex_from_ocr_cache.py --all {{args}}

# Build Neo4j knowledge graph from Qdrant chunks (e.g. --reset --llm-extract)
[group('data')]
[no-exit-message]
graph-build *args:
    uv run python scripts/build_kb_graph.py {{args}}

# Verify Qdrant chunk IDs match Neo4j Chunk nodes
[group('data')]
[no-exit-message]
graph-check *args:
    uv run python scripts/check_graph_consistency.py {{args}}

# Run retrieval smoke test script against indexed Qdrant documents
[group('data')]
[no-exit-message]
retrieval-smoke *args:
    uv run python scripts/run_retrieval_smoke_test.py {{args}}

# --- Evaluation (RAGAS) ---

# List available evaluation JSONL datasets with sample counts
[group('eval')]
eval-datasets:
    @uv run python -c "import pathlib; roots = (pathlib.Path('tests/fixtures/eval'), pathlib.Path('experiments/rag_evaluation/datasets')); rows = [(p, sum(1 for ln in p.read_text(encoding='utf-8').splitlines() if ln.strip())) for r in roots if r.is_dir() for p in sorted(r.glob('*.jsonl'))]; [print(f'{n:4d} samples  {p.as_posix()}') for p, n in rows] if rows else print('No JSONL datasets found.')"

# Validate archived sample_pack_nov2026 offline (requires matching corpus.json & OCR cache)
[group('eval')]
[no-exit-message]
eval-pack-check *args:
    uv run python scripts/rag_evaluation.py {{args}} check

# Validate an evaluation JSONL testset and print statistics
[group('eval')]
[no-exit-message]
eval-validate dataset:
    uv run ragas-eval validate --dataset "{{dataset}}"

# Build a synthetic RAGAS testset from indexed Qdrant chunks (paid)
[group('eval')]
[no-exit-message]
eval-build output size="20" *args:
    uv run ragas-eval build-dataset --output "{{output}}" --testset-size {{size}} {{args}}

# Run RAGAS evaluation in fixture mode (paid judge)
[group('eval')]
[no-exit-message]
eval-fixture dataset fixture *args:
    uv run ragas-eval evaluate --dataset "{{dataset}}" --mode fixture --fixture "{{fixture}}" {{args}}

# Run live RAGAS evaluation against Qdrant (live + paid; supports --concurrency, --strategy, --top-k)
[group('eval')]
[no-exit-message]
eval-live dataset *args:
    uv run ragas-eval evaluate --dataset "{{dataset}}" --mode live {{args}}

# Resume an interrupted live evaluation from a .checkpoint.jsonl or partial .json report (live + paid)
[group('eval')]
[no-exit-message]
eval-resume dataset checkpoint *args:
    uv run ragas-eval evaluate --dataset "{{dataset}}" --mode live --resume "{{checkpoint}}" {{args}}

# Sweep retrieval strategies (similarity, rrf, reranker) and compare (live + paid)
[group('eval')]
[no-exit-message]
eval-sweep dataset *args:
    uv run ragas-eval sweep --dataset "{{dataset}}" {{args}}

# Compare existing evaluation report JSON files
[group('eval')]
[no-exit-message]
eval-compare +reports:
    uv run ragas-eval compare {{reports}}

# --- Maintenance ---

# Remove local tool caches and temporary test scratch directories
[group('maintenance')]
clean:
    @uv run python -c "import pathlib, shutil; targets = ('.pytest_cache', '.ruff_cache', '.mypy_cache', '.tmp_tests', '.tmp_eval_tests', '.tmp_pytest', '.tmp_probe'); removed = [t for t in targets if (p := pathlib.Path(t)).exists() and (shutil.rmtree(p, ignore_errors=True) or True)]; print('Removed: ' + ', '.join(removed) if removed else 'Nothing to clean.')"
