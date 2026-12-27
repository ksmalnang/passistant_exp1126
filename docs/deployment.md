# Deployment Guide

## Infrastructure Requirements

```mermaid
flowchart LR
    App[Python App<br/>FastAPI] --> Qdrant[(Qdrant<br/>Vector DB)]
    App --> Redis[(Redis<br/>Cache)]
    App --> LLM[OpenRouter<br/>LLM API]
    App --> Zhipu[Zhipu AI<br/>GLM-OCR]
    App --> Telegram[Telegram<br/>Bot API]
```

| Service | Purpose | Minimum Spec |
|---------|---------|--------------|
| Qdrant | Vector database | 1GB RAM, persistent storage |
| Redis | Search cache + context record cache | 512MB RAM |
| Python app | FastAPI server | 1 vCPU, 1GB RAM |
| LLM API | Response generation, query rewrite | OpenRouter / OpenAI account |
| Zhipu AI | GLM-4 OCR for PDF ingestion | API key |

## Docker Compose (Development)

```yaml
version: "3.8"
services:
  qdrant:
    image: qdrant/qdrant:latest
    ports:
      - "6333:6333"
      - "6334:6334"
    volumes:
      - qdrant_storage:/qdrant/storage

  redis:
    image: redis:7-alpine
    ports:
      - "6379:6379"

  app:
    build: .
    ports:
      - "8000:8000"
    env_file: .env
    depends_on:
      - qdrant
      - redis

volumes:
  qdrant_storage:
```

## Dockerfile

```dockerfile
FROM python:3.11-slim
WORKDIR /app

COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev

COPY src/ ./src/
COPY data/ ./data/

EXPOSE 8000
CMD ["uv", "run", "uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "8000"]
```

## Environment Configuration

### Required Variables

```bash
# LLM Provider
OPENAI_API_KEY=your_key
OPENAI_BASE_URL=https://openrouter.ai/api/v1
LLM_MODEL=deepseek/deepseek-v4-flash:exacto
# Optional: restrict the model to specific OpenRouter provider endpoints (e.g. baidu/fp8)
LLM_PROVIDER=
# Optional: restrict the query-rewrite model to its own OpenRouter provider endpoints
QUERY_REWRITE_PROVIDER=
LLM_REASONING_ENABLED=true
EMBEDDING_MODEL=qwen/qwen3-embedding-8b:nitro
VECTOR_SIZE=4096

# OCR
ZHIPU_API_KEY=your_zhipu_key

# Infrastructure
QDRANT_URL=http://qdrant:6333
REDIS_URL=redis://redis:6379/0

# Retrieval
RETRIEVAL_STRATEGY=reranker
# Maximum seed chunks; reranker mode also adds their previous and next chunks
RETRIEVAL_TOP_K=10
CHUNK_SIZE_TOKENS=1024
CHUNK_OVERLAP_TOKENS=128
CHUNK_ENCODING=cl100k_base
RERANKER_PROVIDER=openrouter
RERANKER_MODEL=cohere/rerank-v3.5
RERANKER_BASE_URL=https://openrouter.ai/api/v1
# RERANKER_API_KEY is optional when OPENAI_API_KEY is configured
RERANKER_FALLBACK_PROVIDER=jina
RERANKER_FALLBACK_MODEL=jina-reranker-v3
RERANKER_FALLBACK_BASE_URL=https://api.jina.ai/v1
JINA_API_KEY=your_jina_key

# API & Security
RATE_LIMIT_PER_MINUTE=20
CORS_ALLOWED_ORIGINS=["*"]

# Telegram (If webhook mode used)
TELEGRAM_WEBHOOK_SECRET_TOKEN=your_webhook_secret_here
```

### Production Recommendations

```bash
APP_ENV=production
DEBUG=false
LOG_LEVEL=INFO
LOG_FORMAT=json
LOG_FILE=/var/log/passistant/passistant.jsonl
REDIS_CACHE_TTL_SECONDS=600
```

`LOG_FORMAT=json` keeps stdout queryable, while `LOG_FILE` (default `data/logs/passistant.jsonl`,
10 MB x 5 backups; leave empty to disable) always writes clean single-line JSONL records with
top-level correlation/context fields (`request_id`, `session_id`, `event`, `duration_ms`) and a
typed `error` object (`type`, `message`, `stack`) with no duplicate `context` or `exception` keys.
Mount a volume for `LOG_FILE`, or configure the container log driver with a size cap, so records
survive a restart.

## Telegram Bot Deployment

### Webhook Mode (Production / Local Tunnel)

When `TELEGRAM_ENABLED=true`, `TELEGRAM_BOT_TOKEN`, `TELEGRAM_WEBHOOK_URL`, and
`TELEGRAM_WEBHOOK_SECRET_TOKEN` are set, the FastAPI server initializes the bot
client and registers the webhook with Telegram automatically at startup (using
`secret_token` and `allowed_updates=["message"]`). `TELEGRAM_WEBHOOK_SECRET_TOKEN`
must contain only `A-Z`, `a-z`, `0-9`, `_`, and `-` (1–256 characters), and
`TELEGRAM_WEBHOOK_URL` must include the `/telegram/webhook` path.

```bash
# Set environment variables
TELEGRAM_ENABLED=true
TELEGRAM_BOT_TOKEN=your_bot_token
TELEGRAM_WEBHOOK_URL=https://your-domain.com/telegram/webhook
TELEGRAM_WEBHOOK_SECRET_TOKEN=your_webhook_secret_here
```

To register or verify the webhook manually (for example when using `ngrok`):

```bash
# Register webhook manually (secret_token must match TELEGRAM_WEBHOOK_SECRET_TOKEN)
curl -X POST "https://api.telegram.org/bot${TELEGRAM_BOT_TOKEN}/setWebhook" \
  -H "Content-Type: application/json" \
  -d "{
    \"url\": \"${TELEGRAM_WEBHOOK_URL}\",
    \"secret_token\": \"${TELEGRAM_WEBHOOK_SECRET_TOKEN}\",
    \"allowed_updates\": [\"message\"]
  }"

# Inspect active webhook URL and last delivery error
curl "https://api.telegram.org/bot${TELEGRAM_BOT_TOKEN}/getWebhookInfo"
```

### Polling Mode (Development)

```bash
uv run python -m src.telegram_bot.polling
```

Running polling calls `deleteWebhook` on Telegram, so restart the API (or call
`setWebhook` again) when switching back to webhook mode.

## Neo4j synchronization

After `uv sync --all-extras`, configure `NEO4J_URI`, `NEO4J_USER`,
`NEO4J_PASSWORD`, and `NEO4J_DATABASE`, then restart the API. With
`GRAPH_SYNC_ENABLED=true` (default), document mutations update Neo4j immediately;
the API also reconciles Qdrant at startup and every
`GRAPH_SYNC_INTERVAL_SECONDS` (default 60). `GRAPH_RAG_ENABLED` controls retrieval
only. No LLM extraction is run by automatic sync.

The Neo4j database must be dedicated to `QDRANT_COLLECTION_NAME`, as graph-only
documents are removed during reconciliation. Writes across services/workers are
eventually consistent. See [GraphRAG synchronization](graphrag.md#automatic-synchronization)
for failure recovery and optional policy extraction.

## LangGraph Platform

```bash
langgraph login
langgraph deploy
```

Config in `langgraph.json` points to `src/agent.py:compiled_app`.

## Post-Deployment Checklist

1. **Verify health endpoint**: `GET /health` should return healthy status for Qdrant and Redis
2. **Ingest documents**: Upload academic PDFs via `POST /documents` (with `X-Admin-Key`)
3. **Verify ingestion**: `GET /documents` should list uploaded files with chunk counts
4. **Test queries**: Send test questions via `POST /chat`
5. **Monitor**: Check LangSmith traces for latency and errors

## Monitoring

- **LangSmith** - Full trace visibility for every LLM call, retrieval, and response (requires `LANGSMITH_API_KEY` in the process environment, not only in `.env`)
- **Health endpoint** - `/health` reports Qdrant and Redis connectivity
- **Structured logging** - Set `LOG_FORMAT=json` for one JSON object per record, carrying `event`, `request_id`/`session_id`, `duration_ms`, and `error.type`/`error.message`/`error.stack`. `rfc5424` mode adds syslog sequence IDs for request tracing.
- **Ingestion health** - Quality warnings reported per document (unrecognized headings, low chunk density)

## Scaling Considerations

- **Qdrant**: Supports horizontal scaling with sharding for large document collections
- **Redis**: Single instance sufficient for caching; use Redis Cluster for HA
- **App**: Stateless - scale horizontally behind a load balancer
- **LLM API**: Rate limits depend on provider tier; adjust `openrouter_min_interval_seconds` accordingly
