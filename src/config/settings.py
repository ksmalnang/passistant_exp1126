"""
Application configuration management using Pydantic Settings.
Loads environment variables from .env file with validation.
"""

from functools import lru_cache
from pathlib import Path
from typing import Any, Literal, Optional, Self

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Centralized application configuration."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=True,
        extra="allow",
    )

    # --- LLM Configuration ---
    OPENAI_API_KEY: Optional[str] = Field(
        default=None, description="OpenAI API key for LLM operations"
    )
    OPENAI_BASE_URL: str = Field(default="https://openrouter.ai/api/v1")
    LLM_MODEL: str = Field(
        default="deepseek/deepseek-v4-flash:exacto", description="Primary LLM model"
    )
    LLM_PROVIDER: str = Field(
        default="",
        description=(
            "Comma-separated OpenRouter provider endpoints to allow for the primary LLM, "
            "including quantization variants (e.g. baidu/fp8). "
            "Empty uses OpenRouter's default routing."
        ),
    )
    LLM_REASONING_ENABLED: bool = Field(
        default=True,
        description="Send provider reasoning controls with LLM requests when supported",
    )
    LLM_REASONING_EFFORT: Literal["xhigh", "high", "medium", "low", "minimal", "none"] = Field(
        default="medium", description="Reasoning effort for supported LLM providers"
    )
    LLM_REASONING_MAX_TOKENS: Optional[int] = Field(
        default=2000,
        description="Maximum reasoning tokens for supported LLM providers",
    )
    LLM_REASONING_EXCLUDE: bool = Field(
        default=True,
        description="Use reasoning internally without returning reasoning text when supported",
    )
    QUERY_REWRITE_MODEL: str = Field(
        default="",
        description="Fast model for query rewriting (falls back to LLM_MODEL when empty)",
    )
    QUERY_REWRITE_PROVIDER: str = Field(
        default="",
        description=(
            "Comma-separated OpenRouter provider endpoints to allow for the rewrite model, "
            "including quantization variants (e.g. deepinfra/fp8). "
            "Empty uses OpenRouter's default routing."
        ),
    )
    EMBEDDING_MODEL: str = Field(
        default="qwen/qwen3-embedding-8b:nitro",
        description="Embedding model for vector search",
    )
    EMBEDDING_PROVIDER: str = Field(
        default="deepinfra",
        description=(
            "Comma-separated OpenRouter provider endpoints to allow for embeddings, "
            "including quantization variants. Empty uses OpenRouter's default routing."
        ),
    )

    # --- Decision Model (Jev / TypeSafe) Configuration ---
    DECISION_MODEL: str = Field(
        default="typesafe/jev-1.13",
        description="OpenRouter Decision model (typesafe/jev-1.13 or ~typesafe/jev-latest)",
    )
    DECISION_BASE_URL: str = Field(
        default="https://openrouter.ai/api/alpha/decisions",
        description="Decisions API endpoint for Jev requests",
    )
    DECISION_API_KEY: str | None = Field(
        default=None,
        description="API key for Decisions API (defaults to OPENAI_API_KEY if unset)",
    )
    DECISION_TIMEOUT_SECONDS: float = Field(
        default=30.0,
        description="Timeout for decision model HTTP requests",
    )

    # --- Jev Intent Classification ---
    JEV_INTENT_ENABLED: bool = Field(
        default=True,
        description="Use Jev as the primary intent classifier instead of LLM",
    )
    JEV_INTENT_CONFIDENCE_THRESHOLD: float = Field(
        default=0.65,
        ge=0.0,
        le=1.0,
        description="Minimum Jev confidence to accept an intent classification without LLM fallback",
    )

    # --- Guardrails Configuration ---
    JEV_GUARDRAILS_ENABLED: bool = Field(
        default=True,
        description="Use Jev for input safety classification and gated output leak detection",
    )
    JEV_GUARDRAIL_THRESHOLD: float = Field(
        default=0.7,
        ge=0.0,
        le=1.0,
        description="Minimum Jev probability to trigger an input or output guardrail block",
    )
    GUARDRAIL_FAIL_CLOSED: bool = Field(
        default=False,
        description="Reject requests when Jev input guardrail fails instead of falling back to deterministic rules",
    )
    GUARDRAIL_ALLOWED_EMAIL_DOMAINS: list[str] = Field(
        default_factory=lambda: ["unpas.ac.id"],
        description="Institutional email domains preserved by OutputGuard (exact domain match only)",
    )

    # --- RAGAS Evaluation ---
    RAGAS_LLM_MODEL: str = Field(
        default="",
        description="LLM model for RAGAS evaluator judge (falls back to LLM_MODEL if empty)",
    )
    RAGAS_LLM_PROVIDER: str = Field(
        default="",
        description=(
            "OpenRouter provider endpoints for the RAGAS LLM and testset generator; "
            "empty inherits LLM_PROVIDER"
        ),
    )
    RAGAS_LLM_REASONING_ENABLED: Optional[bool] = Field(
        default=None,
        description="Override provider reasoning controls for RAGAS evaluator LLM only",
    )
    RAGAS_LLM_REASONING_EFFORT: Optional[
        Literal["xhigh", "high", "medium", "low", "minimal", "none"]
    ] = Field(
        default=None,
        description="Override reasoning effort for RAGAS evaluator LLM only",
    )
    RAGAS_LLM_REASONING_MAX_TOKENS: Optional[int] = Field(
        default=None,
        description="Override maximum reasoning tokens for RAGAS evaluator LLM only",
    )
    RAGAS_LLM_REASONING_EXCLUDE: Optional[bool] = Field(
        default=None,
        description="Override reasoning exclusion for RAGAS evaluator LLM only",
    )
    RAGAS_EMBEDDING_MODEL: str = Field(
        default="",
        description="Embedding model for RAGAS semantic similarity metrics (falls back to EMBEDDING_MODEL if empty)",
    )
    RAGAS_EMBEDDING_PROVIDER: str = Field(
        default="",
        description=(
            "OpenRouter provider endpoints for RAGAS embeddings; empty inherits EMBEDDING_PROVIDER"
        ),
    )
    CITATION_LLM_MODEL: str = Field(
        default="",
        description=(
            "Optional LLM model override for citation entailment judge "
            "(falls back to RAGAS_LLM_MODEL, then LLM_MODEL)"
        ),
    )

    # --- GLM-4 OCR Configuration (Zhipu AI) ---
    ZHIPU_API_KEY: Optional[str] = Field(default=None, description="Zhipu AI API key for GLM-4 OCR")
    ZHIPU_BASE_URL: str = Field(default="https://open.bigmodel.cn/api/paas/v4")
    GLM_OCR_MODEL: str = Field(default="glm-ocr", description="GLM vision model for OCR")
    GLM_LAYOUT_MODEL: str = Field(default="glm-ocr", description="GLM model for layout parsing")

    # --- OCR Cache / Reindexing ---
    OCR_CACHE_ENABLED: bool = Field(
        default=True,
        description="Persist raw per-page OCR output so documents can be re-indexed without OCR",
    )
    OCR_CACHE_DIR: Optional[Path] = Field(
        default=None,
        description="Directory for OCR cache entries; defaults to processed_data_dir/ocr_cache",
    )
    REINDEX_JOB_TTL_SECONDS: int = Field(
        default=86_400,
        description="TTL for asynchronous reindex job records stored in Redis",
    )
    ADMIN_API_KEY: Optional[str] = Field(
        default=None,
        description="Shared admin key required by the reindex endpoints (X-Admin-Key header)",
    )

    # --- Qdrant Vector Database ---
    QDRANT_URL: str = Field(default="http://localhost:6333")
    QDRANT_API_KEY: Optional[str] = Field(default=None)
    QDRANT_COLLECTION_NAME: Optional[str] = Field(default=None)
    VECTOR_SIZE: int = Field(default=4096, description="Embedding vector dimension")
    RETRIEVAL_STRATEGY: Literal["similarity", "rrf", "reranker"] = Field(
        default="similarity",
        description="Retrieval ranking strategy: similarity, rrf, or reranker",
    )
    RETRIEVAL_TOP_K: int = Field(
        default=5,
        ge=1,
        description=(
            "Maximum seed chunks; rrf and reranker modes also expose their ±1 document neighbors"
        ),
    )
    RETRIEVAL_MAX_QUERY_VARIANTS: int = Field(
        default=3,
        ge=1,
        le=3,
        description="Maximum query variants searched per retrieval turn",
    )
    RETRIEVAL_CANDIDATE_MULTIPLIER: int = Field(
        default=4,
        ge=1,
        description="Maximum merged Qdrant candidates per final seed in joint reranker mode",
    )
    RETRIEVAL_CONTEXT_TOKEN_BUDGET: int = Field(
        default=8192,
        ge=1,
        description="Maximum chunk-text tokens for rrf/reranker seeds and their document neighbors",
    )
    RERANKER_PROVIDER: Literal["openrouter", "jina", "custom", "local"] = Field(
        default="openrouter",
        description="Primary reranker provider: openrouter, jina, custom, or local",
    )
    RERANKER_MODEL: Optional[str] = Field(
        default="cohere/rerank-v3.5",
        description="Reranker model used when RETRIEVAL_STRATEGY=reranker",
    )
    RERANKER_BASE_URL: Optional[str] = Field(
        default=None,
        description="Remote reranker base URL. If unset, OpenRouter base URL is used.",
    )
    RERANKER_API_KEY: Optional[str] = Field(
        default=None,
        description="API key for the remote reranker endpoint. If unset, OPENAI_API_KEY is used for OpenRouter.",
    )
    OPENROUTER_API_KEY: Optional[str] = Field(
        default=None,
        description="Explicit OpenRouter API key (defaults to OPENAI_API_KEY if unset)",
    )
    RERANKER_CANDIDATE_MULTIPLIER: int = Field(
        default=6,
        description="How many first-stage candidates to fetch per requested result before reranking",
    )
    RERANKER_FALLBACK_PROVIDER: Literal["jina", "local", "none"] = Field(
        default="jina",
        description="Fallback reranker provider if primary reranker fails: jina, local, or none",
    )
    RERANKER_FALLBACK_MODEL: str = Field(
        default="jina-reranker-v3",
        description="Fallback reranker model when RERANKER_FALLBACK_PROVIDER=jina",
    )
    RERANKER_FALLBACK_BASE_URL: str = Field(
        default="https://api.jina.ai/v1",
        description="Fallback reranker base URL",
    )
    RERANKER_FALLBACK_API_KEY: Optional[str] = Field(
        default=None,
        description="API key for the fallback reranker endpoint (or use JINA_API_KEY)",
    )
    JINA_API_KEY: Optional[str] = Field(
        default=None,
        description="Jina AI API key for fallback reranking",
    )
    FASTEMBED_CACHE_DIR: Optional[Path] = Field(
        default=None,
        description=(
            "Optional directory for FastEmbed model cache (e.g. fastembed_cache); "
            "defaults to FASTEMBED_CACHE_PATH or system temp"
        ),
    )

    # --- Chunking Configuration ---
    CHUNK_SIZE_TOKENS: int = Field(
        default=1024,
        ge=1,
        description="Maximum tokens per indexed chunk, measured by CHUNK_ENCODING",
    )
    CHUNK_OVERLAP_TOKENS: int = Field(
        default=128,
        ge=0,
        description="Target token overlap between consecutive chunks",
    )
    CHUNK_ENCODING: str = Field(
        default="cl100k_base",
        description="Tiktoken encoding used to measure indexed chunks",
    )
    CHUNK_SEPARATORS: list[str] = Field(
        default_factory=lambda: ["\n\n", "\n", ". ", " ", ""],
        description="Ordered separators for recursive token chunking",
    )

    # --- GraphRAG (Neo4j) Configuration ---
    NEO4J_URI: str = Field(default="bolt://localhost:7687")
    NEO4J_USER: str = Field(default="neo4j")
    NEO4J_PASSWORD: Optional[str] = Field(default=None)
    NEO4J_DATABASE: str = Field(default="neo4j")
    GRAPH_SYNC_ENABLED: bool = Field(
        default=True,
        description="Sync the Qdrant knowledge base to Neo4j when credentials are configured",
    )
    GRAPH_SYNC_INTERVAL_SECONDS: float = Field(
        default=60.0,
        gt=0,
        description="Interval between automatic Qdrant-to-Neo4j reconciliation passes",
    )
    GRAPH_RAG_ENABLED: bool = Field(
        default=False,
        description="Enable Qdrant-seeded Neo4j graph expansion during retrieval",
    )
    GRAPH_RAG_ROUTING: Literal["always", "multi_hop"] = Field(
        default="always",
        description="Run graph expansion for every query or only relationship-heavy queries",
    )
    GRAPH_RAG_MAX_HOPS: int = Field(default=1, ge=1, le=2)
    GRAPH_RAG_MAX_ENTITIES: int = Field(default=25, ge=1)
    GRAPH_RAG_MAX_EXTRA_CHUNKS: int = Field(default=4, ge=0)
    GRAPH_RAG_SEED_CHUNKS: int = Field(
        default=3,
        ge=1,
        description="Top first-stage Qdrant candidates used to seed graph traversal",
    )
    GRAPH_RAG_MAX_ENTITY_FREQUENCY: int = Field(
        default=40,
        description="Skip entities mentioned by more chunks than this during expansion",
    )
    GRAPH_RAG_TIMEOUT_SECONDS: float = Field(default=3.0, gt=0)
    GRAPH_RAG_ALLOWED_RELATIONSHIPS: list[str] = Field(
        default_factory=lambda: [
            "OFFERED_IN",
            "PART_OF",
            "REQUIRES",
            "HAS_DEADLINE",
            "APPLIES_TO",
            "EVALUATED_BY",
            "PREREQUISITE_OF",
            "REQUIRED_FOR",
            "CONDITION_OF",
            "GOVERNS",
        ],
    )

    # --- Redis Cache ---
    REDIS_URL: Optional[str] = Field(default=None)
    REDIS_KEY_PREFIX: str = Field(default="student-records-chatbot")
    REDIS_CACHE_TTL_SECONDS: int = Field(default=300)

    # --- LangSmith Configuration ---
    LANGSMITH_TRACING: bool = Field(default=True)
    LANGSMITH_ENDPOINT: str = Field(default="https://api.smith.langchain.com")
    LANGSMITH_API_KEY: Optional[str] = Field(
        default=None, description="LangSmith API key for tracing"
    )
    LANGSMITH_PROJECT: str = Field(default="student-records-chatbot")

    # --- Application Configuration ---
    APP_ENV: str = Field(default="development")
    DEBUG: bool = Field(default=False)
    LOG_LEVEL: str = Field(default="INFO")
    LOG_FORMAT: Literal["console", "json", "rfc5424"] = Field(
        default="console",
        description="Log output format: console (human-friendly), json (structured/APM), or rfc5424 (syslog)",
    )
    LOG_FILE: Optional[str] = Field(
        default="data/logs/passistant.jsonl",
        description="Path for rotating JSONL log output (10 MB x 5 backups). Leave empty to disable.",
    )
    LOG_APP_NAME: str = Field(default="PASsistant")
    LOG_SYSLOG_FACILITY: int = Field(
        default=16,
        description="RFC 5424 facility code. Defaults to local0.",
    )
    DATA_DIR: Path = Field(default=Path("data"))
    CORS_ALLOWED_ORIGINS: list[str] = Field(default_factory=lambda: ["*"])
    RATE_LIMIT_PER_MINUTE: int = Field(default=20)
    SESSION_MAX_ACTIVE: int = Field(default=100)
    UPLOAD_MAX_FILES: int = Field(
        default=10,
        ge=1,
        description="Maximum number of files accepted in a single /upload request",
    )

    # --- Telegram Bot ---
    TELEGRAM_BOT_TOKEN: Optional[str] = Field(default=None)
    TELEGRAM_WEBHOOK_URL: Optional[str] = Field(default=None)
    TELEGRAM_WEBHOOK_SECRET_TOKEN: Optional[str] = Field(default=None)
    TELEGRAM_ENABLED: bool = Field(default=False)

    @field_validator("FASTEMBED_CACHE_DIR", mode="before")
    @classmethod
    def _normalize_optional_fastembed_cache_dir(cls, value: Any) -> Any:
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @model_validator(mode="after")
    def validate_chunk_overlap(self) -> Self:
        if self.CHUNK_OVERLAP_TOKENS >= self.CHUNK_SIZE_TOKENS:
            raise ValueError("CHUNK_OVERLAP_TOKENS must be smaller than CHUNK_SIZE_TOKENS")
        return self

    @property
    def is_production(self) -> bool:
        """Check if running in production environment."""
        return self.APP_ENV.lower() == "production"

    @property
    def raw_data_dir(self) -> Path:
        """Path to raw data directory."""
        return self.DATA_DIR / "raw"

    @property
    def processed_data_dir(self) -> Path:
        """Path to processed data directory."""
        return self.DATA_DIR / "processed"

    @property
    def ocr_cache_dir(self) -> Path:
        """Path to the OCR cache directory, derived from DATA_DIR when unset."""
        if self.OCR_CACHE_DIR:
            return self.OCR_CACHE_DIR
        return self.processed_data_dir / "ocr_cache"


@lru_cache
def get_settings() -> Settings:
    """
    Cached settings singleton.

    Returns:
        Settings: Application configuration instance
    """
    return Settings()
