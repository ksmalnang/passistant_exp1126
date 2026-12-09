"""Common helpers for API routes."""

from typing import Any

from fastapi import HTTPException, Request, status

from src.config import get_settings
from src.utils.nodes.document_processing import DocumentProcessingNode, get_document_processor


def resolve_cors_origins(settings: Any | None = None) -> list[str]:
    """Return configured CORS origins, stripping wildcards in production."""
    cfg = settings if settings is not None else get_settings()
    origins = [origin.rstrip("/") for origin in cfg.CORS_ALLOWED_ORIGINS if origin]
    if cfg.is_production:
        return [origin for origin in origins if origin != "*"]
    return origins


def cors_middleware_options(settings: Any | None = None) -> dict[str, Any]:
    """Build CORSMiddleware options without pairing wildcard origins with credentials."""
    origins = resolve_cors_origins(settings)
    return {
        "allow_origins": origins,
        "allow_credentials": bool(origins) and "*" not in origins,
        "allow_methods": ["GET", "POST", "PATCH", "DELETE", "OPTIONS"],
        "allow_headers": [
            "Content-Type",
            "Authorization",
            "X-Admin-Key",
            "Last-Event-ID",
            "X-Request-ID",
        ],
        "expose_headers": ["X-Request-ID", "Location", "Retry-After"],
    }


def enforce_rate_limit(request: Request) -> None:
    """Reject a request when its client exceeds the configured rate limit."""
    client = request.client.host if request.client else "unknown"
    allowed, retry_after = request.app.state.rate_limiter.check(client)
    if not allowed:
        raise HTTPException(
            status.HTTP_429_TOO_MANY_REQUESTS,
            "Rate limit exceeded. Please try again later.",
            headers={"Retry-After": str(retry_after)},
        )


def create_document_processor() -> DocumentProcessingNode:
    """Return the process-wide document processor."""
    return get_document_processor()
