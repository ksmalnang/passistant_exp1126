"""FastAPI REST API for PASsistant.

LangGraph-powered chatbot for academic services with OCR, RAG, and Qdrant.

Provides HTTP endpoints for:
- Chat interactions (WebSocket and REST)
- Document ingestion and retrieval support
- Health checks

Usage:
    uvicorn src.api:app --reload --port 8000
"""

import logging
import time
import tomllib
import uuid
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.openapi.utils import get_openapi

from src.__version__ import __version__
from src.api.helpers import cors_middleware_options
from src.api.routes.router import router
from src.api.routes.telegram import aclose_telegram_bot, initialize_telegram_webhook
from src.api.services import chat_service
from src.clients import aclose_all_clients
from src.config import (
    build_logging_config,
    configure_logging,
    get_settings,
    reset_log_context,
    set_log_context,
)
from src.guardrails.rate_limit import InMemoryRateLimiter
from src.services.graph_sync import graph_sync_lifespan
from src.services.reindex_jobs import aclose_job_runner
from src.utils.vector_store import VectorStoreTools

configure_logging()
logger = logging.getLogger(__name__)
settings = get_settings()


def _get_project_metadata() -> dict[str, str]:
    """Load project metadata directly from pyproject.toml."""
    pyproject_path = Path(__file__).resolve().parents[2] / "pyproject.toml"
    name = "PASsistant"
    description = "LangGraph-powered chatbot for academic services with OCR, RAG, and Qdrant"

    if pyproject_path.is_file():
        try:
            with open(pyproject_path, "rb") as f:
                data = tomllib.load(f).get("project", {})
                raw_name = data.get("name", name)
                name = "PASsistant" if raw_name.lower() == "passistant" else raw_name
                description = data.get("description", description)
        except Exception:
            logger.warning("Could not load pyproject.toml; using default metadata.")

    return {
        "title": f"{name} API",
        "description": description,
        "version": __version__,
    }


_meta = _get_project_metadata()


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """Application lifespan manager."""
    logger.info("Starting %s", app.title, extra={"event": "startup"})
    startup_token = set_log_context(phase="startup")
    try:
        try:
            VectorStoreTools().warm_up()
        except Exception:
            # Warm-up only moves model loading off the first query; serving continues.
            logger.error(
                "BM25 warm-up failed; hybrid retrieval will fail until it loads",
                exc_info=True,
                extra={"event": "warm_up_failed"},
            )
        try:
            await initialize_telegram_webhook()
        except Exception:
            logger.error(
                "Telegram webhook startup initialization failed",
                exc_info=True,
                extra={"event": "telegram_webhook_init_failed"},
            )
    finally:
        reset_log_context(startup_token)

    async with graph_sync_lifespan():
        yield

    shutdown_token = set_log_context(phase="shutdown")
    try:
        logger.info("Shutting down %s", app.title, extra={"event": "shutdown"})
        started = time.perf_counter()
        for name, closer in (
            ("chat_service.aclose", chat_service.aclose),
            ("aclose_job_runner", aclose_job_runner),
            ("aclose_telegram_bot", aclose_telegram_bot),
        ):
            step_started = time.perf_counter()
            try:
                await closer()
            except Exception as exc:
                logger.warning(
                    "Shutdown cleanup failed in %s: %s",
                    name,
                    exc,
                    exc_info=True,
                    extra={
                        "event": "shutdown_cleanup_failed",
                        "component": name,
                        "duration_ms": round((time.perf_counter() - step_started) * 1000),
                    },
                )
        await aclose_all_clients()
        logger.info(
            "Shutdown cleanup finished in %.0f ms",
            (time.perf_counter() - started) * 1000,
            extra={
                "event": "shutdown_cleanup_finished",
                "duration_ms": round((time.perf_counter() - started) * 1000),
            },
        )
    finally:
        reset_log_context(shutdown_token)


app = FastAPI(
    title=_meta["title"],
    description=_meta["description"],
    version=_meta["version"],
    openapi_version="3.0.3",
    lifespan=lifespan,
)

app.state.rate_limiter = InMemoryRateLimiter(limit=settings.RATE_LIMIT_PER_MINUTE)


@app.middleware("http")
async def log_context_middleware(request: Request, call_next):
    """Trace each request: correlation context plus one structured record per request."""
    request_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex[:8]
    token = set_log_context(request_id=request_id)
    started = time.perf_counter()
    try:
        response = await call_next(request)
    except Exception:
        logger.exception(
            "Request failed",
            extra={
                "event": "request_failed",
                "method": request.method,
                "path": request.url.path,
                "duration_ms": round((time.perf_counter() - started) * 1000),
            },
        )
        raise
    else:
        response.headers["X-Request-ID"] = request_id
        logger.info(
            "Request completed",
            extra={
                "event": "request",
                "method": request.method,
                "path": request.url.path,
                "status_code": response.status_code,
                "duration_ms": round((time.perf_counter() - started) * 1000),
            },
        )
        return response
    finally:
        reset_log_context(token)


app.add_middleware(CORSMiddleware, **cors_middleware_options(settings))
app.include_router(router)


def _patch_binary_upload_schemas(node):
    """Convert OpenAPI 3.1 contentMediaType upload schemas into Swagger-friendly binary schemas."""
    if isinstance(node, dict):
        if (
            node.get("type") == "string"
            and node.get("contentMediaType") == "application/octet-stream"
        ):
            node.pop("contentMediaType", None)
            node["format"] = "binary"
        for value in node.values():
            _patch_binary_upload_schemas(value)
    elif isinstance(node, list):
        for item in node:
            _patch_binary_upload_schemas(item)


def custom_openapi():
    """Build and patch the OpenAPI schema for Swagger file upload compatibility."""
    if app.openapi_schema:
        return app.openapi_schema

    schema = get_openapi(
        title=app.title,
        version=app.version,
        description=app.description,
        routes=app.routes,
    )
    schema["openapi"] = "3.0.3"
    _patch_binary_upload_schemas(schema)
    app.openapi_schema = schema
    return app.openapi_schema


app.openapi = custom_openapi


def main() -> None:
    """Run the FastAPI application with uvicorn."""
    import uvicorn

    uvicorn.run(
        "src.api:app",
        host="0.0.0.0",
        port=8000,
        reload=settings.DEBUG,
        log_config=build_logging_config(settings),
        log_level=settings.LOG_LEVEL.lower(),
    )


if __name__ == "__main__":
    main()
