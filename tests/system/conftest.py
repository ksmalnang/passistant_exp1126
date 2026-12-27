"""Fixtures and live-service gating for the opt-in system suite.

System tests exercise the public API against real Qdrant, OCR, and LLM
providers. They stay skipped unless ``PASSISTANT_SYSTEM_TESTS=1`` is exported,
so default local and CI runs never spend model credits or touch real indexes.
"""

from __future__ import annotations

import contextlib
import os
from collections.abc import AsyncIterator, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from uuid import uuid4

import httpx
import pytest
import pytest_asyncio
from qdrant_client import QdrantClient

from src.config import get_settings
from src.utils.state import DocumentUpload, ProcessingStatus
from tests.factories import build_pdf_bytes

SYSTEM_TESTS_ENV_VAR = "PASSISTANT_SYSTEM_TESTS"
OPT_IN_VALUES = {"1", "true", "yes", "on"}
QDRANT_PROBE_TIMEOUT_SECONDS = 3
SYSTEM_REQUEST_TIMEOUT_SECONDS = 120.0


@dataclass(slots=True)
class SystemEnvironment:
    """Live services available to a system test."""

    qdrant: QdrantClient
    collection_name: str
    ocr_enabled: bool


@dataclass(slots=True)
class KnowledgeBase:
    """Seed and clean up documents in the test's live knowledge base."""

    known_document_ids: list[str] = field(default_factory=list)

    async def index_pdf(self, lines: list[str], filename: str) -> DocumentUpload:
        """Ingest a generated PDF through the real OCR and indexing pipeline."""
        from src.utils.nodes.document_processing import DocumentProcessingNode

        document = await DocumentProcessingNode().ingest_upload(build_pdf_bytes(lines), filename)
        if document.processing_status is not ProcessingStatus.COMPLETED:
            raise AssertionError(
                f"document ingestion failed for {filename}: {document.processing_error}"
            )
        report = document.ingestion_report or {}
        if not report.get("chunk_count"):
            raise AssertionError(f"document {filename} produced no indexed chunks: {report}")
        self.register(document.document_id)
        return document

    def register(self, document_id: str) -> None:
        """Remember a document whose chunks must be removed after the test."""
        self.known_document_ids.append(document_id)

    def cleanup(self) -> None:
        """Delete seeded chunks from the index."""
        from src.utils.tools import VectorStoreTools

        if not self.known_document_ids:
            return
        with contextlib.suppress(Exception):
            tools = VectorStoreTools()
            for document_id in self.known_document_ids:
                tools.delete_document_chunks(document_id)


def _reset_runtime_singletons() -> None:
    """Drop cached workflow, session, and LLM singletons between system tests.

    ``live_server_url`` runs FastAPI lifespan shutdown after each test, which
    closes process-wide clients (Qdrant, Redis, GLM-OCR, decision client).
    Resetting the compiled workflow guarantees the next test binds to fresh
    open clients and current settings.
    """
    import src.clients.llm as llm_clients
    import src.graphs.workflow as workflow_mod
    import src.utils.nodes.document_processing as doc_processing_mod
    from src.api.services import chat_service
    from src.api.sessions import session_manager

    workflow_mod._default_app = None
    doc_processing_mod._default_document_processor = None
    session_manager._sessions.clear()
    chat_service._active_runs.clear()
    llm_clients._llm_instance = None
    llm_clients._rewrite_llm_instance = None
    llm_clients._response_llm_instance = None


def _require_opt_in() -> None:
    """Skip the calling test unless system testing is explicitly enabled."""
    if os.getenv(SYSTEM_TESTS_ENV_VAR, "").strip().lower() not in OPT_IN_VALUES:
        pytest.skip(
            f"system tests are opt-in; export {SYSTEM_TESTS_ENV_VAR}=1 in an "
            "environment with live Qdrant and LLM credentials"
        )


@pytest.fixture(autouse=True)
def isolate_system_runtime(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[None]:
    """Keep each system test isolated from closed clients, local files, and side-effect services."""
    settings = get_settings()
    monkeypatch.setattr(settings, "TELEGRAM_ENABLED", False)
    monkeypatch.setattr(settings, "GRAPH_SYNC_ENABLED", False)
    monkeypatch.setattr(settings, "DATA_DIR", tmp_path)
    monkeypatch.setattr(settings, "OCR_CACHE_DIR", None)
    _reset_runtime_singletons()
    try:
        yield
    finally:
        _reset_runtime_singletons()


@pytest.fixture
def system_opt_in() -> None:
    """Skip unless system testing is enabled, without requiring live services."""
    _require_opt_in()


@pytest.fixture(scope="session")
def system_environment() -> SystemEnvironment:
    """Skip unless system testing is opted in and live services are reachable."""
    _require_opt_in()

    settings = get_settings()
    if not settings.OPENAI_API_KEY:
        pytest.skip("system tests need OPENAI_API_KEY for embeddings and the LLM")

    client = QdrantClient(
        url=settings.QDRANT_URL,
        api_key=settings.QDRANT_API_KEY,
        timeout=QDRANT_PROBE_TIMEOUT_SECONDS,
    )
    try:
        client.get_collections()
    except Exception as exc:
        pytest.skip(f"Qdrant is not reachable at {settings.QDRANT_URL}: {exc}")

    return SystemEnvironment(
        qdrant=client,
        collection_name=settings.QDRANT_COLLECTION_NAME,
        ocr_enabled=bool(settings.ZHIPU_API_KEY),
    )


@pytest.fixture
def isolated_collection(
    system_environment: SystemEnvironment,
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[str]:
    """Point one test at a dedicated Qdrant collection and delete it afterwards.

    Request this fixture before ``system_api_client`` so the live server
    lifespan warms up and queries the isolated collection.
    """
    collection_name = f"system_e2e_{uuid4().hex[:8]}"
    monkeypatch.setattr(get_settings(), "QDRANT_COLLECTION_NAME", collection_name)
    try:
        yield collection_name
    finally:
        with contextlib.suppress(Exception):
            system_environment.qdrant.delete_collection(collection_name)


@pytest.fixture
def require_ocr(system_environment: SystemEnvironment) -> None:
    """Skip document-ingestion tests when the OCR provider is not configured."""
    if not system_environment.ocr_enabled:
        pytest.skip("document ingestion needs ZHIPU_API_KEY for GLM-OCR")


@pytest.fixture
def knowledge_base(isolated_collection: str) -> Iterator[KnowledgeBase]:
    """Provide a seeding helper bound to the test's isolated collection."""
    del isolated_collection
    helper = KnowledgeBase()
    yield helper
    helper.cleanup()


@pytest_asyncio.fixture
async def system_api_client(live_server_url: str) -> AsyncIterator[httpx.AsyncClient]:
    """HTTP client bound to the live server with a generous system-test timeout."""
    async with httpx.AsyncClient(
        base_url=live_server_url,
        timeout=SYSTEM_REQUEST_TIMEOUT_SECONDS,
    ) as client:
        yield client
