"""Narrow interface contracts used across the application."""

from __future__ import annotations

from collections.abc import AsyncIterator, Callable, Collection, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any, Literal, Protocol, runtime_checkable

from src.utils.state import AgentState, DocumentType, DocumentUpload, OCRResult


@runtime_checkable
class InvokableLLM(Protocol):
    """Minimal interface required from an LLM client."""

    def invoke(self, messages: Sequence[Any], /, **kwargs: Any) -> Any:
        """Run the LLM with the provided messages."""
        ...

    async def ainvoke(self, messages: Sequence[Any], /, **kwargs: Any) -> Any:
        """Run the LLM asynchronously with the provided messages."""
        ...


LLMProvider = Callable[[], InvokableLLM | None]
RetrievalStrategy = Literal["similarity", "rrf", "reranker"]


@runtime_checkable
class DocumentUploadPreparer(Protocol):
    """Prepare uploaded files for downstream processing."""

    def save_upload(self, file_bytes: bytes, original_filename: str) -> DocumentUpload:
        """Persist upload bytes and return document metadata."""
        ...


@runtime_checkable
class DocumentTextExtractor(Protocol):
    """Extract text content from a stored document."""

    async def extract_text(
        self,
        file_path: str,
        document_type: DocumentType = DocumentType.OTHER,
    ) -> OCRResult:
        """Return extracted text and a text quality score (0.0–1.0)."""
        ...


@runtime_checkable
class DocumentRetriever(Protocol):
    """Retrieve relevant document context for a query."""

    retrieval_strategy: RetrievalStrategy
    reranker_model: str | None
    reranker_candidate_multiplier: int

    async def search_similar(
        self,
        query: str,
        document_type: DocumentType | None = None,
        top_k: int = 5,
        score_threshold: float = 0.2,
    ) -> list[dict[str, Any]]:
        """Run retrieval using the configured similarity, RRF, or reranker strategy.

        `top_k` is the maximum number of retrieval results to return.
        `score_threshold` applies directly only to pure similarity retrieval.
        """
        ...

    async def search_many(
        self,
        queries: list[str],
        document_type: DocumentType | None = None,
        top_k: int = 5,
        score_threshold: float = 0.2,
        *,
        rerank: bool = True,
    ) -> list[list[dict[str, Any]]]:
        """Run one retrieval per query variant, sharing a single embedding batch."""
        ...

    async def rank_candidates(
        self, query: str, results: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        """Rank the merged candidate pool against one canonical query."""
        ...

    async def fetch_chunks(self, chunk_ids: list[str]) -> list[dict[str, Any]]:
        """Hydrate current chunk text and source metadata from Qdrant by stable ID."""
        ...

    async def expand_neighbors(self, results: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Append deduplicated ±1 document chunks after final seed selection."""
        ...

    async def retain_current_chunks(self, chunks: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Keep evidence whose source text and pages remain in the current index."""
        ...


@runtime_checkable
class DocumentIndexer(Protocol):
    """Index a processed document into the retrieval vector store."""

    async def index_document(
        self,
        document: DocumentUpload,
        *,
        replace_existing: bool = False,
    ) -> Any:
        """Split, embed, and upsert document chunks."""
        ...


@runtime_checkable
class DocumentProcessor(Protocol):
    """Public document-processor behavior used by the API layer."""

    def prepare_upload(self, file_bytes: bytes, filename: str) -> DocumentUpload:
        """Prepare a document for later processing."""
        ...

    async def ingest_upload(self, file_bytes: bytes, filename: str) -> DocumentUpload:
        """Prepare and fully ingest a document."""
        ...


@dataclass(slots=True)
class AgentStreamUpdate:
    """Structured stream update exposed by chat agents."""

    kind: Literal["status", "final", "token"]
    state: AgentState | None = None
    node: str | None = None
    text: str = ""
    payload: dict[str, Any] = field(default_factory=dict)
    timestamp: datetime = field(default_factory=lambda: datetime.now(UTC))


@runtime_checkable
class ChatAgent(Protocol):
    """Minimal chat agent behavior required by route handlers."""

    @property
    def session_id(self) -> str:
        """Stable session identifier."""
        ...

    @property
    def thread_id(self) -> str:
        """Stable thread identifier exposed to API consumers."""
        ...

    async def chat(
        self,
        message: str,
    ) -> str:
        """Return a chat response."""
        ...

    async def chat_with_state(
        self,
        message: str,
    ) -> AgentState:
        """Return the final workflow state for a chat turn."""
        ...

    def stream_chat(
        self,
        message: str,
    ) -> AsyncIterator[AgentStreamUpdate]:
        """Yield structured streaming chat updates."""
        ...


@runtime_checkable
class SessionManager(Protocol):
    """Resolve stateful chat agents for API requests."""

    def get_or_create(
        self, thread_id: str | None = None, *, protected: Collection[str] = ()
    ) -> tuple[ChatAgent, str]:
        """Return an existing agent or create a new one."""
        ...

    def get(self, thread_id: str) -> ChatAgent | None:
        """Return an existing agent without creating one, or None."""
        ...

    def contains(self, thread_id: str) -> bool:
        """Whether a session is currently registered."""
        ...

    def prune(self, protected: Collection[str] = ()) -> None:
        """Evict idle sessions over capacity."""
        ...


@runtime_checkable
class StateNode(Protocol):
    """Minimal workflow node interface."""

    def run(self, state: AgentState) -> Any:
        """Execute node logic for the provided state."""
        ...
