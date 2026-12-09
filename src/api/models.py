"""Pydantic models for the API layer."""

import uuid
from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from src.utils.state import Citation


class ChatInput(BaseModel):
    """Text-only chat turn parsed from JSON."""

    message: str = Field(min_length=1)
    thread_id: str | None = None

    model_config = ConfigDict(extra="forbid")


class ChatStreamInput(BaseModel):
    """Chat stream request body; message may be omitted when resuming a run."""

    message: str | None = None
    thread_id: str | None = None

    model_config = ConfigDict(extra="forbid")


class ChatResponse(BaseModel):
    """Chat response payload."""

    id: str = Field(
        default_factory=lambda: str(uuid.uuid4()),
        description="Unique message identifier",
    )
    response: str = Field(description="Agent response text")
    thread_id: str = Field(description="Thread identifier")
    intent: str | None = Field(default=None, description="Classified intent")
    documents_processed: int = Field(
        default=0,
        description="Retained for compatibility; text-only chat always returns zero",
    )
    citations: list[Citation] = Field(
        default_factory=list,
        description="Document sources used for the answer",
    )


ChatStreamEventType = Literal[
    "run.started",
    "run.status",
    "message.delta",
    "run.completed",
    "run.failed",
    "run.cancelled",
]


ChatRunStatus = Literal["running", "completed", "failed", "cancelled"]


class ChatCancelResponse(BaseModel):
    """Terminal state of the chat run targeted by a Stop request."""

    thread_id: str
    run_id: str
    status: Literal["completed", "failed", "cancelled"]


class ChatStreamEvent(BaseModel):
    """Transport-neutral chat streaming event."""

    event_id: str = Field(description="Opaque event identifier")
    event_type: ChatStreamEventType = Field(description="Event type")
    thread_id: str = Field(description="Thread identifier")
    run_id: str = Field(description="Run identifier for this chat turn")
    timestamp: datetime = Field(description="Event creation timestamp")
    sequence: int = Field(description="Monotonic event sequence within a run")
    data: dict[str, Any] = Field(default_factory=dict, description="Event payload")


class ErrorResponse(BaseModel):
    """Standard error response payload."""

    detail: str = Field(description="Human-readable error detail")


class DependencyHealthResponse(BaseModel):
    """Health status for an external dependency."""

    status: str = Field(description="Dependency state such as healthy, unhealthy, or disabled")
    detail: str | None = Field(
        default=None,
        description="Additional dependency status detail",
    )


class DocumentListItem(BaseModel):
    """Summary of an ingested document in the knowledge base."""

    document_id: str
    filename: str
    chunks: int
    doc_title: str | None = None


class DocumentDeleteResponse(BaseModel):
    """Response for document deletion."""

    success: bool = Field(default=True, description="Whether deletion completed")
    document_id: str = Field(description="Deleted document identifier")
    filename: str = Field(description="Deleted document filename")


class DocumentIngestionResponse(BaseModel):
    """Knowledge-base ingestion response."""

    success: bool = Field(default=True, description="Whether ingestion completed")
    document_id: str = Field(description="Unique document identifier")
    filename: str = Field(description="Original filename")
    document_type: str = Field(description="Detected document type")
    status: str = Field(description="Processing status")
    document_title: str | None = Field(
        default=None,
        description="Extracted or inferred document title",
    )
    parsed_pages: int | None = Field(
        default=None,
        description="Number of OCR pages parsed successfully",
    )
    failed_pages: list[int] = Field(
        default_factory=list,
        description="Zero-based OCR page indexes that failed",
    )
    ocr_warnings: list[str] = Field(
        default_factory=list,
        description="Non-fatal OCR warnings",
    )
    quality_warning: str | None = Field(
        default=None,
        description="Ingestion quality warning, if any",
    )
    error: str | None = Field(default=None, description="Processing error, if any")


class HealthResponse(BaseModel):
    """Health check response."""

    status: str = Field(description="Service status")
    version: str = Field(description="Application version")
    environment: str = Field(description="Current environment")
    redis: DependencyHealthResponse = Field(description="Redis connectivity status")
    qdrant: DependencyHealthResponse = Field(description="Qdrant connectivity status")


class ReindexDocumentResult(BaseModel):
    """Per-document outcome of a reindex request or bulk job."""

    document_id: str
    filename: str
    status: str = Field(description="reindexed | skipped_no_cache | failed")
    chunks: int = 0
    error: str | None = None


class DocumentReindexResponse(BaseModel):
    """Response for a synchronous single-document reindex."""

    document_id: str
    filename: str
    status: str
    chunks: int


class ReindexJobCreateRequest(BaseModel):
    """Request body for a bulk reindex job."""

    rebuild_text: bool = Field(
        default=False,
        description="Re-derive page text from cached layout blocks before indexing",
    )
    document_ids: list[str] | None = Field(
        default=None,
        description="Documents to reindex; null means every document with an OCR cache",
    )


class ReindexJobCreateResponse(BaseModel):
    """Accepted bulk reindex job."""

    job_id: str
    status: str
    total: int


class ReindexJobStatusResponse(BaseModel):
    """Current state of a bulk reindex job."""

    job_id: str
    status: str
    rebuild_text: bool
    total: int
    processed: int
    succeeded: int
    skipped_no_cache: int
    failed: int
    current_document: str | None = None
    started_at: str | None = None
    finished_at: str | None = None
    error: str | None = None
    results: list[ReindexDocumentResult] = Field(default_factory=list)


class ChunkResponse(BaseModel):
    """Single indexed chunk belonging to a document."""

    chunk_id: str
    document_id: str
    filename: str
    doc_title: str | None = None
    document_type: str | None = None
    text: str
    chunk_index: int | None = None
    pages: list[int] = Field(default_factory=list)
    source_locations: list[dict[str, Any]] = Field(default_factory=list)
    breadcrumb: str | None = None
    token_count: int | None = None
    start_char: int | None = None
    end_char: int | None = None


class DocumentChunkListResponse(BaseModel):
    """Paginated list of chunks for one indexed document."""

    document_id: str
    filename: str
    doc_title: str | None = None
    document_type: str | None = None
    total: int
    limit: int
    offset: int
    chunks: list[ChunkResponse] = Field(default_factory=list)


class ChunkCreateRequest(BaseModel):
    """Request body to create a new chunk for an existing indexed document."""

    text: str = Field(min_length=1, description="Chunk text content")
    pages: list[int] | None = Field(
        default=None,
        description="One-based page numbers (defaults to [1])",
    )
    breadcrumb: str | None = Field(
        default=None,
        description="Optional section heading breadcrumb",
    )
    chunk_index: int | None = Field(
        default=None,
        ge=0,
        description="Optional non-negative position index; appends after max index if omitted",
    )

    model_config = ConfigDict(extra="forbid")

    @field_validator("text")
    @classmethod
    def _validate_text(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("Chunk text must not be empty.")
        return stripped

    @field_validator("pages")
    @classmethod
    def _validate_pages(cls, value: list[int] | None) -> list[int] | None:
        if value is None:
            return None
        if not value:
            raise ValueError("pages must contain at least one page number.")
        if any(page < 1 for page in value):
            raise ValueError("All page numbers must be >= 1.")
        return sorted(set(value))

    @field_validator("breadcrumb")
    @classmethod
    def _validate_breadcrumb(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return value.strip() or None


class ChunkUpdateRequest(BaseModel):
    """Partial update payload (PATCH) for an existing chunk."""

    text: str | None = Field(default=None, description="Updated chunk text")
    pages: list[int] | None = Field(default=None, description="Updated 1-based page numbers")
    breadcrumb: str | None = Field(
        default=None,
        description="Updated breadcrumb; pass null or empty string to clear",
    )
    chunk_index: int | None = Field(
        default=None,
        ge=0,
        description="Updated non-negative chunk index",
    )

    model_config = ConfigDict(extra="forbid")

    @model_validator(mode="after")
    def _validate_patch_fields(self) -> "ChunkUpdateRequest":
        if not self.model_fields_set:
            raise ValueError("At least one field must be provided for update.")
        if "text" in self.model_fields_set:
            if self.text is None or not self.text.strip():
                raise ValueError("Chunk text must not be empty.")
            self.text = self.text.strip()
        if "pages" in self.model_fields_set:
            if not self.pages:
                raise ValueError("pages must contain at least one page number.")
            if any(page < 1 for page in self.pages):
                raise ValueError("All page numbers must be >= 1.")
            self.pages = sorted(set(self.pages))
        if "chunk_index" in self.model_fields_set and self.chunk_index is None:
            raise ValueError("chunk_index cannot be null.")
        if "breadcrumb" in self.model_fields_set and self.breadcrumb is not None:
            self.breadcrumb = self.breadcrumb.strip() or None
        return self


class ChunkDeleteResponse(BaseModel):
    """Response for deleting a single chunk."""

    success: bool = Field(default=True, description="Whether deletion completed")
    document_id: str = Field(description="Parent document identifier")
    chunk_id: str = Field(description="Deleted chunk identifier")
    remaining_chunks: int = Field(description="Remaining indexed chunks for the document")
