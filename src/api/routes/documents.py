"""Document upload, listing, deletion, and reindex endpoints."""

import logging
import secrets
from pathlib import Path
from typing import Annotated, Any

from fastapi import (
    APIRouter,
    Depends,
    File,
    Header,
    HTTPException,
    Query,
    Response,
    UploadFile,
    status,
)

from src.api.helpers import enforce_rate_limit
from src.api.models import (
    DocumentDeleteResponse,
    DocumentIngestionResponse,
    DocumentListItem,
    DocumentReindexResponse,
    ErrorResponse,
    ReindexDocumentResult,
    ReindexJobCreateRequest,
    ReindexJobCreateResponse,
    ReindexJobStatusResponse,
)
from src.api.services import handle_knowledge_base_ingestion
from src.config import get_settings
from src.services.document_deletion import get_document_deletion_service
from src.services.document_locks import DocumentLockedError
from src.services.reindex import FAILED, NoOCRCacheError, get_reindex_service
from src.services.reindex_jobs import JobAlreadyRunningError, get_job_runner
from src.utils.tools import VectorStoreTools
from src.utils.tools.document import sanitize_filename
from src.utils.tools.ocr import PDF_MIME_TYPE, SUPPORTED_MIME_TYPES, GLMOCRTool

logger = logging.getLogger(__name__)
router = APIRouter(tags=["Documents"])

PDF_MIME_ALIASES = {"application/x-pdf", "application/acrobat"}
UPLOAD_CHUNK_SIZE = 64 * 1024
EXTENSION_MIME_TYPES = {
    ".pdf": PDF_MIME_TYPE,
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".gif": "image/gif",
    ".webp": "image/webp",
}
REINDEX_FAILURE_MESSAGE = "Reindex failed."
REINDEX_JOB_FAILURE_MESSAGE = "Reindex job failed."

ADMIN_ERROR_RESPONSES: dict[int | str, dict[str, Any]] = {
    403: {"model": ErrorResponse, "description": "Missing or invalid admin key."},
    429: {"model": ErrorResponse, "description": "Rate limit exceeded."},
}

UPLOAD_ERROR_RESPONSES: dict[int | str, dict[str, Any]] = {
    400: {"model": ErrorResponse, "description": "Empty file or upload batch limit exceeded."},
    413: {"model": ErrorResponse, "description": "A file exceeds the size limit."},
    415: {"model": ErrorResponse, "description": "A file has an unsupported type."},
}


def _sniff_mime_type(header: bytes) -> str | None:
    """Detect supported PDF/image formats from magic bytes."""
    if header.startswith(b"%PDF-"):
        return PDF_MIME_TYPE
    if header.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if header.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if header.startswith((b"GIF87a", b"GIF89a")):
        return "image/gif"
    if len(header) >= 12 and header[:4] == b"RIFF" and header[8:12] == b"WEBP":
        return "image/webp"
    return None


def _normalize_declared_mime(content_type: str | None) -> str | None:
    if not content_type:
        return None
    normalized = content_type.split(";", 1)[0].strip().lower()
    if not normalized or normalized == "application/octet-stream":
        return None
    if normalized in PDF_MIME_ALIASES:
        return PDF_MIME_TYPE
    return normalized


async def _measure_upload_size(file: UploadFile, max_bytes: int, initial_bytes: int) -> int:
    """Stream-measure the upload so oversized payloads fail without full buffering."""
    if file.size is not None and file.size > max_bytes:
        return file.size
    total = initial_bytes
    while chunk := await file.read(UPLOAD_CHUNK_SIZE):
        total += len(chunk)
        if total > max_bytes:
            return total
    return total


async def validate_document_upload_files(
    files: Annotated[
        list[UploadFile],
        File(description="One or more PDF or image files to ingest."),
    ],
) -> list[UploadFile]:
    """Reject empty, spoofed, oversized, or excessive-batch uploads before ingestion."""
    max_files = get_settings().UPLOAD_MAX_FILES
    if not files:
        raise HTTPException(
            status.HTTP_400_BAD_REQUEST,
            "At least one file must be uploaded.",
        )
    if len(files) > max_files:
        raise HTTPException(
            status.HTTP_400_BAD_REQUEST,
            f"Too many files uploaded. Maximum is {max_files} files per request.",
        )

    for file in files:
        filename = sanitize_filename(file.filename)
        file.filename = filename

        await file.seek(0)
        header = await file.read(12)
        if not header:
            raise HTTPException(
                status.HTTP_400_BAD_REQUEST,
                f"Uploaded file '{filename}' is empty.",
            )

        mime_type = _sniff_mime_type(header)
        if mime_type is None or mime_type not in SUPPORTED_MIME_TYPES:
            raise HTTPException(
                status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
                f"Unsupported file type for '{filename}'. "
                "Only PDF, PNG, JPEG, GIF, and WEBP uploads are supported.",
            )

        declared = _normalize_declared_mime(file.content_type)
        if declared is not None and declared != mime_type:
            raise HTTPException(
                status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
                f"File content for '{filename}' does not match declared type '{declared}'.",
            )

        suffix = Path(filename).suffix.lower()
        if suffix and EXTENSION_MIME_TYPES.get(suffix) != mime_type:
            raise HTTPException(
                status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
                f"File extension for '{filename}' does not match its content type.",
            )

        max_bytes = (
            GLMOCRTool.MAX_PDF_BYTES if mime_type == PDF_MIME_TYPE else GLMOCRTool.MAX_IMAGE_BYTES
        )
        size = await _measure_upload_size(file, max_bytes, len(header))
        await file.seek(0)
        if size > max_bytes:
            raise HTTPException(
                status.HTTP_413_CONTENT_TOO_LARGE,
                f"Uploaded file '{filename}' is too large. "
                f"Maximum size for {mime_type} is {max_bytes / (1024 * 1024):.1f} MB.",
            )
    return files


def _safe_reindex_error(status_value: str, error: str | None) -> str | None:
    if not error:
        return None
    if status_value == "skipped_no_cache" or error in {"locked", "interrupted"}:
        return error
    return REINDEX_FAILURE_MESSAGE


def _sanitize_reindex_job(job: dict[str, Any]) -> dict[str, Any]:
    sanitized = dict(job)
    if sanitized.get("error") and sanitized["error"] != "interrupted":
        sanitized["error"] = REINDEX_JOB_FAILURE_MESSAGE
    sanitized["results"] = [
        {
            **item,
            "error": _safe_reindex_error(str(item.get("status", "")), item.get("error")),
        }
        for item in job.get("results", [])
    ]
    return sanitized


def require_admin_key(
    x_admin_key: Annotated[str | None, Header(alias="X-Admin-Key")] = None,
) -> None:
    """Require X-Admin-Key to match ADMIN_API_KEY; 403 when no key is configured."""
    expected = get_settings().ADMIN_API_KEY
    if not expected:
        raise HTTPException(
            status.HTTP_403_FORBIDDEN,
            "Admin operations are disabled: ADMIN_API_KEY is not configured.",
        )
    if not x_admin_key or not secrets.compare_digest(x_admin_key, expected):
        raise HTTPException(
            status.HTTP_403_FORBIDDEN,
            "Invalid or missing X-Admin-Key header.",
        )


# Document mutations and reindex operations require X-Admin-Key and share the rate limiter.
admin_router = APIRouter(
    dependencies=[Depends(require_admin_key), Depends(enforce_rate_limit)],
    responses=ADMIN_ERROR_RESPONSES,
)


# Plain `def` on purpose: the vector store client is synchronous, so FastAPI
# runs these in a threadpool instead of blocking the event loop.
@router.get("/documents", summary="List ingested documents")
def list_documents() -> list[DocumentListItem]:
    """Summarize every document currently in the retrieval index."""
    entries = VectorStoreTools().list_documents()
    return [DocumentListItem.model_validate(entry) for entry in entries]


@admin_router.post(
    "/documents",
    status_code=status.HTTP_201_CREATED,
    summary="Upload and ingest documents",
    responses=UPLOAD_ERROR_RESPONSES,
)
async def upload_documents(
    files: Annotated[list[UploadFile], Depends(validate_document_upload_files)],
) -> list[DocumentIngestionResponse]:
    """Run OCR on the files and store the vectors in the retrieval index."""
    return await handle_knowledge_base_ingestion(files)


@admin_router.delete(
    "/documents",
    summary="Delete ingested documents by filename",
    responses={
        404: {"model": ErrorResponse, "description": "No document with that filename."},
        409: {"model": ErrorResponse, "description": "The document is locked."},
    },
)
def delete_document_by_filename(
    filename: Annotated[str, Query(min_length=1, description="Exact filename to delete.")],
    keep_files: Annotated[
        bool,
        Query(description="Keep the OCR cache and raw file; only remove vectors."),
    ] = False,
) -> DocumentDeleteResponse:
    """Delete chunks, and unless keep_files the OCR cache and raw file too."""
    try:
        document_ids = get_document_deletion_service().delete_documents(
            filename,
            keep_files=keep_files,
        )
    except DocumentLockedError as exc:
        raise HTTPException(status.HTTP_409_CONFLICT, str(exc)) from exc
    if not document_ids:
        raise HTTPException(
            status.HTTP_404_NOT_FOUND,
            f"No ingested document found with filename '{filename}'.",
        )
    return DocumentDeleteResponse(document_id=min(document_ids), filename=filename)


@admin_router.post(
    "/documents/reindex",
    summary="Reindex every cached document with a filename",
    responses={
        404: {"model": ErrorResponse, "description": "No OCR cache for that filename."},
        409: {"model": ErrorResponse, "description": "The document is locked."},
    },
)
async def reindex_documents_by_filename(
    filename: Annotated[str, Query(min_length=1, description="Exact filename to reindex.")],
    rebuild_text: Annotated[bool, Query()] = False,
) -> list[ReindexDocumentResult]:
    """Reindex all OCR cache entries that carry the given filename."""
    try:
        results = await get_reindex_service().reindex_by_filename(
            filename,
            rebuild_text=rebuild_text,
        )
    except NoOCRCacheError as exc:
        raise HTTPException(status.HTTP_404_NOT_FOUND, str(exc)) from exc
    except DocumentLockedError as exc:
        raise HTTPException(status.HTTP_409_CONFLICT, str(exc)) from exc
    return [
        ReindexDocumentResult.model_validate(
            {
                **result.to_dict(),
                "error": _safe_reindex_error(result.status, result.error),
            }
        )
        for result in results
    ]


@admin_router.post(
    "/documents/{document_id}/reindex",
    summary="Reindex one document from its OCR cache",
    responses={
        404: {"model": ErrorResponse, "description": "No OCR cache for the document."},
        409: {"model": ErrorResponse, "description": "The document is locked."},
        500: {"model": ErrorResponse, "description": "Reindex failed."},
    },
)
async def reindex_document(
    document_id: str,
    rebuild_text: Annotated[bool, Query()] = False,
) -> DocumentReindexResponse:
    """Rebuild chunks for one document without re-running OCR."""
    try:
        result = await get_reindex_service().reindex_document(
            document_id,
            rebuild_text=rebuild_text,
        )
    except NoOCRCacheError as exc:
        raise HTTPException(status.HTTP_404_NOT_FOUND, str(exc)) from exc
    except DocumentLockedError as exc:
        raise HTTPException(status.HTTP_409_CONFLICT, str(exc)) from exc
    if result.status == FAILED:
        raise HTTPException(
            status.HTTP_500_INTERNAL_SERVER_ERROR,
            REINDEX_FAILURE_MESSAGE,
        )
    return DocumentReindexResponse(
        document_id=result.document_id,
        filename=result.filename,
        status=result.status,
        chunks=result.chunks,
    )


@admin_router.post(
    "/documents/reindex-jobs",
    status_code=status.HTTP_202_ACCEPTED,
    summary="Queue a bulk reindex job",
    responses={
        409: {"model": ErrorResponse, "description": "Another bulk reindex job is active."},
    },
)
async def create_reindex_job(
    payload: ReindexJobCreateRequest,
    response: Response,
) -> ReindexJobCreateResponse:
    """Queue an asynchronous bulk reindex; only one job may be active."""
    service = get_reindex_service()
    document_ids = payload.document_ids
    if document_ids is None:
        document_ids = service.all_cached_document_ids()
    try:
        job = get_job_runner().create_job(document_ids, rebuild_text=payload.rebuild_text)
    except JobAlreadyRunningError as exc:
        raise HTTPException(
            status.HTTP_409_CONFLICT,
            f"reindex job {exc.active_job_id} is already active",
        ) from exc

    response.headers["Location"] = f"/documents/reindex-jobs/{job['job_id']}"
    return ReindexJobCreateResponse(
        job_id=str(job["job_id"]),
        status=str(job["status"]),
        total=int(job["total"]),
    )


@admin_router.get(
    "/documents/reindex-jobs/{job_id}",
    summary="Get bulk reindex job status",
    responses={
        404: {"model": ErrorResponse, "description": "Unknown reindex job."},
    },
)
async def get_reindex_job(job_id: str) -> ReindexJobStatusResponse:
    """Return the current state of a bulk reindex job."""
    job = get_job_runner().get_job(job_id)
    if job is None:
        raise HTTPException(
            status.HTTP_404_NOT_FOUND,
            f"Unknown reindex job '{job_id}'.",
        )
    return ReindexJobStatusResponse.model_validate(_sanitize_reindex_job(job))


@admin_router.delete(
    "/documents/reindex-jobs/{job_id}",
    summary="Cancel a bulk reindex job",
    responses={
        404: {"model": ErrorResponse, "description": "Unknown reindex job."},
        409: {"model": ErrorResponse, "description": "The job is already finished."},
    },
)
async def cancel_reindex_job(job_id: str) -> ReindexJobStatusResponse:
    """Request cancellation; the job stops after the current document."""
    runner = get_job_runner()
    job = runner.get_job(job_id)
    if job is None:
        raise HTTPException(
            status.HTTP_404_NOT_FOUND,
            f"Unknown reindex job '{job_id}'.",
        )
    if not runner.request_cancel(job_id):
        raise HTTPException(
            status.HTTP_409_CONFLICT,
            f"Reindex job '{job_id}' is already {job['status']}.",
        )
    updated = runner.get_job(job_id)
    assert updated is not None
    return ReindexJobStatusResponse.model_validate(_sanitize_reindex_job(updated))


router.include_router(admin_router)
