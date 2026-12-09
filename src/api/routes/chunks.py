"""Document-scoped chunk CRUD endpoints."""

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query, status

from src.api.helpers import enforce_rate_limit
from src.api.models import (
    ChunkCreateRequest,
    ChunkDeleteResponse,
    ChunkResponse,
    ChunkUpdateRequest,
    DocumentChunkListResponse,
    ErrorResponse,
)
from src.api.routes.documents import ADMIN_ERROR_RESPONSES, require_admin_key
from src.services.chunk_management import (
    UNSET,
    ChunkConflictError,
    ChunkNotFoundError,
    DocumentNotFoundError,
    get_chunk_management_service,
)
from src.services.document_locks import DocumentLockedError

router = APIRouter(tags=["Document Chunks"])

admin_router = APIRouter(
    dependencies=[Depends(require_admin_key), Depends(enforce_rate_limit)],
    responses=ADMIN_ERROR_RESPONSES,
)


@router.get(
    "/documents/{document_id}/chunks",
    summary="List chunks for an indexed document",
    responses={
        404: {"model": ErrorResponse, "description": "No indexed document with that id."},
    },
)
def list_document_chunks(
    document_id: str,
    limit: Annotated[int, Query(ge=1, le=200, description="Maximum chunks to return.")] = 50,
    offset: Annotated[int, Query(ge=0, description="Number of ordered chunks to skip.")] = 0,
    page: Annotated[
        int | None,
        Query(ge=1, description="Filter chunks containing this 1-based page number."),
    ] = None,
) -> DocumentChunkListResponse:
    """Return ordered chunks belonging to one indexed document."""
    try:
        result = get_chunk_management_service().list_chunks(
            document_id,
            limit=limit,
            offset=offset,
            page=page,
        )
    except DocumentNotFoundError as exc:
        raise HTTPException(status.HTTP_404_NOT_FOUND, str(exc)) from exc
    return DocumentChunkListResponse.model_validate(result.to_dict())


@router.get(
    "/documents/{document_id}/chunks/{chunk_id}",
    summary="Get one chunk for an indexed document",
    responses={
        404: {"model": ErrorResponse, "description": "Chunk or document not found."},
    },
)
def get_document_chunk(document_id: str, chunk_id: str) -> ChunkResponse:
    """Return a single indexed chunk by document_id and chunk_id."""
    try:
        record = get_chunk_management_service().get_chunk(document_id, chunk_id)
    except ChunkNotFoundError as exc:
        raise HTTPException(status.HTTP_404_NOT_FOUND, str(exc)) from exc
    return ChunkResponse.model_validate(record.to_dict())


@admin_router.post(
    "/documents/{document_id}/chunks",
    status_code=status.HTTP_201_CREATED,
    summary="Create a chunk for an existing indexed document",
    responses={
        404: {"model": ErrorResponse, "description": "No indexed document with that id."},
        409: {
            "model": ErrorResponse,
            "description": "The document is locked or chunk_index already exists.",
        },
    },
)
async def create_document_chunk(
    document_id: str,
    payload: ChunkCreateRequest,
) -> ChunkResponse:
    """Embed and store a new chunk inheriting metadata from the target document."""
    try:
        record = await get_chunk_management_service().create_chunk(
            document_id,
            text=payload.text,
            pages=payload.pages,
            breadcrumb=payload.breadcrumb,
            chunk_index=payload.chunk_index,
        )
    except DocumentNotFoundError as exc:
        raise HTTPException(status.HTTP_404_NOT_FOUND, str(exc)) from exc
    except (DocumentLockedError, ChunkConflictError) as exc:
        raise HTTPException(status.HTTP_409_CONFLICT, str(exc)) from exc
    return ChunkResponse.model_validate(record.to_dict())


@admin_router.patch(
    "/documents/{document_id}/chunks/{chunk_id}",
    summary="Partially update an existing chunk",
    responses={
        404: {"model": ErrorResponse, "description": "Chunk or document not found."},
        409: {
            "model": ErrorResponse,
            "description": "The document is locked or chunk_index already exists.",
        },
    },
)
async def update_document_chunk(
    document_id: str,
    chunk_id: str,
    payload: ChunkUpdateRequest,
) -> ChunkResponse:
    """Update chunk text or metadata, re-embedding dense and BM25 vectors when content changes."""
    fields = payload.model_fields_set
    try:
        record = await get_chunk_management_service().update_chunk(
            document_id,
            chunk_id,
            text=payload.text if "text" in fields and payload.text is not None else UNSET,
            pages=payload.pages if "pages" in fields and payload.pages is not None else UNSET,
            breadcrumb=payload.breadcrumb if "breadcrumb" in fields else UNSET,
            chunk_index=(
                payload.chunk_index
                if "chunk_index" in fields and payload.chunk_index is not None
                else UNSET
            ),
        )
    except (DocumentNotFoundError, ChunkNotFoundError) as exc:
        raise HTTPException(status.HTTP_404_NOT_FOUND, str(exc)) from exc
    except (DocumentLockedError, ChunkConflictError) as exc:
        raise HTTPException(status.HTTP_409_CONFLICT, str(exc)) from exc
    return ChunkResponse.model_validate(record.to_dict())


@admin_router.delete(
    "/documents/{document_id}/chunks/{chunk_id}",
    summary="Delete a single chunk from an indexed document",
    responses={
        404: {"model": ErrorResponse, "description": "Chunk or document not found."},
        409: {"model": ErrorResponse, "description": "The document is locked."},
    },
)
def delete_document_chunk(document_id: str, chunk_id: str) -> ChunkDeleteResponse:
    """Delete one chunk from Qdrant, invalidate search cache, and sync Neo4j."""
    try:
        result = get_chunk_management_service().delete_chunk(document_id, chunk_id)
    except (DocumentNotFoundError, ChunkNotFoundError) as exc:
        raise HTTPException(status.HTTP_404_NOT_FOUND, str(exc)) from exc
    except DocumentLockedError as exc:
        raise HTTPException(status.HTTP_409_CONFLICT, str(exc)) from exc
    return ChunkDeleteResponse(
        document_id=result.document_id,
        chunk_id=result.chunk_id,
        remaining_chunks=result.remaining_chunks,
    )


router.include_router(admin_router)
