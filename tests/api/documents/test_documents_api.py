"""HTTP-layer tests for the knowledge-base upload endpoints (IT-005..IT-008).

Route validation, multipart handling, and response mapping run as production
code; the OCR/indexing processor is the only replaced dependency.
"""

from __future__ import annotations

import httpx
import pytest

from tests.doubles import FakeDocumentProcessor
from tests.factories import make_upload

DOCX_MIME = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"


async def test_api_05_upload_ingests_valid_pdf(
    api_client: httpx.AsyncClient,
    documents_backend: FakeDocumentProcessor,
    admin_headers: dict[str, str],
    sample_pdf_bytes: bytes,
) -> None:
    """A valid PDF is ingested and reported with its document metadata."""
    response = await api_client.post(
        "/documents",
        files=[make_upload("academic-policy.pdf", sample_pdf_bytes, "application/pdf")],
        headers=admin_headers,
    )

    assert response.status_code == 201
    body = response.json()
    assert isinstance(body, list)
    assert len(body) == 1

    result = body[0]
    assert result["success"] is True
    assert result["document_id"]
    assert result["filename"] == "academic-policy.pdf"
    assert result["document_type"] == "policy"
    assert result["status"] == "completed"
    assert result["error"] is None
    assert documents_backend.uploads == [("academic-policy.pdf", sample_pdf_bytes)]
    assert documents_backend.indexed_document_ids == [result["document_id"]]


async def test_api_06_upload_reports_ingestion_failure(
    api_client: httpx.AsyncClient,
    documents_backend: FakeDocumentProcessor,
    admin_headers: dict[str, str],
) -> None:
    """A controlled OCR failure is reported as failed and never reaches indexing."""
    documents_backend.fail_with = RuntimeError("OCR extraction failed for corrupt PDF")

    response = await api_client.post(
        "/documents",
        files=[make_upload("corrupt.pdf", b"%PDF-1.4 corrupt payload", "application/pdf")],
        headers=admin_headers,
    )

    assert response.status_code == 201
    result = response.json()[0]
    assert result["success"] is False
    assert result["filename"] == "corrupt.pdf"
    assert result["status"] == "failed"
    assert result["error"] == "Document ingestion failed."
    assert "OCR extraction failed for corrupt PDF" not in response.text
    assert documents_backend.indexed_document_ids == []


async def test_api_07_upload_rejects_unsupported_formats(
    api_client: httpx.AsyncClient,
    documents_backend: FakeDocumentProcessor,
    admin_headers: dict[str, str],
    sample_pdf_bytes: bytes,
) -> None:
    """DOCX, TXT, and unsupported image uploads are rejected; PDF stays accepted."""
    unsupported = [
        ("thesis.docx", make_upload("thesis.docx", b"PK\x03\x04docx-payload", DOCX_MIME)),
        ("notes.txt", make_upload("notes.txt", b"plain text notes", "text/plain")),
        ("scan.bmp", make_upload("scan.bmp", b"BM\x00\x00bitmap", "image/bmp")),
    ]

    for filename, part in unsupported:
        response = await api_client.post("/documents", files=[part], headers=admin_headers)

        assert response.status_code == 415, filename
        assert "Unsupported file type" in response.json()["detail"]

    assert documents_backend.uploads == []

    accepted = await api_client.post(
        "/documents",
        files=[make_upload("academic-policy.pdf", sample_pdf_bytes, "application/pdf")],
        headers=admin_headers,
    )
    assert accepted.status_code == 201


async def test_api_08_upload_rejects_oversized_and_empty_files(
    api_client: httpx.AsyncClient,
    documents_backend: FakeDocumentProcessor,
    admin_headers: dict[str, str],
    sample_pdf_bytes: bytes,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Oversized files fail with 413; empty files fail with 400, never indexed."""
    monkeypatch.setattr("src.utils.tools.ocr.GLMOCRTool.MAX_PDF_BYTES", 16)

    oversized = await api_client.post(
        "/documents",
        files=[make_upload("oversized.pdf", sample_pdf_bytes, "application/pdf")],
        headers=admin_headers,
    )

    assert oversized.status_code == 413
    assert "too large" in oversized.json()["detail"]
    assert documents_backend.uploads == []

    empty = await api_client.post(
        "/documents",
        files=[make_upload("empty.pdf", b"", "application/pdf")],
        headers=admin_headers,
    )

    assert empty.status_code == 400
    assert "empty" in empty.json()["detail"].lower()
    assert documents_backend.uploads == []
    assert documents_backend.indexed_document_ids == []


async def test_upload_requires_admin_key_and_enforces_rate_limit(
    app,
    api_client: httpx.AsyncClient,
    documents_backend: FakeDocumentProcessor,
    admin_headers: dict[str, str],
    sample_pdf_bytes: bytes,
) -> None:
    from src.guardrails.rate_limit import InMemoryRateLimiter

    unauthenticated = await api_client.post(
        "/documents",
        files=[make_upload("policy.pdf", sample_pdf_bytes, "application/pdf")],
    )
    assert unauthenticated.status_code == 403
    assert documents_backend.uploads == []

    app.state.rate_limiter = InMemoryRateLimiter(limit=1)
    first = await api_client.post(
        "/documents",
        files=[make_upload("policy.pdf", sample_pdf_bytes, "application/pdf")],
        headers=admin_headers,
    )
    second = await api_client.post(
        "/documents",
        files=[make_upload("policy.pdf", sample_pdf_bytes, "application/pdf")],
        headers=admin_headers,
    )
    assert first.status_code == 201
    assert second.status_code == 429
    assert int(second.headers["retry-after"]) >= 1


async def test_upload_rejects_spoofed_mime_and_extension_mismatch(
    api_client: httpx.AsyncClient,
    documents_backend: FakeDocumentProcessor,
    admin_headers: dict[str, str],
    sample_pdf_bytes: bytes,
) -> None:
    png_stub = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR"
    spoofed_cases = [
        make_upload("fake.pdf", b"MZ\x90\x00not-a-pdf", "application/pdf"),
        make_upload("evil.exe", sample_pdf_bytes, "application/pdf"),
        make_upload("mismatched.pdf", png_stub, "application/pdf"),
        make_upload("mismatched.png", sample_pdf_bytes, "image/png"),
    ]

    for part in spoofed_cases:
        response = await api_client.post("/documents", files=[part], headers=admin_headers)
        assert response.status_code == 415, part[1][0]

    assert documents_backend.uploads == []

    valid_png = await api_client.post(
        "/documents",
        files=[make_upload("calendar.png", png_stub, "image/png")],
        headers=admin_headers,
    )
    assert valid_png.status_code == 201
    assert valid_png.json()[0]["filename"] == "calendar.png"


async def test_upload_sanitizes_filename_and_enforces_batch_limit(
    api_client: httpx.AsyncClient,
    documents_backend: FakeDocumentProcessor,
    admin_headers: dict[str, str],
    sample_pdf_bytes: bytes,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.config import get_settings
    from src.utils.tools.document import sanitize_filename

    monkeypatch.setattr(get_settings(), "UPLOAD_MAX_FILES", 2)

    too_many = await api_client.post(
        "/documents",
        files=[
            make_upload("a.pdf", sample_pdf_bytes, "application/pdf"),
            make_upload("b.pdf", sample_pdf_bytes, "application/pdf"),
            make_upload("c.pdf", sample_pdf_bytes, "application/pdf"),
        ],
        headers=admin_headers,
    )
    assert too_many.status_code == 400
    assert "Too many files" in too_many.json()["detail"]
    assert documents_backend.uploads == []

    traversal = await api_client.post(
        "/documents",
        files=[make_upload("../../etc/..handbook.pdf", sample_pdf_bytes, "application/pdf")],
        headers=admin_headers,
    )
    assert traversal.status_code == 201
    assert traversal.json()[0]["filename"] == "handbook.pdf"
    assert documents_backend.uploads[0][0] == "handbook.pdf"
    assert sanitize_filename("..\\..\\secret\\..guide\x00\n.pdf") == "guide.pdf"
