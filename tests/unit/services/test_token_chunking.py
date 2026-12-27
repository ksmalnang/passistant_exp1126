"""Token budgets and exact source offsets for indexed chunks."""

import os
import sys
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
import tiktoken
from pydantic import ValidationError
from qdrant_client.http.models import SparseVector, UpdateResult, UpdateStatus
from redis.exceptions import RedisError

from scripts import build_kb_index
from src.clients.redis import RedisCache
from src.config import get_settings
from src.config.settings import Settings
from src.services.chunking import split_token_spans
from src.services.indexing import DocumentIndexingService
from src.utils.state import DocumentUpload
from src.utils.vector_store.bm25 import TOKEN_PATTERN, BM25VectorOperations


def test_recursive_token_chunks_keep_paragraphs_and_original_offsets() -> None:
    text = "Paragraf satu.\n\nParagraf dua.\n\nParagraf tiga."
    spans = split_token_spans(text, chunk_size=8, chunk_overlap=0, separators=["\n\n", " ", ""])

    assert [text[start:end] for start, end in spans] == [
        "Paragraf satu.",
        "Paragraf dua.",
        "Paragraf tiga.",
    ]
    assert [start for start, _ in spans] == [0, 16, 31]


def test_token_chunks_cover_repeated_unicode_text_without_exceeding_budget() -> None:
    text = ("Syarat mahasiswa 🎓 wajib membayar administrasi. " * 100) + "<|endoftext|> akhir"
    encoder = tiktoken.get_encoding("cl100k_base")
    spans = split_token_spans(text, chunk_size=64, chunk_overlap=8, separators=[" ", ""])

    assert len(spans) > 1
    assert spans[0][0] == 0
    assert spans[-1][1] == len(text)
    for index, (start, end) in enumerate(spans):
        assert 0 < len(encoder.encode_ordinary(text[start:end])) <= 64
        if index:
            previous_start, previous_end = spans[index - 1]
            assert previous_start < start <= previous_end < end
            assert len(encoder.encode_ordinary(text[start:previous_end])) <= 8
    assert all(
        any(start <= position < end for start, end in spans)
        for position, char in enumerate(text)
        if not char.isspace()
    )


def test_chunk_settings_reject_overlap_at_or_above_size() -> None:
    with pytest.raises(ValidationError, match="CHUNK_OVERLAP_TOKENS"):
        Settings(_env_file=None, CHUNK_SIZE_TOKENS=128, CHUNK_OVERLAP_TOKENS=128)


def test_build_index_cli_sets_explicit_token_units(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "argv", ["build_kb_index", "--collection", "test-tokens"])
    for name in (
        "CHUNK_SIZE_TOKENS",
        "CHUNK_OVERLAP_TOKENS",
        "CHUNK_ENCODING",
        "QDRANT_COLLECTION_NAME",
    ):
        monkeypatch.setenv(name, "before")
    captured = {}

    async def build(*args):
        captured.update(
            {
                name: os.environ[name]
                for name in ("CHUNK_SIZE_TOKENS", "CHUNK_OVERLAP_TOKENS", "CHUNK_ENCODING")
            }
        )

    monkeypatch.setattr(build_kb_index, "build", build)
    build_kb_index.main()

    assert captured == {
        "CHUNK_SIZE_TOKENS": "1024",
        "CHUNK_OVERLAP_TOKENS": "128",
        "CHUNK_ENCODING": "cl100k_base",
    }


async def test_indexing_preserves_spans_pages_and_token_metadata(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = get_settings()
    monkeypatch.setattr(settings, "CHUNK_SIZE_TOKENS", 1024)
    monkeypatch.setattr(settings, "CHUNK_OVERLAP_TOKENS", 128)
    monkeypatch.setattr(settings, "GRAPH_SYNC_ENABLED", False)
    monkeypatch.setattr("src.services.indexing.get_cache", Mock)
    embeddings = SimpleNamespace(
        aembed_documents=AsyncMock(side_effect=lambda texts: [[0.1, 0.2] for _ in texts])
    )
    store = Mock()
    store.client.upsert.return_value = UpdateResult(status=UpdateStatus.COMPLETED)
    store._get_embeddings.return_value = embeddings
    store._supports_bm25_vectors.return_value = False
    store.collection_name = "tokens"
    first = "Mahasiswa wajib memenuhi persyaratan akademik. " * 150
    second = "Ketentuan pembayaran berlaku untuk seluruh mahasiswa. " * 150
    text = first + "\n\n" + second
    document = DocumentUpload(
        document_id="token-doc",
        filename="rules.pdf",
        file_path="rules.pdf",
        file_size=1,
        mime_type="application/pdf",
        extracted_text=text,
        ocr_page_status=[{"text_length": len(first)}, {"text_length": len(second)}],
    )

    result = await DocumentIndexingService(vector_store=store).index_document(document)

    points = [
        point for call in store.client.upsert.call_args_list for point in call.kwargs["points"]
    ]
    assert result.chunk_count == len(points) > 1
    assert max(len(point.payload["text"]) for point in points) > 2000
    encoder = tiktoken.get_encoding("cl100k_base")
    for index, point in enumerate(points):
        payload = point.payload
        assert payload["chunk_id"] == f"token-doc:chunk:{index}"
        assert payload["chunk_index"] == index
        assert payload["text"] == text[payload["start_char"] : payload["end_char"]]
        assert payload["token_count"] == len(encoder.encode_ordinary(payload["text"])) <= 1024
        assert payload["chunk_encoding"] == "cl100k_base"
        pages = []
        if payload["start_char"] < len(first):
            pages.append({"page": 1})
        if payload["end_char"] > len(first) + 2:
            pages.append({"page": 2})
        assert payload["source_locations"] == pages


async def test_indexing_attaches_section_breadcrumbs_without_mutating_chunk_text(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = get_settings()
    monkeypatch.setattr(settings, "CHUNK_SIZE_TOKENS", 40)
    monkeypatch.setattr(settings, "CHUNK_OVERLAP_TOKENS", 0)
    monkeypatch.setattr(settings, "GRAPH_SYNC_ENABLED", False)
    monkeypatch.setattr("src.services.indexing.get_cache", Mock)
    embedded_inputs: list[str] = []

    async def fake_embed(texts: list[str]) -> list[list[float]]:
        embedded_inputs.extend(texts)
        return [[0.1, 0.2] for _ in texts]

    store = Mock()
    store.client.upsert.return_value = UpdateResult(status=UpdateStatus.COMPLETED)
    store._get_embeddings.return_value = SimpleNamespace(aembed_documents=fake_embed)
    store._supports_bm25_vectors.return_value = False
    store.collection_name = "breadcrumbs"

    section_one = (
        "## II.4. Program Studi Teknik Informatika\n"
        "Profil ringkas program studi teknik informatika universitas pasundan bandung.\n\n"
        "## Matakuliah Pilihan\n"
        '<div align="center">\n\nPilihan 1\n\n</div>\n'
        "| 1 | IF21P1501 | Algoritma Optimasi | 3 |"
    )
    section_two = (
        '<div align="center">\n\nPilihan 2\n\n</div>\n'
        "| 1 | IF21P2603 | Big Data | 3 |\n"
        "| 2 | IF21P2604 | Sistem Informasi Enterprise | 3 |"
    )
    full_text = section_one + "\n\n" + section_two
    document = DocumentUpload(
        document_id="bc-doc",
        filename="panduan.pdf",
        file_path="panduan.pdf",
        file_size=1,
        mime_type="application/pdf",
        extracted_text=full_text,
    )

    await DocumentIndexingService(vector_store=store).index_document(document)
    points = [
        point for call in store.client.upsert.call_args_list for point in call.kwargs["points"]
    ]
    target_idx = next(i for i, point in enumerate(points) if "Big Data" in point.payload["text"])
    target_payload = points[target_idx].payload

    start_char = target_payload["start_char"]
    end_char = target_payload["end_char"]
    assert target_payload["text"] == full_text[start_char:end_char]
    assert "II.4. Program Studi Teknik Informatika" in (target_payload.get("breadcrumb") or "")
    assert "Matakuliah Pilihan" in (target_payload.get("breadcrumb") or "")
    assert "II.4. Program Studi Teknik Informatika" in embedded_inputs[target_idx]


def test_split_token_spans_handles_consecutive_and_repeated_separators() -> None:
    paragraphs = "\n\n\nParagraf satu.\n\n\nParagraf dua.\n\n\nParagraf tiga.\n\n\n"
    paragraph_spans = split_token_spans(
        paragraphs,
        chunk_size=8,
        chunk_overlap=0,
        separators=["\n\n", " ", ""],
    )

    assert [(s, e, paragraphs[s:e]) for s, e in paragraph_spans] == [
        (3, 17, "Paragraf satu."),
        (20, 33, "Paragraf dua."),
        (36, 50, "Paragraf tiga."),
    ]

    sentences = "\n\n\nSatu.\n\n\nDua. Tiga. Empat.\n\n\n"
    sentence_spans = split_token_spans(
        sentences,
        chunk_size=4,
        chunk_overlap=0,
        separators=["\n\n", ". ", " ", ""],
    )

    assert [sentences[start:end] for start, end in sentence_spans] == [
        "Satu.",
        "Dua",
        ". Tiga",
        ". Empat.",
    ]
    for start, end in sentence_spans:
        assert sentences[start:end].strip() == sentences[start:end]


class _FakeBM25Embedder:
    def __init__(self, outputs: list[SimpleNamespace]) -> None:
        self.calls: list[list[str]] = []
        self._outputs = outputs

    def embed(self, documents: list[str]):
        self.calls.append(list(documents))
        return iter(self._outputs[: len(documents)])


class _TestBM25Ops(BM25VectorOperations):
    _TOKEN_PATTERN = TOKEN_PATTERN

    def __init__(self, embedder: _FakeBM25Embedder) -> None:
        self._bm25_text_embedder = embedder


def test_build_bm25_vectors_batches_and_preserves_none_positions() -> None:
    embedder = _FakeBM25Embedder(
        [
            SimpleNamespace(indices=[1, 4], values=[0.5, 1.2]),
            SimpleNamespace(indices=[], values=[]),
            SimpleNamespace(indices=[7], values=[0.9]),
        ]
    )
    ops = _TestBM25Ops(embedder)

    vectors = ops._build_bm25_vectors(["halo dunia", "---", "", "kosong", "akhir"])

    assert embedder.calls == [["halo dunia", "kosong", "akhir"]]
    assert vectors[0] == SparseVector(indices=[1, 4], values=[0.5, 1.2])
    assert vectors[1] is None
    assert vectors[2] is None
    assert vectors[3] is None
    assert vectors[4] == SparseVector(indices=[7], values=[0.9])
    assert ops._build_bm25_vectors(["", "!!!"]) == [None, None]
    assert embedder.calls == [["halo dunia", "kosong", "akhir"]]


async def test_indexing_uses_batch_bm25_for_real_ops_and_falls_back_for_mock(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = get_settings()
    monkeypatch.setattr(settings, "CHUNK_SIZE_TOKENS", 6)
    monkeypatch.setattr(settings, "CHUNK_OVERLAP_TOKENS", 0)
    monkeypatch.setattr(settings, "GRAPH_SYNC_ENABLED", False)
    monkeypatch.setattr("src.services.indexing.get_cache", Mock)

    class _BatchStore(BM25VectorOperations):
        _TOKEN_PATTERN = TOKEN_PATTERN
        collection_name = "batch-bm25"
        bm25_vector_name = "bm25"

        def __init__(self) -> None:
            self.client = Mock()
            self.client.upsert.return_value = UpdateResult(status=UpdateStatus.COMPLETED)
            self._bm25_text_embedder = _FakeBM25Embedder(
                [
                    SimpleNamespace(indices=[1], values=[0.8]),
                    SimpleNamespace(indices=[2], values=[0.6]),
                ]
            )
            self.ensure_collection = Mock()
            self._ensure_collection_for_vector_size = Mock()

        def _get_embeddings(self):
            return SimpleNamespace(
                aembed_documents=AsyncMock(side_effect=lambda texts: [[0.1, 0.2] for _ in texts])
            )

        def _supports_bm25_vectors(self) -> bool:
            return True

    document = DocumentUpload(
        document_id="bm25-doc",
        filename="bm25.pdf",
        file_path="bm25.pdf",
        file_size=1,
        mime_type="application/pdf",
        extracted_text="Bagian pertama.\n\nBagian kedua.",
    )

    batch_store = _BatchStore()
    await DocumentIndexingService(vector_store=batch_store).index_document(document)
    assert len(batch_store._bm25_text_embedder.calls) == 1
    assert len(batch_store._bm25_text_embedder.calls[0]) == 2

    mock_store = Mock()
    mock_store.client.upsert.return_value = UpdateResult(status=UpdateStatus.COMPLETED)
    mock_store._get_embeddings.return_value = SimpleNamespace(
        aembed_documents=AsyncMock(side_effect=lambda texts: [[0.1, 0.2] for _ in texts])
    )
    mock_store._supports_bm25_vectors.return_value = True
    mock_store._build_bm25_vector.return_value = SparseVector(indices=[3], values=[0.4])
    mock_store.collection_name = "mock-bm25"
    mock_store.bm25_vector_name = "bm25"

    await DocumentIndexingService(vector_store=mock_store).index_document(document)
    assert mock_store._build_bm25_vector.call_count == 2
    mock_store._build_bm25_vectors.assert_not_called()


def test_redis_cache_batch_get_and_set_many_json() -> None:
    disabled = RedisCache(redis_url=None, key_prefix="passistant", default_ttl_seconds=60)
    assert disabled.get_many_json([]) == []
    assert disabled.get_many_json(["a", "b"]) == [None, None]
    assert disabled.set_many_json([]) is True
    assert disabled.set_many_json([("a", {"x": 1})]) is False

    cache = RedisCache(redis_url=None, key_prefix="passistant", default_ttl_seconds=60)
    pipe = Mock()
    client = Mock()
    client.mget.return_value = ['{"a": 1}', None, b'["ok"]']
    client.pipeline.return_value = pipe
    cache.client = client

    assert cache.get_many_json([]) == []
    client.mget.assert_not_called()

    assert cache.get_many_json(["k1", "k2", "k3"]) == [{"a": 1}, None, ["ok"]]
    client.mget.assert_called_once_with(["passistant:k1", "passistant:k2", "passistant:k3"])

    assert cache.set_many_json([]) is True
    client.pipeline.assert_not_called()

    assert cache.set_many_json([("k1", {"a": 1}), ("k2", [2])], ttl_seconds=120) is True
    client.pipeline.assert_called_once_with(transaction=False)
    assert pipe.setex.call_args_list == [
        (("passistant:k1", 120, '{"a": 1}'),),
        (("passistant:k2", 120, "[2]"),),
    ]
    pipe.execute.assert_called_once_with()

    pipe.reset_mock()
    client.pipeline.reset_mock()
    assert cache.set_many_json([("k3", "persist")], ttl_seconds=0) is True
    pipe.set.assert_called_once_with("passistant:k3", '"persist"')
    pipe.execute.assert_called_once_with()

    client.mget.side_effect = RedisError("boom")
    assert cache.get_many_json(["k1", "k2"]) == [None, None]

    pipe.execute.side_effect = RedisError("boom")
    assert cache.set_many_json([("k1", 1)]) is False
