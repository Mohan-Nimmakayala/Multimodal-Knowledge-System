from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from config import Config
from src.indexing.embedding_service import EmbeddingService
from src.indexing.vector_store import VectorStore
from src.processing.chunker import chunk_content_units
from src.services.knowledge_service import index_file

SAMPLE_DIR = Path(__file__).resolve().parent.parent / "sample_data"


@pytest.fixture(scope="module")
def shared_embedder():
    return EmbeddingService()


def test_embedding_service_loads_model_and_generates_valid_vectors(shared_embedder):
    assert shared_embedder.model_name == Config.EMBEDDING_MODEL
    assert shared_embedder.embedding_dimension > 0
    assert shared_embedder.max_seq_length > 0
    assert shared_embedder.device in ("cpu", "cuda")

    texts = [
        "All internship applicants must submit a valid government ID.",
        "Retrieval-only fallback mode activates when no LLM key is set.",
    ]
    vectors = shared_embedder.embed_texts(texts)

    assert len(vectors) == 2
    arr = np.asarray(vectors)
    assert arr.shape == (2, shared_embedder.embedding_dimension)
    assert np.isfinite(arr).all()


def test_embedding_service_handles_empty_and_invalid_inputs(shared_embedder):
    assert shared_embedder.embed_texts([]) == []
    with pytest.raises(ValueError):
        shared_embedder.embed_texts(["   "])


def test_embedding_service_reports_model_load_error():
    with patch("src.indexing.embedding_service.SentenceTransformer", side_effect=OSError("load fail")):
        with pytest.raises(RuntimeError, match="Failed to load embedding model"):
            EmbeddingService(model_name="nonexistent/mock-model-for-test", device="cpu")


def test_chunking_respects_loaded_model_token_budget(shared_embedder):
    long_text = " ".join(f"Token budget check sentence {i}." for i in range(120))
    units = [{"text": long_text, "metadata": {"file_name": "budget.txt", "file_type": "txt"}}]

    chunks = chunk_content_units(
        units,
        chunk_size=Config.CHUNK_SIZE,
        chunk_overlap=Config.CHUNK_OVERLAP,
        tokenizer=shared_embedder.tokenizer,
        max_seq_length=shared_embedder.max_seq_length,
    )
    assert len(chunks) > 1
    for chunk in chunks:
        token_count = len(shared_embedder.tokenizer.encode(chunk["text"], add_special_tokens=True))
        assert token_count <= shared_embedder.max_seq_length


def test_vector_store_persistence_and_duplicate_prevention(tmp_path, shared_embedder):
    store = VectorStore(persist_dir=tmp_path / "chroma_test", collection_name="test_col")
    assert store.upsert_chunks([], []) == 0

    chunks = [
        {
            "id": "doc1_u0_c0",
            "text": "First indexed passage.",
            "metadata": {
                "chunk_id": "doc1_u0_c0",
                "file_id": "doc1",
                "file_name": "doc.txt",
                "file_type": "txt",
                "source_type": "txt_document",
                "unit_index": 0,
                "chunk_index": 0,
            },
        }
    ]
    vectors = shared_embedder.embed_texts([c["text"] for c in chunks])
    stored = store.upsert_chunks(chunks, vectors, file_id="doc1")
    assert stored == 1
    assert store.count() == 1

    # Re-indexing same file_id must not create duplicates
    store.upsert_chunks(chunks, vectors, file_id="doc1")
    assert store.count() == 1

    # Fresh client must see persisted records
    fresh_store = VectorStore(persist_dir=tmp_path / "chroma_test", collection_name="test_col")
    assert fresh_store.count() == 1
    fetched = fresh_store.get_by_ids(["doc1_u0_c0"])
    assert fetched["ids"] == ["doc1_u0_c0"]
    assert fetched["documents"] == ["First indexed passage."]
    assert fetched["metadatas"][0]["file_name"] == "doc.txt"


def test_end_to_end_indexing_all_five_sample_files(tmp_path, shared_embedder):
    store = VectorStore(persist_dir=tmp_path / "e2e_chroma", collection_name="e2e_test")
    sample_files = [
        "sample_policy.pdf",
        "sample_guide.docx",
        "sample_notes.txt",
        "sample_notice.png",
        "sample_notice.jpg",
    ]

    total_vectors = 0
    all_chunk_ids: list[str] = []

    for fname in sample_files:
        result = index_file(
            fname,
            (SAMPLE_DIR / fname).read_bytes(),
            embedding_service=shared_embedder,
            vector_store=store,
        )
        assert result["success"] is True, f"{fname} failed: {result['error']}"
        assert result["chunks_created"] >= 1
        assert result["vectors_stored"] == result["chunks_created"]
        total_vectors += result["vectors_stored"]
        all_chunk_ids.extend(result["chunk_ids"])

    assert store.count() == total_vectors
    fetched = store.get_by_ids(all_chunk_ids)
    assert len(fetched["ids"]) == total_vectors

    # Verify PDF page numbers survived end-to-end
    pdf_metas = [m for m in fetched["metadatas"] if m["file_name"] == "sample_policy.pdf"]
    assert sorted({m["page_number"] for m in pdf_metas}) == [1, 2]
