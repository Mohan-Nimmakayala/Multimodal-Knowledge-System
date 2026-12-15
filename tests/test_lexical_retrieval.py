from pathlib import Path

import pytest

from src.indexing.embedding_service import EmbeddingService
from src.indexing.vector_store import VectorStore
from src.retrieval.lexical_retriever import (
    LexicalIndex,
    retrieve_bm25_chunks,
    tokenize_for_bm25,
)
from src.services.knowledge_service import index_file
from src.services.library_service import (
    remove_document,
    reset_library,
    upload_and_index_file,
)


@pytest.fixture(scope="module")
def shared_embedder():
    return EmbeddingService()


def test_tokenizer_preserves_technical_and_numeric_identifiers():
    tokens = tokenize_for_bm25(
        "ConcurrentModificationException java.util.Map getOrDefault() equals() 224"
    )
    assert "concurrentmodificationexception" in tokens
    assert "concurrent" in tokens
    assert "java.util.map" in tokens
    assert "getordefault" in tokens
    assert "equals" in tokens
    assert "224" in tokens


def test_lexical_index_persistence_reload_and_corruption_recovery(
    tmp_path, shared_embedder
):
    store = VectorStore(persist_dir=tmp_path / "chroma", collection_name="lex_col")
    lex_dir = tmp_path / "lexical"

    index_file(
        "java_notes.txt",
        b"Section 224: ConcurrentModificationException occurs when modifying ArrayList during iteration.",
        embedding_service=shared_embedder,
        vector_store=store,
    )
    index_file(
        "graph_diagram.txt",
        b"Graph RAG uses Query classification and Community reports for synthesis.",
        embedding_service=shared_embedder,
        vector_store=store,
    )

    first = retrieve_bm25_chunks(
        "ConcurrentModificationException", vector_store=store, index_dir=lex_dir
    )
    assert first["success"] is True
    assert first["index_rebuilt"] is True
    assert first["results"][0]["file_name"] == "java_notes.txt"
    assert first["results"][0]["bm25_score"] > 0

    # Reload from disk without rebuilding
    second = retrieve_bm25_chunks(
        "ConcurrentModificationException", vector_store=store, index_dir=lex_dir
    )
    assert second["success"] is True
    assert second["index_rebuilt"] is False
    assert second["results"][0]["chunk_id"] == first["results"][0]["chunk_id"]

    # Corrupt persisted corpus_records.json -> automatically recovers from ChromaDB
    (lex_dir / "corpus_records.json").write_text("{corrupt json", encoding="utf-8")
    recovered = retrieve_bm25_chunks(
        "Community reports", vector_store=store, index_dir=lex_dir
    )
    assert recovered["success"] is True
    assert recovered["index_rebuilt"] is True
    assert recovered["results"][0]["file_name"] == "graph_diagram.txt"


def test_lexical_index_sync_on_delete_and_reset(tmp_path, shared_embedder):
    store = VectorStore(persist_dir=tmp_path / "chroma", collection_name="sync_col")
    upload_dir = tmp_path / "uploads"
    manifest_path = tmp_path / "manifest.json"
    va_dir = tmp_path / "va"
    lex_dir = tmp_path / "lexical"

    r1 = upload_and_index_file(
        "doc1.txt",
        b"AlphaXylophone appears only in document one.",
        embedding_service=shared_embedder,
        vector_store=store,
        upload_dir=upload_dir,
        manifest_path=manifest_path,
        visual_analysis_dir=va_dir,
        lexical_index_dir=lex_dir,
    )
    upload_and_index_file(
        "doc2.txt",
        b"BetaSubmarine appears only in document two.",
        embedding_service=shared_embedder,
        vector_store=store,
        upload_dir=upload_dir,
        manifest_path=manifest_path,
        visual_analysis_dir=va_dir,
        lexical_index_dir=lex_dir,
    )

    assert retrieve_bm25_chunks("AlphaXylophone", vector_store=store, index_dir=lex_dir)["results"]

    # Delete doc1 -> must disappear from lexical results
    remove_document(
        r1["file_id"],
        vector_store=store,
        upload_dir=upload_dir,
        manifest_path=manifest_path,
        visual_analysis_dir=va_dir,
        lexical_index_dir=lex_dir,
    )
    after_del = retrieve_bm25_chunks(
        "AlphaXylophone", vector_store=store, index_dir=lex_dir
    )
    assert after_del["results"] == []
    assert retrieve_bm25_chunks("BetaSubmarine", vector_store=store, index_dir=lex_dir)["results"]

    # Reset -> empty results cleanly
    reset_library(
        vector_store=store,
        upload_dir=upload_dir,
        manifest_path=manifest_path,
        visual_analysis_dir=va_dir,
        lexical_index_dir=lex_dir,
    )
    after_reset = retrieve_bm25_chunks(
        "BetaSubmarine", vector_store=store, index_dir=lex_dir
    )
    assert after_reset["success"] is True
    assert after_reset["results"] == []


def test_empty_query_and_empty_collection_lexical(tmp_path):
    empty_store = VectorStore(persist_dir=tmp_path / "empty", collection_name="empty_lex")
    assert retrieve_bm25_chunks("   ", vector_store=empty_store)["success"] is False
    empty_res = retrieve_bm25_chunks(
        "HashMap", vector_store=empty_store, index_dir=tmp_path / "lex"
    )
    assert empty_res["success"] is True
    assert empty_res["results"] == []
