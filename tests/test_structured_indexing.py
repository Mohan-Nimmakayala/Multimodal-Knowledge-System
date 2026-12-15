import pytest

from src.indexing.embedding_service import EmbeddingService
from src.indexing.vector_store import VectorStore
from src.services.knowledge_service import index_file
from src.services.library_service import reprocess_document, remove_document, upload_and_index_file


@pytest.fixture(scope="module")
def s12_embedder():
    return EmbeddingService()


def test_legacy_records_and_structured_records_coexist_and_reprocess_safely(
    tmp_path, s12_embedder, monkeypatch
):
    db_dir = tmp_path / "chroma_s12"
    up_dir = tmp_path / "uploads_s12"
    lex_dir = tmp_path / "lex_s12"
    va_dir = tmp_path / "va_s12"
    manifest_path = tmp_path / "manifest.json"
    store = VectorStore(persist_dir=db_dir, collection_name="s12_coll")

    # Insert a legacy chunk without Stage 12 structure fields
    legacy_vec = s12_embedder.embed_texts(["Legacy un-structured record text."])[0]
    store.upsert_chunks(
        [
            {
                "id": "legacy_1_u0_c0",
                "text": "Legacy un-structured record text.",
                "metadata": {
                    "chunk_id": "legacy_1_u0_c0",
                    "file_id": "legacy_1",
                    "file_name": "legacy.txt",
                    "file_type": "txt",
                    "source_type": "txt_document",
                    "unit_index": 0,
                    "chunk_index": 0,
                },
            }
        ],
        [legacy_vec],
        file_id="legacy_1",
    )

    doc_bytes = b"# Section One\n\n| Key | Value |\n|---|---|\n| Port | 9090 |\n"
    up_res = upload_and_index_file(
        "service.txt",
        doc_bytes,
        embedding_service=s12_embedder,
        vector_store=store,
        upload_dir=up_dir,
        manifest_path=manifest_path,
        visual_analysis_dir=va_dir,
        lexical_index_dir=lex_dir,
    )
    assert up_res["success"] is True
    fid = up_res["file_id"]

    # Reprocess succeeds and keeps same file_id
    rep_ok = reprocess_document(
        fid,
        embedding_service=s12_embedder,
        vector_store=store,
        manifest_path=manifest_path,
        lexical_index_dir=lex_dir,
    )
    assert rep_ok["success"] is True
    assert store.get_by_file_id("legacy_1")["ids"] == ["legacy_1_u0_c0"]

    # Reprocess failure preserves previously indexed vectors
    monkeypatch.setattr(
        "src.services.library_service.index_file",
        lambda *a, **kw: {"success": False, "error": "simulated failure"},
    )
    rep_fail = reprocess_document(
        fid,
        embedding_service=s12_embedder,
        vector_store=store,
        manifest_path=manifest_path,
        lexical_index_dir=lex_dir,
    )
    assert rep_fail["success"] is False
    assert len(store.get_by_file_id(fid)["ids"]) >= 1

    # Fresh VectorStore instance sees persisted records
    reopened = VectorStore(persist_dir=db_dir, collection_name="s12_coll")
    assert reopened.count() == store.count()

    rem = remove_document(
        fid,
        vector_store=reopened,
        upload_dir=up_dir,
        manifest_path=manifest_path,
        visual_analysis_dir=va_dir,
        lexical_index_dir=lex_dir,
    )
    assert rem["success"] is True
    assert reopened.count() == 1
