import os
from pathlib import Path

from src.indexing.embedding_service import EmbeddingService
from src.indexing.vector_store import VectorStore
from src.retrieval.lexical_retriever import invalidate_lexical_index
from src.services.library_service import upload_and_index_file
from src.services.sync_service import apply_library_sync, inspect_library_sync


def test_incremental_sync_dry_run_skip_modify_missing_and_lexical_repair(tmp_path):
    m_path = tmp_path / "lib.json"
    w_path = tmp_path / "ws.json"
    up_dir = tmp_path / "uploads"
    ver_dir = tmp_path / "versions"
    va_dir = tmp_path / "va"
    lex_dir = tmp_path / "lex"
    store = VectorStore(persist_dir=tmp_path / "chroma", collection_name="sync_test")
    embedder = EmbeddingService()

    u1 = upload_and_index_file(
        "unchanged.txt",
        b"Static unchanged document content.",
        embedding_service=embedder,
        vector_store=store,
        upload_dir=up_dir,
        manifest_path=m_path,
        visual_analysis_dir=va_dir,
        lexical_index_dir=lex_dir,
        workspace_manifest_path=w_path,
    )
    u2 = upload_and_index_file(
        "changed.txt",
        b"Original mutable content.",
        embedding_service=embedder,
        vector_store=store,
        upload_dir=up_dir,
        manifest_path=m_path,
        visual_analysis_dir=va_dir,
        lexical_index_dir=lex_dir,
        workspace_manifest_path=w_path,
    )
    u3 = upload_and_index_file(
        "missing.txt",
        b"Will go missing on disk.",
        embedding_service=embedder,
        vector_store=store,
        upload_dir=up_dir,
        manifest_path=m_path,
        visual_analysis_dir=va_dir,
        lexical_index_dir=lex_dir,
        workspace_manifest_path=w_path,
    )
    assert u1["success"] and u2["success"] and u3["success"]

    # Modify u2 bytes on disk; touch u1 mtime without changing bytes; delete u3 file on disk
    import json
    manifest = json.loads(m_path.read_text(encoding="utf-8"))
    os.utime(manifest["documents"][u1["file_id"]]["stored_path"], None)
    Path(manifest["documents"][u2["file_id"]]["stored_path"]).write_bytes(b"Updated content in disk file.")
    Path(manifest["documents"][u3["file_id"]]["stored_path"]).unlink()
    invalidate_lexical_index(lex_dir)

    dry = inspect_library_sync(
        vector_store=store,
        upload_dir=up_dir,
        manifest_path=m_path,
        lexical_index_dir=lex_dir,
    )
    assert dry["success"] is True
    assert dry["counts"]["unchanged"] == 1
    assert dry["counts"]["modified"] == 1
    assert dry["counts"]["missing_source"] == 1
    assert dry["lexical_index_out_of_sync"] is True

    applied = apply_library_sync(
        embedding_service=embedder,
        vector_store=store,
        upload_dir=up_dir,
        manifest_path=m_path,
        versions_dir=ver_dir,
        lexical_index_dir=lex_dir,
    )
    assert applied["success"] is True
    assert applied["summary"]["skipped_unchanged"] == 1
    assert applied["summary"]["modified_updated"] == 1
    assert applied["summary"]["missing_source"] == 1
    assert applied["summary"]["rebuilt_lexical"] is True
    # Missing source vectors were preserved (not silently deleted)
    assert len(store.get_by_file_id(u3["file_id"])["ids"]) == 1

    # Repeating sync finds 0 changes
    dry2 = inspect_library_sync(
        vector_store=store,
        upload_dir=up_dir,
        manifest_path=m_path,
        lexical_index_dir=lex_dir,
    )
    assert dry2["counts"]["modified"] == 0
    assert dry2["lexical_index_out_of_sync"] is False
