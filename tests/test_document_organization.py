from src.indexing.embedding_service import EmbeddingService
from src.indexing.vector_store import VectorStore
from src.retrieval.lexical_retriever import retrieve_bm25_chunks
from src.services.conversation_service import create_conversation
from src.services.library_service import (
    list_library,
    reprocess_document,
    reset_library,
    transfer_conversation_documents_to_workspace,
    upload_and_index_file,
)
from src.services.source_preview_service import resolve_source_file
from src.services.workspace_service import create_workspace, list_workspaces


def test_upload_duplicate_scope_move_reprocess_and_reset(tmp_path):
    w_path = tmp_path / "ws.json"
    m_path = tmp_path / "lib.json"
    up_dir = tmp_path / "uploads"
    va_dir = tmp_path / "va"
    lex_dir = tmp_path / "lex"
    conv_dir = tmp_path / "convs"
    store = VectorStore(persist_dir=tmp_path / "chroma", collection_name="org_test")
    embedder = EmbeddingService()

    ws_a = create_workspace("Work", manifest_path=w_path)["workspace"]["workspace_id"]
    conv_solo = create_conversation(workspace_id=None, title="Solo", conversations_dir=conv_dir)["conversation_id"]

    payload = b"Identical technical document about Kubernetes scheduling."
    # Same bytes allowed in standalone conversation and in Work workspace; duplicate blocked within Work
    u1 = upload_and_index_file(
        "k8s.txt",
        payload,
        embedding_service=embedder,
        vector_store=store,
        upload_dir=up_dir,
        manifest_path=m_path,
        visual_analysis_dir=va_dir,
        lexical_index_dir=lex_dir,
        conversation_id=conv_solo,
        workspace_manifest_path=w_path,
        conversations_dir=conv_dir,
    )
    u2 = upload_and_index_file(
        "k8s.txt",
        payload,
        embedding_service=embedder,
        vector_store=store,
        upload_dir=up_dir,
        manifest_path=m_path,
        visual_analysis_dir=va_dir,
        lexical_index_dir=lex_dir,
        workspace_id=ws_a,
        workspace_manifest_path=w_path,
        conversations_dir=conv_dir,
    )
    u2_dup = upload_and_index_file(
        "k8s.txt",
        payload,
        embedding_service=embedder,
        vector_store=store,
        upload_dir=up_dir,
        manifest_path=m_path,
        visual_analysis_dir=va_dir,
        lexical_index_dir=lex_dir,
        workspace_id=ws_a,
        workspace_manifest_path=w_path,
        conversations_dir=conv_dir,
    )
    assert u1["success"] and u1["status"] == "indexed"
    assert u2["success"] and u2["status"] == "indexed"
    assert u1["file_id"] != u2["file_id"]
    assert u2_dup["status"] == "already_exists"

    # Transfer u1 from standalone conv_solo -> Work (deduplicates identical content!)
    mv = transfer_conversation_documents_to_workspace(
        conversation_id=conv_solo,
        target_workspace_id=ws_a,
        vector_store=store,
        upload_dir=up_dir,
        manifest_path=m_path,
        visual_analysis_dir=va_dir,
        lexical_index_dir=lex_dir,
    )
    assert mv["success"] is True
    assert mv["deduplicated"] == 1
    assert len(list_library(store, m_path, scope_type="conversation", scope_id=conv_solo)["documents"]) == 0
    assert len(list_library(store, m_path, scope_type="workspace", scope_id=ws_a)["documents"]) == 1

    # BM25S reflects moved ownership & source preview still resolves u2 by file_id
    bm_solo = retrieve_bm25_chunks("Kubernetes", vector_store=store, index_dir=lex_dir, scope_type="conversation", scope_id=conv_solo)
    bm_work = retrieve_bm25_chunks("Kubernetes", vector_store=store, index_dir=lex_dir, scope_type="workspace", scope_id=ws_a)
    assert bm_solo["results"] == []
    assert len(bm_work["results"]) == 1
    assert resolve_source_file({"file_id": u2["file_id"], "file_name": "k8s.txt"}, upload_dir=up_dir, manifest_path=m_path)["success"] is True

    # Reprocess preserves ownership
    rep = reprocess_document(
        u2["file_id"],
        embedding_service=embedder,
        vector_store=store,
        manifest_path=m_path,
        lexical_index_dir=lex_dir,
    )
    assert rep["success"] is True

    # Reset clears vectors & docs while preserving workspace registry
    rst = reset_library(
        vector_store=store,
        upload_dir=up_dir,
        manifest_path=m_path,
        visual_analysis_dir=va_dir,
        lexical_index_dir=lex_dir,
    )
    assert rst["success"] is True
    assert store.count() == 0
    assert len(list_workspaces(w_path)) == 1
