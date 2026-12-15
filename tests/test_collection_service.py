from src.indexing.embedding_service import EmbeddingService
from src.indexing.vector_store import VectorStore
from src.services.collection_service import (
    create_collection,
    delete_collection,
    list_collections,
    rename_collection,
    validate_collection_scope,
)
from src.services.library_service import upload_and_index_file
from src.services.workspace_service import DEFAULT_COLLECTION_ID, create_workspace, delete_workspace


def test_collection_crud_ownership_and_safe_deletion(tmp_path):
    w_path = tmp_path / "ws.json"
    m_path = tmp_path / "lib.json"
    up_dir = tmp_path / "uploads"
    va_dir = tmp_path / "va"
    lex_dir = tmp_path / "lex"
    store = VectorStore(persist_dir=tmp_path / "chroma", collection_name="col_test")
    embedder = EmbeddingService()

    ws = create_workspace("Work", manifest_path=w_path)["workspace"]
    ws_id = ws["workspace_id"]

    c_res = create_collection(ws_id, "Architecture", manifest_path=w_path)
    assert c_res["success"] is True
    col_id = c_res["collection"]["collection_id"]

    assert create_collection(ws_id, "architecture", manifest_path=w_path)["success"] is False
    assert rename_collection(col_id, "System Architecture", manifest_path=w_path)["success"] is True
    assert validate_collection_scope(ws_id, col_id, manifest_path=w_path)[0] is True
    assert validate_collection_scope(ws_id, DEFAULT_COLLECTION_ID, manifest_path=w_path)[0] is False

    # Upload a doc -> collection cannot be deleted while non-empty
    up = upload_and_index_file(
        "arch.txt",
        b"System architecture overview.",
        embedding_service=embedder,
        vector_store=store,
        upload_dir=up_dir,
        manifest_path=m_path,
        visual_analysis_dir=va_dir,
        lexical_index_dir=lex_dir,
        workspace_id=ws_id,
        collection_id=col_id,
        workspace_manifest_path=w_path,
    )
    assert up["success"] is True
    assert delete_collection(col_id, vector_store=store, library_manifest_path=m_path, workspace_manifest_path=w_path)["success"] is False

    # Empty collection can be deleted, then empty workspace can be deleted
    c2 = create_collection(ws_id, "EmptyCol", manifest_path=w_path)["collection"]
    assert delete_collection(c2["collection_id"], vector_store=store, library_manifest_path=m_path, workspace_manifest_path=w_path)["success"] is True
    assert len(list_collections(ws_id, manifest_path=w_path)) == 1
    assert delete_collection(DEFAULT_COLLECTION_ID, vector_store=store, library_manifest_path=m_path, workspace_manifest_path=w_path)["success"] is False
    assert delete_workspace(ws_id, manifest_path=w_path)["success"] is False
