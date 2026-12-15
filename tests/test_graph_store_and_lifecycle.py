from src.indexing.embedding_service import EmbeddingService
from src.indexing.vector_store import VectorStore
from src.knowledge_graph.graph_builder import build_graph_batch, inspect_graph_build
from src.knowledge_graph.graph_store import GraphStore
from src.services.collection_service import create_collection
from src.services.library_service import upload_and_index_file
from src.services.workspace_service import create_workspace


def test_graph_store_dedup_scope_isolation_incremental_and_retry(tmp_path):
    w_path = tmp_path / "ws.json"
    m_path = tmp_path / "lib.json"
    up_dir = tmp_path / "uploads"
    va_dir = tmp_path / "va"
    lex_dir = tmp_path / "lex"
    store = VectorStore(persist_dir=tmp_path / "chroma", collection_name="kg_test")
    gstore = GraphStore(db_path=tmp_path / "graph.db")
    embedder = EmbeddingService()

    assert gstore.integrity_check() is True

    ws_a = create_workspace("WS A", manifest_path=w_path)["workspace"]["workspace_id"]
    ws_b = create_workspace("WS B", manifest_path=w_path)["workspace"]["workspace_id"]
    col_a = create_collection(ws_a, "Col A", manifest_path=w_path)["collection"]["collection_id"]
    col_b = create_collection(ws_b, "Col B", manifest_path=w_path)["collection"]["collection_id"]

    u_a = upload_and_index_file(
        "doc_a.txt",
        b"Java supports Object-Oriented Programming across enterprise systems.",
        embedding_service=embedder,
        vector_store=store,
        upload_dir=up_dir,
        manifest_path=m_path,
        visual_analysis_dir=va_dir,
        lexical_index_dir=lex_dir,
        workspace_id=ws_a,
        collection_id=col_a,
        workspace_manifest_path=w_path,
    )
    u_b = upload_and_index_file(
        "doc_b.txt",
        b"Java supports Object-Oriented Programming in Workspace B.",
        embedding_service=embedder,
        vector_store=store,
        upload_dir=up_dir,
        manifest_path=m_path,
        visual_analysis_dir=va_dir,
        lexical_index_dir=lex_dir,
        workspace_id=ws_b,
        collection_id=col_b,
        workspace_manifest_path=w_path,
    )

    dry = inspect_graph_build(vector_store=store, graph_store=gstore)
    assert dry["pending_total"] == 2

    def _mock_llm(text):
        if "Workspace B" in text:
            ev = "Java supports Object-Oriented Programming in Workspace B."
        else:
            ev = "Java supports Object-Oriented Programming across enterprise systems."
        return {
            "entities": [
                {"name": "Java", "entity_type": "Programming Language", "mention": "Java"},
                {"name": "Object-Oriented Programming", "entity_type": "Concept", "mention": "Object-Oriented Programming"},
            ],
            "relationships": [
                {
                    "subject": "Java",
                    "predicate": "SUPPORTS",
                    "object": "Object-Oriented Programming",
                    "object_kind": "entity",
                    "evidence": ev,
                }
            ],
        }

    # Build batch of 1 -> resumable
    b1 = build_graph_batch(vector_store=store, graph_store=gstore, max_chunks=1, llm_caller=_mock_llm)
    assert b1["chunks_succeeded"] == 1 and b1["remaining_pending"] == 1
    b2 = build_graph_batch(vector_store=store, graph_store=gstore, max_chunks=5, llm_caller=_mock_llm)
    assert b2["chunks_succeeded"] == 1 and b2["remaining_pending"] == 0

    # Same fact deduplicated globally (1 fact, 2 evidence records), isolated per workspace!
    assert gstore.get_scoped_stats()["facts"] == 1
    assert gstore.get_scoped_stats()["evidence"] == 2
    assert len(gstore.list_scoped_relationships(workspace_id=ws_a)) == 1
    assert gstore.list_scoped_relationships(workspace_id=ws_a)[0]["file_id"] == u_a["file_id"]
    assert len(gstore.list_scoped_relationships(workspace_id=ws_b)) == 1
    assert gstore.list_scoped_relationships(workspace_id=ws_b)[0]["file_id"] == u_b["file_id"]

    # Version deactivation excludes from current stats; deletion cleans up u_a while preserving shared fact for u_b
    gstore.set_version_current_status(u_a["file_id"], "v1_initial", is_current=False)
    assert gstore.get_scoped_stats(workspace_id=ws_a)["facts"] == 0
    gstore.delete_document_graph_data(u_a["file_id"])
    assert gstore.get_scoped_stats()["facts"] == 1
    gstore.delete_document_graph_data(u_b["file_id"])
    assert gstore.get_scoped_stats()["facts"] == 0
    assert gstore.integrity_check() is True
