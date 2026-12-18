import json
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

from backend.api.dependencies.runtime import get_embedding_service
from backend.api.main import create_app
from config import Config
from src.indexing.embedding_service import EmbeddingService
from src.indexing.vector_store import VectorStore
from src.qa.answer_generator import AnswerGenerator, INSUFFICIENT_EVIDENCE_MESSAGE
from src.retrieval.hybrid_retriever import retrieve_hybrid_chunks
from src.retrieval.lexical_retriever import LexicalIndex, retrieve_bm25_chunks
from src.retrieval.retriever import retrieve_relevant_chunks
from src.services.library_service import list_library, remove_document, reset_library, upload_and_index_file
from src.services.question_service import answer_question
from src.services.workspace_service import create_workspace


def test_chunk_persistence_restart_and_unavailable_status(tmp_path):
    w_path = tmp_path / "ws.json"
    m_path = tmp_path / "lib.json"
    up_dir = tmp_path / "uploads"
    va_dir = tmp_path / "va"
    lex_dir = tmp_path / "lex"
    chroma_dir = tmp_path / "chroma"
    embedder = EmbeddingService()
    store = VectorStore(persist_dir=chroma_dir, collection_name="persist_test")

    ws_id = create_workspace("Java", manifest_path=w_path)["workspace"]["workspace_id"]
    content = (
        "Java Generics enable parameterized types at compile time.\n\n"
        + ("Additional Java interview notes on collections and concurrency.\n\n" * 20)
    ).encode("utf-8")

    up = upload_and_index_file(
        "java_notes.txt",
        content,
        embedding_service=embedder,
        vector_store=store,
        upload_dir=up_dir,
        manifest_path=m_path,
        visual_analysis_dir=va_dir,
        lexical_index_dir=lex_dir,
        workspace_id=ws_id,
        workspace_manifest_path=w_path,
    )
    assert up["success"] is True
    fid = up["file_id"]
    expected_chunks = up["chunks_created"]
    assert expected_chunks >= 1

    # Verify ChromaDB & BM25S independently
    chroma_ids = store.get_by_file_id(fid).get("ids") or []
    assert len(chroma_ids) == expected_chunks

    lex = LexicalIndex(index_dir=lex_dir)
    lex.sync_with_store(store)
    bm25_recs = [r for r in lex.records if (r.get("metadata") or {}).get("file_id") == fid]
    assert len(bm25_recs) == expected_chunks

    # Verify manifest SoT fields
    manifest = json.loads(m_path.read_text(encoding="utf-8"))
    assert manifest["documents"][fid]["chunk_count"] == expected_chunks
    assert manifest["documents"][fid]["chroma_chunk_count"] == expected_chunks
    assert manifest["documents"][fid]["index_status"] == "indexed"
    assert manifest["documents"][fid]["indexed_at"]

    # Repeated upload does not duplicate chunks
    dup = upload_and_index_file(
        "java_notes.txt",
        content,
        embedding_service=embedder,
        vector_store=store,
        upload_dir=up_dir,
        manifest_path=m_path,
        visual_analysis_dir=va_dir,
        lexical_index_dir=lex_dir,
        workspace_id=ws_id,
        workspace_manifest_path=w_path,
    )
    assert dup["status"] == "already_exists"
    assert len(store.get_by_file_id(fid).get("ids") or []) == expected_chunks

    # Simulated restart: fresh VectorStore & list_library read same persisted counts
    store_restarted = VectorStore(persist_dir=chroma_dir, collection_name="persist_test")
    listed = list_library(
        vector_store=store_restarted,
        manifest_path=m_path,
        scope_type="workspace",
        scope_id=ws_id,
    )
    assert listed["total_documents"] == 1
    assert listed["documents"][0]["chunk_count"] == expected_chunks
    assert listed["documents"][0]["index_status"] == "indexed"

    # Deletion removes chunks from ChromaDB, BM25S, and manifest
    rm = remove_document(
        fid,
        vector_store=store_restarted,
        upload_dir=up_dir,
        manifest_path=m_path,
        visual_analysis_dir=va_dir,
        lexical_index_dir=lex_dir,
    )
    assert rm["success"] is True
    assert store_restarted.get_by_file_id(fid).get("ids") == []
    assert list_library(vector_store=store_restarted, manifest_path=m_path, scope_type="workspace", scope_id=ws_id)["documents"] == []

    # Manifest-only entry with missing vectors must NOT falsely report 0 + indexed
    m_path.write_text(
        json.dumps(
            {
                "documents": {
                    "orphan_1": {
                        "file_id": "orphan_1",
                        "file_name": "orphan.txt",
                        "file_type": "txt",
                        "scope_type": "workspace",
                        "scope_id": ws_id,
                        "workspace_id": ws_id,
                        "index_status": "indexed",
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    listed_orphan = list_library(vector_store=store_restarted, manifest_path=m_path, scope_type="workspace", scope_id=ws_id)
    assert listed_orphan["total_documents"] == 1
    assert listed_orphan["documents"][0]["chunk_count"] is None
    assert listed_orphan["documents"][0]["index_status"] == "unavailable"

    # Reset removes everything
    rst = reset_library(
        vector_store=store_restarted,
        upload_dir=up_dir,
        manifest_path=m_path,
        visual_analysis_dir=va_dir,
        lexical_index_dir=lex_dir,
        scope_type="workspace",
        scope_id=ws_id,
    )
    assert rst["success"] is True
    assert list_library(vector_store=store_restarted, manifest_path=m_path, scope_type="workspace", scope_id=ws_id)["documents"] == []


def test_servlet_jsp_retrieval_positive_and_negative_abstention(tmp_path, monkeypatch):
    data_dir = tmp_path / "data"
    monkeypatch.setattr(Config, "APP_PROFILE", "local")
    monkeypatch.setattr(Config, "DATA_DIR", data_dir)
    monkeypatch.setattr(Config, "UPLOAD_DIR", data_dir / "uploads")
    monkeypatch.setattr(Config, "DOCUMENT_VERSIONS_DIR", data_dir / "document_versions")
    monkeypatch.setattr(Config, "CHROMA_PERSIST_DIR", data_dir / "vector_store")
    monkeypatch.setattr(Config, "CHROMA_COLLECTION_NAME", "servlet_jsp_test")
    monkeypatch.setattr(Config, "VISUAL_ANALYSIS_DIR", data_dir / "visual_analysis")
    monkeypatch.setattr(Config, "LEXICAL_INDEX_DIR", data_dir / "lexical_index")
    monkeypatch.setattr(Config, "LIBRARY_MANIFEST_PATH", data_dir / "library_manifest.json")
    monkeypatch.setattr(Config, "WORKSPACE_MANIFEST_PATH", data_dir / "workspace_manifest.json")
    monkeypatch.setattr(Config, "CONVERSATIONS_DIR", data_dir / "conversations")
    monkeypatch.setattr(Config, "RERANKER_ENABLED", False)
    monkeypatch.setattr(Config, "GRAPH_RETRIEVAL_ENABLED", False)
    monkeypatch.setattr(Config, "AGENTIC_RAG_ENABLED", False)

    embedder = EmbeddingService()
    app = create_app()
    app.dependency_overrides[get_embedding_service] = lambda: embedder

    with TestClient(app) as client:
        ws_pos = client.post("/api/workspaces", json={"name": "WebJava"}).json()["workspace"]["workspace_id"]
        ws_neg = client.post("/api/workspaces", json={"name": "CoreJava"}).json()["workspace"]["workspace_id"]

        servlet_doc = (
            "Difference between Servlets and JSP (JavaServer Pages):\n"
            "1. A Servlet is a Java class (extending HttpServlet) that handles HTTP requests and responses.\n"
            "2. JSP is an HTML-centric page with embedded Java that the Servlet container compiles into a Servlet.\n"
            "3. Servlets are ideal for controller/business logic; JSP is suited for presentation views."
        )
        core_doc = "Java Generics enforce compile-time type safety and eliminate explicit casts."

        up_pos = client.post(
            "/api/documents/upload",
            files=[("files", ("servlets_jsp.txt", servlet_doc.encode("utf-8"), "text/plain"))],
            data={"workspace_id": ws_pos},
        )
        assert up_pos.status_code == 200 and up_pos.json()["succeeded"] == 1

        up_neg = client.post(
            "/api/documents/upload",
            files=[("files", ("core_java.txt", core_doc.encode("utf-8"), "text/plain"))],
            data={"workspace_id": ws_neg},
        )
        assert up_neg.status_code == 200 and up_neg.json()["succeeded"] == 1

        # Verify dense, BM25, and hybrid retrieval all find the Servlet/JSP passage in ws_pos
        store = VectorStore(persist_dir=data_dir / "vector_store", collection_name="servlet_jsp_test")
        q = "what is the differences between servlets and jsp?"
        d_res = retrieve_relevant_chunks(q, embedding_service=embedder, vector_store=store, scope_type="workspace", scope_id=ws_pos)
        b_res = retrieve_bm25_chunks(q, vector_store=store, index_dir=data_dir / "lexical_index", scope_type="workspace", scope_id=ws_pos)
        h_res = retrieve_hybrid_chunks(q, mode="hybrid", embedding_service=embedder, vector_store=store, lexical_index_dir=data_dir / "lexical_index", scope_type="workspace", scope_id=ws_pos, rerank=False)
        assert len(d_res["results"]) >= 1
        assert len(b_res["results"]) >= 1
        assert len(h_res["results"]) >= 1

        # Positive QA with mocked LLM -> grounded [C1] answer
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.raise_for_status.return_value = None
        mock_resp.json.return_value = {
            "choices": [{"message": {"content": "Servlets are Java classes handling HTTP requests, while JSP is HTML-centric and compiles into a Servlet [C1]."}}]
        }
        with patch("src.qa.answer_generator.requests.post", return_value=mock_resp):
            monkeypatch.setattr(Config, "GEMINI_API_KEY", "test-key")
            r_pos = client.post("/api/chat/ask", json={"question": q, "workspace_id": ws_pos})
        assert r_pos.status_code == 200
        assert r_pos.json()["answer_mode"] == "llm_generated"
        assert len(r_pos.json()["citations"]) == 1

        # Negative QA in ws_neg (no Servlet/JSP content) -> abstains cleanly
        r_neg = client.post("/api/chat/ask", json={"question": q, "workspace_id": ws_neg})
        assert r_neg.status_code == 200
        assert r_neg.json()["answer_mode"] == "insufficient_evidence"
        assert r_neg.json()["answer"] == INSUFFICIENT_EVIDENCE_MESSAGE
