from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from backend.api.main import create_app
from config import Config


def _setup_local(monkeypatch, tmp_path: Path) -> Path:
    data_dir = tmp_path / "local_data"
    monkeypatch.setattr(Config, "APP_PROFILE", "local")
    monkeypatch.setattr(Config, "DATA_DIR", data_dir)
    monkeypatch.setattr(Config, "UPLOAD_DIR", data_dir / "uploads")
    monkeypatch.setattr(Config, "DOCUMENT_VERSIONS_DIR", data_dir / "document_versions")
    monkeypatch.setattr(Config, "VISUAL_ANALYSIS_DIR", data_dir / "visual_analysis")
    monkeypatch.setattr(Config, "CHROMA_PERSIST_DIR", data_dir / "vector_store")
    monkeypatch.setattr(Config, "LEXICAL_INDEX_DIR", data_dir / "lexical_index")
    monkeypatch.setattr(Config, "CONVERSATIONS_DIR", data_dir / "conversations")
    monkeypatch.setattr(Config, "WORKSPACE_MANIFEST_PATH", data_dir / "workspace_manifest.json")
    monkeypatch.setattr(Config, "LIBRARY_MANIFEST_PATH", data_dir / "library_manifest.json")
    return data_dir


class TestWorkspaceAPI:
    def test_workspace_crud_and_safe_deletion(self, monkeypatch, tmp_path):
        _setup_local(monkeypatch, tmp_path)
        app = create_app()
        with TestClient(app) as client:
            r_list = client.get("/api/workspaces")
            assert r_list.status_code == 200
            assert r_list.json()["workspaces"] == []

            assert client.post("/api/workspaces", json={"name": "   "}).status_code == 400

            r_create = client.post("/api/workspaces", json={"name": "Engineering"})
            assert r_create.status_code == 201
            ws_id = r_create.json()["workspace"]["workspace_id"]

            assert client.post("/api/workspaces", json={"name": "engineering"}).status_code == 409

            r_ren = client.patch(f"/api/workspaces/{ws_id}", json={"name": "Platform"})
            assert r_ren.status_code == 200
            assert r_ren.json()["workspace"]["workspace_id"] == ws_id
            assert r_ren.json()["workspace"]["name"] == "Platform"

            assert client.patch("/api/workspaces/ws_missing", json={"name": "X"}).status_code == 404
            assert client.patch("/api/workspaces/bad!id", json={"name": "X"}).status_code == 400

            # Workspace with a conversation cannot be deleted (409)
            r_conv = client.post("/api/conversations", json={"workspace_id": ws_id, "title": "Spec"})
            assert r_conv.status_code == 201
            conv_id = r_conv.json()["conversation"]["conversation_id"]
            assert client.delete(f"/api/workspaces/{ws_id}").status_code == 409

            # Delete conversation first, then workspace can be deleted (204)
            assert client.delete(f"/api/conversations/{conv_id}").status_code == 204
            assert client.delete(f"/api/workspaces/{ws_id}").status_code == 204
            assert client.delete(f"/api/workspaces/{ws_id}").status_code == 404

    def test_corrupted_workspace_manifest_returns_sanitized_500(self, monkeypatch, tmp_path):
        data_dir = _setup_local(monkeypatch, tmp_path)
        data_dir.mkdir(parents=True, exist_ok=True)
        (data_dir / "workspace_manifest.json").write_text("{broken json", encoding="utf-8")

        app = create_app()
        with TestClient(app) as client:
            r = client.get("/api/workspaces")
        assert r.status_code == 500
        assert str(tmp_path) not in r.text


class TestConversationAndMoveAPI:
    def test_standalone_and_workspace_conversations_and_move_flow(self, monkeypatch, tmp_path):
        _setup_local(monkeypatch, tmp_path)
        app = create_app()
        with TestClient(app) as client:
            # Create standalone conversation (no workspace required)
            r_solo = client.post("/api/conversations", json={"title": "Solo Note"})
            assert r_solo.status_code == 201
            solo_conv = r_solo.json()["conversation"]
            solo_id = solo_conv["conversation_id"]
            assert solo_conv["workspace_id"] is None
            assert solo_conv["scope_type"] == "conversation"
            assert solo_conv["scope_id"] == solo_id

            # Create workspace + workspace conversation
            ws_id = client.post("/api/workspaces", json={"name": "Work"}).json()["workspace"]["workspace_id"]
            r_ws_conv = client.post(
                "/api/conversations",
                json={"workspace_id": ws_id, "title": "Work Chat"},
            )
            assert r_ws_conv.status_code == 201
            ws_conv_id = r_ws_conv.json()["conversation"]["conversation_id"]

            # Query semantics: standalone vs workspace
            assert client.get("/api/conversations?scope=workspace").status_code == 400
            assert client.get(f"/api/conversations?scope=standalone&workspace_id={ws_id}").status_code == 400

            solo_list = client.get("/api/conversations?scope=standalone").json()["conversations"]
            assert [c["conversation_id"] for c in solo_list] == [solo_id]

            ws_list = client.get(f"/api/conversations?scope=workspace&workspace_id={ws_id}").json()["conversations"]
            assert [c["conversation_id"] for c in ws_list] == [ws_conv_id]

            # Upload a doc to standalone conversation, then move to workspace -> 409 unless transfer_documents=true
            r_up = client.post(
                "/api/documents/upload",
                files=[("files", ("solo.txt", b"Standalone doc content", "text/plain"))],
                data={"conversation_id": solo_id},
            )
            assert r_up.status_code == 200
            assert r_up.json()["succeeded"] == 1

            r_move_409 = client.post(
                f"/api/conversations/{solo_id}/move",
                json={"target_workspace_id": ws_id, "transfer_documents": False},
            )
            assert r_move_409.status_code == 409

            r_move_ok = client.post(
                f"/api/conversations/{solo_id}/move",
                json={"target_workspace_id": ws_id, "transfer_documents": True},
            )
            assert r_move_ok.status_code == 200
            assert r_move_ok.json()["conversation"]["workspace_id"] == ws_id
            assert r_move_ok.json()["conversation"]["scope_type"] == "workspace"

            # Doc is now in workspace library
            ws_docs = client.get(f"/api/documents?workspace_id={ws_id}").json()["documents"]
            assert len(ws_docs) == 1
            assert ws_docs[0]["file_name"] == "solo.txt"

            # Detach conversation back to standalone; workspace doc remains in workspace
            r_detach = client.post(
                f"/api/conversations/{solo_id}/move",
                json={"target_workspace_id": None},
            )
            assert r_detach.status_code == 200
            assert r_detach.json()["conversation"]["workspace_id"] is None
            assert r_detach.json()["conversation"]["scope_type"] == "conversation"
            assert client.get(f"/api/documents?workspace_id={ws_id}").json()["total_documents"] == 1
            assert client.get(f"/api/documents?conversation_id={solo_id}").json()["total_documents"] == 0

            # Removed /api/collections returns 404
            assert client.get("/api/collections").status_code == 404

    def test_reproduce_workspace_switching_and_canonical_conversation_scope(self, monkeypatch, tmp_path):
        _setup_local(monkeypatch, tmp_path)
        app = create_app()
        with TestClient(app) as client, patch(
            "backend.api.routers.chat.answer_question",
            return_value={
                "success": True,
                "answer": "Grounded answer",
                "answer_mode": "llm_generated",
                "evidence_sufficient": True,
                "citations": [],
                "warnings": [],
                "error": None,
            },
        ):
            ws_a = client.post("/api/workspaces", json={"name": "Workspace A"}).json()["workspace"]["workspace_id"]
            ws_b = client.post("/api/workspaces", json={"name": "Workspace B"}).json()["workspace"]["workspace_id"]

            # 1-3: Workspace A -> Conv A1 -> message
            r_a1 = client.post("/api/chat/ask", json={"question": "First A1", "workspace_id": ws_a})
            assert r_a1.status_code == 200
            conv_a1 = r_a1.json()["conversation_id"]

            # 4-6: Workspace B -> Conv B1 -> message
            r_b1 = client.post("/api/chat/ask", json={"question": "First B1", "workspace_id": ws_b})
            assert r_b1.status_code == 200
            conv_b1 = r_b1.json()["conversation_id"]

            # 7-11: Return to A -> load A1 -> canonical workspace_id is ws_a -> send follow-up
            detail_a1 = client.get(f"/api/conversations/{conv_a1}").json()
            assert detail_a1["workspace_id"] == ws_a

            r_a2 = client.post(
                "/api/chat/ask",
                json={"question": "what is the differences between servlets and jsp?", "conversation_id": conv_a1},
            )
            assert r_a2.status_code == 200
            assert len(client.get(f"/api/conversations/{conv_a1}").json()["messages"]) == 4

            # Repeat with B1
            r_b2 = client.post(
                "/api/chat/ask",
                json={"question": "Follow up B1", "conversation_id": conv_b1, "workspace_id": ws_b},
            )
            assert r_b2.status_code == 200

            # Conflicting workspace_id must be rejected cleanly with 409
            r_conflict = client.post(
                "/api/chat/ask",
                json={"question": "Conflict", "conversation_id": conv_a1, "workspace_id": ws_b},
            )
            assert r_conflict.status_code == 409

            # Standalone conversation from All chats -> works even after visiting a workspace
            r_solo = client.post("/api/chat/ask", json={"question": "Standalone question"})
            assert r_solo.status_code == 200
            solo_id = r_solo.json()["conversation_id"]
            assert client.get(f"/api/conversations/{solo_id}").json()["workspace_id"] is None
            assert client.post("/api/chat/ask", json={"question": "Standalone follow-up", "conversation_id": solo_id}).status_code == 200
