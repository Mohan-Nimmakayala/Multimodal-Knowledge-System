import json
from pathlib import Path

from src.indexing.embedding_service import EmbeddingService
from src.indexing.vector_store import VectorStore
from src.retrieval.hybrid_retriever import retrieve_hybrid_chunks
from src.services.library_service import list_library
from src.services.migration_service import migrate_to_phase4
from src.services.source_preview_service import resolve_source_file


def test_phase4_migration_preserves_workspaces_conversations_docs_and_is_idempotent(tmp_path):
    data_dir = tmp_path / "data"
    ws_path = data_dir / "workspace_manifest.json"
    lib_path = data_dir / "library_manifest.json"
    conv_dir = data_dir / "conversations"
    upload_dir = data_dir / "uploads"
    lex_dir = data_dir / "lexical_index"
    data_dir.mkdir(parents=True, exist_ok=True)
    conv_dir.mkdir(parents=True, exist_ok=True)
    upload_dir.mkdir(parents=True, exist_ok=True)

    embedder = EmbeddingService()
    store = VectorStore(persist_dir=data_dir / "vector_store", collection_name="mig_p4_test")

    # 1. Legacy Stage 14 workspace manifest with 2 workspaces and 3 collections
    ws_path.write_text(
        json.dumps(
            {
                "schema_version": "stage14_v1",
                "migrated_stages": ["stage14_v1"],
                "workspaces": {
                    "ws_prog": {"workspace_id": "ws_prog", "name": "Programming", "is_default": True},
                    "ws_proj": {"workspace_id": "ws_proj", "name": "Projects", "is_default": False},
                },
                "collections": {
                    "col_java": {"collection_id": "col_java", "workspace_id": "ws_prog", "name": "Java"},
                    "col_py": {"collection_id": "col_py", "workspace_id": "ws_prog", "name": "Python"},
                    "col_cc": {"collection_id": "col_cc", "workspace_id": "ws_proj", "name": "CloudCost"},
                },
            }
        ),
        encoding="utf-8",
    )

    # 2. Legacy conversations (1 workspace-scoped with collection_id, 1 standalone with no workspace)
    (conv_dir / "conv_java_1.json").write_text(
        json.dumps(
            {
                "conversation_id": "conv_java_1",
                "title": "explain generics in java.",
                "created_at": "2026-12-15T06:00:00+00:00",
                "updated_at": "2026-12-15T06:05:00+00:00",
                "workspace_id": "ws_prog",
                "collection_id": "col_java",
                "scope_type": "collection",
                "messages": [{"message_id": "m1", "role": "user", "content": "explain generics in java."}],
            }
        ),
        encoding="utf-8",
    )
    (conv_dir / "conv_solo_legacy.json").write_text(
        json.dumps(
            {
                "conversation_id": "conv_solo_legacy",
                "title": "Unscoped Chat",
                "workspace_id": None,
                "collection_id": None,
                "messages": [{"message_id": "m2", "role": "user", "content": "hello"}],
            }
        ),
        encoding="utf-8",
    )

    # 3. Legacy documents across col_java, col_py, plus 1 ambiguous unscoped doc
    f_java = upload_dir / "doc_java_notes.txt"
    f_java.write_text("Java generics ensure compile-time type safety.", encoding="utf-8")
    f_py = upload_dir / "doc_py_notes.txt"
    f_py.write_text("Python asyncio uses event loops.", encoding="utf-8")
    f_amb = upload_dir / "doc_amb_notes.txt"
    f_amb.write_text("Ambiguous legacy note.", encoding="utf-8")

    lib_path.write_text(
        json.dumps(
            {
                "documents": {
                    "doc_java": {
                        "file_id": "doc_java",
                        "file_name": "notes.txt",
                        "file_type": "txt",
                        "workspace_id": "ws_prog",
                        "collection_id": "col_java",
                        "stored_path": str(f_java),
                    },
                    "doc_py": {
                        "file_id": "doc_py",
                        "file_name": "notes.txt",
                        "file_type": "txt",
                        "workspace_id": "ws_prog",
                        "collection_id": "col_py",
                        "stored_path": str(f_py),
                    },
                    "doc_amb": {
                        "file_id": "doc_amb",
                        "file_name": "amb.txt",
                        "file_type": "txt",
                        "stored_path": str(f_amb),
                    },
                }
            }
        ),
        encoding="utf-8",
    )

    vecs = embedder.embed_texts(
        [
            "Java generics ensure compile-time type safety.",
            "Python asyncio uses event loops.",
            "Ambiguous legacy note.",
        ]
    )
    store.upsert_chunks(
        [
            {
                "id": "doc_java_c0",
                "text": "Java generics ensure compile-time type safety.",
                "metadata": {
                    "chunk_id": "doc_java_c0",
                    "file_id": "doc_java",
                    "file_name": "notes.txt",
                    "file_type": "txt",
                    "workspace_id": "ws_prog",
                    "collection_id": "col_java",
                    "is_current_version": True,
                },
            },
            {
                "id": "doc_py_c0",
                "text": "Python asyncio uses event loops.",
                "metadata": {
                    "chunk_id": "doc_py_c0",
                    "file_id": "doc_py",
                    "file_name": "notes.txt",
                    "file_type": "txt",
                    "workspace_id": "ws_prog",
                    "collection_id": "col_py",
                    "is_current_version": True,
                },
            },
            {
                "id": "doc_amb_c0",
                "text": "Ambiguous legacy note.",
                "metadata": {
                    "chunk_id": "doc_amb_c0",
                    "file_id": "doc_amb",
                    "file_name": "amb.txt",
                    "file_type": "txt",
                    "is_current_version": True,
                },
            },
        ],
        vecs,
    )

    res1 = migrate_to_phase4(
        workspace_manifest_path=ws_path,
        library_manifest_path=lib_path,
        conversations_dir=conv_dir,
        lexical_index_dir=lex_dir,
        vector_store=store,
    )
    assert res1["success"] is True
    assert res1["migrated"] is True
    assert res1["workspaces_preserved"] == 2
    assert res1["conversations_migrated"] == 2
    assert res1["documents_migrated"] == 2
    assert res1["ambiguous_documents"] == ["doc_amb"]
    assert Path(res1["backup_dir"]).is_dir()

    # Verify workspace manifest removed collections & preserved workspaces
    new_ws = json.loads(ws_path.read_text(encoding="utf-8"))
    assert new_ws["schema_version"] == "phase4_v1"
    assert "collections" not in new_ws
    assert set(new_ws["workspaces"].keys()) == {"ws_prog", "ws_proj"}

    # Verify conversations migrated without losing titles/messages
    c_java = json.loads((conv_dir / "conv_java_1.json").read_text(encoding="utf-8"))
    assert c_java["title"] == "explain generics in java."
    assert c_java["workspace_id"] == "ws_prog"
    assert c_java["scope_type"] == "workspace"
    assert c_java["scope_id"] == "ws_prog"
    assert "collection_id" not in c_java
    assert len(c_java["messages"]) == 1

    c_solo = json.loads((conv_dir / "conv_solo_legacy.json").read_text(encoding="utf-8"))
    assert c_solo["workspace_id"] is None
    assert c_solo["scope_type"] == "conversation"
    assert c_solo["scope_id"] == "conv_solo_legacy"

    # Both Java & Python docs merged into ws_prog shared library without overwriting
    listed = list_library(vector_store=store, manifest_path=lib_path, scope_type="workspace", scope_id="ws_prog")
    assert {d["file_id"] for d in listed["documents"]} == {"doc_java", "doc_py"}

    # Source preview still resolves original files
    prev = resolve_source_file({"file_id": "doc_java"}, upload_dir=upload_dir, manifest_path=lib_path)
    assert prev["success"] is True

    # Retrieval works under workspace scope after migration
    ret = retrieve_hybrid_chunks(
        "compile-time type safety",
        mode="hybrid",
        embedding_service=embedder,
        vector_store=store,
        lexical_index_dir=lex_dir,
        scope_type="workspace",
        scope_id="ws_prog",
        rerank=False,
        query_refinement=False,
    )
    assert any(r["file_id"] == "doc_java" for r in ret["results"])

    # Second run is strictly idempotent
    res2 = migrate_to_phase4(
        workspace_manifest_path=ws_path,
        library_manifest_path=lib_path,
        conversations_dir=conv_dir,
        lexical_index_dir=lex_dir,
        vector_store=store,
    )
    assert res2["success"] is True
    assert res2["already_migrated"] is True
    assert res2["documents_migrated"] == 0
    assert res2["chroma_chunks_updated"] == 0
