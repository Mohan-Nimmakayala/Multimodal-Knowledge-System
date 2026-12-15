import json

from src.indexing.embedding_service import EmbeddingService
from src.indexing.vector_store import VectorStore
from src.services.workspace_service import (
    DEFAULT_COLLECTION_ID,
    DEFAULT_WORKSPACE_ID,
    migrate_legacy_data,
)


def test_legacy_migration_assigns_defaults_and_is_idempotent(tmp_path):
    w_path = tmp_path / "ws.json"
    m_path = tmp_path / "lib.json"
    store = VectorStore(persist_dir=tmp_path / "chroma", collection_name="mig_test")
    embedder = EmbeddingService()

    # Create 1 managed legacy entry (no workspace_id/collection_id) and 1 unmanaged legacy chunk
    v_managed, v_unmanaged = embedder.embed_texts(["Managed legacy text", "Unmanaged sample text"])
    store.upsert_chunks(
        [
            {
                "id": "m1_u0_c0",
                "text": "Managed legacy text",
                "metadata": {
                    "chunk_id": "m1_u0_c0",
                    "file_id": "m1",
                    "file_name": "m1.txt",
                    "file_type": "txt",
                    "source_type": "txt_document",
                    "unit_index": 0,
                    "chunk_index": 0,
                },
            },
            {
                "id": "unm_u0_c0",
                "text": "Unmanaged sample text",
                "metadata": {
                    "chunk_id": "unm_u0_c0",
                    "file_name": "sample.txt",
                    "file_type": "txt",
                    "source_type": "txt_document",
                    "unit_index": 0,
                    "chunk_index": 0,
                },
            },
        ],
        [v_managed, v_unmanaged],
    )
    m_path.write_text(
        json.dumps({"documents": {"m1": {"file_id": "m1", "file_name": "m1.txt"}}}),
        encoding="utf-8",
    )

    res1 = migrate_legacy_data(
        vector_store=store,
        library_manifest_path=m_path,
        workspace_manifest_path=w_path,
    )
    assert res1["success"] is True
    assert res1["manifest_updated"] == 1
    assert res1["chroma_updated"] == 2

    # Second run is strictly idempotent
    res2 = migrate_legacy_data(
        vector_store=store,
        library_manifest_path=m_path,
        workspace_manifest_path=w_path,
    )
    assert res2["manifest_updated"] == 0
    assert res2["chroma_updated"] == 0

    recs = store.get_by_ids(["m1_u0_c0", "unm_u0_c0"])
    assert recs["metadatas"][0]["workspace_id"] == DEFAULT_WORKSPACE_ID
    assert recs["metadatas"][1]["collection_id"] == DEFAULT_COLLECTION_ID
    assert recs["metadatas"][1]["legacy_unmanaged"] is True
