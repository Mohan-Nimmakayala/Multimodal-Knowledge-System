import json
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from src.indexing.embedding_service import EmbeddingService
from src.indexing.vector_store import VectorStore
from src.services.knowledge_service import index_file
from src.services.library_service import (
    list_library,
    remove_document,
    reset_library,
    upload_and_index_file,
)

SAMPLE_DIR = Path(__file__).resolve().parent.parent / "sample_data"


@pytest.fixture(scope="module")
def shared_embedder():
    return EmbeddingService()


def _make_env(tmp_path):
    return {
        "store": VectorStore(persist_dir=tmp_path / "chroma", collection_name="lib_test"),
        "upload_dir": tmp_path / "uploads",
        "manifest_path": tmp_path / "library_manifest.json",
    }


def test_same_filename_different_content_coexist_with_unique_ids(tmp_path, shared_embedder):
    env = _make_env(tmp_path)

    r1 = upload_and_index_file(
        "notes.txt",
        b"First version of notes covering onboarding deadlines.",
        embedding_service=shared_embedder,
        vector_store=env["store"],
        upload_dir=env["upload_dir"],
        manifest_path=env["manifest_path"],
    )
    r2 = upload_and_index_file(
        "notes.txt",
        b"Second completely different notes covering badge access.",
        embedding_service=shared_embedder,
        vector_store=env["store"],
        upload_dir=env["upload_dir"],
        manifest_path=env["manifest_path"],
    )

    assert r1["success"] is True and r1["status"] == "indexed"
    assert r2["success"] is True and r2["status"] == "indexed"
    assert r1["file_id"] != r2["file_id"]

    lib = list_library(vector_store=env["store"], manifest_path=env["manifest_path"])
    assert lib["total_documents"] == 2
    assert env["store"].count() == 2

    manifest_data = json.loads(env["manifest_path"].read_text(encoding="utf-8"))
    assert len(manifest_data["documents"]) == 2


def test_identical_content_detected_and_not_duplicated(tmp_path, shared_embedder):
    env = _make_env(tmp_path)
    payload = (SAMPLE_DIR / "sample_notes.txt").read_bytes()

    first = upload_and_index_file(
        "sample_notes.txt",
        payload,
        embedding_service=shared_embedder,
        vector_store=env["store"],
        upload_dir=env["upload_dir"],
        manifest_path=env["manifest_path"],
    )
    second = upload_and_index_file(
        "renamed_copy.txt",
        payload,
        embedding_service=shared_embedder,
        vector_store=env["store"],
        upload_dir=env["upload_dir"],
        manifest_path=env["manifest_path"],
    )

    assert first["status"] == "indexed"
    assert second["status"] == "already_exists"
    assert second["file_id"] == first["file_id"]
    assert env["store"].count() == first["vectors_stored"]


def test_listing_includes_preexisting_and_managed_documents(tmp_path, shared_embedder):
    env = _make_env(tmp_path)

    # Pre-existing direct index (without manifest entry)
    index_file(
        "sample_policy.pdf",
        (SAMPLE_DIR / "sample_policy.pdf").read_bytes(),
        embedding_service=shared_embedder,
        vector_store=env["store"],
    )
    # Managed upload
    upload_and_index_file(
        "sample_guide.docx",
        (SAMPLE_DIR / "sample_guide.docx").read_bytes(),
        embedding_service=shared_embedder,
        vector_store=env["store"],
        upload_dir=env["upload_dir"],
        manifest_path=env["manifest_path"],
    )

    lib = list_library(vector_store=env["store"], manifest_path=env["manifest_path"])
    assert lib["total_documents"] == 2
    by_name = {d["file_name"]: d for d in lib["documents"]}
    assert by_name["sample_policy.pdf"]["managed"] is False
    assert by_name["sample_guide.docx"]["managed"] is True


def test_individual_deletion_and_failure_safety(tmp_path, shared_embedder):
    env = _make_env(tmp_path)
    r1 = upload_and_index_file(
        "doc_a.txt",
        b"Document A content.",
        embedding_service=shared_embedder,
        vector_store=env["store"],
        upload_dir=env["upload_dir"],
        manifest_path=env["manifest_path"],
    )
    r2 = upload_and_index_file(
        "doc_b.txt",
        b"Document B content.",
        embedding_service=shared_embedder,
        vector_store=env["store"],
        upload_dir=env["upload_dir"],
        manifest_path=env["manifest_path"],
    )

    # Simulate vector deletion failure -> source file & manifest must remain intact
    failing_store = MagicMock()
    failing_store.get_by_file_id.return_value = {"ids": ["id1"]}
    failing_store.delete_by_file_id.side_effect = RuntimeError("Chroma delete failed")

    fail_res = remove_document(
        r1["file_id"],
        vector_store=failing_store,
        upload_dir=env["upload_dir"],
        manifest_path=env["manifest_path"],
    )
    assert fail_res["success"] is False
    manifest_after_fail = json.loads(env["manifest_path"].read_text(encoding="utf-8"))
    assert r1["file_id"] in manifest_after_fail["documents"]
    assert Path(manifest_after_fail["documents"][r1["file_id"]]["stored_path"]).is_file()

    # Now perform real deletion of r1
    del_res = remove_document(
        r1["file_id"],
        vector_store=env["store"],
        upload_dir=env["upload_dir"],
        manifest_path=env["manifest_path"],
    )
    assert del_res["success"] is True
    assert del_res["vectors_removed"] == 1
    assert env["store"].count() == 1

    lib = list_library(vector_store=env["store"], manifest_path=env["manifest_path"])
    assert [d["file_id"] for d in lib["documents"]] == [r2["file_id"]]


def test_reset_library_clears_managed_data_and_preserves_sample_data(tmp_path, shared_embedder):
    env = _make_env(tmp_path)
    env["upload_dir"].mkdir(parents=True, exist_ok=True)
    (env["upload_dir"] / ".gitkeep").write_text("", encoding="utf-8")

    upload_and_index_file(
        "sample_notice.png",
        (SAMPLE_DIR / "sample_notice.png").read_bytes(),
        embedding_service=shared_embedder,
        vector_store=env["store"],
        upload_dir=env["upload_dir"],
        manifest_path=env["manifest_path"],
    )
    assert env["store"].count() == 1

    reset_res = reset_library(
        vector_store=env["store"],
        upload_dir=env["upload_dir"],
        manifest_path=env["manifest_path"],
    )
    assert reset_res["success"] is True
    assert reset_res["vectors_removed"] == 1
    assert reset_res["files_removed"] == 1
    assert env["store"].count() == 0
    assert (env["upload_dir"] / ".gitkeep").is_file()
    assert (SAMPLE_DIR / "sample_notice.png").is_file()
