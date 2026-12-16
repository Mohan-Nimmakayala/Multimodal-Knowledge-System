from pathlib import Path

import pytest

from config import Config
from src.indexing.embedding_service import EmbeddingService
from src.indexing.vector_store import VectorStore
from src.qa.answer_generator import AnswerGenerator
from src.services.library_service import (
    list_library,
    remove_document,
    upload_and_index_file,
)
from src.services.question_service import answer_question

SAMPLE_DIR = Path(__file__).resolve().parent.parent / "sample_data"


@pytest.fixture(scope="module")
def shared_embedder():
    return EmbeddingService()


def test_long_multichunk_document_and_deletion_exclusion(tmp_path, shared_embedder):
    store = VectorStore(persist_dir=tmp_path / "chroma", collection_name="e2e_qa_col")
    upload_dir = tmp_path / "uploads"
    manifest_path = tmp_path / "manifest.json"

    paragraphs = [
        f"Paragraph {i}: The regional datacenter maintenance window occurs on Sunday "
        f"from 02:00 UTC to 04:00 UTC for cluster node NODE-{i:03d}."
        for i in range(1, 25)
    ]
    long_txt = "\n\n".join(paragraphs).encode("utf-8")

    up_long = upload_and_index_file(
        "maintenance_schedule.txt",
        long_txt,
        embedding_service=shared_embedder,
        vector_store=store,
        upload_dir=upload_dir,
        manifest_path=manifest_path,
    )
    assert up_long["success"] is True
    assert up_long["chunks_created"] > 1
    assert up_long["vectors_stored"] == up_long["chunks_created"]

    # Also upload sample PDF
    up_pdf = upload_and_index_file(
        "sample_policy.pdf",
        (SAMPLE_DIR / "sample_policy.pdf").read_bytes(),
        embedding_service=shared_embedder,
        vector_store=store,
        upload_dir=upload_dir,
        manifest_path=manifest_path,
    )
    assert up_pdf["success"] is True

    # Query long document
    qa_before = answer_question(
        "When does the regional datacenter maintenance window occur for NODE-020?",
        embedding_service=shared_embedder,
        vector_store=store,
        answer_generator=AnswerGenerator(provider="", api_key="", model=""),
    )
    assert qa_before["answer_mode"] == "generation_unavailable"
    assert qa_before["success"] is False
    assert any(c["file_name"] == "maintenance_schedule.txt" for c in qa_before["citations"])

    # Delete long document and verify subsequent queries do not retrieve it
    del_res = remove_document(
        up_long["file_id"],
        vector_store=store,
        upload_dir=upload_dir,
        manifest_path=manifest_path,
    )
    assert del_res["success"] is True

    qa_after = answer_question(
        "When does the regional datacenter maintenance window occur for NODE-020?",
        embedding_service=shared_embedder,
        vector_store=store,
        answer_generator=AnswerGenerator(provider="", api_key="", model=""),
    )
    assert all(
        c["file_name"] != "maintenance_schedule.txt" for c in qa_after["citations"]
    )
    lib = list_library(vector_store=store, manifest_path=manifest_path)
    assert lib["total_documents"] == 1
    assert lib["documents"][0]["file_name"] == "sample_policy.pdf"
