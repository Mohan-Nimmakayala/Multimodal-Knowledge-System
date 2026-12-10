from pathlib import Path

from streamlit.testing.v1 import AppTest

from config import Config
from src.indexing.vector_store import VectorStore
from src.services.library_service import upload_and_index_file

SAMPLE_DIR = Path(__file__).resolve().parent.parent / "sample_data"
APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")


def _configure_isolated_env(monkeypatch, tmp_path):
    chroma_dir = tmp_path / "vector_store"
    upload_dir = tmp_path / "uploads"
    manifest_path = tmp_path / "library_manifest.json"
    monkeypatch.setattr(Config, "CHROMA_PERSIST_DIR", chroma_dir)
    monkeypatch.setattr(Config, "UPLOAD_DIR", upload_dir)
    monkeypatch.setattr(Config, "LIBRARY_MANIFEST_PATH", manifest_path)
    monkeypatch.setattr(Config, "LLM_PROVIDER", "")
    monkeypatch.setattr(Config, "LLM_API_KEY", "")
    monkeypatch.setattr(Config, "LLM_MODEL", "")
    return chroma_dir, upload_dir, manifest_path


def test_app_empty_state_and_empty_question_validation(monkeypatch, tmp_path):
    _configure_isolated_env(monkeypatch, tmp_path)

    at = AppTest.from_file(APP_PATH, default_timeout=30)
    at.run()

    assert not at.exception
    assert at.title[0].value == Config.APP_TITLE
    assert any("empty" in info.value.lower() for info in at.info)

    # Submitting an empty question should show a warning, not crash
    at.button(key="ask_btn").click().run()
    assert not at.exception
    assert any("non-empty question" in w.value.lower() for w in at.warning)


def test_app_e2e_library_qa_citations_deletion_and_reset(monkeypatch, tmp_path):
    chroma_dir, upload_dir, manifest_path = _configure_isolated_env(monkeypatch, tmp_path)
    store = VectorStore(persist_dir=chroma_dir, collection_name=Config.CHROMA_COLLECTION_NAME)

    # Index PDF, DOCX, and PNG into isolated storage
    pdf_res = upload_and_index_file(
        "sample_policy.pdf",
        (SAMPLE_DIR / "sample_policy.pdf").read_bytes(),
        vector_store=store,
        upload_dir=upload_dir,
        manifest_path=manifest_path,
    )
    docx_res = upload_and_index_file(
        "sample_guide.docx",
        (SAMPLE_DIR / "sample_guide.docx").read_bytes(),
        vector_store=store,
        upload_dir=upload_dir,
        manifest_path=manifest_path,
    )
    png_res = upload_and_index_file(
        "sample_notice.png",
        (SAMPLE_DIR / "sample_notice.png").read_bytes(),
        vector_store=store,
        upload_dir=upload_dir,
        manifest_path=manifest_path,
    )
    assert pdf_res["success"] and docx_res["success"] and png_res["success"]

    # Launch fresh AppTest (simulating app start with persisted data)
    at = AppTest.from_file(APP_PATH, default_timeout=60)
    at.run()
    assert not at.exception

    # Verify Knowledge Library metrics
    metrics = {m.label: m.value for m in at.metric}
    assert metrics["Indexed Documents"] == "3"
    assert metrics["Total Indexed Chunks"] == "4"

    # Ask an answerable question (retrieval-only fallback + PDF page citation)
    at.text_input(key="question_input").set_value(
        "What documents must internship applicants submit?"
    )
    at.button(key="ask_btn").click().run()
    assert not at.exception
    assert any("Retrieval-Only Result" in info.value for info in at.info)
    assert any("sample_policy.pdf — Page 1" in md.value for md in at.markdown)

    # Ask an unsupported question -> insufficient_evidence
    at.text_input(key="question_input").set_value(
        "What is the weather forecast in Tokyo tomorrow?"
    )
    at.button(key="ask_btn").click().run()
    assert not at.exception
    assert any("Insufficient evidence" in w.value for w in at.warning)

    # Delete sample_guide.docx via UI confirmation flow
    del_id = docx_res["file_id"]
    at.button(key=f"req_del_{del_id}").click().run()
    at.button(key=f"confirm_del_{del_id}").click().run()
    assert not at.exception
    metrics_after_del = {m.label: m.value for m in at.metric}
    assert metrics_after_del["Indexed Documents"] == "2"

    # Reset collection via UI confirmation flow
    at.button(key="req_reset_btn").click().run()
    at.button(key="confirm_reset_btn").click().run()
    assert not at.exception
    assert any("empty" in info.value.lower() for info in at.info)
