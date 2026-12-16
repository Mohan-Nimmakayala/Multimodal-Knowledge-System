from pathlib import Path

from streamlit.testing.v1 import AppTest

from config import Config
from src.indexing.vector_store import VectorStore
from src.services.library_service import upload_and_index_file

SAMPLE_DIR = Path(__file__).resolve().parent.parent / "sample_data"
APP_PATH = str(Path(__file__).resolve().parent.parent / "frontend" / "app.py")


def _configure_isolated_env(monkeypatch, tmp_path):
    chroma_dir = tmp_path / "vector_store"
    upload_dir = tmp_path / "uploads"
    manifest_path = tmp_path / "library_manifest.json"
    va_dir = tmp_path / "visual_analysis"
    lex_dir = tmp_path / "lexical_index"
    ws_manifest = tmp_path / "workspace_manifest.json"
    conv_dir = tmp_path / "conversations"
    graph_db = tmp_path / "graph.db"
    monkeypatch.setattr(Config, "CHROMA_PERSIST_DIR", chroma_dir)
    monkeypatch.setattr(Config, "UPLOAD_DIR", upload_dir)
    monkeypatch.setattr(Config, "LIBRARY_MANIFEST_PATH", manifest_path)
    monkeypatch.setattr(Config, "VISUAL_ANALYSIS_DIR", va_dir)
    monkeypatch.setattr(Config, "LEXICAL_INDEX_DIR", lex_dir)
    monkeypatch.setattr(Config, "WORKSPACE_MANIFEST_PATH", ws_manifest)
    monkeypatch.setattr(Config, "CONVERSATIONS_DIR", conv_dir)
    monkeypatch.setattr(Config, "GRAPH_DB_PATH", graph_db)
    monkeypatch.setattr(Config, "LLM_PROVIDER", "")
    monkeypatch.setattr(Config, "LLM_API_KEY", "")
    monkeypatch.setattr(Config, "LLM_MODEL", "")
    return chroma_dir, upload_dir, manifest_path


def test_app_empty_state_and_empty_question_validation(monkeypatch, tmp_path):
    _configure_isolated_env(monkeypatch, tmp_path)

    at = AppTest.from_file(APP_PATH, default_timeout=30)
    at.run()

    assert not at.exception
    assert any("How can I help you?" in md.value for md in at.markdown)
    assert not any("Knowledge Graph" in b.label for b in at.button)
    assert not any("Analytics & Evaluation" in b.label for b in at.button)

    at.button(key="nav_library_btn").click().run()
    assert not at.exception
    assert any("No documents in this workspace/collection yet" in info.value for info in at.info)


def test_app_e2e_library_qa_citations_deletion_and_reset(monkeypatch, tmp_path):
    chroma_dir, upload_dir, manifest_path = _configure_isolated_env(monkeypatch, tmp_path)
    store = VectorStore(persist_dir=chroma_dir, collection_name=Config.CHROMA_COLLECTION_NAME)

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

    at = AppTest.from_file(APP_PATH, default_timeout=60)
    at.run()
    assert not at.exception

    at.chat_input[0].set_value("What documents must internship applicants submit?").run()
    assert not at.exception
    assert any("sample_policy.pdf — Page 1" in cap.value for cap in at.caption)

    at.chat_input[0].set_value("What is the weather forecast in Tokyo tomorrow?").run()
    assert not at.exception
    assert any("couldn't find a relevant reference" in md.value.lower() for md in at.markdown)

    at.button(key="nav_library_btn").click().run()
    assert not at.exception
    assert any("Documents in scope: **3**" in cap.value for cap in at.caption)

    del_id = docx_res["file_id"]
    at.button(key=f"rm_doc_{del_id}").click().run()
    at.button(key=f"yes_rm_{del_id}").click().run()
    assert not at.exception
    assert any("Documents in scope: **2**" in cap.value for cap in at.caption)

    at.button(key="req_reset_lib_btn").click().run()
    at.button(key="confirm_reset_lib_btn").click().run()
    assert not at.exception
    assert any("No documents in this workspace/collection yet" in info.value for info in at.info)
