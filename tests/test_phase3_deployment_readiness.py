import io
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from zipfile import ZipFile

from config import Config
from src.analytics.analytics_store import AnalyticsStore
from src.ingestion.file_validator import validate_file
from src.knowledge_graph.graph_store import GraphStore
from src.qa.answer_generator import AnswerGenerator
from src.services.conversation_service import (
    add_message,
    create_conversation,
    get_conversation,
    list_conversations,
    reconcile_conversation_index,
)
from runtime_health import run_startup_checks


def test_app_data_dir_override_in_subprocess(tmp_path):
    custom_dir = tmp_path / "custom_app_data"
    env = os.environ.copy()
    env["APP_DATA_DIR"] = str(custom_dir)
    env["PYTHONPATH"] = str(Path(__file__).resolve().parent.parent / "backend")
    code = (
        "import json; from config import Config; "
        "print(json.dumps({"
        "'data_dir': str(Config.DATA_DIR), "
        "'upload_dir': str(Config.UPLOAD_DIR), "
        "'chroma': str(Config.CHROMA_PERSIST_DIR), "
        "'graph': str(Config.GRAPH_DB_PATH), "
        "'analytics': str(Config.ANALYTICS_DB_PATH), "
        "'conv': str(Config.CONVERSATIONS_DIR)"
        "}))"
    )
    out = subprocess.check_output([sys.executable, "-c", code], env=env, text=True)
    paths = json.loads(out.strip())
    for val in paths.values():
        assert Path(val).resolve().is_relative_to(custom_dir.resolve())


def test_docx_zip_bomb_and_zip_slip_rejected():
    buf_slip = io.BytesIO()
    with ZipFile(buf_slip, "w") as zf:
        zf.writestr("../evil.txt", "bad")
    res_slip = validate_file("bad.docx", buf_slip.getvalue())
    assert res_slip["valid"] is False
    assert "unsafe archive path" in res_slip["error"].lower()

    buf_many = io.BytesIO()
    with ZipFile(buf_many, "w") as zf:
        for i in range(1005):
            zf.writestr(f"word/f_{i}.xml", "x")
    res_many = validate_file("many.docx", buf_many.getvalue())
    assert res_many["valid"] is False
    assert "too many archive entries" in res_many["error"].lower()


def test_concurrent_conversation_updates_and_sqlite_wal(tmp_path):
    conv_dir = tmp_path / "conversations"
    c = create_conversation(title="Concurrent Chat", conversations_dir=conv_dir)
    cid = c["conversation_id"]

    def _worker(idx: int):
        return add_message(
            cid,
            role="user",
            content=f"msg {idx}",
            original_question=f"msg {idx}",
            conversations_dir=conv_dir,
        )

    with ThreadPoolExecutor(max_workers=6) as pool:
        results = list(pool.map(_worker, range(12)))

    assert all(r["success"] for r in results)
    loaded = get_conversation(cid, conv_dir)
    assert len(loaded["messages"]) == 12
    listed = list_conversations(conversations_dir=conv_dir)
    assert listed[0]["message_count"] == 12
    rec = reconcile_conversation_index(conv_dir)
    assert rec["changed"] is False

    gstore = GraphStore(db_path=tmp_path / "graph.db")
    assert gstore.integrity_check() is True
    astore = AnalyticsStore(db_path=tmp_path / "analytics.db")
    assert astore.get_operational_summary()["total_runs"] == 0


def test_runtime_health_and_container_artifacts(tmp_path, monkeypatch):
    monkeypatch.setattr(Config, "DATA_DIR", tmp_path)
    monkeypatch.setattr(Config, "UPLOAD_DIR", tmp_path / "uploads")
    monkeypatch.setattr(Config, "DOCUMENT_VERSIONS_DIR", tmp_path / "document_versions")
    monkeypatch.setattr(Config, "CHROMA_PERSIST_DIR", tmp_path / "vector_store")
    monkeypatch.setattr(Config, "LEXICAL_INDEX_DIR", tmp_path / "lexical_index")
    monkeypatch.setattr(Config, "CONVERSATIONS_DIR", tmp_path / "conversations")
    monkeypatch.setattr(Config, "LLM_PROVIDER", "auto")
    monkeypatch.setattr(Config, "GEMINI_API_KEY", "")
    monkeypatch.setattr(Config, "GROQ_API_KEY", "")

    health = run_startup_checks(check_inference=True)
    assert health["ok"] is True
    assert health["storage_ok"] is True
    assert health["inference"]["usable_provider_available"] is False
    assert health["warnings"]

    gen = AnswerGenerator(provider="none")
    fb = gen.generate_answer("test?", [{"chunk_id": "c1", "content": "Evidence text.", "file_id": "f1", "file_name": "a.txt", "file_type": "txt"}])
    assert fb["answer_mode"] == "generation_unavailable"
    assert "Evidence text." not in fb["answer"]

    root = Path(__file__).resolve().parent.parent
    assert (root / "deployment" / "Dockerfile").is_file()
    dockerignore = (root / ".dockerignore").read_text(encoding="utf-8")
    assert ".env" in dockerignore and "data/" in dockerignore
