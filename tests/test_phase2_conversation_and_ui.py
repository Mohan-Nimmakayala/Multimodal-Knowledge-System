import json
from pathlib import Path

from streamlit.testing.v1 import AppTest

from config import Config
from src.indexing.vector_store import VectorStore
from src.services.collection_service import create_collection
from src.services.conversation_service import (
    add_message,
    create_conversation,
    get_conversation,
    list_conversations,
    reconcile_conversation_index,
)
from src.services.library_service import upload_and_index_file
from src.services.workspace_service import create_workspace
from tests.test_app_integration import APP_PATH, SAMPLE_DIR, _configure_isolated_env


def test_reconcile_conversation_index_repairs_missing_stale_and_malformed(tmp_path):
    conv_dir = tmp_path / "conversations"
    c1 = create_conversation(title="Valid Chat", conversations_dir=conv_dir)
    add_message(c1["conversation_id"], role="user", content="Hello", conversations_dir=conv_dir)

    (conv_dir / "conv_malformed.json").write_text("{broken json", encoding="utf-8")
    idx_path = conv_dir / "index.json"
    idx_data = json.loads(idx_path.read_text(encoding="utf-8"))
    idx_data["conversations"]["conv_stale_999"] = {"conversation_id": "conv_stale_999", "title": "Ghost"}
    del idx_data["conversations"][c1["conversation_id"]]
    idx_path.write_text(json.dumps(idx_data), encoding="utf-8")

    res1 = reconcile_conversation_index(conv_dir)
    assert res1["success"] is True
    assert res1["added"] == 1
    assert res1["removed_stale"] == 1
    assert "conv_malformed.json" in res1["malformed_files"]
    assert res1["changed"] is True

    res2 = reconcile_conversation_index(conv_dir)
    assert res2["changed"] is False

    listed = list_conversations(conversations_dir=conv_dir)
    assert [c["conversation_id"] for c in listed] == [c1["conversation_id"]]


def test_upload_limit_config_matches_backend():
    toml_path = Path(__file__).resolve().parent.parent / ".streamlit" / "config.toml"
    assert toml_path.is_file()
    content = toml_path.read_text(encoding="utf-8")
    assert f"maxUploadSize = {Config.MAX_FILE_SIZE_MB}" in content


def test_lazy_creation_cross_workspace_switching_no_duplicates_and_delete(monkeypatch, tmp_path):
    chroma_dir, upload_dir, manifest_path = _configure_isolated_env(monkeypatch, tmp_path)
    store = VectorStore(persist_dir=chroma_dir, collection_name=Config.CHROMA_COLLECTION_NAME)
    upload_and_index_file(
        "sample_policy.pdf",
        (SAMPLE_DIR / "sample_policy.pdf").read_bytes(),
        vector_store=store,
        upload_dir=upload_dir,
        manifest_path=manifest_path,
    )

    ws_b = create_workspace("Work", Config.WORKSPACE_MANIFEST_PATH)["workspace"]["workspace_id"]
    col_b = create_collection(ws_b, "Docs", Config.WORKSPACE_MANIFEST_PATH)["collection"]["collection_id"]
    conv_b = create_conversation(workspace_id=ws_b, collection_id=col_b, title="Work Chat", conversations_dir=Config.CONVERSATIONS_DIR)
    add_message(conv_b["conversation_id"], role="user", content="Work question", original_question="Work question", conversations_dir=Config.CONVERSATIONS_DIR)
    add_message(conv_b["conversation_id"], role="assistant", content="Work answer", conversations_dir=Config.CONVERSATIONS_DIR)

    at = AppTest.from_file(APP_PATH, default_timeout=60)
    at.run()
    assert not at.exception

    at.button(key="new_chat_btn").click().run()
    assert len(list_conversations(conversations_dir=Config.CONVERSATIONS_DIR)) == 1

    at.chat_input[0].set_value("What documents must internship applicants submit?").run()
    at.chat_input[0].set_value("Another question about sample_policy.pdf").run()
    assert not at.exception

    convs = list_conversations(conversations_dir=Config.CONVERSATIONS_DIR)
    assert len(convs) == 2
    conv_a_id = at.session_state["active_conversation_id"]
    conv_a_obj = get_conversation(conv_a_id, Config.CONVERSATIONS_DIR)
    assert len(conv_a_obj["messages"]) == 4

    user_msgs = [m for m in at.chat_message if m.avatar == "user"]
    assert len(user_msgs) == 2

    at.button(key=f"open_conv_{conv_b['conversation_id']}").click().run()
    assert not at.exception
    assert at.session_state["active_conversation_id"] == conv_b["conversation_id"]
    assert at.session_state["active_workspace_id"] == ws_b
    assert at.session_state["active_collection_id"] == col_b

    at.button(key=f"open_conv_{conv_a_id}").click().run()
    assert not at.exception
    assert at.session_state["active_conversation_id"] == conv_a_id

    at.button(key=f"start_ren_{conv_a_id}").click().run()
    at.text_input(key="ren_conv_input").set_value("Renamed Chat A")
    at.button(key="save_ren_conv_btn").click().run()
    assert get_conversation(conv_a_id, Config.CONVERSATIONS_DIR)["title"] == "Renamed Chat A"

    at.button(key=f"start_del_{conv_a_id}").click().run()
    at.button(key="confirm_del_conv_btn").click().run()
    assert not at.exception
    assert at.session_state["active_conversation_id"] is None
    assert get_conversation(conv_a_id, Config.CONVERSATIONS_DIR) is None

    at.button(key="new_chat_btn").click().run()
    assert not at.exception

    at2 = AppTest.from_file(APP_PATH, default_timeout=60)
    at2.run()
    assert not at2.exception
    at2.button(key=f"open_conv_{conv_b['conversation_id']}").click().run()
    assert at2.session_state["active_conversation_id"] == conv_b["conversation_id"]
