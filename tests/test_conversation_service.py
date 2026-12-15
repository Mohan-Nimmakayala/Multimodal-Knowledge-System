import pytest

from src.services.conversation_service import (
    add_message,
    clear_conversation_history,
    create_conversation,
    delete_conversation,
    get_conversation,
    get_conversation_messages,
    list_conversations,
    rename_conversation,
    update_conversation_settings,
)


def test_conversation_crud_dedup_clear_and_corrupt_recovery(tmp_path):
    c_dir = tmp_path / "conversations"
    conv = create_conversation(
        workspace_id="ws_1",
        collection_id="col_1",
        answer_style="concise",
        conversations_dir=c_dir,
    )
    cid = conv["conversation_id"]
    assert conv["scope_type"] == "collection"
    assert conv["answer_style"] == "concise"

    m1 = add_message(
        cid,
        role="user",
        content="What is Graph RAG?",
        message_id="msg_u1",
        original_question="What is Graph RAG?",
        conversations_dir=c_dir,
    )
    assert m1["success"] is True and m1["conversation"]["title"] == "What is Graph RAG?"

    # Duplicate message_id prevented
    m1_dup = add_message(cid, role="user", content="Duplicate", message_id="msg_u1", conversations_dir=c_dir)
    assert m1_dup["duplicate"] is True
    assert len(get_conversation_messages(cid, c_dir)) == 1

    # Assistant message retains its own citation snapshot
    add_message(
        cid,
        role="assistant",
        content="Graph RAG builds an entity graph [C1].",
        citations=[{"citation_id": "C1", "file_id": "f1", "version_id": "v1_initial", "file_name": "rag.png"}],
        answer_mode="llm_generated",
        conversations_dir=c_dir,
    )
    reloaded = get_conversation(cid, c_dir)
    assert len(reloaded["messages"]) == 2
    assert reloaded["messages"][1]["citations"][0]["version_id"] == "v1_initial"

    assert rename_conversation(cid, "Graph RAG Discussion", c_dir)["success"] is True
    assert update_conversation_settings(cid, answer_style="structured", conversations_dir=c_dir)["success"] is True
    assert list_conversations(workspace_id="ws_1", conversations_dir=c_dir)[0]["title"] == "Graph RAG Discussion"

    # Clear history removes messages but preserves scope & settings
    assert clear_conversation_history(cid, c_dir)["success"] is True
    assert get_conversation_messages(cid, c_dir) == []
    assert get_conversation(cid, c_dir)["answer_style"] == "structured"

    # Corrupt conversation file raises RuntimeError without breaking other conversations
    c2 = create_conversation(workspace_id="ws_1", collection_id=None, conversations_dir=c_dir)
    (c_dir / f"{c2['conversation_id']}.json").write_text("{corrupt", encoding="utf-8")
    with pytest.raises(RuntimeError):
        get_conversation(c2["conversation_id"], c_dir)

    assert delete_conversation(cid, c_dir)["success"] is True
    assert get_conversation(cid, c_dir) is None
