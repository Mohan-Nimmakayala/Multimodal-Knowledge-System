import pytest

from src.services.conversation_service import create_conversation
from src.services.workspace_service import (
    create_workspace,
    delete_workspace,
    get_workspace,
    list_workspaces,
    load_workspace_registry,
    rename_workspace,
)


def test_optional_workspace_crud_and_safe_deletion(tmp_path):
    w_path = tmp_path / "workspace_manifest.json"
    c_dir = tmp_path / "conversations"
    reg1 = load_workspace_registry(w_path)
    reg2 = load_workspace_registry(w_path)
    assert reg1["workspaces"] == {}
    assert reg2["workspaces"] == {}

    # Create & duplicate check (case-insensitive)
    c_ok = create_workspace("Engineering", manifest_path=w_path)
    assert c_ok["success"] is True
    ws_id = c_ok["workspace"]["workspace_id"]
    c_dup = create_workspace("engineering", manifest_path=w_path)
    assert c_dup["success"] is False

    # Rename preserves ID
    r_ok = rename_workspace(ws_id, "Platform Engineering", manifest_path=w_path)
    assert r_ok["success"] is True
    assert get_workspace(ws_id, manifest_path=w_path)["name"] == "Platform Engineering"
    assert len(list_workspaces(w_path)) == 1

    # Non-empty workspace (with a conversation) cannot be deleted
    create_conversation(workspace_id=ws_id, title="Arch", conversations_dir=c_dir)
    assert delete_workspace(ws_id, manifest_path=w_path, conversations_dir=c_dir)["success"] is False

    # Empty workspace can be deleted
    c_empty = create_workspace("Temp", manifest_path=w_path)
    assert delete_workspace(c_empty["workspace"]["workspace_id"], manifest_path=w_path, conversations_dir=c_dir)["success"] is True


def test_corrupted_workspace_manifest_raises_recoverable_error(tmp_path):
    w_path = tmp_path / "workspace_manifest.json"
    w_path.write_text("{corrupt json", encoding="utf-8")
    with pytest.raises(RuntimeError):
        load_workspace_registry(w_path)
    assert w_path.read_text(encoding="utf-8") == "{corrupt json"
