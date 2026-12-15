import pytest

from src.services.collection_service import create_collection
from src.services.workspace_service import (
    DEFAULT_WORKSPACE_ID,
    create_workspace,
    delete_workspace,
    get_workspace,
    list_workspaces,
    load_workspace_registry,
    rename_workspace,
)


def test_default_workspace_stable_and_crud(tmp_path):
    w_path = tmp_path / "workspace_manifest.json"
    reg1 = load_workspace_registry(w_path)
    reg2 = load_workspace_registry(w_path)
    assert DEFAULT_WORKSPACE_ID in reg1["workspaces"]
    assert reg1["workspaces"][DEFAULT_WORKSPACE_ID]["workspace_id"] == reg2["workspaces"][DEFAULT_WORKSPACE_ID]["workspace_id"]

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
    assert len(list_workspaces(w_path)) == 2

    # Non-empty workspace cannot be deleted; empty workspace can
    create_collection(ws_id, "Backend", manifest_path=w_path)
    assert delete_workspace(ws_id, manifest_path=w_path)["success"] is False
    assert delete_workspace(DEFAULT_WORKSPACE_ID, manifest_path=w_path)["success"] is False


def test_corrupted_workspace_manifest_raises_recoverable_error(tmp_path):
    w_path = tmp_path / "workspace_manifest.json"
    w_path.write_text("{corrupt json", encoding="utf-8")
    with pytest.raises(RuntimeError):
        load_workspace_registry(w_path)
    # Corrupted file is preserved rather than overwritten
    assert w_path.read_text(encoding="utf-8") == "{corrupt json"
