import json
from pathlib import Path

from src.services.conversation_service import (
    create_conversation,
    get_conversation,
    reconcile_conversation_index,
)


def test_reconcile_conversation_index_repairs_missing_stale_and_malformed(tmp_path):
    conv_dir = tmp_path / "conversations"
    created = create_conversation(
        workspace_id="ws_default",
        title="Existing Chat",
        conversations_dir=conv_dir,
    )
    cid = created["conversation_id"]

    # Inject a malformed json file and a stale index entry
    (conv_dir / "conv_corrupt.json").write_text("{not valid json", encoding="utf-8")
    idx_path = conv_dir / "index.json"
    idx = json.loads(idx_path.read_text(encoding="utf-8"))
    idx["conversations"]["conv_ghost"] = {"conversation_id": "conv_ghost", "title": "Ghost"}
    del idx["conversations"][cid]
    idx_path.write_text(json.dumps(idx), encoding="utf-8")

    rep = reconcile_conversation_index(conv_dir)
    assert rep["changed"] is True
    assert rep["added"] == 1
    assert rep["removed_stale"] == 1
    assert "conv_corrupt.json" in rep["malformed_files"]

    repaired_idx = json.loads(idx_path.read_text(encoding="utf-8"))
    assert cid in repaired_idx["conversations"]
    assert "conv_ghost" not in repaired_idx["conversations"]
    assert get_conversation(cid, conv_dir)["title"] == "Existing Chat"
