import json
import os
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from config import Config
from src.indexing.vector_store import VectorStore
from src.retrieval.lexical_retriever import invalidate_lexical_index
from src.services.conversation_service import reconcile_conversation_index
from src.services.workspace_service import WORKSPACE_SCHEMA_VERSION, save_workspace_registry


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f"{path.name}.tmp")
    tmp_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp_path, path)


def _create_backup(
    base_dir: Path,
    workspace_manifest_path: Path,
    library_manifest_path: Path,
    conversations_dir: Path,
) -> Path:
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    backup_dir = base_dir / "migrations" / f"backup_stage14_{ts}"
    idx = 0
    while backup_dir.exists():
        idx += 1
        backup_dir = base_dir / "migrations" / f"backup_stage14_{ts}_{idx}"
    backup_dir.mkdir(parents=True, exist_ok=True)

    if workspace_manifest_path.is_file():
        shutil.copy2(workspace_manifest_path, backup_dir / "workspace_manifest.json")
    if library_manifest_path.is_file():
        shutil.copy2(library_manifest_path, backup_dir / "library_manifest.json")
    if conversations_dir.is_dir():
        conv_bak = backup_dir / "conversations"
        conv_bak.mkdir(parents=True, exist_ok=True)
        for p in conversations_dir.glob("*.json"):
            shutil.copy2(p, conv_bak / p.name)
    return backup_dir


def migrate_to_phase4(
    workspace_manifest_path: Path = Config.WORKSPACE_MANIFEST_PATH,
    library_manifest_path: Path = Config.LIBRARY_MANIFEST_PATH,
    conversations_dir: Path = Config.CONVERSATIONS_DIR,
    lexical_index_dir: Path = Config.LEXICAL_INDEX_DIR,
    vector_store: VectorStore | None = None,
    chroma_persist_dir: Path = Config.CHROMA_PERSIST_DIR,
    chroma_collection_name: str = Config.CHROMA_COLLECTION_NAME,
) -> dict[str, Any]:
    """Idempotently migrate Stage 14 workspace/collection data to Phase 4 conversation-centric model."""
    reg: dict[str, Any] | None = None
    if workspace_manifest_path.is_file():
        try:
            reg = json.loads(workspace_manifest_path.read_text(encoding="utf-8"))
        except Exception as exc:
            return {"success": False, "migrated": False, "error": f"Invalid workspace manifest: {exc}"}

    already_phase4 = (
        isinstance(reg, dict)
        and reg.get("schema_version") == WORKSPACE_SCHEMA_VERSION
        and "collections" not in reg
    )
    if already_phase4:
        return {
            "success": True,
            "migrated": False,
            "already_migrated": True,
            "schema_version": WORKSPACE_SCHEMA_VERSION,
            "workspaces_preserved": len(reg.get("workspaces") or {}),
            "conversations_migrated": 0,
            "documents_migrated": 0,
            "chroma_chunks_updated": 0,
            "ambiguous_documents": [],
        }

    # If no legacy data exists at all, initialize clean Phase 4 workspace manifest
    has_any_legacy = (
        workspace_manifest_path.is_file()
        or library_manifest_path.is_file()
        or (conversations_dir.is_dir() and any(conversations_dir.glob("*.json")))
    )
    if not has_any_legacy:
        save_workspace_registry(
            workspace_manifest_path,
            {
                "schema_version": WORKSPACE_SCHEMA_VERSION,
                "migrated_stages": [WORKSPACE_SCHEMA_VERSION],
                "workspaces": {},
            },
        )
        return {
            "success": True,
            "migrated": False,
            "already_migrated": False,
            "schema_version": WORKSPACE_SCHEMA_VERSION,
            "workspaces_preserved": 0,
            "conversations_migrated": 0,
            "documents_migrated": 0,
            "chroma_chunks_updated": 0,
            "ambiguous_documents": [],
        }

    backup_dir = _create_backup(
        workspace_manifest_path.parent,
        workspace_manifest_path,
        library_manifest_path,
        conversations_dir,
    )

    # 1. Migrate workspace manifest (preserve workspaces, remove collections)
    workspaces: dict[str, dict[str, Any]] = {}
    migrated_stages: list[str] = []
    if isinstance(reg, dict):
        workspaces = dict(reg.get("workspaces") or {})
        migrated_stages = list(reg.get("migrated_stages") or [])
    if WORKSPACE_SCHEMA_VERSION not in migrated_stages:
        migrated_stages.append(WORKSPACE_SCHEMA_VERSION)

    new_reg = {
        "schema_version": WORKSPACE_SCHEMA_VERSION,
        "migrated_stages": migrated_stages,
        "workspaces": workspaces,
    }
    save_workspace_registry(workspace_manifest_path, new_reg)

    # 2. Migrate conversations
    conversations_migrated = 0
    if conversations_dir.is_dir():
        for conv_file in sorted(conversations_dir.glob("*.json")):
            if conv_file.name == "index.json":
                continue
            try:
                conv = json.loads(conv_file.read_text(encoding="utf-8"))
            except Exception:
                continue
            if not isinstance(conv, dict) or not conv.get("conversation_id"):
                continue

            cid = str(conv["conversation_id"])
            raw_ws = conv.get("workspace_id")
            ws_id = str(raw_ws) if raw_ws and str(raw_ws) in workspaces else None
            scope_type = "workspace" if ws_id else "conversation"
            scope_id = ws_id if ws_id else cid

            changed = (
                "collection_id" in conv
                or conv.get("workspace_id") != ws_id
                or conv.get("scope_type") != scope_type
                or conv.get("scope_id") != scope_id
            )
            if changed:
                conv["workspace_id"] = ws_id
                conv["scope_type"] = scope_type
                conv["scope_id"] = scope_id
                conv.pop("collection_id", None)
                _atomic_write_json(conv_file, conv)
                conversations_migrated += 1

        reconcile_conversation_index(conversations_dir)

    # 3. Migrate library_manifest.json (merge former collection docs into workspace shared library)
    documents_migrated = 0
    ambiguous_documents: list[str] = []
    file_scope_map: dict[str, tuple[str, str, str | None, str | None]] = {}

    if library_manifest_path.is_file():
        try:
            lib_raw = json.loads(library_manifest_path.read_text(encoding="utf-8"))
        except Exception as exc:
            return {
                "success": False,
                "migrated": False,
                "backup_dir": str(backup_dir),
                "error": f"Failed to parse library manifest: {exc}",
            }

        docs = lib_raw.get("documents") or {}
        lib_changed = False
        for fid, entry in docs.items():
            if not isinstance(entry, dict):
                continue
            raw_ws = entry.get("workspace_id")
            raw_conv = entry.get("conversation_id")
            if raw_ws and str(raw_ws) in workspaces:
                ws_id = str(raw_ws)
                entry["scope_type"] = "workspace"
                entry["scope_id"] = ws_id
                entry["workspace_id"] = ws_id
                entry["conversation_id"] = None
                entry.pop("collection_id", None)
                file_scope_map[fid] = ("workspace", ws_id, ws_id, None)
                documents_migrated += 1
                lib_changed = True
            elif raw_conv:
                cid = str(raw_conv)
                entry["scope_type"] = "conversation"
                entry["scope_id"] = cid
                entry["workspace_id"] = None
                entry["conversation_id"] = cid
                entry.pop("collection_id", None)
                file_scope_map[fid] = ("conversation", cid, None, cid)
                documents_migrated += 1
                lib_changed = True
            else:
                # Ambiguous ownership: preserve untouched and report without guessing
                ambiguous_documents.append(fid)

        if lib_changed:
            _atomic_write_json(library_manifest_path, lib_raw)

    # 4. Migrate ChromaDB chunk metadata & invalidate BM25S index
    chroma_chunks_updated = 0
    store = vector_store
    if store is None and chroma_persist_dir.exists():
        store = VectorStore(
            persist_dir=chroma_persist_dir,
            collection_name=chroma_collection_name,
        )
    if store is not None and store.count() > 0:
        all_recs = store.collection.get(include=["metadatas"])
        ids = all_recs.get("ids") or []
        metas = all_recs.get("metadatas") or []
        upd_ids: list[str] = []
        upd_metas: list[dict[str, Any]] = []
        for chunk_id, meta in zip(ids, metas):
            m = dict(meta or {})
            fid = str(m.get("file_id") or "")
            if fid in file_scope_map:
                st, sid, ws_val, conv_val = file_scope_map[fid]
                needs_upd = (
                    m.get("scope_type") != st
                    or m.get("scope_id") != sid
                    or "collection_id" in m
                )
                if needs_upd:
                    m["scope_type"] = st
                    m["scope_id"] = sid
                    if ws_val:
                        m["workspace_id"] = ws_val
                    else:
                        m.pop("workspace_id", None)
                    if conv_val:
                        m["conversation_id"] = conv_val
                    else:
                        m.pop("conversation_id", None)
                    m.pop("collection_id", None)
                    upd_ids.append(chunk_id)
                    upd_metas.append(m)
            elif m.get("workspace_id") and str(m["workspace_id"]) in workspaces:
                ws_val = str(m["workspace_id"])
                if m.get("scope_type") != "workspace" or m.get("scope_id") != ws_val or "collection_id" in m:
                    m["scope_type"] = "workspace"
                    m["scope_id"] = ws_val
                    m.pop("collection_id", None)
                    upd_ids.append(chunk_id)
                    upd_metas.append(m)
        if upd_ids:
            store.collection.update(ids=upd_ids, metadatas=upd_metas)
            chroma_chunks_updated = len(upd_ids)

    if documents_migrated > 0 or chroma_chunks_updated > 0:
        invalidate_lexical_index(lexical_index_dir)

    return {
        "success": True,
        "migrated": True,
        "already_migrated": False,
        "backup_dir": str(backup_dir),
        "schema_version": WORKSPACE_SCHEMA_VERSION,
        "workspaces_preserved": len(workspaces),
        "conversations_migrated": conversations_migrated,
        "documents_migrated": documents_migrated,
        "chroma_chunks_updated": chroma_chunks_updated,
        "ambiguous_documents": ambiguous_documents,
    }
