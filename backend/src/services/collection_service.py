import json
import os
import uuid
from datetime import datetime, timezone
from pathlib import Path

from config import Config
from src.indexing.vector_store import VectorStore
from src.retrieval.lexical_retriever import invalidate_lexical_index
from src.services.workspace_service import (
    DEFAULT_COLLECTION_ID,
    load_workspace_registry,
    save_workspace_registry,
)


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def list_collections(
    workspace_id: str | None = None,
    manifest_path: Path = Config.WORKSPACE_MANIFEST_PATH,
) -> list[dict]:
    """Return collections (optionally filtered by workspace_id), default first then alphabetical."""
    reg = load_workspace_registry(manifest_path)
    items = [
        c
        for c in reg["collections"].values()
        if workspace_id is None or c.get("workspace_id") == workspace_id
    ]
    items.sort(key=lambda c: (0 if c.get("is_default") else 1, c.get("name", "").lower()))
    return items


def get_collection(
    collection_id: str,
    manifest_path: Path = Config.WORKSPACE_MANIFEST_PATH,
) -> dict | None:
    """Return a collection by ID, or None if not found."""
    reg = load_workspace_registry(manifest_path)
    return reg["collections"].get(collection_id)


def validate_collection_scope(
    workspace_id: str,
    collection_id: str,
    manifest_path: Path = Config.WORKSPACE_MANIFEST_PATH,
) -> tuple[bool, str | None]:
    """Verify that workspace_id and collection_id exist and that collection belongs to workspace."""
    reg = load_workspace_registry(manifest_path)
    if workspace_id not in reg["workspaces"]:
        return False, f"Workspace '{workspace_id}' does not exist."
    col = reg["collections"].get(collection_id)
    if not col:
        return False, f"Collection '{collection_id}' does not exist."
    if col.get("workspace_id") != workspace_id:
        return False, (
            f"Collection '{col.get('name', collection_id)}' does not belong to "
            f"workspace '{workspace_id}'."
        )
    return True, None


def create_collection(
    workspace_id: str,
    name: str,
    manifest_path: Path = Config.WORKSPACE_MANIFEST_PATH,
) -> dict:
    """Create a knowledge collection inside an existing workspace."""
    clean_name = " ".join((name or "").split()).strip()
    if not clean_name:
        return {"success": False, "collection": None, "error": "Collection name cannot be empty."}

    reg = load_workspace_registry(manifest_path)
    if workspace_id not in reg["workspaces"]:
        return {"success": False, "collection": None, "error": f"Workspace '{workspace_id}' not found."}

    for col in reg["collections"].values():
        if (
            col.get("workspace_id") == workspace_id
            and col.get("name", "").strip().lower() == clean_name.lower()
        ):
            return {
                "success": False,
                "collection": None,
                "error": f"Collection '{clean_name}' already exists in this workspace.",
            }

    now = _now_iso()
    col_id = f"col_{uuid.uuid4().hex[:12]}"
    col_entry = {
        "collection_id": col_id,
        "workspace_id": workspace_id,
        "name": clean_name,
        "is_default": False,
        "created_at": now,
        "updated_at": now,
    }
    reg["collections"][col_id] = col_entry
    save_workspace_registry(manifest_path, reg)
    return {"success": True, "collection": col_entry, "error": None}


def rename_collection(
    collection_id: str,
    new_name: str,
    manifest_path: Path = Config.WORKSPACE_MANIFEST_PATH,
) -> dict:
    """Rename a collection without altering its stable collection_id."""
    clean_name = " ".join((new_name or "").split()).strip()
    if not clean_name:
        return {"success": False, "collection": None, "error": "New collection name cannot be empty."}

    reg = load_workspace_registry(manifest_path)
    col = reg["collections"].get(collection_id)
    if not col:
        return {"success": False, "collection": None, "error": f"Collection '{collection_id}' not found."}

    ws_id = col.get("workspace_id")
    for other_id, other in reg["collections"].items():
        if (
            other_id != collection_id
            and other.get("workspace_id") == ws_id
            and other.get("name", "").strip().lower() == clean_name.lower()
        ):
            return {
                "success": False,
                "collection": None,
                "error": f"Another collection named '{clean_name}' already exists in this workspace.",
            }

    col["name"] = clean_name
    col["updated_at"] = _now_iso()
    save_workspace_registry(manifest_path, reg)
    return {"success": True, "collection": col, "error": None}


def delete_collection(
    collection_id: str,
    vector_store: VectorStore | None = None,
    library_manifest_path: Path = Config.LIBRARY_MANIFEST_PATH,
    workspace_manifest_path: Path = Config.WORKSPACE_MANIFEST_PATH,
) -> dict:
    """Delete a non-default collection only when it has zero documents and zero chunks."""
    if collection_id == DEFAULT_COLLECTION_ID:
        return {"success": False, "error": "Cannot delete the default collection."}

    reg = load_workspace_registry(workspace_manifest_path)
    if collection_id not in reg["collections"]:
        return {"success": False, "error": f"Collection '{collection_id}' not found."}

    if library_manifest_path.is_file():
        raw_m = json.loads(library_manifest_path.read_text(encoding="utf-8"))
        managed_in_col = [
            d for d in (raw_m.get("documents") or {}).values()
            if d.get("collection_id") == collection_id
        ]
        if managed_in_col:
            return {
                "success": False,
                "error": (
                    f"Collection contains {len(managed_in_col)} managed document(s). "
                    "Move or remove all documents before deleting the collection."
                ),
            }

    store = vector_store or VectorStore()
    if store.count() > 0:
        existing = store.collection.get(where={"collection_id": collection_id}, include=[])
        if existing.get("ids"):
            return {
                "success": False,
                "error": (
                    f"Collection still has {len(existing['ids'])} indexed chunk(s). "
                    "Remove all documents before deleting the collection."
                ),
            }

    del reg["collections"][collection_id]
    save_workspace_registry(workspace_manifest_path, reg)
    return {"success": True, "error": None}


def get_document_ownership(
    file_id: str,
    library_manifest_path: Path = Config.LIBRARY_MANIFEST_PATH,
) -> dict | None:
    """Return {'workspace_id', 'collection_id'} for a managed document, or None."""
    if not file_id or not library_manifest_path.is_file():
        return None
    raw_m = json.loads(library_manifest_path.read_text(encoding="utf-8"))
    entry = (raw_m.get("documents") or {}).get(file_id)
    if not entry:
        return None
    return {
        "file_id": file_id,
        "workspace_id": entry.get("workspace_id", ""),
        "collection_id": entry.get("collection_id", ""),
    }


def move_document(
    file_id: str,
    target_workspace_id: str,
    target_collection_id: str,
    vector_store: VectorStore | None = None,
    library_manifest_path: Path = Config.LIBRARY_MANIFEST_PATH,
    workspace_manifest_path: Path = Config.WORKSPACE_MANIFEST_PATH,
    lexical_index_dir: Path = Config.LEXICAL_INDEX_DIR,
) -> dict:
    """Move a managed document to another collection/workspace without re-embedding."""
    if not file_id:
        return {"success": False, "error": "Missing file_id."}

    ok, scope_err = validate_collection_scope(
        target_workspace_id, target_collection_id, manifest_path=workspace_manifest_path
    )
    if not ok:
        return {"success": False, "error": scope_err}

    if not library_manifest_path.is_file():
        return {"success": False, "error": "Library manifest not found."}

    raw_m = json.loads(library_manifest_path.read_text(encoding="utf-8"))
    entry = (raw_m.get("documents") or {}).get(file_id)
    if not entry:
        return {"success": False, "error": f"Managed document '{file_id}' not found."}

    old_ws = entry.get("workspace_id", "")
    old_col = entry.get("collection_id", "")
    if old_ws == target_workspace_id and old_col == target_collection_id:
        return {
            "success": True,
            "file_id": file_id,
            "workspace_id": target_workspace_id,
            "collection_id": target_collection_id,
            "chunks_updated": 0,
            "error": None,
        }

    store = vector_store or VectorStore()
    existing = store.get_by_file_id(file_id)
    rec_ids = existing.get("ids") or []
    old_metas = existing.get("metadatas") or []

    new_metas = []
    for meta in old_metas:
        m = dict(meta or {})
        m["workspace_id"] = target_workspace_id
        m["collection_id"] = target_collection_id
        new_metas.append(m)

    if rec_ids:
        try:
            store.collection.update(ids=rec_ids, metadatas=new_metas)
        except Exception as exc:
            return {"success": False, "error": f"Failed to update vector metadata: {exc}"}

    try:
        entry["workspace_id"] = target_workspace_id
        entry["collection_id"] = target_collection_id
        tmp_path = library_manifest_path.with_suffix(".json.tmp")
        tmp_path.write_text(
            json.dumps(raw_m, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        os.replace(tmp_path, library_manifest_path)
    except Exception as exc:
        # Roll back ChromaDB metadata if manifest persistence failed
        if rec_ids:
            try:
                store.collection.update(ids=rec_ids, metadatas=old_metas)
            except Exception:
                pass
        return {"success": False, "error": f"Failed to update library manifest: {exc}"}

    try:
        invalidate_lexical_index(lexical_index_dir)
    except Exception:
        pass

    try:
        if Config.GRAPH_DB_PATH.is_file():
            from src.knowledge_graph.graph_store import GraphStore

            GraphStore().update_document_scope(file_id, target_workspace_id, target_collection_id)
    except Exception:
        pass

    try:
        if Config.MULTILINGUAL_RETRIEVAL_ENABLED:
            from src.indexing.multilingual_vector_store import MultilingualVectorStore

            MultilingualVectorStore(persist_dir=store.persist_dir).sync_document_scope(
                file_id, target_workspace_id, target_collection_id
            )
    except Exception:
        pass

    return {
        "success": True,
        "file_id": file_id,
        "workspace_id": target_workspace_id,
        "collection_id": target_collection_id,
        "chunks_updated": len(rec_ids),
        "error": None,
    }
