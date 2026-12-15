import json
import os
import shutil
import uuid
from datetime import datetime, timezone
from pathlib import Path

from config import Config
from src.indexing.vector_store import VectorStore

DEFAULT_WORKSPACE_ID = "ws_default"
DEFAULT_WORKSPACE_NAME = "Default Workspace"
DEFAULT_COLLECTION_ID = "col_default"
DEFAULT_COLLECTION_NAME = "General Knowledge"
WORKSPACE_SCHEMA_VERSION = "stage14_v1"


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _default_registry() -> dict:
    now = _now_iso()
    return {
        "schema_version": WORKSPACE_SCHEMA_VERSION,
        "migrated_stages": [],
        "workspaces": {
            DEFAULT_WORKSPACE_ID: {
                "workspace_id": DEFAULT_WORKSPACE_ID,
                "name": DEFAULT_WORKSPACE_NAME,
                "is_default": True,
                "created_at": now,
                "updated_at": now,
            }
        },
        "collections": {
            DEFAULT_COLLECTION_ID: {
                "collection_id": DEFAULT_COLLECTION_ID,
                "workspace_id": DEFAULT_WORKSPACE_ID,
                "name": DEFAULT_COLLECTION_NAME,
                "is_default": True,
                "created_at": now,
                "updated_at": now,
            }
        },
    }


def load_workspace_registry(
    manifest_path: Path = Config.WORKSPACE_MANIFEST_PATH,
) -> dict:
    """Load and validate workspace_manifest.json, creating defaults only when absent."""
    if not manifest_path.is_file():
        reg = _default_registry()
        save_workspace_registry(manifest_path, reg)
        return reg

    try:
        raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(
            f"Workspace registry '{manifest_path.name}' is corrupted and cannot be read: {exc}"
        ) from exc

    if (
        not isinstance(raw, dict)
        or not isinstance(raw.get("workspaces"), dict)
        or not isinstance(raw.get("collections"), dict)
    ):
        raise RuntimeError(
            f"Workspace registry '{manifest_path.name}' has an invalid structure."
        )

    # Ensure default workspace and collection always exist with stable IDs
    changed = False
    now = _now_iso()
    if DEFAULT_WORKSPACE_ID not in raw["workspaces"]:
        raw["workspaces"][DEFAULT_WORKSPACE_ID] = {
            "workspace_id": DEFAULT_WORKSPACE_ID,
            "name": DEFAULT_WORKSPACE_NAME,
            "is_default": True,
            "created_at": now,
            "updated_at": now,
        }
        changed = True
    if DEFAULT_COLLECTION_ID not in raw["collections"]:
        raw["collections"][DEFAULT_COLLECTION_ID] = {
            "collection_id": DEFAULT_COLLECTION_ID,
            "workspace_id": DEFAULT_WORKSPACE_ID,
            "name": DEFAULT_COLLECTION_NAME,
            "is_default": True,
            "created_at": now,
            "updated_at": now,
        }
        changed = True
    if changed:
        save_workspace_registry(manifest_path, raw)
    return raw


def save_workspace_registry(
    manifest_path: Path,
    registry: dict,
) -> None:
    """Validate and atomically persist the workspace registry."""
    if (
        not isinstance(registry, dict)
        or not isinstance(registry.get("workspaces"), dict)
        or not isinstance(registry.get("collections"), dict)
    ):
        raise ValueError("Cannot persist invalid workspace registry structure.")
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = manifest_path.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(registry, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp_path, manifest_path)


def list_workspaces(
    manifest_path: Path = Config.WORKSPACE_MANIFEST_PATH,
) -> list[dict]:
    """Return all workspaces ordered with Default Workspace first, then alphabetically."""
    reg = load_workspace_registry(manifest_path)
    items = list(reg["workspaces"].values())
    items.sort(key=lambda w: (0 if w.get("is_default") else 1, w.get("name", "").lower()))
    return items


def get_workspace(
    workspace_id: str,
    manifest_path: Path = Config.WORKSPACE_MANIFEST_PATH,
) -> dict | None:
    """Return a workspace by ID, or None if not found."""
    reg = load_workspace_registry(manifest_path)
    return reg["workspaces"].get(workspace_id)


def create_workspace(
    name: str,
    manifest_path: Path = Config.WORKSPACE_MANIFEST_PATH,
) -> dict:
    """Create a new workspace with a unique case-insensitive name and stable ID."""
    clean_name = " ".join((name or "").split()).strip()
    if not clean_name:
        return {"success": False, "workspace": None, "error": "Workspace name cannot be empty."}

    reg = load_workspace_registry(manifest_path)
    if any(w.get("name", "").strip().lower() == clean_name.lower() for w in reg["workspaces"].values()):
        return {
            "success": False,
            "workspace": None,
            "error": f"A workspace named '{clean_name}' already exists.",
        }

    now = _now_iso()
    ws_id = f"ws_{uuid.uuid4().hex[:12]}"
    ws_entry = {
        "workspace_id": ws_id,
        "name": clean_name,
        "is_default": False,
        "created_at": now,
        "updated_at": now,
    }
    reg["workspaces"][ws_id] = ws_entry
    save_workspace_registry(manifest_path, reg)
    return {"success": True, "workspace": ws_entry, "error": None}


def rename_workspace(
    workspace_id: str,
    new_name: str,
    manifest_path: Path = Config.WORKSPACE_MANIFEST_PATH,
) -> dict:
    """Rename a workspace without changing its stable workspace_id."""
    clean_name = " ".join((new_name or "").split()).strip()
    if not clean_name:
        return {"success": False, "workspace": None, "error": "New workspace name cannot be empty."}

    reg = load_workspace_registry(manifest_path)
    ws = reg["workspaces"].get(workspace_id)
    if not ws:
        return {"success": False, "workspace": None, "error": f"Workspace '{workspace_id}' not found."}

    for other_id, other in reg["workspaces"].items():
        if other_id != workspace_id and other.get("name", "").strip().lower() == clean_name.lower():
            return {
                "success": False,
                "workspace": None,
                "error": f"Another workspace named '{clean_name}' already exists.",
            }

    ws["name"] = clean_name
    ws["updated_at"] = _now_iso()
    save_workspace_registry(manifest_path, reg)
    return {"success": True, "workspace": ws, "error": None}


def delete_workspace(
    workspace_id: str,
    manifest_path: Path = Config.WORKSPACE_MANIFEST_PATH,
) -> dict:
    """Delete an empty non-default workspace only after all its collections are removed."""
    if workspace_id == DEFAULT_WORKSPACE_ID:
        return {"success": False, "error": "Cannot delete the Default Workspace."}

    reg = load_workspace_registry(manifest_path)
    if workspace_id not in reg["workspaces"]:
        return {"success": False, "error": f"Workspace '{workspace_id}' not found."}

    owned_cols = [
        c for c in reg["collections"].values() if c.get("workspace_id") == workspace_id
    ]
    if owned_cols:
        return {
            "success": False,
            "error": (
                f"Workspace still contains {len(owned_cols)} collection(s). "
                "Empty and delete all collections before deleting the workspace."
            ),
        }

    del reg["workspaces"][workspace_id]
    save_workspace_registry(manifest_path, reg)
    return {"success": True, "error": None}


def migrate_legacy_data(
    vector_store: VectorStore | None = None,
    library_manifest_path: Path = Config.LIBRARY_MANIFEST_PATH,
    workspace_manifest_path: Path = Config.WORKSPACE_MANIFEST_PATH,
) -> dict:
    """Idempotently assign unscoped manifest entries and ChromaDB chunks to the default scope."""
    reg = load_workspace_registry(workspace_manifest_path)
    manifest_updated = 0
    chroma_updated = 0

    # 1. Migrate library_manifest.json entries missing workspace_id / collection_id
    if library_manifest_path.is_file():
        raw_manifest = json.loads(library_manifest_path.read_text(encoding="utf-8"))
        docs = raw_manifest.get("documents") or {}
        needs_save = False
        for entry in docs.values():
            if not entry.get("workspace_id") or not entry.get("collection_id"):
                entry.setdefault("workspace_id", DEFAULT_WORKSPACE_ID)
                entry.setdefault("collection_id", DEFAULT_COLLECTION_ID)
                if not entry.get("workspace_id"):
                    entry["workspace_id"] = DEFAULT_WORKSPACE_ID
                if not entry.get("collection_id"):
                    entry["collection_id"] = DEFAULT_COLLECTION_ID
                manifest_updated += 1
                needs_save = True
        if needs_save:
            backup_path = library_manifest_path.with_suffix(".json.bak")
            if not backup_path.exists():
                shutil.copy2(library_manifest_path, backup_path)
            tmp_path = library_manifest_path.with_suffix(".json.tmp")
            tmp_path.write_text(
                json.dumps(raw_manifest, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            os.replace(tmp_path, library_manifest_path)

    # 2. Migrate ChromaDB records missing workspace_id / collection_id
    store = vector_store or VectorStore()
    if store.count() > 0:
        all_recs = store.collection.get(include=["metadatas"])
        ids = all_recs.get("ids") or []
        metas = all_recs.get("metadatas") or []

        # Build file_id -> (workspace_id, collection_id) lookup from manifest if available
        file_scope_map: dict[str, tuple[str, str]] = {}
        if library_manifest_path.is_file():
            raw_m = json.loads(library_manifest_path.read_text(encoding="utf-8"))
            for fid, entry in (raw_m.get("documents") or {}).items():
                file_scope_map[fid] = (
                    entry.get("workspace_id") or DEFAULT_WORKSPACE_ID,
                    entry.get("collection_id") or DEFAULT_COLLECTION_ID,
                )

        upd_ids: list[str] = []
        upd_metas: list[dict] = []
        for cid, meta in zip(ids, metas):
            m = dict(meta or {})
            if not m.get("workspace_id") or not m.get("collection_id"):
                fid = str(m.get("file_id") or "")
                ws_id, col_id = file_scope_map.get(
                    fid, (DEFAULT_WORKSPACE_ID, DEFAULT_COLLECTION_ID)
                )
                m["workspace_id"] = ws_id
                m["collection_id"] = col_id
                if not fid and "legacy_unmanaged" not in m:
                    m["legacy_unmanaged"] = True
                upd_ids.append(cid)
                upd_metas.append(m)

        if upd_ids:
            store.collection.update(ids=upd_ids, metadatas=upd_metas)
            chroma_updated = len(upd_ids)

    if WORKSPACE_SCHEMA_VERSION not in (reg.get("migrated_stages") or []):
        reg.setdefault("migrated_stages", []).append(WORKSPACE_SCHEMA_VERSION)
        save_workspace_registry(workspace_manifest_path, reg)

    return {
        "success": True,
        "manifest_updated": manifest_updated,
        "chroma_updated": chroma_updated,
        "schema_version": WORKSPACE_SCHEMA_VERSION,
    }
