import json
import os
import re
import shutil
import uuid
from datetime import datetime, timezone
from pathlib import Path

from config import Config
from src.indexing.embedding_service import EmbeddingService
from src.indexing.vector_store import VectorStore
from src.processing.chunker import compute_content_sha256
from src.retrieval.lexical_retriever import invalidate_lexical_index
from src.services.knowledge_service import index_file


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sanitize_filename(file_name: str) -> str:
    base = Path(file_name).name if file_name else "document"
    safe = re.sub(r"[^A-Za-z0-9._-]", "_", base).lstrip(".")
    return safe or "document"


def _safe_version_path(
    versions_dir: Path,
    file_id: str,
    version_id: str,
    file_name: str,
) -> Path:
    resolved_dir = versions_dir.resolve()
    target = (resolved_dir / file_id / version_id / _sanitize_filename(file_name)).resolve()
    if not target.is_relative_to(resolved_dir):
        raise ValueError("Unsafe version storage path detected.")
    target.parent.mkdir(parents=True, exist_ok=True)
    return target


def _load_manifest(manifest_path: Path) -> dict:
    if not manifest_path.is_file():
        return {"documents": {}}
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    if isinstance(raw, dict) and isinstance(raw.get("documents"), dict):
        return raw
    return {"documents": {}}


def _save_manifest(manifest_path: Path, data: dict) -> None:
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = manifest_path.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp_path, manifest_path)


def generate_version_id(version_number: int) -> str:
    """Generate a unique, ordered version identifier."""
    return f"v{version_number}_{uuid.uuid4().hex[:8]}"


def _set_version_active_flag_in_chroma(
    store: VectorStore,
    file_id: str,
    version_id: str,
    is_current: bool,
    classification_meta: dict | None = None,
) -> int:
    """Update is_current_version (and optional confirmed classification) on a version's chunks."""
    if store.count() == 0:
        return 0
    res = store.collection.get(
        where={"$and": [{"file_id": file_id}, {"version_id": version_id}]},
        include=["metadatas"],
    )
    ids = res.get("ids") or []
    metas = res.get("metadatas") or []
    if not ids:
        return 0
    new_metas = []
    for meta in metas:
        m = dict(meta or {})
        m["is_current_version"] = bool(is_current)
        if classification_meta:
            for k, v in classification_meta.items():
                if v is not None and v != "":
                    m[k] = v
        new_metas.append(m)
    store.collection.update(ids=ids, metadatas=new_metas)
    return len(ids)


def _classification_chroma_fields(entry: dict) -> dict:
    cls = entry.get("classification") or {}
    if not cls:
        return {}
    out: dict = {}
    if cls.get("document_type"):
        out["document_type"] = str(cls["document_type"])
    topics = cls.get("topics") or []
    tags = cls.get("tags") or []
    if topics:
        out["topics_text"] = "|".join(str(t).strip().lower() for t in topics if str(t).strip())
    if tags:
        out["tags_text"] = "|".join(str(t).strip().lower() for t in tags if str(t).strip())
    return out


def migrate_versioning_data(
    vector_store: VectorStore | None = None,
    manifest_path: Path = Config.LIBRARY_MANIFEST_PATH,
) -> dict:
    """Idempotently initialize v1_initial version records on existing managed documents."""
    manifest = _load_manifest(manifest_path)
    docs = manifest.get("documents") or {}
    manifest_updated = 0
    chroma_updated = 0

    for fid, entry in docs.items():
        if not entry.get("current_version_id") or not entry.get("versions"):
            vid = "v1_initial"
            entry["current_version_id"] = vid
            entry["version_history"] = [vid]
            entry["versions"] = {
                vid: {
                    "version_id": vid,
                    "version_number": 1,
                    "content_sha256": entry.get("content_sha256", ""),
                    "file_name": entry.get("file_name", ""),
                    "file_type": entry.get("file_type", ""),
                    "file_size_bytes": entry.get("file_size_bytes", 0),
                    "created_at": entry.get("uploaded_at") or _now_iso(),
                    "stored_path": entry.get("stored_path", ""),
                    "status": "active",
                    "structure_version": entry.get("structure_version", "stage12_v1"),
                    "embedding_model": Config.EMBEDDING_MODEL,
                    "chunks_created": entry.get("chunks_created", 0),
                    "vectors_stored": entry.get("vectors_stored", 0),
                    "indexed_at": entry.get("uploaded_at") or _now_iso(),
                    "change_description": "Initial version",
                }
            }
            manifest_updated += 1

    if manifest_updated > 0:
        _save_manifest(manifest_path, manifest)

    store = vector_store or VectorStore()
    if store.count() > 0:
        all_recs = store.collection.get(include=["metadatas"])
        upd_ids: list[str] = []
        upd_metas: list[dict] = []
        for cid, meta in zip(all_recs.get("ids") or [], all_recs.get("metadatas") or []):
            m = dict(meta or {})
            fid = str(m.get("file_id") or "")
            if fid in docs and (not m.get("version_id") or "is_current_version" not in m):
                m["version_id"] = docs[fid].get("current_version_id", "v1_initial")
                m["is_current_version"] = True
                upd_ids.append(cid)
                upd_metas.append(m)
        if upd_ids:
            store.collection.update(ids=upd_ids, metadatas=upd_metas)
            chroma_updated = len(upd_ids)

    return {
        "success": True,
        "manifest_updated": manifest_updated,
        "chroma_updated": chroma_updated,
    }


def get_document_versions(
    file_id: str,
    manifest_path: Path = Config.LIBRARY_MANIFEST_PATH,
) -> list[dict]:
    """Return ordered version history for a logical document."""
    if not file_id:
        return []
    manifest = _load_manifest(manifest_path)
    entry = (manifest.get("documents") or {}).get(file_id)
    if not entry:
        return []
    cur_vid = entry.get("current_version_id", "")
    versions_map = entry.get("versions") or {}
    history = entry.get("version_history") or list(versions_map.keys())
    out: list[dict] = []
    for vid in history:
        v = versions_map.get(vid)
        if not v:
            continue
        item = dict(v)
        item["is_current"] = vid == cur_vid
        out.append(item)
    return out


def get_current_version(
    file_id: str,
    manifest_path: Path = Config.LIBRARY_MANIFEST_PATH,
) -> dict | None:
    """Return the active version record for a logical document, or None."""
    manifest = _load_manifest(manifest_path)
    entry = (manifest.get("documents") or {}).get(file_id)
    if not entry:
        return None
    cur_vid = entry.get("current_version_id", "")
    v = (entry.get("versions") or {}).get(cur_vid)
    if not v:
        return None
    item = dict(v)
    item["is_current"] = True
    return item


def get_version_details(
    file_id: str,
    version_id: str,
    manifest_path: Path = Config.LIBRARY_MANIFEST_PATH,
) -> dict | None:
    """Return a specific version record for a logical document, or None."""
    manifest = _load_manifest(manifest_path)
    entry = (manifest.get("documents") or {}).get(file_id)
    if not entry:
        return None
    v = (entry.get("versions") or {}).get(version_id)
    if not v:
        return None
    item = dict(v)
    item["is_current"] = version_id == entry.get("current_version_id")
    return item


def create_document_version(
    file_id: str,
    file_name: str,
    file_bytes: bytes,
    change_description: str = "",
    embedding_service: EmbeddingService | None = None,
    vector_store: VectorStore | None = None,
    versions_dir: Path = Config.DOCUMENT_VERSIONS_DIR,
    manifest_path: Path = Config.LIBRARY_MANIFEST_PATH,
    lexical_index_dir: Path = Config.LEXICAL_INDEX_DIR,
) -> dict:
    """Create and atomically activate a new immutable content version for an existing file_id."""
    if not file_id or not file_bytes:
        return {"success": False, "status": "failed", "error": "Missing file_id or empty file content."}

    manifest = _load_manifest(manifest_path)
    entry = (manifest.get("documents") or {}).get(file_id)
    if not entry:
        return {"success": False, "status": "failed", "error": f"Document '{file_id}' not found."}

    content_hash = compute_content_sha256(file_bytes)
    cur_vid = entry.get("current_version_id", "")
    versions_map = entry.get("versions") or {}

    # Duplicate-content check across existing versions of this logical document
    for existing_vid, v_rec in versions_map.items():
        if v_rec.get("content_sha256") == content_hash:
            if existing_vid == cur_vid:
                return {
                    "success": True,
                    "status": "unchanged",
                    "file_id": file_id,
                    "version_id": existing_vid,
                    "message": "Uploaded content matches the active version; no new version created.",
                    "error": None,
                }
            restored = restore_document_version(
                file_id=file_id,
                version_id=existing_vid,
                embedding_service=embedding_service,
                vector_store=vector_store,
                manifest_path=manifest_path,
                lexical_index_dir=lexical_index_dir,
            )
            restored["status"] = "reactivated_existing_version"
            return restored

    next_num = len(versions_map) + 1
    new_vid = generate_version_id(next_num)
    clean_name = Path(file_name).name if file_name else entry.get("file_name", "document")
    ws_id = entry.get("workspace_id")
    conv_id = entry.get("conversation_id")
    scope_type = entry.get("scope_type") or ("workspace" if ws_id else ("conversation" if conv_id else None))
    scope_id = entry.get("scope_id") or ws_id or conv_id

    try:
        stored_path = _safe_version_path(versions_dir, file_id, new_vid, clean_name)
        stored_path.write_bytes(file_bytes)
    except Exception as exc:
        return {"success": False, "status": "failed", "error": f"Failed to store version bytes: {exc}"}

    store = vector_store or VectorStore()
    embedder = embedding_service or EmbeddingService()

    # Stage new chunks as inactive (is_current_version=False)
    idx_res = index_file(
        clean_name,
        file_bytes,
        embedding_service=embedder,
        vector_store=store,
        file_id=file_id,
        workspace_id=ws_id,
        scope_type=scope_type,
        scope_id=scope_id,
        conversation_id=conv_id,
        version_id=new_vid,
        is_current_version=False,
    )
    if not idx_res["success"]:
        try:
            shutil.rmtree(stored_path.parent, ignore_errors=True)
        except Exception:
            pass
        return {
            "success": False,
            "status": "failed",
            "file_id": file_id,
            "version_id": new_vid,
            "error": idx_res.get("error") or "Failed to index new version; previous version preserved.",
        }

    # Activate new version and demote previous active version
    cls_fields = _classification_chroma_fields(entry)
    try:
        if cur_vid:
            _set_version_active_flag_in_chroma(store, file_id, cur_vid, is_current=False)
            if cur_vid in versions_map:
                versions_map[cur_vid]["status"] = "historical"
        _set_version_active_flag_in_chroma(
            store, file_id, new_vid, is_current=True, classification_meta=cls_fields
        )
    except Exception as exc:
        # Roll back staged chunks on activation failure
        try:
            staged = store.collection.get(
                where={"$and": [{"file_id": file_id}, {"version_id": new_vid}]}, include=[]
            )
            if staged.get("ids"):
                store.collection.delete(ids=staged["ids"])
            if cur_vid:
                _set_version_active_flag_in_chroma(store, file_id, cur_vid, is_current=True)
        except Exception:
            pass
        return {"success": False, "status": "failed", "error": f"Version activation failed: {exc}"}

    now = _now_iso()
    versions_map[new_vid] = {
        "version_id": new_vid,
        "version_number": next_num,
        "content_sha256": content_hash,
        "file_name": clean_name,
        "file_type": idx_res["file_type"],
        "file_size_bytes": len(file_bytes),
        "created_at": now,
        "stored_path": str(stored_path),
        "status": "active",
        "structure_version": "stage12_v1",
        "embedding_model": Config.EMBEDDING_MODEL,
        "chunks_created": idx_res["chunks_created"],
        "vectors_stored": idx_res["vectors_stored"],
        "indexed_at": now,
        "change_description": change_description.strip() if change_description else f"Version {next_num}",
    }
    entry["versions"] = versions_map
    entry.setdefault("version_history", []).append(new_vid)
    entry["current_version_id"] = new_vid
    entry["file_name"] = clean_name
    entry["file_type"] = idx_res["file_type"]
    entry["content_sha256"] = content_hash
    entry["stored_path"] = str(stored_path)
    entry["file_size_bytes"] = len(file_bytes)
    entry["chunks_created"] = idx_res["chunks_created"]
    entry["vectors_stored"] = idx_res["vectors_stored"]

    _save_manifest(manifest_path, manifest)
    try:
        invalidate_lexical_index(lexical_index_dir)
    except Exception:
        pass

    try:
        if cur_vid and Config.GRAPH_DB_PATH.is_file():
            from src.knowledge_graph.graph_store import GraphStore

            GraphStore().set_version_current_status(file_id, cur_vid, is_current=False)
    except Exception:
        pass

    try:
        if cur_vid and Config.MULTILINGUAL_RETRIEVAL_ENABLED:
            from src.indexing.multilingual_vector_store import MultilingualVectorStore

            MultilingualVectorStore(persist_dir=store.persist_dir).set_version_current_status(
                file_id, cur_vid, is_current=False
            )
    except Exception:
        pass

    return {
        "success": True,
        "status": "created",
        "file_id": file_id,
        "version_id": new_vid,
        "version_number": next_num,
        "chunks_created": idx_res["chunks_created"],
        "vectors_stored": idx_res["vectors_stored"],
        "warnings": idx_res.get("warnings", []),
        "error": None,
    }


def restore_document_version(
    file_id: str,
    version_id: str,
    embedding_service: EmbeddingService | None = None,
    vector_store: VectorStore | None = None,
    manifest_path: Path = Config.LIBRARY_MANIFEST_PATH,
    lexical_index_dir: Path = Config.LEXICAL_INDEX_DIR,
) -> dict:
    """Restore a historical version as the active version without losing version history."""
    if not file_id or not version_id:
        return {"success": False, "error": "Missing file_id or version_id."}

    manifest = _load_manifest(manifest_path)
    entry = (manifest.get("documents") or {}).get(file_id)
    if not entry:
        return {"success": False, "error": f"Document '{file_id}' not found."}

    versions_map = entry.get("versions") or {}
    target_v = versions_map.get(version_id)
    if not target_v:
        return {"success": False, "error": f"Version '{version_id}' not found for '{file_id}'."}

    cur_vid = entry.get("current_version_id", "")
    if version_id == cur_vid:
        return {
            "success": True,
            "status": "already_current",
            "file_id": file_id,
            "version_id": version_id,
            "error": None,
        }

    stored_path = Path(target_v.get("stored_path") or "")
    if not stored_path.is_file():
        return {
            "success": False,
            "error": f"Stored original file for version '{version_id}' is missing.",
        }

    store = vector_store or VectorStore()
    ws_id = entry.get("workspace_id")
    conv_id = entry.get("conversation_id")
    scope_type = entry.get("scope_type") or ("workspace" if ws_id else ("conversation" if conv_id else None))
    scope_id = entry.get("scope_id") or ws_id or conv_id
    cls_fields = _classification_chroma_fields(entry)

    existing_target = store.collection.get(
        where={"$and": [{"file_id": file_id}, {"version_id": version_id}]},
        include=[],
    )
    if not existing_target.get("ids"):
        embedder = embedding_service or EmbeddingService()
        idx_res = index_file(
            target_v.get("file_name") or entry.get("file_name", "document"),
            stored_path.read_bytes(),
            embedding_service=embedder,
            vector_store=store,
            file_id=file_id,
            workspace_id=ws_id,
            scope_type=scope_type,
            scope_id=scope_id,
            conversation_id=conv_id,
            version_id=version_id,
            is_current_version=False,
        )
        if not idx_res["success"]:
            return {
                "success": False,
                "error": idx_res.get("error") or f"Failed to re-index version '{version_id}'.",
            }
        target_v["chunks_created"] = idx_res["chunks_created"]
        target_v["vectors_stored"] = idx_res["vectors_stored"]

    if cur_vid:
        _set_version_active_flag_in_chroma(store, file_id, cur_vid, is_current=False)
        if cur_vid in versions_map:
            versions_map[cur_vid]["status"] = "historical"

    _set_version_active_flag_in_chroma(
        store, file_id, version_id, is_current=True, classification_meta=cls_fields
    )
    target_v["status"] = "active"
    target_v["restored_at"] = _now_iso()

    entry["current_version_id"] = version_id
    entry["file_name"] = target_v.get("file_name", entry.get("file_name", ""))
    entry["file_type"] = target_v.get("file_type", entry.get("file_type", ""))
    entry["content_sha256"] = target_v.get("content_sha256", entry.get("content_sha256", ""))
    entry["stored_path"] = str(stored_path)
    entry["file_size_bytes"] = target_v.get("file_size_bytes", entry.get("file_size_bytes", 0))
    entry["chunks_created"] = target_v.get("chunks_created", entry.get("chunks_created", 0))
    entry["vectors_stored"] = target_v.get("vectors_stored", entry.get("vectors_stored", 0))

    _save_manifest(manifest_path, manifest)
    try:
        invalidate_lexical_index(lexical_index_dir)
    except Exception:
        pass

    try:
        if Config.GRAPH_DB_PATH.is_file():
            from src.knowledge_graph.graph_store import GraphStore

            gs = GraphStore()
            if cur_vid:
                gs.set_version_current_status(file_id, cur_vid, is_current=False)
            gs.set_version_current_status(file_id, version_id, is_current=True)
    except Exception:
        pass

    try:
        if Config.MULTILINGUAL_RETRIEVAL_ENABLED:
            from src.indexing.multilingual_vector_store import MultilingualVectorStore

            ml = MultilingualVectorStore(persist_dir=store.persist_dir)
            if cur_vid:
                ml.set_version_current_status(file_id, cur_vid, is_current=False)
            ml.set_version_current_status(file_id, version_id, is_current=True)
    except Exception:
        pass

    return {
        "success": True,
        "status": "restored",
        "file_id": file_id,
        "version_id": version_id,
        "previous_version_id": cur_vid,
        "error": None,
    }
