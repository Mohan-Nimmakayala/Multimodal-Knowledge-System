import json
import os
import re
import shutil
from datetime import datetime, timezone
from pathlib import Path

from config import Config
from src.indexing.embedding_service import EmbeddingService
from src.indexing.vector_store import VectorStore
from src.processing.chunker import compute_content_sha256, generate_document_id
from src.retrieval.lexical_retriever import invalidate_lexical_index
from src.services.collection_service import validate_collection_scope
from src.services.knowledge_service import index_file
from src.services.workspace_service import DEFAULT_COLLECTION_ID, DEFAULT_WORKSPACE_ID


def _sanitize_filename(file_name: str) -> str:
    """Return a safe filesystem basename while preserving the original name for metadata."""
    base = Path(file_name).name if file_name else "uploaded_file"
    safe = re.sub(r"[^A-Za-z0-9._-]", "_", base).lstrip(".")
    return safe or "uploaded_file"


def _safe_upload_path(upload_dir: Path, file_id: str, file_name: str) -> Path:
    """Build a collision-free path inside upload_dir and guard against path traversal."""
    resolved_dir = upload_dir.resolve()
    resolved_dir.mkdir(parents=True, exist_ok=True)
    candidate = (resolved_dir / f"{file_id}_{_sanitize_filename(file_name)}").resolve()
    if not candidate.is_relative_to(resolved_dir):
        raise ValueError("Unsafe upload path detected.")
    return candidate


def _load_manifest(manifest_path: Path) -> dict:
    """Load the persistent JSON library manifest."""
    if not manifest_path.is_file():
        return {"documents": {}}
    try:
        raw = json.loads(manifest_path.read_text(encoding="utf-8"))
        if isinstance(raw, dict) and isinstance(raw.get("documents"), dict):
            return raw
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"Failed to read library manifest: {exc}") from exc
    return {"documents": {}}


def _save_manifest(manifest_path: Path, data: dict) -> None:
    """Atomically persist the library manifest to disk."""
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = manifest_path.with_suffix(".json.tmp")
    payload = json.dumps(data, indent=2, ensure_ascii=False)
    tmp_path.write_text(payload, encoding="utf-8")
    os.replace(tmp_path, manifest_path)


def upload_and_index_file(
    file_name: str,
    file_bytes: bytes,
    embedding_service: EmbeddingService | None = None,
    vector_store: VectorStore | None = None,
    upload_dir: Path = Config.UPLOAD_DIR,
    manifest_path: Path = Config.LIBRARY_MANIFEST_PATH,
    visual_analysis_dir: Path = Config.VISUAL_ANALYSIS_DIR,
    lexical_index_dir: Path = Config.LEXICAL_INDEX_DIR,
    workspace_id: str = DEFAULT_WORKSPACE_ID,
    collection_id: str = DEFAULT_COLLECTION_ID,
    workspace_manifest_path: Path = Config.WORKSPACE_MANIFEST_PATH,
) -> dict:
    """Check scoped duplicates, assign a unique file_id, index content, and persist source + manifest."""
    clean_name = Path(file_name).name if file_name else ""
    if not clean_name or not file_bytes:
        # Delegate to index_file for consistent validation error reporting
        res = index_file(
            clean_name,
            file_bytes,
            embedding_service=embedding_service,
            vector_store=vector_store,
        )
        res["status"] = "failed"
        return res

    try:
        ok_scope, scope_err = validate_collection_scope(
            workspace_id, collection_id, manifest_path=workspace_manifest_path
        )
        if not ok_scope:
            return {
                "success": False,
                "status": "failed",
                "file_id": "",
                "file_name": clean_name,
                "file_type": Path(clean_name).suffix.lower().lstrip("."),
                "chunks_created": 0,
                "vectors_stored": 0,
                "warnings": [],
                "error": scope_err,
            }
        store = vector_store or VectorStore()
        manifest = _load_manifest(manifest_path)
    except Exception as exc:
        return {
            "success": False,
            "status": "failed",
            "file_id": "",
            "file_name": clean_name,
            "file_type": Path(clean_name).suffix.lower().lstrip("."),
            "chunks_created": 0,
            "vectors_stored": 0,
            "warnings": [],
            "error": str(exc),
        }

    content_hash = compute_content_sha256(file_bytes)
    for existing_id, entry in manifest["documents"].items():
        entry_ws = entry.get("workspace_id") or DEFAULT_WORKSPACE_ID
        entry_col = entry.get("collection_id") or DEFAULT_COLLECTION_ID
        if (
            entry.get("content_sha256") == content_hash
            and entry_ws == workspace_id
            and entry_col == collection_id
        ):
            existing_vectors = store.get_by_file_id(existing_id)
            if existing_vectors.get("ids"):
                return {
                    "success": True,
                    "status": "already_exists",
                    "file_id": existing_id,
                    "file_name": clean_name,
                    "file_type": entry.get("file_type", ""),
                    "workspace_id": workspace_id,
                    "collection_id": collection_id,
                    "chunks_created": entry.get("chunks_created", 0),
                    "vectors_stored": len(existing_vectors["ids"]),
                    "existing_entry": entry,
                    "warnings": [
                        f"Identical content is already indexed in this collection as '{entry.get('file_name')}' "
                        f"(ID: {existing_id})."
                    ],
                    "error": None,
                }

    new_file_id = generate_document_id()
    initial_vid = "v1_initial"
    result = index_file(
        clean_name,
        file_bytes,
        embedding_service=embedding_service,
        vector_store=store,
        file_id=new_file_id,
        workspace_id=workspace_id,
        collection_id=collection_id,
        version_id=initial_vid,
        is_current_version=True,
    )
    if not result["success"]:
        result["status"] = "failed"
        return result

    try:
        stored_path = _safe_upload_path(upload_dir, new_file_id, clean_name)
        stored_path.write_bytes(file_bytes)

        visual_analysis = result.get("visual_analysis")
        visual_sidecar_path = ""
        if isinstance(visual_analysis, dict):
            resolved_va_dir = visual_analysis_dir.resolve()
            resolved_va_dir.mkdir(parents=True, exist_ok=True)
            sidecar_file = (resolved_va_dir / f"{new_file_id}.json").resolve()
            if sidecar_file.is_relative_to(resolved_va_dir):
                sidecar_tmp = sidecar_file.with_suffix(".json.tmp")
                sidecar_tmp.write_text(
                    json.dumps(visual_analysis, indent=2, ensure_ascii=False),
                    encoding="utf-8",
                )
                os.replace(sidecar_tmp, sidecar_file)
                visual_sidecar_path = str(sidecar_file)

        now_iso = datetime.now(timezone.utc).isoformat()
        manifest_entry = {
            "file_id": new_file_id,
            "file_name": clean_name,
            "file_type": result["file_type"],
            "workspace_id": workspace_id,
            "collection_id": collection_id,
            "content_sha256": content_hash,
            "stored_path": str(stored_path),
            "file_size_bytes": len(file_bytes),
            "uploaded_at": now_iso,
            "index_status": "indexed",
            "chunks_created": result["chunks_created"],
            "vectors_stored": result["vectors_stored"],
            "current_version_id": initial_vid,
            "version_history": [initial_vid],
            "versions": {
                initial_vid: {
                    "version_id": initial_vid,
                    "version_number": 1,
                    "content_sha256": content_hash,
                    "file_name": clean_name,
                    "file_type": result["file_type"],
                    "file_size_bytes": len(file_bytes),
                    "created_at": now_iso,
                    "stored_path": str(stored_path),
                    "status": "active",
                    "structure_version": "stage12_v1",
                    "embedding_model": Config.EMBEDDING_MODEL,
                    "chunks_created": result["chunks_created"],
                    "vectors_stored": result["vectors_stored"],
                    "indexed_at": now_iso,
                    "change_description": "Initial upload",
                }
            },
        }
        if visual_sidecar_path:
            manifest_entry["visual_analysis_path"] = visual_sidecar_path

        manifest["documents"][new_file_id] = manifest_entry
        _save_manifest(manifest_path, manifest)
        invalidate_lexical_index(lexical_index_dir)
    except Exception as exc:
        # Roll back vectors if persisting the managed source file or manifest failed
        try:
            store.delete_by_file_id(new_file_id)
        except Exception:
            pass
        return {
            "success": False,
            "status": "failed",
            "file_id": new_file_id,
            "file_name": clean_name,
            "file_type": result["file_type"],
            "chunks_created": 0,
            "vectors_stored": 0,
            "warnings": result.get("warnings", []),
            "error": f"Failed to persist uploaded file or manifest: {exc}",
        }

    result["status"] = "indexed"
    result["workspace_id"] = workspace_id
    result["collection_id"] = collection_id
    return result


def list_library(
    vector_store: VectorStore | None = None,
    manifest_path: Path = Config.LIBRARY_MANIFEST_PATH,
    workspace_id: str | None = None,
    collection_id: str | None = None,
) -> dict:
    """List all indexed documents from ChromaDB merged with the upload manifest."""
    try:
        store = vector_store or VectorStore()
        records = store.list_all_records()
        manifest = _load_manifest(manifest_path)
    except Exception as exc:
        return {
            "success": False,
            "documents": [],
            "total_documents": 0,
            "total_chunks": 0,
            "error": str(exc),
        }

    grouped: dict[str, dict] = {}
    for rec_id, meta in zip(records.get("ids") or [], records.get("metadatas") or []):
        meta = meta or {}
        if meta.get("is_current_version") is False:
            continue
        fid = str(meta.get("file_id") or rec_id)
        if fid not in grouped:
            grouped[fid] = {
                "file_id": fid,
                "file_name": meta.get("file_name", "Unknown source"),
                "file_type": meta.get("file_type", "unknown"),
                "workspace_id": meta.get("workspace_id") or DEFAULT_WORKSPACE_ID,
                "collection_id": meta.get("collection_id") or DEFAULT_COLLECTION_ID,
                "chunk_count": 0,
                "page_numbers": set(),
            }
        grouped[fid]["chunk_count"] += 1
        if meta.get("page_number") is not None:
            grouped[fid]["page_numbers"].add(int(meta["page_number"]))

    manifest_docs = manifest.get("documents", {})
    documents: list[dict] = []

    for fid, info in grouped.items():
        m_entry = manifest_docs.get(fid)
        pages = sorted(info["page_numbers"])
        if m_entry:
            doc_ws = m_entry.get("workspace_id") or info["workspace_id"]
            doc_col = m_entry.get("collection_id") or info["collection_id"]
            item = {
                "file_id": fid,
                "file_name": m_entry.get("file_name", info["file_name"]),
                "file_type": m_entry.get("file_type", info["file_type"]),
                "workspace_id": doc_ws,
                "collection_id": doc_col,
                "chunk_count": info["chunk_count"],
                "uploaded_at": m_entry.get("uploaded_at"),
                "file_size_bytes": m_entry.get("file_size_bytes"),
                "stored_path": m_entry.get("stored_path"),
                "index_status": m_entry.get("index_status", "indexed"),
                "managed": True,
                "page_count": len(pages) if pages else None,
                "current_version_id": m_entry.get("current_version_id", "v1_initial"),
                "version_count": len(m_entry.get("versions") or {}) or 1,
                "classification": m_entry.get("classification"),
            }
        else:
            doc_ws = info["workspace_id"]
            doc_col = info["collection_id"]
            item = {
                "file_id": fid,
                "file_name": info["file_name"],
                "file_type": info["file_type"],
                "workspace_id": doc_ws,
                "collection_id": doc_col,
                "chunk_count": info["chunk_count"],
                "uploaded_at": None,
                "file_size_bytes": None,
                "index_status": "indexed (pre-existing)",
                "managed": False,
                "page_count": len(pages) if pages else None,
            }

        if workspace_id is not None and item["workspace_id"] != workspace_id:
            continue
        if collection_id is not None and item["collection_id"] != collection_id:
            continue
        documents.append(item)

    documents.sort(key=lambda d: (d["uploaded_at"] or "", d["file_name"]), reverse=True)
    total_chunks = sum(d["chunk_count"] for d in documents)

    return {
        "success": True,
        "documents": documents,
        "total_documents": len(documents),
        "total_chunks": total_chunks,
        "error": None,
    }


def remove_document(
    file_id: str,
    vector_store: VectorStore | None = None,
    upload_dir: Path = Config.UPLOAD_DIR,
    manifest_path: Path = Config.LIBRARY_MANIFEST_PATH,
    visual_analysis_dir: Path = Config.VISUAL_ANALYSIS_DIR,
    lexical_index_dir: Path = Config.LEXICAL_INDEX_DIR,
) -> dict:
    """Remove an indexed document by file_id from ChromaDB, uploads/, and the manifest."""
    if not file_id:
        return {"success": False, "file_id": "", "vectors_removed": 0, "error": "Missing file_id."}

    try:
        store = vector_store or VectorStore()
        manifest = _load_manifest(manifest_path)
    except Exception as exc:
        return {"success": False, "file_id": file_id, "vectors_removed": 0, "error": str(exc)}

    in_manifest = file_id in manifest["documents"]
    existing_vectors = store.get_by_file_id(file_id)
    has_vectors = bool(existing_vectors.get("ids"))

    if not in_manifest and not has_vectors:
        return {
            "success": False,
            "file_id": file_id,
            "vectors_removed": 0,
            "error": f"Document '{file_id}' was not found in the knowledge library.",
        }

    try:
        vectors_removed = store.delete_by_file_id(file_id)
    except Exception as exc:
        return {
            "success": False,
            "file_id": file_id,
            "vectors_removed": 0,
            "error": f"Failed to delete vectors for '{file_id}': {exc}",
        }

    if in_manifest:
        entry = manifest["documents"][file_id]
        stored_path_str = entry.get("stored_path")
        if stored_path_str:
            try:
                target = Path(stored_path_str).resolve()
                resolved_dir = upload_dir.resolve()
                if target.is_relative_to(resolved_dir) and target.is_file():
                    target.unlink()
            except Exception as exc:
                entry["index_status"] = "vectors_removed_file_cleanup_pending"
                _save_manifest(manifest_path, manifest)
                return {
                    "success": False,
                    "file_id": file_id,
                    "vectors_removed": vectors_removed,
                    "error": (
                        f"Removed {vectors_removed} vector(s), but failed to delete "
                        f"uploaded file: {exc}"
                    ),
                }

        va_path_str = entry.get("visual_analysis_path")
        if va_path_str:
            try:
                va_target = Path(va_path_str).resolve()
                resolved_va_dir = visual_analysis_dir.resolve()
                if va_target.is_relative_to(resolved_va_dir) and va_target.is_file():
                    va_target.unlink()
            except Exception:
                pass

        # Clean up any immutable version files stored under data/document_versions/<file_id>/
        doc_ver_dir = (Config.DOCUMENT_VERSIONS_DIR / file_id).resolve()
        if doc_ver_dir.is_relative_to(Config.DOCUMENT_VERSIONS_DIR.resolve()) and doc_ver_dir.is_dir():
            shutil.rmtree(doc_ver_dir, ignore_errors=True)

        del manifest["documents"][file_id]
        _save_manifest(manifest_path, manifest)
        invalidate_lexical_index(lexical_index_dir)

    try:
        if Config.GRAPH_DB_PATH.is_file():
            from src.knowledge_graph.graph_store import GraphStore

            GraphStore().delete_document_graph_data(file_id)
    except Exception:
        pass

    try:
        if Config.MULTILINGUAL_RETRIEVAL_ENABLED:
            from src.indexing.multilingual_vector_store import MultilingualVectorStore

            MultilingualVectorStore(persist_dir=store.persist_dir).delete_document(file_id)
    except Exception:
        pass

    return {
        "success": True,
        "file_id": file_id,
        "vectors_removed": vectors_removed,
        "error": None,
    }


def reset_library(
    vector_store: VectorStore | None = None,
    upload_dir: Path = Config.UPLOAD_DIR,
    manifest_path: Path = Config.LIBRARY_MANIFEST_PATH,
    visual_analysis_dir: Path = Config.VISUAL_ANALYSIS_DIR,
    lexical_index_dir: Path = Config.LEXICAL_INDEX_DIR,
) -> dict:
    """Clear the ChromaDB collection, managed uploaded files, and manifest safely."""
    errors: list[str] = []
    vectors_removed = 0
    files_removed = 0

    try:
        store = vector_store or VectorStore()
        vectors_removed = store.reset_collection()
    except Exception as exc:
        errors.append(f"Vector store reset failed: {exc}")

    if upload_dir.is_dir():
        for item in upload_dir.iterdir():
            if item.name == ".gitkeep":
                continue
            try:
                if item.is_file():
                    item.unlink()
                    files_removed += 1
            except Exception as exc:
                errors.append(f"Failed to remove '{item.name}': {exc}")

    if visual_analysis_dir.is_dir():
        for item in visual_analysis_dir.iterdir():
            if item.name == ".gitkeep":
                continue
            try:
                if item.is_file():
                    item.unlink()
            except Exception as exc:
                errors.append(f"Failed to remove visual sidecar '{item.name}': {exc}")

    if Config.DOCUMENT_VERSIONS_DIR.is_dir():
        for item in Config.DOCUMENT_VERSIONS_DIR.iterdir():
            if item.name == ".gitkeep":
                continue
            if item.is_dir():
                shutil.rmtree(item, ignore_errors=True)

    try:
        _save_manifest(manifest_path, {"documents": {}})
    except Exception as exc:
        errors.append(f"Manifest reset failed: {exc}")

    try:
        invalidate_lexical_index(lexical_index_dir)
    except Exception as exc:
        errors.append(f"Lexical index reset failed: {exc}")

    return {
        "success": len(errors) == 0,
        "vectors_removed": vectors_removed,
        "files_removed": files_removed,
        "error": "; ".join(errors) if errors else None,
    }


def reprocess_document(
    file_id: str,
    embedding_service: EmbeddingService | None = None,
    vector_store: VectorStore | None = None,
    manifest_path: Path = Config.LIBRARY_MANIFEST_PATH,
    lexical_index_dir: Path = Config.LEXICAL_INDEX_DIR,
) -> dict:
    """Safely reprocess an existing managed document without losing the prior index on failure."""
    if not file_id:
        return {"success": False, "file_id": "", "error": "Missing file_id."}

    try:
        manifest = _load_manifest(manifest_path)
    except Exception as exc:
        return {"success": False, "file_id": file_id, "error": str(exc)}

    entry = manifest.get("documents", {}).get(file_id)
    if not entry:
        return {
            "success": False,
            "file_id": file_id,
            "error": f"Document '{file_id}' is not managed in the library manifest.",
        }

    stored_path = Path(entry.get("stored_path") or "")
    if not stored_path.is_file():
        return {
            "success": False,
            "file_id": file_id,
            "error": f"Stored source file for '{file_id}' could not be found.",
        }

    file_bytes = stored_path.read_bytes()
    cur_vid = entry.get("current_version_id") or "v1_initial"
    result = index_file(
        entry.get("file_name") or stored_path.name,
        file_bytes,
        embedding_service=embedding_service,
        vector_store=vector_store,
        file_id=file_id,
        workspace_id=entry.get("workspace_id") or DEFAULT_WORKSPACE_ID,
        collection_id=entry.get("collection_id") or DEFAULT_COLLECTION_ID,
        version_id=cur_vid,
        is_current_version=True,
    )
    if not result["success"]:
        return {
            "success": False,
            "file_id": file_id,
            "file_name": entry.get("file_name", ""),
            "error": result.get("error") or "Reprocessing failed; previous index preserved.",
        }

    entry["chunks_created"] = result["chunks_created"]
    entry["vectors_stored"] = result["vectors_stored"]
    entry["structure_version"] = "stage12_v1"
    entry["reprocessed_at"] = datetime.now(timezone.utc).isoformat()
    _save_manifest(manifest_path, manifest)

    try:
        invalidate_lexical_index(lexical_index_dir)
    except Exception:
        pass

    try:
        if Config.GRAPH_DB_PATH.is_file():
            from src.knowledge_graph.graph_store import GraphStore

            GraphStore().reset_graph()
    except Exception:
        pass

    return {
        "success": True,
        "file_id": file_id,
        "file_name": entry.get("file_name", ""),
        "chunks_created": result["chunks_created"],
        "vectors_stored": result["vectors_stored"],
        "warnings": result.get("warnings", []),
        "error": None,
    }
