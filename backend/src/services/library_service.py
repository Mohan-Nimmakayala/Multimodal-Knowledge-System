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
from src.services.conversation_service import get_conversation
from src.services.knowledge_service import index_file
from src.services.workspace_service import get_workspace


def resolve_library_scope(
    workspace_id: str | None = None,
    conversation_id: str | None = None,
    workspace_manifest_path: Path = Config.WORKSPACE_MANIFEST_PATH,
    conversations_dir: Path = Config.CONVERSATIONS_DIR,
) -> tuple[str | None, str | None, str | None]:
    """Resolve and validate exactly one ownership scope: workspace or conversation."""
    ws = workspace_id.strip() if isinstance(workspace_id, str) and workspace_id.strip() else None
    conv_id = conversation_id.strip() if isinstance(conversation_id, str) and conversation_id.strip() else None
    if bool(ws) == bool(conv_id):
        return None, None, "Exactly one of workspace_id or conversation_id must be provided."
    if ws:
        if not get_workspace(ws, manifest_path=workspace_manifest_path):
            return None, None, f"Workspace '{ws}' does not exist."
        return "workspace", ws, None
    conv = get_conversation(conv_id, conversations_dir=conversations_dir)
    if not conv:
        return None, None, f"Conversation '{conv_id}' does not exist."
    if conv.get("workspace_id"):
        return "workspace", str(conv["workspace_id"]), None
    return "conversation", conv_id, None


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
    workspace_id: str | None = None,
    conversation_id: str | None = None,
    workspace_manifest_path: Path = Config.WORKSPACE_MANIFEST_PATH,
    conversations_dir: Path = Config.CONVERSATIONS_DIR,
    enable_vision: bool | None = None,
    vision_provider: str | None = None,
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
        if workspace_id is None and conversation_id is None:
            scope_type, scope_id = "workspace", "ws_default"
        else:
            scope_type, scope_id, scope_err = resolve_library_scope(
                workspace_id=workspace_id,
                conversation_id=conversation_id,
                workspace_manifest_path=workspace_manifest_path,
                conversations_dir=conversations_dir,
            )
            if not scope_type or not scope_id:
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

    eff_ws_id = scope_id if scope_type == "workspace" else None
    eff_conv_id = scope_id if scope_type == "conversation" else None

    content_hash = compute_content_sha256(file_bytes)
    for existing_id, entry in manifest["documents"].items():
        e_st = entry.get("scope_type") or ("workspace" if entry.get("workspace_id") else "conversation")
        e_sid = entry.get("scope_id") or entry.get("workspace_id") or entry.get("conversation_id")
        if (
            entry.get("content_sha256") == content_hash
            and e_st == scope_type
            and e_sid == scope_id
        ):
            existing_vectors = store.get_by_file_id(existing_id)
            if existing_vectors.get("ids"):
                return {
                    "success": True,
                    "status": "already_exists",
                    "file_id": existing_id,
                    "file_name": clean_name,
                    "file_type": entry.get("file_type", ""),
                    "scope_type": scope_type,
                    "scope_id": scope_id,
                    "workspace_id": eff_ws_id,
                    "conversation_id": eff_conv_id,
                    "chunks_created": entry.get("chunks_created", 0),
                    "vectors_stored": len(existing_vectors["ids"]),
                    "existing_entry": entry,
                    "warnings": [
                        f"Identical content is already indexed in this {scope_type} library as '{entry.get('file_name')}' "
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
        workspace_id=eff_ws_id,
        scope_type=scope_type,
        scope_id=scope_id,
        conversation_id=eff_conv_id,
        version_id=initial_vid,
        is_current_version=True,
        enable_vision=enable_vision,
        vision_provider=vision_provider,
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

        persisted_ids = store.get_by_file_id(new_file_id).get("ids") or []
        persisted_count = len(persisted_ids)
        computed_status = (
            "indexed"
            if persisted_count > 0 and persisted_count == result["chunks_created"]
            else ("partial" if persisted_count > 0 else "failed")
        )
        now_iso = datetime.now(timezone.utc).isoformat()
        manifest_entry = {
            "file_id": new_file_id,
            "file_name": clean_name,
            "file_type": result["file_type"],
            "scope_type": scope_type,
            "scope_id": scope_id,
            "workspace_id": eff_ws_id,
            "conversation_id": eff_conv_id,
            "content_sha256": content_hash,
            "stored_path": str(stored_path),
            "file_size_bytes": len(file_bytes),
            "uploaded_at": now_iso,
            "indexed_at": now_iso if persisted_count > 0 else None,
            "index_status": computed_status,
            "chunk_count": persisted_count,
            "chroma_chunk_count": persisted_count,
            "chunks_created": result["chunks_created"],
            "vectors_stored": persisted_count,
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
    result["scope_type"] = scope_type
    result["scope_id"] = scope_id
    result["workspace_id"] = eff_ws_id
    result["conversation_id"] = eff_conv_id
    return result


def list_library(
    vector_store: VectorStore | None = None,
    manifest_path: Path = Config.LIBRARY_MANIFEST_PATH,
    workspace_id: str | None = None,
    conversation_id: str | None = None,
    scope_type: str | None = None,
    scope_id: str | None = None,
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

    eff_scope_type = scope_type
    eff_scope_id = scope_id
    if not eff_scope_type:
        if workspace_id:
            eff_scope_type = "workspace"
            eff_scope_id = workspace_id
        elif conversation_id:
            eff_scope_type = "conversation"
            eff_scope_id = conversation_id

    grouped: dict[str, dict] = {}
    for rec_id, meta in zip(records.get("ids") or [], records.get("metadatas") or []):
        meta = meta or {}
        if meta.get("is_current_version") is False:
            continue
        fid = str(meta.get("file_id") or rec_id)
        if fid not in grouped:
            m_st = meta.get("scope_type") or ("workspace" if meta.get("workspace_id") else ("conversation" if meta.get("conversation_id") else None))
            m_sid = meta.get("scope_id") or meta.get("workspace_id") or meta.get("conversation_id")
            grouped[fid] = {
                "file_id": fid,
                "file_name": meta.get("file_name", "Unknown source"),
                "file_type": meta.get("file_type", "unknown"),
                "scope_type": m_st,
                "scope_id": m_sid,
                "workspace_id": meta.get("workspace_id") or None,
                "conversation_id": meta.get("conversation_id") or None,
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
            doc_st = m_entry.get("scope_type") or info["scope_type"] or ("workspace" if m_entry.get("workspace_id") else None)
            doc_sid = m_entry.get("scope_id") or info["scope_id"] or m_entry.get("workspace_id") or m_entry.get("conversation_id")
            doc_ws = m_entry.get("workspace_id") or (doc_sid if doc_st == "workspace" else None)
            doc_conv = m_entry.get("conversation_id") or (doc_sid if doc_st == "conversation" else None)
            item = {
                "file_id": fid,
                "file_name": m_entry.get("file_name", info["file_name"]),
                "file_type": m_entry.get("file_type", info["file_type"]),
                "scope_type": doc_st,
                "scope_id": doc_sid,
                "workspace_id": doc_ws,
                "conversation_id": doc_conv,
                "chunk_count": info["chunk_count"],
                "chroma_chunk_count": info["chunk_count"],
                "uploaded_at": m_entry.get("uploaded_at"),
                "indexed_at": m_entry.get("indexed_at") or m_entry.get("uploaded_at"),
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
            item = {
                "file_id": fid,
                "file_name": info["file_name"],
                "file_type": info["file_type"],
                "scope_type": info["scope_type"],
                "scope_id": info["scope_id"],
                "workspace_id": info["workspace_id"],
                "conversation_id": info["conversation_id"],
                "chunk_count": info["chunk_count"],
                "chroma_chunk_count": info["chunk_count"],
                "uploaded_at": None,
                "indexed_at": None,
                "file_size_bytes": None,
                "index_status": "indexed (pre-existing)",
                "managed": False,
                "page_count": len(pages) if pages else None,
            }

        if eff_scope_type and eff_scope_id:
            if item.get("scope_type") != eff_scope_type or item.get("scope_id") != eff_scope_id:
                continue
        documents.append(item)

    # Include manifest-only entries whose chunks are missing/pending so they are not silently hidden or shown as 0 indexed
    for fid, m_entry in manifest_docs.items():
        if fid in grouped:
            continue
        doc_st = m_entry.get("scope_type") or ("workspace" if m_entry.get("workspace_id") else ("conversation" if m_entry.get("conversation_id") else None))
        doc_sid = m_entry.get("scope_id") or m_entry.get("workspace_id") or m_entry.get("conversation_id")
        if eff_scope_type and eff_scope_id:
            if doc_st != eff_scope_type or doc_sid != eff_scope_id:
                continue
        raw_status = m_entry.get("index_status") or "pending"
        safe_status = "unavailable" if raw_status == "indexed" else raw_status
        documents.append(
            {
                "file_id": fid,
                "file_name": m_entry.get("file_name", "Unknown source"),
                "file_type": m_entry.get("file_type", "unknown"),
                "scope_type": doc_st,
                "scope_id": doc_sid,
                "workspace_id": m_entry.get("workspace_id"),
                "conversation_id": m_entry.get("conversation_id"),
                "chunk_count": None,
                "chroma_chunk_count": 0,
                "uploaded_at": m_entry.get("uploaded_at"),
                "indexed_at": m_entry.get("indexed_at"),
                "file_size_bytes": m_entry.get("file_size_bytes"),
                "stored_path": m_entry.get("stored_path"),
                "index_status": safe_status,
                "managed": True,
                "page_count": None,
                "current_version_id": m_entry.get("current_version_id", "v1_initial"),
                "version_count": len(m_entry.get("versions") or {}) or 1,
                "classification": m_entry.get("classification"),
            }
        )

    documents.sort(key=lambda d: (d["uploaded_at"] or "", d["file_name"]), reverse=True)
    total_chunks = sum(d["chunk_count"] or 0 for d in documents)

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


def document_belongs_to_scope(
    file_id: str,
    scope_type: str,
    scope_id: str,
    manifest_path: Path = Config.LIBRARY_MANIFEST_PATH,
    vector_store: VectorStore | None = None,
) -> bool | None:
    """Return True if file_id belongs to (scope_type, scope_id), False if owned elsewhere, None if missing."""
    manifest = _load_manifest(manifest_path)
    entry = (manifest.get("documents") or {}).get(file_id)
    if entry:
        e_st = entry.get("scope_type") or ("workspace" if entry.get("workspace_id") else ("conversation" if entry.get("conversation_id") else None))
        e_sid = entry.get("scope_id") or entry.get("workspace_id") or entry.get("conversation_id")
        return e_st == scope_type and e_sid == scope_id
    if vector_store is not None:
        vecs = vector_store.get_by_file_id(file_id)
        metas = vecs.get("metadatas") or []
        if metas:
            m = metas[0] or {}
            m_st = m.get("scope_type") or ("workspace" if m.get("workspace_id") else ("conversation" if m.get("conversation_id") else None))
            m_sid = m.get("scope_id") or m.get("workspace_id") or m.get("conversation_id")
            return m_st == scope_type and m_sid == scope_id
    return None


def transfer_conversation_documents_to_workspace(
    conversation_id: str,
    target_workspace_id: str,
    vector_store: VectorStore | None = None,
    upload_dir: Path = Config.UPLOAD_DIR,
    manifest_path: Path = Config.LIBRARY_MANIFEST_PATH,
    visual_analysis_dir: Path = Config.VISUAL_ANALYSIS_DIR,
    lexical_index_dir: Path = Config.LEXICAL_INDEX_DIR,
) -> dict:
    """Move standalone conversation documents into target_workspace_id without duplicate indexing."""
    store = vector_store or VectorStore()
    manifest = _load_manifest(manifest_path)
    docs = manifest.get("documents") or {}

    existing_ws_hashes: set[str] = set()
    for entry in docs.values():
        e_st = entry.get("scope_type") or ("workspace" if entry.get("workspace_id") else None)
        e_sid = entry.get("scope_id") or entry.get("workspace_id")
        if e_st == "workspace" and e_sid == target_workspace_id and entry.get("content_sha256"):
            existing_ws_hashes.add(entry["content_sha256"])

    conv_doc_ids = [
        fid
        for fid, entry in docs.items()
        if (entry.get("scope_type") == "conversation" and entry.get("scope_id") == conversation_id)
        or (not entry.get("scope_type") and entry.get("conversation_id") == conversation_id)
    ]

    transferred = 0
    deduplicated = 0
    for fid in conv_doc_ids:
        entry = docs.get(fid)
        if not entry:
            continue
        sha = entry.get("content_sha256")
        if sha and sha in existing_ws_hashes:
            remove_document(
                fid,
                vector_store=store,
                upload_dir=upload_dir,
                manifest_path=manifest_path,
                visual_analysis_dir=visual_analysis_dir,
                lexical_index_dir=lexical_index_dir,
            )
            manifest = _load_manifest(manifest_path)
            docs = manifest.get("documents") or {}
            deduplicated += 1
            continue

        entry["scope_type"] = "workspace"
        entry["scope_id"] = target_workspace_id
        entry["workspace_id"] = target_workspace_id
        entry["conversation_id"] = None
        entry.pop("collection_id", None)
        if sha:
            existing_ws_hashes.add(sha)

        recs = store.get_by_file_id(fid)
        ids = recs.get("ids") or []
        metas = recs.get("metadatas") or []
        if ids:
            new_metas = []
            for m in metas:
                nm = dict(m or {})
                nm["scope_type"] = "workspace"
                nm["scope_id"] = target_workspace_id
                nm["workspace_id"] = target_workspace_id
                nm.pop("conversation_id", None)
                nm.pop("collection_id", None)
                new_metas.append(nm)
            store.collection.update(ids=ids, metadatas=new_metas)
        transferred += 1

    _save_manifest(manifest_path, manifest)
    invalidate_lexical_index(lexical_index_dir)
    return {
        "success": True,
        "transferred": transferred,
        "deduplicated": deduplicated,
    }


def reset_library(
    vector_store: VectorStore | None = None,
    upload_dir: Path = Config.UPLOAD_DIR,
    manifest_path: Path = Config.LIBRARY_MANIFEST_PATH,
    visual_analysis_dir: Path = Config.VISUAL_ANALYSIS_DIR,
    lexical_index_dir: Path = Config.LEXICAL_INDEX_DIR,
    scope_type: str | None = None,
    scope_id: str | None = None,
) -> dict:
    """Clear either a specific scope's documents or the entire ChromaDB collection and manifest."""
    if scope_type and scope_id:
        store = vector_store or VectorStore()
        listed = list_library(
            vector_store=store,
            manifest_path=manifest_path,
            scope_type=scope_type,
            scope_id=scope_id,
        )
        if not listed.get("success"):
            return {
                "success": False,
                "vectors_removed": 0,
                "files_removed": 0,
                "error": listed.get("error") or "Failed to list scoped library.",
            }
        vectors_removed = 0
        files_removed = 0
        errors: list[str] = []
        for doc in listed.get("documents") or []:
            res = remove_document(
                doc["file_id"],
                vector_store=store,
                upload_dir=upload_dir,
                manifest_path=manifest_path,
                visual_analysis_dir=visual_analysis_dir,
                lexical_index_dir=lexical_index_dir,
            )
            if res.get("success"):
                vectors_removed += int(res.get("vectors_removed") or 0)
                files_removed += 1
            elif res.get("error"):
                errors.append(res["error"])
        return {
            "success": len(errors) == 0,
            "vectors_removed": vectors_removed,
            "files_removed": files_removed,
            "error": "; ".join(errors) if errors else None,
        }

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
        workspace_id=entry.get("workspace_id"),
        scope_type=entry.get("scope_type") or ("workspace" if entry.get("workspace_id") else "conversation"),
        scope_id=entry.get("scope_id") or entry.get("workspace_id") or entry.get("conversation_id"),
        conversation_id=entry.get("conversation_id"),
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

    store = vector_store or VectorStore()
    persisted_count = len(store.get_by_file_id(file_id).get("ids") or [])
    entry["chunk_count"] = persisted_count
    entry["chroma_chunk_count"] = persisted_count
    entry["chunks_created"] = result["chunks_created"]
    entry["vectors_stored"] = persisted_count
    entry["index_status"] = "indexed" if persisted_count > 0 else "failed"
    entry["structure_version"] = "stage12_v1"
    entry["reprocessed_at"] = datetime.now(timezone.utc).isoformat()
    entry["indexed_at"] = entry["reprocessed_at"]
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
