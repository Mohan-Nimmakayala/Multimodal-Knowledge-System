import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path

from config import Config
from src.indexing.embedding_service import EmbeddingService
from src.indexing.vector_store import VectorStore
from src.processing.chunker import compute_content_sha256, generate_document_id
from src.services.knowledge_service import index_file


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
) -> dict:
    """Check duplicates, assign a unique file_id, index content, and persist source + manifest."""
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
        if entry.get("content_sha256") == content_hash:
            existing_vectors = store.get_by_file_id(existing_id)
            if existing_vectors.get("ids"):
                return {
                    "success": True,
                    "status": "already_exists",
                    "file_id": existing_id,
                    "file_name": clean_name,
                    "file_type": entry.get("file_type", ""),
                    "chunks_created": entry.get("chunks_created", 0),
                    "vectors_stored": len(existing_vectors["ids"]),
                    "existing_entry": entry,
                    "warnings": [
                        f"Identical content is already indexed as '{entry.get('file_name')}' "
                        f"(ID: {existing_id})."
                    ],
                    "error": None,
                }

    new_file_id = generate_document_id()
    result = index_file(
        clean_name,
        file_bytes,
        embedding_service=embedding_service,
        vector_store=store,
        file_id=new_file_id,
    )
    if not result["success"]:
        result["status"] = "failed"
        return result

    try:
        stored_path = _safe_upload_path(upload_dir, new_file_id, clean_name)
        stored_path.write_bytes(file_bytes)

        manifest["documents"][new_file_id] = {
            "file_id": new_file_id,
            "file_name": clean_name,
            "file_type": result["file_type"],
            "content_sha256": content_hash,
            "stored_path": str(stored_path),
            "file_size_bytes": len(file_bytes),
            "uploaded_at": datetime.now(timezone.utc).isoformat(),
            "index_status": "indexed",
            "chunks_created": result["chunks_created"],
            "vectors_stored": result["vectors_stored"],
        }
        _save_manifest(manifest_path, manifest)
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
    return result


def list_library(
    vector_store: VectorStore | None = None,
    manifest_path: Path = Config.LIBRARY_MANIFEST_PATH,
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
        fid = str(meta.get("file_id") or rec_id)
        if fid not in grouped:
            grouped[fid] = {
                "file_id": fid,
                "file_name": meta.get("file_name", "Unknown source"),
                "file_type": meta.get("file_type", "unknown"),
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
            documents.append(
                {
                    "file_id": fid,
                    "file_name": m_entry.get("file_name", info["file_name"]),
                    "file_type": m_entry.get("file_type", info["file_type"]),
                    "chunk_count": info["chunk_count"],
                    "uploaded_at": m_entry.get("uploaded_at"),
                    "file_size_bytes": m_entry.get("file_size_bytes"),
                    "index_status": m_entry.get("index_status", "indexed"),
                    "managed": True,
                    "page_count": len(pages) if pages else None,
                }
            )
        else:
            documents.append(
                {
                    "file_id": fid,
                    "file_name": info["file_name"],
                    "file_type": info["file_type"],
                    "chunk_count": info["chunk_count"],
                    "uploaded_at": None,
                    "file_size_bytes": None,
                    "index_status": "indexed (pre-existing)",
                    "managed": False,
                    "page_count": len(pages) if pages else None,
                }
            )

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

        del manifest["documents"][file_id]
        _save_manifest(manifest_path, manifest)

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

    try:
        _save_manifest(manifest_path, {"documents": {}})
    except Exception as exc:
        errors.append(f"Manifest reset failed: {exc}")

    return {
        "success": len(errors) == 0,
        "vectors_removed": vectors_removed,
        "files_removed": files_removed,
        "error": "; ".join(errors) if errors else None,
    }
