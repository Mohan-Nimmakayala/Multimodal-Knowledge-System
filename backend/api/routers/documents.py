import re
from pathlib import Path

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, UploadFile
from fastapi.concurrency import run_in_threadpool

from backend.api.dependencies.runtime import get_embedding_service
from backend.api.dependencies.session import get_session_storage
from config import Config
from runtime_health import get_logger
from src.indexing.embedding_service import EmbeddingService
from src.indexing.vector_store import VectorStore
from src.qa.provider_router import is_any_provider_configured
from src.services.library_service import (
    document_belongs_to_scope,
    list_library,
    remove_document,
    reset_library,
    resolve_library_scope,
    upload_and_index_file,
)

router = APIRouter(prefix="/documents", tags=["documents"])
logger = get_logger("mkis.api.documents")
_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_READ_CHUNK_BYTES = 64 * 1024


def _validate_id(value: str, label: str) -> str:
    if not value or not _ID_RE.fullmatch(value):
        raise HTTPException(status_code=400, detail=f"Invalid {label} format.")
    return value


def _sanitize_document_item(doc: dict) -> dict:
    clean = dict(doc)
    clean.pop("stored_path", None)
    clean.pop("visual_analysis_path", None)
    return clean


def _classify_upload_failure(res: dict) -> str:
    err = (res.get("error") or "").lower()
    if any(k in err for k in ("empty", "unsupported", "exceeds", "maximum", "invalid", "missing")):
        return "validation_failed"
    if any(k in err for k in ("extract", "corrupt", "ocr", "no readable text", "no text", "pdf", "docx")):
        return "extraction_failed"
    return "indexing_failed"


async def _read_upload_bounded(uf: UploadFile, max_bytes: int) -> tuple[bytes | None, str | None]:
    total = 0
    chunks: list[bytes] = []
    try:
        while True:
            chunk = await uf.read(_READ_CHUNK_BYTES)
            if not chunk:
                break
            total += len(chunk)
            if total > max_bytes:
                return None, (
                    f"File exceeds the maximum allowed size of {Config.MAX_FILE_SIZE_MB} MB."
                )
            chunks.append(chunk)
        return b"".join(chunks), None
    finally:
        await uf.close()


@router.get("")
def api_list_documents(
    workspace_id: str | None = Query(default=None),
    conversation_id: str | None = Query(default=None),
    storage: dict = Depends(get_session_storage),
):
    if workspace_id is not None:
        _validate_id(workspace_id, "workspace_id")
    if conversation_id is not None:
        _validate_id(conversation_id, "conversation_id")

    scope_type, scope_id, scope_err = resolve_library_scope(
        workspace_id=workspace_id,
        conversation_id=conversation_id,
        workspace_manifest_path=storage["workspace_manifest_path"],
        conversations_dir=storage["conversations_dir"],
    )
    if not scope_type or not scope_id:
        code = 404 if "does not exist" in (scope_err or "").lower() else 400
        raise HTTPException(status_code=code, detail=scope_err or "Invalid scope.")

    try:
        store = VectorStore(
            persist_dir=storage["chroma_persist_dir"],
            collection_name=storage["chroma_collection_name"],
        )
        res = list_library(
            vector_store=store,
            manifest_path=storage["library_manifest_path"],
            scope_type=scope_type,
            scope_id=scope_id,
        )
    except Exception as exc:
        logger.exception("Failed to list documents: %s", exc)
        raise HTTPException(status_code=500, detail="Failed to list documents.")

    if not res["success"]:
        raise HTTPException(status_code=500, detail=res.get("error") or "Failed to list documents.")

    sanitized_docs = [_sanitize_document_item(d) for d in res["documents"]]
    return {
        "scope_type": scope_type,
        "scope_id": scope_id,
        "documents": sanitized_docs,
        "total_documents": len(sanitized_docs),
        "total_chunks": res.get("total_chunks", 0),
    }


@router.post("/upload")
async def api_upload_documents(
    files: list[UploadFile] = File(...),
    workspace_id: str | None = Form(default=None),
    conversation_id: str | None = Form(default=None),
    enable_vision: bool | None = Form(default=None),
    storage: dict = Depends(get_session_storage),
    embedder: EmbeddingService = Depends(get_embedding_service),
):
    if workspace_id is not None and workspace_id.strip():
        _validate_id(workspace_id.strip(), "workspace_id")
    if conversation_id is not None and conversation_id.strip():
        _validate_id(conversation_id.strip(), "conversation_id")

    scope_type, scope_id, scope_err = resolve_library_scope(
        workspace_id=workspace_id,
        conversation_id=conversation_id,
        workspace_manifest_path=storage["workspace_manifest_path"],
        conversations_dir=storage["conversations_dir"],
    )
    if not scope_type or not scope_id:
        code = 404 if "does not exist" in (scope_err or "").lower() else 400
        raise HTTPException(status_code=code, detail=scope_err or "Invalid scope.")

    max_bytes = Config.MAX_FILE_SIZE_MB * 1024 * 1024
    store = VectorStore(
        persist_dir=storage["chroma_persist_dir"],
        collection_name=storage["chroma_collection_name"],
    )

    results: list[dict] = []
    succeeded = 0
    failed = 0

    resolved_vision = (
        bool(Config.ENABLE_IMAGE_VISION and is_any_provider_configured(vision=True))
        if enable_vision is None
        else bool(enable_vision)
    )

    for uf in files:
        safe_display_name = Path(uf.filename or "").name if uf.filename else ""
        file_bytes, read_err = await _read_upload_bounded(uf, max_bytes)
        if read_err is not None:
            failed += 1
            results.append(
                {
                    "success": False,
                    "status": "validation_failed",
                    "file_id": "",
                    "file_name": safe_display_name,
                    "file_type": Path(safe_display_name).suffix.lower().lstrip("."),
                    "chunks_created": 0,
                    "vectors_stored": 0,
                    "warnings": [],
                    "error": read_err,
                }
            )
            continue

        res = await run_in_threadpool(
            upload_and_index_file,
            safe_display_name,
            file_bytes or b"",
            embedding_service=embedder,
            vector_store=store,
            upload_dir=storage["upload_dir"],
            manifest_path=storage["library_manifest_path"],
            visual_analysis_dir=storage["visual_analysis_dir"],
            lexical_index_dir=storage["lexical_index_dir"],
            workspace_id=scope_id if scope_type == "workspace" else None,
            conversation_id=scope_id if scope_type == "conversation" else None,
            workspace_manifest_path=storage["workspace_manifest_path"],
            conversations_dir=storage["conversations_dir"],
            enable_vision=resolved_vision,
            vision_provider="auto",
        )

        if res.get("success"):
            succeeded += 1
            status_val = res.get("status") or "indexed"
        else:
            failed += 1
            status_val = _classify_upload_failure(res)

        results.append(
            {
                "success": bool(res.get("success")),
                "status": status_val,
                "file_id": res.get("file_id", ""),
                "file_name": res.get("file_name", safe_display_name),
                "file_type": res.get("file_type", ""),
                "scope_type": scope_type,
                "scope_id": scope_id,
                "workspace_id": scope_id if scope_type == "workspace" else None,
                "conversation_id": scope_id if scope_type == "conversation" else None,
                "chunks_created": res.get("chunks_created", 0),
                "vectors_stored": res.get("vectors_stored", 0),
                "warnings": res.get("warnings") or [],
                "error": res.get("error"),
            }
        )

    return {
        "results": results,
        "total_files": len(results),
        "succeeded": succeeded,
        "failed": failed,
    }


@router.delete("/{file_id}")
def api_delete_document(
    file_id: str,
    workspace_id: str | None = Query(default=None),
    conversation_id: str | None = Query(default=None),
    storage: dict = Depends(get_session_storage),
):
    _validate_id(file_id, "file_id")
    if workspace_id is not None:
        _validate_id(workspace_id, "workspace_id")
    if conversation_id is not None:
        _validate_id(conversation_id, "conversation_id")

    scope_type, scope_id, scope_err = resolve_library_scope(
        workspace_id=workspace_id,
        conversation_id=conversation_id,
        workspace_manifest_path=storage["workspace_manifest_path"],
        conversations_dir=storage["conversations_dir"],
    )
    if not scope_type or not scope_id:
        code = 404 if "does not exist" in (scope_err or "").lower() else 400
        raise HTTPException(status_code=code, detail=scope_err or "Invalid scope.")

    try:
        store = VectorStore(
            persist_dir=storage["chroma_persist_dir"],
            collection_name=storage["chroma_collection_name"],
        )
        owned = document_belongs_to_scope(
            file_id,
            scope_type=scope_type,
            scope_id=scope_id,
            manifest_path=storage["library_manifest_path"],
            vector_store=store,
        )
        if owned is None:
            raise HTTPException(status_code=404, detail=f"Document '{file_id}' not found.")
        if owned is False:
            raise HTTPException(
                status_code=403,
                detail="Cannot delete document outside the active library scope.",
            )
        res = remove_document(
            file_id,
            vector_store=store,
            upload_dir=storage["upload_dir"],
            manifest_path=storage["library_manifest_path"],
            visual_analysis_dir=storage["visual_analysis_dir"],
            lexical_index_dir=storage["lexical_index_dir"],
        )
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Failed to delete document '%s': %s", file_id, exc)
        raise HTTPException(status_code=500, detail="Failed to delete document.")

    if not res["success"]:
        err = res.get("error") or "Document not found."
        if "not found" in err.lower():
            raise HTTPException(status_code=404, detail=err)
        raise HTTPException(status_code=500, detail=err)

    return {
        "success": True,
        "file_id": file_id,
        "vectors_removed": res.get("vectors_removed", 0),
    }


@router.post("/reset")
def api_reset_library(
    workspace_id: str | None = Query(default=None),
    conversation_id: str | None = Query(default=None),
    storage: dict = Depends(get_session_storage),
):
    if workspace_id is not None:
        _validate_id(workspace_id, "workspace_id")
    if conversation_id is not None:
        _validate_id(conversation_id, "conversation_id")

    scope_type, scope_id, scope_err = resolve_library_scope(
        workspace_id=workspace_id,
        conversation_id=conversation_id,
        workspace_manifest_path=storage["workspace_manifest_path"],
        conversations_dir=storage["conversations_dir"],
    )
    if not scope_type or not scope_id:
        code = 404 if "does not exist" in (scope_err or "").lower() else 400
        raise HTTPException(status_code=code, detail=scope_err or "Invalid scope.")

    try:
        store = VectorStore(
            persist_dir=storage["chroma_persist_dir"],
            collection_name=storage["chroma_collection_name"],
        )
        res = reset_library(
            vector_store=store,
            upload_dir=storage["upload_dir"],
            manifest_path=storage["library_manifest_path"],
            visual_analysis_dir=storage["visual_analysis_dir"],
            lexical_index_dir=storage["lexical_index_dir"],
            scope_type=scope_type,
            scope_id=scope_id,
        )
    except Exception as exc:
        logger.exception("Failed to reset library: %s", exc)
        raise HTTPException(status_code=500, detail="Failed to reset knowledge library.")

    if not res["success"]:
        raise HTTPException(status_code=500, detail=res.get("error") or "Library reset failed.")

    return {
        "success": True,
        "vectors_removed": res.get("vectors_removed", 0),
        "files_removed": res.get("files_removed", 0),
    }
