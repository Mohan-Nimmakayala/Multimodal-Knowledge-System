import re
from pathlib import Path

import pymupdf
from fastapi import APIRouter, Depends, HTTPException, Query, Response

from backend.api.dependencies.session import get_session_storage
from runtime_health import get_logger
from src.indexing.vector_store import VectorStore
from src.services.library_service import document_belongs_to_scope, resolve_library_scope
from src.services.source_preview_service import (
    build_docx_preview,
    build_image_preview,
    build_txt_preview,
    render_pdf_page_preview,
    resolve_source_file,
)

router = APIRouter(prefix="/sources", tags=["sources"])
logger = get_logger("mkis.api.sources")
_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


def _validate_id(value: str, label: str) -> str:
    if not value or not _ID_RE.fullmatch(value):
        raise HTTPException(status_code=400, detail=f"Invalid {label} format.")
    return value


def _resolve_checked(
    file_id: str,
    version_id: str | None,
    workspace_id: str | None,
    conversation_id: str | None,
    storage: dict,
) -> tuple[dict, str]:
    _validate_id(file_id, "file_id")
    if version_id is not None and version_id.strip():
        _validate_id(version_id.strip(), "version_id")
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
    if owned is False:
        raise HTTPException(
            status_code=403,
            detail="Access to source document outside the active scope is forbidden.",
        )

    resolved = resolve_source_file(
        {"file_id": file_id, "version_id": version_id},
        upload_dir=storage["upload_dir"],
        manifest_path=storage["library_manifest_path"],
        visual_analysis_dir=storage["visual_analysis_dir"],
        versions_dir=storage["document_versions_dir"],
    )
    if not resolved.get("success"):
        status = resolved.get("status") or ""
        err = resolved.get("error") or "Source not found."
        if status == "unsafe_path":
            raise HTTPException(status_code=403, detail="Access to requested source path is forbidden.")
        if status == "invalid_citation":
            raise HTTPException(status_code=400, detail=err)
        if status in ("not_found", "version_not_found", "missing_file", "file_missing", "legacy_no_file_id"):
            raise HTTPException(status_code=404, detail=err)
        raise HTTPException(status_code=500, detail="Could not resolve source document.")

    scope_qs = (
        f"workspace_id={scope_id}" if scope_type == "workspace" else f"conversation_id={scope_id}"
    )
    return resolved, scope_qs


@router.get("/preview")
def api_preview_source(
    file_id: str = Query(...),
    version_id: str | None = Query(default=None),
    workspace_id: str | None = Query(default=None),
    conversation_id: str | None = Query(default=None),
    page_number: int | None = Query(default=None, ge=1),
    section_path: str | None = Query(default=None),
    block_index: int | None = Query(default=None, ge=0),
    table_index: int | None = Query(default=None, ge=0),
    row_start: int | None = Query(default=None, ge=0),
    row_end: int | None = Query(default=None, ge=0),
    line_start: int | None = Query(default=None, ge=1),
    line_end: int | None = Query(default=None, ge=1),
    storage: dict = Depends(get_session_storage),
):
    resolved, scope_qs = _resolve_checked(file_id, version_id, workspace_id, conversation_id, storage)
    fpath = resolved["file_path"]
    ftype = resolved["file_type"]
    base_meta = {
        "file_id": resolved["file_id"],
        "version_id": resolved.get("version_id") or "",
        "is_historical_version": bool(resolved.get("is_historical_version")),
        "file_name": resolved["file_name"],
        "file_type": ftype,
    }

    if ftype == "pdf":
        try:
            with pymupdf.open(str(fpath)) as doc:
                page_count = doc.page_count
        except Exception as exc:
            logger.warning("Failed to inspect PDF '%s': %s", file_id, exc)
            raise HTTPException(status_code=500, detail="Failed to read PDF document.")
        if page_count == 0:
            raise HTTPException(status_code=400, detail="PDF contains no pages.")
        req_page = page_number or 1
        if req_page < 1 or req_page > page_count:
            raise HTTPException(
                status_code=400,
                detail=f"Requested page {req_page} is out of range (1–{page_count}).",
            )
        return {
            **base_meta,
            "page_count": page_count,
            "page_number": req_page,
            "image_url": f"/api/sources/image?file_id={resolved['file_id']}&page_number={req_page}&{scope_qs}",
        }

    if ftype == "docx":
        d_view = build_docx_preview(
            fpath,
            section_path=section_path,
            table_index=table_index,
            row_start=row_start,
            row_end=row_end,
        )
        if not d_view.get("success"):
            raise HTTPException(status_code=500, detail=d_view.get("error") or "Failed to preview DOCX.")
        return {**base_meta, **d_view}

    if ftype == "txt":
        t_view = build_txt_preview(
            fpath,
            section_path=section_path,
            block_index=block_index,
            line_start=line_start,
            line_end=line_end,
        )
        if not t_view.get("success"):
            raise HTTPException(status_code=500, detail=t_view.get("error") or "Failed to preview TXT.")
        return {**base_meta, **t_view}

    if ftype in ("png", "jpg", "jpeg"):
        i_view = build_image_preview(
            fpath,
            visual_analysis_path=resolved.get("visual_analysis_path"),
        )
        if not i_view.get("success"):
            raise HTTPException(status_code=500, detail=i_view.get("error") or "Failed to preview image.")
        clean_view = {k: v for k, v in i_view.items() if k != "image_bytes"}
        return {
            **base_meta,
            **clean_view,
            "image_url": f"/api/sources/image?file_id={resolved['file_id']}&{scope_qs}",
        }

    raise HTTPException(status_code=415, detail=f"Unsupported file type '{ftype}' for preview.")


@router.get("/image")
def api_source_image(
    file_id: str = Query(...),
    version_id: str | None = Query(default=None),
    workspace_id: str | None = Query(default=None),
    conversation_id: str | None = Query(default=None),
    page_number: int = Query(default=1, ge=1),
    dpi: int = Query(default=150, ge=72, le=300),
    block_index: int | None = Query(default=None, ge=0),
    table_index: int | None = Query(default=None, ge=0),
    storage: dict = Depends(get_session_storage),
):
    resolved, _ = _resolve_checked(file_id, version_id, workspace_id, conversation_id, storage)
    fpath = resolved["file_path"]
    ftype = resolved["file_type"]
    safe_stem = re.sub(r"[^A-Za-z0-9._-]", "_", Path(resolved["file_name"]).stem) or "source"

    if ftype == "pdf":
        p_view = render_pdf_page_preview(
            fpath,
            page_number=page_number,
            dpi=dpi,
            block_index=block_index,
            table_index=table_index,
        )
        if not p_view.get("success"):
            err = p_view.get("error") or "Failed to render PDF page."
            if "out of range" in err.lower() or "no pages" in err.lower():
                raise HTTPException(status_code=400, detail=err)
            raise HTTPException(status_code=500, detail=err)
        return Response(
            content=p_view["image_bytes"],
            media_type="image/png",
            headers={
                "Content-Disposition": f'inline; filename="{safe_stem}_page_{page_number}.png"',
                "Cache-Control": "private, max-age=300",
            },
        )

    if ftype in ("png", "jpg", "jpeg"):
        i_view = build_image_preview(
            fpath,
            visual_analysis_path=resolved.get("visual_analysis_path"),
        )
        if not i_view.get("success"):
            raise HTTPException(status_code=500, detail=i_view.get("error") or "Failed to read image.")
        media = "image/png" if ftype == "png" else "image/jpeg"
        return Response(
            content=i_view["image_bytes"],
            media_type=media,
            headers={
                "Content-Disposition": f'inline; filename="{safe_stem}.{ftype}"',
                "Cache-Control": "private, max-age=300",
            },
        )

    raise HTTPException(
        status_code=400,
        detail="Binary image rendering is only supported for PDF and image sources.",
    )
