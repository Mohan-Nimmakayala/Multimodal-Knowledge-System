import io
import json
from pathlib import Path
from typing import Any

import pymupdf
from PIL import Image, ImageDraw

from config import Config
from src.ingestion.docx_extractor import extract_docx_text
from src.ingestion.pdf_extractor import extract_pdf_text
from src.ingestion.txt_extractor import extract_txt_text
from src.services.library_service import _load_manifest


def resolve_source_file(
    citation: dict,
    upload_dir: Path = Config.UPLOAD_DIR,
    manifest_path: Path = Config.LIBRARY_MANIFEST_PATH,
    visual_analysis_dir: Path = Config.VISUAL_ANALYSIS_DIR,
    versions_dir: Path = Config.DOCUMENT_VERSIONS_DIR,
) -> dict[str, Any]:
    """Safely resolve a citation's file_id to its managed original file on disk."""
    if not isinstance(citation, dict):
        return {"success": False, "status": "invalid_citation", "error": "Invalid citation object."}

    file_id = str(citation.get("file_id") or citation.get("source_id") or "").strip()
    display_name = str(citation.get("file_name") or "Unknown source")

    if not file_id:
        return {
            "success": False,
            "status": "legacy_no_file_id",
            "file_id": "",
            "file_name": display_name,
            "error": (
                f"Source preview is unavailable for '{display_name}' because this older citation "
                "does not carry a managed document identifier."
            ),
        }

    try:
        manifest = _load_manifest(manifest_path)
    except Exception as exc:
        return {
            "success": False,
            "status": "manifest_error",
            "file_id": file_id,
            "file_name": display_name,
            "error": f"Could not read library manifest: {exc}",
        }

    entry = (manifest.get("documents") or {}).get(file_id)
    if not entry:
        return {
            "success": False,
            "status": "not_found",
            "file_id": file_id,
            "file_name": display_name,
            "error": (
                f"Original source file for '{display_name}' is not available in managed storage "
                "(it may have been deleted or indexed as a pre-existing sample)."
            ),
        }

    req_version_id = str(citation.get("version_id") or "").strip()
    cur_version_id = str(entry.get("current_version_id") or "").strip()
    versions_map = entry.get("versions") or {}
    version_rec = versions_map.get(req_version_id) if req_version_id else None
    if req_version_id and versions_map and not version_rec:
        return {
            "success": False,
            "status": "version_not_found",
            "file_id": file_id,
            "version_id": req_version_id,
            "file_name": entry.get("file_name", display_name),
            "error": f"Requested version '{req_version_id}' was not found for '{entry.get('file_name', display_name)}'.",
        }

    raw_stored = (version_rec.get("stored_path") if version_rec else None) or entry.get("stored_path") or ""
    effective_name = (version_rec.get("file_name") if version_rec else None) or entry.get("file_name", display_name)
    effective_sha = (version_rec.get("content_sha256") if version_rec else None) or entry.get("content_sha256", "")
    is_historical = bool(req_version_id and cur_version_id and req_version_id != cur_version_id)
    if not raw_stored:
        return {
            "success": False,
            "status": "missing_file",
            "file_id": file_id,
            "file_name": effective_name,
            "error": f"No stored file path recorded for '{effective_name}'.",
        }

    resolved_upload_dir = upload_dir.resolve()
    resolved_versions_dir = versions_dir.resolve()
    try:
        resolved_path = Path(raw_stored).resolve()
    except Exception:
        return {
            "success": False,
            "status": "unsafe_path",
            "file_id": file_id,
            "file_name": effective_name,
            "error": "Stored source path is invalid.",
        }

    if not (
        resolved_path.is_relative_to(resolved_upload_dir)
        or resolved_path.is_relative_to(resolved_versions_dir)
    ):
        return {
            "success": False,
            "status": "unsafe_path",
            "file_id": file_id,
            "file_name": effective_name,
            "error": "Blocked access to a source path outside managed document storage.",
        }

    if not resolved_path.is_file():
        return {
            "success": False,
            "status": "missing_file",
            "file_id": file_id,
            "file_name": effective_name,
            "error": f"Original file for '{effective_name}' is missing from storage.",
        }

    ext = resolved_path.suffix.lower()
    if ext not in Config.SUPPORTED_EXTENSIONS:
        return {
            "success": False,
            "status": "unsupported_format",
            "file_id": file_id,
            "file_name": effective_name,
            "error": f"Preview is not supported for '{ext}' files.",
        }

    file_type = "jpg" if ext == ".jpeg" else ext.lstrip(".")
    stat = resolved_path.stat()
    resolved_vid = req_version_id or cur_version_id or "v1_initial"
    version_key = f"{resolved_vid}:{effective_sha}:{stat.st_mtime_ns}:{stat.st_size}"

    va_path = entry.get("visual_analysis_path")
    resolved_va: Path | None = None
    if va_path:
        try:
            cand_va = Path(va_path).resolve()
            if cand_va.is_relative_to(visual_analysis_dir.resolve()) and cand_va.is_file():
                resolved_va = cand_va
        except Exception:
            resolved_va = None

    return {
        "success": True,
        "status": "ok",
        "file_id": file_id,
        "version_id": resolved_vid,
        "is_historical_version": is_historical,
        "file_name": effective_name,
        "file_type": file_type,
        "file_path": resolved_path,
        "version_key": version_key,
        "visual_analysis_path": resolved_va,
        "error": None,
    }


def _find_pdf_highlight_bbox(
    file_path: Path,
    page_number: int,
    block_index: int | None = None,
    table_index: int | None = None,
) -> list[float] | None:
    """Look up exact PyMuPDF block/table bbox from Stage 12 extraction when available."""
    if block_index is None and table_index is None:
        return None
    try:
        res = extract_pdf_text(file_path.name, file_path.read_bytes())
        if not res.get("success"):
            return None
        for unit in res.get("content_units") or []:
            meta = unit.get("metadata") or {}
            if meta.get("page_number") != page_number:
                continue
            for blk in meta.get("structured_blocks") or []:
                if table_index is not None and blk.get("content_type") == "table" and blk.get("table_index") == table_index:
                    return blk.get("bbox")
                if block_index is not None and blk.get("block_order") == block_index:
                    return blk.get("bbox")
    except Exception:
        return None
    return None


def render_pdf_page_preview(
    file_path: Path,
    page_number: int = 1,
    dpi: int = 150,
    block_index: int | None = None,
    table_index: int | None = None,
) -> dict[str, Any]:
    """Render a single PDF page to PNG bytes with optional non-destructive bbox highlighting."""
    try:
        with pymupdf.open(str(file_path)) as doc:
            page_count = doc.page_count
            if page_count == 0:
                return {"success": False, "error": "PDF contains no pages."}
            if page_number < 1 or page_number > page_count:
                return {
                    "success": False,
                    "page_count": page_count,
                    "error": f"Requested page {page_number} is out of range (1–{page_count}).",
                }
            page = doc[page_number - 1]
            scale = float(dpi) / 72.0
            pix = page.get_pixmap(matrix=pymupdf.Matrix(scale, scale))
            png_bytes = pix.tobytes("png")
            width, height = pix.width, pix.height
    except Exception as exc:
        return {"success": False, "error": f"Failed to render PDF page: {exc}"}

    highlighted = False
    highlight_note = "Page-level preview (no exact block geometry available)."
    bbox = _find_pdf_highlight_bbox(
        file_path,
        page_number=page_number,
        block_index=block_index,
        table_index=table_index,
    )
    if bbox and len(bbox) == 4:
        try:
            scale = float(dpi) / 72.0
            x0, y0, x1, y1 = [v * scale for v in bbox]
            with Image.open(io.BytesIO(png_bytes)) as base_img:
                rgba = base_img.convert("RGBA")
                overlay = Image.new("RGBA", rgba.size, (0, 0, 0, 0))
                draw = ImageDraw.Draw(overlay)
                pad = 4
                draw.rectangle(
                    [max(0, x0 - pad), max(0, y0 - pad), min(width, x1 + pad), min(height, y1 + pad)],
                    fill=(255, 230, 0, 65),
                    outline=(217, 119, 6, 220),
                    width=2,
                )
                combined = Image.alpha_composite(rgba, overlay).convert("RGB")
                out_buf = io.BytesIO()
                combined.save(out_buf, format="PNG")
                png_bytes = out_buf.getvalue()
                highlighted = True
                highlight_note = (
                    f"Highlighted Table {table_index}"
                    if table_index is not None
                    else f"Highlighted Block {block_index}"
                )
        except Exception:
            highlighted = False

    return {
        "success": True,
        "image_bytes": png_bytes,
        "page_number": page_number,
        "page_count": page_count,
        "width": width,
        "height": height,
        "highlighted": highlighted,
        "highlight_note": highlight_note,
        "error": None,
    }


def build_docx_preview(
    file_path: Path,
    section_path: str | None = None,
    table_index: int | None = None,
    row_start: int | None = None,
    row_end: int | None = None,
) -> dict[str, Any]:
    """Build a structured DOCX preview preserving heading hierarchy, paragraphs, and tables."""
    try:
        res = extract_docx_text(file_path.name, file_path.read_bytes())
    except Exception as exc:
        return {"success": False, "error": f"Failed to read DOCX: {exc}"}

    if not res.get("success"):
        return {"success": False, "error": res.get("error") or "Could not extract DOCX content."}

    blocks = (res["content_units"][0].get("metadata") or {}).get("structured_blocks") or []
    sections: list[str] = []
    for b in blocks:
        sp = b.get("section_path", "")
        if sp and sp not in sections:
            sections.append(sp)

    legacy_notice = None
    section_found = True
    selected_blocks = blocks

    if section_path:
        matched = [b for b in blocks if b.get("section_path") == section_path]
        if matched:
            selected_blocks = matched
        else:
            section_found = False
            selected_blocks = []
    elif table_index is None:
        legacy_notice = (
            "Precise section navigation is unavailable for this citation; "
            "displaying document-level preview (DOCX has no PDF-style page numbers)."
        )

    cited_table = None
    if table_index is not None:
        for b in blocks:
            if b.get("content_type") == "table" and b.get("table_index") == table_index:
                cited_table = {
                    "table_index": table_index,
                    "section_path": b.get("section_path", ""),
                    "headers": b.get("headers") or [],
                    "rows": b.get("rows") or [],
                    "row_start": row_start,
                    "row_end": row_end,
                }
                break

    return {
        "success": True,
        "file_name": res["file_name"],
        "sections": sections,
        "selected_section": section_path or "",
        "section_found": section_found,
        "blocks": selected_blocks,
        "cited_table": cited_table,
        "legacy_notice": legacy_notice,
        "error": None,
    }


def build_txt_preview(
    file_path: Path,
    section_path: str | None = None,
    block_index: int | None = None,
    line_start: int | None = None,
    line_end: int | None = None,
) -> dict[str, Any]:
    """Build a raw-text-preserving TXT preview with optional section/block/line navigation."""
    try:
        raw_bytes = file_path.read_bytes()
        res = extract_txt_text(file_path.name, raw_bytes)
    except Exception as exc:
        return {"success": False, "error": f"Failed to read TXT: {exc}"}

    if not res.get("success"):
        return {"success": False, "error": res.get("error") or "Could not extract TXT content."}

    full_text = res["extracted_text"]
    lines = full_text.split("\n")
    blocks = (res["content_units"][0].get("metadata") or {}).get("structured_blocks") or []

    sections: list[str] = []
    for b in blocks:
        sp = b.get("section_path", "")
        if sp and sp not in sections:
            sections.append(sp)

    highlighted_block = None
    if block_index is not None:
        for b in blocks:
            if b.get("block_order") == block_index:
                highlighted_block = b
                break
    elif section_path:
        sec_blocks = [b for b in blocks if b.get("section_path") == section_path]
        if sec_blocks:
            highlighted_block = sec_blocks[0]

    line_slice = None
    if line_start is not None and line_end is not None and 1 <= line_start <= line_end <= len(lines):
        line_slice = {
            "line_start": line_start,
            "line_end": line_end,
            "text": "\n".join(lines[line_start - 1 : line_end]),
        }

    return {
        "success": True,
        "file_name": res["file_name"],
        "full_text": full_text,
        "total_lines": len(lines),
        "sections": sections,
        "selected_section": section_path or "",
        "blocks": blocks,
        "highlighted_block": highlighted_block,
        "line_slice": line_slice,
        "error": None,
    }


def build_image_preview(
    file_path: Path,
    citation: dict | None = None,
    visual_analysis_path: Path | None = None,
) -> dict[str, Any]:
    """Load the original image bytes and separate OCR vs. AI visual-analysis provenance."""
    try:
        image_bytes = file_path.read_bytes()
        with Image.open(io.BytesIO(image_bytes)) as img:
            width, height = img.size
            img_format = img.format or file_path.suffix.lstrip(".").upper()
    except Exception as exc:
        return {"success": False, "error": f"Failed to open original image: {exc}"}

    visual_analysis = None
    if visual_analysis_path and Path(visual_analysis_path).is_file():
        try:
            visual_analysis = json.loads(Path(visual_analysis_path).read_text(encoding="utf-8"))
        except Exception:
            visual_analysis = None

    ocr_passages: list[str] = []
    visual_passages: list[str] = []
    if citation:
        for p in citation.get("passages") or []:
            stype = (p.get("source_type") or "").lower()
            if stype == "image_ocr":
                ocr_passages.append(p.get("content", ""))
            elif stype == "image_visual_analysis":
                visual_passages.append(p.get("content", ""))

    return {
        "success": True,
        "file_name": file_path.name,
        "image_bytes": image_bytes,
        "width": width,
        "height": height,
        "image_format": img_format,
        "visual_analysis": visual_analysis,
        "ocr_passages": ocr_passages,
        "visual_passages": visual_passages,
        "error": None,
    }
