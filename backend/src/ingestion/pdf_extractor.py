import io
import re
import statistics
from typing import Any

import pymupdf
from PIL import Image

from config import Config
from src.ingestion.document_structure import (
    STRUCTURE_VERSION,
    build_section_path,
    format_table_block_text,
    make_structured_block,
    update_heading_stack,
)
from src.ingestion.image_ocr import extract_image_text

_LIST_ITEM_RE = re.compile(r"^(?:[•\-\*▪◦‣]|(?:\(?\d+[.)]))\s+")
_PAGE_NUM_RE = re.compile(r"^(?:page\s*)?\d+(?:\s*(?:/|of)\s*\d+)?$", re.IGNORECASE)
_MONO_FONT_RE = re.compile(r"(?:mono|courier|consolas|menlo|dejavu\s*sans\s*mono|code)", re.IGNORECASE)


def _rect_overlap_ratio(box_a: list[float], box_b: list[float]) -> float:
    ax0, ay0, ax1, ay1 = box_a
    bx0, by0, bx1, by1 = box_b
    ix0, iy0 = max(ax0, bx0), max(ay0, by0)
    ix1, iy1 = min(ax1, bx1), min(ay1, by1)
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    inter = (ix1 - ix0) * (iy1 - iy0)
    area_a = max(1e-6, (ax1 - ax0) * (ay1 - ay0))
    return inter / area_a


def _order_blocks_reading(blocks: list[dict], page_width: float) -> tuple[list[dict], str]:
    """Order blocks left-column then right-column for clear two-column pages, else top-to-bottom."""
    if len(blocks) < 4 or page_width <= 0:
        return sorted(blocks, key=lambda b: (round(b["bbox"][1], 1), round(b["bbox"][0], 1))), "natural"

    mid = page_width * 0.5
    left = [b for b in blocks if b["bbox"][2] <= mid + page_width * 0.03]
    right = [b for b in blocks if b["bbox"][0] >= mid - page_width * 0.03]
    spanning = [b for b in blocks if b not in left and b not in right]

    if len(left) >= 2 and len(right) >= 2 and len(spanning) <= max(1, len(blocks) // 4):
        left_sorted = sorted(left, key=lambda b: (round(b["bbox"][1], 1), round(b["bbox"][0], 1)))
        right_sorted = sorted(right, key=lambda b: (round(b["bbox"][1], 1), round(b["bbox"][0], 1)))
        span_sorted = sorted(spanning, key=lambda b: (round(b["bbox"][1], 1), round(b["bbox"][0], 1)))
        top_span = [b for b in span_sorted if b["bbox"][1] < min(left_sorted[0]["bbox"][1], right_sorted[0]["bbox"][1])]
        bot_span = [b for b in span_sorted if b not in top_span]
        return top_span + left_sorted + right_sorted + bot_span, "two_column"

    return sorted(blocks, key=lambda b: (round(b["bbox"][1], 1), round(b["bbox"][0], 1))), "natural"


def _ocr_pdf_page(page: pymupdf.Page, file_name: str, page_number: int) -> tuple[str, str | None]:
    """Attempt OCR fallback on a scanned/image-only PDF page using the existing OCR module."""
    try:
        pix = page.get_pixmap(dpi=200)
        ocr_res = extract_image_text(
            f"{file_name}_page_{page_number}.png",
            pix.tobytes("png"),
            file_type="png",
        )
        if ocr_res["success"]:
            return ocr_res["extracted_text"], None
        return "", ocr_res.get("error")
    except Exception as exc:
        return "", str(exc)


def extract_pdf_text(file_name: str, file_bytes: bytes) -> dict:
    """Extract structure-aware text, headings, lists, code, tables, and OCR fallback per PDF page."""
    warnings: list[str] = []
    content_units: list[dict] = []
    heading_stack: list[tuple[int, str]] = []
    total_tables = 0
    total_headings = 0
    ocr_pages: list[int] = []

    if not file_bytes:
        return {
            "success": False,
            "file_name": file_name,
            "file_type": "pdf",
            "extracted_text": "",
            "content_units": [],
            "metadata": {"file_name": file_name, "file_type": "pdf", "page_count": 0},
            "warnings": [],
            "error": f"PDF '{file_name}' is empty.",
        }

    try:
        with pymupdf.open(stream=file_bytes, filetype="pdf") as doc:
            if doc.is_encrypted or doc.needs_pass:
                return {
                    "success": False,
                    "file_name": file_name,
                    "file_type": "pdf",
                    "extracted_text": "",
                    "content_units": [],
                    "metadata": {
                        "file_name": file_name,
                        "file_type": "pdf",
                        "page_count": doc.page_count,
                    },
                    "warnings": [],
                    "error": f"PDF '{file_name}' is encrypted and cannot be extracted without a password.",
                }

            page_count = doc.page_count
            if page_count == 0:
                return {
                    "success": False,
                    "file_name": file_name,
                    "file_type": "pdf",
                    "extracted_text": "",
                    "content_units": [],
                    "metadata": {"file_name": file_name, "file_type": "pdf", "page_count": 0},
                    "warnings": [],
                    "error": f"PDF '{file_name}' contains no pages.",
                }

            for page_number, page in enumerate(doc, start=1):
                page_width = float(page.rect.width or 0.0)
                page_height = float(page.rect.height or 0.0)

                # 1. Detect tables on this page (can be disabled on CPU/RAM-constrained deployments)
                extracted_tables: list[dict] = []
                if Config.PDF_TABLE_DETECTION_ENABLED and hasattr(page, "find_tables"):
                    try:
                        table_finder = page.find_tables()
                        for t_idx, tbl in enumerate(getattr(table_finder, "tables", []) or [], start=1):
                            raw_rows = tbl.extract() or []
                            clean_rows = [
                                [" ".join(str(c or "").split()).strip() for c in row]
                                for row in raw_rows
                                if any(str(c or "").strip() for c in row)
                            ]
                            if not clean_rows:
                                continue
                            headers = clean_rows[0]
                            data_rows = clean_rows[1:] if len(clean_rows) > 1 else []
                            if not data_rows:
                                data_rows = [headers]
                                headers = []
                            extracted_tables.append(
                                {
                                    "kind": "table",
                                    "table_index": t_idx,
                                    "table_id": f"p{page_number}_t{t_idx}",
                                    "bbox": [float(v) for v in tbl.bbox],
                                    "headers": headers,
                                    "rows": data_rows,
                                }
                            )
                    except Exception:
                        extracted_tables = []

                table_boxes = [t["bbox"] for t in extracted_tables]

                # 2. Extract dict text blocks & font metrics
                raw_dict = page.get_text("dict") or {}
                raw_blocks: list[dict] = []
                all_span_sizes: list[float] = []

                for blk in raw_dict.get("blocks", []):
                    if blk.get("type", 0) != 0:
                        continue
                    bbox = [float(v) for v in blk.get("bbox", [0, 0, 0, 0])]
                    if any(_rect_overlap_ratio(bbox, tb) > 0.5 for tb in table_boxes):
                        continue

                    lines_text: list[str] = []
                    span_sizes: list[float] = []
                    bold_chars = 0
                    mono_chars = 0
                    total_chars = 0

                    for line in blk.get("lines", []):
                        line_parts: list[str] = []
                        for span in line.get("spans", []):
                            stext = span.get("text", "")
                            if not stext:
                                continue
                            line_parts.append(stext)
                            slen = len(stext.strip())
                            if slen > 0:
                                sz = float(span.get("size", 11.0))
                                span_sizes.append(sz)
                                all_span_sizes.append(sz)
                                total_chars += slen
                                font_name = str(span.get("font", ""))
                                flags = int(span.get("flags", 0))
                                if (flags & 16) or "bold" in font_name.lower():
                                    bold_chars += slen
                                if _MONO_FONT_RE.search(font_name):
                                    mono_chars += slen
                        joined_line = "".join(line_parts).rstrip()
                        if joined_line.strip():
                            lines_text.append(joined_line)

                    block_text = "\n".join(lines_text).strip()
                    if not block_text:
                        continue

                    # Skip likely running page numbers at extreme top/bottom margins
                    if page_height > 0 and _PAGE_NUM_RE.match(block_text):
                        if bbox[1] < page_height * 0.07 or bbox[3] > page_height * 0.92:
                            continue

                    avg_size = sum(span_sizes) / len(span_sizes) if span_sizes else 11.0
                    is_bold = total_chars > 0 and (bold_chars / total_chars) >= 0.7
                    is_mono = total_chars > 0 and (mono_chars / total_chars) >= 0.7
                    raw_blocks.append(
                        {
                            "kind": "text",
                            "text": block_text,
                            "bbox": bbox,
                            "avg_size": avg_size,
                            "is_bold": is_bold,
                            "is_mono": is_mono,
                        }
                    )

                body_size = statistics.median(all_span_sizes) if all_span_sizes else 11.0
                ordered_items, reading_order = _order_blocks_reading(
                    raw_blocks + extracted_tables, page_width
                )

                # 3. Classify into structured blocks
                page_blocks: list[dict] = []
                page_text_parts: list[str] = []

                for b_idx, item in enumerate(ordered_items):
                    if item["kind"] == "table":
                        total_tables += 1
                        table_text = format_table_block_text(item["headers"], item["rows"])
                        if not table_text:
                            continue
                        sec_path = build_section_path(heading_stack)
                        page_blocks.append(
                            make_structured_block(
                                block_id=f"p{page_number}_b{b_idx}",
                                content_type="table",
                                text=table_text,
                                block_order=b_idx,
                                extraction_method="pymupdf_table",
                                page_number=page_number,
                                section_path=sec_path,
                                table_id=item["table_id"],
                                table_index=item["table_index"],
                                headers=item["headers"],
                                rows=item["rows"],
                                bbox=item["bbox"],
                            )
                        )
                        page_text_parts.append(table_text)
                        continue

                    text = item["text"]
                    word_count = len(text.split())
                    avg_size = item["avg_size"]
                    is_bold = item["is_bold"]
                    is_mono = item["is_mono"]

                    # Heading classification (conservative to avoid false headings)
                    is_large = avg_size >= body_size * 1.15
                    is_short_heading = word_count <= 14 and not text.endswith(".") and "\n" not in text
                    if (is_large and word_count <= 18) or (is_bold and is_short_heading and not _LIST_ITEM_RE.match(text)):
                        level = 1 if avg_size >= body_size * 1.38 else (2 if is_large else 3)
                        heading_stack = update_heading_stack(heading_stack, level, text)
                        total_headings += 1
                        page_blocks.append(
                            make_structured_block(
                                block_id=f"p{page_number}_b{b_idx}",
                                content_type="heading",
                                text=text,
                                block_order=b_idx,
                                extraction_method="pymupdf_dict",
                                page_number=page_number,
                                section_path=build_section_path(heading_stack),
                                heading_level=level,
                                bbox=item["bbox"],
                            )
                        )
                        page_text_parts.append(text)
                        continue

                    if is_mono or (
                        "\n" in text
                        and any(tok in text for tok in ("def ", "class ", "public ", "{", "};", "import "))
                    ):
                        ctype = "code"
                    elif _LIST_ITEM_RE.match(text):
                        ctype = "list_item"
                    else:
                        ctype = "paragraph"

                    page_blocks.append(
                        make_structured_block(
                            block_id=f"p{page_number}_b{b_idx}",
                            content_type=ctype,
                            text=text,
                            block_order=b_idx,
                            extraction_method="pymupdf_dict",
                            page_number=page_number,
                            section_path=build_section_path(heading_stack),
                            bbox=item["bbox"],
                        )
                    )
                    page_text_parts.append(text)

                combined_page_text = "\n\n".join(page_text_parts).strip()

                # 4. OCR fallback only for pages lacking sufficient native text
                if len(combined_page_text) < 30 and not extracted_tables:
                    ocr_text, ocr_err = _ocr_pdf_page(page, file_name, page_number)
                    if ocr_text:
                        ocr_pages.append(page_number)
                        page_blocks = [
                            make_structured_block(
                                block_id=f"p{page_number}_ocr0",
                                content_type="ocr_text",
                                text=ocr_text,
                                block_order=0,
                                extraction_method="pdf_ocr_fallback",
                                page_number=page_number,
                                section_path=build_section_path(heading_stack),
                            )
                        ]
                        combined_page_text = ocr_text
                        warnings.append(
                            f"Page {page_number} of '{file_name}' had insufficient native text; "
                            "processed via OCR fallback (table structure is not reconstructed from OCR)."
                        )
                    elif not combined_page_text:
                        extra = f" ({ocr_err})" if ocr_err else ""
                        warnings.append(
                            f"Page {page_number} of '{file_name}' contains no selectable text{extra}."
                        )
                        continue

                content_units.append(
                    {
                        "text": combined_page_text,
                        "metadata": {
                            "file_name": file_name,
                            "file_type": "pdf",
                            "page_number": page_number,
                            "reading_order": reading_order,
                            "structure_version": STRUCTURE_VERSION,
                            "structured_blocks": page_blocks,
                        },
                    }
                )
    except Exception as exc:
        return {
            "success": False,
            "file_name": file_name,
            "file_type": "pdf",
            "extracted_text": "",
            "content_units": [],
            "metadata": {"file_name": file_name, "file_type": "pdf", "page_count": 0},
            "warnings": warnings,
            "error": f"Failed to extract text from PDF '{file_name}': {exc}",
        }

    if not content_units:
        return {
            "success": False,
            "file_name": file_name,
            "file_type": "pdf",
            "extracted_text": "",
            "content_units": [],
            "metadata": {
                "file_name": file_name,
                "file_type": "pdf",
                "page_count": page_count,
                "extracted_pages": 0,
            },
            "warnings": warnings,
            "error": f"No selectable text could be extracted from '{file_name}'.",
        }

    combined_text = "\n\n".join(unit["text"] for unit in content_units)
    return {
        "success": True,
        "file_name": file_name,
        "file_type": "pdf",
        "extracted_text": combined_text,
        "content_units": content_units,
        "metadata": {
            "file_name": file_name,
            "file_type": "pdf",
            "page_count": page_count,
            "extracted_pages": len(content_units),
            "table_count": total_tables,
            "heading_count": total_headings,
            "ocr_pages": ocr_pages,
            "structure_version": STRUCTURE_VERSION,
        },
        "warnings": warnings,
        "error": None,
    }
