import io
import re
from zipfile import BadZipFile

import docx
from docx.oxml.table import CT_Tbl
from docx.oxml.text.paragraph import CT_P
from docx.table import Table
from docx.text.paragraph import Paragraph

from src.ingestion.document_structure import (
    STRUCTURE_VERSION,
    build_section_path,
    format_table_block_text,
    make_structured_block,
    update_heading_stack,
)

_HEADING_STYLE_RE = re.compile(r"^(?:heading|title)\s*(\d)?$", re.IGNORECASE)


def _iter_body_items(document: docx.Document):
    """Yield Paragraph and Table objects in exact document body order."""
    body = document.element.body
    for child in body.iterchildren():
        if isinstance(child, CT_P):
            yield Paragraph(child, document)
        elif isinstance(child, CT_Tbl):
            yield Table(child, document)


def _is_list_paragraph(paragraph: Paragraph) -> bool:
    style_name = (paragraph.style.name if paragraph.style else "") or ""
    if "list" in style_name.lower() or "bullet" in style_name.lower():
        return True
    p_pr = getattr(paragraph._p, "pPr", None)
    return bool(p_pr is not None and getattr(p_pr, "numPr", None) is not None)


def extract_docx_text(file_name: str, file_bytes: bytes) -> dict:
    """Extract ordered paragraphs, headings, lists, and tables from a DOCX file."""
    if not file_bytes:
        return {
            "success": False,
            "file_name": file_name,
            "file_type": "docx",
            "extracted_text": "",
            "content_units": [],
            "metadata": {"file_name": file_name, "file_type": "docx"},
            "warnings": [],
            "error": f"DOCX '{file_name}' is empty.",
        }

    try:
        document = docx.Document(io.BytesIO(file_bytes))
    except (BadZipFile, KeyError, ValueError, Exception) as exc:
        return {
            "success": False,
            "file_name": file_name,
            "file_type": "docx",
            "extracted_text": "",
            "content_units": [],
            "metadata": {"file_name": file_name, "file_type": "docx"},
            "warnings": [],
            "error": f"Failed to open DOCX '{file_name}': {exc}",
        }

    structured_blocks: list[dict] = []
    text_parts: list[str] = []
    heading_stack: list[tuple[int, str]] = []
    paragraph_count = 0
    table_count = 0
    heading_count = 0
    block_order = 0

    for item in _iter_body_items(document):
        if isinstance(item, Paragraph):
            text = (item.text or "").strip()
            if not text:
                continue

            paragraph_count += 1
            style_name = (item.style.name if item.style else "") or ""
            h_match = _HEADING_STYLE_RE.match(style_name.strip())

            if h_match:
                level = int(h_match.group(1)) if h_match.group(1) else 1
                heading_stack = update_heading_stack(heading_stack, level, text)
                heading_count += 1
                structured_blocks.append(
                    make_structured_block(
                        block_id=f"docx_b{block_order}",
                        content_type="heading",
                        text=text,
                        block_order=block_order,
                        extraction_method="python_docx_style",
                        section_path=build_section_path(heading_stack),
                        heading_level=level,
                    )
                )
            else:
                ctype = "list_item" if _is_list_paragraph(item) else "paragraph"
                structured_blocks.append(
                    make_structured_block(
                        block_id=f"docx_b{block_order}",
                        content_type=ctype,
                        text=text,
                        block_order=block_order,
                        extraction_method="python_docx",
                        section_path=build_section_path(heading_stack),
                    )
                )
            text_parts.append(text)
            block_order += 1

        elif isinstance(item, Table):
            raw_rows: list[list[str]] = []
            for row in item.rows:
                cells = [" ".join((cell.text or "").split()).strip() for cell in row.cells]
                if any(cells):
                    raw_rows.append(cells)
            if not raw_rows:
                continue

            table_count += 1
            headers = raw_rows[0]
            data_rows = raw_rows[1:] if len(raw_rows) > 1 else []
            if not data_rows:
                data_rows = [headers]
                headers = []

            table_text = format_table_block_text(headers, data_rows)
            if not table_text:
                continue

            structured_blocks.append(
                make_structured_block(
                    block_id=f"docx_b{block_order}",
                    content_type="table",
                    text=table_text,
                    block_order=block_order,
                    extraction_method="python_docx_table",
                    section_path=build_section_path(heading_stack),
                    table_id=f"t{table_count}",
                    table_index=table_count,
                    headers=headers,
                    rows=data_rows,
                )
            )
            text_parts.append(table_text)
            block_order += 1

    if not structured_blocks:
        return {
            "success": False,
            "file_name": file_name,
            "file_type": "docx",
            "extracted_text": "",
            "content_units": [],
            "metadata": {
                "file_name": file_name,
                "file_type": "docx",
                "paragraph_count": 0,
                "table_count": 0,
            },
            "warnings": [f"DOCX '{file_name}' contains no readable paragraph or table text."],
            "error": f"No readable text found in DOCX '{file_name}'.",
        }

    extracted_text = "\n\n".join(text_parts)
    unit_metadata = {
        "file_name": file_name,
        "file_type": "docx",
        "structure_version": STRUCTURE_VERSION,
        "structured_blocks": structured_blocks,
    }

    return {
        "success": True,
        "file_name": file_name,
        "file_type": "docx",
        "extracted_text": extracted_text,
        "content_units": [{"text": extracted_text, "metadata": unit_metadata}],
        "metadata": {
            "file_name": file_name,
            "file_type": "docx",
            "paragraph_count": paragraph_count,
            "table_count": table_count,
            "heading_count": heading_count,
            "structure_version": STRUCTURE_VERSION,
        },
        "warnings": [],
        "error": None,
    }
