from typing import Any

VALID_CONTENT_TYPES = frozenset(
    {
        "heading",
        "paragraph",
        "list_item",
        "table",
        "code",
        "caption",
        "ocr_text",
        "visual_analysis",
    }
)

STRUCTURE_VERSION = "stage12_v1"


def build_section_path(heading_stack: list[tuple[int, str]]) -> str:
    """Format an active heading stack into a compact 'A > B > C' hierarchy string."""
    titles = [title.strip() for _, title in heading_stack if title and title.strip()]
    return " > ".join(titles)


def update_heading_stack(
    heading_stack: list[tuple[int, str]],
    level: int,
    title: str,
) -> list[tuple[int, str]]:
    """Update the active heading hierarchy stack when a new heading is encountered."""
    clean_title = " ".join((title or "").split()).strip()
    if not clean_title:
        return heading_stack
    norm_level = max(1, min(6, int(level)))
    new_stack = [(lvl, txt) for lvl, txt in heading_stack if lvl < norm_level]
    new_stack.append((norm_level, clean_title))
    return new_stack


def format_table_row_text(headers: list[str], row: list[str]) -> str:
    """Format a table row into a header-aware readable line preserving column relationships."""
    clean_cells = [" ".join(str(c or "").split()).strip() for c in row]
    if headers and len(headers) == len(clean_cells):
        pairs = []
        for h, val in zip(headers, clean_cells):
            h_clean = " ".join(str(h or "").split()).strip()
            if h_clean and val:
                pairs.append(f"{h_clean}: {val}")
            elif val:
                pairs.append(val)
        if pairs:
            return " | ".join(pairs)
    return " | ".join(c for c in clean_cells if c)


def format_table_block_text(
    headers: list[str],
    rows: list[list[str]],
    title: str = "",
) -> str:
    """Render a full table into a compact header-preserving text representation."""
    lines: list[str] = []
    if title:
        lines.append(f"Table: {title}")
    clean_headers = [" ".join(str(h or "").split()).strip() for h in headers]
    if any(clean_headers):
        lines.append("Columns: " + " | ".join(h or f"Col {i+1}" for i, h in enumerate(clean_headers)))
    for r_idx, row in enumerate(rows, start=1):
        row_text = format_table_row_text(clean_headers, row)
        if row_text:
            lines.append(f"Row {r_idx}: {row_text}")
    return "\n".join(lines)


def make_structured_block(
    *,
    block_id: str,
    content_type: str,
    text: str,
    block_order: int,
    extraction_method: str,
    source_id: str = "",
    page_number: int | None = None,
    section_path: str = "",
    heading_level: int | None = None,
    table_id: str | None = None,
    table_index: int | None = None,
    headers: list[str] | None = None,
    rows: list[list[str]] | None = None,
    bbox: list[float] | None = None,
    caption: str = "",
) -> dict[str, Any]:
    """Create a serializable structured content block with only applicable metadata."""
    ctype = content_type if content_type in VALID_CONTENT_TYPES else "paragraph"
    block: dict[str, Any] = {
        "block_id": block_id,
        "content_type": ctype,
        "text": text,
        "block_order": int(block_order),
        "extraction_method": extraction_method,
    }
    if source_id:
        block["source_id"] = source_id
    if page_number is not None:
        block["page_number"] = int(page_number)
    if section_path:
        block["section_path"] = section_path
    if heading_level is not None:
        block["heading_level"] = int(heading_level)
    if table_id:
        block["table_id"] = table_id
    if table_index is not None:
        block["table_index"] = int(table_index)
    if headers is not None:
        block["headers"] = list(headers)
    if rows is not None:
        block["rows"] = [list(r) for r in rows]
    if bbox is not None:
        block["bbox"] = [round(float(v), 2) for v in bbox]
    if caption:
        block["caption"] = caption
    return block
