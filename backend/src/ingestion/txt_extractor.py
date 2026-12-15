import re

from src.ingestion.document_structure import (
    STRUCTURE_VERSION,
    build_section_path,
    format_table_block_text,
    make_structured_block,
    update_heading_stack,
)

_MD_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
_FENCE_RE = re.compile(r"^```")
_LIST_LINE_RE = re.compile(r"^(?:[-*+•]|\d+[.)])\s+")
_HR_RE = re.compile(r"^(?:-{3,}|={3,}|\*{3,})$")
_TABLE_SEP_RE = re.compile(r"^\|?\s*:?-{2,}:?(?:\s*\|\s*:?-{2,}:?)+\s*\|?$")


def _split_md_row(line: str) -> list[str]:
    stripped = line.strip()
    if stripped.startswith("|"):
        stripped = stripped[1:]
    if stripped.endswith("|"):
        stripped = stripped[:-1]
    return [cell.strip() for cell in stripped.split("|")]


def _parse_txt_blocks(normalized: str) -> tuple[list[dict], int, int, int]:
    """Parse explicit headings, fenced code blocks, Markdown tables, lists, and paragraphs."""
    lines = normalized.split("\n")
    blocks: list[dict] = []
    heading_stack: list[tuple[int, str]] = []
    heading_count = 0
    table_count = 0
    code_count = 0
    block_order = 0
    i = 0
    n = len(lines)

    while i < n:
        line = lines[i]
        stripped = line.strip()

        if not stripped or _HR_RE.match(stripped):
            i += 1
            continue

        # 1. Fenced code block
        if _FENCE_RE.match(stripped):
            i += 1
            code_lines: list[str] = []
            while i < n and not _FENCE_RE.match(lines[i].strip()):
                code_lines.append(lines[i])
                i += 1
            if i < n and _FENCE_RE.match(lines[i].strip()):
                i += 1
            code_text = "\n".join(code_lines).strip("\n")
            if code_text.strip():
                code_count += 1
                blocks.append(
                    make_structured_block(
                        block_id=f"txt_b{block_order}",
                        content_type="code",
                        text=code_text,
                        block_order=block_order,
                        extraction_method="txt_fenced_code",
                        section_path=build_section_path(heading_stack),
                    )
                )
                block_order += 1
            continue

        # 2. Explicit Markdown heading
        h_match = _MD_HEADING_RE.match(stripped)
        if h_match:
            level = len(h_match.group(1))
            title = h_match.group(2).strip()
            heading_stack = update_heading_stack(heading_stack, level, title)
            heading_count += 1
            blocks.append(
                make_structured_block(
                    block_id=f"txt_b{block_order}",
                    content_type="heading",
                    text=title,
                    block_order=block_order,
                    extraction_method="txt_markdown_heading",
                    section_path=build_section_path(heading_stack),
                    heading_level=level,
                )
            )
            block_order += 1
            i += 1
            continue

        # 3. Markdown pipe table (header + separator + data rows)
        if "|" in stripped and i + 1 < n and _TABLE_SEP_RE.match(lines[i + 1].strip()):
            headers = _split_md_row(stripped)
            i += 2
            data_rows: list[list[str]] = []
            while i < n and "|" in lines[i].strip() and lines[i].strip():
                data_rows.append(_split_md_row(lines[i]))
                i += 1
            if data_rows:
                table_count += 1
                table_text = format_table_block_text(headers, data_rows)
                blocks.append(
                    make_structured_block(
                        block_id=f"txt_b{block_order}",
                        content_type="table",
                        text=table_text,
                        block_order=block_order,
                        extraction_method="txt_markdown_table",
                        section_path=build_section_path(heading_stack),
                        table_id=f"t{table_count}",
                        table_index=table_count,
                        headers=headers,
                        rows=data_rows,
                    )
                )
                block_order += 1
            continue

        # 4. Bulleted / numbered list item(s)
        if _LIST_LINE_RE.match(stripped):
            list_lines: list[str] = [stripped]
            i += 1
            while i < n and _LIST_LINE_RE.match(lines[i].strip()):
                list_lines.append(lines[i].strip())
                i += 1
            blocks.append(
                make_structured_block(
                    block_id=f"txt_b{block_order}",
                    content_type="list_item",
                    text="\n".join(list_lines),
                    block_order=block_order,
                    extraction_method="txt_list",
                    section_path=build_section_path(heading_stack),
                )
            )
            block_order += 1
            continue

        # 5. Plain paragraph
        para_lines: list[str] = [stripped]
        i += 1
        while i < n:
            nxt = lines[i].strip()
            if (
                not nxt
                or _HR_RE.match(nxt)
                or _FENCE_RE.match(nxt)
                or _MD_HEADING_RE.match(nxt)
                or _LIST_LINE_RE.match(nxt)
                or ("|" in nxt and i + 1 < n and _TABLE_SEP_RE.match(lines[i + 1].strip()))
            ):
                break
            para_lines.append(nxt)
            i += 1
        blocks.append(
            make_structured_block(
                block_id=f"txt_b{block_order}",
                content_type="paragraph",
                text=" ".join(para_lines),
                block_order=block_order,
                extraction_method="txt_plain",
                section_path=build_section_path(heading_stack),
            )
        )
        block_order += 1

    return blocks, heading_count, table_count, code_count


def extract_txt_text(file_name: str, file_bytes: bytes) -> dict:
    """Decode and extract structure-aware text from a TXT file with encoding fallbacks."""
    if not file_bytes:
        return {
            "success": False,
            "file_name": file_name,
            "file_type": "txt",
            "extracted_text": "",
            "content_units": [],
            "metadata": {"file_name": file_name, "file_type": "txt"},
            "warnings": [],
            "error": f"TXT '{file_name}' is empty.",
        }

    warnings: list[str] = []
    decoded_text = None
    encoding_used = None

    for encoding in ("utf-8-sig", "cp1252", "latin-1"):
        try:
            decoded_text = file_bytes.decode(encoding)
            encoding_used = encoding
            if encoding != "utf-8-sig":
                warnings.append(
                    f"TXT '{file_name}' was not valid UTF-8; decoded using '{encoding}' fallback."
                )
            break
        except UnicodeDecodeError:
            continue

    if decoded_text is None:
        return {
            "success": False,
            "file_name": file_name,
            "file_type": "txt",
            "extracted_text": "",
            "content_units": [],
            "metadata": {"file_name": file_name, "file_type": "txt"},
            "warnings": warnings,
            "error": f"Could not decode TXT '{file_name}' with supported text encodings.",
        }

    normalized = decoded_text.replace("\r\n", "\n").replace("\r", "\n").strip()
    if not normalized:
        return {
            "success": False,
            "file_name": file_name,
            "file_type": "txt",
            "extracted_text": "",
            "content_units": [],
            "metadata": {
                "file_name": file_name,
                "file_type": "txt",
                "encoding": encoding_used,
            },
            "warnings": warnings + [f"TXT '{file_name}' contains only whitespace."],
            "error": f"TXT '{file_name}' contains no readable text.",
        }

    structured_blocks, heading_count, table_count, code_count = _parse_txt_blocks(normalized)

    return {
        "success": True,
        "file_name": file_name,
        "file_type": "txt",
        "extracted_text": normalized,
        "content_units": [
            {
                "text": normalized,
                "metadata": {
                    "file_name": file_name,
                    "file_type": "txt",
                    "structure_version": STRUCTURE_VERSION,
                    "structured_blocks": structured_blocks,
                },
            }
        ],
        "metadata": {
            "file_name": file_name,
            "file_type": "txt",
            "encoding": encoding_used,
            "heading_count": heading_count,
            "table_count": table_count,
            "code_count": code_count,
            "structure_version": STRUCTURE_VERSION,
        },
        "warnings": warnings,
        "error": None,
    }
