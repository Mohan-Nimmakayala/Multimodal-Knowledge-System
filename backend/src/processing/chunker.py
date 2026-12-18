import hashlib
import re
import uuid
from typing import Any

from config import Config
from src.ingestion.document_structure import format_table_row_text
from src.processing.text_cleaner import clean_text

SOURCE_TYPE_MAP = {
    "pdf": "pdf_page",
    "docx": "docx_document",
    "txt": "txt_document",
    "png": "image_ocr",
    "jpg": "image_ocr",
}


def build_file_id(file_name: str) -> str:
    """Create a deterministic document identifier from the filename (legacy/fixture helper)."""
    return hashlib.sha256(file_name.encode("utf-8")).hexdigest()[:16]


def generate_document_id() -> str:
    """Generate a unique full UUID4 document identifier for an uploaded library item."""
    return str(uuid.uuid4())


def compute_content_sha256(file_bytes: bytes) -> str:
    """Compute the full SHA-256 hex digest of uploaded file bytes."""
    return hashlib.sha256(file_bytes).hexdigest()


def _count_tokens(text: str, tokenizer: Any = None) -> int:
    """Count tokens using the loaded model tokenizer, or fall back to word count."""
    if tokenizer is not None:
        return len(tokenizer.encode(text, add_special_tokens=False))
    return len(text.split())


def _split_long_segment(
    text: str,
    max_tokens: int,
    overlap_tokens: int,
    tokenizer: Any = None,
) -> list[str]:
    """Split an oversized segment into token-bounded overlapping slices."""
    if tokenizer is not None:
        token_ids = tokenizer.encode(text, add_special_tokens=False)
        if len(token_ids) <= max_tokens:
            return [text]

        step = max(1, max_tokens - overlap_tokens)
        pieces: list[str] = []
        for start in range(0, len(token_ids), step):
            window = token_ids[start : start + max_tokens]
            decoded = tokenizer.decode(window, skip_special_tokens=True).strip()
            if decoded:
                pieces.append(decoded)
            if start + max_tokens >= len(token_ids):
                break
        return pieces

    words = text.split()
    if len(words) <= max_tokens:
        return [text]

    step = max(1, max_tokens - overlap_tokens)
    pieces = []
    for start in range(0, len(words), step):
        window = words[start : start + max_tokens]
        piece = " ".join(window).strip()
        if piece:
            pieces.append(piece)
        if start + max_tokens >= len(words):
            break
    return pieces


def _split_into_segments(
    text: str,
    max_tokens: int,
    overlap_tokens: int,
    tokenizer: Any = None,
) -> list[str]:
    """Split text along paragraph and sentence boundaries, then token-split if needed."""
    paragraphs = [p.strip() for p in re.split(r"\n{2,}", text) if p.strip()]
    segments: list[str] = []

    for para in paragraphs:
        if _count_tokens(para, tokenizer) <= max_tokens:
            segments.append(para)
            continue

        sentences = [
            s.strip() for s in re.split(r"(?<=[.!?])\s+", para) if s.strip()
        ]
        for sentence in sentences:
            if _count_tokens(sentence, tokenizer) <= max_tokens:
                segments.append(sentence)
            else:
                segments.extend(
                    _split_long_segment(sentence, max_tokens, overlap_tokens, tokenizer)
                )

    return segments


def _chunk_single_text(
    text: str,
    chunk_size: int,
    chunk_overlap: int,
    tokenizer: Any = None,
) -> list[str]:
    """Group segments into overlapping chunks that respect the token budget."""
    if not text:
        return []

    if _count_tokens(text, tokenizer) <= chunk_size:
        return [text]

    segments = _split_into_segments(text, chunk_size, chunk_overlap, tokenizer)
    if not segments:
        return []

    chunks: list[str] = []
    current: list[str] = []

    for segment in segments:
        candidate = "\n\n".join(current + [segment]) if current else segment
        if current and _count_tokens(candidate, tokenizer) > chunk_size:
            chunks.append("\n\n".join(current).strip())

            # Retain trailing segments up to chunk_overlap tokens for context continuity
            overlap_items: list[str] = []
            if chunk_overlap > 0:
                for prev in reversed(current):
                    trial = "\n\n".join([prev] + overlap_items)
                    if _count_tokens(trial, tokenizer) <= chunk_overlap:
                        overlap_items.insert(0, prev)
                    else:
                        break
            current = overlap_items + [segment]
        else:
            current.append(segment)

    if current:
        final_chunk = "\n\n".join(current).strip()
        if final_chunk:
            chunks.append(final_chunk)

    return [c for c in chunks if c]


def _format_section_prefix(section_path: str) -> str:
    clean_path = " ".join((section_path or "").split()).strip()
    if not clean_path:
        return ""
    if len(clean_path) > 120:
        clean_path = clean_path[-120:].lstrip(" >")
    return f"[Section: {clean_path}]"


def _build_citation_location(
    file_type: str,
    page_number: int | None = None,
    section_path: str = "",
    table_index: int | None = None,
    row_start: int | None = None,
    row_end: int | None = None,
) -> str:
    parts: list[str] = []
    if file_type == "pdf" and page_number is not None:
        parts.append(f"Page {page_number}")
    if section_path:
        parts.append(f"Section: {section_path}")
    if table_index is not None:
        t_part = f"Table {table_index}"
        if row_start is not None and row_end is not None:
            t_part += f" (Rows {row_start}-{row_end})"
        parts.append(t_part)
    return ", ".join(parts)


def _chunk_table_block(
    block: dict,
    effective_limit: int,
    tokenizer: Any = None,
) -> list[dict]:
    """Split a table deterministically at row boundaries, repeating headers in every chunk."""
    headers = [" ".join(str(h or "").split()).strip() for h in (block.get("headers") or [])]
    rows = block.get("rows") or []
    section_path = block.get("section_path", "")
    caption = block.get("caption", "")

    prefix_lines: list[str] = []
    sec_prefix = _format_section_prefix(section_path)
    if sec_prefix:
        prefix_lines.append(sec_prefix)
    if caption:
        prefix_lines.append(f"Table: {caption}")
    if any(headers):
        prefix_lines.append("Columns: " + " | ".join(h or f"Col {i+1}" for i, h in enumerate(headers)))
    header_block = "\n".join(prefix_lines)

    if not rows:
        fallback_text = clean_text(block.get("text", ""))
        if header_block and fallback_text and header_block not in fallback_text:
            fallback_text = f"{header_block}\n{fallback_text}"
        return [{"text": fallback_text, "row_start": 1, "row_end": 1}] if fallback_text else []

    row_lines: list[tuple[int, str]] = []
    for r_idx, row in enumerate(rows, start=1):
        r_text = format_table_row_text(headers, row)
        if r_text:
            row_lines.append((r_idx, f"Row {r_idx}: {r_text}"))

    if not row_lines:
        return []

    out_chunks: list[dict] = []
    cur_rows: list[tuple[int, str]] = []

    for r_idx, r_line in row_lines:
        candidate_lines = ([header_block] if header_block else []) + [x[1] for x in cur_rows] + [r_line]
        candidate_text = "\n".join(candidate_lines)
        if cur_rows and _count_tokens(candidate_text, tokenizer) > effective_limit:
            chunk_lines = ([header_block] if header_block else []) + [x[1] for x in cur_rows]
            out_chunks.append(
                {
                    "text": "\n".join(chunk_lines).strip(),
                    "row_start": cur_rows[0][0],
                    "row_end": cur_rows[-1][0],
                }
            )
            cur_rows = [(r_idx, r_line)]
        else:
            cur_rows.append((r_idx, r_line))

    if cur_rows:
        chunk_lines = ([header_block] if header_block else []) + [x[1] for x in cur_rows]
        final_text = "\n".join(chunk_lines).strip()
        if _count_tokens(final_text, tokenizer) <= effective_limit:
            out_chunks.append(
                {
                    "text": final_text,
                    "row_start": cur_rows[0][0],
                    "row_end": cur_rows[-1][0],
                }
            )
        else:
            # Single oversized row: token-split while keeping header prefix
            for piece in _split_long_segment(final_text, effective_limit, 0, tokenizer):
                out_chunks.append(
                    {
                        "text": piece,
                        "row_start": cur_rows[0][0],
                        "row_end": cur_rows[-1][0],
                    }
                )
    return out_chunks


def _chunk_code_block(
    block: dict,
    effective_limit: int,
    effective_overlap: int,
    tokenizer: Any = None,
) -> list[str]:
    """Preserve short code blocks intact; split oversized code blocks at line boundaries."""
    cleaned = clean_text(block.get("text", ""), preserve_indentation=True)
    if not cleaned:
        return []
    sec_prefix = _format_section_prefix(block.get("section_path", ""))
    full_text = f"{sec_prefix}\n{cleaned}" if sec_prefix else cleaned
    if _count_tokens(full_text, tokenizer) <= effective_limit:
        return [full_text]

    lines = cleaned.split("\n")
    out: list[str] = []
    cur: list[str] = []
    for line in lines:
        trial_body = "\n".join(cur + [line])
        trial = f"{sec_prefix}\n{trial_body}" if sec_prefix else trial_body
        if cur and _count_tokens(trial, tokenizer) > effective_limit:
            body = "\n".join(cur)
            out.append(f"{sec_prefix}\n{body}" if sec_prefix else body)
            cur = [line]
        else:
            cur.append(line)
    if cur:
        body = "\n".join(cur)
        final_code = f"{sec_prefix}\n{body}" if sec_prefix else body
        if _count_tokens(final_code, tokenizer) <= effective_limit:
            out.append(final_code)
        else:
            out.extend(_split_long_segment(final_code, effective_limit, effective_overlap, tokenizer))
    return [c for c in out if c.strip()]


def _chunk_structured_blocks(
    structured_blocks: list[dict],
    unit_meta: dict,
    effective_limit: int,
    effective_overlap: int,
    tokenizer: Any = None,
) -> list[dict]:
    """Convert structured blocks from one content unit into metadata-rich chunks."""
    file_type = str(unit_meta.get("file_type", "unknown"))
    page_number = int(unit_meta["page_number"]) if file_type == "pdf" and "page_number" in unit_meta else None
    planned: list[dict] = []

    prose_buffer: list[dict] = []

    def _flush_prose_buffer() -> None:
        if not prose_buffer:
            return
        section_path = prose_buffer[0].get("section_path", "")
        sec_prefix = _format_section_prefix(section_path)
        first_block_idx = prose_buffer[0].get("block_order", 0)
        extraction_method = prose_buffer[0].get("extraction_method", "")
        types_in_buf = {b.get("content_type", "paragraph") for b in prose_buffer}
        if len(types_in_buf) == 1:
            buf_ctype = next(iter(types_in_buf))
        elif "ocr_text" in types_in_buf:
            buf_ctype = "ocr_text"
        else:
            buf_ctype = "paragraph"

        # Combine prose texts while keeping paragraph separation
        combined = "\n\n".join(
            clean_text(b.get("text", "")) for b in prose_buffer if clean_text(b.get("text", ""))
        ).strip()
        prose_buffer.clear()
        if not combined:
            return

        prefix_tokens = _count_tokens(sec_prefix, tokenizer) + 2 if sec_prefix else 0
        body_limit = max(16, effective_limit - prefix_tokens)
        body_overlap = min(effective_overlap, body_limit - 1)
        pieces = _chunk_single_text(combined, body_limit, body_overlap, tokenizer)

        for piece in pieces:
            final_text = f"{sec_prefix}\n{piece}" if (sec_prefix and not piece.startswith(sec_prefix)) else piece
            planned.append(
                {
                    "text": final_text,
                    "content_type": buf_ctype,
                    "section_path": section_path,
                    "block_index": int(first_block_idx),
                    "extraction_method": extraction_method,
                    "citation_location": _build_citation_location(
                        file_type, page_number=page_number, section_path=section_path
                    ),
                }
            )

    for block in structured_blocks:
        ctype = block.get("content_type", "paragraph")
        if ctype == "table":
            _flush_prose_buffer()
            table_chunks = _chunk_table_block(block, effective_limit, tokenizer)
            for tc in table_chunks:
                t_idx = block.get("table_index")
                planned.append(
                    {
                        "text": tc["text"],
                        "content_type": "table",
                        "section_path": block.get("section_path", ""),
                        "block_index": int(block.get("block_order", 0)),
                        "table_index": int(t_idx) if t_idx is not None else None,
                        "row_start": tc["row_start"],
                        "row_end": tc["row_end"],
                        "extraction_method": block.get("extraction_method", ""),
                        "citation_location": _build_citation_location(
                            file_type,
                            page_number=page_number,
                            section_path=block.get("section_path", ""),
                            table_index=t_idx,
                            row_start=tc["row_start"],
                            row_end=tc["row_end"],
                        ),
                    }
                )
        elif ctype == "code":
            _flush_prose_buffer()
            code_chunks = _chunk_code_block(block, effective_limit, effective_overlap, tokenizer)
            for cc in code_chunks:
                planned.append(
                    {
                        "text": cc,
                        "content_type": "code",
                        "section_path": block.get("section_path", ""),
                        "block_index": int(block.get("block_order", 0)),
                        "extraction_method": block.get("extraction_method", ""),
                        "citation_location": _build_citation_location(
                            file_type,
                            page_number=page_number,
                            section_path=block.get("section_path", ""),
                        ),
                    }
                )
        else:
            block_sec = block.get("section_path", "")
            if prose_buffer and prose_buffer[0].get("section_path", "") != block_sec:
                _flush_prose_buffer()
            prose_buffer.append(block)

    _flush_prose_buffer()
    return planned


def chunk_content_units(
    content_units: list[dict],
    file_id: str | None = None,
    chunk_size: int = Config.CHUNK_SIZE,
    chunk_overlap: int = Config.CHUNK_OVERLAP,
    tokenizer: Any = None,
    max_seq_length: int | None = None,
    workspace_id: str | None = None,
    collection_id: str | None = None,
    scope_type: str | None = None,
    scope_id: str | None = None,
    conversation_id: str | None = None,
    version_id: str | None = None,
    is_current_version: bool = True,
) -> list[dict]:
    """Clean and chunk Stage 02/12 content units independently while preserving metadata."""
    if not content_units:
        return []

    # Reserve room for model special tokens ([CLS]/[SEP]) and a safety margin
    effective_limit = chunk_size
    if max_seq_length is not None and max_seq_length > 16:
        effective_limit = min(chunk_size, max_seq_length - 16)
    effective_limit = max(16, effective_limit)
    effective_overlap = min(max(0, chunk_overlap), effective_limit - 1)

    chunks: list[dict] = []
    global_chunk_index = 0

    for unit_index, unit in enumerate(content_units):
        unit_meta = dict(unit.get("metadata") or {})
        file_name = str(unit_meta.get("file_name", "unknown"))
        file_type = str(unit_meta.get("file_type", "unknown"))
        resolved_file_id = file_id or build_file_id(file_name)
        source_type = str(
            unit_meta.get("source_type") or SOURCE_TYPE_MAP.get(file_type, file_type)
        )
        structured_blocks = unit_meta.get("structured_blocks")

        if isinstance(structured_blocks, list) and structured_blocks:
            planned_items = _chunk_structured_blocks(
                structured_blocks=structured_blocks,
                unit_meta=unit_meta,
                effective_limit=effective_limit,
                effective_overlap=effective_overlap,
                tokenizer=tokenizer,
            )
        else:
            cleaned = clean_text(unit.get("text", ""))
            if not cleaned:
                continue
            unit_chunks = _chunk_single_text(
                cleaned,
                chunk_size=effective_limit,
                chunk_overlap=effective_overlap,
                tokenizer=tokenizer,
            )
            planned_items = [{"text": t} for t in unit_chunks]

        for item in planned_items:
            chunk_text = item["text"]
            if not chunk_text or not chunk_text.strip():
                continue
            chunk_id = (
                f"{resolved_file_id}_{version_id}_u{unit_index}_c{global_chunk_index}"
                if version_id
                else f"{resolved_file_id}_u{unit_index}_c{global_chunk_index}"
            )
            metadata: dict[str, str | int] = {
                "chunk_id": chunk_id,
                "file_id": resolved_file_id,
                "file_name": file_name,
                "file_type": file_type,
                "source_type": source_type,
                "unit_index": unit_index,
                "chunk_index": global_chunk_index,
            }

            if unit_meta.get("modality"):
                metadata["modality"] = str(unit_meta["modality"])
            if item.get("extraction_method") or unit_meta.get("extraction_method"):
                metadata["extraction_method"] = str(
                    item.get("extraction_method") or unit_meta.get("extraction_method")
                )
            if file_type == "pdf" and "page_number" in unit_meta:
                metadata["page_number"] = int(unit_meta["page_number"])
            if file_type in ("png", "jpg") and "image_name" in unit_meta:
                metadata["image_name"] = str(unit_meta["image_name"])

            # Stage 12 scalar structure metadata (omitting unavailable/empty fields)
            if unit_meta.get("structure_version"):
                metadata["structure_version"] = str(unit_meta["structure_version"])
            if item.get("content_type"):
                metadata["content_type"] = str(item["content_type"])
            if item.get("section_path"):
                metadata["section_path"] = str(item["section_path"])
            if item.get("block_index") is not None:
                metadata["block_index"] = int(item["block_index"])
            if item.get("table_index") is not None:
                metadata["table_index"] = int(item["table_index"])
            if item.get("row_start") is not None:
                metadata["row_start"] = int(item["row_start"])
            if item.get("row_end") is not None:
                metadata["row_end"] = int(item["row_end"])
            if item.get("citation_location"):
                metadata["citation_location"] = str(item["citation_location"])
            if scope_type:
                metadata["scope_type"] = str(scope_type)
            if scope_id:
                metadata["scope_id"] = str(scope_id)
            if conversation_id:
                metadata["conversation_id"] = str(conversation_id)
            if workspace_id:
                metadata["workspace_id"] = str(workspace_id)
            if collection_id:
                metadata["collection_id"] = str(collection_id)
            if version_id:
                metadata["version_id"] = str(version_id)
                metadata["is_current_version"] = bool(is_current_version)

            chunks.append(
                {
                    "id": chunk_id,
                    "text": chunk_text,
                    "metadata": metadata,
                }
            )
            global_chunk_index += 1

    return chunks
