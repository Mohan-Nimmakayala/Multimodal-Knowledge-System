import hashlib
import re
import uuid
from typing import Any

from config import Config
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


def chunk_content_units(
    content_units: list[dict],
    file_id: str | None = None,
    chunk_size: int = Config.CHUNK_SIZE,
    chunk_overlap: int = Config.CHUNK_OVERLAP,
    tokenizer: Any = None,
    max_seq_length: int | None = None,
) -> list[dict]:
    """Clean and chunk Stage 02 content units independently while preserving metadata."""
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
        cleaned = clean_text(unit.get("text", ""))
        if not cleaned:
            continue

        unit_meta = dict(unit.get("metadata") or {})
        file_name = str(unit_meta.get("file_name", "unknown"))
        file_type = str(unit_meta.get("file_type", "unknown"))
        resolved_file_id = file_id or build_file_id(file_name)
        source_type = SOURCE_TYPE_MAP.get(file_type, file_type)

        unit_chunks = _chunk_single_text(
            cleaned,
            chunk_size=effective_limit,
            chunk_overlap=effective_overlap,
            tokenizer=tokenizer,
        )

        for chunk_text in unit_chunks:
            chunk_id = f"{resolved_file_id}_u{unit_index}_c{global_chunk_index}"
            metadata: dict[str, str | int] = {
                "chunk_id": chunk_id,
                "file_id": resolved_file_id,
                "file_name": file_name,
                "file_type": file_type,
                "source_type": source_type,
                "unit_index": unit_index,
                "chunk_index": global_chunk_index,
            }

            if file_type == "pdf" and "page_number" in unit_meta:
                metadata["page_number"] = int(unit_meta["page_number"])
            if file_type in ("png", "jpg") and "image_name" in unit_meta:
                metadata["image_name"] = str(unit_meta["image_name"])

            chunks.append(
                {
                    "id": chunk_id,
                    "text": chunk_text,
                    "metadata": metadata,
                }
            )
            global_chunk_index += 1

    return chunks
