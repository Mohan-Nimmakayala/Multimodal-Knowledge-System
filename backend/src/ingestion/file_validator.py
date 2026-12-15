import io
from pathlib import Path
from zipfile import BadZipFile, ZipFile

import docx
import pymupdf
from PIL import Image, UnidentifiedImageError

from config import Config

EXTENSION_TO_TYPE = {
    ".pdf": "pdf",
    ".docx": "docx",
    ".txt": "txt",
    ".png": "png",
    ".jpg": "jpg",
    ".jpeg": "jpg",
}


def _is_valid_text_bytes(file_bytes: bytes) -> bool:
    """Reject binary payloads disguised as plain text files."""
    if b"\x00" in file_bytes:
        return False

    # Reject common binary file headers even if they lack null bytes
    binary_prefixes = (b"%PDF-", b"\x89PNG\r\n\x1a\n", b"\xff\xd8\xff", b"PK\x03\x04")
    if file_bytes.lstrip().startswith(binary_prefixes):
        return False

    sample = file_bytes[:4096]
    control_chars = sum(
        1 for b in sample if b < 32 and b not in (9, 10, 13)  # tab, LF, CR
    )
    if sample and (control_chars / len(sample)) > 0.10:
        return False

    return True


def validate_file(
    file_name: str,
    file_bytes: bytes,
    max_size_mb: int | None = None,
) -> dict:
    """Validate uploaded filename, size, extension, and actual file content."""
    clean_name = Path(file_name).name if file_name else ""
    extension = Path(clean_name).suffix.lower()
    file_type = EXTENSION_TO_TYPE.get(extension, "")
    size_bytes = len(file_bytes) if file_bytes is not None else 0
    limit_mb = max_size_mb if max_size_mb is not None else Config.MAX_FILE_SIZE_MB

    def _fail(message: str) -> dict:
        return {
            "valid": False,
            "file_name": clean_name or str(file_name),
            "extension": extension,
            "file_type": file_type,
            "size_bytes": size_bytes,
            "error": message,
        }

    if not clean_name:
        return _fail("File name is missing.")

    if extension not in Config.SUPPORTED_EXTENSIONS:
        supported = ", ".join(Config.SUPPORTED_EXTENSIONS)
        return _fail(
            f"Unsupported file extension '{extension or '(none)'}'. Supported formats: {supported}."
        )

    if not file_bytes:
        return _fail(f"File '{clean_name}' is empty (0 bytes).")

    max_bytes = limit_mb * 1024 * 1024
    if size_bytes > max_bytes:
        return _fail(
            f"File '{clean_name}' ({size_bytes / (1024 * 1024):.2f} MB) exceeds the {limit_mb} MB limit."
        )

    if extension == ".pdf":
        if not file_bytes.lstrip().startswith(b"%PDF-"):
            return _fail(
                f"File '{clean_name}' does not have a valid PDF signature (possible extension/content mismatch)."
            )
        try:
            with pymupdf.open(stream=file_bytes, filetype="pdf") as doc:
                if doc.page_count == 0 and not doc.is_encrypted:
                    return _fail(f"PDF '{clean_name}' contains 0 pages.")
        except Exception as exc:
            return _fail(f"PDF '{clean_name}' is corrupt or unreadable: {exc}")

    elif extension == ".docx":
        if not file_bytes.startswith(b"PK\x03\x04"):
            return _fail(
                f"File '{clean_name}' is not a valid DOCX archive (possible extension/content mismatch)."
            )
        try:
            with ZipFile(io.BytesIO(file_bytes)) as zf:
                infos = zf.infolist()
                if len(infos) > 1000:
                    return _fail(f"DOCX '{clean_name}' contains too many archive entries.")
                total_uncompressed = 0
                for info in infos:
                    if info.filename.startswith(("/", "\\")) or ".." in Path(info.filename).parts:
                        return _fail(f"DOCX '{clean_name}' contains an unsafe archive path.")
                    total_uncompressed += max(0, int(info.file_size))
                    if total_uncompressed > 100 * 1024 * 1024:
                        return _fail(f"DOCX '{clean_name}' exceeds safe uncompressed size limits.")
            docx.Document(io.BytesIO(file_bytes))
        except (BadZipFile, KeyError, ValueError, Exception) as exc:
            return _fail(f"DOCX '{clean_name}' is corrupt or invalid: {exc}")

    elif extension in (".png", ".jpg", ".jpeg"):
        expected_format = "PNG" if extension == ".png" else "JPEG"
        try:
            with Image.open(io.BytesIO(file_bytes)) as img:
                actual_format = (img.format or "").upper()
                if actual_format != expected_format:
                    return _fail(
                        f"Image '{clean_name}' content is '{actual_format or 'unknown'}', expected '{expected_format}'."
                    )
                img.verify()
        except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
            return _fail(f"Image '{clean_name}' is corrupt or unreadable: {exc}")

    elif extension == ".txt":
        if not _is_valid_text_bytes(file_bytes):
            return _fail(
                f"File '{clean_name}' appears to be binary content rather than a readable TXT file."
            )

    return {
        "valid": True,
        "file_name": clean_name,
        "extension": extension,
        "file_type": file_type,
        "size_bytes": size_bytes,
        "error": None,
    }
