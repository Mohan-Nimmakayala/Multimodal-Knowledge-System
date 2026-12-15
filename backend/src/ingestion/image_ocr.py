import io
import os
import re
import shutil
from pathlib import Path

import pytesseract
from PIL import Image, UnidentifiedImageError

from config import Config


def resolve_tesseract_cmd() -> str | None:
    """Locate the Tesseract executable via config, PATH, or standard install folders."""
    if Config.TESSERACT_CMD:
        return Config.TESSERACT_CMD

    on_path = shutil.which("tesseract")
    if on_path:
        return on_path

    if os.name == "nt":
        for env_var in ("ProgramFiles", "ProgramFiles(x86)", "LOCALAPPDATA"):
            base = os.environ.get(env_var)
            if not base:
                continue
            candidates = [
                Path(base) / "Tesseract-OCR" / "tesseract.exe",
                Path(base) / "Programs" / "Tesseract-OCR" / "tesseract.exe",
            ]
            for candidate in candidates:
                if candidate.is_file():
                    return str(candidate)

    return None


def resolve_ocr_languages(requested: str | None = None) -> tuple[str, list[str]]:
    """Filter requested Tesseract OCR languages against installed packs, warning on missing ones."""
    raw = (requested or Config.OCR_LANGUAGES or Config.OCR_LANGUAGE or "eng").strip()
    parts = [p.strip() for p in raw.split("+") if p.strip()]
    if not parts:
        parts = ["eng"]
    try:
        installed = set(pytesseract.get_languages(config=""))
    except Exception:
        return "+".join(parts), []

    available = [p for p in parts if p in installed]
    missing = [p for p in parts if p not in installed]
    warnings = (
        [f"Requested Tesseract OCR language pack(s) unavailable and skipped: {', '.join(missing)}."]
        if missing
        else []
    )
    if not available:
        if "eng" in installed:
            available = ["eng"]
            warnings.append("Fell back to installed 'eng' OCR language pack.")
        else:
            available = parts
    return "+".join(available), warnings


def _normalize_ocr_text(raw_text: str) -> str:
    """Clean excessive OCR whitespace while preserving meaningful line structure."""
    text = raw_text.replace("\r\n", "\n").replace("\r", "\n")
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.split("\n")]
    cleaned = "\n".join(lines)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def extract_image_text(
    file_name: str,
    file_bytes: bytes,
    file_type: str | None = None,
) -> dict:
    """Extract readable printed text from a PNG or JPG image using Tesseract OCR."""
    ext = Path(file_name).suffix.lower()
    resolved_type = file_type or ("png" if ext == ".png" else "jpg")

    def _fail(message: str, warnings: list[str] | None = None) -> dict:
        return {
            "success": False,
            "file_name": file_name,
            "file_type": resolved_type,
            "extracted_text": "",
            "content_units": [],
            "metadata": {
                "file_name": file_name,
                "file_type": resolved_type,
                "image_name": file_name,
            },
            "warnings": warnings or [],
            "error": message,
        }

    if not file_bytes:
        return _fail(f"Image '{file_name}' is empty.")

    tesseract_cmd = resolve_tesseract_cmd()
    if not tesseract_cmd:
        return _fail(
            "Tesseract OCR executable was not found on PATH or via TESSERACT_CMD configuration."
        )
    pytesseract.pytesseract.tesseract_cmd = tesseract_cmd

    lang_str, lang_warnings = resolve_ocr_languages()

    try:
        with Image.open(io.BytesIO(file_bytes)) as img:
            img.load()
            original_mode = img.mode
            if img.mode not in ("RGB", "L"):
                # Convert palette/alpha/CMYK/1-bit images so Tesseract reads them reliably
                img = img.convert("RGB")
            raw_ocr = pytesseract.image_to_string(img, lang=lang_str)
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        return _fail(f"Failed to read image '{file_name}': {exc}")
    except pytesseract.TesseractNotFoundError:
        return _fail(
            f"Tesseract OCR executable could not be invoked at '{tesseract_cmd}'."
        )
    except pytesseract.TesseractError as exc:
        return _fail(f"Tesseract OCR failed on '{file_name}': {exc}")

    cleaned_text = _normalize_ocr_text(raw_ocr or "")
    has_meaningful_text = bool(
        re.search(r"[A-Za-z0-9\u0900-\u097F\u0C00-\u0C7F\u0B80-\u0BFF]", cleaned_text)
    )

    if not cleaned_text or not has_meaningful_text:
        warning = (
            f"No meaningful printed text was detected in image '{file_name}'."
        )
        return _fail(warning, warnings=lang_warnings + [warning])

    unit_metadata = {
        "file_name": file_name,
        "file_type": resolved_type,
        "image_name": file_name,
    }

    return {
        "success": True,
        "file_name": file_name,
        "file_type": resolved_type,
        "extracted_text": cleaned_text,
        "content_units": [{"text": cleaned_text, "metadata": unit_metadata}],
        "metadata": {
            "file_name": file_name,
            "file_type": resolved_type,
            "image_name": file_name,
            "image_mode": original_mode,
            "ocr_language": lang_str,
        },
        "warnings": lang_warnings,
        "error": None,
    }
