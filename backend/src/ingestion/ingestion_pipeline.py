from config import Config
from src.ingestion.docx_extractor import extract_docx_text
from src.ingestion.file_validator import validate_file
from src.ingestion.image_ocr import extract_image_text
from src.ingestion.image_understanding import (
    analyze_image_visuals_gemini,
    analyze_image_visuals_routed,
)
from src.ingestion.pdf_extractor import extract_pdf_text
from src.ingestion.txt_extractor import extract_txt_text


def _ingest_image_multimodal(
    clean_name: str,
    file_bytes: bytes,
    file_type: str,
    enable_vision: bool,
    vision_provider: str | None = None,
) -> dict:
    """Run Tesseract OCR and optional visual analysis as distinct content units."""
    ocr_res = extract_image_text(clean_name, file_bytes, file_type=file_type)
    warnings = list(ocr_res.get("warnings") or [])
    content_units: list[dict] = []
    combined_parts: list[str] = []

    if ocr_res["success"]:
        for unit in ocr_res["content_units"]:
            meta = dict(unit.get("metadata") or {})
            meta.update(
                {
                    "file_name": clean_name,
                    "file_type": file_type,
                    "image_name": clean_name,
                    "source_type": "image_ocr",
                    "modality": "image",
                    "extraction_method": "tesseract_ocr",
                }
            )
            content_units.append({"text": unit["text"], "metadata": meta})
        combined_parts.append(ocr_res["extracted_text"])

    vision_res = None
    if enable_vision:
        prov_mode = (vision_provider or "auto").strip().lower()
        if prov_mode == "gemini":
            vision_res = analyze_image_visuals_gemini(clean_name, file_bytes)
        else:
            vision_res = analyze_image_visuals_routed(clean_name, file_bytes)

        if vision_res["success"]:
            actual_prov = vision_res.get("provider") or "gemini"
            content_units.append(
                {
                    "text": vision_res["searchable_text"],
                    "metadata": {
                        "file_name": clean_name,
                        "file_type": file_type,
                        "image_name": clean_name,
                        "source_type": "image_visual_analysis",
                        "modality": "image",
                        "extraction_method": f"{actual_prov}_vision",
                    },
                }
            )
            combined_parts.append(vision_res["searchable_text"])
        else:
            if vision_res.get("error"):
                warnings.append(vision_res["error"])
            warnings.extend(vision_res.get("warnings") or [])

    if not content_units:
        err_msg = ocr_res.get("error") or "No readable text or visual structure extracted."
        if vision_res and vision_res.get("error") and vision_res["error"] not in err_msg:
            err_msg = f"{err_msg} | {vision_res['error']}"
        return {
            "success": False,
            "file_name": clean_name,
            "file_type": file_type,
            "extracted_text": "",
            "content_units": [],
            "metadata": {
                "file_name": clean_name,
                "file_type": file_type,
                "image_name": clean_name,
            },
            "warnings": warnings,
            "error": err_msg,
        }

    metadata = {
        "file_name": clean_name,
        "file_type": file_type,
        "image_name": clean_name,
        "ocr_success": ocr_res["success"],
        "vision_success": bool(vision_res and vision_res["success"]),
    }
    if vision_res and vision_res["success"]:
        metadata["vision_model"] = vision_res.get("model", "")
        metadata["vision_provider"] = vision_res.get("provider", "")
        metadata["vision_fallback_triggered"] = bool(vision_res.get("fallback_triggered", False))
        metadata["visual_analysis"] = {
            "title": vision_res.get("title", ""),
            "image_summary": vision_res.get("image_summary", ""),
            "regions": vision_res.get("regions", []),
            "nodes": vision_res.get("nodes", []),
            "connections": vision_res.get("connections", []),
            "flows": vision_res.get("flows", []),
            "uncertainties": vision_res.get("uncertainties", []),
        }

    return {
        "success": True,
        "file_name": clean_name,
        "file_type": file_type,
        "extracted_text": "\n\n".join(combined_parts),
        "content_units": content_units,
        "metadata": metadata,
        "warnings": warnings,
        "error": None,
    }


def ingest_file(
    file_name: str,
    file_bytes: bytes,
    max_size_mb: int | None = None,
    enable_vision: bool | None = None,
    vision_provider: str | None = None,
) -> dict:
    """Validate an uploaded file and route it to the matching text/OCR/vision extractor."""
    validation = validate_file(file_name, file_bytes, max_size_mb=max_size_mb)
    if not validation["valid"]:
        return {
            "success": False,
            "file_name": validation["file_name"],
            "file_type": validation["file_type"],
            "extracted_text": "",
            "content_units": [],
            "metadata": {
                "file_name": validation["file_name"],
                "file_type": validation["file_type"],
                "size_bytes": validation["size_bytes"],
            },
            "warnings": [],
            "error": validation["error"],
        }

    file_type = validation["file_type"]
    clean_name = validation["file_name"]

    if file_type == "pdf":
        return extract_pdf_text(clean_name, file_bytes)
    if file_type == "docx":
        return extract_docx_text(clean_name, file_bytes)
    if file_type == "txt":
        return extract_txt_text(clean_name, file_bytes)
    if file_type in ("png", "jpg"):
        use_vision = (
            Config.ENABLE_IMAGE_VISION
            if enable_vision is None
            else bool(enable_vision)
        )
        return _ingest_image_multimodal(
            clean_name,
            file_bytes,
            file_type,
            use_vision,
            vision_provider=vision_provider,
        )

    return {
        "success": False,
        "file_name": clean_name,
        "file_type": file_type,
        "extracted_text": "",
        "content_units": [],
        "metadata": {"file_name": clean_name, "file_type": file_type},
        "warnings": [],
        "error": f"No extractor available for file type '{file_type}'.",
    }
