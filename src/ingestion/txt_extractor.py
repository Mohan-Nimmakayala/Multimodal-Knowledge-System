def extract_txt_text(file_name: str, file_bytes: bytes) -> dict:
    """Decode and extract readable text from a TXT file with encoding fallbacks."""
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

    return {
        "success": True,
        "file_name": file_name,
        "file_type": "txt",
        "extracted_text": normalized,
        "content_units": [
            {
                "text": normalized,
                "metadata": {"file_name": file_name, "file_type": "txt"},
            }
        ],
        "metadata": {
            "file_name": file_name,
            "file_type": "txt",
            "encoding": encoding_used,
        },
        "warnings": warnings,
        "error": None,
    }
