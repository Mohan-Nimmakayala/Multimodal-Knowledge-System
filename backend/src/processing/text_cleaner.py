import re
import unicodedata


def clean_text(text: str, preserve_indentation: bool = False) -> str:
    """Normalize extracted text while preserving meaning, punctuation, numbers, and case."""
    if not text or not isinstance(text, str):
        return ""

    # Normalize compatibility Unicode (e.g., ligatures) without altering case or meaning
    cleaned = unicodedata.normalize("NFKC", text)

    # Remove safe extraction artifacts (null bytes, BOM, zero-width spaces)
    cleaned = cleaned.replace("\x00", "").replace("\ufeff", "").replace("\u200b", "")

    # Normalize newline sequences
    cleaned = cleaned.replace("\r\n", "\n").replace("\r", "\n")

    if preserve_indentation:
        lines = [line.rstrip() for line in cleaned.split("\n")]
        cleaned = "\n".join(lines)
        cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
        return cleaned.strip("\n")

    # Collapse horizontal whitespace within each line while keeping line breaks
    lines = [re.sub(r"[ \t\f\v]+", " ", line).strip() for line in cleaned.split("\n")]
    cleaned = "\n".join(lines)

    # Preserve paragraph boundaries while removing excessive blank lines
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)

    return cleaned.strip()
