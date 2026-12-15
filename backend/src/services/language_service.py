import re
from typing import Any

_TELUGU_RE = re.compile(r"[\u0C00-\u0C7F]")
_TAMIL_RE = re.compile(r"[\u0B80-\u0BFF]")
_DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
_LATIN_RE = re.compile(r"[A-Za-z]")

_HINDI_MARKERS = frozenset(
    {"क्या", "कैसे", "में", "है", "हैं", "को", "का", "की", "के", "और", "से", "पर", "किस", "कौन"}
)

_LANG_NAMES = {
    "en": "English",
    "hi": "Hindi",
    "te": "Telugu",
    "ta": "Tamil",
    "script_devanagari": "Devanagari-script",
    "unknown": "Unknown",
}

_EXPLICIT_LANG_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\b(?:in|into)\s+hindi\b", re.IGNORECASE), "hi"),
    (re.compile(r"\b(?:in|into)\s+telugu\b", re.IGNORECASE), "te"),
    (re.compile(r"\b(?:in|into)\s+tamil\b", re.IGNORECASE), "ta"),
    (re.compile(r"\b(?:in|into)\s+english\b", re.IGNORECASE), "en"),
]


def detect_explicit_answer_language(text: str) -> str | None:
    """Detect whether the user explicitly requested a specific response language."""
    clean = (text or "").strip()
    if not clean:
        return None
    for pat, code in _EXPLICIT_LANG_PATTERNS:
        if pat.search(clean):
            return code
    return None


def detect_query_language(text: str) -> dict[str, Any]:
    """Conservatively identify query language/script without external API calls."""
    clean = (text or "").strip()
    if not clean:
        return {
            "language_code": "unknown",
            "language_name": "Unknown",
            "script": "unknown",
            "explicit_answer_language": None,
            "is_non_english": False,
        }

    explicit_lang = detect_explicit_answer_language(clean)
    te_count = len(_TELUGU_RE.findall(clean))
    ta_count = len(_TAMIL_RE.findall(clean))
    dev_count = len(_DEVANAGARI_RE.findall(clean))
    lat_count = len(_LATIN_RE.findall(clean))

    if te_count >= 2 and te_count >= ta_count and te_count >= dev_count:
        code, script = "te", "Telugu"
    elif ta_count >= 2 and ta_count >= te_count and ta_count >= dev_count:
        code, script = "ta", "Tamil"
    elif dev_count >= 2:
        tokens = set(clean.split())
        if tokens & _HINDI_MARKERS:
            code, script = "hi", "Devanagari"
        else:
            # Conservative: Devanagari is shared by Hindi, Marathi, Sanskrit, Nepali, etc.
            code, script = "script_devanagari", "Devanagari"
    elif lat_count >= 2:
        code, script = "en", "Latin"
    else:
        code, script = "unknown", "unknown"

    response_lang = explicit_lang or (code if code in ("en", "hi", "te", "ta") else "en")
    return {
        "language_code": code,
        "language_name": _LANG_NAMES.get(code, "Unknown"),
        "script": script,
        "explicit_answer_language": explicit_lang,
        "response_language_code": response_lang,
        "response_language_name": _LANG_NAMES.get(response_lang, "English"),
        "is_non_english": code in ("hi", "te", "ta", "script_devanagari"),
    }
