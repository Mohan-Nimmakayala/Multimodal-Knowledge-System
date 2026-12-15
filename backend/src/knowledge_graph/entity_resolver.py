import re
import unicodedata

_GENERIC_ENTITY_STOPWORDS = frozenset(
    {
        "document",
        "documents",
        "section",
        "page",
        "text",
        "content",
        "information",
        "example",
        "examples",
        "system",
        "value",
        "values",
        "item",
        "items",
        "thing",
        "things",
    }
)


def normalize_entity_name(name: str) -> str:
    """Normalize an entity name deterministically while preserving technical punctuation."""
    if not name or not isinstance(name, str):
        return ""
    cleaned = unicodedata.normalize("NFKC", name)
    cleaned = " ".join(cleaned.split()).strip()
    return cleaned.lower()


def normalize_entity_type(entity_type: str) -> str:
    """Normalize an entity type label deterministically."""
    if not entity_type or not isinstance(entity_type, str):
        return "other"
    cleaned = unicodedata.normalize("NFKC", entity_type)
    cleaned = " ".join(cleaned.split()).strip().lower()
    return cleaned or "other"


def normalize_predicate(predicate: str) -> tuple[str, str]:
    """Return (canonical_upper_snake, display_label) while preserving semantic meaning."""
    raw = " ".join(unicodedata.normalize("NFKC", str(predicate or "")).split()).strip()
    if not raw:
        return "RELATED_TO", "related to"
    snake = re.sub(r"[^A-Za-z0-9]+", "_", raw).strip("_").upper()
    if not snake:
        snake = "RELATED_TO"
    display = raw.lower().replace("_", " ")
    return snake[:64], display[:64]


def is_valid_entity_name(name: str) -> bool:
    """Reject empty, single-char non-symbol, or generic filler entity names."""
    norm = normalize_entity_name(name)
    if not norm or len(norm) > 120:
        return False
    if norm in _GENERIC_ENTITY_STOPWORDS:
        return False
    if len(norm) == 1 and norm.isalnum():
        return False
    return True


def build_entity_identity_key(name: str, entity_type: str) -> tuple[str, str]:
    """Build deterministic (normalized_name, normalized_type) identity key."""
    return normalize_entity_name(name), normalize_entity_type(entity_type)


def build_fact_dedup_key(
    subject_entity_id: str,
    predicate: str,
    object_kind: str,
    object_entity_id: str | None,
    object_literal: str | None,
) -> str:
    """Build a directed deduplication key preserving subject -> predicate -> object order."""
    obj_part = (
        f"ent:{object_entity_id}"
        if object_kind == "entity"
        else f"lit:{normalize_entity_name(object_literal or '')}"
    )
    return f"{subject_entity_id}|{predicate}|{obj_part}"
