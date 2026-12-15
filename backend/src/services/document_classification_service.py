import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests

from config import Config
from src.indexing.vector_store import VectorStore
from src.qa.ollama_client import is_local_ollama_url
from src.retrieval.lexical_retriever import invalidate_lexical_index

ALLOWED_DOCUMENT_TYPES = (
    "Technical documentation",
    "Reference material",
    "Report",
    "Proposal",
    "Contract",
    "Policy",
    "Specification",
    "Manual",
    "Article",
    "Other",
)

_TYPE_LOOKUP = {t.lower(): t for t in ALLOWED_DOCUMENT_TYPES}

_GENERIC_STOP_TAGS = frozenset(
    {
        "document",
        "documents",
        "information",
        "content",
        "file",
        "files",
        "text",
        "data",
        "page",
        "pages",
        "general",
        "misc",
    }
)

CLASSIFICATION_SCHEMA = {
    "type": "object",
    "properties": {
        "document_type": {"type": "string"},
        "topics": {"type": "array", "items": {"type": "string"}},
        "tags": {"type": "array", "items": {"type": "string"}},
        "rationale": {"type": "string"},
    },
    "required": ["document_type", "topics", "tags", "rationale"],
}

_CLASSIFY_SYSTEM_PROMPT = (
    "You are a conservative document classifier. Given a filename, headings, and representative excerpts, "
    "return JSON with:\n"
    f"1. document_type: one of {', '.join(ALLOWED_DOCUMENT_TYPES)}.\n"
    "2. topics: 1 to 4 concise subject-matter topics.\n"
    "3. tags: 1 to 5 specific lowercase tags (avoid generic tags like 'document', 'information', 'content').\n"
    "4. rationale: one short sentence grounded in the provided excerpt.\n"
    "Do not invent facts or infer sensitive personal attributes."
)


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _clean_label_list(raw_items: Any, max_items: int, lowercase: bool = False) -> list[str]:
    if not isinstance(raw_items, list):
        return []
    out: list[str] = []
    seen: set[str] = set()
    for item in raw_items:
        if not isinstance(item, str):
            continue
        val = " ".join(item.split()).strip()
        if not val or len(val) > 50:
            continue
        low = val.lower()
        if low in _GENERIC_STOP_TAGS or low in seen:
            continue
        seen.add(low)
        out.append(low if lowercase else val)
        if len(out) >= max_items:
            break
    return out


def build_classification_excerpt(
    file_name: str,
    content_units: list[dict],
    max_chars: int = 2400,
) -> str:
    """Build a bounded structural excerpt (headings + representative text) for classification."""
    if not content_units:
        return ""
    headings: list[str] = []
    excerpts: list[str] = []
    for unit in content_units:
        meta = unit.get("metadata") or {}
        blocks = meta.get("structured_blocks") or []
        if blocks:
            for blk in blocks:
                btype = blk.get("content_type")
                txt = (blk.get("text") or "").strip()
                if not txt:
                    continue
                if btype == "heading" and txt not in headings:
                    headings.append(txt)
                elif len(excerpts) < 8:
                    excerpts.append(txt[:400])
        else:
            txt = (unit.get("text") or "").strip()
            if txt and len(excerpts) < 8:
                excerpts.append(txt[:600])

    parts = [f"Filename: {file_name}"]
    if headings:
        parts.append("Headings: " + " | ".join(headings[:12]))
    if excerpts:
        parts.append("Excerpts:\n" + "\n\n".join(excerpts))
    combined = "\n".join(parts).strip()
    return combined[:max_chars]


def _validate_classification_payload(payload: dict) -> dict | None:
    if not isinstance(payload, dict):
        return None
    raw_type = " ".join(str(payload.get("document_type") or "").split()).strip()
    if not raw_type:
        return None
    doc_type = _TYPE_LOOKUP.get(raw_type.lower(), "Other")
    topics = _clean_label_list(payload.get("topics"), max_items=4, lowercase=False)
    tags = _clean_label_list(payload.get("tags"), max_items=5, lowercase=True)
    rationale = " ".join(str(payload.get("rationale") or "").split()).strip()[:300]
    if not topics and not tags:
        return None
    return {
        "document_type": doc_type,
        "topics": topics,
        "tags": tags,
        "rationale": rationale,
    }


def classify_document_with_ollama(
    file_name: str,
    content_units: list[dict],
    model: str = Config.OLLAMA_MODEL,
    base_url: str = Config.OLLAMA_BASE_URL,
    timeout: int = Config.QUERY_REFINEMENT_TIMEOUT_SECONDS,
    allow_remote: bool = Config.OLLAMA_ALLOW_REMOTE,
    llm_caller: Any = None,
) -> dict:
    """Generate a validated AI classification suggestion without altering document ownership."""
    excerpt = build_classification_excerpt(file_name, content_units)
    if not excerpt or len(excerpt.strip()) < 15:
        return {
            "success": False,
            "classification_status": "pending",
            "error": "Document contains insufficient text for classification.",
        }

    try:
        if llm_caller is not None:
            parsed = llm_caller(excerpt)
            if isinstance(parsed, str):
                parsed = json.loads(parsed)
        else:
            clean_url = (base_url or "").strip().rstrip("/")
            if not clean_url or not model:
                return {
                    "success": False,
                    "classification_status": "pending",
                    "error": "Ollama model is not configured.",
                }
            if not allow_remote and not is_local_ollama_url(clean_url):
                return {
                    "success": False,
                    "classification_status": "failed",
                    "error": "Remote Ollama endpoint blocked.",
                }
            req_payload = {
                "model": model,
                "messages": [
                    {"role": "system", "content": _CLASSIFY_SYSTEM_PROMPT},
                    {"role": "user", "content": excerpt},
                ],
                "stream": False,
                "think": False,
                "format": CLASSIFICATION_SCHEMA,
                "options": {"temperature": 0.0},
            }
            resp = requests.post(f"{clean_url}/api/chat", json=req_payload, timeout=timeout)
            resp.raise_for_status()
            raw_content = ((resp.json().get("message") or {}).get("content") or "").strip()
            parsed = json.loads(raw_content)

        validated = _validate_classification_payload(parsed)
        if not validated:
            return {
                "success": False,
                "classification_status": "failed",
                "error": "Classification output failed schema validation.",
            }
        return {
            "success": True,
            "classification_status": "suggested",
            "classification_source": "ai_suggested",
            "classification_model": model,
            "classification_timestamp": _now_iso(),
            **validated,
            "error": None,
        }
    except Exception as exc:
        return {
            "success": False,
            "classification_status": "pending",
            "error": str(exc),
        }


def _load_manifest(manifest_path: Path) -> dict:
    if not manifest_path.is_file():
        return {"documents": {}}
    return json.loads(manifest_path.read_text(encoding="utf-8"))


def _save_manifest(manifest_path: Path, data: dict) -> None:
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = manifest_path.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp_path, manifest_path)


def _sync_classification_to_chroma(
    store: VectorStore,
    file_id: str,
    classification: dict,
) -> None:
    if store.count() == 0:
        return
    existing = store.get_by_file_id(file_id)
    ids = existing.get("ids") or []
    metas = existing.get("metadatas") or []
    if not ids:
        return
    doc_type = str(classification.get("document_type") or "")
    topics_text = "|".join(str(t).strip().lower() for t in (classification.get("topics") or []) if str(t).strip())
    tags_text = "|".join(str(t).strip().lower() for t in (classification.get("tags") or []) if str(t).strip())
    new_metas = []
    for meta in metas:
        m = dict(meta or {})
        if doc_type:
            m["document_type"] = doc_type
        else:
            m.pop("document_type", None)
        if topics_text:
            m["topics_text"] = topics_text
        else:
            m.pop("topics_text", None)
        if tags_text:
            m["tags_text"] = tags_text
        else:
            m.pop("tags_text", None)
        new_metas.append(m)
    store.collection.update(ids=ids, metadatas=new_metas)


def classify_and_store_suggestion(
    file_id: str,
    content_units: list[dict],
    manifest_path: Path = Config.LIBRARY_MANIFEST_PATH,
    vector_store: VectorStore | None = None,
    llm_caller: Any = None,
    force: bool = False,
) -> dict:
    """Run AI classification for a managed document while protecting user-confirmed metadata."""
    manifest = _load_manifest(manifest_path)
    entry = (manifest.get("documents") or {}).get(file_id)
    if not entry:
        return {"success": False, "error": f"Document '{file_id}' not found."}

    existing_cls = entry.get("classification") or {}
    if not force and existing_cls.get("classification_source") == "user_confirmed":
        return {
            "success": True,
            "skipped": True,
            "classification": existing_cls,
            "message": "User-confirmed classification preserved.",
            "error": None,
        }

    cls_res = classify_document_with_ollama(
        entry.get("file_name", "document"),
        content_units,
        llm_caller=llm_caller,
    )
    if not cls_res["success"]:
        entry["classification"] = {
            "document_type": existing_cls.get("document_type", ""),
            "topics": existing_cls.get("topics", []),
            "tags": existing_cls.get("tags", []),
            "classification_status": cls_res["classification_status"],
            "classification_source": existing_cls.get("classification_source", "none"),
            "classification_timestamp": _now_iso(),
            "error": cls_res.get("error"),
        }
        _save_manifest(manifest_path, manifest)
        return {"success": False, "classification": entry["classification"], "error": cls_res.get("error")}

    cls_record = {
        "document_type": cls_res["document_type"],
        "topics": cls_res["topics"],
        "tags": cls_res["tags"],
        "rationale": cls_res["rationale"],
        "classification_status": "suggested",
        "classification_source": "ai_suggested",
        "classification_model": cls_res["classification_model"],
        "classification_timestamp": cls_res["classification_timestamp"],
    }
    entry["classification"] = cls_record
    _save_manifest(manifest_path, manifest)
    return {"success": True, "classification": cls_record, "error": None}


def save_classification_review(
    file_id: str,
    action: str,
    document_type: str | None = None,
    topics: list[str] | None = None,
    tags: list[str] | None = None,
    manifest_path: Path = Config.LIBRARY_MANIFEST_PATH,
    vector_store: VectorStore | None = None,
    lexical_index_dir: Path = Config.LEXICAL_INDEX_DIR,
) -> dict:
    """Accept, edit, reject, or manually set document classification without changing ownership."""
    manifest = _load_manifest(manifest_path)
    entry = (manifest.get("documents") or {}).get(file_id)
    if not entry:
        return {"success": False, "error": f"Document '{file_id}' not found."}

    cur = dict(entry.get("classification") or {})
    act = (action or "").strip().lower()

    if act == "reject":
        updated = {
            "document_type": "",
            "topics": [],
            "tags": [],
            "rationale": cur.get("rationale", ""),
            "classification_status": "rejected",
            "classification_source": "user_rejected",
            "classification_timestamp": _now_iso(),
        }
    elif act in ("accept", "edit", "manual"):
        chosen_type = (
            _TYPE_LOOKUP.get(document_type.strip().lower(), document_type.strip())
            if isinstance(document_type, str) and document_type.strip()
            else (cur.get("document_type") or "Other")
        )
        chosen_topics = (
            _clean_label_list(topics, max_items=6, lowercase=False)
            if topics is not None
            else (cur.get("topics") or [])
        )
        chosen_tags = (
            _clean_label_list(tags, max_items=8, lowercase=True)
            if tags is not None
            else (cur.get("tags") or [])
        )
        updated = {
            "document_type": chosen_type,
            "topics": chosen_topics,
            "tags": chosen_tags,
            "rationale": cur.get("rationale", ""),
            "classification_status": "confirmed",
            "classification_source": "user_confirmed" if act != "manual" else "manual",
            "classification_model": cur.get("classification_model", ""),
            "classification_timestamp": _now_iso(),
        }
    else:
        return {"success": False, "error": f"Unsupported review action '{action}'."}

    entry["classification"] = updated
    _save_manifest(manifest_path, manifest)

    store = vector_store or VectorStore()
    _sync_classification_to_chroma(store, file_id, updated)
    try:
        invalidate_lexical_index(lexical_index_dir)
    except Exception:
        pass

    return {"success": True, "file_id": file_id, "classification": updated, "error": None}
