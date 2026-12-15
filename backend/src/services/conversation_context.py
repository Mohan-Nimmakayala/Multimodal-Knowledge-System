import json
import re
from typing import Any

import requests

from config import Config
from src.qa.ollama_client import is_local_ollama_url
from src.retrieval.reranker import extract_technical_identifiers

CONTEXTUALIZATION_SCHEMA = {
    "type": "object",
    "properties": {
        "requires_context": {"type": "boolean"},
        "contextualized_query": {"type": "string"},
        "identified_references": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["requires_context", "contextualized_query", "identified_references"],
}

_PRONOUN_OR_REF_RE = re.compile(
    r"\b(?:it|its|they|them|their|theirs|this|that|these|those|former|latter|above|previous|earlier|same|both|one)\b",
    re.IGNORECASE,
)
_FOLLOW_UP_PREFIX_RE = re.compile(
    r"^(?:and\b|also\b|what\s+about\b|how\s+about\b|why\s+so\b|can\s+you\s+(?:explain|elaborate|clarify|compare|summarize|put))\b",
    re.IGNORECASE,
)
_REFORMAT_RE = re.compile(
    r"\b(?:in\s+a\s+table|as\s+a\s+table|more\s+simply|simpler|summarize\s+that|shorter|more\s+detail|elaborate\s+on\s+that)\b",
    re.IGNORECASE,
)

_CONTEXTUALIZE_SYSTEM_PROMPT = (
    "You resolve follow-up references in a technical conversation into a self-contained search query. "
    "RULES:\n"
    "1. Use the recent conversation ONLY to resolve pronouns/references (e.g., 'it', 'their', 'the two approaches').\n"
    "2. Preserve ALL exact technical identifiers (class names, method names, numbers) verbatim.\n"
    "3. Do NOT invent entities or facts not present in the conversation.\n"
    "4. If the question is already standalone, set requires_context=false and return the original question."
)


def build_bounded_context(
    messages: list[dict] | None,
    max_messages: int | None = None,
    max_chars: int | None = None,
) -> list[dict]:
    """Select the most recent valid conversation turns within message and char budgets."""
    if not messages:
        return []
    m_limit = max(0, int(max_messages if max_messages is not None else Config.CONVERSATION_MAX_CONTEXT_MESSAGES))
    c_limit = max(0, int(max_chars if max_chars is not None else Config.CONVERSATION_MAX_CONTEXT_CHARS))
    if m_limit == 0 or c_limit == 0:
        return []

    valid = [
        {
            "role": str(m.get("role")),
            "content": str(m.get("original_question") or m.get("content") or "").strip()
            if m.get("role") == "user"
            else str(m.get("content") or "").strip(),
        }
        for m in messages
        if m.get("role") in ("user", "assistant")
        and m.get("status", "completed") != "failed"
        and str(m.get("content") or "").strip()
    ]
    if not valid:
        return []

    recent = valid[-m_limit:]
    selected: list[dict] = []
    used_chars = 0
    for item in reversed(recent):
        cost = len(item["content"]) + 16
        if selected and used_chars + cost > c_limit:
            break
        if not selected and cost > c_limit:
            # Keep the most recent turn truncated cleanly at a word boundary
            truncated = item["content"][: max(32, c_limit - 16)].rsplit(" ", 1)[0].strip()
            selected.insert(0, {"role": item["role"], "content": truncated or item["content"][:c_limit]})
            break
        selected.insert(0, item)
        used_chars += cost
    return selected


def classify_follow_up(question: str, recent_messages: list[dict] | None) -> str:
    """Classify whether a question is standalone, a presentation reformat, or a follow-up."""
    clean = (question or "").strip()
    if not clean or not recent_messages:
        return "standalone"

    has_pronoun = bool(_PRONOUN_OR_REF_RE.search(clean))
    if _REFORMAT_RE.search(clean) and (has_pronoun or len(clean.split()) <= 12):
        return "reformat"

    identifiers = extract_technical_identifiers(clean)
    if identifiers and not has_pronoun and not _FOLLOW_UP_PREFIX_RE.match(clean):
        return "standalone"

    if has_pronoun or _FOLLOW_UP_PREFIX_RE.match(clean) or len(clean.split()) <= 5:
        return "follow_up"

    return "standalone"


def _preserves_all_identifiers(query: str, identifiers: list[str]) -> bool:
    if not identifiers:
        return True
    low = query.lower()
    return all(ident.lower() in low for ident in identifiers)


def _format_context_for_prompt(recent_messages: list[dict]) -> str:
    lines: list[str] = []
    for m in recent_messages:
        role_label = "User" if m["role"] == "user" else "Assistant"
        lines.append(f"{role_label}: {m['content']}")
    return "\n".join(lines)


def contextualize_follow_up(
    question: str,
    recent_messages: list[dict] | None,
    enabled: bool | None = None,
    timeout: int | None = None,
    use_llm: bool = True,
    llm_caller: Any = None,
) -> dict:
    """Resolve follow-up references into a retrieval query while preserving the original question."""
    original = (question or "").strip()
    if not original:
        return {
            "original_question": "",
            "contextualized_query": "",
            "requires_context": False,
            "question_category": "standalone",
            "identified_references": [],
            "method": "empty",
            "error": None,
        }

    is_enabled = Config.CONVERSATION_CONTEXT_ENABLED if enabled is None else bool(enabled)
    bounded = build_bounded_context(recent_messages)
    category = classify_follow_up(original, bounded)

    if not is_enabled or not bounded or category == "standalone":
        return {
            "original_question": original,
            "contextualized_query": original,
            "requires_context": False,
            "question_category": category,
            "identified_references": [],
            "method": "heuristic_skip",
            "error": None,
        }

    identifiers = extract_technical_identifiers(original)

    try:
        if llm_caller is not None:
            parsed = llm_caller(original, bounded, category)
            if isinstance(parsed, str):
                parsed = json.loads(parsed)
        elif use_llm and Config.LLM_PROVIDER.lower() == "ollama" and Config.OLLAMA_MODEL:
            clean_url = (Config.OLLAMA_BASE_URL or "").strip().rstrip("/")
            if not Config.OLLAMA_ALLOW_REMOTE and not is_local_ollama_url(clean_url):
                raise RuntimeError("Non-local Ollama endpoint blocked.")
            resolved_timeout = int(
                timeout if timeout is not None else Config.CONVERSATION_CONTEXT_TIMEOUT_SECONDS
            )
            ctx_text = _format_context_for_prompt(bounded)
            user_prompt = (
                f"Recent Conversation:\n{ctx_text}\n\n"
                f"Latest User Question: {original}\n"
                "Return JSON resolving any references for document search."
            )
            payload = {
                "model": Config.OLLAMA_MODEL,
                "messages": [
                    {"role": "system", "content": _CONTEXTUALIZE_SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
                "stream": False,
                "think": False,
                "format": CONTEXTUALIZATION_SCHEMA,
                "options": {"temperature": 0.0},
            }
            resp = requests.post(f"{clean_url}/api/chat", json=payload, timeout=resolved_timeout)
            resp.raise_for_status()
            raw_content = ((resp.json().get("message") or {}).get("content") or "").strip()
            parsed = json.loads(raw_content)
        else:
            return {
                "original_question": original,
                "contextualized_query": original,
                "requires_context": False,
                "question_category": category,
                "identified_references": [],
                "method": "llm_unavailable_skip",
                "error": None,
            }

        if not isinstance(parsed, dict):
            raise ValueError("Contextualization response must be a JSON object.")
        req_ctx = bool(parsed.get("requires_context", True))
        ctx_query = " ".join(str(parsed.get("contextualized_query") or "").split()).strip()
        refs = [str(r).strip() for r in (parsed.get("identified_references") or []) if str(r).strip()]

        if not ctx_query or len(ctx_query) > 300:
            raise ValueError("Invalid or oversized contextualized_query.")
        if identifiers and not _preserves_all_identifiers(ctx_query, identifiers):
            raise ValueError("Contextualized query dropped required technical identifiers.")

        return {
            "original_question": original,
            "contextualized_query": ctx_query if req_ctx else original,
            "requires_context": req_ctx,
            "question_category": category,
            "identified_references": refs,
            "method": "ollama_llm",
            "error": None,
        }
    except Exception as exc:
        return {
            "original_question": original,
            "contextualized_query": original,
            "requires_context": False,
            "question_category": category,
            "identified_references": [],
            "method": "fallback",
            "error": str(exc),
        }
