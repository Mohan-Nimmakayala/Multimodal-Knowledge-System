import json
import re
from typing import Any

import requests

from config import Config
from src.qa.ollama_client import is_local_ollama_url
from src.retrieval.reranker import extract_technical_identifiers

QUERY_CATEGORIES = ("direct", "exact_identifier", "conceptual", "multi_part", "comparison")

QUERY_REFINEMENT_SCHEMA = {
    "type": "object",
    "properties": {
        "refined_queries": {
            "type": "array",
            "items": {"type": "string"},
        },
        "reasoning": {"type": "string"},
    },
    "required": ["refined_queries"],
}

_COMPARISON_RE = re.compile(
    r"\b(?:difference|differences|compare|comparison|versus|vs\.?|similarities\s+and\s+differences|contrast)\b",
    re.IGNORECASE,
)
_MULTI_PART_RE = re.compile(
    r"(?:\?.*\?|\band\s+(?:how|what|why|when|where|which)\b|\bas\s+well\s+as\b|;)",
    re.IGNORECASE,
)
_DIRECT_PREFIX_RE = re.compile(
    r"^(?:what\s+is|define|who\s+is|when\s+was|where\s+is|which\s+section)\b",
    re.IGNORECASE,
)

_REFINEMENT_SYSTEM_PROMPT = (
    "You are a conservative search query refiner for a technical document retrieval system. "
    "Given a user question, generate at most 2 short, focused search queries to improve document retrieval. "
    "RULES:\n"
    "1. Preserve ALL exact technical identifiers, class names, method names, exceptions, and numbers verbatim.\n"
    "2. Do NOT invent facts, synonyms that alter technical meaning, or external concepts.\n"
    "3. For comparison questions (A vs B), output one focused query per concept.\n"
    "4. For multi-part questions, split into concise sub-queries.\n"
    "5. Keep queries short and search-oriented."
)


def classify_query(question: str) -> str:
    """Classify a user question into one of the five retrieval query categories."""
    clean = (question or "").strip()
    if not clean:
        return "direct"

    if _COMPARISON_RE.search(clean):
        return "comparison"

    if _MULTI_PART_RE.search(clean):
        return "multi_part"

    identifiers = extract_technical_identifiers(clean)
    if identifiers:
        return "exact_identifier"

    word_count = len(clean.split())
    if word_count <= 8 or (_DIRECT_PREFIX_RE.match(clean) and word_count <= 11):
        return "direct"

    return "conceptual"


def _heuristic_comparison_queries(question: str) -> list[str]:
    """Extract simple comparison sub-queries deterministically when possible."""
    patterns = [
        r"(?:differences?\s+between|compare|contrast)\s+(.+?)\s+(?:and|vs\.?|versus)\s+(.+?)[\?\.]?$",
        r"(.+?)\s+(?:vs\.?|versus)\s+(.+?)[\?\.]?$",
    ]
    for pat in patterns:
        m = re.search(pat, question.strip(), re.IGNORECASE)
        if m:
            left = m.group(1).strip(" ,.;:?!\"'")
            right = m.group(2).strip(" ,.;:?!\"'")
            if left and right and len(left.split()) <= 6 and len(right.split()) <= 6:
                return [left, right]
    return []


def _preserves_identifiers(candidate_query: str, identifiers: list[str]) -> bool:
    if not identifiers:
        return True
    lowered = candidate_query.lower()
    return any(ident.lower() in lowered for ident in identifiers)


def _call_ollama_refine(
    question: str,
    query_type: str,
    model: str,
    base_url: str,
    timeout: int,
    allow_remote: bool,
) -> list[str]:
    clean_url = (base_url or "").strip().rstrip("/")
    if not clean_url or not model:
        return []
    if not allow_remote and not is_local_ollama_url(clean_url):
        return []

    user_prompt = (
        f"Query category: {query_type}\n"
        f"Original user question: {question}\n"
        "Return JSON with `refined_queries` (at most 2 short search queries)."
    )
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": _REFINEMENT_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        "stream": False,
        "think": False,
        "format": QUERY_REFINEMENT_SCHEMA,
        "options": {"temperature": 0.0},
    }
    resp = requests.post(f"{clean_url}/api/chat", json=payload, timeout=timeout)
    resp.raise_for_status()
    data = resp.json()
    raw_content = ((data.get("message") or {}).get("content") or "").strip()
    if not raw_content:
        return []
    parsed = json.loads(raw_content)
    raw_queries = parsed.get("refined_queries")
    if not isinstance(raw_queries, list):
        return []
    return [str(q).strip() for q in raw_queries if isinstance(q, str) and str(q).strip()]


def refine_query(
    question: str,
    enabled: bool | None = None,
    max_queries: int | None = None,
    timeout: int | None = None,
    use_llm: bool = True,
    llm_caller: Any = None,
) -> dict:
    """Conservatively refine complex queries while always preserving the original query."""
    clean_question = question.strip() if isinstance(question, str) else ""
    if not clean_question:
        return {
            "original_query": "",
            "query_type": "direct",
            "queries": [],
            "refinement_applied": False,
            "method": "empty",
            "error": "Question cannot be empty.",
        }

    is_enabled = Config.QUERY_REFINEMENT_ENABLED if enabled is None else bool(enabled)
    cap = max(1, min(3, int(max_queries if max_queries is not None else Config.MAX_RETRIEVAL_QUERIES)))
    query_type = classify_query(clean_question)
    identifiers = extract_technical_identifiers(clean_question)

    if not is_enabled or cap == 1:
        return {
            "original_query": clean_question,
            "query_type": query_type,
            "queries": [clean_question],
            "refinement_applied": False,
            "method": "disabled",
            "error": None,
        }

    # Fast heuristic path for simple direct questions and exact-identifier lookups
    if query_type in ("direct", "exact_identifier"):
        return {
            "original_query": clean_question,
            "query_type": query_type,
            "queries": [clean_question],
            "refinement_applied": False,
            "method": "heuristic_skip",
            "error": None,
        }

    candidate_rewrites: list[str] = []
    method = "heuristic"
    error_msg: str | None = None

    if use_llm and (llm_caller is not None or (Config.LLM_PROVIDER.lower() == "ollama" and Config.OLLAMA_MODEL)):
        try:
            if llm_caller is not None:
                candidate_rewrites = llm_caller(clean_question, query_type)
            else:
                resolved_timeout = int(
                    timeout if timeout is not None else Config.QUERY_REFINEMENT_TIMEOUT_SECONDS
                )
                candidate_rewrites = _call_ollama_refine(
                    question=clean_question,
                    query_type=query_type,
                    model=Config.OLLAMA_MODEL,
                    base_url=Config.OLLAMA_BASE_URL,
                    timeout=resolved_timeout,
                    allow_remote=Config.OLLAMA_ALLOW_REMOTE,
                )
            if candidate_rewrites:
                method = "ollama_llm"
        except Exception as exc:
            error_msg = str(exc)
            candidate_rewrites = []
            method = "fallback"

    if not candidate_rewrites and query_type == "comparison":
        candidate_rewrites = _heuristic_comparison_queries(clean_question)
        if candidate_rewrites:
            method = "heuristic_comparison"

    final_queries: list[str] = [clean_question]
    seen = {clean_question.lower()}

    for rw in candidate_rewrites:
        clean_rw = " ".join(rw.split()).strip()
        if not clean_rw or clean_rw.lower() in seen:
            continue
        if len(clean_rw) > 200:
            continue
        if identifiers and not _preserves_identifiers(clean_rw, identifiers):
            continue
        final_queries.append(clean_rw)
        seen.add(clean_rw.lower())
        if len(final_queries) >= cap:
            break

    return {
        "original_query": clean_question,
        "query_type": query_type,
        "queries": final_queries,
        "refinement_applied": len(final_queries) > 1,
        "method": method if len(final_queries) > 1 else ("fallback" if error_msg else "unchanged"),
        "error": error_msg,
    }
