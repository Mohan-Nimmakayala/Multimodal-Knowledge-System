import json
import re
import time
from typing import Any

import requests

from config import Config
from src.knowledge_graph.entity_resolver import (
    normalize_entity_name,
    normalize_predicate,
)
from src.knowledge_graph.graph_store import GraphStore
from src.qa.ollama_client import is_local_ollama_url

_GRAPH_QUERY_PLAN_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "query_type": {
            "type": "string",
            "enum": [
                "entity",
                "relationship",
                "incoming_relationship",
                "outgoing_relationship",
                "connected_entities",
                "multi_hop",
                "comparison",
                "general",
            ],
        },
        "entities": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "entity_type": {"type": "string"},
                },
                "required": ["name"],
            },
        },
        "predicates": {"type": "array", "items": {"type": "string"}},
        "traversal_direction": {
            "type": "string",
            "enum": ["outgoing", "incoming", "both"],
        },
        "max_hops": {"type": "integer"},
        "requires_graph": {"type": "boolean"},
    },
    "required": [
        "query_type",
        "entities",
        "predicates",
        "traversal_direction",
        "max_hops",
        "requires_graph",
    ],
}

_PREDICATE_HINTS: list[tuple[tuple[str, ...], str]] = [
    (("implement", "implements", "implemented by"), "IMPLEMENTS"),
    (("extend", "extends", "inherit", "inherits"), "EXTENDS"),
    (("depend", "depends on", "dependency", "require", "requires"), "DEPENDS_ON"),
    (("built on", "based on"), "BUILT_ON"),
    (("use", "uses", "using", "utilize"), "USES"),
    (("query", "queries", "queried"), "QUERIES"),
    (("store", "stores", "persisted in", "persist"), "STORES"),
    (("provide", "provides", "offer", "offers"), "PROVIDES"),
    (("throw", "throws", "raise", "raises"), "THROWS"),
    (("connect", "connects", "connected", "link", "links"), "CONNECTS_TO"),
    (("contain", "contains", "include", "includes"), "CONTAINS"),
    (("part of", "belongs to"), "PART_OF"),
]

_WORD_BOUNDARY_TEMPLATE = r"(?<![a-z0-9_]){term}(?![a-z0-9_])"


def _classify_intent_heuristically(question: str) -> tuple[str, str, int, bool]:
    """Return (query_type, traversal_direction, max_hops, graph_helpful_hint)."""
    cleaned = re.sub(r"[^\w\s-]", " ", (question or "").lower())
    q = f" {' '.join(cleaned.split())} "

    if any(
        p in q
        for p in (
            " exact contents ",
            " exact text ",
            " quote ",
            " verbatim ",
            " word for word ",
            " summarize this paragraph ",
        )
    ):
        return "general", "both", 1, False

    if any(
        p in q
        for p in (
            " connected ",
            " connection ",
            " between ",
            " link ",
            " path ",
            " chain ",
            " indirectly ",
            " relate ",
            " related ",
        )
    ):
        return "multi_hop", "both", min(2, Config.GRAPH_MAX_HOPS), True

    if any(p in q for p in (" compare ", " difference ", " differences ", " vs ", " versus ")):
        return "comparison", "both", 1, True

    if any(
        p in q
        for p in (
            " what depends on ",
            " which classes implement ",
            " which frameworks implement ",
            " implemented by ",
            " used by ",
            " stored in ",
            " thrown by ",
            " inherits from ",
            " extends ",
        )
    ):
        return "incoming_relationship", "incoming", 1, True

    if any(
        p in q
        for p in (
            " depend on ",
            " depends on ",
            " implement",
            " uses ",
            " use ",
            " query ",
            " queries ",
            " stores ",
            " provide",
            " throw",
            " associated with ",
            " relationship ",
        )
    ):
        return "outgoing_relationship", "outgoing", 1, True

    if any(
        p in q
        for p in (
            " which ",
            " what components ",
            " what technologies ",
            " what frameworks ",
        )
    ):
        return "connected_entities", "both", 1, True

    return "entity", "both", 1, True


def _extract_predicate_hints(question: str) -> list[str]:
    cleaned = re.sub(r"[^\w\s-]", " ", (question or "").lower())
    q = f" {' '.join(cleaned.split())} "
    found: list[str] = []
    for phrases, pred in _PREDICATE_HINTS:
        if any(f" {p}" in q for p in phrases):
            if pred not in found:
                found.append(pred)
    return found


def match_scoped_entities(
    question: str,
    scoped_candidates: list[dict],
    proposed_names: list[str] | None = None,
    max_seeds: int = Config.GRAPH_MAX_SEED_ENTITIES,
) -> list[dict]:
    """Deterministically match question terms or proposed names against scoped graph entities."""
    if not scoped_candidates:
        return []

    q_norm = normalize_entity_name(question)
    proposed_norms = [
        normalize_entity_name(n) for n in (proposed_names or []) if normalize_entity_name(n)
    ]

    scored: list[tuple[float, dict]] = []
    for ent in scoped_candidates:
        cand_norm = str(ent.get("normalized_name") or "").strip()
        if not cand_norm:
            continue
        aliases = [
            normalize_entity_name(a)
            for a in (ent.get("aliases") or [])
            if normalize_entity_name(a)
        ]
        all_names = [cand_norm] + [a for a in aliases if a != cand_norm]

        best_score = 0.0
        matched_via = ""

        # 1. Exact full match against proposed LLM entity name or question
        for pname in proposed_norms:
            if pname == cand_norm:
                best_score = max(best_score, 1.0)
                matched_via = "exact_canonical"
            elif pname in aliases:
                best_score = max(best_score, 0.95)
                matched_via = "exact_alias"

        # 2. Boundary-aware match in question text (preserves technical punctuation)
        for idx, name in enumerate(all_names):
            if len(name) < 2:
                continue
            pattern = _WORD_BOUNDARY_TEMPLATE.format(term=re.escape(name))
            if re.search(pattern, q_norm):
                score = 1.0 if idx == 0 else 0.92
                # Slightly prefer longer/more specific technical identifiers
                score += min(0.05, len(name) * 0.002)
                if score > best_score:
                    best_score = score
                    matched_via = "exact_in_query" if idx == 0 else "alias_in_query"

        if best_score > 0.0:
            item = dict(ent)
            item["match_score"] = round(best_score, 4)
            item["matched_via"] = matched_via
            scored.append((best_score, item))

    scored.sort(
        key=lambda x: (x[0], len(x[1].get("canonical_name") or "")),
        reverse=True,
    )
    return [item for _, item in scored[: max(1, int(max_seeds))]]


def _call_ollama_query_planner(
    question: str,
    model: str,
    base_url: str,
    timeout: int,
    allow_remote: bool,
) -> dict[str, Any]:
    clean_url = (base_url or "").strip().rstrip("/")
    if not clean_url or not model:
        raise RuntimeError("Ollama query planner model is not configured.")
    if not allow_remote and not is_local_ollama_url(clean_url):
        raise RuntimeError("Remote Ollama endpoint blocked for graph query planner.")

    system_prompt = (
        "You are a knowledge graph query planner. Analyze the user's question and output "
        "a compact JSON plan with query_type, candidate entity names (preserving exact "
        "technical identifiers like Java class names, dotted package names, and numbers), "
        "relationship predicates (UPPER_SNAKE_CASE), traversal_direction, max_hops (1 or 2), "
        "and requires_graph (true/false). Never invent database IDs."
    )
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"Question: {question}"},
        ],
        "stream": False,
        "think": False,
        "format": _GRAPH_QUERY_PLAN_SCHEMA,
        "options": {"temperature": 0.0},
    }
    resp = requests.post(f"{clean_url}/api/chat", json=payload, timeout=timeout)
    resp.raise_for_status()
    raw = ((resp.json().get("message") or {}).get("content") or "").strip()
    return json.loads(raw)


def plan_graph_query(
    question: str,
    graph_store: GraphStore | None = None,
    workspace_id: str | None = None,
    collection_id: str | None = None,
    contextualized_query: str | None = None,
    use_llm: bool = True,
    llm_caller: Any = None,
    max_seed_entities: int | None = None,
    max_hops_limit: int | None = None,
) -> dict[str, Any]:
    """Build a deterministic-first, scope-aware graph query plan."""
    t0 = time.perf_counter()
    original_question = (question or "").strip()
    effective_query = (contextualized_query or original_question).strip()
    hop_cap = max(1, min(3, int(max_hops_limit if max_hops_limit is not None else Config.GRAPH_MAX_HOPS)))
    seed_cap = max(1, int(max_seed_entities if max_seed_entities is not None else Config.GRAPH_MAX_SEED_ENTITIES))

    if not effective_query:
        return {
            "original_user_question": original_question,
            "contextualized_retrieval_query": effective_query,
            "query_type": "general",
            "matched_entities": [],
            "proposed_entity_names": [],
            "predicates": [],
            "traversal_direction": "both",
            "max_hops": 1,
            "requires_graph": False,
            "planner_method": "empty",
            "planner_error": None,
            "latency_ms": 0.0,
        }

    store = graph_store or GraphStore()
    scoped_candidates = store.list_scoped_entity_candidates(
        workspace_id=workspace_id,
        collection_id=collection_id,
    )

    q_type, direction, hops, graph_helpful = _classify_intent_heuristically(effective_query)
    predicates = _extract_predicate_hints(effective_query)
    matched = match_scoped_entities(
        effective_query,
        scoped_candidates,
        max_seeds=seed_cap,
    )

    planner_method = "deterministic"
    planner_error = None
    proposed_names: list[str] = []

    # Invoke optional local Qwen planner only for complex/ambiguous queries when enabled
    should_try_llm = (
        use_llm
        and graph_helpful
        and bool(scoped_candidates)
        and (
            llm_caller is not None
            or (
                Config.GRAPH_RETRIEVAL_ENABLED
                and Config.LLM_PROVIDER.lower() == "ollama"
                and (not matched or q_type in ("multi_hop", "comparison"))
            )
        )
    )

    if should_try_llm:
        try:
            if llm_caller is not None:
                plan_raw = llm_caller(effective_query)
            else:
                plan_raw = _call_ollama_query_planner(
                    effective_query,
                    model=Config.GRAPH_MODEL_ID or Config.OLLAMA_MODEL,
                    base_url=Config.OLLAMA_BASE_URL,
                    timeout=min(15, Config.QUERY_REFINEMENT_TIMEOUT_SECONDS),
                    allow_remote=Config.OLLAMA_ALLOW_REMOTE,
                )
            if isinstance(plan_raw, dict):
                planner_method = "deterministic+qwen"
                raw_type = str(plan_raw.get("query_type") or q_type).strip().lower()
                if raw_type in (
                    "entity",
                    "relationship",
                    "incoming_relationship",
                    "outgoing_relationship",
                    "connected_entities",
                    "multi_hop",
                    "comparison",
                    "general",
                ):
                    q_type = raw_type
                raw_dir = str(plan_raw.get("traversal_direction") or direction).strip().lower()
                if raw_dir in ("outgoing", "incoming", "both"):
                    direction = raw_dir
                if isinstance(plan_raw.get("max_hops"), int):
                    hops = max(1, min(hop_cap, int(plan_raw["max_hops"])))
                for ent_obj in plan_raw.get("entities") or []:
                    if isinstance(ent_obj, dict) and ent_obj.get("name"):
                        proposed_names.append(str(ent_obj["name"]).strip())
                for p in plan_raw.get("predicates") or []:
                    if p and str(p).strip():
                        p_code, _ = normalize_predicate(str(p))
                        if p_code not in predicates:
                            predicates.append(p_code)
                if plan_raw.get("requires_graph") is False and not matched:
                    graph_helpful = False
                if proposed_names:
                    matched = match_scoped_entities(
                        effective_query,
                        scoped_candidates,
                        proposed_names=proposed_names,
                        max_seeds=seed_cap,
                    )
        except Exception as exc:
            planner_error = str(exc)

    hops = max(1, min(hop_cap, hops))
    if q_type in ("multi_hop", "connected_entities") and len(matched) >= 2:
        hops = min(hop_cap, max(2, hops))

    requires_graph = bool(graph_helpful and matched and q_type != "general")
    elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)

    return {
        "original_user_question": original_question,
        "contextualized_retrieval_query": effective_query,
        "query_type": q_type,
        "matched_entities": matched,
        "proposed_entity_names": proposed_names,
        "predicates": predicates,
        "traversal_direction": direction,
        "max_hops": hops,
        "requires_graph": requires_graph,
        "planner_method": planner_method,
        "planner_error": planner_error,
        "latency_ms": elapsed_ms,
    }
