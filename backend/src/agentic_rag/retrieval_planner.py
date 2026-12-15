import json
import time
from typing import Any

import requests

from config import Config
from src.knowledge_graph.graph_query_planner import plan_graph_query
from src.knowledge_graph.graph_store import GraphStore
from src.qa.ollama_client import is_local_ollama_url
from src.retrieval.query_refiner import (
    _heuristic_comparison_queries,
    classify_query,
)
from src.retrieval.reranker import extract_technical_identifiers
from src.services.conversation_context import classify_follow_up
from src.services.language_service import detect_query_language

_ALLOWED_STRATEGIES = ("dense", "bm25", "hybrid", "graph", "hybrid_graph", "reuse_previous")

_AGENT_PLAN_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "query_type": {
            "type": "string",
            "enum": [
                "exact_identifier",
                "conceptual",
                "relationship",
                "multi_part",
                "comparison",
                "general",
            ],
        },
        "retrieval_strategy": {
            "type": "string",
            "enum": ["dense", "bm25", "hybrid", "graph", "hybrid_graph"],
        },
        "retrieval_queries": {"type": "array", "items": {"type": "string"}},
        "subquestions": {"type": "array", "items": {"type": "string"}},
        "requires_graph": {"type": "boolean"},
        "maximum_retrieval_rounds": {"type": "integer"},
        "expected_evidence": {"type": "array", "items": {"type": "string"}},
        "brief_rationale": {"type": "string"},
    },
    "required": [
        "query_type",
        "retrieval_strategy",
        "retrieval_queries",
        "subquestions",
        "requires_graph",
        "maximum_retrieval_rounds",
        "expected_evidence",
        "brief_rationale",
    ],
}


def _check_scoped_graph_coverage(
    graph_store: GraphStore | None,
    workspace_id: str | None,
    collection_id: str | None,
) -> dict[str, Any]:
    """Inspect whether the active scope has any current validated graph facts."""
    store = graph_store
    if store is None:
        if not Config.GRAPH_DB_PATH.is_file():
            return {"available": False, "entities": 0, "facts": 0, "reason": "Graph DB not initialized."}
        store = GraphStore(Config.GRAPH_DB_PATH)
    try:
        stats = store.get_scoped_stats(workspace_id=workspace_id, collection_id=collection_id)
        has_facts = int(stats.get("facts", 0)) > 0
        return {
            "available": has_facts,
            "entities": int(stats.get("entities", 0)),
            "facts": int(stats.get("facts", 0)),
            "reason": "Scoped graph ready." if has_facts else "No validated graph facts in active scope.",
        }
    except Exception as exc:
        return {"available": False, "entities": 0, "facts": 0, "reason": f"Graph check failed: {exc}"}


def _split_multi_part_deterministically(query: str, max_variants: int) -> list[str]:
    """Split obvious two-part questions deterministically without exceeding max_variants."""
    parts = [p.strip(" ?.;") for p in query.replace("?", "?|").split("|") if p.strip(" ?.;")]
    if len(parts) >= 2:
        return parts[:max_variants]
    for sep in (" and how ", " and what ", " and why ", " as well as "):
        if sep in query.lower():
            idx = query.lower().index(sep)
            left = query[:idx].strip(" ,.;?")
            right = query[idx + 4 :].strip(" ,.;?") if sep.startswith(" and ") else query[idx + len(sep) :].strip(" ,.;?")
            if left and right:
                return [left, right][:max_variants]
    return []


def _call_ollama_agent_plan(
    query: str,
    graph_available: bool,
    model: str,
    base_url: str,
    timeout: int,
    allow_remote: bool,
) -> dict[str, Any]:
    clean_url = (base_url or "").strip().rstrip("/")
    if not clean_url or not model:
        raise RuntimeError("Ollama planner model is not configured.")
    if not allow_remote and not is_local_ollama_url(clean_url):
        raise RuntimeError("Remote Ollama endpoint blocked.")

    system_prompt = (
        "You are a bounded retrieval planner. Choose the smallest effective retrieval strategy "
        "(dense, bm25, hybrid, graph, or hybrid_graph). "
        "Keep retrieval_queries <= 3, preserve exact technical identifiers verbatim, "
        "and only select graph or hybrid_graph when graph_available is true and the question asks about "
        "entity relationships or connections."
    )
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": f"Question: {query}\ngraph_available: {str(graph_available).lower()}",
            },
        ],
        "stream": False,
        "think": False,
        "format": _AGENT_PLAN_SCHEMA,
        "options": {"temperature": 0.0},
    }
    resp = requests.post(f"{clean_url}/api/chat", json=payload, timeout=timeout)
    resp.raise_for_status()
    raw = ((resp.json().get("message") or {}).get("content") or "").strip()
    return json.loads(raw)


def create_retrieval_plan(
    original_question: str,
    contextualized_query: str | None = None,
    conversation_messages: list[dict] | None = None,
    graph_store: GraphStore | None = None,
    workspace_id: str | None = None,
    collection_id: str | None = None,
    use_llm: bool = True,
    llm_caller: Any = None,
) -> dict[str, Any]:
    """Build a bounded, deterministic-first retrieval plan for the agent controller."""
    t0 = time.perf_counter()
    orig_q = (original_question or "").strip()
    eff_q = (contextualized_query or orig_q).strip()
    max_variants = Config.AGENT_MAX_QUERY_VARIANTS
    max_rounds = Config.AGENT_MAX_RETRIEVAL_ROUNDS

    # 1. Presentation-only reformat follow-up reuse
    fu_kind = classify_follow_up(orig_q, conversation_messages)
    if fu_kind == "reformat" and conversation_messages:
        has_prior_ans = any(
            m.get("role") == "assistant" and str(m.get("content") or "").strip()
            for m in conversation_messages
        )
        if has_prior_ans:
            return {
                "query_type": "general",
                "retrieval_strategy": "reuse_previous",
                "retrieval_queries": [],
                "subquestions": [],
                "requires_graph": False,
                "maximum_retrieval_rounds": 0,
                "expected_evidence": ["Prior assistant answer formatting transformation"],
                "brief_rationale": "Presentation-only follow-up; reusing prior grounded answer without new retrieval.",
                "graph_coverage": {"available": False, "entities": 0, "facts": 0, "reason": "Skipped for reformat."},
                "planner_method": "deterministic",
                "planner_fallback": False,
                "planner_error": None,
                "latency_ms": round((time.perf_counter() - t0) * 1000, 2),
            }

    # 2. Reuse Stage 11 query classification + Stage 18 graph planning + Stage 20 language detection
    lang_info = detect_query_language(eff_q)
    base_cat = classify_query(eff_q)
    identifiers = extract_technical_identifiers(eff_q)
    coverage = _check_scoped_graph_coverage(graph_store, workspace_id, collection_id)

    graph_plan: dict[str, Any] = {}
    if coverage["available"] and Config.GRAPH_RETRIEVAL_ENABLED:
        gstore = graph_store or GraphStore(Config.GRAPH_DB_PATH)
        graph_plan = plan_graph_query(
            question=orig_q,
            graph_store=gstore,
            workspace_id=workspace_id,
            collection_id=collection_id,
            contextualized_query=eff_q,
            use_llm=False,
        )

    matched_entities = graph_plan.get("matched_entities") or []
    g_qtype = graph_plan.get("query_type") or ""

    # 3. Deterministic strategy selection (prioritize relationship/graph intent when scoped graph matches)
    subquestions: list[str] = []
    retrieval_queries = [eff_q] if eff_q else []
    requires_graph = False

    if (
        lang_info["is_non_english"]
        and Config.MULTILINGUAL_RETRIEVAL_ENABLED
    ):
        query_type = "conceptual" if base_cat != "exact_identifier" else "exact_identifier"
        strategy = "multilingual_dense"
        rationale = f"Non-English query detected ({lang_info['language_name']}); routing to multilingual dense retrieval."
    elif (
        matched_entities
        and g_qtype in ("multi_hop", "relationship", "outgoing_relationship", "incoming_relationship", "connected_entities")
    ):
        query_type = "relationship"
        requires_graph = True
        strategy = "graph"
        rationale = f"Matched scoped graph entities ({', '.join(e['canonical_name'] for e in matched_entities[:3])}); using bounded Graph RAG."
    elif base_cat == "exact_identifier":
        query_type = "exact_identifier"
        strategy = "bm25" if len(identifiers) >= 1 and len(eff_q.split()) <= 10 else "hybrid"
        rationale = "Exact technical identifier detected; using lexical/hybrid retrieval without graph overhead."
    elif base_cat == "comparison":
        query_type = "comparison"
        comp_subs = _heuristic_comparison_queries(eff_q)
        subquestions = comp_subs[:max_variants]
        for sq in subquestions:
            if sq not in retrieval_queries and len(retrieval_queries) < max_variants:
                retrieval_queries.append(sq)
        strategy = "hybrid_graph" if (coverage["available"] and matched_entities) else "hybrid"
        requires_graph = strategy == "hybrid_graph"
        rationale = "Comparison query decomposed into bounded concept queries."
    elif base_cat == "multi_part":
        query_type = "multi_part"
        subs = _split_multi_part_deterministically(eff_q, max_variants)
        subquestions = subs[:max_variants]
        for sq in subquestions:
            if sq not in retrieval_queries and len(retrieval_queries) < max_variants:
                retrieval_queries.append(sq)
        strategy = "hybrid"
        rationale = "Multi-part query decomposed into bounded subquestions."
    else:
        query_type = "conceptual"
        strategy = "hybrid"
        rationale = "Conceptual/factual query; using Hybrid RRF retrieval."

    planner_method = "deterministic"
    planner_fallback = False
    planner_error = None

    # 4. Optional local Qwen planning only for complex/ambiguous queries
    should_call_llm = (
        use_llm
        and (
            llm_caller is not None
            or (
                Config.AGENTIC_RAG_ENABLED
                and Config.LLM_PROVIDER.lower() == "ollama"
                and query_type in ("multi_part", "comparison")
                and not subquestions
            )
        )
    )
    if should_call_llm:
        try:
            raw_plan = (
                llm_caller(eff_q)
                if llm_caller is not None
                else _call_ollama_agent_plan(
                    eff_q,
                    graph_available=bool(coverage["available"]),
                    model=Config.OLLAMA_MODEL,
                    base_url=Config.OLLAMA_BASE_URL,
                    timeout=min(Config.AGENT_PLANNER_TIMEOUT_SECONDS, 20),
                    allow_remote=Config.OLLAMA_ALLOW_REMOTE,
                )
            )
            if not isinstance(raw_plan, dict):
                raise ValueError("Planner returned non-object JSON.")

            prop_strat = str(raw_plan.get("retrieval_strategy") or "").strip().lower()
            if prop_strat not in ("dense", "bm25", "hybrid", "graph", "hybrid_graph"):
                raise ValueError(f"Unsupported retrieval strategy '{prop_strat}'.")

            # Enforce graph availability and identifier preservation
            if prop_strat in ("graph", "hybrid_graph") and not coverage["available"]:
                prop_strat = "hybrid"
                rationale = "Graph coverage unavailable in scope; using deterministic hybrid fallback."
            else:
                strategy = prop_strat
                requires_graph = strategy in ("graph", "hybrid_graph")
                if raw_plan.get("brief_rationale"):
                    rationale = str(raw_plan["brief_rationale"]).strip()[:240]

            prop_qtype = str(raw_plan.get("query_type") or query_type).strip().lower()
            if prop_qtype in ("exact_identifier", "conceptual", "relationship", "multi_part", "comparison", "general"):
                query_type = prop_qtype

            prop_subs = [
                str(s).strip()
                for s in (raw_plan.get("subquestions") or [])
                if str(s).strip()
            ][:max_variants]
            if prop_subs:
                subquestions = prop_subs

            merged_queries = [eff_q]
            for rq in (raw_plan.get("retrieval_queries") or []) + subquestions:
                rq_clean = str(rq).strip()
                if rq_clean and rq_clean not in merged_queries and len(merged_queries) < max_variants:
                    merged_queries.append(rq_clean)
            retrieval_queries = merged_queries
            planner_method = "deterministic+qwen"
        except Exception as exc:
            planner_fallback = True
            planner_error = str(exc)

    return {
        "query_type": query_type,
        "retrieval_strategy": strategy,
        "retrieval_queries": retrieval_queries[:max_variants],
        "subquestions": subquestions[:max_variants],
        "requires_graph": bool(requires_graph),
        "maximum_retrieval_rounds": max_rounds,
        "expected_evidence": [eff_q],
        "brief_rationale": rationale,
        "graph_coverage": coverage,
        "graph_plan": graph_plan,
        "planner_method": planner_method,
        "planner_fallback": planner_fallback,
        "planner_error": planner_error,
        "latency_ms": round((time.perf_counter() - t0) * 1000, 2),
    }
