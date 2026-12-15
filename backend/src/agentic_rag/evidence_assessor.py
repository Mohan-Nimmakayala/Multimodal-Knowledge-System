import json
import time
from typing import Any

import requests

from config import Config
from src.qa.ollama_client import is_local_ollama_url
from src.retrieval.reranker import extract_technical_identifiers

_ASSESSMENT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "assessment": {
            "type": "string",
            "enum": ["sufficient", "partially_sufficient", "insufficient"],
        },
        "covered_requirements": {"type": "array", "items": {"type": "string"}},
        "missing_requirements": {"type": "array", "items": {"type": "string"}},
        "brief_reason": {"type": "string"},
    },
    "required": [
        "assessment",
        "covered_requirements",
        "missing_requirements",
        "brief_reason",
    ],
}


def _call_ollama_assess(
    question: str,
    subquestions: list[str],
    candidates: list[dict[str, Any]],
    model: str,
    base_url: str,
    timeout: int,
    allow_remote: bool,
) -> dict[str, Any]:
    clean_url = (base_url or "").strip().rstrip("/")
    if not clean_url or not model:
        raise RuntimeError("Ollama assessor model is not configured.")
    if not allow_remote and not is_local_ollama_url(clean_url):
        raise RuntimeError("Remote Ollama endpoint blocked.")

    passages = "\n".join(
        f"[{c['chunk_id']}] ({c.get('file_name', 'unknown')}): {str(c.get('content', ''))[:320]}"
        for c in candidates[:6]
    )
    user_msg = (
        f"Question: {question}\n"
        f"Subquestions: {subquestions or [question]}\n"
        f"Candidate Passages:\n{passages}"
    )
    payload = {
        "model": model,
        "messages": [
            {
                "role": "system",
                "content": (
                    "Evaluate whether the candidate passages cover the question's requirements. "
                    "Do not invent facts. Output strict JSON."
                ),
            },
            {"role": "user", "content": user_msg},
        ],
        "stream": False,
        "think": False,
        "format": _ASSESSMENT_SCHEMA,
        "options": {"temperature": 0.0},
    }
    resp = requests.post(f"{clean_url}/api/chat", json=payload, timeout=timeout)
    resp.raise_for_status()
    raw = ((resp.json().get("message") or {}).get("content") or "").strip()
    return json.loads(raw)


def assess_evidence_sufficiency(
    original_question: str,
    contextualized_query: str,
    plan: dict[str, Any],
    candidates: list[dict[str, Any]],
    graph_paths: list[dict[str, Any]] | None = None,
    executed_tools: list[str] | None = None,
    round_number: int = 1,
    use_llm: bool = False,
    llm_caller: Any = None,
) -> dict[str, Any]:
    """Assess whether accumulated evidence covers the query and recommend Round-2 if justified."""
    t0 = time.perf_counter()
    eff_q = (contextualized_query or original_question or "").strip()
    subquestions = list(plan.get("subquestions") or [])
    strategy = str(plan.get("retrieval_strategy") or "hybrid")
    tools_used = set(executed_tools or [])
    identifiers = extract_technical_identifiers(eff_q)

    # 1. Empty candidate set -> insufficient
    if not candidates:
        next_op = None
        if round_number < Config.AGENT_MAX_RETRIEVAL_ROUNDS and Config.AGENT_ENABLE_SECOND_RETRIEVAL:
            if strategy == "graph" and "hybrid_retrieve" not in tools_used:
                next_op = {"tool": "hybrid_retrieve", "query": eff_q, "reason": "Graph returned no evidence; trying hybrid retrieval."}
            elif strategy == "bm25" and "hybrid_retrieve" not in tools_used:
                next_op = {"tool": "hybrid_retrieve", "query": eff_q, "reason": "BM25 returned no candidates; trying hybrid retrieval."}
        return {
            "assessment": "insufficient",
            "covered_requirements": [],
            "missing_requirements": subquestions or [eff_q],
            "brief_reason": "No eligible current-version passages were retrieved.",
            "recommended_next": next_op,
            "assessor_method": "deterministic",
            "latency_ms": round((time.perf_counter() - t0) * 1000, 2),
        }

    # 2. Check exact identifier coverage
    missing_idents: list[str] = []
    if identifiers:
        combined_lower = " \n ".join(str(c.get("content") or "").lower() for c in candidates)
        missing_idents = [ident for ident in identifiers if ident.lower() not in combined_lower]

    # 3. Check subquestion / comparison token coverage
    missing_subs: list[str] = []
    covered_subs: list[str] = []
    for sq in subquestions:
        sq_tokens = [w.lower() for w in sq.split() if len(w) >= 3]
        if not sq_tokens:
            covered_subs.append(sq)
            continue
        matched_any = any(
            any(tok in str(c.get("content") or "").lower() for tok in sq_tokens)
            for c in candidates
        )
        if matched_any:
            covered_subs.append(sq)
        else:
            missing_subs.append(sq)

    # 4. Check graph completeness if relationship query
    graph_incomplete = False
    if plan.get("requires_graph") and strategy == "graph" and not (graph_paths or []):
        graph_incomplete = True

    assessment = "sufficient"
    reason = "Retrieved passages cover the query requirements with valid provenance."
    next_op: dict[str, Any] | None = None

    if missing_idents:
        assessment = "partially_sufficient"
        reason = f"Missing exact identifier(s): {', '.join(missing_idents)}."
        if round_number < Config.AGENT_MAX_RETRIEVAL_ROUNDS and Config.AGENT_ENABLE_SECOND_RETRIEVAL and "bm25_retrieve" not in tools_used:
            next_op = {
                "tool": "bm25_retrieve",
                "query": eff_q,
                "reason": f"Complementary BM25 retrieval for exact identifier(s): {', '.join(missing_idents)}.",
            }
    elif missing_subs:
        assessment = "partially_sufficient"
        reason = f"Missing coverage for subquestion(s): {'; '.join(missing_subs)}."
        if round_number < Config.AGENT_MAX_RETRIEVAL_ROUNDS and Config.AGENT_ENABLE_SECOND_RETRIEVAL:
            next_op = {
                "tool": "hybrid_retrieve",
                "query": missing_subs[0],
                "reason": f"Complementary retrieval for uncovered subquestion: '{missing_subs[0]}'.",
            }
    elif graph_incomplete:
        assessment = "partially_sufficient"
        reason = "Graph traversal returned no complete multi-hop path."
        if round_number < Config.AGENT_MAX_RETRIEVAL_ROUNDS and Config.AGENT_ENABLE_SECOND_RETRIEVAL and "hybrid_retrieve" not in tools_used:
            next_op = {
                "tool": "hybrid_retrieve",
                "query": eff_q,
                "reason": "Complementary hybrid retrieval for missing relationship evidence.",
            }
    elif (
        plan.get("query_type") in ("relationship", "comparison")
        and not (graph_paths or [])
        and (plan.get("graph_coverage") or {}).get("available")
        and "graph_retrieve" not in tools_used
        and "hybrid_graph_retrieve" not in tools_used
        and round_number < Config.AGENT_MAX_RETRIEVAL_ROUNDS
        and Config.AGENT_ENABLE_SECOND_RETRIEVAL
        and len(candidates) < 2
    ):
        assessment = "partially_sufficient"
        reason = "Single passage retrieved for relationship/comparison; checking scoped graph."
        next_op = {
            "tool": "graph_retrieve",
            "query": eff_q,
            "reason": "Complementary scoped graph retrieval for connected entities.",
        }

    # 5. Optional local Qwen assessment for complex queries
    assessor_method = "deterministic"
    if use_llm and assessment == "sufficient" and (len(subquestions) >= 2 or llm_caller is not None):
        try:
            raw_a = (
                llm_caller(eff_q, candidates)
                if llm_caller is not None
                else _call_ollama_assess(
                    eff_q,
                    subquestions,
                    candidates,
                    model=Config.OLLAMA_MODEL,
                    base_url=Config.OLLAMA_BASE_URL,
                    timeout=min(Config.AGENT_EVIDENCE_ASSESSMENT_TIMEOUT_SECONDS, 15),
                    allow_remote=Config.OLLAMA_ALLOW_REMOTE,
                )
            )
            if isinstance(raw_a, dict) and raw_a.get("assessment") in ("sufficient", "partially_sufficient", "insufficient"):
                assessor_method = "deterministic+qwen"
                if raw_a["assessment"] != "sufficient" and round_number < Config.AGENT_MAX_RETRIEVAL_ROUNDS and Config.AGENT_ENABLE_SECOND_RETRIEVAL:
                    missing_req = [str(m).strip() for m in (raw_a.get("missing_requirements") or []) if str(m).strip()]
                    if missing_req and "hybrid_retrieve" not in tools_used:
                        assessment = str(raw_a["assessment"])
                        reason = str(raw_a.get("brief_reason") or reason)
                        next_op = {
                            "tool": "hybrid_retrieve",
                            "query": missing_req[0],
                            "reason": f"Complementary retrieval for missing requirement: {missing_req[0]}",
                        }
        except Exception:
            pass  # Fall back cleanly to deterministic assessment

    return {
        "assessment": assessment,
        "covered_requirements": covered_subs or ([eff_q] if assessment == "sufficient" else []),
        "missing_requirements": missing_idents + missing_subs,
        "brief_reason": reason,
        "recommended_next": next_op,
        "assessor_method": assessor_method,
        "latency_ms": round((time.perf_counter() - t0) * 1000, 2),
    }
