import time
import uuid
from pathlib import Path
from typing import Any

from config import Config
from src.agentic_rag.evidence_assessor import assess_evidence_sufficiency
from src.agentic_rag.retrieval_planner import create_retrieval_plan
from src.agentic_rag.tool_registry import InternalToolRegistry
from src.indexing.embedding_service import EmbeddingService
from src.indexing.vector_store import VectorStore
from src.knowledge_graph.graph_store import GraphStore
from src.qa.answer_generator import AnswerGenerator
from src.retrieval.hybrid_retriever import retrieve_hybrid_chunks
from src.retrieval.reranker import CrossEncoderReranker
from src.services.conversation_context import (
    build_bounded_context,
    contextualize_follow_up,
)

_STRATEGY_TO_TOOL = {
    "dense": "dense_retrieve",
    "bm25": "bm25_retrieve",
    "hybrid": "hybrid_retrieve",
    "graph": "graph_retrieve",
    "hybrid_graph": "hybrid_graph_retrieve",
    "multilingual_dense": "multilingual_dense_retrieve",
}

_STRATEGY_LABELS = {
    "dense": "Agentic RAG — Dense selected",
    "bm25": "Agentic RAG — BM25 selected",
    "hybrid": "Agentic RAG — Hybrid selected",
    "graph": "Agentic RAG — Graph selected",
    "hybrid_graph": "Agentic RAG — Hybrid + Graph selected",
    "multilingual_dense": "Agentic RAG — Multilingual Dense selected",
    "reuse_previous": "Agentic RAG — Prior answer reused",
}


def _merge_candidate(pool: dict[str, dict[str, Any]], cand: dict[str, Any]) -> bool:
    """Merge a retrieved chunk into the deduplicated evidence pool without overwriting earlier ranks."""
    cid = str(cand.get("chunk_id") or "")
    if not cid:
        return False
    existing = pool.get(cid)
    if existing is None:
        item = dict(cand)
        item["retrieval_methods"] = list(dict.fromkeys(item.get("retrieval_methods") or []))
        pool[cid] = item
        return True

    for m in cand.get("retrieval_methods") or []:
        if m not in existing["retrieval_methods"]:
            existing["retrieval_methods"].append(m)
    for rank_key in ("dense_rank", "bm25_rank", "graph_rank"):
        if existing.get(rank_key) is None and cand.get(rank_key) is not None:
            existing[rank_key] = cand[rank_key]
    for score_key in ("dense_similarity", "cosine_distance", "bm25_score", "rrf_score", "graph_score"):
        if cand.get(score_key) is not None and (
            existing.get(score_key) is None or float(cand[score_key]) > float(existing[score_key])
        ):
            existing[score_key] = cand[score_key]
    if cand.get("relevance_score") is not None and float(cand.get("relevance_score") or 0.0) > float(existing.get("relevance_score") or 0.0):
        existing["relevance_score"] = cand["relevance_score"]
    for list_key in ("graph_fact_ids", "graph_evidence_ids", "graph_path_ids", "graph_predicates"):
        if cand.get(list_key):
            cur = existing.setdefault(list_key, [])
            for val in cand[list_key]:
                if val not in cur:
                    cur.append(val)
    if cand.get("graph_paths"):
        cur_paths = existing.setdefault("graph_paths", [])
        seen_pids = {p.get("path_id") for p in cur_paths}
        for gp in cand["graph_paths"]:
            if gp.get("path_id") not in seen_pids:
                cur_paths.append(gp)
                seen_pids.add(gp.get("path_id"))
    return False


def run_agentic_rag(
    question: str,
    embedding_service: EmbeddingService | None = None,
    vector_store: VectorStore | None = None,
    answer_generator: AnswerGenerator | None = None,
    graph_store: GraphStore | None = None,
    reranker: CrossEncoderReranker | None = None,
    lexical_index_dir: str | Path = Config.LEXICAL_INDEX_DIR,
    top_k: int | None = None,
    min_relevance_score: float | None = None,
    rerank: bool | None = None,
    workspace_id: str | None = None,
    collection_id: str | None = None,
    metadata_filters: dict | None = None,
    conversation_messages: list[dict] | None = None,
    answer_style_preference: str = "balanced",
    use_conversation_context: bool = True,
    contextualizer_caller: Any = None,
    use_llm_planner: bool = True,
    llm_planner_caller: Any = None,
    use_llm_assessor: bool = False,
    llm_assessor_caller: Any = None,
    max_retrieval_rounds: int | None = None,
    max_tool_calls: int | None = None,
    max_total_candidates: int | None = None,
    total_timeout_seconds: float | None = None,
) -> dict[str, Any]:
    """Execute bounded Agentic RAG with explicit state transitions, budgets, and safe fallback."""
    t_start = time.perf_counter()
    agent_run_id = f"agent_{uuid.uuid4().hex[:12]}"
    max_rounds = max(1, min(Config.AGENT_MAX_RETRIEVAL_ROUNDS, int(max_retrieval_rounds or Config.AGENT_MAX_RETRIEVAL_ROUNDS)))
    max_tools = max(1, min(Config.AGENT_MAX_TOOL_CALLS, int(max_tool_calls or Config.AGENT_MAX_TOOL_CALLS)))
    max_cands = max(1, min(Config.AGENT_MAX_TOTAL_CANDIDATES, int(max_total_candidates or Config.AGENT_MAX_TOTAL_CANDIDATES)))
    timeout_sec = float(total_timeout_seconds if total_timeout_seconds is not None else Config.AGENT_TOTAL_EXECUTION_TIMEOUT_SECONDS)
    deadline = t_start + max(0.1, timeout_sec)
    final_k = max(1, int(top_k if top_k is not None else Config.RERANK_FINAL_TOP_K))
    use_rerank = Config.RERANKER_ENABLED if rerank is None else bool(rerank)

    trace: list[str] = []
    operations: list[dict[str, Any]] = []
    tool_calls_used = 0
    rounds_executed = 0
    stop_reason = ""
    fallback_used = False

    # State: RECEIVE & CONTEXTUALIZE
    bounded_history = build_bounded_context(conversation_messages)
    ctx_info = contextualize_follow_up(
        question=question,
        recent_messages=bounded_history,
        enabled=use_conversation_context,
        use_llm=use_llm_planner,
        llm_caller=contextualizer_caller,
    )
    orig_q = ctx_info["original_question"] or (question.strip() if isinstance(question, str) else "")
    eff_q = ctx_info["contextualized_query"] or orig_q

    if not orig_q:
        return {
            "success": False,
            "question": "",
            "contextualized_query": "",
            "conversation_context": ctx_info,
            "answer": "",
            "answer_mode": "insufficient_evidence",
            "retrieval_mode": "agentic",
            "retrieval_status_label": "Agentic RAG — Invalid Query",
            "retrieval_scope": {"workspace_id": workspace_id, "collection_id": collection_id, "metadata_filters": metadata_filters or {}},
            "evidence_sufficient": False,
            "retrieved_chunks": [],
            "citations": [],
            "graph_paths": [],
            "graph_diagnostics": None,
            "agent_diagnostics": {
                "agent_run_id": agent_run_id,
                "stop_reason": "empty_question",
                "trace": ["Received empty question; rejected."],
            },
            "warnings": [],
            "error": "Question cannot be empty.",
        }

    trace.append(f"Received question ({'contextualized' if ctx_info.get('contextualized') else 'standalone'}).")

    try:
        # State: PLAN
        plan = create_retrieval_plan(
            original_question=orig_q,
            contextualized_query=eff_q,
            conversation_messages=conversation_messages,
            graph_store=graph_store,
            workspace_id=workspace_id,
            collection_id=collection_id,
            use_llm=use_llm_planner,
            llm_caller=llm_planner_caller,
        )
        strategy = plan["retrieval_strategy"]
        trace.append(f"Planned strategy '{strategy}' ({plan['query_type']}): {plan['brief_rationale']}")

        # Presentation-only reformat without new retrieval
        if strategy == "reuse_previous":
            prior_assistant = next(
                (m for m in reversed(conversation_messages or []) if m.get("role") == "assistant" and str(m.get("content") or "").strip()),
                None,
            )
            if prior_assistant:
                reused_chunks = []
                for c in prior_assistant.get("citations") or []:
                    for p in c.get("passages") or []:
                        reused_chunks.append({
                            "chunk_id": p.get("chunk_id") or f"reused_{c.get('citation_id')}",
                            "file_id": c.get("file_id", ""),
                            "version_id": c.get("version_id", ""),
                            "file_name": c.get("file_name", "Unknown source"),
                            "file_type": c.get("file_type", "unknown"),
                            "page_number": c.get("page_number"),
                            "content": p.get("content", ""),
                            "citation_id": c.get("citation_id"),
                        })
                generator = answer_generator or AnswerGenerator()
                gen_res = generator.generate_answer(
                    question=orig_q,
                    retrieved_chunks=reused_chunks,
                    conversation_history=bounded_history,
                    answer_style_preference=answer_style_preference,
                    graph_paths=prior_assistant.get("graph_paths"),
                )
                stop_reason = "reformat_reused_prior_answer"
                trace.append("Reused prior grounded passages for presentation reformat without new retrieval.")
                gen_res.update({
                    "contextualized_query": eff_q,
                    "conversation_context": ctx_info,
                    "answer_style_preference": answer_style_preference,
                    "retrieval_mode": "agentic",
                    "retrieval_status_label": _STRATEGY_LABELS["reuse_previous"],
                    "retrieval_scope": {"workspace_id": workspace_id, "collection_id": collection_id, "metadata_filters": metadata_filters or {}},
                    "graph_paths": prior_assistant.get("graph_paths") or [],
                    "graph_diagnostics": prior_assistant.get("graph_diagnostics"),
                    "agent_diagnostics": {
                        "agent_run_id": agent_run_id,
                        "query_type": plan["query_type"],
                        "selected_strategy": strategy,
                        "brief_rationale": plan["brief_rationale"],
                        "retrieval_rounds": 0,
                        "tool_calls_used": 0,
                        "operations": [],
                        "stop_reason": stop_reason,
                        "trace": trace,
                        "fallback_used": False,
                        "total_latency_ms": round((time.perf_counter() - t_start) * 1000, 2),
                    },
                })
                return gen_res

        registry = InternalToolRegistry(
            embedding_service=embedding_service,
            vector_store=vector_store,
            graph_store=graph_store,
            reranker=reranker,
            lexical_index_dir=lexical_index_dir,
            workspace_id=workspace_id,
            collection_id=collection_id,
            metadata_filters=metadata_filters,
            min_relevance_score=min_relevance_score,
        )

        evidence_pool: dict[str, dict[str, Any]] = {}
        all_graph_paths: list[dict[str, Any]] = []
        seen_path_ids: set[str] = set()
        executed_sigs: set[tuple[str, str]] = set()
        executed_tools: list[str] = []
        warnings: list[str] = []
        if plan.get("planner_fallback"):
            warnings.append(f"Agent planner fallback used ({plan.get('planner_error')}).")

        # State: RETRIEVE (Round 1)
        primary_tool = _STRATEGY_TO_TOOL.get(strategy, "hybrid_retrieve")
        queries_r1 = (plan.get("retrieval_queries") or [eff_q])[: Config.AGENT_MAX_QUERY_VARIANTS]
        rounds_executed = 1
        round1_new = 0

        for rq in queries_r1:
            if tool_calls_used >= max_tools or time.perf_counter() >= deadline or len(evidence_pool) >= max_cands:
                break
            sig = (primary_tool, rq.strip().lower())
            if sig in executed_sigs:
                continue
            executed_sigs.add(sig)
            tool_calls_used += 1
            executed_tools.append(primary_tool)

            t_op = registry.execute(primary_tool, {"query": rq, "top_k": min(max_cands, Config.RERANK_CANDIDATE_K)})
            new_in_op = 0
            for cand in t_op.get("candidates") or []:
                if len(evidence_pool) >= max_cands:
                    break
                if _merge_candidate(evidence_pool, cand):
                    new_in_op += 1
            round1_new += new_in_op
            for gp in t_op.get("graph_paths") or []:
                pid = str(gp.get("path_id") or "")
                if pid not in seen_path_ids:
                    all_graph_paths.append(gp)
                    seen_path_ids.add(pid)
            operations.append({
                "round": 1,
                "tool": primary_tool,
                "query": rq,
                "success": t_op["success"],
                "candidates_returned": len(t_op.get("candidates") or []),
                "new_candidates": new_in_op,
                "latency_ms": t_op["latency_ms"],
                "error": t_op.get("error"),
            })
            if not t_op["success"] and t_op.get("error"):
                warnings.append(f"{primary_tool} notice: {t_op['error']}")

        trace.append(f"Round 1 ({primary_tool}): {len(evidence_pool)} unique candidate(s) collected.")

        # State: ASSESS
        assessment = assess_evidence_sufficiency(
            original_question=orig_q,
            contextualized_query=eff_q,
            plan=plan,
            candidates=list(evidence_pool.values()),
            graph_paths=all_graph_paths,
            executed_tools=executed_tools,
            round_number=1,
            use_llm=use_llm_assessor,
            llm_caller=llm_assessor_caller,
        )
        trace.append(f"Assessed evidence: {assessment['assessment']} — {assessment['brief_reason']}")

        # State: RETRIEVE_AGAIN (Optional Round 2)
        next_op = assessment.get("recommended_next")
        if assessment["assessment"] == "sufficient":
            stop_reason = "sufficient_evidence"
        elif time.perf_counter() >= deadline:
            stop_reason = "execution_timeout"
        elif rounds_executed >= max_rounds or not Config.AGENT_ENABLE_SECOND_RETRIEVAL:
            stop_reason = "max_retrieval_rounds_reached"
        elif tool_calls_used >= max_tools:
            stop_reason = "max_tool_calls_reached"
        elif len(evidence_pool) >= max_cands:
            stop_reason = "max_candidate_budget_reached"
        elif next_op:
            r2_tool = next_op["tool"]
            r2_query = next_op["query"]
            sig2 = (r2_tool, r2_query.strip().lower())
            if sig2 in executed_sigs:
                stop_reason = "repeated_retrieval_prevented"
            else:
                rounds_executed = 2
                executed_sigs.add(sig2)
                tool_calls_used += 1
                executed_tools.append(r2_tool)
                t_op2 = registry.execute(r2_tool, {"query": r2_query, "top_k": min(max_cands, Config.RERANK_CANDIDATE_K)})
                round2_new = 0
                for cand in t_op2.get("candidates") or []:
                    if len(evidence_pool) >= max_cands:
                        break
                    if _merge_candidate(evidence_pool, cand):
                        round2_new += 1
                for gp in t_op2.get("graph_paths") or []:
                    pid = str(gp.get("path_id") or "")
                    if pid not in seen_path_ids:
                        all_graph_paths.append(gp)
                        seen_path_ids.add(pid)
                operations.append({
                    "round": 2,
                    "tool": r2_tool,
                    "query": r2_query,
                    "success": t_op2["success"],
                    "candidates_returned": len(t_op2.get("candidates") or []),
                    "new_candidates": round2_new,
                    "latency_ms": t_op2["latency_ms"],
                    "error": t_op2.get("error"),
                })
                trace.append(f"Round 2 ({r2_tool}): +{round2_new} new candidate(s) ({next_op.get('reason', '')}).")
                assessment = assess_evidence_sufficiency(
                    original_question=orig_q,
                    contextualized_query=eff_q,
                    plan=plan,
                    candidates=list(evidence_pool.values()),
                    graph_paths=all_graph_paths,
                    executed_tools=executed_tools,
                    round_number=2,
                    use_llm=False,
                )
                stop_reason = "sufficient_evidence" if assessment["assessment"] == "sufficient" else (
                    "no_new_evidence" if round2_new == 0 else "max_retrieval_rounds_reached"
                )
        else:
            stop_reason = "no_useful_alternative_strategy"

        # State: FUSE & RERANK
        merged_list = list(evidence_pool.values())
        reranker_status = "disabled"
        reranker_model_id = None
        final_chunks = merged_list[:final_k]

        if use_rerank and merged_list and tool_calls_used < max_tools and time.perf_counter() < deadline:
            tool_calls_used += 1
            rr_res = registry.execute(
                "rerank_candidates",
                {"query": eff_q, "candidates": merged_list, "top_k": final_k},
            )
            if rr_res["success"]:
                final_chunks = rr_res["candidates"]
                reranker_status = rr_res["diagnostics"].get("reranker_status", "applied")
                reranker_model_id = rr_res["diagnostics"].get("model_id")
            else:
                reranker_status = "fallback"
            operations.append({
                "round": rounds_executed,
                "tool": "rerank_candidates",
                "query": eff_q,
                "success": rr_res["success"],
                "candidates_returned": len(final_chunks),
                "new_candidates": 0,
                "latency_ms": rr_res["latency_ms"],
                "error": rr_res.get("error"),
            })

        # State: ANSWER
        generator = answer_generator or AnswerGenerator()
        ans_res = generator.generate_answer(
            question=orig_q,
            retrieved_chunks=final_chunks,
            warnings=warnings,
            conversation_history=bounded_history,
            answer_style_preference=answer_style_preference,
            graph_paths=all_graph_paths,
        )
        trace.append(f"Stopped ({stop_reason}); generated response ({ans_res.get('answer_mode')}).")

        total_ms = round((time.perf_counter() - t_start) * 1000, 2)
        status_label = (
            "Agentic RAG — Conventional fallback"
            if plan.get("planner_fallback")
            else _STRATEGY_LABELS.get(strategy, "Agentic RAG")
        )
        ans_res.update({
            "contextualized_query": eff_q,
            "conversation_context": ctx_info,
            "answer_style_preference": answer_style_preference,
            "retrieval_mode": "agentic",
            "retrieval_status_label": status_label,
            "retrieval_scope": {"workspace_id": workspace_id, "collection_id": collection_id, "metadata_filters": metadata_filters or {}},
            "reranker_status": reranker_status,
            "reranker_model_id": reranker_model_id,
            "candidate_count": len(merged_list),
            "graph_paths": all_graph_paths,
            "graph_diagnostics": plan.get("graph_coverage"),
            "retrieval_latency_ms": {"total_ms": total_ms},
            "agent_diagnostics": {
                "agent_run_id": agent_run_id,
                "original_question": orig_q,
                "contextualized_query": eff_q,
                "query_type": plan["query_type"],
                "selected_strategy": strategy,
                "brief_rationale": plan["brief_rationale"],
                "retrieval_rounds": rounds_executed,
                "tool_calls_used": tool_calls_used,
                "max_retrieval_rounds": max_rounds,
                "max_tool_calls": max_tools,
                "max_total_candidates": max_cands,
                "unique_candidates": len(merged_list),
                "final_top_k": len(final_chunks),
                "evidence_assessment": assessment["assessment"],
                "stop_reason": stop_reason,
                "operations": operations,
                "trace": trace,
                "fallback_used": bool(plan.get("planner_fallback")),
                "total_latency_ms": total_ms,
            },
        })
        return ans_res

    except Exception as exc:
        # Safe conventional Hybrid RAG fallback
        fallback_used = True
        ret = retrieve_hybrid_chunks(
            question=eff_q,
            mode="hybrid",
            embedding_service=embedding_service,
            vector_store=vector_store,
            lexical_index_dir=lexical_index_dir,
            top_k=final_k,
            min_relevance_score=min_relevance_score,
            rerank=use_rerank,
            reranker=reranker,
            workspace_id=workspace_id,
            collection_id=collection_id,
            metadata_filters=metadata_filters,
        )
        generator = answer_generator or AnswerGenerator()
        fb_ans = generator.generate_answer(
            question=orig_q,
            retrieved_chunks=ret.get("results") or [],
            warnings=(ret.get("warnings") or []) + [f"Agent controller fallback triggered: {exc}"],
            conversation_history=bounded_history,
            answer_style_preference=answer_style_preference,
        )
        total_ms = round((time.perf_counter() - t_start) * 1000, 2)
        fb_ans.update({
            "contextualized_query": eff_q,
            "conversation_context": ctx_info,
            "answer_style_preference": answer_style_preference,
            "retrieval_mode": "hybrid",
            "retrieval_status_label": "Agentic RAG — Conventional fallback",
            "retrieval_scope": ret.get("retrieval_scope"),
            "reranker_status": ret.get("reranker_status", "not_applicable"),
            "reranker_model_id": ret.get("reranker_model_id"),
            "candidate_count": ret.get("candidate_count", 0),
            "graph_paths": [],
            "graph_diagnostics": None,
            "retrieval_latency_ms": ret.get("latency_ms", {"total_ms": total_ms}),
            "agent_diagnostics": {
                "agent_run_id": agent_run_id,
                "selected_strategy": "hybrid",
                "retrieval_rounds": 1,
                "tool_calls_used": tool_calls_used,
                "stop_reason": "controller_error_fallback",
                "trace": trace + [f"Controller error ({exc}); fell back to Hybrid RAG."],
                "fallback_used": fallback_used,
                "total_latency_ms": total_ms,
            },
        })
        return fb_ans
