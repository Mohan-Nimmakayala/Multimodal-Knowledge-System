import hashlib
import uuid
from typing import Any

from config import Config
from src.analytics.analytics_store import AnalyticsStore


def _hash_query(question: str) -> str:
    return hashlib.sha256((question or "").strip().encode("utf-8")).hexdigest()[:16]


def record_qa_telemetry(
    qa_result: dict[str, Any],
    question: str = "",
    conversation_id: str | None = None,
    workspace_id: str | None = None,
    collection_id: str | None = None,
    language: str | None = None,
    store: AnalyticsStore | None = None,
) -> dict[str, Any]:
    """Safely persist privacy-conscious Q&A telemetry; never raises or blocks RAG."""
    if not Config.ANALYTICS_ENABLED:
        return {"recorded": False, "reason": "analytics_disabled"}

    try:
        astore = store or AnalyticsStore()
        lat = qa_result.get("retrieval_latency_ms") or {}
        ad = qa_result.get("agent_diagnostics") or {}
        mode = str(qa_result.get("answer_mode") or "")
        gen_s = qa_result.get("generation_time_seconds")
        gen_ms = round(float(gen_s) * 1000.0, 2) if gen_s is not None else None
        ret_ms = lat.get("total_ms")
        total_ms = round(
            float(ad.get("total_latency_ms"))
            if ad.get("total_latency_ms") is not None
            else (float(ret_ms or 0.0) + float(gen_ms or 0.0)),
            2,
        )
        fallback_used = bool(
            ad.get("fallback_used")
            or mode == "retrieval_fallback"
            or qa_result.get("reranker_status") == "fallback"
        )
        fallback_reason = (
            "agent_fallback"
            if ad.get("fallback_used")
            else ("retrieval_fallback" if mode == "retrieval_fallback" else None)
        )
        event = {
            "event_id": f"evt_{uuid.uuid4().hex[:12]}",
            "run_id": ad.get("agent_run_id") or f"run_{uuid.uuid4().hex[:12]}",
            "conversation_id": conversation_id,
            "workspace_id": workspace_id,
            "collection_id": collection_id,
            "event_type": "qa_run",
            "query_type": ad.get("query_type") or (qa_result.get("query_refinement") or {}).get("query_type"),
            "query_hash": _hash_query(question),
            "retrieval_mode": qa_result.get("retrieval_mode"),
            "language": language or qa_result.get("query_language") or "unknown",
            "model_id": qa_result.get("model") or Config.GEMINI_MODEL or "gemini-3.6-flash",
            "duration_ms": total_ms,
            "retrieval_ms": ret_ms,
            "rerank_ms": lat.get("rerank_ms"),
            "generation_ms": gen_ms,
            "candidate_count": qa_result.get("candidate_count", 0),
            "citation_count": len(qa_result.get("citations") or []),
            "retrieval_rounds": ad.get("retrieval_rounds", 1),
            "tool_calls_used": ad.get("tool_calls_used", 0),
            "stop_reason": ad.get("stop_reason"),
            "answer_mode": mode,
            "abstained": mode == "insufficient_evidence",
            "fallback_used": fallback_used,
            "fallback_reason": fallback_reason,
            "success_status": bool(qa_result.get("success")),
            "error_category": "qa_error" if not qa_result.get("success") else None,
        }
        astore.record_event(event)
        return {"recorded": True, "event_id": event["event_id"]}
    except Exception as exc:
        return {"recorded": False, "error": str(exc)}
