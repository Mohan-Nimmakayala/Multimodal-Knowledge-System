import hashlib
import json
import time
import uuid
from pathlib import Path
from typing import Any

from config import Config
from src.analytics.analytics_store import AnalyticsStore
from src.analytics.metrics import (
    aggregate_retrieval_metrics,
    compute_latency_stats,
    compute_retrieval_metrics_for_query,
)


def compute_dataset_checksum(dataset_payload: dict[str, Any]) -> str:
    canonical = json.dumps(dataset_payload, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


def run_retrieval_evaluation(
    dataset: dict[str, Any],
    retriever_fn: Any,
    retrieval_mode: str,
    embedding_model_id: str = Config.EMBEDDING_MODEL,
    reranker_model_id: str | None = Config.RERANKER_MODEL_ID,
    corpus_fingerprint: str = "",
    analytics_store: AnalyticsStore | None = None,
    k: int = 5,
) -> dict[str, Any]:
    """Execute a reproducible retrieval benchmark and persist historical run metadata."""
    t_start = time.perf_counter()
    dataset_id = str(dataset.get("dataset_id") or "custom_eval")
    dataset_version = str(dataset.get("dataset_version") or "1.0")
    checksum = compute_dataset_checksum(dataset)
    queries = list(dataset.get("queries") or [])

    per_query_metrics: list[dict[str, float]] = []
    latencies_ms: list[float] = []
    failed_cases: list[dict[str, str]] = []

    for q in queries:
        qid = str(q.get("query_id") or q.get("id") or "")
        q_text = str(q.get("query") or q.get("question") or "")
        rel_ids = set(str(cid) for cid in (q.get("relevant_chunk_ids") or q.get("relevant_chunks") or []))
        t0 = time.perf_counter()
        try:
            got_ids = list(retriever_fn(q) or [])
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
            per_query_metrics.append(compute_retrieval_metrics_for_query(got_ids, rel_ids, k=k))
        except Exception as exc:
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
            failed_cases.append({"query_id": qid, "query": q_text, "error": str(exc)})
            per_query_metrics.append(compute_retrieval_metrics_for_query([], rel_ids, k=k))

    agg = aggregate_retrieval_metrics(per_query_metrics)
    agg["latency"] = compute_latency_stats(latencies_ms)
    total_ms = round((time.perf_counter() - t_start) * 1000.0, 2)

    run_record = {
        "eval_run_id": f"eval_{uuid.uuid4().hex[:12]}",
        "dataset_id": dataset_id,
        "dataset_version": dataset_version,
        "dataset_checksum": checksum,
        "category": str(dataset.get("category") or "retrieval"),
        "corpus_fingerprint": corpus_fingerprint,
        "retrieval_mode": retrieval_mode,
        "embedding_model_id": embedding_model_id,
        "reranker_model_id": reranker_model_id,
        "graph_schema_version": "kg_v1",
        "agent_config": {
            "max_rounds": Config.AGENT_MAX_RETRIEVAL_ROUNDS,
            "max_tools": Config.AGENT_MAX_TOOL_CALLS,
        },
        "query_count": len(queries),
        "failed_cases_count": len(failed_cases),
        "metrics": agg,
        "duration_ms": total_ms,
    }
    astore = analytics_store or AnalyticsStore()
    astore.save_evaluation_run(run_record)
    run_record["failed_cases"] = failed_cases
    return run_record


def compare_evaluation_runs(run_a: dict[str, Any], run_b: dict[str, Any]) -> dict[str, Any]:
    """Compare two historical evaluation runs and warn if datasets or corpus snapshots differ."""
    compatible = (
        run_a.get("dataset_id") == run_b.get("dataset_id")
        and run_a.get("dataset_checksum") == run_b.get("dataset_checksum")
        and (run_a.get("corpus_fingerprint") or "") == (run_b.get("corpus_fingerprint") or "")
    )
    warning = None
    if not compatible:
        warning = (
            "Runs are not directly comparable: dataset_id, dataset_checksum, "
            "or corpus_fingerprint differs."
        )
    ma = run_a.get("metrics") or {}
    mb = run_b.get("metrics") or {}
    deltas = {}
    for metric_key in ("Hit@5", "Precision@5", "Recall@5", "MRR@5", "nDCG@5"):
        if metric_key in ma and metric_key in mb:
            deltas[metric_key] = round(float(mb[metric_key]) - float(ma[metric_key]), 4)
    return {
        "compatible": compatible,
        "warning": warning,
        "run_a_id": run_a.get("eval_run_id"),
        "run_b_id": run_b.get("eval_run_id"),
        "deltas": deltas,
    }
