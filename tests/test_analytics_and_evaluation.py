import sqlite3
from datetime import datetime, timedelta, timezone

from config import Config
from src.analytics.analytics_store import AnalyticsStore
from src.analytics.evaluation_service import compare_evaluation_runs, run_retrieval_evaluation
from src.analytics.metrics import (
    aggregate_retrieval_metrics,
    compute_latency_stats,
    compute_retrieval_metrics_for_query,
)
from src.analytics.telemetry_service import record_qa_telemetry


def test_metrics_and_latency_calculations():
    m1 = compute_retrieval_metrics_for_query(["c2", "c1", "c3"], {"c1"}, k=5)
    assert m1["hit_at_k"] == 1.0
    assert m1["precision_at_k"] == 0.2
    assert m1["recall_at_k"] == 1.0
    assert m1["mrr_at_k"] == 0.5
    agg = aggregate_retrieval_metrics([m1])
    assert agg["Hit@5"] == 1.0

    lat = compute_latency_stats([10.0, 20.0, 30.0, 40.0, 100.0])
    assert lat["count"] == 5
    assert lat["avg_ms"] == 40.0
    assert lat["median_ms"] == 30.0
    assert lat["max_ms"] == 100.0
    assert compute_latency_stats([])["count"] == 0


def test_analytics_store_privacy_retention_and_fallback(tmp_path, monkeypatch):
    db_path = tmp_path / "analytics.db"
    store = AnalyticsStore(db_path=db_path)

    secret_question = "CONFIDENTIAL SALARY QUERY 99999"
    res = record_qa_telemetry(
        {
            "success": True,
            "retrieval_mode": "agentic",
            "answer_mode": "llm_generated",
            "citations": [{"citation_id": "C1"}],
            "candidate_count": 3,
            "retrieval_latency_ms": {"total_ms": 25.0, "rerank_ms": 10.0},
            "generation_time_seconds": 1.2,
            "agent_diagnostics": {
                "agent_run_id": "agent_abc",
                "query_type": "relationship",
                "retrieval_rounds": 1,
                "tool_calls_used": 2,
                "stop_reason": "sufficient_evidence",
                "total_latency_ms": 1235.0,
            },
        },
        question=secret_question,
        workspace_id="ws_1",
        collection_id="col_1",
        language="en",
        store=store,
    )
    assert res["recorded"] is True

    # Ensure raw question text is NOT stored in analytics.db
    conn = sqlite3.connect(str(db_path))
    raw_dump = str(conn.execute("SELECT * FROM telemetry_events").fetchall())
    conn.close()
    assert secret_question not in raw_dump

    summary = store.get_operational_summary(workspace_id="ws_1")
    assert summary["total_runs"] == 1
    assert summary["agentic"]["runs"] == 1
    assert summary["agentic"]["sufficient_stops"] == 1

    # Retention pruning
    old_ts = (datetime.now(timezone.utc) - timedelta(days=120)).isoformat()
    store.record_event({"event_id": "evt_old", "run_id": "r_old", "event_type": "qa_run", "created_at": old_ts})
    deleted = store.prune_old_events(retention_days=90)
    assert deleted == 1

    # Disabled telemetry does not record
    monkeypatch.setattr(Config, "ANALYTICS_ENABLED", False)
    res_off = record_qa_telemetry({"success": True}, question="test", store=store)
    assert res_off["recorded"] is False

    # Broken store does not raise
    monkeypatch.setattr(Config, "ANALYTICS_ENABLED", True)
    res_err = record_qa_telemetry({"success": True}, question="test", store=object())
    assert res_err["recorded"] is False


def test_evaluation_run_preservation_and_compatibility(tmp_path):
    store = AnalyticsStore(db_path=tmp_path / "eval_analytics.db")
    ds = {
        "dataset_id": "ds_test",
        "dataset_version": "1.0",
        "queries": [
            {"query_id": "q1", "query": "ArrayList", "relevant_chunk_ids": ["c1"]},
            {"query_id": "q2", "query": "HashMap", "relevant_chunk_ids": ["c2"]},
        ],
    }
    r1 = run_retrieval_evaluation(ds, lambda q: ["c1"] if q["query_id"] == "q1" else ["c9"], "dense", corpus_fingerprint="fp1", analytics_store=store)
    r2 = run_retrieval_evaluation(ds, lambda q: ["c1"] if q["query_id"] == "q1" else ["c2"], "hybrid", corpus_fingerprint="fp1", analytics_store=store)
    r3 = run_retrieval_evaluation(ds, lambda q: ["c1"], "hybrid", corpus_fingerprint="fp_different", analytics_store=store)

    runs = store.list_evaluation_runs(dataset_id="ds_test")
    assert len(runs) == 3

    cmp_ok = compare_evaluation_runs(r1, r2)
    assert cmp_ok["compatible"] is True
    assert cmp_ok["deltas"]["Hit@5"] == 0.5

    cmp_bad = compare_evaluation_runs(r1, r3)
    assert cmp_bad["compatible"] is False
    assert cmp_bad["warning"]
