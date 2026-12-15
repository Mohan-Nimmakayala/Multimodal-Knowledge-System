import json
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from config import Config

ANALYTICS_SCHEMA_VERSION = 1


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class AnalyticsStore:
    """Embedded SQLite store for privacy-conscious telemetry and reproducible evaluation runs."""

    def __init__(self, db_path: str | Path | None = None) -> None:
        self.db_path = Path(db_path) if db_path is not None else Config.ANALYTICS_DB_PATH
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode = WAL;")
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS analytics_schema_migrations (
                    schema_version INTEGER PRIMARY KEY,
                    applied_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS telemetry_events (
                    event_id TEXT PRIMARY KEY,
                    run_id TEXT NOT NULL,
                    conversation_id TEXT,
                    workspace_id TEXT,
                    collection_id TEXT,
                    event_type TEXT NOT NULL,
                    query_type TEXT,
                    query_hash TEXT,
                    retrieval_mode TEXT,
                    language TEXT,
                    model_id TEXT,
                    duration_ms REAL,
                    retrieval_ms REAL,
                    rerank_ms REAL,
                    generation_ms REAL,
                    candidate_count INTEGER DEFAULT 0,
                    citation_count INTEGER DEFAULT 0,
                    retrieval_rounds INTEGER DEFAULT 0,
                    tool_calls_used INTEGER DEFAULT 0,
                    stop_reason TEXT,
                    answer_mode TEXT,
                    abstained INTEGER DEFAULT 0,
                    fallback_used INTEGER DEFAULT 0,
                    fallback_reason TEXT,
                    success_status INTEGER DEFAULT 1,
                    error_category TEXT,
                    created_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_tel_created_at ON telemetry_events(created_at);
                CREATE INDEX IF NOT EXISTS idx_tel_ws_col ON telemetry_events(workspace_id, collection_id);
                CREATE INDEX IF NOT EXISTS idx_tel_mode_lang ON telemetry_events(retrieval_mode, language);

                CREATE TABLE IF NOT EXISTS evaluation_runs (
                    eval_run_id TEXT PRIMARY KEY,
                    dataset_id TEXT NOT NULL,
                    dataset_version TEXT NOT NULL,
                    dataset_checksum TEXT NOT NULL,
                    category TEXT NOT NULL,
                    corpus_fingerprint TEXT,
                    retrieval_mode TEXT NOT NULL,
                    embedding_model_id TEXT,
                    reranker_model_id TEXT,
                    graph_schema_version TEXT,
                    agent_config_json TEXT,
                    query_count INTEGER DEFAULT 0,
                    failed_cases_count INTEGER DEFAULT 0,
                    metrics_json TEXT NOT NULL,
                    duration_ms REAL DEFAULT 0.0,
                    created_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_eval_dataset ON evaluation_runs(dataset_id, created_at);
                """
            )
            cur = conn.execute(
                "SELECT schema_version FROM analytics_schema_migrations WHERE schema_version = ?",
                (ANALYTICS_SCHEMA_VERSION,),
            ).fetchone()
            if cur is None:
                conn.execute(
                    "INSERT INTO analytics_schema_migrations (schema_version, applied_at) VALUES (?, ?)",
                    (ANALYTICS_SCHEMA_VERSION, _now_iso()),
                )

    def record_event(self, event: dict[str, Any]) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO telemetry_events (
                    event_id, run_id, conversation_id, workspace_id, collection_id,
                    event_type, query_type, query_hash, retrieval_mode, language,
                    model_id, duration_ms, retrieval_ms, rerank_ms, generation_ms,
                    candidate_count, citation_count, retrieval_rounds, tool_calls_used,
                    stop_reason, answer_mode, abstained, fallback_used, fallback_reason,
                    success_status, error_category, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    str(event["event_id"]),
                    str(event["run_id"]),
                    event.get("conversation_id"),
                    event.get("workspace_id"),
                    event.get("collection_id"),
                    str(event.get("event_type") or "qa_run"),
                    event.get("query_type"),
                    event.get("query_hash"),
                    event.get("retrieval_mode"),
                    event.get("language"),
                    event.get("model_id"),
                    event.get("duration_ms"),
                    event.get("retrieval_ms"),
                    event.get("rerank_ms"),
                    event.get("generation_ms"),
                    int(event.get("candidate_count") or 0),
                    int(event.get("citation_count") or 0),
                    int(event.get("retrieval_rounds") or 0),
                    int(event.get("tool_calls_used") or 0),
                    event.get("stop_reason"),
                    event.get("answer_mode"),
                    1 if event.get("abstained") else 0,
                    1 if event.get("fallback_used") else 0,
                    event.get("fallback_reason"),
                    1 if event.get("success_status", True) else 0,
                    event.get("error_category"),
                    str(event.get("created_at") or _now_iso()),
                ),
            )

    def prune_old_events(self, retention_days: int | None = None) -> int:
        days = max(1, int(retention_days if retention_days is not None else Config.ANALYTICS_RETENTION_DAYS))
        cutoff = (datetime.now(timezone.utc) - timedelta(days=days)).isoformat()
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM telemetry_events WHERE created_at < ?", (cutoff,))
            return int(cur.rowcount or 0)

    def get_operational_summary(
        self,
        workspace_id: str | None = None,
        collection_id: str | None = None,
        retrieval_mode: str | None = None,
        language: str | None = None,
        days: int | None = None,
    ) -> dict[str, Any]:
        """Compute bounded aggregate operational metrics directly in SQLite."""
        clauses = ["event_type = 'qa_run'"]
        params: list[Any] = []
        if workspace_id:
            clauses.append("workspace_id = ?")
            params.append(workspace_id)
        if collection_id:
            clauses.append("collection_id = ?")
            params.append(collection_id)
        if retrieval_mode:
            clauses.append("retrieval_mode = ?")
            params.append(retrieval_mode)
        if language:
            clauses.append("language = ?")
            params.append(language)
        if days is not None and days > 0:
            cutoff = (datetime.now(timezone.utc) - timedelta(days=int(days))).isoformat()
            clauses.append("created_at >= ?")
            params.append(cutoff)

        where_sql = " AND ".join(clauses)
        with self._connect() as conn:
            row = conn.execute(
                f"""
                SELECT
                    COUNT(*) AS total_runs,
                    SUM(CASE WHEN success_status = 1 AND abstained = 0 THEN 1 ELSE 0 END) AS answered_runs,
                    SUM(CASE WHEN abstained = 1 THEN 1 ELSE 0 END) AS abstained_runs,
                    SUM(CASE WHEN success_status = 0 THEN 1 ELSE 0 END) AS failed_runs,
                    SUM(CASE WHEN fallback_used = 1 THEN 1 ELSE 0 END) AS fallback_runs,
                    AVG(duration_ms) AS avg_duration_ms,
                    AVG(retrieval_ms) AS avg_retrieval_ms,
                    AVG(rerank_ms) AS avg_rerank_ms,
                    AVG(generation_ms) AS avg_generation_ms
                FROM telemetry_events
                WHERE {where_sql}
                """,
                params,
            ).fetchone()

            agent_row = conn.execute(
                f"""
                SELECT
                    COUNT(*) AS agent_runs,
                    AVG(retrieval_rounds) AS avg_rounds,
                    AVG(tool_calls_used) AS avg_tools,
                    SUM(CASE WHEN retrieval_rounds = 1 THEN 1 ELSE 0 END) AS one_round,
                    SUM(CASE WHEN retrieval_rounds = 2 THEN 1 ELSE 0 END) AS two_round,
                    SUM(CASE WHEN stop_reason = 'sufficient_evidence' THEN 1 ELSE 0 END) AS sufficient_stops,
                    SUM(CASE WHEN stop_reason IN ('max_retrieval_rounds_reached','max_tool_calls_reached','max_candidate_budget_reached','execution_timeout') THEN 1 ELSE 0 END) AS budget_stops,
                    AVG(duration_ms) AS avg_agent_ms
                FROM telemetry_events
                WHERE {where_sql} AND retrieval_mode = 'agentic'
                """,
                params,
            ).fetchone()

        return {
            "total_runs": int(row["total_runs"] or 0),
            "answered_runs": int(row["answered_runs"] or 0),
            "abstained_runs": int(row["abstained_runs"] or 0),
            "failed_runs": int(row["failed_runs"] or 0),
            "fallback_runs": int(row["fallback_runs"] or 0),
            "avg_duration_ms": round(float(row["avg_duration_ms"] or 0.0), 2),
            "avg_retrieval_ms": round(float(row["avg_retrieval_ms"] or 0.0), 2),
            "avg_rerank_ms": round(float(row["avg_rerank_ms"] or 0.0), 2),
            "avg_generation_ms": round(float(row["avg_generation_ms"] or 0.0), 2),
            "agentic": {
                "runs": int(agent_row["agent_runs"] or 0),
                "avg_rounds": round(float(agent_row["avg_rounds"] or 0.0), 3),
                "avg_tools": round(float(agent_row["avg_tools"] or 0.0), 3),
                "one_round": int(agent_row["one_round"] or 0),
                "two_round": int(agent_row["two_round"] or 0),
                "sufficient_stops": int(agent_row["sufficient_stops"] or 0),
                "budget_stops": int(agent_row["budget_stops"] or 0),
                "avg_ms": round(float(agent_row["avg_agent_ms"] or 0.0), 2),
            },
        }

    def save_evaluation_run(self, run: dict[str, Any]) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO evaluation_runs (
                    eval_run_id, dataset_id, dataset_version, dataset_checksum, category,
                    corpus_fingerprint, retrieval_mode, embedding_model_id, reranker_model_id,
                    graph_schema_version, agent_config_json, query_count, failed_cases_count,
                    metrics_json, duration_ms, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    str(run["eval_run_id"]),
                    str(run["dataset_id"]),
                    str(run.get("dataset_version") or "1.0"),
                    str(run.get("dataset_checksum") or ""),
                    str(run.get("category") or "retrieval"),
                    run.get("corpus_fingerprint"),
                    str(run.get("retrieval_mode") or "hybrid"),
                    run.get("embedding_model_id"),
                    run.get("reranker_model_id"),
                    run.get("graph_schema_version"),
                    json.dumps(run.get("agent_config") or {}),
                    int(run.get("query_count") or 0),
                    int(run.get("failed_cases_count") or 0),
                    json.dumps(run.get("metrics") or {}),
                    float(run.get("duration_ms") or 0.0),
                    str(run.get("created_at") or _now_iso()),
                ),
            )

    def list_evaluation_runs(
        self,
        dataset_id: str | None = None,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        clauses = []
        params: list[Any] = []
        if dataset_id:
            clauses.append("dataset_id = ?")
            params.append(dataset_id)
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(max(1, int(limit)))
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT * FROM evaluation_runs {where_sql} ORDER BY created_at DESC LIMIT ?",
                params,
            ).fetchall()
        results: list[dict[str, Any]] = []
        for r in rows:
            item = dict(r)
            item["metrics"] = json.loads(item.pop("metrics_json", "{}") or "{}")
            item["agent_config"] = json.loads(item.pop("agent_config_json", "{}") or "{}")
            results.append(item)
        return results
