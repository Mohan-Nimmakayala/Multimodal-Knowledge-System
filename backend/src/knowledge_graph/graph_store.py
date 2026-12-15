import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from config import Config
from src.knowledge_graph.entity_resolver import (
    build_entity_identity_key,
    build_fact_dedup_key,
    normalize_entity_name,
    normalize_predicate,
)

GRAPH_SCHEMA_VERSION = 1


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class GraphStore:
    """Local embedded SQLite knowledge graph store with provenance, scope, and version tracking."""

    def __init__(self, db_path: str | Path = Config.GRAPH_DB_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS graph_schema_migrations (
                    schema_version INTEGER PRIMARY KEY,
                    applied_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS graph_entities (
                    entity_id TEXT PRIMARY KEY,
                    canonical_name TEXT NOT NULL,
                    normalized_name TEXT NOT NULL,
                    entity_type TEXT NOT NULL,
                    normalized_type TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    UNIQUE (normalized_name, normalized_type)
                );

                CREATE TABLE IF NOT EXISTS graph_entity_aliases (
                    alias_id TEXT PRIMARY KEY,
                    entity_id TEXT NOT NULL REFERENCES graph_entities(entity_id) ON DELETE CASCADE,
                    alias_text TEXT NOT NULL,
                    normalized_alias TEXT NOT NULL,
                    UNIQUE (entity_id, normalized_alias)
                );

                CREATE TABLE IF NOT EXISTS graph_facts (
                    fact_id TEXT PRIMARY KEY,
                    dedup_key TEXT NOT NULL UNIQUE,
                    subject_entity_id TEXT NOT NULL REFERENCES graph_entities(entity_id) ON DELETE CASCADE,
                    predicate TEXT NOT NULL,
                    predicate_display TEXT NOT NULL,
                    object_kind TEXT NOT NULL CHECK (object_kind IN ('entity', 'literal')),
                    object_entity_id TEXT REFERENCES graph_entities(entity_id) ON DELETE CASCADE,
                    object_literal TEXT,
                    created_at TEXT NOT NULL,
                    CHECK (
                        (object_kind = 'entity' AND object_entity_id IS NOT NULL AND object_literal IS NULL)
                        OR
                        (object_kind = 'literal' AND object_entity_id IS NULL AND object_literal IS NOT NULL)
                    )
                );

                CREATE TABLE IF NOT EXISTS graph_fact_evidence (
                    evidence_id TEXT PRIMARY KEY,
                    fact_id TEXT NOT NULL REFERENCES graph_facts(fact_id) ON DELETE CASCADE,
                    source_chunk_id TEXT NOT NULL,
                    file_id TEXT NOT NULL DEFAULT '',
                    version_id TEXT NOT NULL DEFAULT '',
                    file_name TEXT NOT NULL,
                    workspace_id TEXT NOT NULL,
                    collection_id TEXT NOT NULL,
                    page_number INTEGER,
                    section_path TEXT NOT NULL DEFAULT '',
                    citation_location TEXT NOT NULL DEFAULT '',
                    evidence_excerpt TEXT NOT NULL,
                    source_content_hash TEXT NOT NULL,
                    extraction_model TEXT NOT NULL,
                    extraction_schema_version TEXT NOT NULL,
                    is_current_version INTEGER NOT NULL DEFAULT 1,
                    validation_status TEXT NOT NULL,
                    extracted_at TEXT NOT NULL,
                    UNIQUE (fact_id, source_chunk_id, source_content_hash)
                );

                CREATE TABLE IF NOT EXISTS graph_entity_mentions (
                    mention_id TEXT PRIMARY KEY,
                    entity_id TEXT NOT NULL REFERENCES graph_entities(entity_id) ON DELETE CASCADE,
                    source_chunk_id TEXT NOT NULL,
                    file_id TEXT NOT NULL DEFAULT '',
                    version_id TEXT NOT NULL DEFAULT '',
                    workspace_id TEXT NOT NULL,
                    collection_id TEXT NOT NULL,
                    mention_excerpt TEXT NOT NULL,
                    source_location TEXT NOT NULL DEFAULT '',
                    is_current_version INTEGER NOT NULL DEFAULT 1,
                    extracted_at TEXT NOT NULL,
                    UNIQUE (entity_id, source_chunk_id)
                );

                CREATE TABLE IF NOT EXISTS graph_extraction_runs (
                    run_id TEXT PRIMARY KEY,
                    source_chunk_id TEXT NOT NULL UNIQUE,
                    file_id TEXT NOT NULL DEFAULT '',
                    version_id TEXT NOT NULL DEFAULT '',
                    source_content_hash TEXT NOT NULL,
                    extraction_fingerprint TEXT NOT NULL,
                    workspace_id TEXT NOT NULL,
                    collection_id TEXT NOT NULL,
                    model_id TEXT NOT NULL,
                    schema_version TEXT NOT NULL,
                    status TEXT NOT NULL,
                    entities_extracted INTEGER NOT NULL DEFAULT 0,
                    relationships_extracted INTEGER NOT NULL DEFAULT 0,
                    validated_relationships INTEGER NOT NULL DEFAULT 0,
                    rejected_relationships INTEGER NOT NULL DEFAULT 0,
                    error_message TEXT NOT NULL DEFAULT '',
                    started_at TEXT NOT NULL,
                    completed_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_evidence_scope ON graph_fact_evidence(workspace_id, collection_id, is_current_version);
                CREATE INDEX IF NOT EXISTS idx_evidence_file ON graph_fact_evidence(file_id, version_id);
                CREATE INDEX IF NOT EXISTS idx_mentions_scope ON graph_entity_mentions(workspace_id, collection_id, is_current_version);
                CREATE INDEX IF NOT EXISTS idx_mentions_file ON graph_entity_mentions(file_id, version_id);
                CREATE INDEX IF NOT EXISTS idx_runs_status ON graph_extraction_runs(status, workspace_id, collection_id);
                """
            )
            cur = conn.execute(
                "SELECT 1 FROM graph_schema_migrations WHERE schema_version = ?",
                (GRAPH_SCHEMA_VERSION,),
            )
            if cur.fetchone() is None:
                conn.execute(
                    "INSERT INTO graph_schema_migrations (schema_version, applied_at) VALUES (?, ?)",
                    (GRAPH_SCHEMA_VERSION, _now_iso()),
                )

    def integrity_check(self) -> bool:
        """Run SQLite PRAGMA integrity_check and foreign_key_check."""
        with self._connect() as conn:
            res = conn.execute("PRAGMA integrity_check;").fetchone()
            fk_res = conn.execute("PRAGMA foreign_key_check;").fetchall()
            return bool(res and res[0] == "ok" and len(fk_res) == 0)

    def _upsert_entity(
        self,
        conn: sqlite3.Connection,
        canonical_name: str,
        entity_type: str,
        now: str,
    ) -> str:
        norm_name, norm_type = build_entity_identity_key(canonical_name, entity_type)
        row = conn.execute(
            "SELECT entity_id FROM graph_entities WHERE normalized_name = ? AND normalized_type = ?",
            (norm_name, norm_type),
        ).fetchone()
        if row:
            conn.execute(
                "UPDATE graph_entities SET updated_at = ? WHERE entity_id = ?",
                (now, row["entity_id"]),
            )
            return str(row["entity_id"])

        entity_id = f"ent_{uuid.uuid4().hex[:12]}"
        conn.execute(
            """
            INSERT INTO graph_entities (
                entity_id, canonical_name, normalized_name, entity_type, normalized_type, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (entity_id, canonical_name.strip(), norm_name, entity_type.strip() or "Other", norm_type, now, now),
        )
        return entity_id

    def add_entity_alias(self, entity_id: str, alias_text: str) -> bool:
        """Attach a verified alias to an existing entity."""
        norm_alias = normalize_entity_name(alias_text)
        if not entity_id or not norm_alias:
            return False
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR IGNORE INTO graph_entity_aliases (alias_id, entity_id, alias_text, normalized_alias)
                VALUES (?, ?, ?, ?)
                """,
                (f"al_{uuid.uuid4().hex[:12]}", entity_id, alias_text.strip(), norm_alias),
            )
        return True

    def persist_chunk_extraction(
        self,
        chunk: dict[str, Any],
        extraction: dict[str, Any],
        content_hash: str,
        fingerprint: str,
        model_id: str,
        schema_version: str,
    ) -> dict[str, Any]:
        """Atomically persist one chunk's validated entities, facts, evidence, and run record."""
        now = _now_iso()
        chunk_id = str(chunk["chunk_id"])
        file_id = str(chunk.get("file_id") or "")
        version_id = str(chunk.get("version_id") or "")
        file_name = str(chunk.get("file_name") or "Unknown source")
        ws_id = str(chunk.get("workspace_id") or "ws_default")
        col_id = str(chunk.get("collection_id") or "col_default")
        page_no = chunk.get("page_number")
        sec_path = str(chunk.get("section_path") or "")
        cit_loc = str(chunk.get("citation_location") or "")
        is_current = 0 if chunk.get("is_current_version") is False else 1

        entities = extraction.get("entities") or []
        relationships = extraction.get("relationships") or []
        rejected_count = int(extraction.get("rejected_count") or 0)
        raw_rel_count = int(extraction.get("raw_relationships_count") or len(relationships) + rejected_count)

        with self._connect() as conn:
            # Remove prior evidence/mentions for this exact chunk_id before inserting updated extraction
            conn.execute("DELETE FROM graph_fact_evidence WHERE source_chunk_id = ?", (chunk_id,))
            conn.execute("DELETE FROM graph_entity_mentions WHERE source_chunk_id = ?", (chunk_id,))

            entity_lookup: dict[str, str] = {}
            for ent in entities:
                ename = str(ent["name"]).strip()
                etype = str(ent.get("entity_type") or "Other").strip()
                eid = self._upsert_entity(conn, ename, etype, now)
                entity_lookup[normalize_entity_name(ename)] = eid
                mention_txt = str(ent.get("mention") or ename).strip()
                conn.execute(
                    """
                    INSERT OR REPLACE INTO graph_entity_mentions (
                        mention_id, entity_id, source_chunk_id, file_id, version_id,
                        workspace_id, collection_id, mention_excerpt, source_location,
                        is_current_version, extracted_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        f"men_{uuid.uuid4().hex[:12]}",
                        eid,
                        chunk_id,
                        file_id,
                        version_id,
                        ws_id,
                        col_id,
                        mention_txt,
                        cit_loc or (f"Page {page_no}" if page_no is not None else ""),
                        is_current,
                        now,
                    ),
                )

            persisted_rels = 0
            for rel in relationships:
                subj_norm = normalize_entity_name(rel["subject"])
                subj_id = entity_lookup.get(subj_norm)
                if not subj_id:
                    continue

                pred_code, pred_disp = normalize_predicate(rel["predicate"])
                obj_kind = "literal" if rel.get("object_kind") == "literal" else "entity"
                obj_id = None
                obj_lit = None

                if obj_kind == "entity":
                    obj_norm = normalize_entity_name(rel["object"])
                    obj_id = entity_lookup.get(obj_norm)
                    if not obj_id:
                        continue
                else:
                    obj_lit = str(rel["object"]).strip()
                    if not obj_lit:
                        continue

                dedup_key = build_fact_dedup_key(subj_id, pred_code, obj_kind, obj_id, obj_lit)
                fact_row = conn.execute(
                    "SELECT fact_id FROM graph_facts WHERE dedup_key = ?",
                    (dedup_key,),
                ).fetchone()
                if fact_row:
                    fact_id = str(fact_row["fact_id"])
                else:
                    fact_id = f"fact_{uuid.uuid4().hex[:12]}"
                    conn.execute(
                        """
                        INSERT INTO graph_facts (
                            fact_id, dedup_key, subject_entity_id, predicate, predicate_display,
                            object_kind, object_entity_id, object_literal, created_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (fact_id, dedup_key, subj_id, pred_code, pred_disp, obj_kind, obj_id, obj_lit, now),
                    )

                conn.execute(
                    """
                    INSERT OR REPLACE INTO graph_fact_evidence (
                        evidence_id, fact_id, source_chunk_id, file_id, version_id, file_name,
                        workspace_id, collection_id, page_number, section_path, citation_location,
                        evidence_excerpt, source_content_hash, extraction_model,
                        extraction_schema_version, is_current_version, validation_status, extracted_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        f"ev_{uuid.uuid4().hex[:12]}",
                        fact_id,
                        chunk_id,
                        file_id,
                        version_id,
                        file_name,
                        ws_id,
                        col_id,
                        int(page_no) if page_no is not None else None,
                        sec_path,
                        cit_loc,
                        str(rel["evidence"]).strip(),
                        content_hash,
                        model_id,
                        schema_version,
                        is_current,
                        "evidence_validated",
                        now,
                    ),
                )
                persisted_rels += 1

            conn.execute(
                """
                INSERT OR REPLACE INTO graph_extraction_runs (
                    run_id, source_chunk_id, file_id, version_id, source_content_hash,
                    extraction_fingerprint, workspace_id, collection_id, model_id, schema_version,
                    status, entities_extracted, relationships_extracted,
                    validated_relationships, rejected_relationships, error_message, started_at, completed_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    f"run_{uuid.uuid4().hex[:12]}",
                    chunk_id,
                    file_id,
                    version_id,
                    content_hash,
                    fingerprint,
                    ws_id,
                    col_id,
                    model_id,
                    schema_version,
                    "completed",
                    len(entities),
                    raw_rel_count,
                    persisted_rels,
                    rejected_count,
                    "",
                    now,
                    now,
                ),
            )
            self._cleanup_orphans(conn)

        return {
            "entities_persisted": len(entities),
            "relationships_persisted": persisted_rels,
            "rejected_relationships": rejected_count,
        }

    def record_failed_run(
        self,
        chunk: dict[str, Any],
        content_hash: str,
        fingerprint: str,
        model_id: str,
        schema_version: str,
        error_message: str,
    ) -> None:
        """Record a failed chunk extraction attempt so it can be retried later."""
        now = _now_iso()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO graph_extraction_runs (
                    run_id, source_chunk_id, file_id, version_id, source_content_hash,
                    extraction_fingerprint, workspace_id, collection_id, model_id, schema_version,
                    status, entities_extracted, relationships_extracted,
                    validated_relationships, rejected_relationships, error_message, started_at, completed_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'failed', 0, 0, 0, 0, ?, ?, ?)
                """,
                (
                    f"run_{uuid.uuid4().hex[:12]}",
                    str(chunk["chunk_id"]),
                    str(chunk.get("file_id") or ""),
                    str(chunk.get("version_id") or ""),
                    content_hash,
                    fingerprint,
                    str(chunk.get("workspace_id") or "ws_default"),
                    str(chunk.get("collection_id") or "col_default"),
                    model_id,
                    schema_version,
                    str(error_message)[:500],
                    now,
                    now,
                ),
            )

    def _cleanup_orphans(self, conn: sqlite3.Connection) -> None:
        conn.execute(
            """
            DELETE FROM graph_facts
            WHERE fact_id NOT IN (SELECT DISTINCT fact_id FROM graph_fact_evidence)
            """
        )
        conn.execute(
            """
            DELETE FROM graph_entities
            WHERE entity_id NOT IN (SELECT DISTINCT entity_id FROM graph_entity_mentions)
              AND entity_id NOT IN (SELECT DISTINCT subject_entity_id FROM graph_facts)
              AND entity_id NOT IN (SELECT DISTINCT object_entity_id FROM graph_facts WHERE object_entity_id IS NOT NULL)
            """
        )

    def set_version_current_status(
        self,
        file_id: str,
        version_id: str,
        is_current: bool,
    ) -> None:
        """Mark a document version's graph evidence and mentions current or historical."""
        flag = 1 if is_current else 0
        with self._connect() as conn:
            conn.execute(
                "UPDATE graph_fact_evidence SET is_current_version = ? WHERE file_id = ? AND version_id = ?",
                (flag, file_id, version_id),
            )
            conn.execute(
                "UPDATE graph_entity_mentions SET is_current_version = ? WHERE file_id = ? AND version_id = ?",
                (flag, file_id, version_id),
            )

    def update_document_scope(
        self,
        file_id: str,
        workspace_id: str,
        collection_id: str,
    ) -> None:
        """Update workspace and collection ownership on all graph evidence/mentions for a moved document."""
        with self._connect() as conn:
            conn.execute(
                "UPDATE graph_fact_evidence SET workspace_id = ?, collection_id = ? WHERE file_id = ?",
                (workspace_id, collection_id, file_id),
            )
            conn.execute(
                "UPDATE graph_entity_mentions SET workspace_id = ?, collection_id = ? WHERE file_id = ?",
                (workspace_id, collection_id, file_id),
            )
            conn.execute(
                "UPDATE graph_extraction_runs SET workspace_id = ?, collection_id = ? WHERE file_id = ?",
                (workspace_id, collection_id, file_id),
            )

    def delete_document_graph_data(self, file_id: str) -> None:
        """Remove all graph evidence, mentions, and runs for a deleted document and clean orphans."""
        if not file_id:
            return
        with self._connect() as conn:
            conn.execute("DELETE FROM graph_fact_evidence WHERE file_id = ?", (file_id,))
            conn.execute("DELETE FROM graph_entity_mentions WHERE file_id = ?", (file_id,))
            conn.execute("DELETE FROM graph_extraction_runs WHERE file_id = ?", (file_id,))
            self._cleanup_orphans(conn)

    def reset_graph(self) -> None:
        """Clear all extracted graph data while keeping the schema intact."""
        with self._connect() as conn:
            conn.execute("DELETE FROM graph_fact_evidence")
            conn.execute("DELETE FROM graph_entity_mentions")
            conn.execute("DELETE FROM graph_facts")
            conn.execute("DELETE FROM graph_entity_aliases")
            conn.execute("DELETE FROM graph_entities")
            conn.execute("DELETE FROM graph_extraction_runs")

    def get_run_map(self) -> dict[str, dict]:
        """Return {source_chunk_id: run_row_dict}."""
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM graph_extraction_runs").fetchall()
            return {str(r["source_chunk_id"]): dict(r) for r in rows}

    def get_scoped_stats(
        self,
        workspace_id: str | None = None,
        collection_id: str | None = None,
    ) -> dict[str, int]:
        """Return current-version entity, fact, and evidence counts within the requested scope."""
        clauses = ["ev.is_current_version = 1"]
        params: list[Any] = []
        if workspace_id:
            clauses.append("ev.workspace_id = ?")
            params.append(workspace_id)
        if collection_id:
            clauses.append("ev.collection_id = ?")
            params.append(collection_id)
        where_sql = " AND ".join(clauses)

        m_clauses = ["is_current_version = 1"]
        m_params: list[Any] = []
        if workspace_id:
            m_clauses.append("workspace_id = ?")
            m_params.append(workspace_id)
        if collection_id:
            m_clauses.append("collection_id = ?")
            m_params.append(collection_id)
        m_where = " AND ".join(m_clauses)

        with self._connect() as conn:
            ev_count = conn.execute(
                f"SELECT COUNT(*) FROM graph_fact_evidence ev WHERE {where_sql}",
                params,
            ).fetchone()[0]
            fact_count = conn.execute(
                f"SELECT COUNT(DISTINCT ev.fact_id) FROM graph_fact_evidence ev WHERE {where_sql}",
                params,
            ).fetchone()[0]
            ent_count = conn.execute(
                f"SELECT COUNT(DISTINCT entity_id) FROM graph_entity_mentions WHERE {m_where}",
                m_params,
            ).fetchone()[0]
        return {
            "entities": int(ent_count),
            "facts": int(fact_count),
            "evidence": int(ev_count),
        }

    def list_scoped_relationships(
        self,
        workspace_id: str | None = None,
        collection_id: str | None = None,
        entity_type: str | None = None,
        limit: int = 50,
    ) -> list[dict]:
        """List current-version validated relationships and their provenance within scope."""
        clauses = ["ev.is_current_version = 1"]
        params: list[Any] = []
        if workspace_id:
            clauses.append("ev.workspace_id = ?")
            params.append(workspace_id)
        if collection_id:
            clauses.append("ev.collection_id = ?")
            params.append(collection_id)
        if entity_type:
            clauses.append("(s.normalized_type = ? OR o.normalized_type = ?)")
            et = entity_type.strip().lower()
            params.extend([et, et])

        where_sql = " AND ".join(clauses)
        params.append(int(limit))
        sql = f"""
            SELECT
                f.fact_id,
                s.canonical_name AS subject_name,
                s.entity_type AS subject_type,
                f.predicate,
                f.predicate_display,
                f.object_kind,
                COALESCE(o.canonical_name, f.object_literal) AS object_value,
                o.entity_type AS object_type,
                ev.evidence_id,
                ev.source_chunk_id,
                ev.file_id,
                ev.version_id,
                ev.file_name,
                ev.workspace_id,
                ev.collection_id,
                ev.page_number,
                ev.section_path,
                ev.citation_location,
                ev.evidence_excerpt,
                ev.extraction_model,
                ev.validation_status
            FROM graph_fact_evidence ev
            JOIN graph_facts f ON ev.fact_id = f.fact_id
            JOIN graph_entities s ON f.subject_entity_id = s.entity_id
            LEFT JOIN graph_entities o ON f.object_entity_id = o.entity_id
            WHERE {where_sql}
            ORDER BY ev.extracted_at DESC
            LIMIT ?
        """
        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
            return [dict(r) for r in rows]

    def list_scoped_entity_candidates(
        self,
        workspace_id: str | None = None,
        collection_id: str | None = None,
        limit: int = 500,
    ) -> list[dict]:
        """Return entities that have current-version mentions or validated evidence in scope."""
        ev_clauses = ["ev.is_current_version = 1", "ev.validation_status = 'evidence_validated'"]
        m_clauses = ["m.is_current_version = 1"]
        ev_params: list[Any] = []
        m_params: list[Any] = []
        if workspace_id:
            ev_clauses.append("ev.workspace_id = ?")
            ev_params.append(workspace_id)
            m_clauses.append("m.workspace_id = ?")
            m_params.append(workspace_id)
        if collection_id:
            ev_clauses.append("ev.collection_id = ?")
            ev_params.append(collection_id)
            m_clauses.append("m.collection_id = ?")
            m_params.append(collection_id)

        ev_where = " AND ".join(ev_clauses)
        m_where = " AND ".join(m_clauses)
        sql = f"""
            SELECT DISTINCT
                e.entity_id,
                e.canonical_name,
                e.normalized_name,
                e.entity_type,
                e.normalized_type
            FROM graph_entities e
            WHERE e.entity_id IN (
                SELECT m.entity_id FROM graph_entity_mentions m WHERE {m_where}
                UNION
                SELECT f.subject_entity_id FROM graph_fact_evidence ev
                JOIN graph_facts f ON ev.fact_id = f.fact_id WHERE {ev_where}
                UNION
                SELECT f.object_entity_id FROM graph_fact_evidence ev
                JOIN graph_facts f ON ev.fact_id = f.fact_id
                WHERE f.object_entity_id IS NOT NULL AND {ev_where}
            )
            ORDER BY e.canonical_name ASC
            LIMIT ?
        """
        params = m_params + ev_params + ev_params + [int(limit)]
        with self._connect() as conn:
            rows = [dict(r) for r in conn.execute(sql, params).fetchall()]
            if not rows:
                return []
            eids = [r["entity_id"] for r in rows]
            placeholders = ",".join("?" for _ in eids)
            alias_rows = conn.execute(
                f"SELECT entity_id, alias_text, normalized_alias FROM graph_entity_aliases WHERE entity_id IN ({placeholders})",
                eids,
            ).fetchall()
            alias_map: dict[str, list[str]] = {}
            for ar in alias_rows:
                alias_map.setdefault(str(ar["entity_id"]), []).append(str(ar["alias_text"]))
            for r in rows:
                r["aliases"] = alias_map.get(r["entity_id"], [])
            return rows

    def get_scoped_fact_edges(
        self,
        entity_id: str,
        direction: str = "both",
        predicates: list[str] | None = None,
        workspace_id: str | None = None,
        collection_id: str | None = None,
        limit: int = 50,
    ) -> list[dict]:
        """Return directed facts and validated current-version evidence for an entity within scope."""
        if not entity_id:
            return []

        dir_mode = (direction or "both").strip().lower()
        if dir_mode == "outgoing":
            dir_clause = "f.subject_entity_id = ?"
            dir_params: list[Any] = [entity_id]
        elif dir_mode == "incoming":
            dir_clause = "f.object_entity_id = ?"
            dir_params = [entity_id]
        else:
            dir_clause = "(f.subject_entity_id = ? OR f.object_entity_id = ?)"
            dir_params = [entity_id, entity_id]

        clauses = [
            "ev.is_current_version = 1",
            "ev.validation_status = 'evidence_validated'",
            dir_clause,
        ]
        params: list[Any] = list(dir_params)
        if workspace_id:
            clauses.append("ev.workspace_id = ?")
            params.append(workspace_id)
        if collection_id:
            clauses.append("ev.collection_id = ?")
            params.append(collection_id)

        if predicates:
            norm_preds = [p.strip().upper() for p in predicates if p and p.strip()]
            if norm_preds:
                placeholders = ",".join("?" for _ in norm_preds)
                clauses.append(f"f.predicate IN ({placeholders})")
                params.extend(norm_preds)

        where_sql = " AND ".join(clauses)
        params.append(int(limit))
        sql = f"""
            SELECT
                f.fact_id,
                f.subject_entity_id,
                s.canonical_name AS subject_name,
                s.normalized_name AS subject_normalized,
                s.entity_type AS subject_type,
                f.predicate,
                f.predicate_display,
                f.object_kind,
                f.object_entity_id,
                COALESCE(o.canonical_name, f.object_literal) AS object_value,
                o.normalized_name AS object_normalized,
                o.entity_type AS object_type,
                ev.evidence_id,
                ev.source_chunk_id,
                ev.file_id,
                ev.version_id,
                ev.file_name,
                ev.workspace_id,
                ev.collection_id,
                ev.page_number,
                ev.section_path,
                ev.citation_location,
                ev.evidence_excerpt
            FROM graph_fact_evidence ev
            JOIN graph_facts f ON ev.fact_id = f.fact_id
            JOIN graph_entities s ON f.subject_entity_id = s.entity_id
            LEFT JOIN graph_entities o ON f.object_entity_id = o.entity_id
            WHERE {where_sql}
            ORDER BY ev.extracted_at DESC
            LIMIT ?
        """
        with self._connect() as conn:
            return [dict(r) for r in conn.execute(sql, params).fetchall()]

    def get_scoped_entity_mentions(
        self,
        entity_id: str,
        workspace_id: str | None = None,
        collection_id: str | None = None,
        limit: int = 10,
    ) -> list[dict]:
        """Return current-version mention rows for an entity within scope."""
        if not entity_id:
            return []
        clauses = ["m.is_current_version = 1", "m.entity_id = ?"]
        params: list[Any] = [entity_id]
        if workspace_id:
            clauses.append("m.workspace_id = ?")
            params.append(workspace_id)
        if collection_id:
            clauses.append("m.collection_id = ?")
            params.append(collection_id)
        where_sql = " AND ".join(clauses)
        params.append(int(limit))
        sql = f"""
            SELECT
                m.mention_id,
                m.entity_id,
                m.source_chunk_id,
                m.file_id,
                m.version_id,
                m.workspace_id,
                m.collection_id,
                m.mention_excerpt,
                m.source_location
            FROM graph_entity_mentions m
            WHERE {where_sql}
            ORDER BY m.extracted_at DESC
            LIMIT ?
        """
        with self._connect() as conn:
            return [dict(r) for r in conn.execute(sql, params).fetchall()]
