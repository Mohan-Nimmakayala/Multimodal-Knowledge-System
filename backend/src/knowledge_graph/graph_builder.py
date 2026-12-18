import hashlib
import time
from pathlib import Path
from typing import Any

from config import Config
from src.indexing.vector_store import VectorStore
from src.knowledge_graph.graph_extractor import (
    EXTRACTION_SCHEMA_VERSION,
    extract_chunk_graph,
)
from src.knowledge_graph.graph_store import GraphStore


def compute_chunk_content_hash(text: str) -> str:
    return hashlib.sha256((text or "").encode("utf-8")).hexdigest()


def compute_extraction_fingerprint(
    chunk_id: str,
    content_hash: str,
    model_id: str,
    schema_version: str = EXTRACTION_SCHEMA_VERSION,
) -> str:
    payload = f"{chunk_id}|{content_hash}|{model_id}|{schema_version}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _fetch_eligible_chunks(
    store: VectorStore,
    workspace_id: str | None = None,
    collection_id: str | None = None,
) -> tuple[list[dict], int]:
    """Fetch current-version chunks from ChromaDB and count excluded historical chunks."""
    if store.count() == 0:
        return [], 0

    raw = store.collection.get(include=["documents", "metadatas"])
    ids = raw.get("ids") or []
    docs = raw.get("documents") or []
    metas = raw.get("metadatas") or []

    eligible: list[dict] = []
    historical_excluded = 0

    for cid, doc_text, meta in zip(ids, docs, metas):
        m = dict(meta or {})
        if m.get("is_current_version") is False:
            historical_excluded += 1
            continue
        ws = str(m.get("workspace_id") or "ws_default")
        col = str(m.get("collection_id") or "col_default")
        if workspace_id and ws != workspace_id:
            continue
        if collection_id and col != collection_id:
            continue
        text = str(doc_text or "").strip()
        if not text:
            continue

        item: dict[str, Any] = {
            "chunk_id": str(m.get("chunk_id") or cid),
            "content": text,
            "file_id": str(m.get("file_id") or ""),
            "version_id": str(m.get("version_id") or ""),
            "file_name": str(m.get("file_name") or "Unknown source"),
            "file_type": str(m.get("file_type") or "unknown"),
            "workspace_id": ws,
            "collection_id": col,
            "section_path": str(m.get("section_path") or ""),
            "citation_location": str(m.get("citation_location") or ""),
            "is_current_version": True,
        }
        if m.get("page_number") is not None:
            item["page_number"] = int(m["page_number"])
        eligible.append(item)

    eligible.sort(key=lambda c: c["chunk_id"])
    return eligible, historical_excluded


def inspect_graph_build(
    vector_store: VectorStore | None = None,
    graph_store: GraphStore | None = None,
    workspace_id: str | None = None,
    collection_id: str | None = None,
    model_id: str | None = None,
    schema_version: str = EXTRACTION_SCHEMA_VERSION,
) -> dict[str, Any]:
    """Dry-run inspection reporting pending, changed, completed, and failed chunks."""
    store = vector_store or VectorStore()
    gstore = graph_store or GraphStore()
    resolved_model = (
        model_id
        or Config.GRAPH_MODEL_ID
        or Config.GEMINI_MODEL
        or "gemini-3.6-flash"
    ).strip()

    eligible, historical_excluded = _fetch_eligible_chunks(
        store, workspace_id=workspace_id, collection_id=collection_id
    )
    run_map = gstore.get_run_map()

    completed_count = 0
    pending_new = 0
    pending_changed = 0
    failed_count = 0
    pending_chunks: list[dict] = []
    failed_chunks: list[dict] = []

    for ch in eligible:
        c_hash = compute_chunk_content_hash(ch["content"])
        fp = compute_extraction_fingerprint(ch["chunk_id"], c_hash, resolved_model, schema_version)
        ch["_content_hash"] = c_hash
        ch["_fingerprint"] = fp

        prev = run_map.get(ch["chunk_id"])
        if prev is None:
            pending_new += 1
            pending_chunks.append(ch)
        elif prev.get("status") == "failed":
            failed_count += 1
            failed_chunks.append(ch)
        elif prev.get("extraction_fingerprint") != fp:
            pending_changed += 1
            pending_chunks.append(ch)
        else:
            completed_count += 1

    return {
        "success": True,
        "dry_run": True,
        "model_id": resolved_model,
        "schema_version": schema_version,
        "total_eligible": len(eligible),
        "processed_completed": completed_count,
        "pending_new": pending_new,
        "pending_changed": pending_changed,
        "pending_total": pending_new + pending_changed,
        "failed_count": failed_count,
        "historical_excluded": historical_excluded,
        "pending_chunks": pending_chunks,
        "failed_chunks": failed_chunks,
    }


def build_graph_batch(
    vector_store: VectorStore | None = None,
    graph_store: GraphStore | None = None,
    workspace_id: str | None = None,
    collection_id: str | None = None,
    max_chunks: int | None = None,
    retry_failed: bool | None = None,
    model_id: str | None = None,
    schema_version: str = EXTRACTION_SCHEMA_VERSION,
    llm_caller: Any = None,
) -> dict[str, Any]:
    """Incrementally extract and persist a bounded batch of pending or failed chunks."""
    if not Config.GRAPH_EXTRACTION_ENABLED:
        return {
            "success": False,
            "error": "Graph extraction is disabled via GRAPH_EXTRACTION_ENABLED=false.",
        }

    t0 = time.perf_counter()
    gstore = graph_store or GraphStore()
    inspection = inspect_graph_build(
        vector_store=vector_store,
        graph_store=gstore,
        workspace_id=workspace_id,
        collection_id=collection_id,
        model_id=model_id,
        schema_version=schema_version,
    )
    resolved_model = inspection["model_id"]
    batch_limit = max(1, int(max_chunks if max_chunks is not None else Config.GRAPH_MAX_CHUNKS_PER_RUN))
    do_retry = Config.GRAPH_RETRY_FAILED_CHUNKS if retry_failed is None else bool(retry_failed)

    queue = list(inspection["pending_chunks"])
    if do_retry:
        queue.extend(inspection["failed_chunks"])
    batch = queue[:batch_limit]

    chunks_succeeded = 0
    chunks_failed = 0
    entities_extracted = 0
    relationships_extracted = 0
    validated_relationships = 0
    rejected_relationships = 0

    for ch in batch:
        c_hash = ch["_content_hash"]
        fp = ch["_fingerprint"]
        ext_res = extract_chunk_graph(
            ch["content"],
            model_id=resolved_model,
            llm_caller=llm_caller,
        )
        if not ext_res["success"]:
            chunks_failed += 1
            gstore.record_failed_run(
                ch,
                content_hash=c_hash,
                fingerprint=fp,
                model_id=resolved_model,
                schema_version=schema_version,
                error_message=ext_res.get("error") or "Unknown extraction error",
            )
            continue

        persist_res = gstore.persist_chunk_extraction(
            ch,
            extraction=ext_res,
            content_hash=c_hash,
            fingerprint=fp,
            model_id=resolved_model,
            schema_version=schema_version,
        )
        chunks_succeeded += 1
        entities_extracted += persist_res["entities_persisted"]
        relationships_extracted += int(ext_res.get("raw_relationships_count") or 0)
        validated_relationships += persist_res["relationships_persisted"]
        rejected_relationships += persist_res["rejected_relationships"]

    elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
    stats = gstore.get_scoped_stats(workspace_id=workspace_id, collection_id=collection_id)

    return {
        "success": True,
        "model_id": resolved_model,
        "schema_version": schema_version,
        "batch_requested": len(batch),
        "chunks_succeeded": chunks_succeeded,
        "chunks_failed": chunks_failed,
        "entities_extracted": entities_extracted,
        "relationships_extracted": relationships_extracted,
        "validated_relationships": validated_relationships,
        "rejected_relationships": rejected_relationships,
        "remaining_pending": max(0, len(queue) - len(batch)),
        "scoped_stats": stats,
        "duration_ms": elapsed_ms,
        "error": None,
    }
