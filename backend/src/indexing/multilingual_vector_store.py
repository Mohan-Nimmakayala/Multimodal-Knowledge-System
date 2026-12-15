import hashlib
import time
from pathlib import Path
from typing import Any

import chromadb

from config import Config
from src.indexing.multilingual_embedding_service import MultilingualEmbeddingService
from src.indexing.vector_store import VectorStore
from src.knowledge_graph.graph_retriever import _resolve_chunks_from_chromadb


def _build_ml_where(
    workspace_id: str | None = None,
    collection_id: str | None = None,
    metadata_filters: dict | None = None,
) -> dict[str, Any] | None:
    clauses: list[dict[str, Any]] = [{"is_current_version": True}]
    if workspace_id:
        clauses.append({"workspace_id": workspace_id})
    if collection_id:
        clauses.append({"collection_id": collection_id})
    if metadata_filters:
        for k, v in metadata_filters.items():
            if v is not None and v != "" and k != "tag":
                key = "file_id" if k == "source_file_id" else k
                clauses.append({key: v})
    if len(clauses) == 1:
        return clauses[0]
    return {"$and": clauses}


def _compute_ml_fingerprint(
    chunk_id: str,
    content: str,
    model_id: str,
    schema_version: str,
) -> str:
    c_hash = hashlib.sha256((content or "").encode("utf-8")).hexdigest()
    payload = f"{chunk_id}|{c_hash}|{model_id}|{schema_version}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class MultilingualVectorStore:
    """Separate persistent ChromaDB collection for multilingual embeddings."""

    def __init__(
        self,
        persist_dir: str | Path = Config.CHROMA_PERSIST_DIR,
        collection_name: str = Config.MULTILINGUAL_CHROMA_COLLECTION,
    ) -> None:
        self.persist_dir = Path(persist_dir)
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self.collection_name = collection_name
        self.client = chromadb.PersistentClient(path=str(self.persist_dir))
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def count(self) -> int:
        return int(self.collection.count())

    def sync_document_scope(self, file_id: str, workspace_id: str, collection_id: str) -> None:
        if not file_id:
            return
        res = self.collection.get(where={"file_id": file_id}, include=["metadatas"])
        ids = res.get("ids") or []
        metas = res.get("metadatas") or []
        if not ids:
            return
        updated = []
        for m in metas:
            copy_m = dict(m or {})
            copy_m["workspace_id"] = workspace_id
            copy_m["collection_id"] = collection_id
            updated.append(copy_m)
        self.collection.update(ids=ids, metadatas=updated)

    def set_version_current_status(self, file_id: str, version_id: str, is_current: bool) -> None:
        if not file_id or not version_id:
            return
        res = self.collection.get(
            where={"$and": [{"file_id": file_id}, {"version_id": version_id}]},
            include=["metadatas"],
        )
        ids = res.get("ids") or []
        metas = res.get("metadatas") or []
        if not ids:
            return
        updated = []
        for m in metas:
            copy_m = dict(m or {})
            copy_m["is_current_version"] = bool(is_current)
            updated.append(copy_m)
        self.collection.update(ids=ids, metadatas=updated)

    def delete_document(self, file_id: str) -> None:
        if not file_id:
            return
        res = self.collection.get(where={"file_id": file_id}, include=[])
        ids = res.get("ids") or []
        if ids:
            self.collection.delete(ids=ids)

    def reset(self) -> None:
        self.client.delete_collection(name=self.collection_name)
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )


def inspect_multilingual_index(
    authoritative_store: VectorStore | None = None,
    multilingual_store: MultilingualVectorStore | None = None,
    model_id: str | None = None,
    schema_version: str | None = None,
) -> dict[str, Any]:
    """Dry-run inspection comparing authoritative current chunks against the multilingual index."""
    auth = authoritative_store or VectorStore()
    ml = multilingual_store or MultilingualVectorStore()
    resolved_model = (model_id or Config.MULTILINGUAL_EMBEDDING_MODEL).strip()
    resolved_schema = (schema_version or Config.MULTILINGUAL_EMBEDDING_SCHEMA_VERSION).strip()

    raw_auth = auth.collection.get(include=["documents", "metadatas"]) if auth.count() > 0 else {"ids": [], "documents": [], "metadatas": []}
    raw_ml = ml.collection.get(include=["metadatas"]) if ml.count() > 0 else {"ids": [], "metadatas": []}
    ml_map = {str(cid): dict(m or {}) for cid, m in zip(raw_ml.get("ids") or [], raw_ml.get("metadatas") or [])}

    eligible: list[dict[str, Any]] = []
    historical_excluded = 0
    up_to_date = 0
    pending_new = 0
    pending_changed = 0
    pending_chunks: list[dict[str, Any]] = []

    for cid, doc_text, meta in zip(raw_auth.get("ids") or [], raw_auth.get("documents") or [], raw_auth.get("metadatas") or []):
        m = dict(meta or {})
        if m.get("is_current_version") is False:
            historical_excluded += 1
            continue
        text = str(doc_text or "").strip()
        if not text:
            continue
        chunk_id = str(m.get("chunk_id") or cid)
        fp = _compute_ml_fingerprint(chunk_id, text, resolved_model, resolved_schema)
        eligible.append({"chunk_id": chunk_id, "text": text, "metadata": m, "_fp": fp})

        existing_m = ml_map.get(chunk_id)
        if existing_m is None:
            pending_new += 1
            pending_chunks.append({"chunk_id": chunk_id, "text": text, "metadata": m, "_fp": fp})
        elif (
            existing_m.get("ml_fingerprint") != fp
            or existing_m.get("ml_embedding_model") != resolved_model
            or existing_m.get("ml_schema_version") != resolved_schema
        ):
            pending_changed += 1
            pending_chunks.append({"chunk_id": chunk_id, "text": text, "metadata": m, "_fp": fp})
        else:
            up_to_date += 1

    return {
        "success": True,
        "model_id": resolved_model,
        "schema_version": resolved_schema,
        "total_eligible": len(eligible),
        "indexed_up_to_date": up_to_date,
        "pending_new": pending_new,
        "pending_changed": pending_changed,
        "pending_total": len(pending_chunks),
        "historical_excluded": historical_excluded,
        "pending_chunks": pending_chunks,
    }


def build_multilingual_batch(
    authoritative_store: VectorStore | None = None,
    multilingual_store: MultilingualVectorStore | None = None,
    embedding_service: MultilingualEmbeddingService | None = None,
    max_chunks: int | None = None,
    model_id: str | None = None,
    schema_version: str | None = None,
) -> dict[str, Any]:
    """Incrementally embed and upsert a bounded batch of pending/changed chunks."""
    t0 = time.perf_counter()
    auth = authoritative_store or VectorStore()
    ml = multilingual_store or MultilingualVectorStore()
    emb = embedding_service or MultilingualEmbeddingService(model_name=model_id)
    batch_limit = max(1, int(max_chunks if max_chunks is not None else Config.MULTILINGUAL_INDEX_BATCH_SIZE))

    insp = inspect_multilingual_index(
        authoritative_store=auth,
        multilingual_store=ml,
        model_id=emb.model_name,
        schema_version=schema_version,
    )
    batch = insp["pending_chunks"][:batch_limit]
    if not batch:
        return {
            "success": True,
            "model_id": emb.model_name,
            "indexed_count": 0,
            "remaining_pending": 0,
            "duration_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "error": None,
        }

    try:
        vectors = emb.embed_passages([item["text"] for item in batch])
        ids = [item["chunk_id"] for item in batch]
        # Store lightweight reference + filterable metadata; authoritative text is always resolved from auth store
        docs = [item["chunk_id"] for item in batch]
        metas = []
        for item in batch:
            m = dict(item["metadata"])
            m["chunk_id"] = item["chunk_id"]
            m["ml_embedding_model"] = emb.model_name
            m["ml_schema_version"] = insp["schema_version"]
            m["ml_fingerprint"] = item["_fp"]
            metas.append(m)
        ml.collection.upsert(ids=ids, embeddings=vectors, documents=docs, metadatas=metas)
        return {
            "success": True,
            "model_id": emb.model_name,
            "indexed_count": len(batch),
            "remaining_pending": max(0, insp["pending_total"] - len(batch)),
            "duration_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "error": None,
        }
    except Exception as exc:
        return {
            "success": False,
            "model_id": emb.model_name,
            "indexed_count": 0,
            "remaining_pending": insp["pending_total"],
            "duration_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "error": str(exc),
        }


def retrieve_multilingual_chunks(
    question: str,
    embedding_service: MultilingualEmbeddingService | None = None,
    authoritative_store: VectorStore | None = None,
    multilingual_store: MultilingualVectorStore | None = None,
    top_k: int = Config.RETRIEVAL_TOP_K,
    min_relevance_score: float | None = None,
    workspace_id: str | None = None,
    collection_id: str | None = None,
    metadata_filters: dict | None = None,
) -> dict[str, Any]:
    """Query the multilingual vector index and resolve authoritative chunks from ChromaDB."""
    clean_q = (question or "").strip()
    if not clean_q:
        return {"success": False, "results": [], "warnings": [], "error": "Question cannot be empty."}

    ml = multilingual_store or MultilingualVectorStore()
    auth = authoritative_store or VectorStore()
    total_ml = ml.count()
    if total_ml == 0:
        return {
            "success": True,
            "results": [],
            "warnings": ["Multilingual vector index is empty."],
            "error": None,
        }

    emb = embedding_service or MultilingualEmbeddingService()
    try:
        q_vec = emb.embed_query(clean_q)
        where = _build_ml_where(
            workspace_id=workspace_id,
            collection_id=collection_id,
            metadata_filters=metadata_filters,
        )
        n_results = min(max(1, int(top_k)) * 2, total_ml)
        raw = ml.collection.query(
            query_embeddings=[q_vec],
            n_results=n_results,
            where=where,
            include=["distances", "metadatas"],
        )
    except Exception as exc:
        return {
            "success": False,
            "results": [],
            "warnings": [f"Multilingual retrieval unavailable: {exc}"],
            "error": str(exc),
        }

    raw_ids = (raw.get("ids") or [[]])[0]
    raw_dists = (raw.get("distances") or [[]])[0]
    threshold = float(min_relevance_score if min_relevance_score is not None else Config.MULTILINGUAL_MIN_RELEVANCE_SCORE)

    scored_ids: list[tuple[str, float, float]] = []
    for cid, dist in zip(raw_ids, raw_dists):
        sim = max(0.0, min(1.0, 1.0 - float(dist)))
        if sim >= threshold:
            scored_ids.append((str(cid), sim, float(dist)))

    if not scored_ids:
        return {"success": True, "results": [], "warnings": [], "error": None}

    resolved, _ = _resolve_chunks_from_chromadb(
        vector_store=auth,
        chunk_ids=[s[0] for s in scored_ids],
        workspace_id=workspace_id,
        collection_id=collection_id,
        metadata_filters=metadata_filters,
    )

    results: list[dict[str, Any]] = []
    for cid, sim, dist in scored_ids:
        if cid not in resolved:
            continue
        item = dict(resolved[cid])
        item["relevance_score"] = round(sim, 6)
        item["distance"] = round(dist, 6)
        item["retrieval_methods"] = ["multilingual_dense"]
        results.append(item)
        if len(results) >= max(1, int(top_k)):
            break

    return {"success": True, "results": results, "warnings": [], "error": None}
