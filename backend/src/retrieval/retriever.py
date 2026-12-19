from config import Config
from src.indexing.embedding_service import EmbeddingService
from src.indexing.vector_store import VectorStore


def cosine_distance_to_similarity(distance: float) -> float:
    """Convert ChromaDB cosine distance (0..2) into a bounded similarity score (0..1)."""
    similarity = 1.0 - float(distance)
    return max(0.0, min(1.0, similarity))


def format_source_label(meta: dict) -> str:
    """Build a human-readable source reference from actual metadata without inventing fields."""
    file_name = str(meta.get("file_name") or "Unknown source")
    file_type = str(meta.get("file_type") or "").lower()

    if file_type == "pdf" and meta.get("page_number") is not None:
        return f"{file_name} — Page {meta['page_number']}"
    if file_type in ("png", "jpg") and meta.get("image_name"):
        return str(meta["image_name"])
    return file_name


def build_citations(retrieved_chunks: list[dict]) -> list[dict]:
    """Build grouped, deduplicated source citations while preserving distinct passages."""
    citations: list[dict] = []
    seen: dict[tuple, dict] = {}
    seen_texts: dict[tuple, set[str]] = {}

    for chunk in retrieved_chunks:
        file_id = str(chunk.get("file_id") or "")
        file_name = chunk.get("file_name") or "Unknown source"
        file_type = (chunk.get("file_type") or "").lower()
        page_number = chunk.get("page_number") if file_type == "pdf" else None
        image_name = chunk.get("image_name") if file_type in ("png", "jpg") else None

        dedup_key = (file_id, file_name, file_type, page_number, image_name)
        if dedup_key not in seen:
            citation_id = f"C{len(citations) + 1}"
            citation = {
                "citation_id": citation_id,
                "file_id": file_id,
                "file_name": file_name,
                "file_type": file_type,
                "label": format_source_label(chunk),
                "chunk_ids": [],
                "passages": [],
            }
            if page_number is not None:
                citation["page_number"] = page_number
            if image_name is not None:
                citation["image_name"] = image_name

            seen[dedup_key] = citation
            seen_texts[dedup_key] = set()
            citations.append(citation)

        citation = seen[dedup_key]
        if chunk.get("version_id") and not citation.get("version_id"):
            citation["version_id"] = str(chunk["version_id"])
        chunk_id = chunk.get("chunk_id")
        if chunk_id and chunk_id not in citation["chunk_ids"]:
            citation["chunk_ids"].append(chunk_id)

        content = (chunk.get("content") or "").strip()
        normalized_content = " ".join(content.split())
        if content and normalized_content not in seen_texts[dedup_key]:
            seen_texts[dedup_key].add(normalized_content)
            passage_entry = {
                "chunk_id": chunk_id or "",
                "content": content,
                "relevance_score": chunk.get("relevance_score", 0.0),
                "distance": chunk.get("distance", 0.0),
                "source_type": chunk.get("source_type", ""),
                "extraction_method": chunk.get("extraction_method", ""),
            }
            for opt_key in (
                "content_type",
                "section_path",
                "block_index",
                "table_index",
                "row_start",
                "row_end",
                "citation_location",
                "version_id",
                "document_type",
            ):
                if opt_key in chunk and chunk[opt_key] is not None:
                    passage_entry[opt_key] = chunk[opt_key]
                    if opt_key not in citation:
                        citation[opt_key] = chunk[opt_key]
            citation["passages"].append(passage_entry)

        chunk["citation_id"] = citation["citation_id"]

    return citations


def build_chroma_where(
    workspace_id: str | None = None,
    collection_id: str | None = None,
    metadata_filters: dict | None = None,
    include_historical: bool = False,
    scope_type: str | None = None,
    scope_id: str | None = None,
) -> dict | None:
    """Build a valid ChromaDB metadata filter dict for workspace/conversation/version/classification scopes."""
    clauses: list[dict] = []
    if not include_historical:
        clauses.append({"is_current_version": {"$ne": False}})
    if scope_type and scope_id:
        clauses.append({"scope_type": str(scope_type)})
        clauses.append({"scope_id": str(scope_id)})
    else:
        if workspace_id:
            clauses.append({"workspace_id": str(workspace_id)})
        if collection_id:
            clauses.append({"collection_id": str(collection_id)})
    if isinstance(metadata_filters, dict):
        for key in ("file_type", "content_type", "file_id", "document_type"):
            val = metadata_filters.get(key)
            if val:
                clauses.append({key: str(val)})
    if not clauses:
        return None
    if len(clauses) == 1:
        return clauses[0]
    return {"$and": clauses}


def _matches_topic_tag_filters(meta: dict, metadata_filters: dict | None) -> bool:
    if not isinstance(metadata_filters, dict):
        return True
    req_topic = str(metadata_filters.get("topic") or "").strip().lower()
    if req_topic:
        topics = [t.strip().lower() for t in str(meta.get("topics_text") or "").split("|") if t.strip()]
        if req_topic not in topics:
            return False
    req_tag = metadata_filters.get("tag")
    if req_tag:
        req_tags = (
            [str(t).strip().lower() for t in req_tag if str(t).strip()]
            if isinstance(req_tag, (list, tuple, set))
            else [str(req_tag).strip().lower()]
        )
        doc_tags = {t.strip().lower() for t in str(meta.get("tags_text") or "").split("|") if t.strip()}
        if not any(t in doc_tags for t in req_tags):
            return False
    return True


def retrieve_relevant_chunks(
    question: str,
    embedding_service: EmbeddingService | None = None,
    vector_store: VectorStore | None = None,
    top_k: int | None = None,
    min_relevance_score: float | None = None,
    workspace_id: str | None = None,
    collection_id: str | None = None,
    metadata_filters: dict | None = None,
    scope_type: str | None = None,
    scope_id: str | None = None,
) -> dict:
    """Embed a natural-language question and retrieve above-threshold chunks from ChromaDB."""
    clean_question = question.strip() if isinstance(question, str) else ""
    if not clean_question:
        return {
            "success": False,
            "question": "",
            "results": [],
            "below_threshold_count": 0,
            "warnings": [],
            "error": "Question cannot be empty.",
        }

    k = top_k if top_k is not None else Config.RETRIEVAL_TOP_K
    threshold = (
        min_relevance_score
        if min_relevance_score is not None
        else Config.MIN_RELEVANCE_SCORE
    )
    warnings: list[str] = []

    try:
        embedder = embedding_service or EmbeddingService()
        if hasattr(embedder, "embed_query"):
            query_embedding = embedder.embed_query(clean_question)
        else:
            query_vectors = embedder.embed_texts([clean_question])
            if not query_vectors:
                return {
                    "success": False,
                    "question": clean_question,
                    "results": [],
                    "below_threshold_count": 0,
                    "warnings": [],
                    "error": "Failed to generate query embedding.",
                }
            query_embedding = query_vectors[0]
    except Exception as exc:
        return {
            "success": False,
            "question": clean_question,
            "results": [],
            "below_threshold_count": 0,
            "warnings": [],
            "error": f"Query embedding failed: {exc}",
        }

    try:
        store = vector_store or VectorStore()
        if hasattr(embedder, "get_metadata") and hasattr(store, "ensure_embedding_compatible"):
            store.ensure_embedding_compatible(embedder.get_metadata())
        total_records = store.count()
        if total_records == 0:
            return {
                "success": True,
                "question": clean_question,
                "results": [],
                "below_threshold_count": 0,
                "warnings": [
                    "The knowledge library is currently empty. Index documents before asking questions."
                ],
                "error": None,
            }
        where_filter = build_chroma_where(
            workspace_id=workspace_id,
            collection_id=collection_id,
            metadata_filters=metadata_filters,
            scope_type=scope_type,
            scope_id=scope_id,
        )
        has_topic_tag = isinstance(metadata_filters, dict) and bool(
            metadata_filters.get("topic") or metadata_filters.get("tag")
        )
        raw = store.query_similar(
            query_embedding,
            top_k=(k * 4 if has_topic_tag else k),
            where=where_filter,
        )
    except Exception as exc:
        return {
            "success": False,
            "question": clean_question,
            "results": [],
            "below_threshold_count": 0,
            "warnings": [],
            "error": f"Vector database retrieval failed: {exc}",
        }

    ids = (raw.get("ids") or [[]])[0]
    documents = (raw.get("documents") or [[]])[0]
    metadatas = (raw.get("metadatas") or [[]])[0]
    distances = (raw.get("distances") or [[]])[0]

    results: list[dict] = []
    below_threshold_count = 0

    for chunk_id, doc_text, meta, dist in zip(ids, documents, metadatas, distances):
        meta = meta or {}
        if meta.get("is_current_version") is False:
            continue
        if not _matches_topic_tag_filters(meta, metadata_filters):
            continue
        if not meta.get("file_name") or not meta.get("file_type"):
            warnings.append(
                f"Retrieved chunk '{chunk_id}' has incomplete source metadata."
            )

        relevance_score = cosine_distance_to_similarity(dist)
        if relevance_score < threshold:
            below_threshold_count += 1
            continue

        item: dict = {
            "chunk_id": meta.get("chunk_id", chunk_id),
            "file_id": meta.get("file_id", ""),
            "file_name": meta.get("file_name", "Unknown source"),
            "file_type": meta.get("file_type", "unknown"),
            "source_type": meta.get("source_type", ""),
            "chunk_index": meta.get("chunk_index", 0),
            "unit_index": meta.get("unit_index", 0),
            "content": doc_text or "",
            "distance": round(float(dist), 6),
            "relevance_score": round(relevance_score, 6),
        }

        if meta.get("modality"):
            item["modality"] = str(meta["modality"])
        if meta.get("extraction_method"):
            item["extraction_method"] = str(meta["extraction_method"])
        if item["file_type"] == "pdf" and meta.get("page_number") is not None:
            item["page_number"] = int(meta["page_number"])
        if item["file_type"] in ("png", "jpg") and meta.get("image_name"):
            item["image_name"] = str(meta["image_name"])
        for str_key in (
            "content_type",
            "section_path",
            "citation_location",
            "structure_version",
            "workspace_id",
            "collection_id",
            "scope_type",
            "scope_id",
            "conversation_id",
            "version_id",
            "document_type",
        ):
            if meta.get(str_key):
                item[str_key] = str(meta[str_key])
        for int_key in ("block_index", "table_index", "row_start", "row_end"):
            if meta.get(int_key) is not None:
                item[int_key] = int(meta[int_key])

        results.append(item)

    results.sort(key=lambda r: r["relevance_score"], reverse=True)

    if not results and below_threshold_count > 0:
        warnings.append(
            f"All {below_threshold_count} candidate passage(s) scored below the "
            f"minimum relevance threshold ({threshold:.2f})."
        )

    return {
        "success": True,
        "question": clean_question,
        "results": results,
        "below_threshold_count": below_threshold_count,
        "warnings": warnings,
        "error": None,
    }
