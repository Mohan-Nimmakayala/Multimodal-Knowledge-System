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
    """Build deduplicated source citations from retrieved chunks while preserving chunk links."""
    citations: list[dict] = []
    seen: dict[tuple, dict] = {}

    for chunk in retrieved_chunks:
        file_name = chunk.get("file_name") or "Unknown source"
        file_type = (chunk.get("file_type") or "").lower()
        page_number = chunk.get("page_number") if file_type == "pdf" else None
        image_name = chunk.get("image_name") if file_type in ("png", "jpg") else None

        dedup_key = (file_name, file_type, page_number, image_name)
        if dedup_key not in seen:
            citation_id = f"C{len(citations) + 1}"
            citation = {
                "citation_id": citation_id,
                "file_name": file_name,
                "file_type": file_type,
                "label": format_source_label(chunk),
                "chunk_ids": [],
            }
            if page_number is not None:
                citation["page_number"] = page_number
            if image_name is not None:
                citation["image_name"] = image_name

            seen[dedup_key] = citation
            citations.append(citation)

        citation = seen[dedup_key]
        chunk_id = chunk.get("chunk_id")
        if chunk_id and chunk_id not in citation["chunk_ids"]:
            citation["chunk_ids"].append(chunk_id)
        chunk["citation_id"] = citation["citation_id"]

    return citations


def retrieve_relevant_chunks(
    question: str,
    embedding_service: EmbeddingService | None = None,
    vector_store: VectorStore | None = None,
    top_k: int | None = None,
    min_relevance_score: float | None = None,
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
        total_records = store.count()
        if total_records == 0:
            return {
                "success": True,
                "question": clean_question,
                "results": [],
                "below_threshold_count": 0,
                "warnings": [
                    "The knowledge collection is currently empty. Index documents before asking questions."
                ],
                "error": None,
            }
        raw = store.query_similar(query_embedding, top_k=k)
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
            "chunk_index": meta.get("chunk_index", 0),
            "unit_index": meta.get("unit_index", 0),
            "content": doc_text or "",
            "distance": round(float(dist), 6),
            "relevance_score": round(relevance_score, 6),
        }

        if item["file_type"] == "pdf" and meta.get("page_number") is not None:
            item["page_number"] = int(meta["page_number"])
        if item["file_type"] in ("png", "jpg") and meta.get("image_name"):
            item["image_name"] = str(meta["image_name"])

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
