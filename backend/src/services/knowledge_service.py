from config import Config
from src.indexing.embedding_service import EmbeddingService
from src.indexing.vector_store import VectorStore
from src.ingestion.ingestion_pipeline import ingest_file
from src.processing.chunker import build_file_id, chunk_content_units


def index_file(
    file_name: str,
    file_bytes: bytes,
    embedding_service: EmbeddingService | None = None,
    vector_store: VectorStore | None = None,
    file_id: str | None = None,
    workspace_id: str | None = None,
    collection_id: str | None = None,
    scope_type: str | None = None,
    scope_id: str | None = None,
    conversation_id: str | None = None,
    version_id: str | None = None,
    is_current_version: bool = True,
    enable_vision: bool | None = None,
    vision_provider: str | None = None,
) -> dict:
    """Run Stage 02 extraction followed by Stage 03 cleaning, chunking, embedding, and storage."""
    ingestion_result = ingest_file(
        file_name,
        file_bytes,
        enable_vision=enable_vision,
        vision_provider=vision_provider,
    )
    clean_name = ingestion_result["file_name"]
    file_type = ingestion_result["file_type"]
    resolved_file_id = file_id or (build_file_id(clean_name) if clean_name else "")
    warnings = list(ingestion_result.get("warnings") or [])

    if not ingestion_result["success"] or not ingestion_result["content_units"]:
        return {
            "success": False,
            "file_id": resolved_file_id,
            "file_name": clean_name,
            "file_type": file_type,
            "content_units_count": 0,
            "chunks_created": 0,
            "vectors_stored": 0,
            "collection_name": Config.CHROMA_COLLECTION_NAME,
            "chunk_ids": [],
            "warnings": warnings,
            "error": ingestion_result.get("error") or "No indexable content extracted.",
        }

    try:
        embedder = embedding_service or EmbeddingService()
        store = vector_store or VectorStore()
        if hasattr(embedder, "get_metadata") and hasattr(store, "ensure_embedding_compatible"):
            store.ensure_embedding_compatible(embedder.get_metadata())

        chunks = chunk_content_units(
            content_units=ingestion_result["content_units"],
            file_id=resolved_file_id,
            chunk_size=Config.CHUNK_SIZE,
            chunk_overlap=Config.CHUNK_OVERLAP,
            tokenizer=embedder.tokenizer,
            max_seq_length=embedder.max_seq_length,
            workspace_id=workspace_id,
            collection_id=collection_id,
            scope_type=scope_type,
            scope_id=scope_id,
            conversation_id=conversation_id,
            version_id=version_id,
            is_current_version=is_current_version,
        )

        if not chunks:
            return {
                "success": False,
                "file_id": resolved_file_id,
                "file_name": clean_name,
                "file_type": file_type,
                "content_units_count": len(ingestion_result["content_units"]),
                "chunks_created": 0,
                "vectors_stored": 0,
                "collection_name": store.collection_name,
                "chunk_ids": [],
                "warnings": warnings,
                "error": f"No indexable text chunks could be created from '{clean_name}'.",
            }

        embeddings = embedder.embed_texts([chunk["text"] for chunk in chunks])
        vectors_stored = store.upsert_chunks(
            chunks,
            embeddings,
            file_id=resolved_file_id,
            version_id=version_id,
        )

        return {
            "success": True,
            "file_id": resolved_file_id,
            "file_name": clean_name,
            "file_type": file_type,
            "version_id": version_id,
            "content_units_count": len(ingestion_result["content_units"]),
            "chunks_created": len(chunks),
            "vectors_stored": vectors_stored,
            "collection_name": store.collection_name,
            "chunk_ids": [chunk["id"] for chunk in chunks],
            "content_units": ingestion_result["content_units"],
            "visual_analysis": (ingestion_result.get("metadata") or {}).get(
                "visual_analysis"
            ),
            "warnings": warnings,
            "error": None,
        }
    except Exception as exc:
        return {
            "success": False,
            "file_id": resolved_file_id,
            "file_name": clean_name,
            "file_type": file_type,
            "content_units_count": len(ingestion_result["content_units"]),
            "chunks_created": 0,
            "vectors_stored": 0,
            "collection_name": Config.CHROMA_COLLECTION_NAME,
            "chunk_ids": [],
            "warnings": warnings,
            "error": str(exc),
        }
