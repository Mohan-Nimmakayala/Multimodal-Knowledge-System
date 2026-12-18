import json

from src.indexing.embedding_service import EmbeddingService
from src.indexing.vector_store import VectorStore
from src.services.document_classification_service import (
    classify_and_store_suggestion,
    classify_document_with_gemini,
    save_classification_review,
)
from src.services.library_service import upload_and_index_file


def test_classification_validation_fallback_and_human_review(tmp_path):
    m_path = tmp_path / "lib.json"
    w_path = tmp_path / "ws.json"
    up_dir = tmp_path / "uploads"
    va_dir = tmp_path / "va"
    lex_dir = tmp_path / "lex"
    store = VectorStore(persist_dir=tmp_path / "chroma", collection_name="cls_test")
    embedder = EmbeddingService()

    up = upload_and_index_file(
        "guide.txt",
        b"Spring Boot REST API architecture and Java dependency injection.",
        embedding_service=embedder,
        vector_store=store,
        upload_dir=up_dir,
        manifest_path=m_path,
        visual_analysis_dir=va_dir,
        lexical_index_dir=lex_dir,
        workspace_manifest_path=w_path,
    )
    fid = up["file_id"]

    # 1. Valid JSON filters generic filler tags and deduplicates
    res_ok = classify_document_with_gemini(
        "guide.txt",
        [{"text": "Spring Boot REST API architecture and Java dependency injection."}],
        llm_caller=lambda ex: {
            "document_type": "Technical documentation",
            "topics": ["Java", "Spring Boot", "java"],
            "tags": ["document", "java", "spring-boot", "information"],
            "rationale": "Explains Spring Boot and Java.",
        },
    )
    assert res_ok["success"] is True
    assert res_ok["topics"] == ["Java", "Spring Boot"]
    assert res_ok["tags"] == ["java", "spring-boot"]

    # 2. Malformed JSON & provider failure fall back gracefully
    res_bad = classify_document_with_gemini(
        "guide.txt",
        [{"text": "Spring Boot REST API architecture."}],
        llm_caller=lambda ex: "{bad json",
    )
    assert res_bad["success"] is False

    # 3. Store AI suggestion -> user confirms -> subsequent AI rerun does NOT overwrite
    classify_and_store_suggestion(
        fid,
        [{"text": "Spring Boot REST API architecture."}],
        manifest_path=m_path,
        vector_store=store,
        llm_caller=lambda ex: {
            "document_type": "Technical documentation",
            "topics": ["Java"],
            "tags": ["java"],
            "rationale": "Java guide.",
        },
    )
    save_classification_review(
        fid,
        action="edit",
        document_type="Reference material",
        topics=["Backend", "Java"],
        tags=["api", "backend"],
        manifest_path=m_path,
        vector_store=store,
        lexical_index_dir=lex_dir,
    )
    rerun = classify_and_store_suggestion(
        fid,
        [{"text": "Different suggestion"}],
        manifest_path=m_path,
        vector_store=store,
        llm_caller=lambda ex: {
            "document_type": "Report",
            "topics": ["Finance"],
            "tags": ["finance"],
            "rationale": "Should not overwrite.",
        },
    )
    assert rerun["skipped"] is True

    manifest = json.loads(m_path.read_text(encoding="utf-8"))
    assert manifest["documents"][fid]["classification"]["document_type"] == "Reference material"
    assert manifest["documents"][fid]["workspace_id"] == up["workspace_id"]
    assert manifest["documents"][fid]["scope_type"] == up["scope_type"]
    assert manifest["documents"][fid]["scope_id"] == up["scope_id"]
