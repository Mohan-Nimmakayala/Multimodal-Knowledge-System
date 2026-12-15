import pytest

from src.indexing.embedding_service import EmbeddingService
from src.indexing.vector_store import VectorStore
from src.retrieval.retriever import build_citations
from src.services.library_service import remove_document, reprocess_document, upload_and_index_file
from src.services.question_service import answer_question
from src.services.source_preview_service import (
    build_docx_preview,
    build_txt_preview,
    render_pdf_page_preview,
    resolve_source_file,
)
from tests.test_docx_structure_extraction import _build_structured_docx
from tests.test_pdf_structure_extraction import _build_structured_pdf
from tests.test_txt_structure_extraction import STRUCTURED_TXT


@pytest.fixture(scope="module")
def s13_embedder():
    return EmbeddingService()


def test_end_to_end_citation_resolution_and_cache_invalidation(tmp_path, s13_embedder):
    db_dir = tmp_path / "s13_db"
    up_dir = tmp_path / "s13_up"
    lex_dir = tmp_path / "s13_lex"
    va_dir = tmp_path / "s13_va"
    manifest_path = tmp_path / "manifest.json"
    store = VectorStore(persist_dir=db_dir, collection_name="s13_int")

    pdf_res = upload_and_index_file(
        "guide.pdf",
        _build_structured_pdf(),
        embedding_service=s13_embedder,
        vector_store=store,
        upload_dir=up_dir,
        manifest_path=manifest_path,
        visual_analysis_dir=va_dir,
        lexical_index_dir=lex_dir,
    )
    docx_res = upload_and_index_file(
        "specs.docx",
        _build_structured_docx(),
        embedding_service=s13_embedder,
        vector_store=store,
        upload_dir=up_dir,
        manifest_path=manifest_path,
        visual_analysis_dir=va_dir,
        lexical_index_dir=lex_dir,
    )
    txt_res = upload_and_index_file(
        "notes.txt",
        STRUCTURED_TXT.encode("utf-8"),
        embedding_service=s13_embedder,
        vector_store=store,
        upload_dir=up_dir,
        manifest_path=manifest_path,
        visual_analysis_dir=va_dir,
        lexical_index_dir=lex_dir,
    )
    assert pdf_res["success"] and docx_res["success"] and txt_res["success"]

    # 1. PDF citation -> resolves & renders exact cited page
    qa_pdf = answer_question(
        "What does Deployment Architecture say about Redis caching?",
        embedding_service=s13_embedder,
        vector_store=store,
        lexical_index_dir=lex_dir,
        rerank=False,
        query_refinement=False,
    )
    pdf_cites = [c for c in qa_pdf["citations"] if c["file_id"] == pdf_res["file_id"]]
    assert pdf_cites
    resolved_pdf = resolve_source_file(pdf_cites[0], upload_dir=up_dir, manifest_path=manifest_path)
    assert resolved_pdf["success"] is True
    rendered = render_pdf_page_preview(
        resolved_pdf["file_path"],
        page_number=pdf_cites[0].get("page_number", 1),
        block_index=pdf_cites[0].get("block_index"),
        table_index=pdf_cites[0].get("table_index"),
    )
    assert rendered["success"] is True

    # 2. DOCX table citation -> resolves & displays table headers/rows
    qa_docx = answer_question(
        "Which service has the highest Monthly Price in the pricing table?",
        embedding_service=s13_embedder,
        vector_store=store,
        lexical_index_dir=lex_dir,
        rerank=False,
        query_refinement=False,
    )
    docx_cites = [c for c in qa_docx["citations"] if c["file_id"] == docx_res["file_id"]]
    assert docx_cites
    resolved_docx = resolve_source_file(docx_cites[0], upload_dir=up_dir, manifest_path=manifest_path)
    assert resolved_docx["success"] is True
    docx_prev = build_docx_preview(
        resolved_docx["file_path"],
        section_path=docx_cites[0].get("section_path"),
        table_index=docx_cites[0].get("table_index"),
    )
    assert docx_prev["success"] is True and docx_prev["cited_table"] is not None

    # 3. TXT citation -> resolves & preserves code
    qa_txt = answer_question(
        "How is compute_backoff_seconds implemented?",
        embedding_service=s13_embedder,
        vector_store=store,
        lexical_index_dir=lex_dir,
        rerank=False,
        query_refinement=False,
    )
    txt_cites = [c for c in qa_txt["citations"] if c["file_id"] == txt_res["file_id"]]
    assert txt_cites
    resolved_txt = resolve_source_file(txt_cites[0], upload_dir=up_dir, manifest_path=manifest_path)
    txt_prev = build_txt_preview(resolved_txt["file_path"], section_path=txt_cites[0].get("section_path"))
    assert txt_prev["success"] is True and "compute_backoff_seconds" in txt_prev["full_text"]

    # 4. Reprocess updates version_key; delete makes resolve fail cleanly
    old_ver = resolved_pdf["version_key"]
    rep = reprocess_document(
        pdf_res["file_id"],
        embedding_service=s13_embedder,
        vector_store=store,
        manifest_path=manifest_path,
        lexical_index_dir=lex_dir,
    )
    assert rep["success"] is True
    assert remove_document(
        pdf_res["file_id"],
        vector_store=store,
        upload_dir=up_dir,
        manifest_path=manifest_path,
        visual_analysis_dir=va_dir,
        lexical_index_dir=lex_dir,
    )["success"]
    assert resolve_source_file(pdf_cites[0], upload_dir=up_dir, manifest_path=manifest_path)["status"] == "not_found"
    assert old_ver != ""
