from src.ingestion.document_structure import (
    STRUCTURE_VERSION,
    VALID_CONTENT_TYPES,
    build_section_path,
    format_table_block_text,
    format_table_row_text,
    make_structured_block,
    update_heading_stack,
)


def test_heading_stack_and_section_path():
    stack = []
    stack = update_heading_stack(stack, 1, "Chapter 3")
    stack = update_heading_stack(stack, 2, "Retrieval")
    stack = update_heading_stack(stack, 3, "Hybrid Search")
    assert build_section_path(stack) == "Chapter 3 > Retrieval > Hybrid Search"

    stack = update_heading_stack(stack, 2, "Reranking")
    assert build_section_path(stack) == "Chapter 3 > Reranking"


def test_table_formatting_preserves_headers_and_rows():
    headers = ["Framework", "Language", "Primary use"]
    rows = [["Spring Boot", "Java", "Backend application development"]]
    row_text = format_table_row_text(headers, rows[0])
    assert "Framework: Spring Boot" in row_text
    assert "Language: Java" in row_text
    assert "Primary use: Backend application development" in row_text

    full = format_table_block_text(headers, rows, title="Frameworks")
    assert "Table: Frameworks" in full
    assert "Columns: Framework | Language | Primary use" in full
    assert "Row 1:" in full


def test_make_structured_block_serializable_and_clean():
    blk = make_structured_block(
        block_id="p1_b0",
        content_type="table",
        text="Columns: A | B\nRow 1: A: 1 | B: 2",
        block_order=0,
        extraction_method="pymupdf_table",
        page_number=1,
        section_path="Intro",
        table_index=1,
        headers=["A", "B"],
        rows=[["1", "2"]],
    )
    assert blk["content_type"] in VALID_CONTENT_TYPES
    assert blk["page_number"] == 1
    assert blk["table_index"] == 1
    assert "heading_level" not in blk
    assert STRUCTURE_VERSION == "stage12_v1"
