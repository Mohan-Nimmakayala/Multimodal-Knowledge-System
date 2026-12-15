from src.ingestion.document_structure import STRUCTURE_VERSION, make_structured_block
from src.processing.chunker import chunk_content_units


def test_large_table_splits_at_row_boundaries_and_repeats_headers():
    headers = ["ID", "Framework", "Description"]
    rows = [[str(i), f"Framework_{i}", f"Detailed description for framework number {i} in production."] for i in range(1, 25)]
    table_blk = make_structured_block(
        block_id="p1_b0",
        content_type="table",
        text="",
        block_order=0,
        extraction_method="pymupdf_table",
        page_number=2,
        section_path="Tech Stack > Frameworks",
        table_index=1,
        headers=headers,
        rows=rows,
    )
    chunks = chunk_content_units(
        [
            {
                "text": "table",
                "metadata": {
                    "file_name": "stack.pdf",
                    "file_type": "pdf",
                    "page_number": 2,
                    "structure_version": STRUCTURE_VERSION,
                    "structured_blocks": [table_blk],
                },
            }
        ],
        file_id="doc_tbl",
        chunk_size=60,
        chunk_overlap=10,
    )
    assert len(chunks) > 1
    for ch in chunks:
        assert "Columns: ID | Framework | Description" in ch["text"]
        assert ch["metadata"]["content_type"] == "table"
        assert ch["metadata"]["page_number"] == 2
        assert ch["metadata"]["table_index"] == 1
        assert ch["metadata"]["row_start"] <= ch["metadata"]["row_end"]
        assert "Page 2, Section: Tech Stack > Frameworks, Table 1" in ch["metadata"]["citation_location"]


def test_section_aware_grouping_and_code_indentation_preserved():
    blocks = [
        make_structured_block(
            block_id="b0",
            content_type="paragraph",
            text="Section A explains caching.",
            block_order=0,
            extraction_method="txt_plain",
            section_path="Architecture > Caching",
        ),
        make_structured_block(
            block_id="b1",
            content_type="paragraph",
            text="Section B explains queues.",
            block_order=1,
            extraction_method="txt_plain",
            section_path="Architecture > Queues",
        ),
        make_structured_block(
            block_id="b2",
            content_type="code",
            text="def helper(x):\n    return x + 1",
            block_order=2,
            extraction_method="txt_fenced_code",
            section_path="Architecture > Queues",
        ),
    ]
    chunks = chunk_content_units(
        [
            {
                "text": "body",
                "metadata": {
                    "file_name": "arch.txt",
                    "file_type": "txt",
                    "structure_version": STRUCTURE_VERSION,
                    "structured_blocks": blocks,
                },
            }
        ],
        file_id="doc_sec",
        chunk_size=180,
        chunk_overlap=30,
    )
    assert len(chunks) == 3
    assert "[Section: Architecture > Caching]" in chunks[0]["text"]
    assert "[Section: Architecture > Queues]" in chunks[1]["text"]
    assert chunks[2]["metadata"]["content_type"] == "code"
    assert "    return x + 1" in chunks[2]["text"]
