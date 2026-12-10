from src.processing.chunker import chunk_content_units


def test_short_text_produces_single_chunk():
    units = [
        {
            "text": "Short policy statement with clear facts.",
            "metadata": {"file_name": "notes.txt", "file_type": "txt"},
        }
    ]
    chunks = chunk_content_units(units, chunk_size=180, chunk_overlap=30)
    assert len(chunks) == 1
    assert chunks[0]["text"] == "Short policy statement with clear facts."
    assert chunks[0]["metadata"]["chunk_index"] == 0
    assert "page_number" not in chunks[0]["metadata"]


def test_long_text_produces_ordered_overlapping_chunks():
    sentences = [
        f"Sentence number {i} documents requirement code REQ-{i:03d} for verification."
        for i in range(1, 35)
    ]
    long_text = " ".join(sentences)
    units = [
        {
            "text": long_text,
            "metadata": {"file_name": "guide.docx", "file_type": "docx"},
        }
    ]

    chunks = chunk_content_units(units, chunk_size=60, chunk_overlap=15)
    assert len(chunks) > 2
    assert all(c["text"].strip() for c in chunks)
    assert [c["metadata"]["chunk_index"] for c in chunks] == list(range(len(chunks)))
    assert all("page_number" not in c["metadata"] for c in chunks)

    # Verify consecutive chunks share overlapping content
    first_tail = chunks[0]["text"].split()[-5:]
    assert any(word in chunks[1]["text"] for word in first_tail)


def test_pdf_pages_are_never_combined_and_preserve_page_numbers():
    units = [
        {
            "text": "Alpha policy requirement on page one.",
            "metadata": {"file_name": "policy.pdf", "file_type": "pdf", "page_number": 1},
        },
        {
            "text": "Beta deadline requirement on page two.",
            "metadata": {"file_name": "policy.pdf", "file_type": "pdf", "page_number": 2},
        },
    ]

    chunks = chunk_content_units(units, chunk_size=180, chunk_overlap=30)
    assert len(chunks) == 2
    assert chunks[0]["metadata"]["page_number"] == 1
    assert "Alpha" in chunks[0]["text"]
    assert "Beta" not in chunks[0]["text"]

    assert chunks[1]["metadata"]["page_number"] == 2
    assert "Beta" in chunks[1]["text"]
    assert "Alpha" not in chunks[1]["text"]


def test_image_metadata_survives_without_page_number():
    units = [
        {
            "text": "OFFICE NOTICE: LIBRARY HOURS",
            "metadata": {
                "file_name": "notice.png",
                "file_type": "png",
                "image_name": "notice.png",
            },
        }
    ]
    chunks = chunk_content_units(units, chunk_size=180, chunk_overlap=30)
    assert len(chunks) == 1
    meta = chunks[0]["metadata"]
    assert meta["file_name"] == "notice.png"
    assert meta["image_name"] == "notice.png"
    assert meta["source_type"] == "image_ocr"
    assert "page_number" not in meta


def test_empty_or_whitespace_units_produce_no_chunks():
    units = [
        {"text": "   \n\n  ", "metadata": {"file_name": "empty.txt", "file_type": "txt"}}
    ]
    assert chunk_content_units(units) == []
