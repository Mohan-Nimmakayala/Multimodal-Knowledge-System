from src.retrieval.retriever import build_citations


def test_groups_multiple_chunks_from_same_pdf_page_and_deduplicates_exact_text():
    chunks = [
        {
            "chunk_id": "c1",
            "file_name": "500 interview java notes.pdf",
            "file_type": "pdf",
            "page_number": 44,
            "content": "Only instance methods are permitted in interfaces.",
            "relevance_score": 0.65,
            "distance": 0.35,
        },
        {
            "chunk_id": "c2",
            "file_name": "500 interview java notes.pdf",
            "file_type": "pdf",
            "page_number": 44,
            "content": "Interface acts like a contract between two objects.",
            "relevance_score": 0.63,
            "distance": 0.37,
        },
        {
            "chunk_id": "c3",
            "file_name": "500 interview java notes.pdf",
            "file_type": "pdf",
            "page_number": 44,
            "content": "Only instance methods are permitted in interfaces.",  # exact duplicate
            "relevance_score": 0.62,
            "distance": 0.38,
        },
        {
            "chunk_id": "c4",
            "file_name": "guide.docx",
            "file_type": "docx",
            "content": "Install Python 3.12.",
            "relevance_score": 0.56,
            "distance": 0.44,
        },
        {
            "chunk_id": "c5",
            "file_name": "notice.png",
            "file_type": "png",
            "image_name": "notice.png",
            "content": "Library hours 9 AM to 6 PM.",
            "relevance_score": 0.74,
            "distance": 0.26,
        },
    ]

    citations = build_citations(chunks)
    assert len(citations) == 3

    pdf_cite = citations[0]
    assert pdf_cite["citation_id"] == "C1"
    assert pdf_cite["label"] == "500 interview java notes.pdf — Page 44"
    assert len(pdf_cite["passages"]) == 2  # duplicate text removed, distinct kept

    docx_cite = citations[1]
    assert docx_cite["label"] == "guide.docx"
    assert "page_number" not in docx_cite

    img_cite = citations[2]
    assert img_cite["label"] == "notice.png"
    assert "page_number" not in img_cite
