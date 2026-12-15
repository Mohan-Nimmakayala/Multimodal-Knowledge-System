from src.retrieval.reranker import CrossEncoderReranker, extract_technical_identifiers


class _MockCrossEncoder:
    def __init__(self, scores_by_text: dict[str, float]):
        self.scores_by_text = scores_by_text
        self.calls = 0

    def predict(self, pairs, batch_size=16):
        self.calls += 1
        return [self.scores_by_text.get(passage, 0.0) for _, passage in pairs]


def test_reranker_reorders_candidates_and_preserves_metadata():
    candidates = [
        {
            "chunk_id": "c1",
            "file_id": "f1",
            "file_name": "notes.pdf",
            "file_type": "pdf",
            "page_number": 10,
            "content": "General overview of collections.",
            "dense_rank": 1,
            "dense_similarity": 0.72,
            "bm25_rank": 2,
            "bm25_score": 3.1,
            "rrf_score": 0.031,
            "retrieval_methods": ["dense", "bm25"],
            "final_rank": 1,
        },
        {
            "chunk_id": "c2",
            "file_id": "f1",
            "file_name": "notes.pdf",
            "file_type": "pdf",
            "page_number": 44,
            "content": "Abstract classes can have constructors while interfaces define contracts.",
            "dense_rank": 3,
            "dense_similarity": 0.65,
            "bm25_rank": 1,
            "bm25_score": 5.4,
            "rrf_score": 0.029,
            "retrieval_methods": ["dense", "bm25"],
            "final_rank": 2,
        },
    ]
    mock_model = _MockCrossEncoder(
        {
            "General overview of collections.": 0.15,
            "Abstract classes can have constructors while interfaces define contracts.": 4.82,
        }
    )
    reranker = CrossEncoderReranker(model_loader=lambda m, l: mock_model)
    out = reranker.rerank(
        "Give me the differences between abstract classes and interfaces.",
        candidates,
        top_k=2,
    )

    assert out["success"] is True
    assert out["reranked"] is True
    assert out["reranker_status"] == "applied"
    assert len(out["results"]) == 2
    top = out["results"][0]
    assert top["chunk_id"] == "c2"
    assert top["final_rank"] == 1
    assert top["reranked_final_rank"] == 1
    assert top["pre_rerank_rank"] == 2
    assert top["reranker_score"] == 4.82
    assert top["page_number"] == 44
    assert top["rrf_score"] == 0.029
    assert top["dense_rank"] == 3
    assert top["bm25_rank"] == 1


def test_reranker_deterministic_tie_breaking():
    candidates = [
        {"chunk_id": "b_chunk", "content": "same", "rrf_score": 0.02, "final_rank": 1},
        {"chunk_id": "a_chunk", "content": "same", "rrf_score": 0.02, "final_rank": 2},
    ]
    mock_model = _MockCrossEncoder({"same": 1.0})
    reranker = CrossEncoderReranker(model_loader=lambda m, l: mock_model)
    out = reranker.rerank("test query", candidates, top_k=2)

    assert [r["chunk_id"] for r in out["results"]] == ["a_chunk", "b_chunk"]


def test_reranker_protects_exact_identifier_match():
    candidates = [
        {"chunk_id": "c1", "content": "Java exceptions overview.", "final_rank": 1},
        {"chunk_id": "c2", "content": "Checked vs unchecked exceptions.", "final_rank": 2},
        {"chunk_id": "c3", "content": "ConcurrentModificationException occurs when modifying while iterating.", "final_rank": 3},
    ]
    mock_model = _MockCrossEncoder(
        {
            "Java exceptions overview.": 3.0,
            "Checked vs unchecked exceptions.": 2.5,
            "ConcurrentModificationException occurs when modifying while iterating.": 1.0,
        }
    )
    reranker = CrossEncoderReranker(model_loader=lambda m, l: mock_model)
    out = reranker.rerank("What causes ConcurrentModificationException?", candidates, top_k=2)

    ids = [r["chunk_id"] for r in out["results"]]
    assert "c3" in ids
    promoted = [r for r in out["results"] if r["chunk_id"] == "c3"][0]
    assert promoted["exact_identifier_match"] is True
    assert promoted["exact_identifier_protected"] is True


def test_reranker_fallback_on_model_error():
    candidates = [
        {"chunk_id": "c1", "content": "First RRF item", "rrf_score": 0.03, "final_rank": 1},
        {"chunk_id": "c2", "content": "Second RRF item", "rrf_score": 0.02, "final_rank": 2},
    ]

    def _broken_loader(model_id, max_length):
        raise RuntimeError("offline model unavailable")

    reranker = CrossEncoderReranker(model_loader=_broken_loader)
    out = reranker.rerank("any question", candidates, top_k=2)

    assert out["success"] is False
    assert out["reranked"] is False
    assert out["reranker_status"] == "fallback"
    assert "offline model unavailable" in (out["error"] or "")
    assert [r["chunk_id"] for r in out["results"]] == ["c1", "c2"]
    assert out["results"][0]["reranker_score"] is None


def test_extract_technical_identifiers():
    idents = extract_technical_identifiers(
        "What does question 224 say about ConcurrentModificationException and java.util.Map getOrDefault?"
    )
    assert "ConcurrentModificationException" in idents
    assert "java.util.Map" in idents
    assert "getOrDefault" in idents
    assert "224" in idents
