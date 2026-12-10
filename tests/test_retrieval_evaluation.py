import json
from pathlib import Path

import pytest

from config import Config
from src.indexing.embedding_service import EmbeddingService
from src.indexing.vector_store import VectorStore
from src.retrieval.retriever import retrieve_relevant_chunks
from src.services.knowledge_service import index_file

SAMPLE_DIR = Path(__file__).resolve().parent.parent / "sample_data"
EVAL_DATASET_PATH = (
    Path(__file__).resolve().parent / "fixtures" / "retrieval_eval_dataset.json"
)


@pytest.fixture(scope="module")
def shared_embedder():
    return EmbeddingService()


@pytest.fixture(scope="module")
def eval_store(tmp_path_factory, shared_embedder):
    db_dir = tmp_path_factory.mktemp("eval_chroma")
    store = VectorStore(persist_dir=db_dir, collection_name="eval_col")
    for fname in (
        "sample_policy.pdf",
        "sample_guide.docx",
        "sample_notes.txt",
        "sample_notice.png",
        "sample_notice.jpg",
    ):
        res = index_file(
            fname,
            (SAMPLE_DIR / fname).read_bytes(),
            embedding_service=shared_embedder,
            vector_store=store,
        )
        assert res["success"] is True
    return store


def _matches_expected(result: dict, expected: dict) -> bool:
    if result.get("file_name") != expected.get("file_name"):
        return False
    if "page_number" in expected:
        return result.get("page_number") == expected["page_number"]
    return True


def test_retrieval_evaluation_metrics_and_threshold(shared_embedder, eval_store):
    dataset = json.loads(EVAL_DATASET_PATH.read_text(encoding="utf-8"))
    answerable = [
        q
        for q in dataset
        if q["category"]
        in ("answerable_direct", "answerable_paraphrased", "multi_document")
    ]
    unsupported = [q for q in dataset if q["category"] == "unsupported"]

    hits = 0
    precision_sum = 0.0
    recall_sum = 0.0
    mrr_sum = 0.0

    for item in answerable:
        res = retrieve_relevant_chunks(
            item["question"],
            embedding_service=shared_embedder,
            vector_store=eval_store,
            top_k=Config.RETRIEVAL_TOP_K,
            min_relevance_score=Config.MIN_RELEVANCE_SCORE,
        )
        assert res["success"] is True
        results = res["results"]
        expected_sources = item["expected_sources"]

        matched_expected = 0
        for exp in expected_sources:
            if any(_matches_expected(r, exp) for r in results):
                matched_expected += 1

        if matched_expected > 0:
            hits += 1

        relevant_retrieved = sum(
            1 for r in results if any(_matches_expected(r, exp) for exp in expected_sources)
        )
        precision_sum += relevant_retrieved / len(results) if results else 0.0
        recall_sum += matched_expected / len(expected_sources)

        rr = 0.0
        for rank, r in enumerate(results, start=1):
            if any(_matches_expected(r, exp) for exp in expected_sources):
                rr = 1.0 / rank
                break
        mrr_sum += rr

        # Every expected source should be retrieved in top-k for this synthetic set
        assert matched_expected == len(expected_sources), (
            f"{item['id']} missed expected sources: {item['expected_sources']} vs "
            f"{[(r['file_name'], r.get('page_number'), r['relevance_score']) for r in results]}"
        )

    hit_at_k = hits / len(answerable)
    mrr = mrr_sum / len(answerable)
    recall_at_k = recall_sum / len(answerable)

    assert hit_at_k == 1.0
    assert recall_at_k == 1.0
    assert mrr >= 0.9

    # Unsupported questions must have zero false positives above threshold
    for item in unsupported:
        res = retrieve_relevant_chunks(
            item["question"],
            embedding_service=shared_embedder,
            vector_store=eval_store,
            top_k=Config.RETRIEVAL_TOP_K,
            min_relevance_score=Config.MIN_RELEVANCE_SCORE,
        )
        assert res["success"] is True
        assert res["results"] == [], f"{item['id']} false positive: {res['results']}"
