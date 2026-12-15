import json
from pathlib import Path

import pytest

from config import Config
from src.indexing.embedding_service import EmbeddingService
from src.indexing.vector_store import VectorStore
from src.retrieval.hybrid_retriever import retrieve_hybrid_chunks
from src.services.knowledge_service import index_file

SAMPLE_DIR = Path(__file__).resolve().parent.parent / "sample_data"
EVAL_PATH = (
    Path(__file__).resolve().parent / "fixtures" / "retrieval_eval_dataset.json"
)


@pytest.fixture(scope="module")
def shared_embedder():
    return EmbeddingService()


@pytest.fixture(scope="module")
def sample_store(tmp_path_factory, shared_embedder):
    db_dir = tmp_path_factory.mktemp("hyb_eval_chroma")
    store = VectorStore(persist_dir=db_dir, collection_name="hyb_eval")
    for fname in (
        "sample_policy.pdf",
        "sample_guide.docx",
        "sample_notes.txt",
        "sample_notice.png",
        "sample_notice.jpg",
    ):
        index_file(
            fname,
            (SAMPLE_DIR / fname).read_bytes(),
            embedding_service=shared_embedder,
            vector_store=store,
        )
    return store


def _matches(result: dict, expected: dict) -> bool:
    if result.get("file_name") != expected.get("file_name"):
        return False
    if "page_number" in expected:
        return result.get("page_number") == expected["page_number"]
    return True


def test_benchmark_dense_bm25_hybrid_on_synthetic_eval_set(
    tmp_path, shared_embedder, sample_store
):
    dataset = json.loads(EVAL_PATH.read_text(encoding="utf-8"))
    answerable = [
        q
        for q in dataset
        if q["category"]
        in ("answerable_direct", "answerable_paraphrased", "multi_document")
    ]
    unsupported = [q for q in dataset if q["category"] == "unsupported"]
    lex_dir = tmp_path / "eval_lex"

    metrics = {}
    for mode in ("dense", "bm25", "hybrid"):
        hits = 0
        mrr_sum = 0.0
        for item in answerable:
            res = retrieve_hybrid_chunks(
                item["question"],
                mode=mode,
                embedding_service=shared_embedder,
                vector_store=sample_store,
                lexical_index_dir=lex_dir,
                top_k=Config.HYBRID_FINAL_TOP_K,
            )
            assert res["success"] is True
            results = res["results"]
            exps = item["expected_sources"]
            if any(_matches(r, e) for r in results for e in exps):
                hits += 1
            rr = next(
                (
                    1.0 / rank
                    for rank, r in enumerate(results, start=1)
                    if any(_matches(r, e) for e in exps)
                ),
                0.0,
            )
            mrr_sum += rr

        metrics[mode] = {
            "hit_at_5": hits / len(answerable),
            "mrr": mrr_sum / len(answerable),
        }

    # Hybrid must preserve 100% Hit@5 and high MRR on the synthetic set
    assert metrics["hybrid"]["hit_at_5"] == 1.0
    assert metrics["hybrid"]["mrr"] >= metrics["dense"]["mrr"] - 0.05

    # Verify unsupported queries in dense mode remain 0 false positives
    for item in unsupported:
        d_res = retrieve_hybrid_chunks(
            item["question"],
            mode="dense",
            embedding_service=shared_embedder,
            vector_store=sample_store,
            lexical_index_dir=lex_dir,
        )
        assert d_res["results"] == []
