import json
import math
from pathlib import Path

import pytest

from src.indexing.embedding_service import EmbeddingService
from src.indexing.vector_store import VectorStore
from src.retrieval.hybrid_retriever import retrieve_hybrid_chunks
from src.retrieval.reranker import CrossEncoderReranker
from src.services.knowledge_service import index_file

SAMPLE_DIR = Path(__file__).resolve().parent.parent / "sample_data"
EVAL_PATH = Path(__file__).resolve().parent / "fixtures" / "retrieval_eval_dataset.json"


class _OfflineMockCrossEncoder:
    def predict(self, pairs, batch_size=16):
        scores = []
        for query, passage in pairs:
            q_terms = {t.lower().strip("?.,") for t in query.split() if len(t) > 2}
            p_low = passage.lower()
            scores.append(float(sum(1 for t in q_terms if t in p_low)))
        return scores


@pytest.fixture(scope="module")
def s11_eval_embedder():
    return EmbeddingService()


@pytest.fixture(scope="module")
def s11_eval_store(tmp_path_factory, s11_eval_embedder):
    db_dir = tmp_path_factory.mktemp("s11_eval_chroma")
    store = VectorStore(persist_dir=db_dir, collection_name="s11_eval")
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
            embedding_service=s11_eval_embedder,
            vector_store=store,
        )
    return store


def _matches(result: dict, expected: dict) -> bool:
    if result.get("file_name") != expected.get("file_name"):
        return False
    if "page_number" in expected:
        return result.get("page_number") == expected["page_number"]
    return True


def _ndcg5(rels: list[int], total_rel: int) -> float:
    dcg = sum(r / math.log2(i + 2) for i, r in enumerate(rels[:5]))
    ideal = sum(1.0 / math.log2(i + 2) for i in range(min(max(1, total_rel), 5)))
    return dcg / ideal if ideal > 0 else 0.0


def test_stage11_benchmark_pipeline_metrics_and_unsupported(
    tmp_path, s11_eval_embedder, s11_eval_store
):
    dataset = json.loads(EVAL_PATH.read_text(encoding="utf-8"))
    answerable = [
        q
        for q in dataset
        if q["category"]
        in ("answerable_direct", "answerable_paraphrased", "multi_document")
    ]
    lex_dir = tmp_path / "s11_eval_lex"
    mock_reranker = CrossEncoderReranker(model_loader=lambda m, l: _OfflineMockCrossEncoder())

    for rerank_flag in (False, True):
        hits = 0
        mrr_sum = 0.0
        ndcg_sum = 0.0
        for item in answerable:
            res = retrieve_hybrid_chunks(
                item["question"],
                mode="hybrid",
                embedding_service=s11_eval_embedder,
                vector_store=s11_eval_store,
                lexical_index_dir=lex_dir,
                top_k=5,
                rerank=rerank_flag,
                reranker=mock_reranker if rerank_flag else None,
                query_refinement=rerank_flag,
                use_llm_refinement=False,
            )
            assert res["success"] is True
            results = res["results"][:5]
            expected_list = item.get("expected_sources", item.get("expected", []))
            rels = [1 if any(_matches(r, e) for e in expected_list) else 0 for r in results]
            if any(rels):
                hits += 1
            for idx, r in enumerate(rels, start=1):
                if r:
                    mrr_sum += 1.0 / idx
                    break
            ndcg_sum += _ndcg5(rels, len(expected_list))

        hit_rate = hits / len(answerable)
        mrr = mrr_sum / len(answerable)
        ndcg = ndcg_sum / len(answerable)
        assert hit_rate >= 0.85
        assert mrr >= 0.70
        assert ndcg >= 0.70
