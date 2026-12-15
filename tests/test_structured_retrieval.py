import json
from pathlib import Path

import pytest

from src.indexing.embedding_service import EmbeddingService
from src.indexing.vector_store import VectorStore
from src.retrieval.hybrid_retriever import retrieve_hybrid_chunks
from src.retrieval.reranker import CrossEncoderReranker
from src.retrieval.retriever import build_citations
from src.services.knowledge_service import index_file
from tests.test_docx_structure_extraction import _build_structured_docx
from tests.test_pdf_structure_extraction import _build_structured_pdf
from tests.test_txt_structure_extraction import STRUCTURED_TXT

EVAL_PATH = Path(__file__).resolve().parent / "fixtures" / "stage12_structured_eval_dataset.json"


class _MockOverlapReranker:
    def predict(self, pairs, batch_size=16):
        scores = []
        for q, p in pairs:
            q_terms = {t.lower().strip("?.,") for t in q.split() if len(t) > 2}
            p_low = p.lower()
            scores.append(float(sum(1 for t in q_terms if t in p_low)))
        return scores


@pytest.fixture(scope="module")
def s12_ret_embedder():
    return EmbeddingService()


@pytest.fixture(scope="module")
def s12_ret_store(tmp_path_factory, s12_ret_embedder):
    db_dir = tmp_path_factory.mktemp("s12_ret_chroma")
    store = VectorStore(persist_dir=db_dir, collection_name="s12_ret")
    index_file("structured_guide.pdf", _build_structured_pdf(), embedding_service=s12_ret_embedder, vector_store=store)
    index_file("structured_specs.docx", _build_structured_docx(), embedding_service=s12_ret_embedder, vector_store=store)
    index_file("structured_notes.txt", STRUCTURED_TXT.encode("utf-8"), embedding_service=s12_ret_embedder, vector_store=store)
    return store


def test_structured_eval_dataset_retrieval_and_citations(tmp_path, s12_ret_embedder, s12_ret_store):
    dataset = json.loads(EVAL_PATH.read_text(encoding="utf-8"))
    lex_dir = tmp_path / "s12_ret_lex"
    mock_reranker = CrossEncoderReranker(model_loader=lambda m, l: _MockOverlapReranker())

    hits = 0
    for item in dataset:
        res = retrieve_hybrid_chunks(
            item["question"],
            mode="hybrid",
            embedding_service=s12_ret_embedder,
            vector_store=s12_ret_store,
            lexical_index_dir=lex_dir,
            top_k=5,
            rerank=True,
            reranker=mock_reranker,
            query_refinement=False,
        )
        assert res["success"] is True
        results = res["results"]
        matched = [r for r in results if r.get("file_name") == item["expected_file"]]
        if "expected_page" in item:
            matched = [r for r in matched if r.get("page_number") == item["expected_page"]]
        assert matched, f"Failed {item['id']}: {item['question']}"
        hits += 1

        # Verify citations preserve Stage 12 metadata without inventing DOCX pages
        cites = build_citations(results)
        assert cites
        for c in cites:
            if c["file_type"] == "docx":
                assert "page_number" not in c

    assert hits == len(dataset)
