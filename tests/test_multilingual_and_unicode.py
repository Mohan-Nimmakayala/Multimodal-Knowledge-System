from unittest.mock import patch

import numpy as np

from src.indexing.multilingual_embedding_service import (
    MultilingualEmbeddingService,
    format_passage_for_model,
    format_query_for_model,
)
from src.indexing.multilingual_vector_store import (
    MultilingualVectorStore,
    build_multilingual_batch,
    inspect_multilingual_index,
    retrieve_multilingual_chunks,
)
from src.indexing.vector_store import VectorStore
from src.ingestion.image_ocr import resolve_ocr_languages
from src.retrieval.lexical_retriever import tokenize_for_bm25
from src.services.language_service import detect_query_language


class _FakeE5Model:
    max_seq_length = 512

    def get_sentence_embedding_dimension(self):
        return 4

    def encode(self, texts, **_kwargs):
        vecs = []
        for t in texts:
            if "ArrayList" in t or "जावा" in t or "జావాలో" in t or "ஜாவாவில்" in t:
                vecs.append([1.0, 0.0, 0.0, 0.0])
            else:
                vecs.append([0.0, 1.0, 0.0, 0.0])
        return np.asarray(vecs, dtype=np.float32)


def test_multilingual_e5_prefixes_and_unicode_bm25():
    assert format_query_for_model("hello", "intfloat/multilingual-e5-small") == "query: hello"
    assert format_passage_for_model("doc", "intfloat/multilingual-e5-small") == "passage: doc"

    toks_hi = tokenize_for_bm25("जावा में java.util.Map और getOrDefault")
    assert "जावा" in toks_hi
    assert "java.util.map" in toks_hi
    assert "getordefault" in toks_hi

    toks_te = tokenize_for_bm25("నాలెడ్జ్ గ్రాఫ్ KnowledgeGraph")
    assert "నాలెడ్జ్" in toks_te
    assert "knowledgegraph" in toks_te

    toks_ta = tokenize_for_bm25("தனிப்பட்ட ஆவணங்கள்")
    assert "தனிப்பட்ட" in toks_ta


def test_language_detection_and_ocr_pack_filtering():
    assert detect_query_language("What is Graph RAG?")["language_code"] == "en"
    assert detect_query_language("जावा में ArrayList क्या है?")["language_code"] == "hi"
    assert detect_query_language("నాలెడ్జ్ గ్రాఫ్ ఏమి చేస్తుంది?")["language_code"] == "te"
    assert detect_query_language("தனிப்பட்ட ஆவணங்களை எவ்வாறு சேமிப்பது?")["language_code"] == "ta"
    # Conservative Devanagari without Hindi markers
    assert detect_query_language("नमस्कार मित्र")["language_code"] == "script_devanagari"
    assert detect_query_language("Explain RAG in Hindi")["response_language_code"] == "hi"

    with patch("src.ingestion.image_ocr.pytesseract.get_languages", return_value=["eng", "osd"]):
        lang_str, warnings = resolve_ocr_languages("eng+hin+tel+tam")
        assert lang_str == "eng"
        assert any("hin" in w and "tel" in w and "tam" in w for w in warnings)


def test_multilingual_index_incremental_lifecycle_and_resolution(tmp_path):
    auth = VectorStore(persist_dir=tmp_path / "chroma")
    ml = MultilingualVectorStore(persist_dir=tmp_path / "chroma")
    emb = MultilingualEmbeddingService(
        model_name="intfloat/multilingual-e5-small",
        model_loader=lambda _m, _d: _FakeE5Model(),
    )

    chunks = [
        {"id": "c1", "text": "ArrayList implements List in Java.", "metadata": {"chunk_id": "c1", "file_id": "f1", "version_id": "v1", "file_name": "java.txt", "file_type": "txt", "workspace_id": "ws_1", "collection_id": "col_1", "is_current_version": True, "chunk_index": 0, "unit_index": 0}},
        {"id": "c_hist", "text": "Historical ArrayList v0.", "metadata": {"chunk_id": "c_hist", "file_id": "f1", "version_id": "v0", "file_name": "java.txt", "file_type": "txt", "workspace_id": "ws_1", "collection_id": "col_1", "is_current_version": False, "chunk_index": 0, "unit_index": 0}},
    ]
    auth.upsert_chunks(chunks, [[0.1] * 4, [0.2] * 4])

    insp1 = inspect_multilingual_index(auth, ml, model_id=emb.model_name)
    assert insp1["total_eligible"] == 1
    assert insp1["historical_excluded"] == 1
    assert insp1["pending_new"] == 1

    b1 = build_multilingual_batch(auth, ml, embedding_service=emb, max_chunks=10)
    assert b1["success"] is True
    assert b1["indexed_count"] == 1
    assert b1["remaining_pending"] == 0

    # Unchanged chunk is skipped on second inspection
    insp2 = inspect_multilingual_index(auth, ml, model_id=emb.model_name)
    assert insp2["indexed_up_to_date"] == 1
    assert insp2["pending_total"] == 0

    # Cross-lingual Hindi query retrieves c1 via authoritative ChromaDB resolution
    q_hi = retrieve_multilingual_chunks(
        "जावा में ArrayList",
        embedding_service=emb,
        authoritative_store=auth,
        multilingual_store=ml,
        workspace_id="ws_1",
        collection_id="col_1",
    )
    assert q_hi["success"] is True
    assert len(q_hi["results"]) == 1
    assert q_hi["results"][0]["chunk_id"] == "c1"
    assert q_hi["results"][0]["content"] == "ArrayList implements List in Java."

    # Workspace isolation
    q_other = retrieve_multilingual_chunks(
        "जावा में ArrayList",
        embedding_service=emb,
        authoritative_store=auth,
        multilingual_store=ml,
        workspace_id="ws_other",
        collection_id="col_other",
    )
    assert q_other["results"] == []

    # Move & delete lifecycle sync
    ml.sync_document_scope("f1", "ws_2", "col_2")
    q_ws2 = retrieve_multilingual_chunks(
        "जावा में ArrayList",
        embedding_service=emb,
        authoritative_store=auth,
        multilingual_store=ml,
        workspace_id="ws_2",
        collection_id="col_2",
    )
    # Authoritative auth store still has ws_1, so canonical resolution rejects mismatched scope
    assert q_ws2["results"] == []

    ml.delete_document("f1")
    assert ml.count() == 0
