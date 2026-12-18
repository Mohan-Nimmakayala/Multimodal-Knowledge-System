import hashlib
from unittest.mock import patch

from config import Config
from src.indexing.vector_store import VectorStore
from src.knowledge_graph.graph_store import GraphStore
from src.qa.answer_generator import AnswerGenerator
from src.retrieval.hybrid_retriever import (
    multi_query_reciprocal_rank_fusion,
    retrieve_hybrid_chunks,
)
from src.services.conversation_service import add_message, create_conversation, get_conversation
from src.services.question_service import answer_question


def test_rrf_fuses_dense_bm25_and_graph_without_duplicates():
    dense = [{"chunk_id": "c1", "content": "A uses B", "relevance_score": 0.85, "distance": 0.15}]
    bm25 = [{"chunk_id": "c2", "content": "B stores C", "bm25_score": 4.2}]
    graph = [
        {"chunk_id": "c1", "content": "A uses B", "graph_score": 1.35, "graph_fact_ids": ["f1"], "graph_paths": [{"path_id": "p1"}]},
        {"chunk_id": "c3", "content": "C logs D", "graph_score": 1.1, "graph_fact_ids": ["f2"], "graph_paths": [{"path_id": "p2"}]},
    ]
    fused = multi_query_reciprocal_rank_fusion(
        query_runs=[(dense, bm25, 1.0)],
        graph_results=graph,
        final_top_k=5,
    )
    cids = [item["chunk_id"] for item in fused]
    assert len(cids) == len(set(cids)) == 3
    assert cids[0] == "c1"
    assert set(fused[0]["retrieval_methods"]) == {"dense", "graph"}


def test_graph_only_and_hybrid_graph_fallback_when_db_missing(tmp_path, monkeypatch):
    monkeypatch.setattr(Config, "GRAPH_DB_PATH", tmp_path / "nonexistent_graph.db")
    vstore = VectorStore(persist_dir=tmp_path / "chroma")
    c1_meta = {"chunk_id": "c1", "file_id": "f1", "file_name": "java.txt", "file_type": "txt", "workspace_id": "ws_default", "collection_id": "col_default", "is_current_version": True, "chunk_index": 0, "unit_index": 0}
    vstore.upsert_chunks(
        [{"id": "c1", "text": "Java ArrayList implements List.", "metadata": c1_meta}],
        [[0.2] * 384],
    )

    res_graph_only = retrieve_hybrid_chunks(
        "What does ArrayList implement?",
        mode="graph",
        vector_store=vstore,
        lexical_index_dir=tmp_path / "lex",
        rerank=False,
        query_refinement=False,
    )
    assert res_graph_only["success"] is False
    assert res_graph_only["retrieval_status_label"] == "Graph Unavailable"

    res_hg = retrieve_hybrid_chunks(
        "What does ArrayList implement?",
        mode="hybrid_graph",
        vector_store=vstore,
        lexical_index_dir=tmp_path / "lex",
        rerank=False,
        query_refinement=False,
        use_llm_refinement=False,
    )
    assert res_hg["retrieval_mode"] == "hybrid"
    assert any("unavailable" in w.lower() for w in res_hg["warnings"])


def test_end_to_end_graph_rag_answer_and_conversation_persistence(tmp_path):
    vstore = VectorStore(persist_dir=tmp_path / "chroma")
    gstore = GraphStore(db_path=tmp_path / "graph.db")
    chunks = [
        {
            "chunk_id": "c_e1",
            "content": "Component A uses Component B for query routing.",
            "file_id": "f1",
            "version_id": "v1",
            "file_name": "doc1.txt",
            "file_type": "txt",
            "source_type": "txt",
            "workspace_id": "ws_1",
            "collection_id": "col_1",
            "is_current_version": True,
            "chunk_index": 0,
            "unit_index": 0,
        },
        {
            "chunk_id": "c_e2",
            "content": "Component B stores Data C in SQLite.",
            "file_id": "f2",
            "version_id": "v1",
            "file_name": "doc2.txt",
            "file_type": "txt",
            "source_type": "txt",
            "workspace_id": "ws_1",
            "collection_id": "col_1",
            "is_current_version": True,
            "chunk_index": 0,
            "unit_index": 0,
        },
    ]
    chroma_chunks = [
        {"id": c["chunk_id"], "text": c["content"], "metadata": {k: v for k, v in c.items() if k != "content"}}
        for c in chunks
    ]
    vstore.upsert_chunks(chroma_chunks, [[0.15] * 384, [0.16] * 384])

    for idx, (ch, ents, rels) in enumerate([
        (chunks[0], [{"name": "Component A", "entity_type": "Component"}, {"name": "Component B", "entity_type": "Component"}], [{"subject": "Component A", "predicate": "USES", "object": "Component B", "object_kind": "entity", "evidence": "Component A uses Component B"}]),
        (chunks[1], [{"name": "Component B", "entity_type": "Component"}, {"name": "Data C", "entity_type": "Data"}], [{"subject": "Component B", "predicate": "STORES", "object": "Data C", "object_kind": "entity", "evidence": "Component B stores Data C"}]),
    ]):
        gstore.persist_chunk_extraction(
            chunk=ch,
            extraction={"entities": ents, "relationships": rels, "rejected_count": 0, "raw_relationships_count": 1},
            content_hash=hashlib.sha256(f"h{idx}".encode()).hexdigest(),
            fingerprint=hashlib.sha256(f"fp{idx}".encode()).hexdigest(),
            model_id="qwen3.5:4b",
            schema_version="kg_v1",
        )

    captured_prompts = []

    def _fake_post(*args, **kwargs):
        msgs = (kwargs.get("json") or {}).get("messages") or []
        captured_prompts.append(msgs[1]["content"])
        return type("Resp", (), {
            "status_code": 200,
            "raise_for_status": staticmethod(lambda: None),
            "json": staticmethod(lambda: {"choices": [{"message": {"content": "Component A uses Component B [C1], and Component B stores Data C [C2]."}}]}),
        })()

    with patch("src.qa.answer_generator.requests.post", side_effect=_fake_post):
        gen = AnswerGenerator(provider="openai_compatible", api_key="test-key", model="gemini-3.6-flash")
        qa = answer_question(
            "How are Component A and Data C connected?",
            vector_store=vstore,
            graph_store=gstore,
            answer_generator=gen,
            retrieval_mode="graph",
            rerank=False,
            workspace_id="ws_1",
            collection_id="col_1",
            use_llm_graph_planner=False,
            use_conversation_context=False,
        )

    assert qa["success"] is True
    assert qa["answer_mode"] == "llm_generated"
    assert len(qa["graph_paths"]) >= 2
    assert "Graph Relationship Context" in captured_prompts[0]
    assert "[C1]" in captured_prompts[0] and "[C2]" in captured_prompts[0]

    conv_dir = tmp_path / "conversations"
    created = create_conversation("ws_1", "col_1", conversations_dir=conv_dir)
    cid = created["conversation_id"]
    add_message(
        cid,
        role="assistant",
        content=qa["answer"],
        citations=qa["citations"],
        answer_mode=qa["answer_mode"],
        retrieval_status_label=qa["retrieval_status_label"],
        graph_paths=qa["graph_paths"],
        graph_diagnostics=qa["graph_diagnostics"],
        conversations_dir=conv_dir,
    )
    loaded = get_conversation(cid, conv_dir)
    assert len(loaded["messages"][0]["graph_paths"]) == len(qa["graph_paths"])
    assert loaded["messages"][0]["graph_diagnostics"]["valid_paths"] == len(qa["graph_paths"])
