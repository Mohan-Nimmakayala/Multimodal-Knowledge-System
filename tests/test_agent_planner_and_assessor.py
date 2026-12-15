import hashlib

from src.agentic_rag.evidence_assessor import assess_evidence_sufficiency
from src.agentic_rag.retrieval_planner import create_retrieval_plan
from src.knowledge_graph.graph_store import GraphStore


def _seed_scoped_graph(tmp_path) -> GraphStore:
    store = GraphStore(db_path=tmp_path / "agent_plan_graph.db")
    store.persist_chunk_extraction(
        chunk={
            "chunk_id": "c1",
            "file_id": "f1",
            "version_id": "v1",
            "workspace_id": "ws_1",
            "collection_id": "col_1",
            "file_name": "arch.txt",
            "is_current_version": True,
        },
        extraction={
            "entities": [
                {"name": "HybridRetriever", "entity_type": "Component"},
                {"name": "VectorStore", "entity_type": "Component"},
            ],
            "relationships": [
                {
                    "subject": "HybridRetriever",
                    "predicate": "QUERIES",
                    "object": "VectorStore",
                    "object_kind": "entity",
                    "evidence": "HybridRetriever queries VectorStore.",
                }
            ],
            "rejected_count": 0,
            "raw_relationships_count": 1,
        },
        content_hash=hashlib.sha256(b"c1").hexdigest(),
        fingerprint=hashlib.sha256(b"fp1").hexdigest(),
        model_id="qwen3.5:4b",
        schema_version="kg_v1",
    )
    return store


def test_planner_strategy_selection_and_fallbacks(tmp_path):
    gstore = _seed_scoped_graph(tmp_path)

    # Exact identifier -> bm25/hybrid (no graph)
    p_ident = create_retrieval_plan(
        "What does java.util.Map.getOrDefault return?",
        graph_store=gstore,
        workspace_id="ws_1",
        collection_id="col_1",
        use_llm=False,
    )
    assert p_ident["query_type"] == "exact_identifier"
    assert p_ident["retrieval_strategy"] in ("bm25", "hybrid")
    assert p_ident["requires_graph"] is False

    # Relationship query with scoped entity -> graph
    p_rel = create_retrieval_plan(
        "What does HybridRetriever query?",
        graph_store=gstore,
        workspace_id="ws_1",
        collection_id="col_1",
        use_llm=False,
    )
    assert p_rel["query_type"] == "relationship"
    assert p_rel["retrieval_strategy"] == "graph"
    assert p_rel["requires_graph"] is True

    # Same relationship query in another workspace -> non-graph fallback (no cross-workspace leak)
    p_other_ws = create_retrieval_plan(
        "What does HybridRetriever query?",
        graph_store=gstore,
        workspace_id="ws_other",
        collection_id="col_other",
        use_llm=False,
    )
    assert p_other_ws["retrieval_strategy"] in ("bm25", "hybrid")
    assert p_other_ws["requires_graph"] is False
    assert p_other_ws["graph_coverage"]["available"] is False

    # Reformat follow-up -> reuse_previous
    p_ref = create_retrieval_plan(
        "Put that in a table.",
        conversation_messages=[{"role": "user", "content": "Compare A and B"}, {"role": "assistant", "content": "A and B differ [C1]."}],
        graph_store=gstore,
        workspace_id="ws_1",
        collection_id="col_1",
        use_llm=False,
    )
    assert p_ref["retrieval_strategy"] == "reuse_previous"

    # Malformed / unsupported planner LLM response falls back safely
    p_bad = create_retrieval_plan(
        "Explain how caching works and why TTL matters?",
        graph_store=gstore,
        workspace_id="ws_1",
        collection_id="col_1",
        use_llm=True,
        llm_caller=lambda _q: {"retrieval_strategy": "arbitrary_sql_exec"},
    )
    assert p_bad["planner_fallback"] is True
    assert p_bad["retrieval_strategy"] == "hybrid"


def test_evidence_assessor_detects_gaps_and_recommends_round_two():
    plan_ident = {"query_type": "exact_identifier", "retrieval_strategy": "dense", "subquestions": [], "requires_graph": False}
    res_gap = assess_evidence_sufficiency(
        original_question="How does getOrDefault work?",
        contextualized_query="How does getOrDefault work?",
        plan=plan_ident,
        candidates=[{"chunk_id": "c1", "content": "Java Map stores key-value pairs."}],
        executed_tools=["dense_retrieve"],
        round_number=1,
    )
    assert res_gap["assessment"] == "partially_sufficient"
    assert res_gap["recommended_next"]["tool"] == "bm25_retrieve"

    res_ok = assess_evidence_sufficiency(
        original_question="How does getOrDefault work?",
        contextualized_query="How does getOrDefault work?",
        plan=plan_ident,
        candidates=[{"chunk_id": "c1", "content": "Map.getOrDefault returns the default value if key is absent."}],
        executed_tools=["bm25_retrieve"],
        round_number=1,
    )
    assert res_ok["assessment"] == "sufficient"
    assert res_ok["recommended_next"] is None
