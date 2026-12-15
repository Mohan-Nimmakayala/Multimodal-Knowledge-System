import hashlib
import json

from src.knowledge_graph.graph_query_planner import plan_graph_query
from src.knowledge_graph.graph_store import GraphStore


def _seed_planner_graph(tmp_path) -> GraphStore:
    store = GraphStore(db_path=tmp_path / "planner_graph.db")
    extraction = {
        "entities": [
            {"name": "Spring Boot", "entity_type": "Software", "mention": "Spring Boot"},
            {"name": "Spring Framework", "entity_type": "Software", "mention": "Spring Framework"},
            {"name": "java.util.Map", "entity_type": "API", "mention": "java.util.Map"},
            {"name": "getOrDefault", "entity_type": "Method", "mention": "getOrDefault"},
            {"name": "HTTP 404", "entity_type": "Status", "mention": "HTTP 404"},
        ],
        "relationships": [
            {
                "subject": "Spring Boot",
                "predicate": "BUILT_ON",
                "object": "Spring Framework",
                "object_kind": "entity",
                "evidence": "Spring Boot is built on Spring Framework.",
                "confidence": 0.95,
            },
            {
                "subject": "java.util.Map",
                "predicate": "PROVIDES",
                "object": "getOrDefault",
                "object_kind": "entity",
                "evidence": "java.util.Map provides getOrDefault.",
                "confidence": 0.95,
            },
        ],
        "rejected_count": 0,
        "raw_relationships_count": 2,
    }
    store.persist_chunk_extraction(
        chunk={
            "chunk_id": "c_ws1",
            "file_id": "f_ws1",
            "version_id": "v1",
            "workspace_id": "ws_a",
            "collection_id": "col_a",
            "file_name": "spring.txt",
            "is_current_version": True,
        },
        extraction=extraction,
        content_hash=hashlib.sha256(b"ws_a").hexdigest(),
        fingerprint=hashlib.sha256(b"fp_ws_a").hexdigest(),
        model_id="qwen3.5:4b",
        schema_version="kg_v1",
    )
    # Add an entity in workspace B only
    store.persist_chunk_extraction(
        chunk={
            "chunk_id": "c_ws2",
            "file_id": "f_ws2",
            "version_id": "v1",
            "workspace_id": "ws_b",
            "collection_id": "col_b",
            "file_name": "secret.txt",
            "is_current_version": True,
        },
        extraction={
            "entities": [{"name": "SecretEngine", "entity_type": "Software", "mention": "SecretEngine"}],
            "relationships": [],
            "rejected_count": 0,
            "raw_relationships_count": 0,
        },
        content_hash=hashlib.sha256(b"ws_b").hexdigest(),
        fingerprint=hashlib.sha256(b"fp_ws_b").hexdigest(),
        model_id="qwen3.5:4b",
        schema_version="kg_v1",
    )
    return store


def test_deterministic_entity_direction_and_identifier_preservation(tmp_path):
    store = _seed_planner_graph(tmp_path)

    p_out = plan_graph_query(
        "What does Spring Boot depend on?",
        graph_store=store,
        workspace_id="ws_a",
        collection_id="col_a",
        use_llm=False,
    )
    assert p_out["requires_graph"] is True
    assert p_out["traversal_direction"] == "outgoing"
    assert "DEPENDS_ON" in p_out["predicates"]
    assert p_out["matched_entities"][0]["canonical_name"] == "Spring Boot"

    p_in = plan_graph_query(
        "Which frameworks are used by Spring Framework?",
        graph_store=store,
        workspace_id="ws_a",
        collection_id="col_a",
        use_llm=False,
    )
    assert p_in["traversal_direction"] == "incoming"

    p_ident = plan_graph_query(
        "Does java.util.Map provide getOrDefault and handle HTTP 404?",
        graph_store=store,
        workspace_id="ws_a",
        collection_id="col_a",
        use_llm=False,
    )
    names = {e["canonical_name"] for e in p_ident["matched_entities"]}
    assert {"java.util.Map", "getOrDefault", "HTTP 404"}.issubset(names)
    assert p_ident["original_user_question"].startswith("Does java.util.Map")


def test_general_query_and_workspace_isolation_and_llm_fallback(tmp_path):
    store = _seed_planner_graph(tmp_path)

    p_gen = plan_graph_query(
        "Quote the exact contents of the paragraph about Spring Boot.",
        graph_store=store,
        workspace_id="ws_a",
        collection_id="col_a",
        use_llm=False,
    )
    assert p_gen["query_type"] == "general"
    assert p_gen["requires_graph"] is False

    # Workspace B entity must not be matched in Workspace A
    p_iso = plan_graph_query(
        "Tell me about SecretEngine",
        graph_store=store,
        workspace_id="ws_a",
        collection_id="col_a",
        use_llm=False,
    )
    assert p_iso["matched_entities"] == []
    assert p_iso["requires_graph"] is False

    # Malformed / failing LLM planner falls back gracefully
    def _bad_caller(_q):
        raise TimeoutError("timed out")

    p_err = plan_graph_query(
        "How are Spring Boot and Spring Framework connected?",
        graph_store=store,
        workspace_id="ws_a",
        collection_id="col_a",
        use_llm=True,
        llm_caller=_bad_caller,
    )
    assert p_err["requires_graph"] is True
    assert "timed out" in (p_err["planner_error"] or "")

    # Valid LLM planner resolves entity names against scoped DB
    p_llm = plan_graph_query(
        "How are Spring Boot and Spring Framework connected?",
        graph_store=store,
        workspace_id="ws_a",
        collection_id="col_a",
        use_llm=True,
        llm_caller=lambda _q: {
            "query_type": "multi_hop",
            "entities": [{"name": "Spring Boot"}, {"name": "NonExistentEntity"}],
            "predicates": ["built on"],
            "traversal_direction": "both",
            "max_hops": 2,
            "requires_graph": True,
        },
    )
    matched_names = {e["canonical_name"] for e in p_llm["matched_entities"]}
    assert matched_names == {"Spring Boot", "Spring Framework"}
    assert "NonExistentEntity" not in matched_names
    assert "BUILT_ON" in p_llm["predicates"]
