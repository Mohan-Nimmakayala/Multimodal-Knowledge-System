from src.agentic_rag.tool_registry import (
    APPROVED_TOOLS,
    InternalToolRegistry,
    validate_tool_request,
)
from src.indexing.vector_store import VectorStore


def test_tool_registry_allowlist_and_forbidden_arguments():
    assert set(APPROVED_TOOLS) == {
        "dense_retrieve",
        "bm25_retrieve",
        "hybrid_retrieve",
        "graph_retrieve",
        "hybrid_graph_retrieve",
        "multilingual_dense_retrieve",
        "resolve_evidence",
        "rerank_candidates",
    }

    ok, err = validate_tool_request("unknown_shell_exec", {"query": "ls"})
    assert ok is False
    assert "not in the approved" in err

    for forbidden_key in ("workspace_id", "collection_id", "metadata_filters", "file_path", "sql", "shell"):
        ok_f, err_f = validate_tool_request("hybrid_retrieve", {"query": "test", forbidden_key: "bad"})
        assert ok_f is False
        assert "Forbidden argument" in err_f

    ok_k, _ = validate_tool_request("dense_retrieve", {"query": "test", "top_k": 9999})
    assert ok_k is False

    ok_h, _ = validate_tool_request("graph_retrieve", {"query": "test", "max_hops": 10})
    assert ok_h is False


def test_tool_registry_executes_within_scope_and_distinguishes_empty_results(tmp_path):
    vstore = VectorStore(persist_dir=tmp_path / "chroma")
    meta = {
        "chunk_id": "c1",
        "file_id": "f1",
        "file_name": "java.txt",
        "file_type": "txt",
        "workspace_id": "ws_1",
        "collection_id": "col_1",
        "is_current_version": True,
        "chunk_index": 0,
        "unit_index": 0,
    }
    vstore.upsert_chunks([{"id": "c1", "text": "ArrayList implements List.", "metadata": meta}], [[0.2] * 384])

    reg = InternalToolRegistry(
        vector_store=vstore,
        lexical_index_dir=tmp_path / "lex",
        workspace_id="ws_1",
        collection_id="col_1",
    )

    res_bm25 = reg.execute("bm25_retrieve", {"query": "ArrayList", "top_k": 3})
    assert res_bm25["success"] is True
    assert len(res_bm25["candidates"]) == 1
    assert res_bm25["candidates"][0]["chunk_id"] == "c1"

    # Zero candidates in an empty/unmatched query is still success=True
    res_empty = reg.execute("bm25_retrieve", {"query": "NonExistentTokenXYZ", "top_k": 3})
    assert res_empty["success"] is True
    assert res_empty["candidates"] == []

    # Invalid tool returns success=False with error
    res_bad = reg.execute("drop_table", {"sql": "DROP TABLE graph_entities"})
    assert res_bad["success"] is False
    assert res_bad["error"]
