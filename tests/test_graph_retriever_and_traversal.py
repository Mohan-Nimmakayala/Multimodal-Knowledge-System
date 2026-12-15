import hashlib

from src.indexing.vector_store import VectorStore
from src.knowledge_graph.graph_retriever import retrieve_graph_chunks
from src.knowledge_graph.graph_store import GraphStore


def _build_controlled_graph_and_chroma(tmp_path):
    vstore = VectorStore(persist_dir=tmp_path / "chroma")
    gstore = GraphStore(db_path=tmp_path / "graph.db")

    chunks = [
        {
            "chunk_id": "ch_ab",
            "content": "FULL AUTHORITATIVE CHUNK 1: Component A uses Component B for caching.",
            "file_id": "f1",
            "version_id": "v1",
            "file_name": "arch.txt",
            "file_type": "txt",
            "source_type": "txt",
            "workspace_id": "ws_1",
            "collection_id": "col_1",
            "document_type": "architecture",
            "tags": "backend,cache",
            "is_current_version": True,
            "chunk_index": 0,
            "unit_index": 0,
        },
        {
            "chunk_id": "ch_bc",
            "content": "FULL AUTHORITATIVE CHUNK 2: Component B stores Data C in local memory.",
            "file_id": "f2",
            "version_id": "v1",
            "file_name": "storage.txt",
            "file_type": "txt",
            "source_type": "txt",
            "workspace_id": "ws_1",
            "collection_id": "col_1",
            "document_type": "specification",
            "tags": "storage",
            "is_current_version": True,
            "chunk_index": 0,
            "unit_index": 0,
        },
        {
            "chunk_id": "ch_cd",
            "content": "FULL AUTHORITATIVE CHUNK 3: Data C connects to Sink D.",
            "file_id": "f3",
            "version_id": "v1",
            "file_name": "sink.txt",
            "file_type": "txt",
            "source_type": "txt",
            "workspace_id": "ws_1",
            "collection_id": "col_1",
            "document_type": "specification",
            "tags": "sink",
            "is_current_version": True,
            "chunk_index": 0,
            "unit_index": 0,
        },
        {
            "chunk_id": "ch_hist",
            "content": "HISTORICAL CHUNK: OldSys used LegacyDB.",
            "file_id": "f_hist",
            "version_id": "v0",
            "file_name": "legacy.txt",
            "file_type": "txt",
            "source_type": "txt",
            "workspace_id": "ws_1",
            "collection_id": "col_1",
            "is_current_version": False,
            "chunk_index": 0,
            "unit_index": 0,
        },
    ]
    chroma_chunks = [
        {
            "id": c["chunk_id"],
            "text": c["content"],
            "metadata": {k: v for k, v in c.items() if k != "content"},
        }
        for c in chunks
    ]
    vstore.upsert_chunks(chroma_chunks, [[0.1] * 384 for _ in chunks])

    def _persist(chunk_meta, ents, rels):
        gstore.persist_chunk_extraction(
            chunk=chunk_meta,
            extraction={
                "entities": ents,
                "relationships": rels,
                "rejected_count": 0,
                "raw_relationships_count": len(rels),
            },
            content_hash=hashlib.sha256(chunk_meta["chunk_id"].encode()).hexdigest(),
            fingerprint=hashlib.sha256((chunk_meta["chunk_id"] + "_fp").encode()).hexdigest(),
            model_id="qwen3.5:4b",
            schema_version="kg_v1",
        )

    _persist(
        chunks[0],
        [{"name": "Component A", "entity_type": "Component"}, {"name": "Component B", "entity_type": "Component"}],
        [
            {"subject": "Component A", "predicate": "USES", "object": "Component B", "object_kind": "entity", "evidence": "Component A uses Component B"},
            # Deliberate reverse edge to test cycle prevention
            {"subject": "Component B", "predicate": "USES", "object": "Component A", "object_kind": "entity", "evidence": "Component A uses Component B"},
        ],
    )
    _persist(
        chunks[1],
        [{"name": "Component B", "entity_type": "Component"}, {"name": "Data C", "entity_type": "Data"}],
        [{"subject": "Component B", "predicate": "STORES", "object": "Data C", "object_kind": "entity", "evidence": "Component B stores Data C"}],
    )
    _persist(
        chunks[2],
        [{"name": "Data C", "entity_type": "Data"}, {"name": "Sink D", "entity_type": "Component"}],
        [{"subject": "Data C", "predicate": "CONNECTS_TO", "object": "Sink D", "object_kind": "entity", "evidence": "Data C connects to Sink D"}],
    )
    # Missing ChromaDB chunk edge (should be rejected during resolution)
    _persist(
        {
            "chunk_id": "ch_missing_in_chroma",
            "file_id": "f_missing",
            "version_id": "v1",
            "file_name": "missing.txt",
            "workspace_id": "ws_1",
            "collection_id": "col_1",
            "is_current_version": True,
        },
        [{"name": "Component A", "entity_type": "Component"}, {"name": "Ghost Node", "entity_type": "Component"}],
        [{"subject": "Component A", "predicate": "USES", "object": "Ghost Node", "object_kind": "entity", "evidence": "Component A uses Ghost Node"}],
    )
    # Historical version edge (should be excluded)
    _persist(
        chunks[3],
        [{"name": "OldSys", "entity_type": "Component"}, {"name": "LegacyDB", "entity_type": "Software"}],
        [{"subject": "OldSys", "predicate": "USES", "object": "LegacyDB", "object_kind": "entity", "evidence": "OldSys used LegacyDB"}],
    )
    return gstore, vstore


def test_bounded_two_hop_cycle_safe_and_chromadb_resolution(tmp_path):
    gstore, vstore = _build_controlled_graph_and_chroma(tmp_path)

    res = retrieve_graph_chunks(
        "How is Component A connected?",
        graph_store=gstore,
        vector_store=vstore,
        workspace_id="ws_1",
        collection_id="col_1",
        max_hops=2,
        use_llm_planner=False,
    )
    assert res["success"] is True
    assert res["graph_available"] is True
    paths = res["graph_paths"]
    assert len(paths) >= 2

    # 2-hop path A -> B -> C exists, and 3-hop Sink D is never reached with max_hops=2
    all_nodes = {n for p in paths for n in p["nodes"]}
    assert "Data C" in all_nodes
    assert "Sink D" not in all_nodes
    assert "Ghost Node" not in all_nodes  # Rejected because ch_missing_in_chroma is missing

    # Authoritative full ChromaDB text is returned (not just short SQLite evidence excerpt)
    contents = {c["chunk_id"]: c["content"] for c in res["results"]}
    assert "FULL AUTHORITATIVE CHUNK 1" in contents["ch_ab"]
    assert "FULL AUTHORITATIVE CHUNK 2" in contents["ch_bc"]
    assert res["graph_diagnostics"]["rejected_paths"] >= 1


def test_scope_historical_and_metadata_filters_enforced(tmp_path):
    gstore, vstore = _build_controlled_graph_and_chroma(tmp_path)

    # Historical-only entity must not be retrieved
    res_hist = retrieve_graph_chunks(
        "What does OldSys use?",
        graph_store=gstore,
        vector_store=vstore,
        workspace_id="ws_1",
        collection_id="col_1",
        use_llm_planner=False,
    )
    assert res_hist["results"] == []

    # Cross-workspace isolation
    res_ws2 = retrieve_graph_chunks(
        "What does Component A use?",
        graph_store=gstore,
        vector_store=vstore,
        workspace_id="ws_other",
        collection_id="col_other",
        use_llm_planner=False,
    )
    assert res_ws2["results"] == []

    # Metadata filter restriction
    res_filt = retrieve_graph_chunks(
        "How are Component A and Data C connected?",
        graph_store=gstore,
        vector_store=vstore,
        workspace_id="ws_1",
        collection_id="col_1",
        metadata_filters={"document_type": "architecture"},
        use_llm_planner=False,
    )
    returned_cids = {c["chunk_id"] for c in res_filt["results"]}
    assert "ch_ab" in returned_cids
    assert "ch_bc" not in returned_cids
