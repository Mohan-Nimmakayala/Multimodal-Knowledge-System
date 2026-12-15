import time
from pathlib import Path
from typing import Any

from config import Config
from src.indexing.vector_store import VectorStore
from src.knowledge_graph.graph_query_planner import plan_graph_query
from src.knowledge_graph.graph_store import GraphStore


def _matches_metadata_filters(meta: dict[str, Any], metadata_filters: dict | None) -> bool:
    """Apply Stage 14/15 scalar metadata filters consistently to resolved ChromaDB chunks."""
    if not metadata_filters:
        return True
    for key, expected in metadata_filters.items():
        if expected is None or expected == "":
            continue
        if key == "tag":
            tags_raw = str(meta.get("tags") or "")
            tag_list = [t.strip().lower() for t in tags_raw.split(",") if t.strip()]
            if str(expected).strip().lower() not in tag_list:
                return False
        elif key == "file_id" or key == "source_file_id":
            if str(meta.get("file_id") or "") != str(expected):
                return False
        else:
            if str(meta.get(key) or "").strip().lower() != str(expected).strip().lower():
                return False
    return True


def _resolve_chunks_from_chromadb(
    vector_store: VectorStore,
    chunk_ids: list[str],
    workspace_id: str | None = None,
    collection_id: str | None = None,
    metadata_filters: dict | None = None,
) -> tuple[dict[str, dict[str, Any]], dict[str, str]]:
    """Resolve authoritative chunk text and metadata from ChromaDB, rejecting invalid/out-of-scope chunks."""
    resolved: dict[str, dict[str, Any]] = {}
    rejected: dict[str, str] = {}
    unique_ids = list(dict.fromkeys(cid for cid in chunk_ids if cid))
    if not unique_ids:
        return resolved, rejected

    try:
        raw = vector_store.collection.get(ids=unique_ids, include=["documents", "metadatas"])
    except Exception as exc:
        for cid in unique_ids:
            rejected[cid] = f"chromadb_error: {exc}"
        return resolved, rejected

    found_ids = raw.get("ids") or []
    docs = raw.get("documents") or []
    metas = raw.get("metadatas") or []

    found_map: dict[str, tuple[str, dict[str, Any]]] = {}
    for cid, doc_text, meta in zip(found_ids, docs, metas):
        found_map[str(cid)] = (str(doc_text or ""), dict(meta or {}))

    for cid in unique_ids:
        if cid not in found_map:
            rejected[cid] = "missing_in_chromadb"
            continue
        doc_text, meta = found_map[cid]
        if not doc_text.strip():
            rejected[cid] = "empty_chunk_text"
            continue
        if meta.get("is_current_version") is False:
            rejected[cid] = "historical_version_excluded"
            continue
        if workspace_id and str(meta.get("workspace_id") or "ws_default") != workspace_id:
            rejected[cid] = "workspace_mismatch"
            continue
        if collection_id and str(meta.get("collection_id") or "col_default") != collection_id:
            rejected[cid] = "collection_mismatch"
            continue
        if not _matches_metadata_filters(meta, metadata_filters):
            rejected[cid] = "metadata_filter_excluded"
            continue

        item: dict[str, Any] = {
            "chunk_id": str(meta.get("chunk_id") or cid),
            "file_id": str(meta.get("file_id") or ""),
            "file_name": str(meta.get("file_name") or "Unknown source"),
            "file_type": str(meta.get("file_type") or "unknown"),
            "source_type": str(meta.get("source_type") or ""),
            "chunk_index": int(meta.get("chunk_index", 0) or 0),
            "unit_index": int(meta.get("unit_index", 0) or 0),
            "content": doc_text,
        }
        for opt_key in (
            "modality",
            "extraction_method",
            "page_number",
            "image_name",
            "content_type",
            "section_path",
            "block_index",
            "table_index",
            "row_start",
            "row_end",
            "citation_location",
            "structure_version",
            "workspace_id",
            "collection_id",
            "version_id",
            "document_type",
        ):
            if opt_key in meta and meta[opt_key] is not None:
                item[opt_key] = meta[opt_key]
        resolved[cid] = item

    return resolved, rejected


def retrieve_graph_chunks(
    question: str,
    graph_store: GraphStore | None = None,
    vector_store: VectorStore | None = None,
    workspace_id: str | None = None,
    collection_id: str | None = None,
    metadata_filters: dict | None = None,
    contextualized_query: str | None = None,
    max_hops: int | None = None,
    max_seed_entities: int | None = None,
    max_neighbors_per_entity: int | None = None,
    max_paths: int | None = None,
    max_candidate_chunks: int | None = None,
    traversal_timeout_seconds: float | None = None,
    use_llm_planner: bool = True,
    llm_planner_caller: Any = None,
    force_graph: bool = False,
) -> dict[str, Any]:
    """Retrieve bounded, scope-aware graph paths and resolve their authoritative ChromaDB chunks."""
    t_start = time.perf_counter()
    clean_question = (question or "").strip()
    if not clean_question:
        return {
            "success": False,
            "graph_available": False,
            "question": clean_question,
            "results": [],
            "graph_paths": [],
            "graph_diagnostics": {"error": "Question cannot be empty."},
            "warnings": [],
            "error": "Question cannot be empty.",
        }

    # Check graph availability without creating an unexpected empty DB if missing
    if graph_store is None:
        if not Config.GRAPH_DB_PATH.is_file():
            return {
                "success": False,
                "graph_available": False,
                "question": clean_question,
                "results": [],
                "graph_paths": [],
                "graph_diagnostics": {
                    "graph_available": False,
                    "reason": "Knowledge graph database does not exist yet.",
                },
                "warnings": ["Knowledge graph database is not yet initialized."],
                "error": "Knowledge graph database does not exist.",
            }
        gstore = GraphStore(Config.GRAPH_DB_PATH)
    else:
        gstore = graph_store

    vstore = vector_store or VectorStore()
    hop_limit = max(1, min(3, int(max_hops if max_hops is not None else Config.GRAPH_MAX_HOPS)))
    seed_limit = max(1, int(max_seed_entities if max_seed_entities is not None else Config.GRAPH_MAX_SEED_ENTITIES))
    neighbor_limit = max(1, int(max_neighbors_per_entity if max_neighbors_per_entity is not None else Config.GRAPH_MAX_NEIGHBORS_PER_ENTITY))
    path_limit = max(1, int(max_paths if max_paths is not None else Config.GRAPH_MAX_PATHS))
    chunk_limit = max(1, int(max_candidate_chunks if max_candidate_chunks is not None else Config.GRAPH_MAX_CANDIDATE_CHUNKS))
    timeout_sec = float(traversal_timeout_seconds if traversal_timeout_seconds is not None else Config.GRAPH_TRAVERSAL_TIMEOUT_SECONDS)

    try:
        plan = plan_graph_query(
            question=clean_question,
            graph_store=gstore,
            workspace_id=workspace_id,
            collection_id=collection_id,
            contextualized_query=contextualized_query,
            use_llm=use_llm_planner,
            llm_caller=llm_planner_caller,
            max_seed_entities=seed_limit,
            max_hops_limit=hop_limit,
        )
    except Exception as exc:
        return {
            "success": False,
            "graph_available": False,
            "question": clean_question,
            "results": [],
            "graph_paths": [],
            "graph_diagnostics": {"graph_available": False, "error": str(exc)},
            "warnings": [f"Knowledge graph query planning failed: {exc}"],
            "error": str(exc),
        }

    seeds = plan.get("matched_entities") or []
    effective_hops = min(hop_limit, int(plan.get("max_hops") or 1))
    direction = str(plan.get("traversal_direction") or "both")
    target_predicates = set(plan.get("predicates") or [])

    if not seeds or (not plan.get("requires_graph") and not force_graph):
        return {
            "success": True,
            "graph_available": True,
            "question": clean_question,
            "results": [],
            "graph_paths": [],
            "graph_diagnostics": {
                "graph_available": True,
                "query_type": plan.get("query_type"),
                "resolved_query": plan.get("contextualized_retrieval_query"),
                "matched_entities": [e.get("canonical_name") for e in seeds],
                "matched_predicates": sorted(target_predicates),
                "traversal_direction": direction,
                "max_hops": effective_hops,
                "actual_hops_used": 0,
                "facts_examined": 0,
                "valid_paths": 0,
                "rejected_paths": 0,
                "graph_candidate_chunks": 0,
                "unresolved_source_chunks": [],
                "planner_method": plan.get("planner_method"),
                "latency_ms": round((time.perf_counter() - t_start) * 1000, 2),
            },
            "warnings": [],
            "error": None,
        }

    t_trav = time.perf_counter()
    raw_paths: list[dict[str, Any]] = []
    seen_path_sigs: set[tuple[str, ...]] = set()
    facts_examined = 0
    actual_hops_used = 0
    candidate_chunk_ids: list[str] = []

    # Bounded iterative BFS traversal per seed entity
    # Queue item: (current_entity_id, current_entity_name, visited_entity_ids, edges_so_far, nodes_so_far)
    frontier: list[tuple[str, str, set[str], list[dict[str, Any]], list[str]]] = []
    for s in seeds:
        sid = str(s["entity_id"])
        sname = str(s["canonical_name"])
        frontier.append((sid, sname, {sid}, [], [sname]))

    for hop_depth in range(1, effective_hops + 1):
        if not frontier or len(raw_paths) >= path_limit:
            break
        if (time.perf_counter() - t_trav) >= timeout_sec:
            break

        next_frontier: list[tuple[str, str, set[str], list[dict[str, Any]], list[str]]] = []
        for cur_id, cur_name, visited_e, edges_so_far, nodes_so_far in frontier:
            if len(raw_paths) >= path_limit or (time.perf_counter() - t_trav) >= timeout_sec:
                break

            hop_dir = direction if hop_depth == 1 else "both"
            # Fetch edges (prioritizing target predicates when specified on hop 1, otherwise all)
            edges = gstore.get_scoped_fact_edges(
                entity_id=cur_id,
                direction=hop_dir,
                predicates=None,
                workspace_id=workspace_id,
                collection_id=collection_id,
                limit=neighbor_limit * 3,
            )
            if target_predicates and hop_depth == 1:
                edges.sort(
                    key=lambda e: (
                        1 if e["predicate"] in target_predicates else 0,
                        float(e.get("confidence") or 0.0),
                    ),
                    reverse=True,
                )

            expanded_neighbors = 0
            for edge in edges:
                if expanded_neighbors >= neighbor_limit or len(raw_paths) >= path_limit:
                    break
                facts_examined += 1
                fact_id = str(edge["fact_id"])
                if any(prev["fact_id"] == fact_id for prev in edges_so_far):
                    continue

                subj_id = str(edge["subject_entity_id"])
                obj_id = str(edge["object_entity_id"]) if edge.get("object_entity_id") else None
                obj_val = str(edge["object_value"])

                if subj_id == cur_id:
                    next_id = obj_id
                    next_name = obj_val
                else:
                    next_id = subj_id
                    next_name = str(edge["subject_name"])

                if next_id and next_id in visited_e:
                    continue  # Cycle prevention

                expanded_neighbors += 1
                actual_hops_used = max(actual_hops_used, hop_depth)

                edge_rec = {
                    "fact_id": fact_id,
                    "subject_id": subj_id,
                    "subject": str(edge["subject_name"]),
                    "predicate": str(edge["predicate"]),
                    "predicate_display": str(edge["predicate_display"]),
                    "object_kind": str(edge["object_kind"]),
                    "object_id": obj_id,
                    "object": obj_val,
                    "evidence_id": str(edge["evidence_id"]),
                    "evidence_chunk_id": str(edge["source_chunk_id"]),
                    "file_id": str(edge.get("file_id") or ""),
                    "version_id": str(edge.get("version_id") or ""),
                    "file_name": str(edge.get("file_name") or "Unknown source"),
                    "page_number": edge.get("page_number"),
                    "section_path": str(edge.get("section_path") or ""),
                    "citation_location": str(edge.get("citation_location") or ""),
                    "evidence_excerpt": str(edge.get("evidence_excerpt") or ""),
                    "confidence": float(edge.get("confidence") or 1.0),
                }
                new_edges = edges_so_far + [edge_rec]
                new_nodes = nodes_so_far + [next_name]
                path_sig = tuple(e["fact_id"] for e in new_edges)

                if path_sig not in seen_path_sigs:
                    seen_path_sigs.add(path_sig)
                    raw_paths.append(
                        {
                            "path_id": f"gpath_{len(raw_paths) + 1}",
                            "nodes": new_nodes,
                            "edges": new_edges,
                            "hop_count": hop_depth,
                        }
                    )
                    candidate_chunk_ids.append(edge_rec["evidence_chunk_id"])

                if next_id and hop_depth < effective_hops:
                    next_frontier.append(
                        (
                            next_id,
                            next_name,
                            visited_e | {next_id},
                            new_edges,
                            new_nodes,
                        )
                    )

        frontier = next_frontier

    # Also include entity mention chunks if no fact paths were found for matched seeds
    mention_records: list[dict[str, Any]] = []
    if not raw_paths:
        for s in seeds:
            mentions = gstore.get_scoped_entity_mentions(
                entity_id=str(s["entity_id"]),
                workspace_id=workspace_id,
                collection_id=collection_id,
                limit=5,
            )
            for m in mentions:
                mention_records.append(m)
                candidate_chunk_ids.append(str(m["source_chunk_id"]))

    t_res = time.perf_counter()
    resolved_chunks, rejected_chunks = _resolve_chunks_from_chromadb(
        vector_store=vstore,
        chunk_ids=candidate_chunk_ids,
        workspace_id=workspace_id,
        collection_id=collection_id,
        metadata_filters=metadata_filters,
    )
    resolution_ms = round((time.perf_counter() - t_res) * 1000, 2)

    # Validate paths: reject any path where an edge's chunk failed ChromaDB resolution
    valid_paths: list[dict[str, Any]] = []
    rejected_path_count = 0
    for p in raw_paths:
        if all(e["evidence_chunk_id"] in resolved_chunks for e in p["edges"]):
            valid_paths.append(p)
        else:
            rejected_path_count += 1

    # Aggregate unique candidate chunks with deterministic graph scoring
    seed_names_norm = {str(s["normalized_name"]) for s in seeds}
    chunk_scores: dict[str, dict[str, Any]] = {}

    for p in valid_paths:
        hop_count = int(p["hop_count"])
        hop_factor = (1.0 / hop_count) if Config.GRAPH_PATH_LENGTH_PENALTY else 1.0
        for edge in p["edges"]:
            cid = edge["evidence_chunk_id"]
            base_chunk = resolved_chunks.get(cid)
            if not base_chunk:
                continue

            pred_bonus = 0.25 if edge["predicate"] in target_predicates else 0.0
            seed_bonus = (
                0.35
                if (
                    edge["subject"].lower() in seed_names_norm
                    or edge["object"].lower() in seed_names_norm
                )
                else 0.0
            )
            edge_score = round(
                (Config.GRAPH_DIRECT_MATCH_WEIGHT * hop_factor) + pred_bonus + seed_bonus,
                6,
            )

            entry = chunk_scores.get(cid)
            if entry is None:
                entry = dict(base_chunk)
                entry.update(
                    {
                        "graph_score": edge_score,
                        "graph_fact_ids": [],
                        "graph_evidence_ids": [],
                        "graph_path_ids": [],
                        "graph_predicates": [],
                        "graph_paths": [],
                        "retrieval_methods": ["graph"],
                        "relevance_score": min(1.0, edge_score),
                        "distance": None,
                    }
                )
                chunk_scores[cid] = entry
            else:
                # Keep best single-path score rather than summing duplicate path counts
                entry["graph_score"] = max(entry["graph_score"], edge_score)
                entry["relevance_score"] = min(1.0, entry["graph_score"])

            if edge["fact_id"] not in entry["graph_fact_ids"]:
                entry["graph_fact_ids"].append(edge["fact_id"])
            if edge["evidence_id"] not in entry["graph_evidence_ids"]:
                entry["graph_evidence_ids"].append(edge["evidence_id"])
            if edge["predicate"] not in entry["graph_predicates"]:
                entry["graph_predicates"].append(edge["predicate"])
            if p["path_id"] not in entry["graph_path_ids"]:
                entry["graph_path_ids"].append(p["path_id"])
                entry["graph_paths"].append(p)

    if not valid_paths and mention_records:
        for m in mention_records:
            cid = str(m["source_chunk_id"])
            base_chunk = resolved_chunks.get(cid)
            if not base_chunk or cid in chunk_scores:
                continue
            entry = dict(base_chunk)
            entry.update(
                {
                    "graph_score": 0.5,
                    "graph_fact_ids": [],
                    "graph_evidence_ids": [],
                    "graph_path_ids": [],
                    "graph_predicates": [],
                    "graph_paths": [],
                    "retrieval_methods": ["graph"],
                    "relevance_score": 0.5,
                    "distance": None,
                }
            )
            chunk_scores[cid] = entry

    ranked_chunks = sorted(
        chunk_scores.values(),
        key=lambda c: (c["graph_score"], len(c["graph_fact_ids"])),
        reverse=True,
    )[:chunk_limit]

    for rank, item in enumerate(ranked_chunks, start=1):
        item["graph_rank"] = rank
        item["final_rank"] = rank

    total_ms = round((time.perf_counter() - t_start) * 1000, 2)
    diagnostics = {
        "graph_available": True,
        "query_type": plan.get("query_type"),
        "resolved_query": plan.get("contextualized_retrieval_query"),
        "matched_entities": [e.get("canonical_name") for e in seeds],
        "matched_predicates": sorted(target_predicates),
        "traversal_direction": direction,
        "max_hops": effective_hops,
        "actual_hops_used": actual_hops_used,
        "facts_examined": facts_examined,
        "valid_paths": len(valid_paths),
        "rejected_paths": rejected_path_count,
        "graph_candidate_chunks": len(ranked_chunks),
        "unresolved_source_chunks": [
            {"chunk_id": cid, "reason": reason}
            for cid, reason in rejected_chunks.items()
        ],
        "graph_evidence_sources": sorted(
            {c["file_name"] for c in ranked_chunks if c.get("file_name")}
        ),
        "planner_method": plan.get("planner_method"),
        "planner_latency_ms": plan.get("latency_ms", 0.0),
        "resolution_latency_ms": resolution_ms,
        "latency_ms": total_ms,
    }

    return {
        "success": True,
        "graph_available": True,
        "question": clean_question,
        "results": ranked_chunks,
        "graph_paths": valid_paths,
        "graph_diagnostics": diagnostics,
        "warnings": [],
        "error": None,
    }
