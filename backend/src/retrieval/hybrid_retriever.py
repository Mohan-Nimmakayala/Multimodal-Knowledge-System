import time
from pathlib import Path
from typing import Any

from config import Config
from src.indexing.embedding_service import EmbeddingService
from src.indexing.vector_store import VectorStore
from src.knowledge_graph.graph_retriever import retrieve_graph_chunks
from src.knowledge_graph.graph_store import GraphStore
from src.retrieval.evidence_gate import assess_evidence_relevance
from src.retrieval.lexical_retriever import retrieve_bm25_chunks
from src.retrieval.query_refiner import refine_query
from src.retrieval.reranker import CrossEncoderReranker
from src.retrieval.retriever import retrieve_relevant_chunks


def reciprocal_rank_fusion(
    dense_results: list[dict],
    bm25_results: list[dict],
    rrf_k: int = Config.RRF_K,
    dense_weight: float = Config.DENSE_RRF_WEIGHT,
    bm25_weight: float = Config.BM25_RRF_WEIGHT,
    final_top_k: int = Config.HYBRID_FINAL_TOP_K,
) -> list[dict]:
    """Fuse dense and BM25 ranked lists via Reciprocal Rank Fusion (RRF)."""
    fused: dict[str, dict] = {}
    k_val = max(1, int(rrf_k))

    def _init_entry(item: dict) -> dict:
        entry = {
            "chunk_id": item["chunk_id"],
            "file_id": item.get("file_id", ""),
            "file_name": item.get("file_name", "Unknown source"),
            "file_type": item.get("file_type", "unknown"),
            "source_type": item.get("source_type", ""),
            "chunk_index": item.get("chunk_index", 0),
            "unit_index": item.get("unit_index", 0),
            "content": item.get("content", ""),
            "dense_rank": None,
            "dense_similarity": None,
            "cosine_distance": None,
            "bm25_rank": None,
            "bm25_score": None,
            "rrf_score": 0.0,
            "retrieval_methods": [],
            "relevance_score": 0.0,
            "distance": None,
        }
        if item.get("modality"):
            entry["modality"] = item["modality"]
        if item.get("extraction_method"):
            entry["extraction_method"] = item["extraction_method"]
        if "page_number" in item:
            entry["page_number"] = item["page_number"]
        if "image_name" in item:
            entry["image_name"] = item["image_name"]
        return entry

    for rank, item in enumerate(dense_results, start=1):
        cid = item["chunk_id"]
        entry = fused.setdefault(cid, _init_entry(item))
        entry["dense_rank"] = rank
        entry["dense_similarity"] = item.get("relevance_score")
        entry["cosine_distance"] = item.get("distance")
        entry["relevance_score"] = item.get("relevance_score", 0.0)
        entry["distance"] = item.get("distance")
        if "dense" not in entry["retrieval_methods"]:
            entry["retrieval_methods"].append("dense")
        entry["rrf_score"] += float(dense_weight) / (k_val + rank)

    for rank, item in enumerate(bm25_results, start=1):
        cid = item["chunk_id"]
        entry = fused.setdefault(cid, _init_entry(item))
        entry["bm25_rank"] = rank
        entry["bm25_score"] = item.get("bm25_score")
        if "bm25" not in entry["retrieval_methods"]:
            entry["retrieval_methods"].append("bm25")
        entry["rrf_score"] += float(bm25_weight) / (k_val + rank)

    ranked = list(fused.values())
    for item in ranked:
        item["rrf_score"] = round(float(item["rrf_score"]), 6)

    ranked.sort(
        key=lambda x: (
            x["rrf_score"],
            len(x["retrieval_methods"]),
            x["dense_similarity"] if x["dense_similarity"] is not None else -1.0,
            x["bm25_score"] if x["bm25_score"] is not None else -1.0,
        ),
        reverse=True,
    )

    top_results = ranked[: max(1, int(final_top_k))]
    for final_rank, item in enumerate(top_results, start=1):
        item["final_rank"] = final_rank

    return top_results


def _init_fused_entry(item: dict) -> dict:
    entry = {
        "chunk_id": item["chunk_id"],
        "file_id": item.get("file_id", ""),
        "file_name": item.get("file_name", "Unknown source"),
        "file_type": item.get("file_type", "unknown"),
        "source_type": item.get("source_type", ""),
        "chunk_index": item.get("chunk_index", 0),
        "unit_index": item.get("unit_index", 0),
        "content": item.get("content", ""),
        "dense_rank": None,
        "dense_similarity": None,
        "cosine_distance": None,
        "bm25_rank": None,
        "bm25_score": None,
        "graph_rank": None,
        "graph_score": None,
        "graph_fact_ids": [],
        "graph_evidence_ids": [],
        "graph_path_ids": [],
        "graph_predicates": [],
        "graph_paths": [],
        "rrf_score": 0.0,
        "retrieval_methods": [],
        "relevance_score": 0.0,
        "distance": None,
    }
    if item.get("modality"):
        entry["modality"] = item["modality"]
    if item.get("extraction_method"):
        entry["extraction_method"] = item["extraction_method"]
    if "page_number" in item:
        entry["page_number"] = item["page_number"]
    if "image_name" in item:
        entry["image_name"] = item["image_name"]
    for opt_key in (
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
        "scope_type",
        "scope_id",
        "conversation_id",
        "version_id",
        "document_type",
    ):
        if opt_key in item and item[opt_key] is not None:
            entry[opt_key] = item[opt_key]
    return entry


def multi_query_reciprocal_rank_fusion(
    query_runs: list[tuple[list[dict], list[dict], float]],
    rrf_k: int = Config.RRF_K,
    dense_weight: float = Config.DENSE_RRF_WEIGHT,
    bm25_weight: float = Config.BM25_RRF_WEIGHT,
    final_top_k: int = Config.RERANK_CANDIDATE_K,
    graph_results: list[dict] | None = None,
    graph_weight: float = Config.GRAPH_RRF_WEIGHT,
) -> list[dict]:
    """Fuse dense, BM25, and optional graph lists via RRF without chunk duplication."""
    fused: dict[str, dict] = {}
    k_val = max(1, int(rrf_k))

    for dense_results, bm25_results, query_weight in query_runs:
        q_w = float(query_weight)
        for rank, item in enumerate(dense_results, start=1):
            cid = item["chunk_id"]
            entry = fused.setdefault(cid, _init_fused_entry(item))
            if entry["dense_rank"] is None or rank < entry["dense_rank"]:
                entry["dense_rank"] = rank
            sim = item.get("relevance_score")
            if sim is not None and (entry["dense_similarity"] is None or sim > entry["dense_similarity"]):
                entry["dense_similarity"] = sim
                entry["relevance_score"] = sim
                entry["cosine_distance"] = item.get("distance")
                entry["distance"] = item.get("distance")
            if "dense" not in entry["retrieval_methods"]:
                entry["retrieval_methods"].append("dense")
            entry["rrf_score"] += (float(dense_weight) * q_w) / (k_val + rank)

        for rank, item in enumerate(bm25_results, start=1):
            cid = item["chunk_id"]
            entry = fused.setdefault(cid, _init_fused_entry(item))
            if entry["bm25_rank"] is None or rank < entry["bm25_rank"]:
                entry["bm25_rank"] = rank
            b_score = item.get("bm25_score")
            if b_score is not None and (entry["bm25_score"] is None or b_score > entry["bm25_score"]):
                entry["bm25_score"] = b_score
            if "bm25" not in entry["retrieval_methods"]:
                entry["retrieval_methods"].append("bm25")
            entry["rrf_score"] += (float(bm25_weight) * q_w) / (k_val + rank)

    for rank, item in enumerate(graph_results or [], start=1):
        cid = item["chunk_id"]
        entry = fused.setdefault(cid, _init_fused_entry(item))
        if entry["graph_rank"] is None or rank < entry["graph_rank"]:
            entry["graph_rank"] = rank
        g_score = item.get("graph_score")
        if g_score is not None and (entry["graph_score"] is None or g_score > entry["graph_score"]):
            entry["graph_score"] = g_score
        for key in ("graph_fact_ids", "graph_evidence_ids", "graph_path_ids", "graph_predicates"):
            for val in item.get(key) or []:
                if val not in entry[key]:
                    entry[key].append(val)
        seen_pids = {p.get("path_id") for p in entry["graph_paths"]}
        for gp in item.get("graph_paths") or []:
            if gp.get("path_id") not in seen_pids:
                entry["graph_paths"].append(gp)
                seen_pids.add(gp.get("path_id"))
        if "graph" not in entry["retrieval_methods"]:
            entry["retrieval_methods"].append("graph")
        entry["rrf_score"] += float(graph_weight) / (k_val + rank)

    ranked = list(fused.values())
    for item in ranked:
        item["rrf_score"] = round(float(item["rrf_score"]), 6)

    ranked.sort(
        key=lambda x: (
            -x["rrf_score"],
            -len(x["retrieval_methods"]),
            -(x["dense_similarity"] if x["dense_similarity"] is not None else -1.0),
            -(x["bm25_score"] if x["bm25_score"] is not None else -1.0),
            -(x["graph_score"] if x["graph_score"] is not None else -1.0),
            str(x.get("chunk_id") or ""),
        )
    )

    top_results = ranked[: max(1, int(final_top_k))]
    for final_rank, item in enumerate(top_results, start=1):
        item["final_rank"] = final_rank
    return top_results


def retrieve_hybrid_chunks(
    question: str,
    mode: str | None = None,
    embedding_service: EmbeddingService | None = None,
    vector_store: VectorStore | None = None,
    lexical_index_dir: str | Path = Config.LEXICAL_INDEX_DIR,
    top_k: int | None = None,
    dense_candidate_k: int | None = None,
    bm25_candidate_k: int | None = None,
    min_relevance_score: float | None = None,
    rrf_k: int | None = None,
    dense_weight: float | None = None,
    bm25_weight: float | None = None,
    rerank: bool | None = None,
    reranker: CrossEncoderReranker | None = None,
    rerank_candidate_k: int | None = None,
    query_refinement: bool | None = None,
    use_llm_refinement: bool = True,
    llm_refinement_caller: Any = None,
    workspace_id: str | None = None,
    collection_id: str | None = None,
    metadata_filters: dict | None = None,
    scope_type: str | None = None,
    scope_id: str | None = None,
    graph_store: GraphStore | None = None,
    graph_weight: float | None = None,
    use_llm_graph_planner: bool = True,
    llm_graph_planner_caller: Any = None,
) -> dict:
    """Execute dense, bm25, hybrid, graph, or hybrid_graph retrieval with optional reranking."""
    t_start = time.perf_counter()
    scope_info = {
        "scope_type": scope_type,
        "scope_id": scope_id,
        "workspace_id": workspace_id,
        "collection_id": collection_id,
        "metadata_filters": dict(metadata_filters) if isinstance(metadata_filters, dict) else {},
    }
    clean_question = question.strip() if isinstance(question, str) else ""
    if not clean_question:
        return {
            "success": False,
            "question": "",
            "retrieval_mode": (mode or Config.RETRIEVAL_MODE).strip().lower(),
            "retrieval_status_label": "Invalid Query",
            "results": [],
            "dense_count": 0,
            "bm25_count": 0,
            "graph_count": 0,
            "candidate_count": 0,
            "reranker_status": "not_applicable",
            "reranker_model_id": None,
            "query_refinement": None,
            "graph_paths": [],
            "graph_diagnostics": None,
            "latency_ms": {},
            "warnings": [],
            "error": "Question cannot be empty.",
        }

    selected_mode = (mode or Config.RETRIEVAL_MODE).strip().lower()
    if selected_mode not in ("dense", "bm25", "hybrid", "graph", "hybrid_graph"):
        selected_mode = "hybrid"

    use_rerank = Config.RERANKER_ENABLED if rerank is None else bool(rerank)
    final_k = (
        top_k
        if top_k is not None
        else (
            Config.RERANK_FINAL_TOP_K
            if (selected_mode in ("hybrid", "graph", "hybrid_graph") and use_rerank)
            else Config.HYBRID_FINAL_TOP_K
        )
    )

    if selected_mode == "dense":
        dense_res = retrieve_relevant_chunks(
            clean_question,
            embedding_service=embedding_service,
            vector_store=vector_store,
            top_k=final_k,
            min_relevance_score=min_relevance_score,
            workspace_id=workspace_id,
            collection_id=collection_id,
            metadata_filters=metadata_filters,
            scope_type=scope_type,
            scope_id=scope_id,
        )
        results = []
        for rank, item in enumerate(dense_res["results"], start=1):
            enriched = dict(item)
            enriched.update(
                {
                    "dense_rank": rank,
                    "dense_similarity": item.get("relevance_score"),
                    "cosine_distance": item.get("distance"),
                    "bm25_rank": None,
                    "bm25_score": None,
                    "rrf_score": None,
                    "reranker_score": None,
                    "pre_rerank_rank": rank,
                    "reranked_final_rank": None,
                    "retrieval_methods": ["dense"],
                    "final_rank": rank,
                }
            )
            results.append(enriched)
        return {
            "success": dense_res["success"],
            "question": clean_question,
            "retrieval_mode": "dense",
            "retrieval_status_label": "Dense Search",
            "retrieval_scope": scope_info,
            "results": results,
            "dense_count": len(results),
            "bm25_count": 0,
            "candidate_count": len(results),
            "reranker_status": "not_applicable",
            "reranker_model_id": None,
            "query_refinement": None,
            "latency_ms": {"total_ms": round((time.perf_counter() - t_start) * 1000, 2)},
            "warnings": dense_res.get("warnings", []),
            "error": dense_res.get("error"),
        }

    if selected_mode == "bm25":
        bm25_res = retrieve_bm25_chunks(
            clean_question,
            vector_store=vector_store,
            index_dir=lexical_index_dir,
            top_k=final_k,
            workspace_id=workspace_id,
            collection_id=collection_id,
            metadata_filters=metadata_filters,
            scope_type=scope_type,
            scope_id=scope_id,
        )
        results = []
        for rank, item in enumerate(bm25_res["results"], start=1):
            enriched = dict(item)
            enriched.update(
                {
                    "dense_rank": None,
                    "dense_similarity": None,
                    "cosine_distance": None,
                    "bm25_rank": rank,
                    "rrf_score": None,
                    "reranker_score": None,
                    "pre_rerank_rank": rank,
                    "reranked_final_rank": None,
                    "retrieval_methods": ["bm25"],
                    "relevance_score": 0.0,
                    "distance": None,
                    "final_rank": rank,
                }
            )
            results.append(enriched)
        return {
            "success": bm25_res["success"],
            "question": clean_question,
            "retrieval_mode": "bm25",
            "retrieval_status_label": "BM25 Search",
            "retrieval_scope": scope_info,
            "results": results,
            "dense_count": 0,
            "bm25_count": len(results),
            "candidate_count": len(results),
            "reranker_status": "not_applicable",
            "reranker_model_id": None,
            "query_refinement": None,
            "latency_ms": {"total_ms": round((time.perf_counter() - t_start) * 1000, 2)},
            "warnings": bm25_res.get("warnings", []),
            "error": bm25_res.get("error"),
        }

    if selected_mode == "graph":
        graph_res = retrieve_graph_chunks(
            clean_question,
            graph_store=graph_store,
            vector_store=vector_store,
            workspace_id=workspace_id,
            collection_id=collection_id,
            metadata_filters=metadata_filters,
            use_llm_planner=use_llm_graph_planner,
            llm_planner_caller=llm_graph_planner_caller,
            force_graph=True,
        )
        g_diag = graph_res.get("graph_diagnostics") or {}
        g_paths = graph_res.get("graph_paths") or []
        g_items = graph_res.get("results") or []
        if not graph_res.get("graph_available"):
            return {
                "success": False,
                "question": clean_question,
                "retrieval_mode": "graph",
                "retrieval_status_label": "Graph Unavailable",
                "retrieval_scope": scope_info,
                "results": [],
                "dense_count": 0,
                "bm25_count": 0,
                "graph_count": 0,
                "candidate_count": 0,
                "reranker_status": "not_applicable",
                "reranker_model_id": None,
                "query_refinement": None,
                "graph_paths": [],
                "graph_diagnostics": g_diag,
                "latency_ms": {"total_ms": round((time.perf_counter() - t_start) * 1000, 2)},
                "warnings": graph_res.get("warnings", []),
                "error": graph_res.get("error") or "Knowledge graph is unavailable.",
            }
        if not g_items:
            return {
                "success": False,
                "question": clean_question,
                "retrieval_mode": "graph",
                "retrieval_status_label": "Graph Search (No Evidence)",
                "retrieval_scope": scope_info,
                "results": [],
                "dense_count": 0,
                "bm25_count": 0,
                "graph_count": 0,
                "candidate_count": 0,
                "reranker_status": "not_applicable",
                "reranker_model_id": None,
                "query_refinement": None,
                "graph_paths": [],
                "graph_diagnostics": g_diag,
                "latency_ms": {"total_ms": round((time.perf_counter() - t_start) * 1000, 2)},
                "warnings": graph_res.get("warnings", []),
                "error": "No qualifying knowledge graph evidence matched your query in this scope.",
            }

        rerank_ms = 0.0
        reranker_status = "disabled"
        reranker_model_id = None
        status_label = "Graph Search"
        final_results = g_items[:final_k]
        if use_rerank:
            t_rerank = time.perf_counter()
            active_reranker = reranker or CrossEncoderReranker()
            rerank_out = active_reranker.rerank(
                question=clean_question,
                candidates=g_items,
                top_k=final_k,
            )
            rerank_ms = round((time.perf_counter() - t_rerank) * 1000, 2)
            reranker_model_id = rerank_out.get("model_id")
            final_results = rerank_out.get("results", final_results)
            if rerank_out.get("reranked"):
                reranker_status = "applied"
                status_label = "Graph Search + Cross-Encoder"
            else:
                reranker_status = "fallback"
                status_label = "Graph Search (Reranker Fallback)"

        return {
            "success": True,
            "question": clean_question,
            "retrieval_mode": "graph",
            "retrieval_status_label": status_label,
            "retrieval_scope": scope_info,
            "results": final_results,
            "dense_count": 0,
            "bm25_count": 0,
            "graph_count": len(g_items),
            "candidate_count": len(g_items),
            "reranker_status": reranker_status,
            "reranker_model_id": reranker_model_id,
            "query_refinement": None,
            "graph_paths": g_paths,
            "graph_diagnostics": g_diag,
            "latency_ms": {
                "graph_ms": g_diag.get("latency_ms", 0.0),
                "rerank_ms": rerank_ms,
                "total_ms": round((time.perf_counter() - t_start) * 1000, 2),
            },
            "warnings": graph_res.get("warnings", []),
            "error": None,
        }

    # Hybrid / Hybrid + Graph mode: query refinement -> dense + BM25 (+ graph) -> RRF -> CrossEncoder reranking
    cand_k = (
        max(final_k, int(rerank_candidate_k if rerank_candidate_k is not None else Config.RERANK_CANDIDATE_K))
        if use_rerank
        else final_k
    )
    d_k = max(cand_k, dense_candidate_k if dense_candidate_k is not None else Config.DENSE_CANDIDATE_K)
    b_k = max(cand_k, bm25_candidate_k if bm25_candidate_k is not None else Config.BM25_CANDIDATE_K)
    k_val = rrf_k if rrf_k is not None else Config.RRF_K
    d_w = dense_weight if dense_weight is not None else Config.DENSE_RRF_WEIGHT
    b_w = bm25_weight if bm25_weight is not None else Config.BM25_RRF_WEIGHT

    t_refine = time.perf_counter()
    refinement = refine_query(
        clean_question,
        enabled=query_refinement,
        use_llm=use_llm_refinement,
        llm_caller=llm_refinement_caller,
    )
    refine_ms = round((time.perf_counter() - t_refine) * 1000, 2)
    retrieval_queries = refinement.get("queries") or [clean_question]

    t_search = time.perf_counter()
    warnings: list[str] = []
    query_runs: list[tuple[list[dict], list[dict], float]] = []
    any_dense_ok = False
    any_bm25_ok = False
    last_dense_err = None
    last_bm25_err = None
    total_dense_items = 0
    total_bm25_items = 0

    for q_idx, sub_query in enumerate(retrieval_queries):
        q_weight = 1.0 if q_idx == 0 else 0.85
        dense_res = retrieve_relevant_chunks(
            sub_query,
            embedding_service=embedding_service,
            vector_store=vector_store,
            top_k=d_k,
            min_relevance_score=min_relevance_score,
            workspace_id=workspace_id,
            collection_id=collection_id,
            metadata_filters=metadata_filters,
            scope_type=scope_type,
            scope_id=scope_id,
        )
        bm25_res = retrieve_bm25_chunks(
            sub_query,
            vector_store=vector_store,
            index_dir=lexical_index_dir,
            top_k=b_k,
            workspace_id=workspace_id,
            collection_id=collection_id,
            metadata_filters=metadata_filters,
            scope_type=scope_type,
            scope_id=scope_id,
        )
        warnings.extend(dense_res.get("warnings") or [])
        if dense_res["success"]:
            any_dense_ok = True
        else:
            last_dense_err = dense_res.get("error")
        if bm25_res["success"]:
            any_bm25_ok = True
        else:
            last_bm25_err = bm25_res.get("error")

        d_items = dense_res["results"] if dense_res["success"] else []
        b_items = bm25_res["results"] if bm25_res["success"] else []
        total_dense_items += len(d_items)
        total_bm25_items += len(b_items)
        query_runs.append((d_items, b_items, q_weight))

    search_ms = round((time.perf_counter() - t_search) * 1000, 2)

    if not any_dense_ok and not any_bm25_ok:
        return {
            "success": False,
            "question": clean_question,
            "retrieval_mode": "hybrid",
            "retrieval_status_label": "Hybrid Search",
            "results": [],
            "dense_count": 0,
            "bm25_count": 0,
            "candidate_count": 0,
            "reranker_status": "not_applicable",
            "reranker_model_id": None,
            "query_refinement": refinement,
            "latency_ms": {
                "refinement_ms": refine_ms,
                "search_ms": search_ms,
                "rerank_ms": 0.0,
                "total_ms": round((time.perf_counter() - t_start) * 1000, 2),
            },
            "warnings": list(dict.fromkeys(warnings)),
            "error": last_dense_err or last_bm25_err,
        }

    if not any_bm25_ok and last_bm25_err:
        warnings.append(f"Lexical retrieval unavailable; using dense results ({last_bm25_err}).")
    if not any_dense_ok and last_dense_err:
        warnings.append(f"Dense retrieval unavailable; using BM25 results ({last_dense_err}).")

    graph_items: list[dict] = []
    graph_paths: list[dict] = []
    graph_diagnostics: dict | None = None
    graph_ms = 0.0
    graph_used = False
    actual_mode = selected_mode

    if selected_mode == "hybrid_graph" and Config.GRAPH_RETRIEVAL_ENABLED:
        graph_res = retrieve_graph_chunks(
            clean_question,
            graph_store=graph_store,
            vector_store=vector_store,
            workspace_id=workspace_id,
            collection_id=collection_id,
            metadata_filters=metadata_filters,
            use_llm_planner=use_llm_graph_planner,
            llm_planner_caller=llm_graph_planner_caller,
            force_graph=False,
        )
        graph_diagnostics = graph_res.get("graph_diagnostics")
        graph_ms = float((graph_diagnostics or {}).get("latency_ms") or 0.0)
        if graph_res.get("graph_available"):
            graph_items = graph_res.get("results") or []
            graph_paths = graph_res.get("graph_paths") or []
            graph_used = bool(graph_items or graph_paths)
        else:
            actual_mode = "hybrid"
            warnings.append(
                "Knowledge graph is unavailable; falling back to Hybrid Search."
            )
    elif selected_mode == "hybrid_graph" and not Config.GRAPH_RETRIEVAL_ENABLED:
        actual_mode = "hybrid"
        warnings.append("Graph retrieval is disabled; using Hybrid Search.")

    fused_candidates = multi_query_reciprocal_rank_fusion(
        query_runs=query_runs,
        rrf_k=k_val,
        dense_weight=d_w,
        bm25_weight=b_w,
        final_top_k=cand_k,
        graph_results=graph_items,
        graph_weight=graph_weight if graph_weight is not None else Config.GRAPH_RRF_WEIGHT,
    )

    rerank_ms = 0.0
    reranker_status = "disabled"
    reranker_model_id = None
    mode_prefix = "Hybrid + Graph Search" if actual_mode == "hybrid_graph" and graph_used else "Hybrid Search"
    retrieval_status_label = f"{mode_prefix} (RRF)"
    final_results = fused_candidates[:final_k]

    if use_rerank and fused_candidates:
        t_rerank = time.perf_counter()
        active_reranker = reranker or CrossEncoderReranker()
        rerank_out = active_reranker.rerank(
            question=clean_question,
            candidates=fused_candidates,
            top_k=final_k,
        )
        rerank_ms = round((time.perf_counter() - t_rerank) * 1000, 2)
        reranker_model_id = rerank_out.get("model_id")
        final_results = rerank_out.get("results", final_results)
        if rerank_out.get("reranked"):
            reranker_status = "applied"
            retrieval_status_label = f"{mode_prefix} + Cross-Encoder"
        else:
            reranker_status = "fallback"
            retrieval_status_label = f"{mode_prefix} (Reranker Fallback)"
            if rerank_out.get("error"):
                warnings.append(
                    f"Cross-encoder reranker unavailable; using Stage 10 RRF ordering ({rerank_out['error']})."
                )
    elif use_rerank:
        reranker_status = "skipped_empty"
        reranker_model_id = (reranker.model_id if reranker else Config.RERANKER_MODEL_ID)
        retrieval_status_label = f"{mode_prefix} + Cross-Encoder"

    evidence_gate = assess_evidence_relevance(
        question=clean_question,
        candidates=final_results,
        min_dense_similarity=min_relevance_score,
    )
    filtered_results = evidence_gate["accepted_chunks"]
    if final_results and not filtered_results:
        warnings.append(
            "Retrieved passages did not pass evidence relevance assessment for the query."
        )

    total_ms = round((time.perf_counter() - t_start) * 1000, 2)
    return {
        "success": True,
        "question": clean_question,
        "retrieval_mode": actual_mode,
        "retrieval_status_label": retrieval_status_label,
        "retrieval_scope": scope_info,
        "results": filtered_results,
        "dense_count": total_dense_items,
        "bm25_count": total_bm25_items,
        "graph_count": len(graph_items),
        "candidate_count": len(fused_candidates),
        "reranker_status": reranker_status,
        "reranker_model_id": reranker_model_id,
        "query_refinement": refinement,
        "graph_paths": graph_paths,
        "graph_diagnostics": graph_diagnostics,
        "evidence_gate": evidence_gate,
        "latency_ms": {
            "refinement_ms": refine_ms,
            "search_ms": search_ms,
            "graph_ms": graph_ms,
            "rerank_ms": rerank_ms,
            "total_ms": total_ms,
        },
        "warnings": list(dict.fromkeys(warnings)),
        "error": None,
    }
