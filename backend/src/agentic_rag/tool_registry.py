import time
from pathlib import Path
from typing import Any

from config import Config
from src.indexing.embedding_service import EmbeddingService
from src.indexing.multilingual_embedding_service import MultilingualEmbeddingService
from src.indexing.multilingual_vector_store import (
    MultilingualVectorStore,
    retrieve_multilingual_chunks,
)
from src.indexing.vector_store import VectorStore
from src.knowledge_graph.graph_retriever import (
    _resolve_chunks_from_chromadb,
    retrieve_graph_chunks,
)
from src.knowledge_graph.graph_store import GraphStore
from src.retrieval.hybrid_retriever import retrieve_hybrid_chunks
from src.retrieval.lexical_retriever import retrieve_bm25_chunks
from src.retrieval.reranker import CrossEncoderReranker
from src.retrieval.retriever import retrieve_relevant_chunks

APPROVED_TOOLS: tuple[str, ...] = (
    "dense_retrieve",
    "bm25_retrieve",
    "hybrid_retrieve",
    "graph_retrieve",
    "hybrid_graph_retrieve",
    "multilingual_dense_retrieve",
    "resolve_evidence",
    "rerank_candidates",
)

_FORBIDDEN_ARG_KEYS = frozenset(
    {
        "workspace_id",
        "collection_id",
        "metadata_filters",
        "file_path",
        "path",
        "sql",
        "command",
        "shell",
        "db_path",
        "script",
        "code",
    }
)


def validate_tool_request(tool_name: str, args: dict[str, Any] | None = None) -> tuple[bool, str | None]:
    """Validate an internal retrieval tool request against the strict allowlist."""
    name = (tool_name or "").strip()
    if name not in APPROVED_TOOLS:
        return False, f"Tool '{name}' is not in the approved internal tool registry."

    req = args if isinstance(args, dict) else {}
    for key in req:
        if str(key).strip().lower() in _FORBIDDEN_ARG_KEYS:
            return False, f"Forbidden argument '{key}' in tool request '{name}'."

    if name in (
        "dense_retrieve",
        "bm25_retrieve",
        "hybrid_retrieve",
        "graph_retrieve",
        "hybrid_graph_retrieve",
        "multilingual_dense_retrieve",
    ):
        q = str(req.get("query") or "").strip()
        if not q:
            return False, f"Tool '{name}' requires a non-empty 'query'."

    if "top_k" in req and req["top_k"] is not None:
        try:
            k = int(req["top_k"])
        except (TypeError, ValueError):
            return False, "Invalid 'top_k' integer."
        if k < 1 or k > Config.AGENT_MAX_TOTAL_CANDIDATES:
            return False, f"'top_k' must be between 1 and {Config.AGENT_MAX_TOTAL_CANDIDATES}."

    if "max_hops" in req and req["max_hops"] is not None:
        try:
            h = int(req["max_hops"])
        except (TypeError, ValueError):
            return False, "Invalid 'max_hops' integer."
        if h < 1 or h > Config.GRAPH_MAX_HOPS:
            return False, f"'max_hops' must be between 1 and {Config.GRAPH_MAX_HOPS}."

    return True, None


class InternalToolRegistry:
    """Trusted server-scoped registry exposing only approved retrieval and reranking tools."""

    def __init__(
        self,
        embedding_service: EmbeddingService | None = None,
        vector_store: VectorStore | None = None,
        graph_store: GraphStore | None = None,
        reranker: CrossEncoderReranker | None = None,
        lexical_index_dir: str | Path = Config.LEXICAL_INDEX_DIR,
        workspace_id: str | None = None,
        collection_id: str | None = None,
        metadata_filters: dict | None = None,
        min_relevance_score: float | None = None,
        multilingual_embedding_service: MultilingualEmbeddingService | None = None,
        multilingual_store: MultilingualVectorStore | None = None,
    ) -> None:
        self.embedding_service = embedding_service
        self.vector_store = vector_store
        self.graph_store = graph_store
        self.reranker = reranker
        self.lexical_index_dir = lexical_index_dir
        self.workspace_id = workspace_id
        self.collection_id = collection_id
        self.metadata_filters = dict(metadata_filters) if isinstance(metadata_filters, dict) else None
        self.min_relevance_score = min_relevance_score
        self.multilingual_embedding_service = multilingual_embedding_service
        self.multilingual_store = multilingual_store

    def execute(self, tool_name: str, args: dict[str, Any] | None = None) -> dict[str, Any]:
        """Validate and execute an approved internal retrieval tool within trusted scope."""
        t0 = time.perf_counter()
        ok, err = validate_tool_request(tool_name, args)
        if not ok:
            return {
                "tool_name": tool_name,
                "success": False,
                "candidates": [],
                "graph_paths": [],
                "diagnostics": {},
                "latency_ms": round((time.perf_counter() - t0) * 1000, 2),
                "error": err,
            }

        req = dict(args or {})
        name = tool_name.strip()
        top_k = int(req.get("top_k") or Config.HYBRID_FINAL_TOP_K)

        try:
            if name == "dense_retrieve":
                res = retrieve_relevant_chunks(
                    req["query"],
                    embedding_service=self.embedding_service,
                    vector_store=self.vector_store,
                    top_k=top_k,
                    min_relevance_score=self.min_relevance_score,
                    workspace_id=self.workspace_id,
                    collection_id=self.collection_id,
                    metadata_filters=self.metadata_filters,
                )
                cands = []
                for rank, item in enumerate(res.get("results") or [], start=1):
                    c = dict(item)
                    c["dense_rank"] = rank
                    c["dense_similarity"] = item.get("relevance_score")
                    c["cosine_distance"] = item.get("distance")
                    c["retrieval_methods"] = ["dense"]
                    cands.append(c)
                return {
                    "tool_name": name,
                    "success": bool(res.get("success")),
                    "candidates": cands,
                    "graph_paths": [],
                    "diagnostics": {"warnings": res.get("warnings", [])},
                    "latency_ms": round((time.perf_counter() - t0) * 1000, 2),
                    "error": res.get("error"),
                }

            if name == "bm25_retrieve":
                res = retrieve_bm25_chunks(
                    req["query"],
                    vector_store=self.vector_store,
                    index_dir=self.lexical_index_dir,
                    top_k=top_k,
                    workspace_id=self.workspace_id,
                    collection_id=self.collection_id,
                    metadata_filters=self.metadata_filters,
                )
                cands = []
                for rank, item in enumerate(res.get("results") or [], start=1):
                    c = dict(item)
                    c["bm25_rank"] = rank
                    c["retrieval_methods"] = ["bm25"]
                    cands.append(c)
                return {
                    "tool_name": name,
                    "success": bool(res.get("success")),
                    "candidates": cands,
                    "graph_paths": [],
                    "diagnostics": {"warnings": res.get("warnings", [])},
                    "latency_ms": round((time.perf_counter() - t0) * 1000, 2),
                    "error": res.get("error"),
                }

            if name in ("hybrid_retrieve", "hybrid_graph_retrieve"):
                rmode = "hybrid_graph" if name == "hybrid_graph_retrieve" else "hybrid"
                res = retrieve_hybrid_chunks(
                    req["query"],
                    mode=rmode,
                    embedding_service=self.embedding_service,
                    vector_store=self.vector_store,
                    lexical_index_dir=self.lexical_index_dir,
                    top_k=top_k,
                    min_relevance_score=self.min_relevance_score,
                    rerank=bool(req.get("rerank", False)),
                    reranker=self.reranker,
                    query_refinement=bool(req.get("query_refinement", False)),
                    use_llm_refinement=bool(req.get("use_llm_refinement", False)),
                    workspace_id=self.workspace_id,
                    collection_id=self.collection_id,
                    metadata_filters=self.metadata_filters,
                    graph_store=self.graph_store,
                    use_llm_graph_planner=bool(req.get("use_llm_graph_planner", False)),
                )
                return {
                    "tool_name": name,
                    "success": bool(res.get("success")),
                    "candidates": res.get("results") or [],
                    "graph_paths": res.get("graph_paths") or [],
                    "diagnostics": {
                        "actual_mode": res.get("retrieval_mode"),
                        "graph_diagnostics": res.get("graph_diagnostics"),
                        "warnings": res.get("warnings", []),
                    },
                    "latency_ms": round((time.perf_counter() - t0) * 1000, 2),
                    "error": res.get("error"),
                }

            if name == "graph_retrieve":
                res = retrieve_graph_chunks(
                    req["query"],
                    graph_store=self.graph_store,
                    vector_store=self.vector_store,
                    workspace_id=self.workspace_id,
                    collection_id=self.collection_id,
                    metadata_filters=self.metadata_filters,
                    max_hops=req.get("max_hops"),
                    max_candidate_chunks=top_k,
                    use_llm_planner=bool(req.get("use_llm_graph_planner", False)),
                    force_graph=True,
                )
                return {
                    "tool_name": name,
                    "success": bool(res.get("graph_available")) and bool(res.get("success")),
                    "candidates": res.get("results") or [],
                    "graph_paths": res.get("graph_paths") or [],
                    "diagnostics": res.get("graph_diagnostics") or {},
                    "latency_ms": round((time.perf_counter() - t0) * 1000, 2),
                    "error": res.get("error"),
                }

            if name == "multilingual_dense_retrieve":
                res = retrieve_multilingual_chunks(
                    req["query"],
                    embedding_service=self.multilingual_embedding_service,
                    authoritative_store=self.vector_store,
                    multilingual_store=self.multilingual_store,
                    top_k=top_k,
                    workspace_id=self.workspace_id,
                    collection_id=self.collection_id,
                    metadata_filters=self.metadata_filters,
                )
                return {
                    "tool_name": name,
                    "success": bool(res.get("success")),
                    "candidates": res.get("results") or [],
                    "graph_paths": [],
                    "diagnostics": {"warnings": res.get("warnings", [])},
                    "latency_ms": round((time.perf_counter() - t0) * 1000, 2),
                    "error": res.get("error"),
                }

            if name == "resolve_evidence":
                chunk_ids = [str(cid) for cid in (req.get("chunk_ids") or []) if cid]
                vstore = self.vector_store or VectorStore()
                resolved, rejected = _resolve_chunks_from_chromadb(
                    vector_store=vstore,
                    chunk_ids=chunk_ids,
                    workspace_id=self.workspace_id,
                    collection_id=self.collection_id,
                    metadata_filters=self.metadata_filters,
                )
                return {
                    "tool_name": name,
                    "success": True,
                    "candidates": list(resolved.values()),
                    "graph_paths": [],
                    "diagnostics": {"rejected": rejected},
                    "latency_ms": round((time.perf_counter() - t0) * 1000, 2),
                    "error": None,
                }

            if name == "rerank_candidates":
                cands = list(req.get("candidates") or [])
                q_text = str(req.get("query") or "").strip()
                active_reranker = self.reranker or CrossEncoderReranker()
                out = active_reranker.rerank(question=q_text, candidates=cands, top_k=top_k)
                return {
                    "tool_name": name,
                    "success": bool(out.get("success")),
                    "candidates": out.get("results") or [],
                    "graph_paths": [],
                    "diagnostics": {
                        "reranker_status": out.get("reranker_status"),
                        "model_id": out.get("model_id"),
                    },
                    "latency_ms": round((time.perf_counter() - t0) * 1000, 2),
                    "error": out.get("error"),
                }
        except Exception as exc:
            return {
                "tool_name": name,
                "success": False,
                "candidates": [],
                "graph_paths": [],
                "diagnostics": {},
                "latency_ms": round((time.perf_counter() - t0) * 1000, 2),
                "error": str(exc),
            }
