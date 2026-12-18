from pathlib import Path
from typing import Any

from config import Config
from src.analytics.telemetry_service import record_qa_telemetry
from src.indexing.embedding_service import EmbeddingService
from src.indexing.multilingual_embedding_service import MultilingualEmbeddingService
from src.indexing.multilingual_vector_store import (
    MultilingualVectorStore,
    retrieve_multilingual_chunks,
)
from src.indexing.vector_store import VectorStore
from src.knowledge_graph.graph_store import GraphStore
from src.qa.answer_generator import AnswerGenerator
from src.retrieval.hybrid_retriever import retrieve_hybrid_chunks
from src.retrieval.reranker import CrossEncoderReranker
from src.services.conversation_context import (
    build_bounded_context,
    contextualize_follow_up,
)
from src.services.language_service import detect_query_language


def answer_question(
    question: str,
    embedding_service: EmbeddingService | None = None,
    vector_store: VectorStore | None = None,
    answer_generator: AnswerGenerator | None = None,
    top_k: int | None = None,
    min_relevance_score: float | None = None,
    retrieval_mode: str | None = None,
    lexical_index_dir: str | Path = Config.LEXICAL_INDEX_DIR,
    rerank: bool | None = None,
    reranker: CrossEncoderReranker | None = None,
    query_refinement: bool | None = None,
    use_llm_refinement: bool = True,
    llm_refinement_caller: Any = None,
    workspace_id: str | None = None,
    collection_id: str | None = None,
    metadata_filters: dict | None = None,
    scope_type: str | None = None,
    scope_id: str | None = None,
    conversation_messages: list[dict] | None = None,
    answer_style_preference: str = "balanced",
    use_conversation_context: bool = True,
    contextualizer_caller: Any = None,
    graph_store: GraphStore | None = None,
    use_llm_graph_planner: bool = True,
    llm_graph_planner_caller: Any = None,
    use_llm_agent_planner: bool = True,
    llm_agent_planner_caller: Any = None,
    use_llm_evidence_assessor: bool = False,
    llm_evidence_assessor_caller: Any = None,
    multilingual_embedding_service: MultilingualEmbeddingService | None = None,
    multilingual_store: MultilingualVectorStore | None = None,
    conversation_id: str | None = None,
) -> dict:
    """End-to-end question workflow: contextualize, refine, scoped retrieve, rerank, cite, and answer."""
    lang_info = detect_query_language(question)
    selected_mode = (retrieval_mode or Config.RETRIEVAL_MODE).strip().lower()
    if selected_mode == "agentic" and Config.AGENTIC_RAG_ENABLED:
        from src.agentic_rag.agent_controller import run_agentic_rag

        res = run_agentic_rag(
            question=question,
            embedding_service=embedding_service,
            vector_store=vector_store,
            answer_generator=answer_generator,
            graph_store=graph_store,
            reranker=reranker,
            lexical_index_dir=lexical_index_dir,
            top_k=top_k,
            min_relevance_score=min_relevance_score,
            rerank=rerank,
            workspace_id=workspace_id,
            collection_id=collection_id,
            metadata_filters=metadata_filters,
            conversation_messages=conversation_messages,
            answer_style_preference=answer_style_preference,
            use_conversation_context=use_conversation_context,
            contextualizer_caller=contextualizer_caller,
            use_llm_planner=use_llm_agent_planner,
            llm_planner_caller=llm_agent_planner_caller,
            use_llm_assessor=use_llm_evidence_assessor,
            llm_assessor_caller=llm_evidence_assessor_caller,
        )
        res["query_language"] = lang_info["language_code"]
        res["response_language"] = lang_info["response_language_code"]
        record_qa_telemetry(
            res,
            question=question,
            conversation_id=conversation_id,
            workspace_id=workspace_id,
            collection_id=collection_id,
            language=lang_info["language_code"],
        )
        return res

    if selected_mode == "multilingual":
        bounded_history = build_bounded_context(conversation_messages)
        ctx_info = contextualize_follow_up(
            question=question,
            recent_messages=bounded_history,
            enabled=use_conversation_context,
            use_llm=use_llm_refinement,
            llm_caller=contextualizer_caller,
        )
        retrieval_query = ctx_info["contextualized_query"] or question
        original_question = ctx_info["original_question"] or (question.strip() if isinstance(question, str) else "")
        ml_res = retrieve_multilingual_chunks(
            question=retrieval_query,
            embedding_service=multilingual_embedding_service,
            authoritative_store=vector_store,
            multilingual_store=multilingual_store,
            top_k=top_k or Config.RETRIEVAL_TOP_K,
            min_relevance_score=min_relevance_score,
            workspace_id=workspace_id,
            collection_id=collection_id,
            metadata_filters=metadata_filters,
        )
        generator = answer_generator or AnswerGenerator()
        result = generator.generate_answer(
            question=original_question,
            retrieved_chunks=ml_res.get("results") or [],
            warnings=ml_res.get("warnings") or [],
            conversation_history=bounded_history,
            answer_style_preference=answer_style_preference,
        )
        result.update({
            "contextualized_query": retrieval_query,
            "conversation_context": ctx_info,
            "answer_style_preference": answer_style_preference,
            "retrieval_mode": "multilingual",
            "retrieval_status_label": "Multilingual Dense Search",
            "retrieval_scope": {"workspace_id": workspace_id, "collection_id": collection_id, "metadata_filters": metadata_filters or {}},
            "candidate_count": len(ml_res.get("results") or []),
            "query_language": lang_info["language_code"],
            "response_language": lang_info["response_language_code"],
        })
        record_qa_telemetry(
            result,
            question=original_question,
            conversation_id=conversation_id,
            workspace_id=workspace_id,
            collection_id=collection_id,
            language=lang_info["language_code"],
        )
        return result

    bounded_history = build_bounded_context(conversation_messages)
    ctx_info = contextualize_follow_up(
        question=question,
        recent_messages=bounded_history,
        enabled=use_conversation_context,
        use_llm=use_llm_refinement,
        llm_caller=contextualizer_caller,
    )
    retrieval_query = ctx_info["contextualized_query"] or question
    original_question = ctx_info["original_question"] or (question.strip() if isinstance(question, str) else "")

    retrieval = retrieve_hybrid_chunks(
        question=retrieval_query,
        mode=retrieval_mode,
        embedding_service=embedding_service,
        vector_store=vector_store,
        lexical_index_dir=lexical_index_dir,
        top_k=top_k,
        min_relevance_score=min_relevance_score,
        rerank=rerank,
        reranker=reranker,
        query_refinement=query_refinement,
        use_llm_refinement=use_llm_refinement,
        llm_refinement_caller=llm_refinement_caller,
        workspace_id=workspace_id,
        collection_id=collection_id,
        metadata_filters=metadata_filters,
        scope_type=scope_type,
        scope_id=scope_id,
        graph_store=graph_store,
        use_llm_graph_planner=use_llm_graph_planner,
        llm_graph_planner_caller=llm_graph_planner_caller,
    )

    if not retrieval["success"]:
        return {
            "success": False,
            "question": original_question or retrieval["question"],
            "contextualized_query": retrieval_query,
            "conversation_context": ctx_info,
            "answer": "",
            "answer_mode": "insufficient_evidence",
            "retrieval_mode": retrieval.get("retrieval_mode", Config.RETRIEVAL_MODE),
            "retrieval_status_label": retrieval.get("retrieval_status_label", "Hybrid Search"),
            "retrieval_scope": retrieval.get("retrieval_scope"),
            "reranker_status": retrieval.get("reranker_status", "not_applicable"),
            "reranker_model_id": retrieval.get("reranker_model_id"),
            "candidate_count": retrieval.get("candidate_count", 0),
            "query_refinement": retrieval.get("query_refinement"),
            "graph_paths": retrieval.get("graph_paths", []),
            "graph_diagnostics": retrieval.get("graph_diagnostics"),
            "retrieval_latency_ms": retrieval.get("latency_ms", {}),
            "evidence_sufficient": False,
            "retrieved_chunks": [],
            "citations": [],
            "warnings": retrieval.get("warnings", []),
            "error": retrieval["error"],
        }

    generator = answer_generator or AnswerGenerator()
    result = generator.generate_answer(
        question=original_question,
        retrieved_chunks=retrieval["results"],
        warnings=retrieval.get("warnings", []),
        conversation_history=bounded_history,
        answer_style_preference=answer_style_preference,
        graph_paths=retrieval.get("graph_paths"),
    )
    result["contextualized_query"] = retrieval_query
    result["conversation_context"] = ctx_info
    result["answer_style_preference"] = answer_style_preference
    result["retrieval_mode"] = retrieval.get("retrieval_mode", Config.RETRIEVAL_MODE)
    result["retrieval_status_label"] = retrieval.get("retrieval_status_label", "Hybrid Search")
    result["retrieval_scope"] = retrieval.get("retrieval_scope")
    result["reranker_status"] = retrieval.get("reranker_status", "not_applicable")
    result["reranker_model_id"] = retrieval.get("reranker_model_id")
    result["candidate_count"] = retrieval.get("candidate_count", len(retrieval["results"]))
    result["query_refinement"] = retrieval.get("query_refinement")
    result["graph_paths"] = retrieval.get("graph_paths", [])
    result["graph_diagnostics"] = retrieval.get("graph_diagnostics")
    result["evidence_gate"] = retrieval.get("evidence_gate")
    result["retrieval_latency_ms"] = retrieval.get("latency_ms", {})
    result["query_language"] = lang_info["language_code"]
    result["response_language"] = lang_info["response_language_code"]
    record_qa_telemetry(
        result,
        question=original_question,
        conversation_id=conversation_id,
        workspace_id=workspace_id,
        collection_id=collection_id,
        language=lang_info["language_code"],
    )
    return result
