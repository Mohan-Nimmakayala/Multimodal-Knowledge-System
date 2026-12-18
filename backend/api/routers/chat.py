import re
import uuid
from typing import Any

from fastapi import APIRouter, Depends, HTTPException
from fastapi.concurrency import run_in_threadpool

from backend.api.dependencies.runtime import get_embedding_service
from backend.api.dependencies.session import get_session_storage
from backend.api.schemas import ChatAskRequest, ChatAskResponse
from config import Config
from runtime_health import get_logger
from src.indexing.embedding_service import EmbeddingService
from src.indexing.vector_store import VectorStore
from src.qa.answer_generator import AnswerGenerator, INSUFFICIENT_EVIDENCE_MESSAGE
from src.qa.gemini_client import DEFAULT_GEMINI_MODEL, sanitize_provider_error
from src.qa.provider_router import get_provider_status
from src.services.conversation_service import (
    _snapshot_citations,
    add_message,
    create_conversation,
    get_conversation,
)
from src.services.question_service import answer_question
from src.services.workspace_service import get_workspace

router = APIRouter(prefix="/chat", tags=["chat"])
logger = get_logger("mkis.api.chat")
_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
GEMINI_OPENAI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai"


def _validate_id(value: str, label: str) -> str:
    if not value or not _ID_RE.fullmatch(value):
        raise HTTPException(status_code=400, detail=f"Invalid {label} format.")
    return value


def _sanitize_text(text: str | None, *secrets: str) -> str | None:
    if text is None:
        return None
    if not str(text):
        return ""
    return sanitize_provider_error(str(text), Config.GEMINI_API_KEY, Config.GROQ_API_KEY, *secrets)


def _sanitize_evidence_gate(gate: dict[str, Any] | None) -> dict[str, Any]:
    if not isinstance(gate, dict):
        return {}
    return {
        "sufficient": bool(gate.get("sufficient")),
        "accepted_count": int(gate.get("accepted_count") or 0),
        "rejected_count": int(gate.get("rejected_count") or 0),
        "focus_concepts": list(gate.get("focus_concepts") or []),
        "diagnostics": list(gate.get("diagnostics") or []),
    }


def _build_gemini_generator() -> AnswerGenerator:
    api_key = (Config.GEMINI_API_KEY or "").strip()
    model = (Config.GEMINI_MODEL or "gemini-3.6-flash").strip() or "gemini-3.6-flash"
    timeout = max(int(Config.LLM_TIMEOUT_SECONDS or 30), 30)
    return AnswerGenerator(
        provider="auto",
        api_key=api_key,
        model=model,
        base_url=GEMINI_OPENAI_BASE_URL,
        timeout=timeout,
    )


def _citation_validation_status(answer_mode: str, error_category: str | None) -> str:
    if answer_mode == "llm_generated":
        return "valid"
    if error_category in ("invalid_citations", "missing_citations"):
        return error_category
    if answer_mode == "insufficient_evidence":
        return "not_applicable"
    return "skipped"


@router.post("/ask", response_model=ChatAskResponse)
async def api_chat_ask(
    body: ChatAskRequest,
    storage: dict = Depends(get_session_storage),
    embedding_service: EmbeddingService = Depends(get_embedding_service),
):
    req_ws_id = body.workspace_id.strip() if isinstance(body.workspace_id, str) and body.workspace_id.strip() else None
    if req_ws_id is not None:
        _validate_id(req_ws_id, "workspace_id")
    if body.conversation_id is not None:
        _validate_id(body.conversation_id, "conversation_id")

    conv_dir = storage["conversations_dir"]
    if body.conversation_id is not None:
        try:
            conv = get_conversation(body.conversation_id, conversations_dir=conv_dir)
        except RuntimeError as exc:
            logger.warning("Corrupted conversation '%s': %s", body.conversation_id, exc)
            raise HTTPException(status_code=500, detail="Conversation data is corrupted.")
        if not conv:
            raise HTTPException(
                status_code=404,
                detail=f"Conversation '{body.conversation_id}' not found.",
            )
        canonical_ws_id = conv.get("workspace_id") or None
        if body.workspace_id is not None and req_ws_id != canonical_ws_id:
            raise HTTPException(
                status_code=409,
                detail="Requested workspace does not match the conversation's workspace.",
            )
        conv_id = body.conversation_id
        ws_id = canonical_ws_id
        prior_msgs = list(conv.get("messages") or [])
    else:
        if req_ws_id is not None:
            if not get_workspace(req_ws_id, manifest_path=storage["workspace_manifest_path"]):
                raise HTTPException(status_code=404, detail=f"Workspace '{req_ws_id}' does not exist.")
        created = create_conversation(
            workspace_id=req_ws_id,
            answer_style=body.answer_style_preference,
            conversations_dir=conv_dir,
        )
        conv_id = created["conversation_id"]
        ws_id = req_ws_id
        prior_msgs = []

    scope_type = "workspace" if ws_id else "conversation"
    scope_id = ws_id if ws_id else conv_id

    user_add_res = add_message(
        conv_id,
        role="user",
        content=body.question,
        original_question=body.question,
        conversations_dir=conv_dir,
    )
    if not user_add_res.get("success"):
        raise HTTPException(
            status_code=500,
            detail=user_add_res.get("error") or "Failed to persist user message.",
        )
    user_msg = user_add_res.get("message")

    generator = _build_gemini_generator()
    secret = generator.api_key
    vector_store = VectorStore(
        persist_dir=storage["chroma_persist_dir"],
        collection_name=storage["chroma_collection_name"],
    )

    try:
        qa_res = await run_in_threadpool(
            answer_question,
            question=body.question,
            embedding_service=embedding_service,
            vector_store=vector_store,
            answer_generator=generator,
            retrieval_mode=Config.RETRIEVAL_MODE,
            lexical_index_dir=storage["lexical_index_dir"],
            use_llm_refinement=False,
            use_llm_graph_planner=False,
            use_llm_agent_planner=False,
            use_llm_evidence_assessor=False,
            workspace_id=ws_id,
            scope_type=scope_type,
            scope_id=scope_id,
            conversation_messages=prior_msgs,
            answer_style_preference=body.answer_style_preference,
            conversation_id=conv_id,
        )
    except Exception as exc:
        logger.exception("Chat QA execution failed: %s", exc)
        safe_err = _sanitize_text(str(exc), secret) or "Question-answering pipeline failed."
        qa_res = {
            "success": False,
            "answer": (
                "Relevant document passages could not be processed because an internal "
                "question-answering error occurred."
            ),
            "answer_mode": "generation_unavailable",
            "evidence_sufficient": False,
            "citations": [],
            "warnings": [safe_err],
            "error": safe_err,
            "provider": generator.provider,
            "model": generator.model,
            "provider_error_category": "internal_error",
            "retrieval_mode": Config.RETRIEVAL_MODE,
            "candidate_count": 0,
            "retrieved_chunks": [],
        }

    answer_mode = qa_res.get("answer_mode") or "insufficient_evidence"
    answer_text = (_sanitize_text(qa_res.get("answer") or "", secret) or "").strip()
    if answer_mode == "insufficient_evidence" and not answer_text:
        answer_text = INSUFFICIENT_EVIDENCE_MESSAGE

    raw_citations = [] if answer_mode == "insufficient_evidence" else (qa_res.get("citations") or [])
    citations = _snapshot_citations(raw_citations)
    safe_warnings = [
        _sanitize_text(str(w), secret) or ""
        for w in (qa_res.get("warnings") or [])
        if str(w).strip()
    ]
    safe_error = _sanitize_text(qa_res.get("error"), secret)
    provider_err_cat = qa_res.get("provider_error_category")

    assistant_status = "completed" if qa_res.get("success") else "failed"
    assistant_add_res = add_message(
        conv_id,
        role="assistant",
        content=answer_text or safe_error or "",
        contextualized_query=qa_res.get("contextualized_query", ""),
        retrieval_scope=qa_res.get("retrieval_scope"),
        citations=citations,
        answer_mode=answer_mode,
        retrieval_status_label=qa_res.get("retrieval_status_label", ""),
        graph_paths=qa_res.get("graph_paths"),
        graph_diagnostics=qa_res.get("graph_diagnostics"),
        agent_diagnostics=qa_res.get("agent_diagnostics"),
        language=qa_res.get("query_language", ""),
        status=assistant_status,
        conversations_dir=conv_dir,
    )
    if not assistant_add_res.get("success"):
        raise HTTPException(
            status_code=500,
            detail=assistant_add_res.get("error") or "Failed to persist assistant message.",
        )

    conv_after = assistant_add_res.get("conversation") or {}
    p_status = get_provider_status()
    primary_prov = qa_res.get("primary_provider") or p_status["primary_provider"]
    primary_cfg = (
        p_status["gemini_configured"]
        if primary_prov == "gemini"
        else p_status["groq_configured"]
    )
    primary_mdl = (
        (Config.GEMINI_MODEL or DEFAULT_GEMINI_MODEL).strip() or DEFAULT_GEMINI_MODEL
        if primary_prov == "gemini"
        else Config.GROQ_TEXT_MODEL
    )
    diagnostics = {
        "request_id": uuid.uuid4().hex[:12],
        "retrieval_mode": qa_res.get("retrieval_mode"),
        "retrieval_status_label": qa_res.get("retrieval_status_label"),
        "retrieved_count": len(qa_res.get("retrieved_chunks") or []),
        "candidate_count": int(qa_res.get("candidate_count") or 0),
        "reranker_status": qa_res.get("reranker_status"),
        "reranker_model_id": qa_res.get("reranker_model_id"),
        "evidence_gate": _sanitize_evidence_gate(qa_res.get("evidence_gate")),
        "latency": {
            "retrieval_ms": qa_res.get("retrieval_latency_ms") or {},
            "generation_seconds": qa_res.get("generation_time_seconds"),
        },
        "provider": qa_res.get("provider") or generator.provider,
        "model": qa_res.get("model") or generator.model,
        "fallback_triggered": bool(qa_res.get("fallback_triggered", False)),
        "primary_provider": primary_prov,
        "primary_configured": bool(primary_cfg),
        "primary_model": primary_mdl,
        "primary_error_category": qa_res.get("primary_error_category"),
        "fallback_error_category": qa_res.get("fallback_error_category"),
        "provider_error_category": provider_err_cat,
        "citation_validation_status": _citation_validation_status(answer_mode, provider_err_cat),
        "query_language": qa_res.get("query_language"),
        "response_language": qa_res.get("response_language") or body.response_language,
        "answer_style_preference": qa_res.get("answer_style_preference") or body.answer_style_preference,
    }

    return ChatAskResponse(
        success=bool(qa_res.get("success")),
        conversation_id=conv_id,
        conversation_title=conv_after.get("title"),
        answer=answer_text,
        answer_mode=answer_mode,
        evidence_sufficient=bool(qa_res.get("evidence_sufficient")),
        citations=citations,
        warnings=safe_warnings,
        error=safe_error,
        user_message=user_msg,
        assistant_message=assistant_add_res.get("message"),
        diagnostics=diagnostics,
    )
