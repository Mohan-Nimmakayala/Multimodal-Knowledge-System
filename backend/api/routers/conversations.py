import re
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Query, Response

from backend.api.dependencies.session import get_session_storage
from backend.api.schemas import (
    ConversationCreateRequest,
    ConversationDetail,
    ConversationListResponse,
    ConversationMoveRequest,
    ConversationMutationResponse,
    ConversationRenameRequest,
)
from runtime_health import get_logger
from src.indexing.vector_store import VectorStore
from src.services.conversation_service import (
    create_conversation,
    delete_conversation,
    get_conversation,
    list_conversations,
    rename_conversation,
    set_conversation_workspace,
)
from src.services.library_service import (
    list_library,
    transfer_conversation_documents_to_workspace,
)
from src.services.workspace_service import get_workspace

router = APIRouter(prefix="/conversations", tags=["conversations"])
logger = get_logger("mkis.api.conversations")
_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


def _validate_id(value: str, label: str) -> str:
    if not value or not _ID_RE.fullmatch(value):
        raise HTTPException(status_code=400, detail=f"Invalid {label} format.")
    return value


@router.get("", response_model=ConversationListResponse)
def api_list_conversations(
    scope: Literal["standalone", "workspace", "all"] = Query(default="all"),
    workspace_id: str | None = Query(default=None),
    storage: dict = Depends(get_session_storage),
):
    if workspace_id is not None:
        _validate_id(workspace_id, "workspace_id")
    if scope == "workspace" and not workspace_id:
        raise HTTPException(status_code=400, detail="workspace_id is required when scope='workspace'.")
    if scope == "standalone" and workspace_id is not None:
        raise HTTPException(status_code=400, detail="workspace_id must not be set when scope='standalone'.")
    try:
        items = list_conversations(
            workspace_id=workspace_id,
            scope=scope,
            conversations_dir=storage["conversations_dir"],
        )
        return {"conversations": items}
    except Exception as exc:
        logger.exception("Failed to list conversations: %s", exc)
        raise HTTPException(status_code=500, detail="Failed to list conversations.")


@router.post("", response_model=ConversationMutationResponse, status_code=201)
def api_create_conversation(
    body: ConversationCreateRequest,
    storage: dict = Depends(get_session_storage),
):
    ws_id = body.workspace_id.strip() if isinstance(body.workspace_id, str) and body.workspace_id.strip() else None
    if ws_id is not None:
        _validate_id(ws_id, "workspace_id")

    try:
        if ws_id is not None:
            ws = get_workspace(ws_id, manifest_path=storage["workspace_manifest_path"])
            if not ws:
                raise HTTPException(status_code=404, detail=f"Workspace '{ws_id}' does not exist.")

        conv = create_conversation(
            workspace_id=ws_id,
            metadata_filters=body.metadata_filters,
            answer_style=body.answer_style,
            title=body.title,
            conversations_dir=storage["conversations_dir"],
        )
        return {"conversation": conv}
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Failed to create conversation: %s", exc)
        raise HTTPException(status_code=500, detail="Failed to create conversation.")


@router.get("/{conversation_id}", response_model=ConversationDetail)
def api_get_conversation(
    conversation_id: str,
    storage: dict = Depends(get_session_storage),
):
    _validate_id(conversation_id, "conversation_id")
    try:
        conv = get_conversation(conversation_id, conversations_dir=storage["conversations_dir"])
    except RuntimeError as exc:
        logger.warning("Corrupted conversation '%s': %s", conversation_id, exc)
        raise HTTPException(status_code=500, detail="Conversation data is corrupted.")
    if not conv:
        raise HTTPException(status_code=404, detail=f"Conversation '{conversation_id}' not found.")
    return conv


@router.patch("/{conversation_id}", response_model=ConversationMutationResponse)
def api_rename_conversation(
    conversation_id: str,
    body: ConversationRenameRequest,
    storage: dict = Depends(get_session_storage),
):
    _validate_id(conversation_id, "conversation_id")
    try:
        res = rename_conversation(
            conversation_id,
            body.title,
            conversations_dir=storage["conversations_dir"],
        )
    except Exception as exc:
        logger.exception("Failed to rename conversation '%s': %s", conversation_id, exc)
        raise HTTPException(status_code=500, detail="Failed to rename conversation.")

    if not res["success"]:
        err = res.get("error") or "Failed to rename conversation."
        low = err.lower()
        if "not found" in low:
            raise HTTPException(status_code=404, detail=err)
        if "corrupted" in low or "invalid schema" in low:
            raise HTTPException(status_code=500, detail="Conversation data is corrupted.")
        raise HTTPException(status_code=400, detail=err)
    return {"conversation": res["conversation"]}


@router.post("/{conversation_id}/move", response_model=ConversationMutationResponse)
def api_move_conversation(
    conversation_id: str,
    body: ConversationMoveRequest,
    storage: dict = Depends(get_session_storage),
):
    _validate_id(conversation_id, "conversation_id")
    target_ws = (
        body.target_workspace_id.strip()
        if isinstance(body.target_workspace_id, str) and body.target_workspace_id.strip()
        else None
    )
    if target_ws is not None:
        _validate_id(target_ws, "target_workspace_id")
        if not get_workspace(target_ws, manifest_path=storage["workspace_manifest_path"]):
            raise HTTPException(status_code=404, detail=f"Workspace '{target_ws}' does not exist.")

    try:
        conv = get_conversation(conversation_id, conversations_dir=storage["conversations_dir"])
    except RuntimeError as exc:
        logger.warning("Corrupted conversation '%s': %s", conversation_id, exc)
        raise HTTPException(status_code=500, detail="Conversation data is corrupted.")
    if not conv:
        raise HTTPException(status_code=404, detail=f"Conversation '{conversation_id}' not found.")

    current_ws = conv.get("workspace_id") or None
    if current_ws == target_ws:
        return {"conversation": conv}

    store = VectorStore(
        persist_dir=storage["chroma_persist_dir"],
        collection_name=storage["chroma_collection_name"],
    )

    if current_ws is None and target_ws is not None:
        conv_docs = list_library(
            vector_store=store,
            manifest_path=storage["library_manifest_path"],
            scope_type="conversation",
            scope_id=conversation_id,
        )
        doc_count = len(conv_docs.get("documents") or [])
        if doc_count > 0 and not body.transfer_documents:
            raise HTTPException(
                status_code=409,
                detail=(
                    f"This conversation has {doc_count} document(s). Confirm moving them into "
                    "the workspace shared library (transfer_documents=true)."
                ),
            )
        if doc_count > 0 and body.transfer_documents:
            transfer_conversation_documents_to_workspace(
                conversation_id=conversation_id,
                target_workspace_id=target_ws,
                vector_store=store,
                upload_dir=storage["upload_dir"],
                manifest_path=storage["library_manifest_path"],
                visual_analysis_dir=storage["visual_analysis_dir"],
                lexical_index_dir=storage["lexical_index_dir"],
            )

    res = set_conversation_workspace(
        conversation_id=conversation_id,
        target_workspace_id=target_ws,
        conversations_dir=storage["conversations_dir"],
    )
    if not res.get("success"):
        raise HTTPException(status_code=400, detail=res.get("error") or "Failed to move conversation.")
    return {"conversation": res["conversation"]}


@router.delete("/{conversation_id}", status_code=204)
def api_delete_conversation(
    conversation_id: str,
    storage: dict = Depends(get_session_storage),
):
    _validate_id(conversation_id, "conversation_id")
    try:
        conv = get_conversation(conversation_id, conversations_dir=storage["conversations_dir"])
        res = delete_conversation(
            conversation_id,
            conversations_dir=storage["conversations_dir"],
        )
    except Exception as exc:
        logger.exception("Failed to delete conversation '%s': %s", conversation_id, exc)
        raise HTTPException(status_code=500, detail="Failed to delete conversation.")

    if not res["success"]:
        err = res.get("error") or "Conversation not found."
        if "not found" in err.lower():
            raise HTTPException(status_code=404, detail=err)
        raise HTTPException(status_code=400, detail=err)

    if conv and not conv.get("workspace_id"):
        try:
            from src.services.library_service import reset_library

            store = VectorStore(
                persist_dir=storage["chroma_persist_dir"],
                collection_name=storage["chroma_collection_name"],
            )
            reset_library(
                vector_store=store,
                upload_dir=storage["upload_dir"],
                manifest_path=storage["library_manifest_path"],
                visual_analysis_dir=storage["visual_analysis_dir"],
                lexical_index_dir=storage["lexical_index_dir"],
                scope_type="conversation",
                scope_id=conversation_id,
            )
        except Exception as exc:
            logger.warning("Failed to clean up standalone conversation library '%s': %s", conversation_id, exc)
    return Response(status_code=204)
