from __future__ import annotations

from typing import Any
from pydantic import BaseModel, Field, field_validator


class WorkspaceCreateRequest(BaseModel):
    name: str = Field(..., description="Display name for the new workspace")


class WorkspaceRenameRequest(BaseModel):
    name: str = Field(..., description="New display name for the workspace")


class WorkspaceItem(BaseModel):
    workspace_id: str
    name: str
    is_default: bool = False
    created_at: str | None = None
    updated_at: str | None = None


class WorkspaceListResponse(BaseModel):
    workspaces: list[WorkspaceItem]


class WorkspaceMutationResponse(BaseModel):
    workspace: WorkspaceItem


class ConversationCreateRequest(BaseModel):
    workspace_id: str | None = None
    title: str = "New Conversation"
    answer_style: str = "balanced"
    metadata_filters: dict[str, Any] | None = None


class ConversationRenameRequest(BaseModel):
    title: str = Field(..., description="New conversation title")


class ConversationMoveRequest(BaseModel):
    target_workspace_id: str | None = Field(
        default=None,
        description="Destination workspace_id, or null to detach into standalone All chats.",
    )
    transfer_documents: bool = Field(
        default=False,
        description="When moving a standalone conversation with documents into a workspace, merge its documents into the workspace library.",
    )


class ConversationSummary(BaseModel):
    conversation_id: str
    title: str
    created_at: str | None = None
    updated_at: str | None = None
    workspace_id: str | None = None
    scope_type: str = "conversation"
    scope_id: str | None = None
    answer_style: str = "balanced"
    message_count: int = 0


class ConversationListResponse(BaseModel):
    conversations: list[ConversationSummary]


class ConversationDetail(BaseModel):
    conversation_id: str
    title: str
    created_at: str | None = None
    updated_at: str | None = None
    workspace_id: str | None = None
    scope_type: str = "conversation"
    scope_id: str | None = None
    metadata_filters: dict[str, Any] = Field(default_factory=dict)
    answer_style: str = "balanced"
    messages: list[dict[str, Any]] = Field(default_factory=list)


class ConversationMutationResponse(BaseModel):
    conversation: ConversationDetail


ALLOWED_CHAT_ANSWER_STYLES = ("balanced", "concise", "detailed", "structured")
ALLOWED_CHAT_RESPONSE_LANGUAGES = ("auto", "en", "hi", "te", "ta")
MAX_CHAT_QUESTION_LENGTH = 4000


class ChatAskRequest(BaseModel):
    question: str = Field(..., description="Natural-language user question")
    workspace_id: str | None = None
    conversation_id: str | None = None
    answer_style_preference: str = "balanced"
    response_language: str = "auto"

    @field_validator("question")
    @classmethod
    def validate_question(cls, value: str) -> str:
        clean = (value or "").strip()
        if not clean:
            raise ValueError("Question must not be empty.")
        if len(clean) > MAX_CHAT_QUESTION_LENGTH:
            raise ValueError(
                f"Question exceeds maximum allowed length of {MAX_CHAT_QUESTION_LENGTH} characters."
            )
        return clean

    @field_validator("answer_style_preference")
    @classmethod
    def validate_answer_style(cls, value: str) -> str:
        clean = (value or "balanced").strip().lower()
        if clean not in ALLOWED_CHAT_ANSWER_STYLES:
            raise ValueError(
                f"Unsupported answer_style_preference '{value}'. "
                f"Allowed values: {', '.join(ALLOWED_CHAT_ANSWER_STYLES)}."
            )
        return clean

    @field_validator("response_language")
    @classmethod
    def validate_response_language(cls, value: str) -> str:
        clean = (value or "auto").strip().lower()
        if clean not in ALLOWED_CHAT_RESPONSE_LANGUAGES:
            raise ValueError(
                f"Unsupported response_language '{value}'. "
                f"Allowed values: {', '.join(ALLOWED_CHAT_RESPONSE_LANGUAGES)}."
            )
        return clean


class ChatAskResponse(BaseModel):
    success: bool
    conversation_id: str
    conversation_title: str | None = None
    answer: str
    answer_mode: str
    evidence_sufficient: bool
    citations: list[dict[str, Any]] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    error: str | None = None
    user_message: dict[str, Any] | None = None
    assistant_message: dict[str, Any] | None = None
    diagnostics: dict[str, Any] = Field(default_factory=dict)
