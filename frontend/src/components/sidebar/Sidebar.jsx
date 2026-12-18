import React, { useState } from "react";
import {
  ArrowRightLeft,
  Check,
  FolderKanban,
  FolderOpen,
  MessageSquare,
  MessagesSquare,
  PanelLeftClose,
  Pencil,
  Plus,
  Trash2,
  X,
} from "lucide-react";
import { useApp } from "@/contexts/AppContext";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Separator } from "@/components/ui/separator";

export function Sidebar() {
  const {
    health,
    workspaces,
    viewMode,
    activeWorkspaceId,
    conversations,
    activeConversationId,
    documents,
    libraryLabel,
    sidebarOpen,
    setSidebarOpen,
    setLibraryOpen,
    selectAllChats,
    selectWorkspace,
    startNewChat,
    selectConversation,
    addWorkspace,
    editWorkspace,
    removeWorkspace,
    editConversation,
    moveConversationToScope,
    removeConversation,
  } = useApp();

  const [scopeError, setScopeError] = useState("");
  const [wsFormMode, setWsFormMode] = useState(null); // null | "create" | "rename"
  const [wsNameInput, setWsNameInput] = useState("");
  const [editingConvId, setEditingConvId] = useState(null);
  const [convTitleInput, setConvTitleInput] = useState("");
  const [movingConvId, setMovingConvId] = useState(null);
  const [moveTargetWsId, setMoveTargetWsId] = useState("");
  const [pendingMergeConfirm, setPendingMergeConfirm] = useState(null); // { convId, targetWsId, message }

  const activeWs = workspaces.find((w) => w.workspace_id === activeWorkspaceId) || null;

  const handleWsSubmit = async (e) => {
    e.preventDefault();
    const clean = wsNameInput.trim();
    if (!clean) return;
    setScopeError("");
    try {
      if (wsFormMode === "create") {
        await addWorkspace(clean);
      } else if (wsFormMode === "rename" && activeWorkspaceId) {
        await editWorkspace(activeWorkspaceId, clean);
      }
      setWsFormMode(null);
      setWsNameInput("");
    } catch (err) {
      setScopeError(err?.message || "Workspace operation failed.");
    }
  };

  const handleDeleteWs = async (wsId) => {
    if (!wsId) return;
    setScopeError("");
    try {
      await removeWorkspace(wsId);
    } catch (err) {
      setScopeError(err?.message || "Could not delete workspace.");
    }
  };

  const handleConvRenameSubmit = async (e, convId) => {
    e.preventDefault();
    const clean = convTitleInput.trim();
    if (!clean) return;
    setScopeError("");
    try {
      await editConversation(convId, clean);
      setEditingConvId(null);
    } catch (err) {
      setScopeError(err?.message || "Could not rename conversation.");
    }
  };

  const handleMoveSubmit = async (convId, targetWsId, transferDocuments = false) => {
    setScopeError("");
    try {
      await moveConversationToScope(convId, targetWsId || null, transferDocuments);
      setMovingConvId(null);
      setPendingMergeConfirm(null);
    } catch (err) {
      if (err?.status === 409 && targetWsId) {
        setPendingMergeConfirm({
          convId,
          targetWsId,
          message:
            err?.message ||
            "This conversation has documents. Merge them into the workspace shared library?",
        });
        return;
      }
      setScopeError(err?.message || "Could not move conversation.");
    }
  };

  if (!sidebarOpen) {
    return null;
  }

  return (
    <aside className="flex h-full w-72 shrink-0 flex-col border-r border-zinc-200 bg-zinc-50">
      {/* Branding + Collapse */}
      <div className="flex h-14 items-center justify-between px-3.5 border-b border-zinc-200">
        <span className="truncate text-sm font-semibold tracking-tight text-zinc-900">
          Multimodal Knowledge Assistant
        </span>
        <Button
          variant="ghost"
          size="icon"
          onClick={() => setSidebarOpen(false)}
          aria-label="Collapse sidebar"
        >
          <PanelLeftClose className="h-4 w-4" />
        </Button>
      </div>

      {/* New Chat & All Chats */}
      <div className="p-3 space-y-1.5">
        <Button onClick={startNewChat} className="w-full justify-start" size="sm">
          <Plus className="h-4 w-4" />
          <span>New Chat</span>
        </Button>

        <button
          type="button"
          onClick={selectAllChats}
          className={`flex w-full items-center gap-2 rounded-md px-2.5 py-1.5 text-xs font-medium transition-colors cursor-pointer ${
            viewMode === "all" && !activeWorkspaceId
              ? "bg-zinc-200/80 text-zinc-900"
              : "text-zinc-600 hover:bg-zinc-200/50 hover:text-zinc-900"
          }`}
        >
          <MessagesSquare className="h-3.5 w-3.5 shrink-0" />
          <span>All chats</span>
        </button>
      </div>

      {/* Workspaces */}
      <div className="px-3 space-y-1.5">
        <div className="flex items-center justify-between px-1">
          <span className="text-[11px] font-medium uppercase tracking-wider text-zinc-500">
            Workspaces
          </span>
          <button
            type="button"
            aria-label="Create workspace"
            onClick={() => {
              setWsFormMode("create");
              setWsNameInput("");
            }}
            className="rounded p-1 text-zinc-500 hover:bg-zinc-200/70 hover:text-zinc-900 cursor-pointer"
          >
            <Plus className="h-3.5 w-3.5" />
          </button>
        </div>

        {wsFormMode === "create" && (
          <form onSubmit={handleWsSubmit} className="flex items-center gap-1 pb-1">
            <Input
              value={wsNameInput}
              onChange={(e) => setWsNameInput(e.target.value)}
              placeholder="New workspace name"
              className="h-7 text-xs"
              autoFocus
            />
            <Button type="submit" size="icon" variant="ghost" className="h-7 w-7" aria-label="Save workspace">
              <Check className="h-3.5 w-3.5" />
            </Button>
            <Button
              type="button"
              size="icon"
              variant="ghost"
              className="h-7 w-7"
              onClick={() => setWsFormMode(null)}
              aria-label="Cancel workspace edit"
            >
              <X className="h-3.5 w-3.5" />
            </Button>
          </form>
        )}

        {workspaces.length === 0 ? (
          <p className="px-2 py-1 text-xs text-zinc-400">No workspaces yet.</p>
        ) : (
          <div className="space-y-0.5 max-h-36 overflow-y-auto">
            {workspaces.map((ws) => {
              const isSelected = viewMode === "workspace" && activeWorkspaceId === ws.workspace_id;
              if (isSelected && wsFormMode === "rename") {
                return (
                  <form key={ws.workspace_id} onSubmit={handleWsSubmit} className="flex items-center gap-1 py-0.5">
                    <Input
                      value={wsNameInput}
                      onChange={(e) => setWsNameInput(e.target.value)}
                      placeholder="Rename workspace"
                      className="h-7 text-xs"
                      autoFocus
                    />
                    <Button type="submit" size="icon" variant="ghost" className="h-7 w-7" aria-label="Save workspace">
                      <Check className="h-3.5 w-3.5" />
                    </Button>
                    <Button
                      type="button"
                      size="icon"
                      variant="ghost"
                      className="h-7 w-7"
                      onClick={() => setWsFormMode(null)}
                      aria-label="Cancel workspace edit"
                    >
                      <X className="h-3.5 w-3.5" />
                    </Button>
                  </form>
                );
              }
              return (
                <div
                  key={ws.workspace_id}
                  className={`group flex items-center justify-between rounded-md px-2 py-1.5 text-xs transition-colors ${
                    isSelected
                      ? "bg-zinc-200/80 text-zinc-900 font-medium"
                      : "text-zinc-700 hover:bg-zinc-200/50"
                  }`}
                >
                  <button
                    type="button"
                    onClick={() => selectWorkspace(ws.workspace_id)}
                    className="flex min-w-0 flex-1 items-center gap-2 text-left cursor-pointer"
                  >
                    <FolderKanban className="h-3.5 w-3.5 shrink-0 text-zinc-500" />
                    <span className="truncate">{ws.name}</span>
                  </button>
                  <div className="hidden shrink-0 items-center gap-0.5 group-hover:flex">
                    <button
                      type="button"
                      aria-label={`Rename ${ws.name}`}
                      onClick={() => {
                        if (!isSelected) selectWorkspace(ws.workspace_id);
                        setWsFormMode("rename");
                        setWsNameInput(ws.name || "");
                      }}
                      className="rounded p-1 text-zinc-500 hover:text-zinc-900 cursor-pointer"
                    >
                      <Pencil className="h-3 w-3" />
                    </button>
                    <button
                      type="button"
                      aria-label={`Delete ${ws.name}`}
                      onClick={() => handleDeleteWs(ws.workspace_id)}
                      className="rounded p-1 text-zinc-500 hover:text-red-700 cursor-pointer"
                    >
                      <Trash2 className="h-3 w-3" />
                    </button>
                  </div>
                </div>
              );
            })}
          </div>
        )}

        {scopeError && <p className="px-1 text-xs text-red-600">{scopeError}</p>}
      </div>

      <Separator className="my-3" />

      {/* Conversations */}
      <div className="flex-1 overflow-y-auto px-3 space-y-1">
        <div className="px-1 pb-1 text-[11px] font-medium uppercase tracking-wider text-zinc-500 truncate">
          {activeWs ? `${activeWs.name} Chats` : "Standalone Chats"}
        </div>

        {pendingMergeConfirm && (
          <div className="mb-2 rounded-md border border-amber-200 bg-amber-50 p-2 text-[11px] text-amber-900 space-y-1.5">
            <p>{pendingMergeConfirm.message}</p>
            <div className="flex items-center gap-1.5">
              <Button
                type="button"
                size="sm"
                className="h-6 px-2 text-[11px]"
                onClick={() =>
                  handleMoveSubmit(
                    pendingMergeConfirm.convId,
                    pendingMergeConfirm.targetWsId,
                    true
                  )
                }
              >
                Move &amp; Merge
              </Button>
              <Button
                type="button"
                size="sm"
                variant="ghost"
                className="h-6 px-2 text-[11px]"
                onClick={() => {
                  setPendingMergeConfirm(null);
                  setMovingConvId(null);
                }}
              >
                Cancel
              </Button>
            </div>
          </div>
        )}

        {conversations.length === 0 ? (
          <p className="px-2 py-2 text-xs text-zinc-400">No conversations yet.</p>
        ) : (
          conversations.map((conv) => {
            const isActive = conv.conversation_id === activeConversationId;
            const isEditing = editingConvId === conv.conversation_id;
            const isMoving = movingConvId === conv.conversation_id;

            if (isEditing) {
              return (
                <form
                  key={conv.conversation_id}
                  onSubmit={(e) => handleConvRenameSubmit(e, conv.conversation_id)}
                  className="flex items-center gap-1 py-0.5"
                >
                  <Input
                    value={convTitleInput}
                    onChange={(e) => setConvTitleInput(e.target.value)}
                    className="h-7 text-xs"
                    autoFocus
                  />
                  <Button type="submit" size="icon" variant="ghost" className="h-7 w-7" aria-label="Save conversation title">
                    <Check className="h-3.5 w-3.5" />
                  </Button>
                  <Button
                    type="button"
                    size="icon"
                    variant="ghost"
                    className="h-7 w-7"
                    onClick={() => setEditingConvId(null)}
                    aria-label="Cancel rename"
                  >
                    <X className="h-3.5 w-3.5" />
                  </Button>
                </form>
              );
            }

            return (
              <div key={conv.conversation_id} className="space-y-1">
                <div
                  className={`group flex items-center justify-between rounded-md px-2 py-1.5 text-xs transition-colors ${
                    isActive
                      ? "bg-zinc-200/80 text-zinc-900 font-medium"
                      : "text-zinc-700 hover:bg-zinc-200/50"
                  }`}
                >
                  <button
                    type="button"
                    onClick={() => selectConversation(conv.conversation_id)}
                    className="flex min-w-0 flex-1 items-center gap-2 text-left cursor-pointer"
                  >
                    <MessageSquare className="h-3.5 w-3.5 shrink-0 text-zinc-500" />
                    <span className="truncate">{conv.title || "Untitled"}</span>
                  </button>
                  <div className="hidden shrink-0 items-center gap-0.5 group-hover:flex">
                    <button
                      type="button"
                      aria-label={`Move ${conv.title}`}
                      onClick={() => {
                        setMovingConvId(isMoving ? null : conv.conversation_id);
                        setMoveTargetWsId(conv.workspace_id || workspaces[0]?.workspace_id || "");
                        setPendingMergeConfirm(null);
                      }}
                      className="rounded p-1 text-zinc-500 hover:text-zinc-900 cursor-pointer"
                    >
                      <ArrowRightLeft className="h-3 w-3" />
                    </button>
                    <button
                      type="button"
                      aria-label={`Rename ${conv.title}`}
                      onClick={() => {
                        setEditingConvId(conv.conversation_id);
                        setConvTitleInput(conv.title || "");
                      }}
                      className="rounded p-1 text-zinc-500 hover:text-zinc-900 cursor-pointer"
                    >
                      <Pencil className="h-3 w-3" />
                    </button>
                    <button
                      type="button"
                      aria-label={`Delete ${conv.title}`}
                      onClick={() => removeConversation(conv.conversation_id)}
                      className="rounded p-1 text-zinc-500 hover:text-red-700 cursor-pointer"
                    >
                      <Trash2 className="h-3 w-3" />
                    </button>
                  </div>
                </div>

                {isMoving && (
                  <div className="ml-4 rounded-md border border-zinc-200 bg-white p-2 text-[11px] space-y-1.5">
                    {conv.workspace_id ? (
                      <>
                        <p className="text-zinc-600">
                          Remove from workspace? Workspace documents remain in the workspace.
                        </p>
                        <div className="flex items-center gap-1.5">
                          <Button
                            type="button"
                            size="sm"
                            variant="outline"
                            className="h-6 px-2 text-[11px]"
                            onClick={() => handleMoveSubmit(conv.conversation_id, null, false)}
                          >
                            Remove from workspace
                          </Button>
                          <Button
                            type="button"
                            size="sm"
                            variant="ghost"
                            className="h-6 px-2 text-[11px]"
                            onClick={() => setMovingConvId(null)}
                          >
                            Cancel
                          </Button>
                        </div>
                      </>
                    ) : workspaces.length === 0 ? (
                      <p className="text-zinc-500">Create a workspace first to move this chat.</p>
                    ) : (
                      <>
                        <select
                          aria-label="Destination workspace"
                          value={moveTargetWsId}
                          onChange={(e) => setMoveTargetWsId(e.target.value)}
                          className="h-7 w-full rounded border border-zinc-200 bg-white px-1.5 text-[11px]"
                        >
                          {workspaces.map((w) => (
                            <option key={w.workspace_id} value={w.workspace_id}>
                              {w.name}
                            </option>
                          ))}
                        </select>
                        <div className="flex items-center gap-1.5">
                          <Button
                            type="button"
                            size="sm"
                            className="h-6 px-2 text-[11px]"
                            onClick={() =>
                              handleMoveSubmit(conv.conversation_id, moveTargetWsId, false)
                            }
                          >
                            Move to workspace
                          </Button>
                          <Button
                            type="button"
                            size="sm"
                            variant="ghost"
                            className="h-6 px-2 text-[11px]"
                            onClick={() => setMovingConvId(null)}
                          >
                            Cancel
                          </Button>
                        </div>
                      </>
                    )}
                  </div>
                )}
              </div>
            );
          })
        )}
      </div>

      {/* Footer: Library + Provider Readiness */}
      <div className="border-t border-zinc-200 p-3 space-y-2">
        <Button
          variant="outline"
          size="sm"
          onClick={() => setLibraryOpen(true)}
          className="w-full justify-between"
        >
          <span className="inline-flex items-center gap-2">
            <FolderOpen className="h-4 w-4" />
            <span>{libraryLabel}</span>
          </span>
          <span className="rounded bg-zinc-100 px-1.5 py-0.5 text-[11px] font-medium text-zinc-700">
            {documents.length}
          </span>
        </Button>

        {health && (
          <div className="flex items-center justify-between px-1 text-[11px] text-zinc-500">
            <span>
              AI: {health.usable_provider_available ? "Ready" : "Unavailable"}
            </span>
            <span className="font-mono">
              {health.gemini_configured
                ? "gemini"
                : health.groq_configured
                  ? "groq"
                  : "none"}
            </span>
          </div>
        )}
      </div>
    </aside>
  );
}
