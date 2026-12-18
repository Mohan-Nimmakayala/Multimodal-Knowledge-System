import React, { useEffect, useRef, useState } from "react";
import {
  AlertCircle,
  AlertTriangle,
  ArrowUp,
  BookOpen,
  FileText,
  FolderOpen,
  Loader2,
  Menu,
  RotateCcw,
} from "lucide-react";
import { useApp } from "@/contexts/AppContext";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Textarea } from "@/components/ui/textarea";
import { DiagnosticsPanel } from "@/components/chat/DiagnosticsPanel";
import { MarkdownMessage } from "@/components/chat/MarkdownMessage";

export function ChatArea() {
  const {
    activeConversationTitle,
    messages,
    conversationLoading,
    documents,
    libraryLabel,
    activeWorkspaceId,
    isSending,
    chatError,
    failedQuestion,
    answerStylePreference,
    setAnswerStylePreference,
    responseLanguage,
    setResponseLanguage,
    sidebarOpen,
    setSidebarOpen,
    setLibraryOpen,
    sendMessage,
    openCitationPreview,
    activeCitation,
  } = useApp();

  const [draft, setDraft] = useState("");
  const endRef = useRef(null);

  useEffect(() => {
    if (endRef.current && typeof endRef.current.scrollIntoView === "function") {
      endRef.current.scrollIntoView({ behavior: "smooth" });
    }
  }, [messages.length, isSending]);

  const handleSubmit = async (e) => {
    if (e) e.preventDefault();
    const trimmed = draft.trim();
    if (!trimmed || isSending) return;
    setDraft("");
    await sendMessage(trimmed);
  };

  const handleKeyDown = (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      handleSubmit();
    }
  };

  const handleRetry = async () => {
    if (!failedQuestion || isSending) return;
    await sendMessage(failedQuestion);
  };

  return (
    <div className="flex h-full min-w-0 flex-1 flex-col bg-white">
      {/* Header */}
      <header className="flex h-14 shrink-0 items-center justify-between border-b border-zinc-200 px-4">
        <div className="flex items-center gap-2.5 min-w-0">
          {!sidebarOpen && (
            <Button
              variant="ghost"
              size="icon"
              onClick={() => setSidebarOpen(true)}
              aria-label="Open sidebar"
            >
              <Menu className="h-4 w-4" />
            </Button>
          )}
          <h1 className="truncate text-sm font-semibold text-zinc-900">
            {activeConversationTitle || "New Conversation"}
          </h1>
        </div>

        <div className="flex items-center gap-2">
          <select
            aria-label="Answer style"
            value={answerStylePreference}
            onChange={(e) => setAnswerStylePreference(e.target.value)}
            className="h-8 rounded-md border border-zinc-200 bg-white px-2 text-xs text-zinc-700 focus:outline-none focus:ring-2 focus:ring-zinc-950"
          >
            <option value="balanced">Balanced</option>
            <option value="concise">Concise</option>
            <option value="detailed">Detailed</option>
            <option value="structured">Structured</option>
          </select>

          <select
            aria-label="Response language"
            value={responseLanguage}
            onChange={(e) => setResponseLanguage(e.target.value)}
            className="h-8 rounded-md border border-zinc-200 bg-white px-2 text-xs text-zinc-700 focus:outline-none focus:ring-2 focus:ring-zinc-950"
          >
            <option value="auto">Auto Lang</option>
            <option value="en">English</option>
            <option value="hi">Hindi</option>
            <option value="te">Telugu</option>
            <option value="ta">Tamil</option>
          </select>

          <Button
            variant="outline"
            size="sm"
            onClick={() => setLibraryOpen(true)}
            className="hidden sm:inline-flex"
          >
            <FolderOpen className="h-3.5 w-3.5" />
            <span>{libraryLabel} ({documents.length})</span>
          </Button>
        </div>
      </header>

      {/* Messages */}
      <div className="flex-1 overflow-y-auto px-4 py-6">
        <div className="mx-auto max-w-3xl space-y-6">
          {conversationLoading ? (
            <div className="flex items-center justify-center py-16 text-sm text-zinc-500 gap-2">
              <Loader2 className="h-4 w-4 animate-spin" />
              <span>Loading conversation...</span>
            </div>
          ) : messages.length === 0 ? (
            <div className="flex flex-col items-center justify-center py-16 text-center">
              <div className="mb-3 rounded-full border border-zinc-200 bg-zinc-50 p-3">
                <BookOpen className="h-6 w-6 text-zinc-700" />
              </div>
              <h2 className="text-lg font-semibold text-zinc-900">
                Ask your Knowledge Base
              </h2>
              <p className="mt-1 max-w-md text-sm text-zinc-500">
                Upload PDF, DOCX, TXT, or image files to the active library, then ask
                questions grounded in your documents with traceable citations.
              </p>
              <div className="mt-5 flex flex-wrap items-center justify-center gap-2">
                <Button variant="outline" size="sm" onClick={() => setLibraryOpen(true)}>
                  <FolderOpen className="h-3.5 w-3.5" />
                  <span>Manage Documents ({documents.length})</span>
                </Button>
              </div>
            </div>
          ) : (
            messages.map((msg, idx) => {
              const isUser = msg.role === "user";
              const mode = msg.answer_mode || "";
              const citations = Array.isArray(msg.citations) ? msg.citations : [];

              if (isUser) {
                return (
                  <div key={msg.message_id || idx} className="flex justify-end">
                    <div className="max-w-[82%] rounded-2xl bg-zinc-900 px-4 py-2.5 text-sm text-zinc-50 whitespace-pre-wrap">
                      {msg.original_question || msg.content}
                    </div>
                  </div>
                );
              }

              return (
                <div key={msg.message_id || idx} className="space-y-2.5">
                  {mode === "insufficient_evidence" && (
                    <div className="flex items-start gap-2 rounded-lg border border-amber-200 bg-amber-50 px-3 py-2 text-xs text-amber-800">
                      <AlertTriangle className="h-4 w-4 shrink-0 mt-0.5" />
                      <span>Insufficient documentary evidence in the active library.</span>
                    </div>
                  )}

                  {mode === "generation_unavailable" && (
                    <div className="flex items-start gap-2 rounded-lg border border-red-200 bg-red-50 px-3 py-2 text-xs text-red-700">
                      <AlertCircle className="h-4 w-4 shrink-0 mt-0.5" />
                      <span>Answer generation unavailable ({msg.error || "provider error"}).</span>
                    </div>
                  )}

                  <MarkdownMessage content={msg.content} />

                  {Array.isArray(msg.warnings) && msg.warnings.length > 0 && (
                    <div className="space-y-1">
                      {msg.warnings.map((w, wIdx) => (
                        <p key={wIdx} className="text-xs text-amber-700">
                          Note: {w}
                        </p>
                      ))}
                    </div>
                  )}

                  {citations.length > 0 && (
                    <div className="pt-1">
                      <p className="mb-1.5 text-xs font-medium text-zinc-500">Sources</p>
                      <div className="flex flex-wrap gap-1.5">
                        {citations.map((cit, cIdx) => {
                          const isSelected =
                            activeCitation &&
                            activeCitation.citation_id === cit.citation_id &&
                            activeCitation.file_id === cit.file_id;
                          return (
                            <button
                              key={`${cit.citation_id || cIdx}-${cit.file_id || cIdx}`}
                              type="button"
                              onClick={() => openCitationPreview(cit)}
                              className={`inline-flex items-center gap-1.5 rounded-md border px-2.5 py-1 text-xs transition-colors cursor-pointer ${
                                isSelected
                                  ? "border-zinc-900 bg-zinc-900 text-white"
                                  : "border-zinc-200 bg-zinc-50 text-zinc-700 hover:bg-zinc-100"
                              }`}
                            >
                              <FileText className="h-3 w-3 shrink-0" />
                              <span className="font-semibold">[{cit.citation_id || `C${cIdx + 1}`}]</span>
                              <span className="max-w-[180px] truncate">
                                {cit.label || cit.file_name || "Source"}
                              </span>
                            </button>
                          );
                        })}
                      </div>
                    </div>
                  )}

                  <DiagnosticsPanel diagnostics={msg.diagnostics} />
                </div>
              );
            })
          )}

          {isSending && (
            <div className="flex items-center gap-2 text-sm text-zinc-500">
              <Loader2 className="h-4 w-4 animate-spin" />
              <span>Searching documents and generating answer...</span>
            </div>
          )}

          {chatError && (
            <div className="flex items-center justify-between gap-3 rounded-lg border border-red-200 bg-red-50 px-3.5 py-2.5 text-sm text-red-700">
              <div className="flex items-center gap-2 min-w-0">
                <AlertCircle className="h-4 w-4 shrink-0" />
                <span className="truncate">{chatError}</span>
              </div>
              {failedQuestion && (
                <Button variant="outline" size="sm" onClick={handleRetry} disabled={isSending}>
                  <RotateCcw className="h-3.5 w-3.5" />
                  <span>Retry</span>
                </Button>
              )}
            </div>
          )}

          <div ref={endRef} />
        </div>
      </div>

      {/* Composer */}
      <div className="shrink-0 border-t border-zinc-200 bg-white px-4 py-3">
        <form onSubmit={handleSubmit} className="mx-auto max-w-3xl">
          <div className="flex items-end gap-2 rounded-xl border border-zinc-200 bg-white p-2 shadow-xs focus-within:ring-2 focus-within:ring-zinc-950">
            <Textarea
              value={draft}
              onChange={(e) => setDraft(e.target.value)}
              onKeyDown={handleKeyDown}
              placeholder="Ask a question about your documents..."
              rows={1}
              disabled={isSending}
              className="min-h-[40px] max-h-36 resize-none border-0 p-1.5 shadow-none focus-visible:ring-0"
            />
            <Button
              type="submit"
              size="icon"
              disabled={isSending || !draft.trim()}
              aria-label="Send message"
              className="shrink-0 rounded-lg"
            >
              {isSending ? <Loader2 className="h-4 w-4 animate-spin" /> : <ArrowUp className="h-4 w-4" />}
            </Button>
          </div>
          <div className="mt-1.5 flex items-center justify-between text-[11px] text-zinc-400 px-1">
            <span>
              Grounded in {activeWorkspaceId ? "workspace" : "conversation"} library ({documents.length} docs)
            </span>
            <Badge variant="outline" className="text-[10px] py-0 px-1.5 font-normal">
              {answerStylePreference}
            </Badge>
          </div>
        </form>
      </div>
    </div>
  );
}
