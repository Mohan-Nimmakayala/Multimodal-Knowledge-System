import React, {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useRef,
  useState,
} from "react";
import * as api from "@/lib/api";

const AppContext = createContext(null);

export function AppProvider({ children }) {
  const [health, setHealth] = useState(null);
  const [bootError, setBootError] = useState(null);
  const [isInitializing, setIsInitializing] = useState(true);

  const [workspaces, setWorkspaces] = useState([]);
  // viewMode: "all" (standalone All chats) | "workspace" (selected workspace)
  const [viewMode, setViewMode] = useState("all");
  const [activeWorkspaceId, setActiveWorkspaceId] = useState(null);

  const [conversations, setConversations] = useState([]);
  const [activeConversationId, setActiveConversationId] = useState(null);
  const [activeConversationTitle, setActiveConversationTitle] = useState("New Conversation");
  const [messages, setMessages] = useState([]);
  const [conversationLoading, setConversationLoading] = useState(false);

  const [documents, setDocuments] = useState([]);
  const [documentsLoading, setDocumentsLoading] = useState(false);

  const [isSending, setIsSending] = useState(false);
  const [chatError, setChatError] = useState(null);
  const [failedQuestion, setFailedQuestion] = useState("");
  const sendingRef = useRef(false);
  const selectionSeqRef = useRef(0);

  const [answerStylePreference, setAnswerStylePreference] = useState("balanced");
  const [responseLanguage, setResponseLanguage] = useState("auto");

  const [sidebarOpen, setSidebarOpen] = useState(() =>
    typeof window !== "undefined" ? window.innerWidth >= 768 : true
  );
  const [libraryOpen, setLibraryOpen] = useState(false);

  const [activeCitation, setActiveCitation] = useState(null);
  const [sourcePreview, setSourcePreview] = useState(null);
  const [sourceLoading, setSourceLoading] = useState(false);
  const [sourceError, setSourceError] = useState(null);

  const refreshHealth = useCallback(async () => {
    try {
      const h = await api.getHealth();
      setHealth(h);
      return h;
    } catch {
      return null;
    }
  }, []);

  const refreshDocuments = useCallback(
    async ({ workspaceId = activeWorkspaceId, conversationId = activeConversationId } = {}) => {
      if (!workspaceId && !conversationId) {
        setDocuments([]);
        return [];
      }
      setDocumentsLoading(true);
      try {
        const res = await api.listDocuments(
          workspaceId ? { workspaceId } : { conversationId }
        );
        const list = res?.documents || [];
        setDocuments(list);
        return list;
      } catch {
        setDocuments([]);
        return [];
      } finally {
        setDocumentsLoading(false);
      }
    },
    [activeWorkspaceId, activeConversationId]
  );

  const refreshConversations = useCallback(
    async (wsId = activeWorkspaceId) => {
      try {
        const res = await api.listConversations(
          wsId ? { scope: "workspace", workspaceId: wsId } : { scope: "standalone" }
        );
        const list = res?.conversations || [];
        setConversations(list);
        return list;
      } catch {
        return [];
      }
    },
    [activeWorkspaceId]
  );

  useEffect(() => {
    let cancelled = false;
    async function bootstrap() {
      setIsInitializing(true);
      setBootError(null);
      try {
        const [hRes, wsRes, convRes] = await Promise.all([
          api.getHealth().catch(() => null),
          api.listWorkspaces(),
          api.listConversations({ scope: "standalone" }),
        ]);
        if (cancelled) return;
        if (hRes) setHealth(hRes);
        setWorkspaces(wsRes?.workspaces || []);
        setViewMode("all");
        setActiveWorkspaceId(null);
        setConversations(convRes?.conversations || []);
        setDocuments([]);
      } catch (err) {
        if (!cancelled) {
          setBootError(err?.message || "Failed to connect to backend API.");
        }
      } finally {
        if (!cancelled) {
          setIsInitializing(false);
        }
      }
    }
    bootstrap();
    return () => {
      cancelled = true;
    };
  }, []);

  const selectAllChats = useCallback(async () => {
    const seq = ++selectionSeqRef.current;
    setViewMode("all");
    setActiveWorkspaceId(null);
    setActiveConversationId(null);
    setActiveConversationTitle("New Conversation");
    setMessages([]);
    setDocuments([]);
    setChatError(null);
    setFailedQuestion("");
    setActiveCitation(null);
    setSourcePreview(null);
    setConversationLoading(false);
    try {
      const convRes = await api.listConversations({ scope: "standalone" });
      if (selectionSeqRef.current !== seq) return;
      setConversations(convRes?.conversations || []);
    } catch {
      if (selectionSeqRef.current !== seq) return;
      setConversations([]);
    }
  }, []);

  const selectWorkspace = useCallback(async (wsId) => {
    if (!wsId) return;
    const seq = ++selectionSeqRef.current;
    setViewMode("workspace");
    setActiveWorkspaceId(wsId);
    setActiveConversationId(null);
    setActiveConversationTitle("New Conversation");
    setMessages([]);
    setDocuments([]);
    setChatError(null);
    setFailedQuestion("");
    setActiveCitation(null);
    setSourcePreview(null);
    setConversationLoading(false);
    setDocumentsLoading(true);
    try {
      const [convRes, docRes] = await Promise.all([
        api.listConversations({ scope: "workspace", workspaceId: wsId }),
        api.listDocuments({ workspaceId: wsId }),
      ]);
      if (selectionSeqRef.current !== seq) return;
      setConversations(convRes?.conversations || []);
      setDocuments(docRes?.documents || []);
    } catch {
      if (selectionSeqRef.current !== seq) return;
      setConversations([]);
      setDocuments([]);
    } finally {
      if (selectionSeqRef.current === seq) {
        setDocumentsLoading(false);
      }
    }
  }, []);

  const startNewChat = useCallback(() => {
    selectionSeqRef.current += 1;
    setActiveConversationId(null);
    setActiveConversationTitle("New Conversation");
    setMessages([]);
    setChatError(null);
    setFailedQuestion("");
    setActiveCitation(null);
    setSourcePreview(null);
    if (!activeWorkspaceId) {
      setDocuments([]);
    }
  }, [activeWorkspaceId]);

  const selectConversation = useCallback(async (conversationId) => {
    if (!conversationId) return;
    const seq = ++selectionSeqRef.current;
    setConversationLoading(true);
    setChatError(null);
    setFailedQuestion("");
    setActiveCitation(null);
    setSourcePreview(null);
    try {
      const conv = await api.getConversation(conversationId);
      if (selectionSeqRef.current !== seq) return;

      const convWsId = conv.workspace_id || null;
      setActiveConversationId(conv.conversation_id);
      setActiveConversationTitle(conv.title || "Conversation");
      setMessages(conv.messages || []);
      setViewMode(convWsId ? "workspace" : "all");
      setActiveWorkspaceId(convWsId);

      setDocumentsLoading(true);
      const [convRes, docRes] = await Promise.all([
        api.listConversations(
          convWsId ? { scope: "workspace", workspaceId: convWsId } : { scope: "standalone" }
        ),
        api.listDocuments(
          convWsId ? { workspaceId: convWsId } : { conversationId: conv.conversation_id }
        ),
      ]);
      if (selectionSeqRef.current !== seq) return;
      setConversations(convRes?.conversations || []);
      setDocuments(docRes?.documents || []);
    } catch (err) {
      if (selectionSeqRef.current !== seq) return;
      setChatError(err?.message || "Failed to load conversation.");
    } finally {
      if (selectionSeqRef.current === seq) {
        setConversationLoading(false);
        setDocumentsLoading(false);
      }
    }
  }, []);

  const sendMessage = useCallback(
    async (rawText) => {
      const question = String(rawText || "").trim();
      if (!question || sendingRef.current) return false;
      sendingRef.current = true;
      setIsSending(true);
      setChatError(null);
      setFailedQuestion("");

      const targetConvId = activeConversationId;
      const targetWsId = activeWorkspaceId;
      const sendSeq = selectionSeqRef.current;

      const optimisticId = `optimistic_${Date.now()}`;
      const optimisticUserMsg = {
        message_id: optimisticId,
        role: "user",
        content: question,
        created_at: new Date().toISOString(),
        status: "sending",
      };
      setMessages((prev) => [...prev, optimisticUserMsg]);

      try {
        const res = await api.askChat({
          question,
          workspaceId: targetWsId,
          conversationId: targetConvId,
          answerStylePreference,
          responseLanguage,
        });

        if (selectionSeqRef.current !== sendSeq) {
          return true;
        }

        const userMsg = res.user_message || {
          ...optimisticUserMsg,
          status: "completed",
        };
        const assistantMsg = {
          ...(res.assistant_message || {
            message_id: `asst_${Date.now()}`,
            role: "assistant",
            content: res.answer,
            citations: res.citations || [],
            answer_mode: res.answer_mode,
          }),
          warnings: res.warnings || [],
          diagnostics: res.diagnostics || null,
          error: res.error || null,
        };

        setMessages((prev) => [
          ...prev.filter((m) => m.message_id !== optimisticId),
          userMsg,
          assistantMsg,
        ]);

        const isNewConv = !targetConvId;
        setActiveConversationId(res.conversation_id);
        if (res.conversation_title) {
          setActiveConversationTitle(res.conversation_title);
        }
        if (isNewConv || res.conversation_title) {
          await refreshConversations(targetWsId);
        }
        return true;
      } catch (err) {
        if (selectionSeqRef.current === sendSeq) {
          setMessages((prev) => prev.filter((m) => m.message_id !== optimisticId));
          setChatError(err?.message || "Failed to send message.");
          setFailedQuestion(question);
        }
        return false;
      } finally {
        sendingRef.current = false;
        setIsSending(false);
      }
    },
    [
      activeWorkspaceId,
      activeConversationId,
      answerStylePreference,
      responseLanguage,
      refreshConversations,
    ]
  );

  // Workspace mutations
  const addWorkspace = useCallback(
    async (name) => {
      const res = await api.createWorkspace(name);
      const ws = res.workspace;
      const listRes = await api.listWorkspaces();
      setWorkspaces(listRes?.workspaces || []);
      await selectWorkspace(ws.workspace_id);
      return ws;
    },
    [selectWorkspace]
  );

  const editWorkspace = useCallback(async (wsId, name) => {
    const res = await api.renameWorkspace(wsId, name);
    const listRes = await api.listWorkspaces();
    setWorkspaces(listRes?.workspaces || []);
    return res.workspace;
  }, []);

  const removeWorkspace = useCallback(
    async (wsId) => {
      await api.deleteWorkspace(wsId);
      const listRes = await api.listWorkspaces();
      setWorkspaces(listRes?.workspaces || []);
      if (wsId === activeWorkspaceId) {
        await selectAllChats();
      }
    },
    [activeWorkspaceId, selectAllChats]
  );

  // Conversation mutations
  const editConversation = useCallback(
    async (convId, title) => {
      const res = await api.renameConversation(convId, title);
      if (convId === activeConversationId && res?.conversation?.title) {
        setActiveConversationTitle(res.conversation.title);
      }
      await refreshConversations(activeWorkspaceId);
      return res.conversation;
    },
    [activeConversationId, activeWorkspaceId, refreshConversations]
  );

  const moveConversationToScope = useCallback(
    async (convId, targetWorkspaceId = null, transferDocuments = false) => {
      const res = await api.moveConversation(convId, targetWorkspaceId, transferDocuments);
      if (convId === activeConversationId) {
        await selectConversation(convId);
      } else {
        await refreshConversations(activeWorkspaceId);
      }
      return res.conversation;
    },
    [activeConversationId, activeWorkspaceId, refreshConversations, selectConversation]
  );

  const removeConversation = useCallback(
    async (convId) => {
      await api.deleteConversation(convId);
      if (convId === activeConversationId) {
        startNewChat();
      }
      await refreshConversations(activeWorkspaceId);
    },
    [activeConversationId, activeWorkspaceId, refreshConversations, startNewChat]
  );

  // Document mutations
  const uploadFiles = useCallback(
    async (files, enableVision = null) => {
      let targetWsId = activeWorkspaceId;
      let targetConvId = activeConversationId;
      if (!targetWsId && !targetConvId) {
        const created = await api.createConversation({ workspaceId: null });
        targetConvId = created.conversation.conversation_id;
        setActiveConversationId(targetConvId);
        setActiveConversationTitle(created.conversation.title || "New Conversation");
        await refreshConversations(null);
      }
      const res = await api.uploadDocuments({
        files,
        workspaceId: targetWsId,
        conversationId: targetWsId ? null : targetConvId,
        enableVision,
      });
      await refreshDocuments({
        workspaceId: targetWsId,
        conversationId: targetWsId ? null : targetConvId,
      });
      return res;
    },
    [activeWorkspaceId, activeConversationId, refreshConversations, refreshDocuments]
  );

  const removeDocument = useCallback(
    async (fileId) => {
      await api.deleteDocument(fileId, {
        workspaceId: activeWorkspaceId,
        conversationId: activeWorkspaceId ? null : activeConversationId,
      });
      await refreshDocuments({
        workspaceId: activeWorkspaceId,
        conversationId: activeWorkspaceId ? null : activeConversationId,
      });
      if (activeCitation?.file_id === fileId) {
        setActiveCitation(null);
        setSourcePreview(null);
      }
    },
    [activeWorkspaceId, activeConversationId, refreshDocuments, activeCitation]
  );

  const resetAllDocuments = useCallback(async () => {
    if (!activeWorkspaceId && !activeConversationId) {
      setDocuments([]);
      return { success: true, vectors_removed: 0, files_removed: 0 };
    }
    const res = await api.resetLibrary({
      workspaceId: activeWorkspaceId,
      conversationId: activeWorkspaceId ? null : activeConversationId,
    });
    await refreshDocuments({
      workspaceId: activeWorkspaceId,
      conversationId: activeWorkspaceId ? null : activeConversationId,
    });
    setActiveCitation(null);
    setSourcePreview(null);
    return res;
  }, [activeWorkspaceId, activeConversationId, refreshDocuments]);

  // Citation / Source preview
  const openCitationPreview = useCallback(
    async (citation, pageOverride = null) => {
      if (!citation?.file_id) {
        setActiveCitation(citation || null);
        setSourcePreview(null);
        setSourceError("This citation has no associated document identifier.");
        return;
      }
      setActiveCitation(citation);
      setSourceLoading(true);
      setSourceError(null);
      try {
        const preview = await api.previewSource({
          fileId: citation.file_id,
          versionId: citation.version_id || null,
          workspaceId: activeWorkspaceId,
          conversationId: activeWorkspaceId ? null : activeConversationId,
          pageNumber: pageOverride ?? citation.page_number ?? null,
          sectionPath: citation.section_path || null,
          blockIndex: citation.block_index ?? null,
          tableIndex: citation.table_index ?? null,
          rowStart: citation.row_start ?? null,
          rowEnd: citation.row_end ?? null,
        });
        setSourcePreview(preview);
      } catch (err) {
        setSourcePreview(null);
        setSourceError(err?.message || "Failed to load source preview.");
      } finally {
        setSourceLoading(false);
      }
    },
    [activeWorkspaceId, activeConversationId]
  );

  const closeSourcePreview = useCallback(() => {
    setActiveCitation(null);
    setSourcePreview(null);
    setSourceError(null);
  }, []);

  const libraryLabel = activeWorkspaceId ? "Workspace Library" : "Conversation Library";

  const value = useMemo(
    () => ({
      health,
      bootError,
      isInitializing,
      workspaces,
      viewMode,
      activeWorkspaceId,
      conversations,
      activeConversationId,
      activeConversationTitle,
      messages,
      conversationLoading,
      documents,
      documentsLoading,
      libraryLabel,
      isSending,
      chatError,
      failedQuestion,
      answerStylePreference,
      setAnswerStylePreference,
      responseLanguage,
      setResponseLanguage,
      sidebarOpen,
      setSidebarOpen,
      libraryOpen,
      setLibraryOpen,
      activeCitation,
      sourcePreview,
      sourceLoading,
      sourceError,
      refreshHealth,
      selectAllChats,
      selectWorkspace,
      startNewChat,
      selectConversation,
      sendMessage,
      addWorkspace,
      editWorkspace,
      removeWorkspace,
      editConversation,
      moveConversationToScope,
      removeConversation,
      refreshDocuments,
      uploadFiles,
      removeDocument,
      resetAllDocuments,
      openCitationPreview,
      closeSourcePreview,
    }),
    [
      health,
      bootError,
      isInitializing,
      workspaces,
      viewMode,
      activeWorkspaceId,
      conversations,
      activeConversationId,
      activeConversationTitle,
      messages,
      conversationLoading,
      documents,
      documentsLoading,
      libraryLabel,
      isSending,
      chatError,
      failedQuestion,
      answerStylePreference,
      responseLanguage,
      sidebarOpen,
      libraryOpen,
      activeCitation,
      sourcePreview,
      sourceLoading,
      sourceError,
      refreshHealth,
      selectAllChats,
      selectWorkspace,
      startNewChat,
      selectConversation,
      sendMessage,
      addWorkspace,
      editWorkspace,
      removeWorkspace,
      editConversation,
      moveConversationToScope,
      removeConversation,
      refreshDocuments,
      uploadFiles,
      removeDocument,
      resetAllDocuments,
      openCitationPreview,
      closeSourcePreview,
    ]
  );

  return <AppContext.Provider value={value}>{children}</AppContext.Provider>;
}

export function useApp() {
  const ctx = useContext(AppContext);
  if (!ctx) {
    throw new Error("useApp must be used inside AppProvider");
  }
  return ctx;
}
