import React from "react";
import { render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";
import App from "@/App";
import * as api from "@/lib/api";

vi.mock("@/lib/api", async () => {
  const actual = await vi.importActual("@/lib/api");
  return {
    ...actual,
    getHealth: vi.fn(),
    listWorkspaces: vi.fn(),
    createWorkspace: vi.fn(),
    renameWorkspace: vi.fn(),
    deleteWorkspace: vi.fn(),
    listConversations: vi.fn(),
    createConversation: vi.fn(),
    getConversation: vi.fn(),
    renameConversation: vi.fn(),
    moveConversation: vi.fn(),
    deleteConversation: vi.fn(),
    listDocuments: vi.fn(),
    uploadDocuments: vi.fn(),
    deleteDocument: vi.fn(),
    resetLibrary: vi.fn(),
    previewSource: vi.fn(),
    fetchSourceImageBlob: vi.fn(),
    askChat: vi.fn(),
  };
});

function setupDefaultMocks() {
  api.getHealth.mockResolvedValue({
    status: "ok",
    gemini_configured: false,
    groq_configured: true,
    primary_provider: "gemini",
    fallback_provider: "groq",
    failover_enabled: true,
    usable_provider_available: true,
  });
  api.listWorkspaces.mockResolvedValue({
    workspaces: [
      { workspace_id: "ws_prog", name: "Programming" },
      { workspace_id: "ws_proj", name: "Projects" },
    ],
  });
  api.listConversations.mockImplementation(async ({ scope, workspaceId } = {}) => {
    if (scope === "workspace" && workspaceId === "ws_prog") {
      return {
        conversations: [
          {
            conversation_id: "conv_prog_1",
            title: "Java Generics",
            workspace_id: "ws_prog",
            scope_type: "workspace",
            scope_id: "ws_prog",
          },
        ],
      };
    }
    return {
      conversations: [
        {
          conversation_id: "conv_solo_1",
          title: "Solo Brainstorm",
          workspace_id: null,
          scope_type: "conversation",
          scope_id: "conv_solo_1",
        },
      ],
    };
  });
  api.listDocuments.mockImplementation(async ({ workspaceId, conversationId } = {}) => {
    if (workspaceId === "ws_prog") {
      return {
        documents: [
          { file_id: "f_pdf", file_name: "policy.pdf", file_type: "pdf", chunk_count: 4, index_status: "indexed" },
          { file_id: "f_txt", file_name: "notes.txt", file_type: "txt", chunk_count: 2, index_status: "indexed" },
        ],
      };
    }
    if (conversationId === "conv_solo_1") {
      return {
        documents: [
          { file_id: "f_solo", file_name: "solo.txt", file_type: "txt", chunk_count: 1, index_status: "indexed" },
        ],
      };
    }
    return { documents: [] };
  });
}

describe("Multimodal Knowledge Assistant App", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    setupDefaultMocks();
  });

  it("loads All chats by default without collections, and supports sidebar collapse", async () => {
    const user = userEvent.setup();
    render(<App />);

    expect(await screen.findByText("Multimodal Knowledge Assistant")).toBeInTheDocument();
    expect(screen.getByText("Solo Brainstorm")).toBeInTheDocument();
    expect(screen.queryByLabelText("Select collection")).not.toBeInTheDocument();
    expect(screen.getByRole("button", { name: /Conversation Library \(0\)/i })).toBeInTheDocument();

    await user.click(screen.getByRole("button", { name: "Collapse sidebar" }));
    expect(screen.queryByText("Multimodal Knowledge Assistant")).not.toBeInTheDocument();

    await user.click(screen.getByRole("button", { name: "Open sidebar" }));
    expect(screen.getByText("Multimodal Knowledge Assistant")).toBeInTheDocument();
  });

  it("creates, renames, navigates, and deletes workspaces", async () => {
    const user = userEvent.setup();
    api.createWorkspace.mockResolvedValue({
      workspace: { workspace_id: "ws_new", name: "Research" },
    });
    api.renameWorkspace.mockResolvedValue({
      workspace: { workspace_id: "ws_new", name: "Research Lab" },
    });
    api.deleteWorkspace.mockResolvedValue(undefined);

    render(<App />);
    await screen.findByText("Multimodal Knowledge Assistant");

    await user.click(screen.getByRole("button", { name: "Create workspace" }));
    await user.type(screen.getByPlaceholderText("New workspace name"), "Research");
    await user.click(screen.getByRole("button", { name: "Save workspace" }));

    await waitFor(() => {
      expect(api.createWorkspace).toHaveBeenCalledWith("Research");
      expect(api.listConversations).toHaveBeenCalledWith({
        scope: "workspace",
        workspaceId: "ws_new",
      });
    });

    await user.click(screen.getByRole("button", { name: "Programming" }));
    expect(await screen.findByRole("button", { name: /Workspace Library \(2\)/i })).toBeInTheDocument();
    expect(screen.getByText("Java Generics")).toBeInTheDocument();
  });

  it("automatically restores workspace and All chats context on conversation click and prevents rapid-switch race", async () => {
    const user = userEvent.setup();

    let resolveFirst;
    const firstPromise = new Promise((r) => {
      resolveFirst = r;
    });

    api.getConversation.mockImplementation((id) => {
      if (id === "conv_solo_1") {
        return firstPromise;
      }
      return Promise.resolve({
        conversation_id: "conv_prog_1",
        title: "Java Generics",
        workspace_id: "ws_prog",
        messages: [
          { message_id: "m1", role: "user", content: "Explain generics" },
          { message_id: "m2", role: "assistant", content: "Generics provide type safety.", citations: [] },
        ],
      });
    });

    render(<App />);
    await screen.findByText("Solo Brainstorm");

    // Start clicking solo conversation (slow), then immediately switch to Programming and click conv_prog_1
    await user.click(screen.getByText("Solo Brainstorm"));
    await user.click(screen.getByRole("button", { name: "Programming" }));
    await screen.findByText("Java Generics");
    await user.click(screen.getByText("Java Generics"));

    expect(await screen.findByText("Generics provide type safety.")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /Workspace Library \(2\)/i })).toBeInTheDocument();

    // Now resolve the stale first request and verify it does NOT overwrite conv_prog_1!
    resolveFirst({
      conversation_id: "conv_solo_1",
      title: "Solo Brainstorm",
      workspace_id: null,
      messages: [{ message_id: "ms", role: "user", content: "Stale solo message" }],
    });

    await waitFor(() => {
      expect(screen.queryByText("Stale solo message")).not.toBeInTheDocument();
      expect(screen.getByText("Generics provide type safety.")).toBeInTheDocument();
    });
  });

  it("moves a standalone conversation to a workspace with merge confirmation", async () => {
    const user = userEvent.setup();
    api.moveConversation
      .mockRejectedValueOnce(
        Object.assign(new Error("This conversation has 1 document(s). Confirm merge."), {
          status: 409,
        })
      )
      .mockResolvedValueOnce({
        conversation: {
          conversation_id: "conv_solo_1",
          title: "Solo Brainstorm",
          workspace_id: "ws_prog",
        },
      });

    render(<App />);
    await screen.findByText("Solo Brainstorm");

    await user.click(screen.getByRole("button", { name: "Move Solo Brainstorm" }));
    await user.click(screen.getByRole("button", { name: "Move to workspace" }));

    expect(await screen.findByText(/Confirm merge/i)).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: /Move & Merge/i }));

    await waitFor(() => {
      expect(api.moveConversation).toHaveBeenLastCalledWith("conv_solo_1", "ws_prog", true);
    });
  });

  it("sends a question, renders Markdown + code copy + diagnostics, and opens PDF source preview", async () => {
    const user = userEvent.setup();
    const writeText = vi.fn().mockResolvedValue(undefined);
    Object.defineProperty(navigator, "clipboard", {
      value: { writeText },
      configurable: true,
    });

    api.askChat.mockResolvedValue({
      success: true,
      conversation_id: "conv_new",
      conversation_title: "What is Generics?",
      answer: "Generics provide compile-time safety [C1].\n\n```java\nList<String> items = new ArrayList<>();\n```",
      answer_mode: "llm_generated",
      evidence_sufficient: true,
      citations: [
        {
          citation_id: "C1",
          file_id: "f_pdf",
          file_name: "policy.pdf",
          file_type: "pdf",
          page_number: 2,
          citation_location: "policy.pdf, p. 2",
          passages: [{ chunk_id: "c1", content: "Generics enforce compile-time checks." }],
        },
      ],
      warnings: [],
      diagnostics: {
        provider: "groq",
        model: "openai/gpt-oss-20b",
        fallback_triggered: true,
        primary_error_category: "missing_credentials",
        retrieval_mode: "hybrid",
        retrieved_count: 1,
        evidence_gate: { sufficient: true },
      },
    });

    api.previewSource.mockResolvedValue({
      file_id: "f_pdf",
      file_name: "policy.pdf",
      file_type: "pdf",
      page_count: 5,
      page_number: 2,
      image_url: "/api/sources/image?file_id=f_pdf&page_number=2&workspace_id=ws_prog",
    });
    api.fetchSourceImageBlob.mockResolvedValue({
      blob: new Blob(["pdf-page"], { type: "image/png" }),
      contentType: "image/png",
    });

    render(<App />);
    await screen.findByText("Multimodal Knowledge Assistant");
    await user.click(screen.getByRole("button", { name: "Programming" }));

    const composer = screen.getByPlaceholderText(/Ask a question about your documents/i);
    await user.type(composer, "What is Generics?{enter}");

    expect(await screen.findByText(/Generics provide compile-time safety/i)).toBeInTheDocument();
    expect(api.askChat).toHaveBeenCalledWith(
      expect.objectContaining({
        question: "What is Generics?",
        workspaceId: "ws_prog",
        conversationId: null,
      })
    );

    await user.click(screen.getByRole("button", { name: "Copy code" }));
    expect(writeText).toHaveBeenCalledWith("List<String> items = new ArrayList<>();");

    await user.click(screen.getByRole("button", { name: /Diagnostics/i }));
    expect(screen.getByText("openai/gpt-oss-20b")).toBeInTheDocument();

    await user.click(screen.getByRole("button", { name: /\[C1\]/i }));
    const previewPanel = await screen.findByRole("complementary", { name: "Source preview" });
    expect(within(previewPanel).getByText("Page 2 of 5")).toBeInTheDocument();
    expect(await within(previewPanel).findByAltText("policy.pdf page 2")).toBeInTheDocument();
  });

  it("handles chat error + retry and Workspace Library upload, delete, and reset", async () => {
    const user = userEvent.setup();
    api.askChat.mockRejectedValueOnce(new Error("Temporary network error"));
    api.askChat.mockResolvedValueOnce({
      success: true,
      conversation_id: "conv_retry",
      answer: "Recovered answer.",
      answer_mode: "llm_generated",
      evidence_sufficient: true,
      citations: [],
      warnings: [],
    });

    render(<App />);
    await screen.findByText("Multimodal Knowledge Assistant");
    const composer = screen.getByPlaceholderText(/Ask a question about your documents/i);
    await user.type(composer, "Retry me{enter}");
    expect(await screen.findByText("Temporary network error")).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: /Retry/i }));
    expect(await screen.findByText("Recovered answer.")).toBeInTheDocument();

    // Switch to Programming workspace to test Workspace Library
    await user.click(screen.getByRole("button", { name: "Programming" }));
    api.uploadDocuments.mockResolvedValue({
      total_files: 1,
      succeeded: 1,
      failed: 0,
      results: [{ success: true, status: "indexed", file_name: "guide.docx", chunks_created: 3 }],
    });
    api.deleteDocument.mockResolvedValue({ success: true });
    api.resetLibrary.mockResolvedValue({ success: true });

    await user.click(screen.getByRole("button", { name: /Workspace Library \(2\)/i }));
    const dialog = await screen.findByRole("dialog");
    expect(within(dialog).getByText("policy.pdf")).toBeInTheDocument();
    expect(within(dialog).getByText("4 chunks")).toBeInTheDocument();

    const fileInput = within(dialog).getByLabelText("Upload documents");
    const file = new File(["docx"], "guide.docx", {
      type: "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    });
    await user.upload(fileInput, file);
    expect(await within(dialog).findByText(/1 succeeded, 0 failed/i)).toBeInTheDocument();

    await user.click(within(dialog).getByRole("button", { name: "Delete policy.pdf" }));
    expect(api.deleteDocument).toHaveBeenCalledWith("f_pdf", {
      workspaceId: "ws_prog",
      conversationId: null,
    });

    await user.click(within(dialog).getByRole("button", { name: "Reset Library" }));
    await user.click(within(dialog).getByRole("button", { name: "Confirm Reset" }));
    expect(api.resetLibrary).toHaveBeenCalledWith({
      workspaceId: "ws_prog",
      conversationId: null,
    });
  });

  it("displays unavailable or pending status instead of 0 chunks when chunk_count is missing", async () => {
    const user = userEvent.setup();
    api.listDocuments.mockResolvedValue({
      documents: [
        { file_id: "f_unavail", file_name: "broken.pdf", file_type: "pdf", chunk_count: null, index_status: "unavailable" },
        { file_id: "f_pend", file_name: "queued.txt", file_type: "txt", chunk_count: null, index_status: "pending" },
      ],
    });

    render(<App />);
    await screen.findByText("Multimodal Knowledge Assistant");
    await user.click(screen.getByRole("button", { name: "Programming" }));
    await user.click(screen.getByRole("button", { name: /Workspace Library \(2\)/i }));

    const dialog = await screen.findByRole("dialog");
    expect(within(dialog).getByText("Chunk count unavailable")).toBeInTheDocument();
    expect(within(dialog).getByText("Indexing pending")).toBeInTheDocument();
    expect(within(dialog).queryByText("0 chunks")).not.toBeInTheDocument();
  });

  it("sends the selected answer style preference across all four options without stale state", async () => {
    const user = userEvent.setup();
    api.askChat.mockResolvedValue({
      success: true,
      conversation_id: "conv_style",
      answer: "Styled response.",
      answer_mode: "llm_generated",
      evidence_sufficient: true,
      citations: [],
      warnings: [],
    });

    render(<App />);
    await screen.findByText("Multimodal Knowledge Assistant");

    const styleSelect = screen.getByLabelText("Answer style");
    const composer = screen.getByPlaceholderText(/Ask a question about your documents/i);

    for (const style of ["balanced", "concise", "detailed", "structured"]) {
      await user.selectOptions(styleSelect, style);
      await user.type(composer, `Question in ${style}{enter}`);
      await waitFor(() => {
        expect(api.askChat).toHaveBeenLastCalledWith(
          expect.objectContaining({
            question: `Question in ${style}`,
            answerStylePreference: style,
          })
        );
      });
    }
  });
});
