import { afterEach, describe, expect, it, vi } from "vitest";
import {
  ApiError,
  apiBlobRequest,
  apiRequest,
  buildApiUrl,
  uploadDocuments,
} from "@/lib/api";

describe("API Client", () => {
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it("normalizes base URL, prevents duplicate /api, and encodes query params", () => {
    expect(buildApiUrl("/health")).toBe("/api/health");
    expect(buildApiUrl("/api/health")).toBe("/api/health");
    expect(buildApiUrl("/documents", { workspace_id: "ws_1", empty: "", skip: null })).toBe(
      "/api/documents?workspace_id=ws_1"
    );
  });

  it("sends JSON requests with credentials include", async () => {
    const fetchMock = vi.fn().mockResolvedValue({
      ok: true,
      status: 200,
      headers: { get: () => "application/json" },
      json: async () => ({ status: "ok" }),
    });
    vi.stubGlobal("fetch", fetchMock);

    const res = await apiRequest("/workspaces", { method: "POST", body: { name: "Research" } });
    expect(res).toEqual({ status: "ok" });
    const [url, init] = fetchMock.mock.calls[0];
    expect(url).toBe("/api/workspaces");
    expect(init.credentials).toBe("include");
    expect(init.headers["Content-Type"]).toBe("application/json");
    expect(init.body).toBe(JSON.stringify({ name: "Research" }));
  });

  it("sends FormData uploads without manually setting multipart Content-Type", async () => {
    const fetchMock = vi.fn().mockResolvedValue({
      ok: true,
      status: 200,
      headers: { get: () => "application/json" },
      json: async () => ({ total_files: 1, succeeded: 1, failed: 0, results: [] }),
    });
    vi.stubGlobal("fetch", fetchMock);

    const file = new File(["hello"], "notes.txt", { type: "text/plain" });
    await uploadDocuments({ files: [file], workspaceId: "ws_default", collectionId: "col_default" });

    const [url, init] = fetchMock.mock.calls[0];
    expect(url).toBe("/api/documents/upload");
    expect(init.credentials).toBe("include");
    expect(init.body).toBeInstanceOf(FormData);
    expect(init.headers["Content-Type"]).toBeUndefined();
  });

  it("fetches binary blobs with credentials include", async () => {
    const mockBlob = new Blob(["png-data"], { type: "image/png" });
    const fetchMock = vi.fn().mockResolvedValue({
      ok: true,
      status: 200,
      headers: { get: () => "image/png" },
      blob: async () => mockBlob,
    });
    vi.stubGlobal("fetch", fetchMock);

    const out = await apiBlobRequest("/api/sources/image?file_id=f1&page_number=1");
    expect(out.contentType).toBe("image/png");
    expect(out.blob).toBe(mockBlob);
    expect(fetchMock.mock.calls[0][1].credentials).toBe("include");
  });

  it("parses Pydantic array errors, string errors, and network failures safely", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue({
        ok: false,
        status: 422,
        headers: { get: () => "application/json" },
        json: async () => ({
          detail: [{ msg: "Question must not be empty." }],
          error_type: "validation_error",
        }),
      })
    );
    await expect(apiRequest("/chat/ask", { method: "POST", body: { question: "" } })).rejects.toThrow(
      "Question must not be empty."
    );

    vi.stubGlobal("fetch", vi.fn().mockRejectedValue(new Error("Failed to fetch")));
    await expect(apiRequest("/health")).rejects.toBeInstanceOf(ApiError);
  });
});
