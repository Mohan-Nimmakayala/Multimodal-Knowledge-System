const RAW_BASE_URL = import.meta.env.VITE_API_BASE_URL || "/api";

export function getApiBaseUrl() {
  const trimmed = String(RAW_BASE_URL || "/api").trim().replace(/\/+$/, "");
  return trimmed || "/api";
}

export function buildApiUrl(path, queryParams = null) {
  const base = getApiBaseUrl();
  let cleanPath = String(path || "").trim();
  if (!cleanPath.startsWith("/")) {
    cleanPath = `/${cleanPath}`;
  }
  if (cleanPath === base || cleanPath.startsWith(`${base}/`)) {
    cleanPath = cleanPath.slice(base.length) || "/";
  }
  let url = `${base}${cleanPath === "/" ? "" : cleanPath}`;
  if (queryParams && typeof queryParams === "object") {
    const search = new URLSearchParams();
    for (const [k, v] of Object.entries(queryParams)) {
      if (v !== undefined && v !== null && v !== "") {
        search.set(k, String(v));
      }
    }
    const qs = search.toString();
    if (qs) {
      url += `?${qs}`;
    }
  }
  return url;
}

export class ApiError extends Error {
  constructor(message, { status = 0, errorType = "api_error", detail = null } = {}) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.errorType = errorType;
    this.detail = detail;
  }
}

function extractErrorMessage(payload, fallbackStatus) {
  if (!payload) {
    return fallbackStatus ? `Request failed with status ${fallbackStatus}.` : "Request failed.";
  }
  if (typeof payload === "string") {
    return payload.trim() || `Request failed with status ${fallbackStatus}.`;
  }
  if (typeof payload.detail === "string" && payload.detail.trim()) {
    return payload.detail.trim();
  }
  if (Array.isArray(payload.detail) && payload.detail.length > 0) {
    const msgs = payload.detail
      .map((item) => (typeof item?.msg === "string" ? item.msg : null))
      .filter(Boolean);
    if (msgs.length > 0) {
      return msgs.join("; ");
    }
  }
  if (typeof payload.error === "string" && payload.error.trim()) {
    return payload.error.trim();
  }
  if (typeof payload.message === "string" && payload.message.trim()) {
    return payload.message.trim();
  }
  return fallbackStatus ? `Request failed with status ${fallbackStatus}.` : "Request failed.";
}

export async function apiRequest(path, options = {}) {
  const { method = "GET", body, query, headers: customHeaders = {}, signal } = options;
  const url = buildApiUrl(path, query);
  const isFormData = typeof FormData !== "undefined" && body instanceof FormData;

  const headers = { ...customHeaders };
  let finalBody = body;

  if (body !== undefined && body !== null && !isFormData && typeof body !== "string") {
    headers["Content-Type"] = headers["Content-Type"] || "application/json";
    finalBody = JSON.stringify(body);
  }

  let response;
  try {
    response = await fetch(url, {
      method,
      headers,
      body: method === "GET" || method === "HEAD" ? undefined : finalBody,
      credentials: "include",
      signal,
    });
  } catch (err) {
    throw new ApiError(
      err?.message ? `Network error: ${err.message}` : "Network error: Unable to reach server.",
      { status: 0, errorType: "network_error" }
    );
  }

  if (response.status === 204) {
    return null;
  }

  const contentType = response.headers?.get?.("content-type") || "";
  let parsed = null;
  try {
    if (contentType.includes("application/json")) {
      parsed = await response.json();
    } else {
      const text = await response.text();
      if (text) {
        try {
          parsed = JSON.parse(text);
        } catch {
          parsed = text;
        }
      }
    }
  } catch {
    if (!response.ok) {
      throw new ApiError(`Request failed with status ${response.status}.`, {
        status: response.status,
        errorType: "invalid_error_payload",
      });
    }
    throw new ApiError("Server returned an invalid response payload.", {
      status: response.status,
      errorType: "invalid_response_payload",
    });
  }

  if (!response.ok) {
    throw new ApiError(extractErrorMessage(parsed, response.status), {
      status: response.status,
      errorType: parsed?.error_type || "http_error",
      detail: parsed?.detail ?? parsed,
    });
  }

  return parsed;
}

export async function apiBlobRequest(pathOrUrl, query = null, options = {}) {
  const url = buildApiUrl(pathOrUrl, query);
  let response;
  try {
    response = await fetch(url, {
      method: "GET",
      credentials: "include",
      signal: options.signal,
    });
  } catch (err) {
    throw new ApiError(
      err?.message ? `Network error: ${err.message}` : "Network error: Unable to load binary source.",
      { status: 0, errorType: "network_error" }
    );
  }

  if (!response.ok) {
    let parsed = null;
    try {
      parsed = await response.json();
    } catch {
      parsed = null;
    }
    throw new ApiError(extractErrorMessage(parsed, response.status), {
      status: response.status,
      errorType: parsed?.error_type || "http_error",
      detail: parsed?.detail ?? parsed,
    });
  }

  const blob = await response.blob();
  return {
    blob,
    contentType: response.headers?.get?.("content-type") || blob.type || "application/octet-stream",
  };
}

// Health
export const getHealth = () => apiRequest("/health");

// Workspaces
export const listWorkspaces = () => apiRequest("/workspaces");
export const createWorkspace = (name) =>
  apiRequest("/workspaces", { method: "POST", body: { name } });
export const renameWorkspace = (workspaceId, name) =>
  apiRequest(`/workspaces/${encodeURIComponent(workspaceId)}`, {
    method: "PATCH",
    body: { name },
  });
export const deleteWorkspace = (workspaceId) =>
  apiRequest(`/workspaces/${encodeURIComponent(workspaceId)}`, { method: "DELETE" });

// Collections
// Conversations
export const listConversations = ({ scope = "all", workspaceId = null } = {}) =>
  apiRequest("/conversations", {
    query: {
      scope,
      ...(workspaceId ? { workspace_id: workspaceId } : {}),
    },
  });

export const createConversation = ({
  workspaceId = null,
  title = "New Conversation",
  answerStyle = "balanced",
} = {}) =>
  apiRequest("/conversations", {
    method: "POST",
    body: {
      workspace_id: workspaceId,
      title,
      answer_style: answerStyle,
    },
  });

export const getConversation = (conversationId) =>
  apiRequest(`/conversations/${encodeURIComponent(conversationId)}`);

export const renameConversation = (conversationId, title) =>
  apiRequest(`/conversations/${encodeURIComponent(conversationId)}`, {
    method: "PATCH",
    body: { title },
  });

export const moveConversation = (
  conversationId,
  targetWorkspaceId = null,
  transferDocuments = false
) =>
  apiRequest(`/conversations/${encodeURIComponent(conversationId)}/move`, {
    method: "POST",
    body: {
      target_workspace_id: targetWorkspaceId,
      transfer_documents: transferDocuments,
    },
  });

export const deleteConversation = (conversationId) =>
  apiRequest(`/conversations/${encodeURIComponent(conversationId)}`, { method: "DELETE" });

// Documents
export const listDocuments = ({ workspaceId = null, conversationId = null } = {}) =>
  apiRequest("/documents", {
    query: {
      ...(workspaceId ? { workspace_id: workspaceId } : {}),
      ...(conversationId ? { conversation_id: conversationId } : {}),
    },
  });

export const uploadDocuments = ({
  files,
  workspaceId = null,
  conversationId = null,
  enableVision = null,
}) => {
  const form = new FormData();
  for (const file of files) {
    form.append("files", file);
  }
  if (workspaceId) {
    form.append("workspace_id", workspaceId);
  }
  if (conversationId) {
    form.append("conversation_id", conversationId);
  }
  if (enableVision !== null && enableVision !== undefined) {
    form.append("enable_vision", String(Boolean(enableVision)));
  }
  return apiRequest("/documents/upload", { method: "POST", body: form });
};

export const deleteDocument = (fileId, { workspaceId = null, conversationId = null } = {}) =>
  apiRequest(`/documents/${encodeURIComponent(fileId)}`, {
    method: "DELETE",
    query: {
      ...(workspaceId ? { workspace_id: workspaceId } : {}),
      ...(conversationId ? { conversation_id: conversationId } : {}),
    },
  });

export const resetLibrary = ({ workspaceId = null, conversationId = null } = {}) =>
  apiRequest("/documents/reset", {
    method: "POST",
    query: {
      ...(workspaceId ? { workspace_id: workspaceId } : {}),
      ...(conversationId ? { conversation_id: conversationId } : {}),
    },
  });

// Sources
export const previewSource = ({
  fileId,
  versionId = null,
  workspaceId = null,
  conversationId = null,
  pageNumber = null,
  sectionPath = null,
  blockIndex = null,
  tableIndex = null,
  rowStart = null,
  rowEnd = null,
  lineStart = null,
  lineEnd = null,
}) =>
  apiRequest("/sources/preview", {
    query: {
      file_id: fileId,
      version_id: versionId,
      workspace_id: workspaceId,
      conversation_id: conversationId,
      page_number: pageNumber,
      section_path: sectionPath,
      block_index: blockIndex,
      table_index: tableIndex,
      row_start: rowStart,
      row_end: rowEnd,
      line_start: lineStart,
      line_end: lineEnd,
    },
  });

export const fetchSourceImageBlob = (imageUrlOrParams) => {
  if (typeof imageUrlOrParams === "string") {
    return apiBlobRequest(imageUrlOrParams);
  }
  return apiBlobRequest("/sources/image", imageUrlOrParams);
};

// Chat
export const askChat = ({
  question,
  workspaceId = null,
  conversationId = null,
  answerStylePreference = "balanced",
  responseLanguage = "auto",
}) =>
  apiRequest("/chat/ask", {
    method: "POST",
    body: {
      question,
      workspace_id: workspaceId,
      conversation_id: conversationId,
      answer_style_preference: answerStylePreference,
      response_language: responseLanguage,
    },
  });
