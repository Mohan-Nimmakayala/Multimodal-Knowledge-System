import React, { useRef, useState } from "react";
import {
  AlertCircle,
  CheckCircle2,
  FileText,
  Loader2,
  Trash2,
  Upload,
} from "lucide-react";
import { useApp } from "@/contexts/AppContext";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog";

export function LibraryDrawer() {
  const {
    libraryOpen,
    setLibraryOpen,
    libraryLabel,
    activeWorkspaceId,
    workspaces,
    activeConversationTitle,
    documents,
    documentsLoading,
    uploadFiles,
    removeDocument,
    resetAllDocuments,
  } = useApp();
  const activeWsName = workspaces.find((w) => w.workspace_id === activeWorkspaceId)?.name;

  const fileInputRef = useRef(null);
  const [uploading, setUploading] = useState(false);
  const [uploadReport, setUploadReport] = useState(null);
  const [libError, setLibError] = useState("");
  const [confirmReset, setConfirmReset] = useState(false);
  const [deletingId, setDeletingId] = useState(null);

  const handleFilesSelected = async (e) => {
    const selected = Array.from(e.target.files || []);
    if (selected.length === 0) return;
    setUploading(true);
    setLibError("");
    setUploadReport(null);
    try {
      const res = await uploadFiles(selected);
      setUploadReport(res);
    } catch (err) {
      setLibError(err?.message || "Upload failed.");
    } finally {
      setUploading(false);
      if (fileInputRef.current) {
        fileInputRef.current.value = "";
      }
    }
  };

  const handleDelete = async (fileId) => {
    setDeletingId(fileId);
    setLibError("");
    try {
      await removeDocument(fileId);
    } catch (err) {
      setLibError(err?.message || "Failed to delete document.");
    } finally {
      setDeletingId(null);
    }
  };

  const handleReset = async () => {
    setLibError("");
    try {
      await resetAllDocuments();
      setConfirmReset(false);
      setUploadReport(null);
    } catch (err) {
      setLibError(err?.message || "Failed to reset library.");
    }
  };

  return (
    <Dialog open={libraryOpen} onOpenChange={setLibraryOpen}>
      <DialogContent className="max-h-[85vh] flex flex-col">
        <DialogHeader>
          <DialogTitle>{libraryLabel}</DialogTitle>
          <DialogDescription>
            {activeWorkspaceId
              ? `Shared across conversations in ${activeWsName || "this workspace"}.`
              : `Private to "${activeConversationTitle || "this conversation"}".`}{" "}
            Supported formats: PDF, DOCX, TXT, PNG, JPG/JPEG (max 20 MB per file).
          </DialogDescription>
        </DialogHeader>

        {/* Upload Area */}
        <div className="rounded-lg border border-dashed border-zinc-300 bg-zinc-50/70 p-4 text-center">
          <input
            ref={fileInputRef}
            type="file"
            multiple
            accept=".pdf,.docx,.txt,.png,.jpg,.jpeg"
            onChange={handleFilesSelected}
            className="hidden"
            aria-label="Upload documents"
          />
          <Button
            type="button"
            variant="outline"
            size="sm"
            disabled={uploading}
            onClick={() => fileInputRef.current?.click()}
          >
            {uploading ? (
              <>
                <Loader2 className="h-4 w-4 animate-spin" />
                <span>Uploading and indexing...</span>
              </>
            ) : (
              <>
                <Upload className="h-4 w-4" />
                <span>Select Files to Upload</span>
              </>
            )}
          </Button>
        </div>

        {/* Upload Feedback */}
        {uploadReport && (
          <div className="rounded-lg border border-zinc-200 bg-zinc-50 p-3 text-xs space-y-1.5">
            <div className="font-medium text-zinc-800">
              Processed {uploadReport.total_files} file(s): {uploadReport.succeeded} succeeded,{" "}
              {uploadReport.failed} failed.
            </div>
            {(uploadReport.results || []).map((item, idx) => (
              <div key={idx} className="flex items-start gap-1.5">
                {item.success ? (
                  <CheckCircle2 className="h-3.5 w-3.5 shrink-0 text-emerald-600 mt-0.5" />
                ) : (
                  <AlertCircle className="h-3.5 w-3.5 shrink-0 text-red-600 mt-0.5" />
                )}
                <span className={item.success ? "text-zinc-700" : "text-red-700"}>
                  <strong>{item.file_name || "File"}</strong>:{" "}
                  {item.success
                    ? `${item.status} (${item.chunks_created} chunks)`
                    : item.error || item.status}
                </span>
              </div>
            ))}
          </div>
        )}

        {libError && (
          <div className="rounded-md border border-red-200 bg-red-50 px-3 py-2 text-xs text-red-700">
            {libError}
          </div>
        )}

        {/* Document List */}
        <div className="flex-1 overflow-y-auto min-h-[160px] divide-y divide-zinc-200 border border-zinc-200 rounded-lg">
          {documentsLoading ? (
            <div className="flex items-center justify-center py-10 text-xs text-zinc-500 gap-2">
              <Loader2 className="h-4 w-4 animate-spin" />
              <span>Loading documents...</span>
            </div>
          ) : documents.length === 0 ? (
            <div className="py-10 text-center text-xs text-zinc-500">
              No documents indexed in this library yet.
            </div>
          ) : (
            documents.map((doc) => (
              <div
                key={doc.file_id}
                className="flex items-center justify-between gap-3 px-3.5 py-2.5 text-sm"
              >
                <div className="flex items-center gap-2.5 min-w-0">
                  <FileText className="h-4 w-4 shrink-0 text-zinc-500" />
                  <div className="min-w-0">
                    <div className="truncate font-medium text-zinc-900 text-xs">
                      {doc.file_name}
                    </div>
                    <div className="flex items-center gap-2 text-[11px] text-zinc-500">
                      <Badge variant="outline" className="text-[10px] py-0 px-1 uppercase">
                        {doc.file_type}
                      </Badge>
                      <span>
                        {typeof doc.chunk_count === "number"
                          ? `${doc.chunk_count} chunks`
                          : doc.index_status === "pending"
                            ? "Indexing pending"
                            : "Chunk count unavailable"}
                      </span>
                      {doc.index_status && doc.index_status !== "indexed" && (
                        <Badge variant="outline" className="text-[10px] py-0 px-1 text-amber-700 border-amber-300">
                          {doc.index_status}
                        </Badge>
                      )}
                    </div>
                  </div>
                </div>
                <Button
                  variant="ghost"
                  size="icon"
                  disabled={deletingId === doc.file_id}
                  onClick={() => handleDelete(doc.file_id)}
                  aria-label={`Delete ${doc.file_name}`}
                  className="text-zinc-500 hover:text-red-700"
                >
                  {deletingId === doc.file_id ? (
                    <Loader2 className="h-4 w-4 animate-spin" />
                  ) : (
                    <Trash2 className="h-4 w-4" />
                  )}
                </Button>
              </div>
            ))
          )}
        </div>

        {/* Reset Library */}
        <div className="flex items-center justify-between pt-1">
          {confirmReset ? (
            <div className="flex items-center gap-2">
              <span className="text-xs text-red-700 font-medium">
                Remove all indexed documents in this session?
              </span>
              <Button variant="destructive" size="sm" onClick={handleReset}>
                Confirm Reset
              </Button>
              <Button variant="outline" size="sm" onClick={() => setConfirmReset(false)}>
                Cancel
              </Button>
            </div>
          ) : (
            <Button
              variant="outline"
              size="sm"
              disabled={documents.length === 0}
              onClick={() => setConfirmReset(true)}
              className="text-red-600 hover:text-red-700"
            >
              Reset Library
            </Button>
          )}
          <Button variant="secondary" size="sm" onClick={() => setLibraryOpen(false)}>
            Done
          </Button>
        </div>
      </DialogContent>
    </Dialog>
  );
}
