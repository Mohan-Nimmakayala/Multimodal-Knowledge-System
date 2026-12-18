import React, { useEffect, useState } from "react";
import { ChevronLeft, ChevronRight, FileText, Loader2, X } from "lucide-react";
import { useApp } from "@/contexts/AppContext";
import { fetchSourceImageBlob } from "@/lib/api";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";

export function SourcePreviewPanel() {
  const {
    activeCitation,
    sourcePreview,
    sourceLoading,
    sourceError,
    openCitationPreview,
    closeSourcePreview,
  } = useApp();

  const [blobUrl, setBlobUrl] = useState(null);
  const [imageLoading, setImageLoading] = useState(false);
  const [imageError, setImageError] = useState("");

  const imageUrl = sourcePreview?.image_url || null;

  useEffect(() => {
    let active = true;
    let createdUrl = null;

    async function loadBinary() {
      if (!imageUrl) {
        setBlobUrl(null);
        setImageError("");
        return;
      }
      setImageLoading(true);
      setImageError("");
      try {
        const { blob } = await fetchSourceImageBlob(imageUrl);
        if (!active) return;
        createdUrl = URL.createObjectURL(blob);
        setBlobUrl(createdUrl);
      } catch (err) {
        if (!active) return;
        setBlobUrl(null);
        setImageError(err?.message || "Failed to load source image.");
      } finally {
        if (active) setImageLoading(false);
      }
    }

    loadBinary();
    return () => {
      active = false;
      if (createdUrl) {
        URL.revokeObjectURL(createdUrl);
      }
    };
  }, [imageUrl]);

  if (!activeCitation) {
    return null;
  }

  const ftype = (sourcePreview?.file_type || activeCitation.file_type || "").toLowerCase();
  const pageNum = sourcePreview?.page_number || activeCitation.page_number || 1;
  const pageCount = sourcePreview?.page_count || 1;

  return (
    <aside
      aria-label="Source preview"
      className="fixed inset-y-0 right-0 z-40 flex w-full max-w-md flex-col border-l border-zinc-200 bg-white shadow-xl lg:static lg:z-auto lg:w-[420px] lg:shadow-none"
    >
      {/* Header */}
      <div className="flex h-14 shrink-0 items-center justify-between border-b border-zinc-200 px-4">
        <div className="flex items-center gap-2 min-w-0">
          <FileText className="h-4 w-4 shrink-0 text-zinc-600" />
          <div className="min-w-0">
            <p className="truncate text-sm font-semibold text-zinc-900">
              {sourcePreview?.file_name || activeCitation.file_name || "Source Preview"}
            </p>
            <p className="truncate text-[11px] text-zinc-500">
              {activeCitation.citation_location ||
                (activeCitation.page_number ? `Page ${activeCitation.page_number}` : "Source")}
            </p>
          </div>
        </div>
        <Button
          variant="ghost"
          size="icon"
          onClick={closeSourcePreview}
          aria-label="Close source preview"
        >
          <X className="h-4 w-4" />
        </Button>
      </div>

      {/* Body */}
      <div className="flex-1 overflow-y-auto p-4 space-y-4">
        {sourceLoading ? (
          <div className="flex items-center justify-center py-12 text-sm text-zinc-500 gap-2">
            <Loader2 className="h-4 w-4 animate-spin" />
            <span>Loading source preview...</span>
          </div>
        ) : sourceError ? (
          <div className="rounded-lg border border-red-200 bg-red-50 p-3 text-xs text-red-700">
            {sourceError}
          </div>
        ) : (
          <>
            {/* Cited Passages */}
            {Array.isArray(activeCitation.passages) && activeCitation.passages.length > 0 && (
              <div className="space-y-1.5">
                <span className="text-xs font-medium text-zinc-500">Cited Evidence</span>
                {activeCitation.passages.map((p, idx) => (
                  <div
                    key={p.chunk_id || idx}
                    className="rounded-lg border border-zinc-200 bg-zinc-50 p-2.5 text-xs text-zinc-700 leading-relaxed"
                  >
                    {p.content}
                  </div>
                ))}
              </div>
            )}

            {/* PDF Preview */}
            {ftype === "pdf" && sourcePreview && (
              <div className="space-y-2">
                <div className="flex items-center justify-between">
                  <span className="text-xs font-medium text-zinc-600">
                    Page {pageNum} of {pageCount}
                  </span>
                  <div className="flex items-center gap-1">
                    <Button
                      variant="outline"
                      size="icon"
                      className="h-7 w-7"
                      disabled={pageNum <= 1}
                      onClick={() => openCitationPreview(activeCitation, pageNum - 1)}
                      aria-label="Previous page"
                    >
                      <ChevronLeft className="h-3.5 w-3.5" />
                    </Button>
                    <Button
                      variant="outline"
                      size="icon"
                      className="h-7 w-7"
                      disabled={pageNum >= pageCount}
                      onClick={() => openCitationPreview(activeCitation, pageNum + 1)}
                      aria-label="Next page"
                    >
                      <ChevronRight className="h-3.5 w-3.5" />
                    </Button>
                  </div>
                </div>
                {imageLoading ? (
                  <div className="flex items-center justify-center py-10 text-xs text-zinc-500 gap-2">
                    <Loader2 className="h-4 w-4 animate-spin" />
                    <span>Rendering page...</span>
                  </div>
                ) : imageError ? (
                  <p className="text-xs text-red-600">{imageError}</p>
                ) : (
                  blobUrl && (
                    <img
                      src={blobUrl}
                      alt={`${sourcePreview.file_name} page ${pageNum}`}
                      className="w-full rounded-lg border border-zinc-200"
                    />
                  )
                )}
              </div>
            )}

            {/* Image Preview */}
            {["png", "jpg", "jpeg"].includes(ftype) && sourcePreview && (
              <div className="space-y-3">
                {imageLoading ? (
                  <div className="flex items-center justify-center py-10 text-xs text-zinc-500 gap-2">
                    <Loader2 className="h-4 w-4 animate-spin" />
                    <span>Loading image...</span>
                  </div>
                ) : imageError ? (
                  <p className="text-xs text-red-600">{imageError}</p>
                ) : (
                  blobUrl && (
                    <img
                      src={blobUrl}
                      alt={sourcePreview.file_name}
                      className="w-full rounded-lg border border-zinc-200"
                    />
                  )
                )}
                {sourcePreview.visual_analysis?.image_summary && (
                  <div className="rounded-lg border border-zinc-200 bg-zinc-50 p-2.5 text-xs text-zinc-700">
                    <span className="font-medium text-zinc-900">Visual Summary: </span>
                    {sourcePreview.visual_analysis.image_summary}
                  </div>
                )}
              </div>
            )}

            {/* DOCX Preview */}
            {ftype === "docx" && sourcePreview && (
              <div className="space-y-2.5">
                {sourcePreview.selected_section && (
                  <Badge variant="outline">{sourcePreview.selected_section}</Badge>
                )}
                {(sourcePreview.blocks || []).map((blk, i) => (
                  <div
                    key={i}
                    className="rounded-md border border-zinc-200 bg-zinc-50/70 p-2.5 text-xs text-zinc-700 whitespace-pre-wrap"
                  >
                    {blk.text}
                  </div>
                ))}
              </div>
            )}

            {/* TXT Preview */}
            {ftype === "txt" && sourcePreview && (
              <div className="space-y-2">
                <span className="text-xs text-zinc-500">
                  {sourcePreview.total_lines ?? 0} lines
                </span>
                <pre className="overflow-x-auto rounded-lg border border-zinc-200 bg-zinc-50 p-3 font-mono text-xs text-zinc-800 whitespace-pre-wrap">
                  {sourcePreview.line_slice?.lines
                    ? sourcePreview.line_slice.lines
                        .map((l) => `${l.line_number}: ${l.text}`)
                        .join("\n")
                    : sourcePreview.full_text || ""}
                </pre>
              </div>
            )}
          </>
        )}
      </div>
    </aside>
  );
}
