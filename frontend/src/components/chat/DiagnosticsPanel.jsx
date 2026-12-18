import React, { useState } from "react";
import { ChevronDown, ChevronRight, Cpu } from "lucide-react";

export function DiagnosticsPanel({ diagnostics }) {
  const [open, setOpen] = useState(false);
  if (!diagnostics || typeof diagnostics !== "object") return null;

  const retrievalMs = diagnostics.latency?.retrieval_ms?.total_ms;
  const genSec = diagnostics.latency?.generation_seconds;

  return (
    <div className="mt-2">
      <button
        type="button"
        onClick={() => setOpen((v) => !v)}
        className="inline-flex items-center gap-1.5 text-xs text-zinc-500 hover:text-zinc-800 cursor-pointer"
      >
        {open ? <ChevronDown className="h-3.5 w-3.5" /> : <ChevronRight className="h-3.5 w-3.5" />}
        <Cpu className="h-3.5 w-3.5" />
        <span>Diagnostics</span>
      </button>

      {open && (
        <div className="mt-1.5 rounded-lg border border-zinc-200 bg-zinc-50/80 p-3 text-xs text-zinc-600 grid grid-cols-2 sm:grid-cols-3 gap-x-4 gap-y-2">
          {diagnostics.provider && (
            <div>
              <span className="text-zinc-400">Provider: </span>
              <span className="font-medium text-zinc-800">{diagnostics.provider}</span>
            </div>
          )}
          {diagnostics.model && (
            <div>
              <span className="text-zinc-400">Model: </span>
              <span className="font-mono text-zinc-800">{diagnostics.model}</span>
            </div>
          )}
          {typeof diagnostics.fallback_triggered === "boolean" && (
            <div>
              <span className="text-zinc-400">Failover: </span>
              <span className="font-medium text-zinc-800">
                {diagnostics.fallback_triggered ? "Yes" : "No"}
              </span>
            </div>
          )}
          {diagnostics.primary_error_category && (
            <div>
              <span className="text-zinc-400">Primary error: </span>
              <span className="font-mono text-amber-700">{diagnostics.primary_error_category}</span>
            </div>
          )}
          {diagnostics.retrieval_mode && (
            <div>
              <span className="text-zinc-400">Retrieval: </span>
              <span className="font-medium text-zinc-800">
                {diagnostics.retrieval_status_label || diagnostics.retrieval_mode}
              </span>
            </div>
          )}
          {typeof diagnostics.retrieved_count === "number" && (
            <div>
              <span className="text-zinc-400">Passages: </span>
              <span className="font-medium text-zinc-800">{diagnostics.retrieved_count}</span>
            </div>
          )}
          {diagnostics.evidence_gate && typeof diagnostics.evidence_gate.sufficient === "boolean" && (
            <div>
              <span className="text-zinc-400">Evidence gate: </span>
              <span className="font-medium text-zinc-800">
                {diagnostics.evidence_gate.sufficient ? "Sufficient" : "Insufficient"}
              </span>
            </div>
          )}
          {typeof retrievalMs === "number" && (
            <div>
              <span className="text-zinc-400">Retrieval ms: </span>
              <span className="font-mono text-zinc-800">{retrievalMs}</span>
            </div>
          )}
          {typeof genSec === "number" && (
            <div>
              <span className="text-zinc-400">Generation s: </span>
              <span className="font-mono text-zinc-800">{genSec}</span>
            </div>
          )}
        </div>
      )}
    </div>
  );
}
