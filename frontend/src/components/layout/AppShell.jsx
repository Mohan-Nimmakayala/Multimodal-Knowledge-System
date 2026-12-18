import React from "react";
import { AlertCircle, Loader2, RefreshCw } from "lucide-react";
import { useApp } from "@/contexts/AppContext";
import { Button } from "@/components/ui/button";
import { ChatArea } from "@/components/chat/ChatArea";
import { LibraryDrawer } from "@/components/library/LibraryDrawer";
import { Sidebar } from "@/components/sidebar/Sidebar";
import { SourcePreviewPanel } from "@/components/sources/SourcePreviewPanel";

export function AppShell() {
  const { isInitializing, bootError, sidebarOpen, setSidebarOpen } = useApp();

  if (isInitializing) {
    return (
      <div className="flex h-screen w-screen items-center justify-center bg-white text-zinc-600 gap-2 text-sm">
        <Loader2 className="h-4 w-4 animate-spin" />
        <span>Connecting to Multimodal Knowledge Assistant...</span>
      </div>
    );
  }

  if (bootError) {
    return (
      <div className="flex h-screen w-screen flex-col items-center justify-center bg-white p-6 text-center">
        <AlertCircle className="h-8 w-8 text-red-600 mb-3" />
        <h1 className="text-base font-semibold text-zinc-900">Backend Unavailable</h1>
        <p className="mt-1 max-w-md text-sm text-zinc-500">{bootError}</p>
        <Button
          variant="outline"
          size="sm"
          className="mt-4"
          onClick={() => window.location.reload()}
        >
          <RefreshCw className="h-3.5 w-3.5" />
          <span>Retry Connection</span>
        </Button>
      </div>
    );
  }

  return (
    <div className="flex h-screen w-screen overflow-hidden bg-white text-zinc-900">
      {/* Mobile backdrop when sidebar is open */}
      {sidebarOpen && (
        <div
          className="fixed inset-0 z-20 bg-black/30 md:hidden"
          onClick={() => setSidebarOpen(false)}
          aria-hidden="true"
        />
      )}

      <div
        className={`${
          sidebarOpen ? "fixed inset-y-0 left-0 z-30 md:static md:z-auto" : "hidden"
        } h-full`}
      >
        <Sidebar />
      </div>

      <main className="flex h-full min-w-0 flex-1">
        <ChatArea />
        <SourcePreviewPanel />
      </main>

      <LibraryDrawer />
    </div>
  );
}
