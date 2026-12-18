import React, { useState } from "react";
import ReactMarkdown from "react-markdown";
import rehypeHighlight from "rehype-highlight";
import remarkGfm from "remark-gfm";
import { Check, Copy } from "lucide-react";

function extractText(node) {
  if (node === null || node === undefined || typeof node === "boolean") {
    return "";
  }
  if (typeof node === "string" || typeof node === "number") {
    return String(node);
  }
  if (Array.isArray(node)) {
    return node.map(extractText).join("");
  }
  if (React.isValidElement(node) && node.props) {
    return extractText(node.props.children);
  }
  return "";
}

function CodeBlock({ className, children, ...props }) {
  const [copied, setCopied] = useState(false);
  const rawCode = extractText(children).replace(/\n$/, "");
  const isBlock = Boolean(className) || rawCode.includes("\n");

  if (!isBlock) {
    return (
      <code
        className="rounded bg-zinc-100 px-1.5 py-0.5 font-mono text-[0.82em] text-zinc-900"
        {...props}
      >
        {children}
      </code>
    );
  }

  const langMatch = /language-([^\s]+)/.exec(className || "");
  const language = langMatch ? langMatch[1] : "code";

  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(rawCode);
      setCopied(true);
      setTimeout(() => setCopied(false), 1800);
    } catch {
      setCopied(false);
    }
  };

  return (
    <div className="my-3 overflow-hidden rounded-lg border border-zinc-200 bg-zinc-50">
      <div className="flex items-center justify-between border-b border-zinc-200 bg-zinc-100/80 px-3 py-1.5 text-xs text-zinc-600">
        <span className="font-mono">{language}</span>
        <button
          type="button"
          onClick={handleCopy}
          aria-label="Copy code"
          className="inline-flex items-center gap-1 rounded px-1.5 py-0.5 text-xs text-zinc-600 hover:bg-zinc-200 hover:text-zinc-900 cursor-pointer"
        >
          {copied ? (
            <>
              <Check className="h-3.5 w-3.5 text-emerald-600" />
              <span>Copied</span>
            </>
          ) : (
            <>
              <Copy className="h-3.5 w-3.5" />
              <span>Copy</span>
            </>
          )}
        </button>
      </div>
      <pre className="overflow-x-auto p-3 text-[13px] leading-relaxed">
        <code className={className} {...props}>
          {children}
        </code>
      </pre>
    </div>
  );
}

export function MarkdownMessage({ content }) {
  return (
    <div className="markdown-body text-sm leading-relaxed text-zinc-800 space-y-2.5 break-words">
      <ReactMarkdown
        remarkPlugins={[remarkGfm]}
        rehypePlugins={[rehypeHighlight]}
        components={{
          code: CodeBlock,
          h1: ({ children }) => <h1 className="text-lg font-semibold text-zinc-900 mt-3">{children}</h1>,
          h2: ({ children }) => <h2 className="text-base font-semibold text-zinc-900 mt-3">{children}</h2>,
          h3: ({ children }) => <h3 className="text-sm font-semibold text-zinc-900 mt-2">{children}</h3>,
          ul: ({ children }) => <ul className="list-disc pl-5 space-y-1">{children}</ul>,
          ol: ({ children }) => <ol className="list-decimal pl-5 space-y-1">{children}</ol>,
          p: ({ children }) => <p className="leading-relaxed">{children}</p>,
          blockquote: ({ children }) => (
            <blockquote className="border-l-2 border-zinc-300 pl-3 text-zinc-600 italic">
              {children}
            </blockquote>
          ),
        }}
      >
        {content || ""}
      </ReactMarkdown>
    </div>
  );
}
