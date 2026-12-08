"use client";

import { memo, useMemo } from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import remarkMath from "remark-math";
import rehypeKatex from "rehype-katex";

/**
 * Normalizes LaTeX delimiters (`\(...\)` and `\[...\]`) into remark-math
 * delimiters while escaping currency dollar signs (e.g. `$179,500`, `$1000`,
 * `$40k`) so remark-math does not misinterpret prose prices as math mode.
 */
function normalizeMathMarkdown(input: string): string {
  if (!input) return "";

  // Split by fenced code blocks so code is never altered
  const segments = input.split(/(```[\s\S]*?```)/g);
  return segments
    .map((segment, index) => {
      if (index % 2 === 1) return segment;

      // Also protect inline code spans
      const inlineParts = segment.split(/(`[^`\n]+`)/g);
      return inlineParts
        .map((part, i) => {
          if (i % 2 === 1) return part;

          let text = part;
          // Convert display math \[ ... \] -> $$ ... $$
          text = text.replace(
            /\\\[([\s\S]*?)\\\]/g,
            (_, expr: string) => `\n$$\n${expr.trim()}\n$$\n`
          );
          // Convert inline math \( ... \) -> $ ... $
          text = text.replace(
            /\\\(([\s\S]*?)\\\)/g,
            (_, expr: string) => `$${expr.trim()}$`
          );

          // Protect currency values like $179,500, $1000, $40k, $0.00
          // Avoid touching already escaped \$ or display math $$
          text = text.replace(
            /(^|[^\\$])\$(\d[\d,]*(?:\.\d+)?[kKmMbB]?)(?![^\s$]*[\\^_=])/g,
            "$1\\$$2"
          );

          return text;
        })
        .join("");
    })
    .join("");
}

interface MarkdownRendererProps {
  content: string;
  isStreaming?: boolean;
}

export const MarkdownRenderer = memo(function MarkdownRenderer({
  content,
  isStreaming = false,
}: MarkdownRendererProps) {
  const normalized = useMemo(() => normalizeMathMarkdown(content), [content]);

  return (
    <div className="editorial-prose">
      <ReactMarkdown
        remarkPlugins={[remarkGfm, remarkMath]}
        rehypePlugins={[[rehypeKatex, { strict: false, throwOnError: false }]]}
        components={{
          table: ({ children, ...props }) => (
            <div className="table-wrap">
              <table {...props}>{children}</table>
            </div>
          ),
          a: ({ href, children, ...props }) => (
            <a
              href={href}
              target="_blank"
              rel="noopener noreferrer"
              {...props}
            >
              {children}
            </a>
          ),
        }}
      >
        {normalized}
      </ReactMarkdown>
      {isStreaming && (
        <span className="streaming-caret" aria-hidden="true" />
      )}
    </div>
  );
});
