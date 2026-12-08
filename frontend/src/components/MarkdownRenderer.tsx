"use client";

import { memo, useMemo } from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import remarkMath from "remark-math";
import rehypeKatex from "rehype-katex";

/**
 * Normalizes LaTeX delimiters (`\(...\)` and `\[...\]`) into remark-math
 * delimiters while escaping standalone currency amounts (e.g. `$179,500`,
 * `($1000)`, `$40k`, `$0.00`) without disturbing valid inline math such as
 * `$40$`, `$2.1$`, `$179.5$`, or `$40 + 2.1 \times 70 = 179.5$`.
 */
export function normalizeMathMarkdown(input: string): string {
  if (!input) return "";

  // 1. Protect fenced code blocks
  const codeSegments = input.split(/(```[\s\S]*?```)/g);
  return codeSegments
    .map((segment, index) => {
      if (index % 2 === 1) return segment;

      // 2. Protect inline code spans
      const inlineCodeParts = segment.split(/(`[^`\n]+`)/g);
      return inlineCodeParts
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

          // 3. Protect display math blocks ($$...$$) before inspecting single `$`
          const displayMathParts = text.split(/(\$\$[\s\S]*?\$\$)/g);
          return displayMathParts
            .map((chunk, j) => {
              if (j % 2 === 1) return chunk;

              // 4. Escape genuine currency `$179,500`, `($1000)`, `$40k`, `$0.00`.
              //    - Must NOT be immediately followed by `$` (preserves `$40$`, `$2.1$`, `$179.5$`)
              //    - Must NOT be followed by math operators (`+`, `-`, `=`, `\`, `^`, `_`, `/`, `×`, `·`, single `*`)
              //    - Must end at whitespace, punctuation, closing paren/bracket, markdown `**`, or EOL
              //    - Uses a function callback so JS never interprets `$$` in replacement strings!
              return chunk.replace(
                /(^|[^\\$])\$(\d[\d,]*(?:\.\d+)?[kKmMbB]?)(?!\d|\.\d|,\d|\$)(?=(?:$|\*\*|[\s,.;:!?)\]]))(?!\s*(?:\$|[+\-=<>×·/\\^_]|\*(?!\*)))/g,
                (_match, prefix: string, amount: string) =>
                  `${prefix}\\$${amount}`
              );
            })
            .join("");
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
