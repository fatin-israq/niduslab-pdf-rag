import type { SVGProps } from "react";

interface BrandIconProps extends SVGProps<SVGSVGElement> {
  /**
   * "mark" renders the standalone geometric NidusLab folded-folio N emblem.
   * "badge" renders the emblem inside a refined dark obsidian squircle badge.
   */
  variant?: "mark" | "badge";
}

/**
 * Original NidusLab emblem:
 * An architectural folded-folio "N" monogram combining two precision page
 * planes and an indexed apex node — unique to NidusLab's textbook RAG workspace.
 */
export function BrandIcon({
  variant = "mark",
  className = "h-7 w-7",
  ...props
}: BrandIconProps) {
  if (variant === "badge") {
    return (
      <svg
        viewBox="0 0 64 64"
        fill="none"
        xmlns="http://www.w3.org/2000/svg"
        className={className}
        aria-hidden="true"
        {...props}
      >
        <rect
          x="2"
          y="2"
          width="60"
          height="60"
          rx="16"
          fill="#1F1F1D"
          stroke="#3A3935"
          strokeWidth="2"
        />
        {/* Left vertical folio plane */}
        <path
          d="M17 47V20.5C17 18.015 19.015 16 21.5 16H24.2L24.2 47H17Z"
          fill="#D97757"
        />
        {/* Diagonal precision fold bridging left & right planes */}
        <path
          d="M20.5 16H25.2L43.5 47H38.8L20.5 16Z"
          fill="#F4EDE4"
        />
        {/* Right vertical folio plane */}
        <path
          d="M39.8 16H47V42.5C47 44.985 44.985 47 42.5 47H39.8V16Z"
          fill="#D97757"
        />
        {/* Subtle top-right folded page corner accent */}
        <path
          d="M39.8 16L47 23.2V16H39.8Z"
          fill="#EA9B7E"
        />
        {/* Subtle bottom-left anchor bevel */}
        <path
          d="M17 39.8L24.2 47H17V39.8Z"
          fill="#B95D3F"
        />
      </svg>
    );
  }

  return (
    <svg
      viewBox="0 0 48 48"
      fill="none"
      xmlns="http://www.w3.org/2000/svg"
      className={className}
      aria-hidden="true"
      {...props}
    >
      {/* Left vertical folio plane */}
      <path
        d="M9 40V12.5C9 10.015 11.015 8 13.5 8H16.6V40H9Z"
        fill="currentColor"
      />
      {/* Right vertical folio plane */}
      <path
        d="M31.4 8H39V35.5C39 37.985 36.985 40 34.5 40H31.4V8Z"
        fill="currentColor"
      />
      {/* Precision diagonal fold linking both planes */}
      <path
        d="M12.6 8H18.4L35.4 40H29.6L12.6 8Z"
        fill="var(--ink-primary, #F4EDE4)"
      />
      {/* Indexed top-right page corner cut */}
      <path
        d="M31.4 8L39 15.6V8H31.4Z"
        fill="currentColor"
        opacity="0.55"
      />
    </svg>
  );
}
