import fs from "node:fs";
import path from "node:path";
import type { NextConfig } from "next";

/**
 * Load NEXT_PUBLIC_* variables from the repository root `.env` as a fallback
 * when not already defined in the environment or `frontend/.env.local`.
 */
function loadRootPublicEnv(): Record<string, string> {
  const result: Record<string, string> = {};
  const rootEnvPath = path.resolve(process.cwd(), "..", ".env");

  if (fs.existsSync(rootEnvPath)) {
    try {
      const content = fs.readFileSync(rootEnvPath, "utf8");
      for (const rawLine of content.split(/\r?\n/)) {
        const line = rawLine.trim();
        if (!line || line.startsWith("#")) continue;
        const eqIdx = line.indexOf("=");
        if (eqIdx === -1) continue;
        const key = line.slice(0, eqIdx).trim();
        if (!key.startsWith("NEXT_PUBLIC_")) continue;
        let val = line.slice(eqIdx + 1).trim();
        if (
          (val.startsWith('"') && val.endsWith('"')) ||
          (val.startsWith("'") && val.endsWith("'"))
        ) {
          val = val.slice(1, -1);
        }
        if (!process.env[key] && val) {
          result[key] = val;
        }
      }
    } catch {
      // Ignore unreadable root .env; explicit process.env takes precedence.
    }
  }

  const explicitApiUrl = process.env.NEXT_PUBLIC_API_URL;
  const resolvedApiUrl =
    explicitApiUrl !== undefined
      ? explicitApiUrl === "/" || explicitApiUrl === "same-origin"
        ? ""
        : explicitApiUrl
      : process.env.VERCEL === "1"
        ? ""
        : result.NEXT_PUBLIC_API_URL || "http://localhost:8000";

  return {
    NEXT_PUBLIC_API_URL: resolvedApiUrl,
    NEXT_PUBLIC_SUPABASE_URL:
      process.env.NEXT_PUBLIC_SUPABASE_URL ||
      result.NEXT_PUBLIC_SUPABASE_URL ||
      "",
    NEXT_PUBLIC_SUPABASE_ANON_KEY:
      process.env.NEXT_PUBLIC_SUPABASE_ANON_KEY ||
      result.NEXT_PUBLIC_SUPABASE_ANON_KEY ||
      "",
  };
}

const nextConfig: NextConfig = {
  env: loadRootPublicEnv(),
  images: {
    unoptimized: true,
  },
  turbopack: {
    rules: {
      "*.css": {
        loaders: ["@tailwindcss/turbopack"],
        as: "*.css",
      },
    },
  },
};

export default nextConfig;
