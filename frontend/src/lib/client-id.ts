const CLIENT_ID_STORAGE_KEY = "nidus_client_id";

function generateUuid(): string {
  if (typeof crypto !== "undefined" && typeof crypto.randomUUID === "function") {
    return crypto.randomUUID();
  }
  return "xxxxxxxx-xxxx-4xxx-yxxx-xxxxxxxxxxxx".replace(/[xy]/g, (c) => {
    const r = Math.floor(Math.random() * 16);
    const v = c === "x" ? r : (r & 0x3) | 0x8;
    return v.toString(16);
  });
}

/**
 * Returns the persistent anonymous browser guest ID (`nidus_client_id`),
 * creating and storing a fresh UUID if none exists yet.
 */
export function getOrCreateClientId(): string {
  if (typeof window === "undefined") {
    return "";
  }
  try {
    const existing = window.localStorage.getItem(CLIENT_ID_STORAGE_KEY);
    if (existing && existing.trim().length >= 8) {
      return existing.trim();
    }
    const created = generateUuid();
    window.localStorage.setItem(CLIENT_ID_STORAGE_KEY, created);
    return created;
  } catch {
    return generateUuid();
  }
}

/**
 * Rotates `nidus_client_id` to a brand-new UUID on sign-out so previously
 * claimed account threads are never exposed in anonymous guest mode.
 */
export function rotateClientId(): string {
  const next = generateUuid();
  if (typeof window !== "undefined") {
    try {
      window.localStorage.setItem(CLIENT_ID_STORAGE_KEY, next);
    } catch {
      // Storage unavailable (private mode); return ephemeral UUID.
    }
  }
  return next;
}
