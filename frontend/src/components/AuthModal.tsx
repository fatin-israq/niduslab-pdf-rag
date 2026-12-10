"use client";

import { useEffect, useRef, useState } from "react";
import type { Session } from "@supabase/supabase-js";
import {
  AlertCircle,
  CheckCircle2,
  Eye,
  EyeOff,
  Loader2,
  Lock,
  Mail,
  ShieldCheck,
  X,
} from "lucide-react";
import {
  getAuthRedirectUrl,
  getSupabaseClient,
  isSupabaseConfigured,
} from "@/lib/supabase";
import { BrandIcon } from "./BrandIcon";

interface AuthModalProps {
  open: boolean;
  guestSessionCount: number;
  onClose: () => void;
  onAuthSuccess: (session: Session) => Promise<void>;
}

export function AuthModal(props: AuthModalProps) {
  if (!props.open) return null;
  return <AuthModalDialog {...props} />;
}

function AuthModalDialog({
  guestSessionCount,
  onClose,
  onAuthSuccess,
}: AuthModalProps) {
  const [mode, setMode] = useState<"signin" | "signup">("signin");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [showPassword, setShowPassword] = useState(false);
  const [submitting, setSubmitting] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [infoMsg, setInfoMsg] = useState<string | null>(null);
  const emailRef = useRef<HTMLInputElement>(null);

  const supabaseConfigured = isSupabaseConfigured();

  useEffect(() => {
    const timer = window.setTimeout(() => emailRef.current?.focus(), 40);
    const handleKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose();
    };
    window.addEventListener("keydown", handleKeyDown);
    return () => {
      window.clearTimeout(timer);
      window.removeEventListener("keydown", handleKeyDown);
    };
  }, [onClose]);

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setErrorMsg(null);
    setInfoMsg(null);

    const supabase = getSupabaseClient();
    if (!supabase) {
      setErrorMsg(
        "Supabase Auth is not configured in this environment. Your chats continue saving in Guest mode."
      );
      return;
    }

    const trimmedEmail = email.trim();
    if (!trimmedEmail || !password) {
      setErrorMsg("Please enter both your email address and password.");
      return;
    }
    if (mode === "signup" && password.length < 6) {
      setErrorMsg("Password must be at least 6 characters.");
      return;
    }

    setSubmitting(true);
    try {
      if (mode === "signin") {
        const { data, error } = await supabase.auth.signInWithPassword({
          email: trimmedEmail,
          password,
        });
        if (error) {
          setErrorMsg(error.message);
          return;
        }
        if (data.session) {
          await onAuthSuccess(data.session);
          setEmail("");
          setPassword("");
          onClose();
        }
      } else {
        const emailRedirectTo = getAuthRedirectUrl();
        const { data, error } = await supabase.auth.signUp({
          email: trimmedEmail,
          password,
          options: emailRedirectTo ? { emailRedirectTo } : undefined,
        });
        if (error) {
          setErrorMsg(error.message);
          return;
        }
        if (data.session) {
          await onAuthSuccess(data.session);
          setEmail("");
          setPassword("");
          onClose();
        } else {
          setInfoMsg(
            "Account created. Check your email inbox and click the confirmation link to return here signed in and claim your guest chats."
          );
        }
      }
    } catch (err) {
      setErrorMsg(
        err instanceof Error ? err.message : "Authentication failed. Please retry."
      );
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <div
      role="dialog"
      aria-modal="true"
      aria-labelledby="auth-modal-title"
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/45 p-4 backdrop-blur-[2px]"
      onMouseDown={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <div className="w-full max-w-md rounded-2xl border border-[var(--border-strong)] bg-[var(--surface-card)] p-6 shadow-2xl">
        {/* Header */}
        <div className="flex items-start justify-between gap-4">
          <div className="flex items-start gap-3">
            <BrandIcon variant="badge" className="mt-0.5 h-9 w-9 shrink-0" />
            <div>
              <h2
                id="auth-modal-title"
                className="font-serif text-xl font-semibold tracking-tight text-[var(--ink-primary)]"
              >
                {mode === "signin"
                  ? "Sign in to NidusLab"
                  : "Create a free account"}
              </h2>
              <p className="mt-1 text-sm leading-relaxed text-[var(--ink-secondary)]">
                Sync your grounded reading history across devices.
                {guestSessionCount > 0
                  ? ` Your ${guestSessionCount} guest ${
                      guestSessionCount === 1 ? "chat" : "chats"
                    } will be claimed automatically.`
                  : " Any guest chats in this browser will be claimed automatically."}
              </p>
            </div>
          </div>
          <button
            type="button"
            onClick={onClose}
            aria-label="Close sign in dialog"
            className="rounded-lg p-1.5 text-[var(--ink-muted)] transition-colors hover:bg-[var(--surface-elevated)] hover:text-[var(--ink-primary)]"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        {/* Mode Switcher */}
        <div className="mt-5 grid grid-cols-2 rounded-xl border border-[var(--border-subtle)] bg-[var(--surface-sidebar)] p-1">
          <button
            type="button"
            onClick={() => {
              setMode("signin");
              setErrorMsg(null);
              setInfoMsg(null);
            }}
            className={`rounded-lg py-1.5 text-sm font-medium transition-colors ${
              mode === "signin"
                ? "bg-[var(--surface-card)] text-[var(--ink-primary)] shadow-xs"
                : "text-[var(--ink-secondary)] hover:text-[var(--ink-primary)]"
            }`}
          >
            Sign in
          </button>
          <button
            type="button"
            onClick={() => {
              setMode("signup");
              setErrorMsg(null);
              setInfoMsg(null);
            }}
            className={`rounded-lg py-1.5 text-sm font-medium transition-colors ${
              mode === "signup"
                ? "bg-[var(--surface-card)] text-[var(--ink-primary)] shadow-xs"
                : "text-[var(--ink-secondary)] hover:text-[var(--ink-primary)]"
            }`}
          >
            Create account
          </button>
        </div>

        {!supabaseConfigured && (
          <div className="mt-4 flex items-start gap-2.5 rounded-xl border border-[var(--border-subtle)] bg-[var(--accent-amber-soft)] px-3.5 py-2.5 text-xs leading-relaxed text-[var(--ink-primary)]">
            <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-[var(--accent-amber)]" />
            <span>
              Supabase environment variables are not set. Guest mode remains fully
              functional using local storage persistence.
            </span>
          </div>
        )}

        <form onSubmit={handleSubmit} className="mt-5 space-y-4">
          <div>
            <label
              htmlFor="auth-email"
              className="mb-1.5 block text-xs font-medium text-[var(--ink-secondary)]"
            >
              Email address
            </label>
            <div className="relative">
              <Mail className="pointer-events-none absolute top-1/2 left-3 h-4 w-4 -translate-y-1/2 text-[var(--ink-muted)]" />
              <input
                ref={emailRef}
                id="auth-email"
                type="email"
                autoComplete="email"
                required
                value={email}
                onChange={(e) => setEmail(e.target.value)}
                placeholder="researcher@example.com"
                disabled={!supabaseConfigured || submitting}
                className="w-full rounded-xl border border-[var(--border-subtle)] bg-[var(--surface-page)] py-2.5 pr-3 pl-9.5 text-sm text-[var(--ink-primary)] placeholder:text-[var(--ink-muted)] focus:border-[var(--accent-amber)] focus:outline-none disabled:opacity-60"
              />
            </div>
          </div>

          <div>
            <label
              htmlFor="auth-password"
              className="mb-1.5 block text-xs font-medium text-[var(--ink-secondary)]"
            >
              Password
            </label>
            <div className="relative">
              <Lock className="pointer-events-none absolute top-1/2 left-3 h-4 w-4 -translate-y-1/2 text-[var(--ink-muted)]" />
              <input
                id="auth-password"
                type={showPassword ? "text" : "password"}
                autoComplete={
                  mode === "signin" ? "current-password" : "new-password"
                }
                required
                minLength={6}
                value={password}
                onChange={(e) => setPassword(e.target.value)}
                placeholder={
                  mode === "signin" ? "Enter your password" : "Minimum 6 characters"
                }
                disabled={!supabaseConfigured || submitting}
                className="w-full rounded-xl border border-[var(--border-subtle)] bg-[var(--surface-page)] py-2.5 pr-10 pl-9.5 text-sm text-[var(--ink-primary)] placeholder:text-[var(--ink-muted)] focus:border-[var(--accent-amber)] focus:outline-none disabled:opacity-60"
              />
              <button
                type="button"
                onClick={() => setShowPassword((prev) => !prev)}
                aria-label={showPassword ? "Hide password" : "Show password"}
                className="absolute top-1/2 right-2.5 -translate-y-1/2 rounded p-1 text-[var(--ink-muted)] hover:text-[var(--ink-primary)]"
              >
                {showPassword ? (
                  <EyeOff className="h-4 w-4" />
                ) : (
                  <Eye className="h-4 w-4" />
                )}
              </button>
            </div>
          </div>

          {errorMsg && (
            <div
              role="alert"
              className="flex items-start gap-2 rounded-xl border border-[var(--accent-danger)]/30 bg-[var(--accent-danger-soft)] px-3 py-2.5 text-xs leading-relaxed text-[var(--accent-danger)]"
            >
              <AlertCircle className="mt-0.5 h-4 w-4 shrink-0" />
              <span>{errorMsg}</span>
            </div>
          )}

          {infoMsg && (
            <div
              role="status"
              className="flex items-start gap-2 rounded-xl border border-[var(--accent-emerald)]/30 bg-[var(--accent-emerald-soft)] px-3 py-2.5 text-xs leading-relaxed text-[var(--accent-emerald)]"
            >
              <CheckCircle2 className="mt-0.5 h-4 w-4 shrink-0" />
              <span>{infoMsg}</span>
            </div>
          )}

          <button
            type="submit"
            disabled={!supabaseConfigured || submitting}
            className="flex w-full items-center justify-center gap-2 rounded-xl bg-[var(--accent-amber)] px-4 py-2.5 text-sm font-medium text-white transition-colors hover:bg-[var(--accent-amber-hover)] disabled:cursor-not-allowed disabled:opacity-50"
          >
            {submitting ? (
              <>
                <Loader2 className="h-4 w-4 animate-spin" />
                <span>
                  {mode === "signin" ? "Signing in & claiming chats..." : "Creating account..."}
                </span>
              </>
            ) : (
              <span>
                {mode === "signin" ? "Sign in & claim guest chats" : "Create account"}
              </span>
            )}
          </button>
        </form>

        <div className="mt-4 flex items-center gap-2 border-t border-[var(--border-subtle)] pt-3.5 text-xs text-[var(--ink-muted)]">
          <ShieldCheck className="h-3.5 w-3.5 shrink-0 text-[var(--accent-emerald)]" />
          <span>
            Optional — you can also keep reading and chatting anonymously at any time.
          </span>
        </div>
      </div>
    </div>
  );
}
