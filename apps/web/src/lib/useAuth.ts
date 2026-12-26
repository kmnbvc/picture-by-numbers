"use client";

import { useCallback, useEffect, useState } from "react";
import { client, errorMessage, isUnauthorized } from "./api";

export type AuthState = {
  checked: boolean;
  enabled: boolean;
  authenticated: boolean;
  busy: boolean;
  error: string | null;
  password: string;
  setPassword: (v: string) => void;
  login: (e?: { preventDefault?: () => void }) => Promise<boolean>;
  logout: () => Promise<void>;
  refresh: () => Promise<void>;
  handleApiError: (err: unknown, fallback: string, opts?: { silent?: boolean; authMessage?: string; onUnauthorized?: () => void }) => boolean;
};

export function useAuth() {
  const [checked, setChecked] = useState(false);
  const [enabled, setEnabled] = useState(false);
  const [authenticated, setAuthenticated] = useState(true);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [password, setPassword] = useState("");

  const refresh = useCallback(async () => {
    setChecked(false);
    try {
      const status = await client.authStatus();
      setEnabled(status.auth_enabled);
      setAuthenticated(status.authenticated);
      setError(null);
    } catch (err) {
      setError(errorMessage(err, "Could not connect to API"));
    } finally {
      setChecked(true);
    }
  }, []);

  useEffect(() => { void refresh(); }, [refresh]);

  const login = useCallback(async (e?: { preventDefault?: () => void }) => {
    e?.preventDefault?.();
    if (!password.trim()) { setError("Enter the password."); return false; }
    setBusy(true);
    setError(null);
    try {
      await client.login(password);
      const status = await client.authStatus();
      setEnabled(status.auth_enabled);
      if (status.auth_enabled && !status.authenticated) {
        setAuthenticated(false);
        setError("Login succeeded but the session cookie was not stored/sent. If running locally, use the default same-origin setup (leave NEXT_PUBLIC_API_BASE empty) or access web/API via the same host.");
        return false;
      }
      setPassword("");
      setAuthenticated(true);
      setError(null);
      setChecked(true);
      return true;
    } catch (err) {
      if (isUnauthorized(err)) setError("Incorrect password.");
      else setError(errorMessage(err, "Login failed."));
      return false;
    } finally {
      setBusy(false);
    }
  }, [password]);

  const logout = useCallback(async () => {
    setBusy(true);
    try { await client.logout(); } finally {
      setBusy(false);
      setAuthenticated(false);
      setError(null);
    }
  }, []);

  const handleApiError = useCallback((err: unknown, fallback: string, opts?: { silent?: boolean; authMessage?: string; onUnauthorized?: () => void }) => {
    if (isUnauthorized(err)) {
      setAuthenticated(false);
      setError(opts?.authMessage ?? "Session expired. Please log in.");
      opts?.onUnauthorized?.();
      return true;
    }
    return false;
  }, []);

  return { checked, enabled, authenticated, busy, error, password, setPassword, login, logout, refresh, handleApiError };
}
