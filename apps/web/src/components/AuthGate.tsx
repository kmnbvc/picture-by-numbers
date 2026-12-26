"use client";

import type { FormEvent } from "react";

export function AuthGate({
  checked,
  blocked,
  busy,
  error,
  password,
  setPassword,
  onLogin,
}: {
  checked: boolean;
  blocked: boolean;
  busy: boolean;
  error: string | null;
  password: string;
  setPassword: (v: string) => void;
  onLogin: (e?: FormEvent) => Promise<boolean> | void;
}) {
  if (!checked) {
    return (
      <section className="card">
        <h2>Connecting</h2>
        <p className="hint">Checking API and authentication status...</p>
      </section>
    );
  }
  if (!blocked) return null;
  return (
    <section className="card">
      <h2>Login</h2>
      <p className="hint">This API is protected by <code>PBS_AUTH_PASSWORD</code>. Enter the password to continue.</p>
      <form className="row" onSubmit={(e) => void onLogin(e)}>
        <label style={{ minWidth: 260 }}>
          Password
          <input
            type="password"
            value={password}
            onChange={(e) => setPassword(e.target.value)}
            autoComplete="current-password"
            placeholder="Enter API password"
          />
        </label>
        <button className="primary" type="submit" disabled={busy}>{busy ? "Logging in..." : "Log in"}</button>
      </form>
      {error && <p className="error-text" role="alert">{error}</p>}
    </section>
  );
}
