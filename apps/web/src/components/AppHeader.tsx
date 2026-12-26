"use client";

import Link from "next/link";

export function AppHeader({
  authEnabled,
  authenticated,
  authBusy,
  onLogout,
}: {
  authEnabled: boolean;
  authenticated: boolean;
  authBusy: boolean;
  onLogout: () => void;
}) {
  return (
    <header>
      <div className="header-row">
        <div>
          <h1><Link href="/" style={{ color: "inherit", textDecoration: "none" }}>Picture by Numbers</Link></h1>
          <p>Scan a paint-by-numbers canvas, fix numbers, then color it.</p>
        </div>
        <div className="auth-bar">
          {authEnabled ? (
            authenticated ? (
              <>
                <span className="auth-status ok">Password protected</span>
                <button onClick={onLogout} disabled={authBusy}>{authBusy ? "..." : "Log out"}</button>
              </>
            ) : (
              <span className="auth-status warn">Login required</span>
            )
          ) : (
            <span className="auth-status muted">Auth disabled</span>
          )}
        </div>
      </div>
    </header>
  );
}
