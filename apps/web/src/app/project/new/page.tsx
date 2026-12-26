"use client";

import { Suspense } from "react";
import { CaptureFlow } from "../../../components/CaptureFlow";

export default function NewProjectPage() {
  return (
    <Suspense fallback={<main><section className="card"><p className="hint">Loading…</p></section></main>}>
      <CaptureFlow mode="new-project" />
    </Suspense>
  );
}
