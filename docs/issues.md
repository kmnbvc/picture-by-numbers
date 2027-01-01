# Open Review Items — Phase D (Stroke Erasure, Border Contour Completion & Single-Pass Segmentation)

Status: all review findings through the diagnostic-noise round are addressed in
the current working tree and verified (82 worker tests + 19 API tests pass; one
regression test per item). This file records the resolved items and what
remains for Phase E.

Resolved in the current tree (for the record):

- Bridge-reach cap vs. admitted geometry: the pair-cost ceiling scales with the
  admitted geometry (`_completion_pair_cost_ceiling`), so small tokens can span
  their own knock-outs.
- Single-tone seed swallowing border ink outside the bbox: seeds are restricted
  to the token bbox ∪ per-glyph boxes (`_token_glyph_mask`).
- Unread halo-fused 2-glyph labels misclassified as outline-touching: weak
  component growth is evaluated against the union of member glyph boxes
  (`_weak_component_topology`).
- Inverted tangent fallback in `_endpoint_tangent`: rewritten; non-degree-1
  endpoints return `None`.
- "Residual glyph crumbs" were a measurement artifact (intentional bridge
  crossings over former glyph pixels; 0 true never-erased crumbs).
- Vestigial `token_center` parameter: removed.
- Diagnostic noise: only mutually facing unmatched endpoints are counted, the
  window is per-axis (Chebyshev), and the summary dedupes endpoints shared by
  overlapping label windows. Per-zone details log at DEBUG, one summary line at
  WARNING.
- Diagnostic reach for large labels: the analysis window now scales with the
  token's longer bbox side (`_completion_window_pad`), so knock-out margins that
  grow with the font stay in reach; small tokens keep the fixed
  `COMPLETION_WINDOW_PAD` (pinned by
  `test_segment_reports_leak_for_large_label_knockout_beyond_fixed_window`).
- Suspect zones are now leak-verified instead of eyeballed:
  `_seal_splits_free_space` draws the counterfactual bridges on the full
  canvas and counts region-sized (≥ `MIN_REGION_AREA`) 4-connected free
  components before/after. A zone is reported only when sealing would
  actually divide regions. The counterfactual must be evaluated globally —
  a cropped window can fake an edge-to-edge barrier from ink continuing past
  the crop (caught while testing). Pinned by
  `test_segment_dismisses_facing_ends_that_seal_no_region` and the
  leak-reporting tests.
- Geometric-cap behavior pinned:
  `test_segment_heals_preexisting_facing_stubs_and_ignores_perpendicular_spurs`
  shows pre-existing facing stub ends near a label heal (intended), while
  perpendicular spurs are never bridged.

Reference benchmark after all fixes (`girl-with-a-pearl.png`, grayscale):
151/151 tokens erased, 0 true crumbs, 23 bridges, region topology unchanged
(249 regions, largest 48.7% of canvas, no leak), segmentation 0.34 s.

---

## Open items

### 1. Four verified region-merge gaps on the reference benchmark (Phase E action list)

Leak verification on the reference image dismisses 8 of the 12 previously
suspect zones as benign (severed decorative strokes over open canvas) and
confirms 4 as genuine region-merge gaps:

| token id | bbox | gap |
|---|---|---|
| 5 | `[602, 161, 610, 173]` | ~6 px contour break at y≈187 |
| 92 | `[394, 647, 400, 652]` | ~5 px contour break at y≈666 |
| 100 | `[765, 700, 776, 710]` | ~23 px contour break at y≈724 |
| 113 | `[754, 787, 760, 797]` | ~21 px contour break at y≈811 |

These are pre-existing breaks in the template's own line work near labels (they
lie outside the erase ROI, so the erasure did not cause them), and the old
pipeline leaves them open as well. Sealing any of them divides region-sized
free space, so each currently merges two areas. Phase E should decide whether
to heal pre-existing gaps near labels (the completion machinery could be
extended to bridge verified leaks) or to accept them as template artwork.

### 2. Small-token diagnostic bound (documented limitation)

Small tokens (longer bbox side ≤ 32 px) keep the fixed `COMPLETION_WINDOW_PAD`
analysis window, so knock-out edges farther than ~15 px from a small label's
bbox remain invisible to both bridging and the diagnostic. Extending that
reach means raising the constant for all tokens (more window-crop artifacts to
filter) or making admission scale with the font. No reference-template case
currently requires it; revisit only if Phase E benchmarks show small-label
knock-outs wider than 15 px.

### 3. Pair-cost cap is purely geometric (Phase E watch item)

The cost ceiling scales with the admitted geometry, so the tangent gates
(`COMPLETION_MIN_COS`, `COMPLETION_MIN_DOT`) are the sole pairing rejection;
pre-existing facing stub ends within reach of a label will bridge (healing an
already-broken line — pinned as intended by the healing/spurs test). Watch the
Phase E photo benchmarks for false bridges in intentionally open-ended
corridors next to labels.

### 4. `border_completion` wiring note (Phase E)

`segment(parsed_numbers=...)` results carry `border_completion` with
`bridges_drawn`, `unmatched_endpoint_count` (globally deduped, leak-verified)
and `unmatched_border_zones`; the legacy `segment(rectified)` result does not
(documented in the `segment()` docstring). Phase E consumers should read it
with `.get("border_completion")` — the same pattern as `scan.py`'s
`.get("outline_mask", ...)`. Verification runs should read the zone records
from the dict (or enable DEBUG logging); only the one-line summary is emitted
at WARNING.
