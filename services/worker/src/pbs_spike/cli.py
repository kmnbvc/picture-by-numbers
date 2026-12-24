"""Command line entry point for the M0 spike."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from .config import (
    CANONICAL_H,
    CANONICAL_W,
    DEFAULT_COUNT,
    DEFAULT_GRID,
    DEFAULT_SEED,
)
from .evaluate import aggregate, evaluate_sample, write_report
from .ocr import build_ocr
from .pipeline import run_sample
from .synth import write_dataset
from .visualize import visualize


def _synth(args: argparse.Namespace) -> None:
    paths = write_dataset(
        args.out,
        count=args.count,
        seed=args.seed,
        width=args.width,
        height=args.height,
        grid=tuple(args.grid),
        num_colors=args.colors,
        num_regions=args.regions,
    )
    print(f"wrote {len(paths)} synthetic canvases to {args.out}")


def _run(args: argparse.Namespace) -> None:
    data = Path(args.data)
    gt_paths = sorted(data.glob("canvas_*.json"))
    if not gt_paths:
        raise SystemExit(f"no canvas_*.json files in {data}")

    ocr = build_ocr(args.ocr)
    print(f"OCR backend: {ocr.name}")
    metrics = []
    started = time.time()
    for gt_path in gt_paths:
        result = run_sample(gt_path, ocr=ocr, quad_mode=args.quad_mode)
        metrics.append(evaluate_sample(result["gt"], result))
        if not args.no_viz:
            visualize(result["gt"], result, Path(args.out) / "viz" / f"{result['gt']['id']}.png")
        m = metrics[-1]
        print(
            f"{result['gt']['id']}: regions {m['regions_detected']}/{m['regions_gt']}, "
            f"tokens {m['tokens_detected']}/{m['tokens_gt']}, "
            f"purity {m['cluster_purity']:.3f}, OCR {m['ocr_cluster_accuracy']:.3f}"
        )

    summary = aggregate(metrics)
    summary["ocr_backend"] = ocr.name
    summary["quad_mode"] = args.quad_mode
    summary["elapsed_seconds"] = time.time() - started
    report = write_report(summary, args.out)
    print(f"\nreport: {report}")
    print(f"mean purity: {summary['cluster_purity']:.3f}")
    print(f"mean OCR cluster accuracy: {summary['ocr_cluster_accuracy']:.3f}")
    print(f"mean region number accuracy: {summary['region_number_accuracy']:.3f}")
    print(f"quads detected: {summary['quads_detected']}/{summary['samples']}")


def main() -> None:
    parser = argparse.ArgumentParser(prog="pbs-spike")
    sub = parser.add_subparsers(dest="command", required=True)

    synth = sub.add_parser("synth", help="generate synthetic canvases with ground truth")
    synth.add_argument("--out", default="data/synthetic")
    synth.add_argument("--count", type=int, default=DEFAULT_COUNT)
    synth.add_argument("--seed", type=int, default=DEFAULT_SEED)
    synth.add_argument("--width", type=int, default=CANONICAL_W)
    synth.add_argument("--height", type=int, default=CANONICAL_H)
    synth.add_argument(
        "--grid",
        type=int,
        nargs=2,
        default=DEFAULT_GRID,
        help="Voronoi seed grid nx ny (ignored when --regions is set)",
    )
    synth.add_argument(
        "--regions",
        type=int,
        default=None,
        help="exact number of regions to generate (default: derived from --grid)",
    )
    synth.add_argument(
        "--colors",
        type=int,
        default=None,
        help="number of colors/numbers (default: 24, capped at region count; max 99)",
    )
    synth.set_defaults(func=_synth)

    run = sub.add_parser("run", help="run rectify/segment/cluster and write a report")
    run.add_argument("--data", default="data/synthetic")
    run.add_argument("--out", default="artifacts")
    run.add_argument(
        "--ocr",
        default="auto",
        choices=["auto", "paddleocr", "rapidocr", "none"],
    )
    run.add_argument("--quad-mode", default="auto", choices=["auto", "gt", "detect"])
    run.add_argument("--no-viz", action="store_true")
    run.set_defaults(func=_run)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
