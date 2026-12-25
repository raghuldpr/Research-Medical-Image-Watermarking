"""CLI entry point to execute the fixed-alpha DWT-SVD baseline pipeline."""

from __future__ import annotations

import argparse
from pathlib import Path

from src.experiments import run_all_baseline_experiments


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run fixed-alpha 1-level Haar DWT-SVD baseline experiments.")
    parser.add_argument(
        "--project-root",
        type=Path,
        default=Path(__file__).resolve().parent.parent,
        help="Root directory of the Research project.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed for watermark generation.")
    parser.add_argument(
        "--no-save-images",
        action="store_true",
        help="Skip writing reconstructed watermarked PNGs under results/baseline/watermarked_images/.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    run_all_baseline_experiments(
        project_root=args.project_root,
        seed=args.seed,
        save_watermarked_images=not args.no_save_images,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
