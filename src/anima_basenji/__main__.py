"""CLI entry point for BASENJI."""

from __future__ import annotations

import argparse
import json

from .pipeline import run_smoke


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="BASENJI smoke pipeline")
    parser.add_argument("--config", default="configs/default.toml", help="Path to TOML config")
    parser.add_argument("--backend", default="auto", choices=["auto", "mlx", "cuda", "cpu"])
    parser.add_argument("--sample", default=None, help="Path to a single EV-UAV npz sample")
    parser.add_argument("--dataset-root", default=None, help="Root path containing train/val/test splits")
    parser.add_argument("--split", default="train", choices=["train", "val", "test"])
    parser.add_argument("--index", type=int, default=0, help="Dataset sample index")
    parser.add_argument("--smoke", action="store_true", help="Run the smoke pipeline")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    result = run_smoke(
        config_path=args.config,
        backend=args.backend,
        sample_path=args.sample,
        dataset_root=args.dataset_root,
        split=args.split,
        index=args.index,
    )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
