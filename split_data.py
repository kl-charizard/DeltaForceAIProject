"""Build the YOLO train/val split from labelled frames.

    python split_data.py
    python split_data.py --source battle_images --out my_yolo_dataset --ratio 0.85

Unlike the old version this is reproducible (seeded), rebuilds train/val from
scratch so deleted frames do not linger, and can keep unlabelled frames as
background negatives.
"""

from __future__ import annotations

import argparse
import sys

from dfa import paths
from dfa.dataset import build_dataset
from dfa.settings import AppSettings


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Split labelled frames into train/val")
    parser.add_argument("--source", default=str(paths.FRAMES_DIR), help="folder with images + .txt labels")
    parser.add_argument("--out", default=str(paths.DATASET_DIR), help="dataset output folder")
    parser.add_argument("--ratio", type=float, default=None, help="train ratio, e.g. 0.9")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--no-backgrounds", action="store_true", help="drop images with no boxes")
    return parser.parse_args(argv)


def main(argv: list[str]) -> int:
    args = parse_args(argv)
    settings = AppSettings.load()
    ratio = args.ratio if args.ratio is not None else settings.dataset.split_ratio
    seed = args.seed if args.seed is not None else settings.dataset.seed
    include_backgrounds = not args.no_backgrounds

    report = build_dataset(
        paths.resolve(args.source),
        paths.resolve(args.out),
        settings.classes,
        split_ratio=ratio,
        seed=seed,
        include_backgrounds=include_backgrounds,
    )
    print(report.summary())
    return 0 if report.yaml_path is not None else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
