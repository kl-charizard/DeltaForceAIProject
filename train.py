"""Train a model from the command line.

Same code path as the GUI's Train tab, so settings stay consistent:

    python train.py
    python train.py --data my_yolo_dataset/data.yaml --epochs 150 --batch 24
    python train.py --batch -1          # let ultralytics pick the batch size
"""

from __future__ import annotations

import argparse
import multiprocessing
import sys
from pathlib import Path

from dfa import paths
from dfa.settings import AppSettings
from dfa.trainer import build_payload, summarize_run
from dfa.worker import run_train


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the Delta Force detector")
    parser.add_argument("--data", default=str(paths.DATASET_DIR / "data.yaml"))
    parser.add_argument("--model", default=None, help="base weights (default from config)")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--patience", type=int, default=None)
    parser.add_argument("--imgsz", type=int, default=None)
    parser.add_argument("--batch", type=int, default=None, help="-1 for auto")
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--device", default=None, help="'0' for the first GPU, 'cpu' for CPU")
    parser.add_argument("--name", default=None, help="run folder name")
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str]) -> int:
    args = parse_args(argv)
    settings = AppSettings.load()

    if args.model:
        settings.train.base_model = args.model
    if args.epochs is not None:
        settings.train.epochs = args.epochs
    if args.patience is not None:
        settings.train.patience = args.patience
    if args.imgsz is not None:
        settings.train.imgsz = args.imgsz
    if args.batch is not None:
        settings.train.batch = args.batch
    if args.workers is not None:
        settings.train.workers = args.workers
    if args.device is not None:
        settings.train.device = args.device
    if args.name:
        settings.train.run_name = args.name

    data_yaml = Path(args.data)
    if not data_yaml.exists():
        print(f"data.yaml not found: {data_yaml}")
        print("Build a dataset first (python split_data.py) or pass --data.")
        return 2

    payload = build_payload(settings.train, data_yaml, settings.train.run_name, resume=args.resume)
    print(f"base   : {payload['base_model']}")
    print(f"data   : {data_yaml}")
    print(f"epochs : {settings.train.epochs}  batch: {settings.train.batch}  imgsz: {settings.train.imgsz}")
    print("training...\n")

    code = run_train(payload)
    run_dir = Path(payload["kwargs"]["project"]) / payload["kwargs"]["name"]
    info = summarize_run(run_dir)
    print(f"\nbest weights : {info['best'] or '(not found)'}")
    print(f"epochs run   : {info['epochs']}")
    print(f"mAP50        : {info['map50']:.4f}")
    return code


if __name__ == "__main__":
    multiprocessing.freeze_support()
    sys.exit(main(sys.argv[1:]))
