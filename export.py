"""Export a trained .pt to ONNX.

    python export.py
    python export.py --model runs/.../best.pt --imgsz 640

ONNX is portable and runs on GPU through onnxruntime, so it survives moving to
another machine (unlike a TensorRT engine).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from dfa import paths
from dfa.exporter import build_payload
from dfa.worker import run_export


def newest_pt() -> Path | None:
    candidates = [p for p in paths.find_weights() if p.suffix.lower() == ".pt"]
    return candidates[0] if candidates else None


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export a model to ONNX")
    parser.add_argument("--model", default=None, help="source .pt (default: newest)")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--no-simplify", action="store_true")
    parser.add_argument("--dynamic", action="store_true", help="dynamic batch/spatial axes")
    return parser.parse_args(argv)


def main(argv: list[str]) -> int:
    args = parse_args(argv)
    source = Path(args.model) if args.model else newest_pt()
    if source is None or not source.exists():
        print("No .pt model found. Train one first (python train.py).")
        return 1

    print(f"Exporting {source} -> ONNX (imgsz {args.imgsz})")
    payload = build_payload(
        source,
        fmt="onnx",
        imgsz=args.imgsz,
        half=False,
        dynamic=args.dynamic,
        simplify=not args.no_simplify,
    )
    code = run_export(payload)
    if code == 0:
        print(f"onnx: {source.with_suffix('.onnx')}")
    return code


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
