"""Export a trained .pt to TensorRT.

    python convert_trt.py                       # newest .pt under runs/
    python convert_trt.py --model runs/.../best.pt --imgsz 640
    python convert_trt.py --benchmark

TensorRT engines only load with the same TensorRT version and GPU that built
them, so the .engine files committed to a repo are usually useless on another
machine. Build your own here.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from dfa import paths
from dfa.detector import Detector, tensorrt_available
from dfa.exporter import build_payload
from dfa.worker import run_export


def newest_pt() -> Path | None:
    candidates = [p for p in paths.find_weights() if p.suffix.lower() == ".pt"]
    return candidates[0] if candidates else None


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Convert a model to TensorRT")
    parser.add_argument("--model", default=None, help="source .pt (default: newest)")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--no-half", action="store_true", help="disable FP16")
    parser.add_argument("--workspace", type=float, default=4.0, help="GB of build workspace")
    parser.add_argument("--benchmark", action="store_true", help="benchmark after export")
    return parser.parse_args(argv)


def main(argv: list[str]) -> int:
    args = parse_args(argv)
    if not tensorrt_available():
        print("TensorRT is not installed. Run:  pip install tensorrt")
        return 1

    source = Path(args.model) if args.model else newest_pt()
    if source is None or not source.exists():
        print("No .pt model found. Train one first (python train.py).")
        return 1

    print(f"Exporting {source} -> TensorRT (imgsz {args.imgsz}, FP16 {'off' if args.no_half else 'on'})")
    print("This takes a minute or two and pins the GPU.\n")

    payload = build_payload(
        source,
        fmt="engine",
        imgsz=args.imgsz,
        half=not args.no_half,
        device=args.device,
        workspace=args.workspace,
    )
    code = run_export(payload)
    engine_path = source.with_suffix(".engine")

    if code == 0 and engine_path.exists():
        print(f"\nengine: {engine_path}")
        if args.benchmark:
            try:
                detector = Detector(engine_path, backend="engine", imgsz=args.imgsz)
                median = detector.benchmark(30)
                print(f"median inference: {median:.2f} ms  (~{1000 / max(median, 0.001):.0f} FPS)")
            except Exception as exc:  # noqa: BLE001
                print(f"benchmark failed: {exc}")
    return code


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
