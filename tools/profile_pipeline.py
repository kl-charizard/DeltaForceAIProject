"""Stage-by-stage profile of the aim pipeline.

Answers "why is the loop at 40-80 FPS when the GPU is idle?" by timing each
stage separately instead of only reporting the end-to-end rate.
"""

from __future__ import annotations

import argparse
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np


def timed(label: str, fn, runs: int = 60) -> float:
    for _ in range(5):
        fn()
    samples = []
    for _ in range(runs):
        start = time.perf_counter()
        fn()
        samples.append((time.perf_counter() - start) * 1000.0)
    samples.sort()
    median = statistics.median(samples)
    p95 = samples[int(len(samples) * 0.95) - 1]
    print(f"  {label:<34} median {median:6.2f} ms   p95 {p95:6.2f} ms   ({1000 / median:5.1f} Hz)")
    return median


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--runs", type=int, default=60)
    args = parser.parse_args()

    from dfa import paths
    from dfa.capture import ScreenCapture
    from dfa.detector import Detector
    from dfa.settings import CaptureSettings

    print("== capture ==")
    cap = ScreenCapture(CaptureSettings(grab_size=640))
    region = cap.region
    print(f"  region {region.width}x{region.height} at ({region.left},{region.top})")
    t_capture = timed("mss grab + BGR copy", cap.grab, args.runs)

    import mss

    sct = mss.MSS()
    t_raw = timed("mss grab only (no numpy)", lambda: sct.grab(region.as_dict()), args.runs)

    frame = cap.grab()
    print(f"  frame {frame.shape} {frame.dtype}")

    print("\n== model ==")
    model_path = args.model or None
    detector = Detector(model_path=model_path, backend="auto", imgsz=args.imgsz, half=True)
    print(f"  {detector.describe()}")
    t_detect = timed("Detector.detect (full)", lambda: detector.detect(frame), args.runs)

    print("\n== ultralytics internals ==")
    model = detector._model
    kwargs = detector._predict_kwargs()
    t_predict = timed("model.predict (call only)", lambda: model.predict(frame, **kwargs), args.runs)

    results = model.predict(frame, **kwargs)
    boxes = results[0].boxes
    if boxes is not None and len(boxes):
        t_boxes = timed("boxes.xyxy.cpu().numpy()", lambda: boxes.xyxy.cpu().numpy(), args.runs)
        t_data = timed("boxes.data.cpu().numpy() (1 sync)", lambda: boxes.data.cpu().numpy(), args.runs)
        t_cpu3 = timed(
            "3x .cpu() (current code)",
            lambda: (boxes.xyxy.cpu().numpy(), boxes.conf.cpu().numpy(), boxes.cls.cpu().numpy()),
            args.runs,
        )
        print(f"  boxes={len(boxes)}")
    else:
        t_boxes = t_data = t_cpu3 = 0.0
        print("  no boxes in this frame")

    # CPU-side preprocessing that ultralytics does on every call
    from ultralytics.data.augment import LetterBox

    lb = LetterBox((args.imgsz, args.imgsz), auto=False)
    t_letterbox = timed("LetterBox preprocess (CPU)", lambda: lb(image=frame), args.runs)

    print("\n== summary ==")
    serial = t_capture + t_detect
    print(f"  capture              {t_capture:6.2f} ms")
    print(f"  detect               {t_detect:6.2f} ms")
    print(f"  serial total         {serial:6.2f} ms  -> {1000 / serial:5.1f} FPS ceiling")
    print(f"  overlapping capture  {max(t_capture, t_detect):6.2f} ms  -> {1000 / max(t_capture, t_detect):5.1f} FPS ceiling")
    if t_cpu3 and t_data:
        print(f"  per-frame sync waste {t_cpu3 - t_data:6.2f} ms")
    cap.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
