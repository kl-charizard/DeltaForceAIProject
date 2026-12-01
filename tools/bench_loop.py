"""End-to-end aim-loop benchmark: the honest FPS number.

Isolated stage timings mislead once capture runs on its own thread, because the
stages overlap. This runs the real AimEngine in dry-run mode and reports what
the loop actually sustains.
"""

from __future__ import annotations

import argparse
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dfa.settings import AppSettings


def run_once(backend: str, imgsz: int, seconds: float, cap: int = 0) -> dict:
    from dfa.loop import AimEngine

    settings = AppSettings.load()
    settings.capture.backend = backend
    if cap:
        settings.capture.target_fps = cap
    if backend.startswith("dxcam-ondemand"):
        settings.capture.backend = "dxcam"
        settings.capture.continuous = False
    settings.model.backend = "auto"
    settings.model.imgsz = imgsz
    settings.model.half = True
    settings.ui.preview_fps = 20
    settings.aim.trigger_mode = "hold"
    settings.aim.trigger_key = "shift"

    samples: list[float] = []  # inference ms per frame
    previews = {"n": 0}

    def on_stats(stats) -> None:
        if stats.infer_ms:
            samples.append(stats.infer_ms)
        if stats.error:
            print(f"    error: {stats.error}")

    def on_preview(_frame) -> None:
        previews["n"] += 1

    engine = AimEngine(settings, on_stats=on_stats, on_preview=on_preview, dry_run=True)
    engine.start()

    # The first run in a process pays the torch/ultralytics import and the model
    # load, which can be tens of seconds. Wait for real frames before timing,
    # otherwise the first backend is measured during warm-up and reports 0.
    deadline = time.perf_counter() + 90.0
    while time.perf_counter() < deadline:
        if engine.finished or engine.stats.error:
            break
        if engine.stats.frames > 20:
            break
        time.sleep(0.1)

    samples.clear()
    previews["n"] = 0
    # Count real frames over the window: the loop's own 0.5 s windows are
    # quantised and noisy at these rates.
    frames_before = engine.stats.frames
    started = time.perf_counter()
    time.sleep(seconds)
    elapsed = time.perf_counter() - started
    stats = engine.stats
    measured = stats.frames - frames_before
    engine.stop()

    if not measured:
        return {"fps": 0.0, "infer": 0.0, "capture": 0.0, "backend": stats.backend, "error": stats.error}
    return {
        "fps": measured / elapsed,
        "peak": max(samples) if samples else 0.0,
        "infer": statistics.median(samples) if samples else 0.0,
        "infer_last": stats.infer_ms,
        "capture": stats.capture_ms,
        "backend": stats.backend,
        "previews": previews["n"] / elapsed,
        "error": stats.error,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seconds", type=float, default=6.0)
    parser.add_argument("--imgsz", type=int, default=0, help="0 = leave settings alone")
    parser.add_argument("--backends", default="dxcam,mss")
    parser.add_argument("--cap", type=int, default=0, help="dxcam target_fps cap (0 = uncapped)")
    args = parser.parse_args()

    imgsz = args.imgsz or AppSettings.load().model.imgsz
    print(f"imgsz={imgsz}  (dry run, no mouse movement)\n")
    results = {}
    for backend in [b.strip() for b in args.backends.split(",") if b.strip()]:
        print(f"  measuring {backend} ...")
        out = run_once(backend, imgsz, args.seconds, args.cap)
        results[backend] = out
        if out.get("error"):
            print(f"    FAILED: {out['error']}")
            continue
        print(
            f"    {out['backend']:<6} fps median {out['fps']:6.1f}  peak {out.get('peak', 0):6.1f}  "
            f"infer {out['infer']:5.2f} ms  capture {out['capture']:5.2f} ms  "
            f"preview {out.get('previews', 0):4.1f}/s"
        )

    if len(results) >= 2:
        vals = [r["fps"] for r in results.values() if r["fps"]]
        if len(vals) >= 2:
            lo, hi = min(vals), max(vals)
            print(f"\n  speedup: {hi / lo:.2f}x")
    return 0


if __name__ == "__main__":
    sys.exit(main())
