"""Aim assist, command line.

The original script hardcoded a 2560x1440 desktop and a TensorRT engine, so on a
1920x1080 screen the capture box sat off-centre and startup crashed with
``ModuleNotFoundError: tensorrt``. Both are handled now: the region is derived
from the live monitor, and the backend falls back automatically.

    python main.py                    # use config.json
    python main.py --dry-run          # detect + preview, never move the mouse
    python main.py --preview          # OpenCV window with boxes
    python main.py --model x.pt --fov 240
"""

from __future__ import annotations

import argparse
import sys
import time

from dfa.capture import CAPTURE_BACKENDS, enable_dpi_awareness
from dfa.input import PANIC_CHOICES, TRIGGER_CHOICES, TRIGGER_MODES
from dfa.loop import AimEngine, LoopStats, PreviewFrame
from dfa.settings import AppSettings


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Delta Force AI - aim assist")
    parser.add_argument("--model", help="path to .pt/.onnx/.engine")
    parser.add_argument("--backend", choices=["auto", "engine", "onnx", "pt"], default=None)
    parser.add_argument("--key", choices=TRIGGER_CHOICES, default=None, help="aim trigger key")
    parser.add_argument(
        "--mode",
        choices=list(TRIGGER_MODES),
        default=None,
        help="hold | toggle | latch (latch = one press engages and holds the body)",
    )
    parser.add_argument("--capture", choices=list(CAPTURE_BACKENDS), default=None, help="capture backend")
    parser.add_argument("--panic", choices=PANIC_CHOICES, default=None, help="stop key")
    parser.add_argument("--fov", type=int, default=None, help="aim field of view radius in px")
    parser.add_argument("--conf", type=float, default=None)
    parser.add_argument("--kp", type=float, default=None)
    parser.add_argument("--ki", type=float, default=None)
    parser.add_argument("--kd", type=float, default=None)
    parser.add_argument("--imgsz", type=int, default=None)
    parser.add_argument("--monitor", type=int, default=None, help="monitor index (1 = primary)")
    parser.add_argument("--size", type=int, default=None, help="capture box size in px")
    parser.add_argument("--no-head", action="store_true", help="aim at the body instead of the head")
    parser.add_argument("--dry-run", action="store_true", help="do not move the mouse")
    parser.add_argument("--preview", action="store_true", help="show an OpenCV preview window")
    parser.add_argument("--duration", type=float, default=0.0, help="stop after N seconds (0 = forever)")
    return parser.parse_args(argv)


def apply_overrides(settings: AppSettings, args: argparse.Namespace) -> None:
    if args.model:
        settings.model.model_path = args.model
    if args.backend:
        settings.model.backend = args.backend
    if args.imgsz:
        settings.model.imgsz = args.imgsz
    if args.key:
        settings.aim.trigger_key = args.key
    if args.mode:
        settings.aim.trigger_mode = args.mode
    if args.panic:
        settings.aim.panic_key = args.panic
    if args.fov:
        settings.aim.aim_fov = args.fov
    if args.conf is not None:
        settings.aim.conf_threshold = args.conf
    if args.kp is not None:
        settings.aim.pid_kp = args.kp
    if args.ki is not None:
        settings.aim.pid_ki = args.ki
    if args.kd is not None:
        settings.aim.pid_kd = args.kd
    if args.monitor is not None:
        settings.capture.monitor_index = args.monitor
    if args.size:
        settings.capture.grab_size = args.size
    if args.capture:
        settings.capture.backend = args.capture
    if args.no_head:
        settings.aim.aim_head = False


def main(argv: list[str]) -> int:
    enable_dpi_awareness()
    args = parse_args(argv)
    settings = AppSettings.load()
    apply_overrides(settings, args)

    preview_window = "Delta Force AI - preview"
    show = args.preview
    if show:
        import cv2

        cv2.namedWindow(preview_window, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(preview_window, 480, 480)

    def on_preview(frame: PreviewFrame) -> None:
        if not show:
            return
        import cv2

        image = frame.image.copy()
        cx, cy = frame.center
        cv2.circle(image, (cx, cy), frame.fov, (90, 90, 90), 1)
        for detection in frame.detections:
            colour = (0, 0, 255) if detection.name.lower() == "head" else (0, 255, 255)
            cv2.rectangle(image, (detection.x1, detection.y1), (detection.x2, detection.y2), colour, 1)
        if frame.choice and frame.choice.x is not None:
            cv2.circle(image, (frame.choice.x, frame.choice.y), 4, (255, 0, 255), -1)
        cv2.putText(
            image,
            f"{frame.stats.lock} {frame.stats.fps:.0f}fps {frame.stats.infer_ms:.1f}ms",
            (8, 18),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (240, 240, 240),
            1,
            cv2.LINE_AA,
        )
        cv2.imshow(preview_window, image)
        cv2.waitKey(1)

    last = LoopStats()

    def on_stats(stats: LoopStats) -> None:
        nonlocal last
        last = stats

    engine = AimEngine(settings, on_stats=on_stats, on_preview=on_preview, dry_run=args.dry_run)
    engine.start()

    print(f"model   : {settings.model.model_path or '(auto-detected)'}")
    print(f"trigger : {settings.aim.trigger_key} ({settings.aim.trigger_mode}), panic: {settings.aim.panic_key}")
    print(f"dry run : {args.dry_run}")
    print("Press Ctrl+C to stop.\n")

    started = time.perf_counter()
    try:
        while engine.running:
            time.sleep(0.5)
            if last.error:
                print(f"error: {last.error}")
                break
            print(
                f"\rfps {last.fps:5.1f} | infer {last.infer_ms:5.1f} ms | "
                f"grab {last.capture_ms:4.1f} ms ({last.backend}) | "
                f"targets {last.detections:2d} | lock {last.lock:<8}",
                end="",
                flush=True,
            )
            if show:
                import cv2

                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
            if args.duration and (time.perf_counter() - started) >= args.duration:
                break
    except KeyboardInterrupt:
        pass
    finally:
        engine.stop()
        if show:
            import cv2

            cv2.destroyAllWindows()
        print("\nstopped")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
