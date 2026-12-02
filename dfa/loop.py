"""The live aim loop, running on a worker thread so the GUI stays responsive."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from .aim import PIDController, ResidualMouse, TargetChoice, TargetSelector
from .capture import ScreenCapture
from .detector import Detection, Detector
from .input import Mouse, Trigger, key_pressed
from .settings import AppSettings
from .tracking import AimTracker


def _resolve_head_class(
    model_names: dict[int, str], configured: list[str] | None = None
) -> tuple[set[str], int | None]:
    """Work out which class is the head from the model's own names.

    This used to be the hardcoded string "head". That silently disabled
    head preference for any model whose class was named anything else - a
    Chinese label, "Head", "head_hitbox" - and since the aim then never found
    a head it quietly aimed at the body instead, with nothing to show why.
    """
    names = {str(name).lower() for name in (model_names or {}).values()}
    heads = {name for name in names if "head" in name}
    if not heads:
        heads = {str(name).lower() for name in (configured or []) if "head" in str(name).lower()}
    if heads:
        return heads, None
    # Last resort: a two-class body/head model with unhelpful names. Index 1 is
    # the convention this project trains with, and it only matters if no name
    # matched at all.
    if len(names) == 2:
        return set(), 1
    return set(), None


@dataclass
class LoopStats:
    fps: float = 0.0
    infer_ms: float = 0.0
    capture_ms: float = 0.0
    frames: int = 0
    detections: int = 0
    lock: str = "NONE"
    trigger: bool = False
    coasting: bool = False
    backend: str = ""
    error: str = ""


@dataclass
class PreviewFrame:
    image: np.ndarray
    detections: list[Detection] = field(default_factory=list)
    choice: TargetChoice | None = None
    center: tuple[int, int] = (0, 0)
    fov: int = 0
    stats: LoopStats = field(default_factory=LoopStats)


class AimEngine:
    """Capture -> detect -> select -> move, on a background thread."""

    def __init__(
        self,
        settings: AppSettings,
        on_stats: Callable[[LoopStats], None] | None = None,
        on_preview: Callable[[PreviewFrame], None] | None = None,
        dry_run: bool = False,
    ) -> None:
        self.settings = settings
        self.on_stats = on_stats
        self.on_preview = on_preview
        self.dry_run = dry_run

        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._paused = threading.Event()
        # Set only when the loop body has actually returned. `running` is false
        # during thread startup and teardown too, which made the UI think the
        # loop had died while it was still importing torch.
        self._finished = threading.Event()
        self._lock = threading.Lock()
        self._stats = LoopStats()
        self._capture: ScreenCapture | None = None
        self._detector: Detector | None = None

    # ------------------------------------------------------------------ control
    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    @property
    def paused(self) -> bool:
        return self._paused.is_set()

    @property
    def finished(self) -> bool:
        return self._finished.is_set()

    @property
    def stats(self) -> LoopStats:
        with self._lock:
            return self._stats

    def start(self) -> None:
        if self.running:
            return
        self._stop.clear()
        self._paused.clear()
        self._finished.clear()
        self._thread = threading.Thread(target=self._run, name="aim-loop", daemon=True)
        self._thread.start()

    def stop(self, timeout: float = 3.0) -> None:
        self._stop.set()
        thread = self._thread
        if thread is not None:
            thread.join(timeout=timeout)
        self._thread = None
        if self._capture is not None:
            self._capture.close()
            self._capture = None

    def pause(self) -> None:
        self._paused.set()

    def resume(self) -> None:
        self._paused.clear()

    def toggle_pause(self) -> bool:
        if self.paused:
            self.resume()
        else:
            self.pause()
        return self.paused

    def wait(self, timeout: float | None = None) -> None:
        if self._thread is not None:
            self._thread.join(timeout=timeout)

    # --------------------------------------------------------------------- loop
    def _publish(self, stats: LoopStats) -> None:
        with self._lock:
            self._stats = stats
        if self.on_stats is not None:
            try:
                self.on_stats(stats)
            except Exception:
                pass

    def _run(self) -> None:
        cfg = self.settings
        stats = LoopStats()
        try:
            self._capture = ScreenCapture(cfg.capture)
            center = self._capture.center
            stats.backend = self._capture.backend
            self._detector = Detector(
                model_path=cfg.model.model_path or None,
                backend=cfg.model.backend,
                imgsz=cfg.model.imgsz,
                half=cfg.model.half,
                conf=cfg.aim.conf_threshold,
            )
            mouse = Mouse(compensate_acceleration=cfg.aim.invert_pointer_accel)
            trigger = Trigger(cfg.aim.trigger_key, cfg.aim.trigger_mode)
            selector = TargetSelector(cfg.aim)
            tracker = AimTracker(cfg.aim) if cfg.aim.smoothing else None
            pid = PIDController(cfg.aim.pid_kp, cfg.aim.pid_ki, cfg.aim.pid_kd, cfg.aim.max_step)
            residual = ResidualMouse()
            head_names, head_index = _resolve_head_class(self._detector.class_names(), cfg.classes)
        except Exception as exc:  # noqa: BLE001 - surface setup failures to the UI
            stats.error = f"{type(exc).__name__}: {exc}"
            self._publish(stats)
            self._finished.set()
            return

        preview_interval = 1.0 / max(1, cfg.ui.preview_fps)
        last_preview = 0.0
        last_fps_time = time.perf_counter()
        fps_frames = 0
        stats.error = ""

        try:
            while not self._stop.is_set():
                loop_start = time.perf_counter()

                if key_pressed(cfg.aim.panic_key):
                    stats.lock = "PANIC-STOP"
                    self._publish(stats)
                    self._stop.set()
                    break

                if self._paused.is_set():
                    time.sleep(0.05)
                    continue

                capture_start = time.perf_counter()
                frame = self._capture.grab()
                capture_ms = (time.perf_counter() - capture_start) * 1000.0

                infer_start = time.perf_counter()
                detections = self._detector.detect(frame)
                infer_ms = (time.perf_counter() - infer_start) * 1000.0

                choice = selector.select(
                    detections,
                    center_x=center,
                    center_y=center,
                    head_names=head_names,
                    head_index=head_index,
                )

                trigger_active = trigger.active() and cfg.aim.enabled

                # Steer at the tracked trajectory rather than the raw box: the
                # detector jitters a couple of pixels per frame and drops out
                # for single frames, and aiming at the newest box passes both
                # straight through to the cursor.
                aim_x: float | None = choice.x
                aim_y: float | None = choice.y
                coasting = False
                if tracker is not None:
                    frame_now = time.perf_counter()
                    if choice.x is not None and choice.y is not None:
                        detection = choice.detection
                        aim_key = (detection.name, detection.cls) if detection else None
                        sample = tracker.update(choice.x, choice.y, frame_now, aim_key)
                        aim_x, aim_y = tracker.aim_point(sample)
                    elif choice.kind == "WAITING":
                        # The lock is warm but this frame found nothing. Keep
                        # following the prediction briefly instead of stopping
                        # dead, so a one-frame flicker does not stutter the aim.
                        sample = tracker.coast(frame_now)
                        if sample is None:
                            aim_x = aim_y = None
                        else:
                            aim_x, aim_y = tracker.aim_point(sample)
                            coasting = True
                    else:
                        tracker.reset()
                        aim_x = aim_y = None

                moved = False
                if trigger_active and aim_x is not None and aim_y is not None:
                    error_x = aim_x - center
                    error_y = aim_y - center
                    if abs(error_x) <= cfg.aim.deadzone and abs(error_y) <= cfg.aim.deadzone:
                        pid.reset()
                        residual.reset()
                    else:
                        delta_x, delta_y = pid.compute(aim_x, aim_y, center, center)
                        delta_x *= cfg.aim.mouse_scale
                        delta_y *= cfg.aim.mouse_scale
                        step_x, step_y = residual.take(delta_x, delta_y)
                        if not self.dry_run:
                            mouse.move_relative(step_x, step_y)
                        moved = bool(step_x or step_y)
                elif not trigger_active:
                    pid.reset()
                    residual.reset()
                    selector.reset()
                    if tracker is not None:
                        tracker.reset()

                fps_frames += 1
                now = time.perf_counter()
                if now - last_fps_time >= 0.5:
                    stats.fps = fps_frames / (now - last_fps_time)
                    fps_frames = 0
                    last_fps_time = now

                stats.infer_ms = infer_ms
                stats.capture_ms = capture_ms
                stats.frames += 1
                stats.detections = len(detections)
                if not trigger_active:
                    stats.lock = "IDLE"
                elif coasting:
                    stats.lock = "COAST"
                else:
                    stats.lock = choice.kind
                stats.trigger = trigger_active
                stats.coasting = coasting

                if self.on_preview is not None and (now - last_preview) >= preview_interval:
                    last_preview = now
                    self.on_preview(
                        PreviewFrame(
                            image=frame,
                            detections=detections,
                            choice=choice,
                            center=(center, center),
                            fov=cfg.aim.aim_fov,
                            stats=stats,
                        )
                    )

                self._publish(stats)

                # Never busy-spin: leave a little headroom for the GUI thread.
                elapsed = time.perf_counter() - loop_start
                if elapsed < 0.0005:
                    time.sleep(0.0005)
        except Exception as exc:  # noqa: BLE001
            stats.error = f"{type(exc).__name__}: {exc}"
            self._publish(stats)
        finally:
            if self._capture is not None:
                self._capture.close()
                self._capture = None
            self._finished.set()
