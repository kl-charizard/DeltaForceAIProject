"""Screen capture, with a fast path and a portable fallback.

Replaces the hardcoded 2560x1440 assumption in the original main.py: the grab
region is derived from the live monitor geometry, so a different resolution or
a DPI-scaled desktop no longer shifts the crosshair off the real screen centre.

Two backends, because capture is what limits the aim loop:

* ``dxcam`` (DXGI Desktop Duplication) - ~0.8 ms for a 640x640 region on the
  machine this was measured on. It keeps its own capture thread and hands back
  the most recent frame, so grabbing never blocks the aim loop.
* ``mss`` (GDI BitBlt) - ~14.8 ms for the same region, which on its own capped
  the loop at ~50 FPS while the GPU sat idle. Still the fallback, because DXGI
  duplication is unavailable in exclusive fullscreen, over some remote sessions,
  and on a few older drivers. Here it runs on its own thread so the grab still
  overlaps with inference instead of serialising behind it.
"""

from __future__ import annotations

import ctypes
import threading
import time
from dataclasses import dataclass

import numpy as np

from .settings import CaptureSettings

try:  # cv2 is a hard dependency of the training/export path anyway
    import cv2
except Exception:  # pragma: no cover - only if a minimal install is used
    cv2 = None

CAPTURE_BACKENDS = ("auto", "dxcam", "mss")


def enable_dpi_awareness() -> str:
    """Make process coordinates physical pixels, matching what the grabbers see."""
    try:
        # -4 == PER_MONITOR_AWARE_V2, the only mode that is correct on
        # multi-monitor setups with mixed scaling.
        if ctypes.windll.user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4)):
            return "per-monitor-v2"
    except (AttributeError, OSError):
        pass
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
        return "per-monitor"
    except (AttributeError, OSError):
        pass
    try:
        ctypes.windll.user32.SetProcessDPIAware()
        return "system"
    except (AttributeError, OSError):
        return "none"


@dataclass(frozen=True)
class MonitorInfo:
    index: int
    left: int
    top: int
    width: int
    height: int
    primary: bool

    @property
    def label(self) -> str:
        tag = " (primary)" if self.primary else ""
        return f"Monitor {self.index}: {self.width}x{self.height} at {self.left},{self.top}{tag}"


@dataclass(frozen=True)
class GrabRegion:
    left: int
    top: int
    width: int
    height: int

    def as_dict(self) -> dict[str, int]:
        return {"left": self.left, "top": self.top, "width": self.width, "height": self.height}


def _bgra_to_bgr(frame: np.ndarray) -> np.ndarray:
    """Drop the alpha channel of an (H, W, 4) BGRA frame."""
    if cv2 is not None:
        return cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
    # Slicing to (H, W, 3) leaves a strided view; ultralytics wants contiguous.
    return np.ascontiguousarray(frame[:, :, :3])


class _DxcamCapture:
    """DXGI Desktop Duplication via dxcam. Owns its capture thread."""

    name = "dxcam"

    def __init__(
        self,
        region: GrabRegion,
        monitor: MonitorInfo,
        target_fps: int = 0,
        continuous: bool = True,
    ) -> None:
        import dxcam

        self._camera = dxcam.create(output_idx=max(0, monitor.index - 1), output_color="BGR")
        if self._camera is None:
            raise RuntimeError("dxcam could not open this display output")
        # dxcam regions are relative to the output, not the virtual desktop.
        left = region.left - monitor.left
        top = region.top - monitor.top
        self._bounds = (left, top, left + region.width, top + region.height)
        self._continuous = bool(continuous)
        self._last: np.ndarray | None = None
        if self._continuous:
            # Duplication runs on dxcam's own thread; grab() just reads the
            # newest frame, so capture never sits in the aim loop's path.
            self._camera.start(region=self._bounds, target_fps=int(target_fps) or 0, video_mode=True)
        self._last = self._await_first_frame()

    def _await_first_frame(self, timeout: float = 2.0) -> np.ndarray:
        deadline = time.perf_counter() + timeout
        while time.perf_counter() < deadline:
            frame = self._latest()
            if frame is not None:
                return frame
            time.sleep(0.005)
        raise RuntimeError("dxcam produced no frames within 2 s")

    def _latest(self) -> np.ndarray | None:
        if self._continuous:
            return self._camera.get_latest_frame()
        return self._camera.grab(region=self._bounds)

    def grab(self) -> np.ndarray | None:
        frame = self._latest()
        if frame is not None:
            self._last = frame
        return self._last

    def close(self) -> None:
        for call in (self._camera.stop, self._camera.release):
            try:
                call()
            except Exception:
                pass


class _MssCapture:
    """GDI capture on a background thread, so the grab overlaps with inference."""

    name = "mss"

    def __init__(self, region: GrabRegion) -> None:
        import mss

        self._region = region.as_dict()
        self._height = region.height
        self._width = region.width
        self._frame: np.ndarray | None = None
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._ready = threading.Event()
        self._thread = threading.Thread(target=self._run, name="mss-grab", daemon=True)
        # Probe once on this thread: a broken desktop must fail here, not in the
        # worker, or the loop would spin on a permanently empty frame slot.
        with mss.MSS() as probe:
            probe.grab(self._region)
        self._thread.start()
        if not self._ready.wait(2.0):
            raise RuntimeError("screen capture produced no frames within 2 s")

    def _run(self) -> None:
        import mss

        try:
            # mss instances are not thread-safe; this thread owns its own.
            with mss.MSS() as sct:
                while not self._stop.is_set():
                    shot = sct.grab(self._region)
                    raw = np.frombuffer(shot.bgra, dtype=np.uint8).reshape(shot.height, shot.width, 4)
                    frame = _bgra_to_bgr(raw)
                    with self._lock:
                        self._frame = frame
                    self._ready.set()
        except Exception:
            self._ready.set()

    def grab(self) -> np.ndarray | None:
        with self._lock:
            return self._frame

    def close(self) -> None:
        self._stop.set()
        self._thread.join(timeout=2.0)


class ScreenCapture:
    """Grabs a square region centred on a monitor, with backend negotiation."""

    def __init__(self, settings: CaptureSettings | None = None, backend: str = "") -> None:
        import mss

        enable_dpi_awareness()
        self._settings = settings or CaptureSettings()
        # Enumeration only; each grab backend owns whatever it needs.
        self._sct = mss.MSS()
        self._region = self._compute_region()
        self.fallbacks: list[str] = []
        self._impl: _DxcamCapture | _MssCapture | None = None
        self._start(backend or getattr(self._settings, "backend", "auto"))

    # ------------------------------------------------------------------ setup
    def _start(self, backend: str) -> None:
        wanted = backend if backend in CAPTURE_BACKENDS else "auto"
        order = ["dxcam", "mss"] if wanted == "auto" else [wanted]
        errors: list[str] = []
        for name in order:
            try:
                if name == "dxcam":
                    self._impl = _DxcamCapture(
                        self._region,
                        self.monitor(),
                        getattr(self._settings, "target_fps", 0),
                        getattr(self._settings, "continuous", True),
                    )
                else:
                    self._impl = _MssCapture(self._region)
                self.fallbacks = errors
                return
            except Exception as exc:  # noqa: BLE001 - any failure falls back
                errors.append(f"{name}: {type(exc).__name__}: {exc}")
        raise RuntimeError("No usable screen-capture backend.\n" + "\n".join(errors))

    @property
    def backend(self) -> str:
        return self._impl.name if self._impl is not None else "none"

    def list_monitors(self) -> list[MonitorInfo]:
        monitors = []
        for index, raw in enumerate(self._sct.monitors):
            if index == 0:
                continue  # index 0 is the union of all displays
            monitors.append(
                MonitorInfo(
                    index=index,
                    left=int(raw["left"]),
                    top=int(raw["top"]),
                    width=int(raw["width"]),
                    height=int(raw["height"]),
                    primary=bool(raw.get("is_primary", False)),
                )
            )
        return monitors

    def monitor(self) -> MonitorInfo:
        monitors = self.list_monitors()
        if not monitors:
            raise RuntimeError("No monitors reported.")
        wanted = self._settings.monitor_index
        for monitor in monitors:
            if monitor.index == wanted:
                return monitor
        return next((m for m in monitors if m.primary), monitors[0])

    def _compute_region(self) -> GrabRegion:
        monitor = self.monitor()
        size = max(64, min(int(self._settings.grab_size), min(monitor.width, monitor.height)))
        if self._settings.offset_x is None or self._settings.offset_y is None:
            left = monitor.left + (monitor.width - size) // 2
            top = monitor.top + (monitor.height - size) // 2
        else:
            left = monitor.left + int(self._settings.offset_x)
            top = monitor.top + int(self._settings.offset_y)
        left = max(monitor.left, min(left, monitor.left + monitor.width - size))
        top = max(monitor.top, min(top, monitor.top + monitor.height - size))
        return GrabRegion(left=left, top=top, width=size, height=size)

    def update(self, settings: CaptureSettings) -> None:
        self._settings = settings
        self._region = self._compute_region()
        if self._impl is not None:
            self._impl.close()
            self._impl = None
        self._start(getattr(settings, "backend", "auto"))

    @property
    def region(self) -> GrabRegion:
        return self._region

    @property
    def center(self) -> int:
        return self._region.width // 2

    # ------------------------------------------------------------------- grab
    def grab(self) -> np.ndarray:
        if self._impl is None:
            raise RuntimeError("Capture backend is not running.")
        frame = self._impl.grab()
        if frame is None:
            raise RuntimeError("Capture backend returned no frame.")
        return frame

    def close(self) -> None:
        if self._impl is not None:
            self._impl.close()
            self._impl = None
        try:
            self._sct.close()
        except Exception:
            pass

    def __enter__(self) -> "ScreenCapture":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
