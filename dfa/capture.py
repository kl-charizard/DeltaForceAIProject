"""Screen capture.

Replaces the hardcoded 2560x1440 assumption in the original main.py: the grab
region is derived from the live monitor geometry, so a different resolution or
a DPI-scaled desktop no longer shifts the crosshair off the real screen centre.
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass

import numpy as np

from .settings import CaptureSettings


def enable_dpi_awareness() -> str:
    """Make process coordinates physical pixels, matching what mss grabs."""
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


class ScreenCapture:
    """Grabs a square region centred on a monitor."""

    def __init__(self, settings: CaptureSettings | None = None) -> None:
        import mss

        self._settings = settings or CaptureSettings()
        self._sct = mss.MSS()
        self._region = self._compute_region()

    # ------------------------------------------------------------------ setup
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
            raise RuntimeError("No monitors reported by mss.")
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

    @property
    def region(self) -> GrabRegion:
        return self._region

    @property
    def center(self) -> int:
        return self._region.width // 2

    # ------------------------------------------------------------------- grab
    def grab(self) -> np.ndarray:
        shot = self._sct.grab(self._region.as_dict())
        frame = np.asarray(shot, dtype=np.uint8)
        # mss returns BGRA; drop alpha and keep a C-contiguous BGR image.
        return np.ascontiguousarray(frame[:, :, :3])

    def close(self) -> None:
        try:
            self._sct.close()
        except Exception:
            pass

    def __enter__(self) -> "ScreenCapture":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
