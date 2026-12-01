"""Aim control: PID with residual accumulation, and target selection.

Two bugs from the original main.py are fixed here:

1. ``PID_KI`` was set but never used - the integral term is now real.
2. ``move_mouse(int(x), int(y))`` truncated every sub-pixel correction, so with
   Kp=0.6 an error of 1px produced 0.6 -> 0 and the crosshair stalled short of
   the target. The fractional remainder is now carried into the next frame.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

from .detector import Detection
from .settings import AimSettings


@dataclass
class TargetChoice:
    kind: str  # NONE | HEAD | BODY | LOCKED | WAITING
    x: int | None = None
    y: int | None = None
    detection: Detection | None = None
    distance: float = 0.0


class PIDController:
    """PID on pixel error with anti-windup and output clamping."""

    def __init__(self, kp: float, ki: float, kd: float, max_step: int = 120) -> None:
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.max_step = max(1, max_step)
        self.reset()

    def configure(self, kp: float, ki: float, kd: float, max_step: int) -> None:
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.max_step = max(1, max_step)

    def reset(self) -> None:
        self._prev_error_x = 0.0
        self._prev_error_y = 0.0
        self._integral_x = 0.0
        self._integral_y = 0.0
        self._prev_time = time.perf_counter()
        self._first = True

    def compute(self, target_x: float, target_y: float, center_x: float, center_y: float) -> tuple[float, float]:
        now = time.perf_counter()
        dt = now - self._prev_time
        if dt <= 0:
            return 0.0, 0.0
        self._prev_time = now
        # Guard against long stalls (tab switch, GC pause) producing a huge
        # derivative spike that snaps the mouse.
        dt = min(dt, 0.1)

        error_x = target_x - center_x
        error_y = target_y - center_y

        self._integral_x += error_x * dt
        self._integral_y += error_y * dt
        limit = self.max_step / max(self.ki, 1e-6)
        self._integral_x = max(-limit, min(limit, self._integral_x))
        self._integral_y = max(-limit, min(limit, self._integral_y))

        # On the first frame after a reset the previous error is meaningless, so
        # (error - 0) / dt produced a huge spike that yanked the mouse across
        # the screen the instant a target was acquired. Start from zero.
        if self._first:
            derivative_x = 0.0
            derivative_y = 0.0
            self._first = False
        else:
            derivative_x = (error_x - self._prev_error_x) / dt
            derivative_y = (error_y - self._prev_error_y) / dt

        out_x = self.kp * error_x + self.ki * self._integral_x + self.kd * derivative_x
        out_y = self.kp * error_y + self.ki * self._integral_y + self.kd * derivative_y

        self._prev_error_x = error_x
        self._prev_error_y = error_y

        return (
            max(-self.max_step, min(self.max_step, out_x)),
            max(-self.max_step, min(self.max_step, out_y)),
        )


class ResidualMouse:
    """Converts float deltas into integer mouse steps without losing precision."""

    def __init__(self) -> None:
        self._residual_x = 0.0
        self._residual_y = 0.0

    def reset(self) -> None:
        self._residual_x = 0.0
        self._residual_y = 0.0

    def take(self, delta_x: float, delta_y: float) -> tuple[int, int]:
        self._residual_x += delta_x
        self._residual_y += delta_y
        step_x = int(self._residual_x)
        step_y = int(self._residual_y)
        self._residual_x -= step_x
        self._residual_y -= step_y
        return step_x, step_y


class TargetSelector:
    """Picks the aim point, preferring to stay on the target it already locked."""

    def __init__(self, settings: AimSettings) -> None:
        self.settings = settings
        self._last_x: int | None = None
        self._last_y: int | None = None
        self._last_seen = 0.0

    def reset(self) -> None:
        self._last_x = None
        self._last_y = None
        self._last_seen = 0.0

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _is_head(detection: Detection, head_names: set[str], head_index: int | None) -> bool:
        name = detection.name.lower()
        if name in head_names:
            return True
        if head_names:
            return False
        return head_index is not None and detection.cls == head_index

    def aim_point(self, detection: Detection, is_head: bool) -> tuple[int, int]:
        height = max(1, detection.height)
        if is_head:
            ratio = self.settings.head_offset_ratio
            offset = self.settings.offset_px_head
        else:
            ratio = (
                self.settings.body_offset_ratio
                if self.settings.aim_head
                else self.settings.body_offset_ratio_no_head
            )
            offset = self.settings.offset_px_body
        return detection.cx, int(detection.y1 + height * ratio) + offset

    # -------------------------------------------------------------------- select
    def select(
        self,
        detections: list[Detection],
        center_x: int,
        center_y: int,
        head_names: set[str] | None = None,
        head_index: int | None = None,
    ) -> TargetChoice:
        head_names = {n.lower() for n in (head_names or set())}
        if head_names and "head" in head_names:
            head_names = {"head"}
        heads: list[tuple[float, int, int, Detection]] = []
        bodies: list[tuple[float, int, int, Detection]] = []

        for detection in detections:
            is_head = self._is_head(detection, head_names, head_index)
            px, py = self.aim_point(detection, is_head)
            distance = ((px - center_x) ** 2 + (py - center_y) ** 2) ** 0.5
            if distance > self.settings.aim_fov:
                continue
            (heads if is_head else bodies).append((distance, px, py, detection))

        heads.sort(key=lambda item: item[0])
        bodies.sort(key=lambda item: item[0])

        now = time.perf_counter()
        sticky_window = self.settings.lock_tolerance_ms / 1000.0
        has_memory = self._last_x is not None and (now - self._last_seen) <= sticky_window

        if has_memory:
            pool = heads + bodies
            radius = self.settings.lock_stickiness
            near = [
                item
                for item in pool
                if ((item[1] - self._last_x) ** 2 + (item[2] - self._last_y) ** 2) ** 0.5 < radius
            ]
            if near:
                near.sort(key=lambda item: ((item[1] - self._last_x) ** 2 + (item[2] - self._last_y) ** 2) ** 0.5)
                _, px, py, detection = near[0]
                self._last_x, self._last_y = px, py
                self._last_seen = now
                return TargetChoice("LOCKED", px, py, detection, near[0][0])
            # Memory is alive but the target vanished: hold fire for a moment
            # rather than snapping to a different enemy.
            return TargetChoice("WAITING")

        chosen: tuple[float, int, int, Detection] | None = None
        kind = "NONE"
        if heads and self.settings.aim_head:
            chosen, kind = heads[0], "HEAD"
        elif bodies:
            chosen, kind = bodies[0], "BODY"
        elif heads:
            chosen, kind = heads[0], "HEAD"

        if chosen is None:
            return TargetChoice("NONE")

        distance, px, py, detection = chosen
        self._last_x, self._last_y = px, py
        self._last_seen = now
        return TargetChoice(kind, px, py, detection, distance)
