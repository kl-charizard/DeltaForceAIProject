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

# Where a head sits on a body, as a fraction of body height below its top edge,
# used until an actual head box has been seen on the locked body.
DEFAULT_HEAD_DY_RATIO = 0.15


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


@dataclass
class _Candidate:
    detection: Detection
    is_head: bool
    px: int
    py: int
    distance: float


def _centre_inside(outer: Detection, inner: Detection, margin: float = 0.15) -> bool:
    """Is ``inner``'s centre inside ``outer``, allowing a little slack?"""
    slack_x = max(4.0, outer.width * margin)
    slack_y = max(4.0, outer.height * margin)
    inner_cy = (inner.y1 + inner.y2) // 2
    return (
        outer.x1 - slack_x <= inner.cx <= outer.x2 + slack_x
        and outer.y1 - slack_y <= inner_cy <= outer.y2 + slack_y
    )


def _iou(a: Detection, b: Detection) -> float:
    """Box overlap, used to recognise the same enemy from frame to frame."""
    x1 = max(a.x1, b.x1)
    y1 = max(a.y1, b.y1)
    x2 = min(a.x2, b.x2)
    y2 = min(a.y2, b.y2)
    if x2 <= x1 or y2 <= y1:
        return 0.0
    intersection = (x2 - x1) * (y2 - y1)
    area_a = max(1, a.width) * max(1, a.height)
    area_b = max(1, b.width) * max(1, b.height)
    return intersection / float(area_a + area_b - intersection)


class TargetSelector:
    """Picks the aim point, and can hold the lock on the body it acquired.

    Holding the lock matters at speed: re-picking the nearest box every frame
    makes the crosshair flick between two enemies that are close together, or
    between a head and its own body. With ``keep_lock`` on, the acquired enemy
    is matched to the next frame's detections by box overlap, so the aim stays
    on that one body - and still rides its head when a head box belongs to it.
    """

    def __init__(self, settings: AimSettings) -> None:
        self.settings = settings
        # The box we hold. Always the *body* when the model gives us one: a
        # body is large and stable, so frame-to-frame overlap is reliable,
        # whereas a head box is small enough that ordinary jitter can break the
        # match. Holding the head instead made the lock drop and re-acquire.
        self._locked: Detection | None = None
        self._locked_is_head = False
        self._last_seen = 0.0
        # Where this body's head sits, in body-relative terms. Learned from
        # real head boxes, so the head can be aimed at on frames where the
        # detector misses it - without falling back to the chest and back.
        self._head_dx = 0.0
        self._head_dy_ratio = DEFAULT_HEAD_DY_RATIO
        self._has_head_ref = False

    def reset(self) -> None:
        self._locked = None
        self._locked_is_head = False
        self._last_seen = 0.0
        self._has_head_ref = False
        self._head_dx = 0.0
        self._head_dy_ratio = DEFAULT_HEAD_DY_RATIO

    @property
    def locked(self) -> Detection | None:
        return self._locked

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

    def _head_belonging_to(self, body: Detection, candidates: list[_Candidate]) -> _Candidate | None:
        """The head box that sits on this body, if the model gave us one.

        Bodies and heads are separate detections, so "prefer head" has to mean
        "this body's head", otherwise the crosshair jumps to whichever head
        happens to be nearest the screen centre.
        """
        margin_x = max(4.0, body.width * 0.15)
        body_cy = (body.y1 + body.y2) // 2
        best: _Candidate | None = None
        best_score = float("inf")
        for candidate in candidates:
            if not candidate.is_head:
                continue
            head = candidate.detection
            head_cy = (head.y1 + head.y2) // 2
            if not (body.x1 - margin_x <= head.cx <= body.x2 + margin_x):
                continue
            # A head sits above the middle of its body. Anything lower belongs
            # to a different enemy standing behind this one.
            if head_cy > body_cy:
                continue
            # Closest to the body's top edge wins, with a small horizontal
            # penalty so a head centred over the torso beats one off to the side.
            score = (head_cy - body.y1) + 0.5 * abs(head.cx - body.cx)
            if score < best_score:
                best, best_score = candidate, score
        return best

    def _update_head_ref(self, body: Detection, candidates: list[_Candidate]) -> None:
        """Learn where this body's head sits relative to the body box."""
        found = self._head_belonging_to(body, candidates)
        if found is None:
            return
        head_x, head_y = self.aim_point(found.detection, True)
        dx = head_x - body.cx
        dy_ratio = (head_y - body.y1) / max(1, body.height)
        if self._has_head_ref:
            # Smoothed, so one stray head box cannot yank the aim point.
            self._head_dx = 0.6 * self._head_dx + 0.4 * dx
            self._head_dy_ratio = 0.6 * self._head_dy_ratio + 0.4 * dy_ratio
        else:
            self._head_dx = dx
            self._head_dy_ratio = dy_ratio
            self._has_head_ref = True

    def _head_relative_point(self, body: Detection) -> tuple[int, int]:
        """Aim at the body's head without needing the head box this frame."""
        return (
            int(body.cx + self._head_dx),
            int(body.y1 + self._head_dy_ratio * body.height),
        )

    def _remember(
        self,
        candidate: _Candidate,
        candidates: list[_Candidate],
        now: float,
        kind: str = "LOCKED",
    ) -> TargetChoice:
        detection = candidate.detection

        if candidate.is_head and not self._locked_is_head and self._locked is not None:
            # The body is held but only its head was detected this frame. Aim
            # at the head, but keep the body as the lock, or the two boxes
            # would swap identity every time the detector misses one of them.
            self._last_seen = now
            return TargetChoice(kind, candidate.px, candidate.py, detection, candidate.distance)

        self._locked = detection
        self._locked_is_head = candidate.is_head
        self._last_seen = now

        if candidate.is_head:
            # Head-only model, so there is no body to hang the head off.
            return TargetChoice(kind, candidate.px, candidate.py, detection, candidate.distance)

        if self.settings.aim_head:
            self._update_head_ref(detection, candidates)
            px, py = self._head_relative_point(detection)
            return TargetChoice(kind, px, py, detection, candidate.distance)

        px, py = self.aim_point(detection, False)
        return TargetChoice(kind, px, py, detection, candidate.distance)

    # -------------------------------------------------------------------- select
    def select(
        self,
        detections: list[Detection],
        center_x: int,
        center_y: int,
        head_names: set[str] | None = None,
        head_index: int | None = None,
        keep_lock: bool | None = None,
    ) -> TargetChoice:
        head_names = {n.lower() for n in (head_names or set())}
        hold_lock = self.settings.keep_lock if keep_lock is None else bool(keep_lock)

        candidates: list[_Candidate] = []
        for detection in detections:
            is_head = self._is_head(detection, head_names, head_index)
            px, py = self.aim_point(detection, is_head)
            distance = ((px - center_x) ** 2 + (py - center_y) ** 2) ** 0.5
            if distance > self.settings.aim_fov:
                continue
            candidates.append(_Candidate(detection, is_head, px, py, distance))

        now = time.perf_counter()
        if not candidates:
            return self._hold_or_drop(now, hold_lock)

        if hold_lock and self._locked is not None:
            within_grace = (now - self._last_seen) * 1000.0 <= self.settings.lock_tolerance_ms
            if within_grace:
                match = self._match_locked(candidates)
                if match is not None:
                    return self._remember(match, candidates, now)
                # Lock is still warm but the body is gone: hold fire for the
                # grace window instead of snapping to a different enemy.
                return TargetChoice("WAITING")

        return self._acquire(candidates, now)

    def _hold_or_drop(self, now: float, hold_lock: bool) -> TargetChoice:
        if hold_lock and self._locked is not None:
            if (now - self._last_seen) * 1000.0 <= self.settings.lock_tolerance_ms:
                return TargetChoice("WAITING")
            self.reset()
        return TargetChoice("NONE")

    def _match_locked(self, candidates: list[_Candidate]) -> _Candidate | None:
        """Find this frame's box for the enemy we already locked."""
        locked = self._locked
        if locked is None:
            return None
        radius = float(self.settings.lock_stickiness)
        # Compare box centres, not aim points: a head's aim point and its
        # body's are ~45 px apart, so mixing the two made the fallback
        # association meaningless.
        locked_cx = locked.cx
        locked_cy = (locked.y1 + locked.y2) // 2
        best: _Candidate | None = None
        best_score = 0.0
        for candidate in candidates:
            detection = candidate.detection
            if not self._locked_is_head and candidate.is_head and _centre_inside(locked, detection):
                # A head inside the body we are holding is that body's head,
                # whatever the overlap works out to. Without this, a small head
                # far up a tall body could score below the IoU floor and the
                # lock would blink out for a frame.
                score = 2.0
            else:
                overlap = _iou(detection, locked)
                if overlap >= 0.1:
                    score = 1.0 + overlap
                else:
                    distance = (
                        (detection.cx - locked_cx) ** 2
                        + ((detection.y1 + detection.y2) // 2 - locked_cy) ** 2
                    ) ** 0.5
                    if distance >= radius:
                        continue
                    score = 1.0 - distance / max(radius, 1.0)
            if detection.cls == locked.cls:
                score += 0.25
            if score > best_score:
                best, best_score = candidate, score
        return best

    def _acquire(self, candidates: list[_Candidate], now: float) -> TargetChoice:
        """Lock a body, then aim at that body's head.

        Acquiring on the nearest *head* instead looks tempting but is wrong: an
        enemy further away can have the head closest to the crosshair, so the
        crosshair would lock onto a head with no body of its own and the next
        frame's association would have nothing stable to hold. The body is the
        thing that persists frame to frame, so it is the unit we lock.
        """
        bodies = [c for c in candidates if not c.is_head]
        heads = [c for c in candidates if c.is_head]
        bodies.sort(key=lambda c: c.distance)
        heads.sort(key=lambda c: c.distance)

        if bodies:
            return self._remember(
                bodies[0], candidates, now, "HEAD" if self.settings.aim_head else "BODY"
            )
        if heads:  # a head-only model, or a body still leaving the frame
            return self._remember(heads[0], candidates, now, "HEAD")
        return TargetChoice("NONE")
