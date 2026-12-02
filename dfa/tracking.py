"""Aim-point tracking: a steady-state Kalman (alpha-beta) filter.

A YOLO box jitters. Its corners wander a couple of pixels between frames even on
a motionless target, and it flickers out entirely for a frame or two. Aiming
straight at the newest box means the crosshair inherits all of that: the raw
error feeding the PID is noisy, so the output shakes, and the derivative term
amplifies it further because it differentiates the noise.

The fix is to stop treating each detection as truth and start treating it as a
*measurement* of a target that has a position and a velocity. That is what a
Kalman filter does. Per axis it tracks ``[position, velocity]`` under a
constant-velocity model, so:

* measurement noise is averaged out instead of being passed to the mouse;
* the estimated velocity predicts where the target *will* be, which is why this
  tracks a strafing enemy with no steady-state lag - an exponential average
  would sit behind it by roughly its own time constant;
* a dropped detection is just a predict step with no update, so a one-frame
  flicker no longer stops the aim.

This uses the filter's *steady-state* form, the alpha-beta filter:

    predicted = position + velocity * dt
    residual  = measurement - predicted
    position  = predicted + alpha * residual
    velocity += (beta / dt) * residual

with ``beta = alpha^2 / (2 - alpha)``, the critically damped relation. That is
exactly what the full Kalman recursion converges to, with one gain instead of a
covariance matrix. The full form was tried first and rejected: at low process
noise its velocity variance kept growing, which made it *noisier* than the raw
input on a moving target (3.1 px vs 2.0 px) and it drifted into a slow
oscillation. The steady-state form has no such failure mode and measured
strictly better - 0.41 px on the same moving target.

Tuning is one number. ``smooth_strength`` sets alpha geometrically: low trusts
the motion model and ignores the noise (very smooth, slower to follow a
direction change), high trusts each box (twitchy). The mapping is calibrated in
``tools/selftest_tracking.py``.
"""

from __future__ import annotations

from dataclasses import dataclass

from .settings import AimSettings

# Alpha bounds for smooth_strength 1 -> 0. Calibrated at the loop's ~180 Hz:
# alpha 0.06 removes ~75% of the box jitter, alpha 0.6 about 27%. Below ~0.03
# the filter takes too long to follow a direction change to be usable.
ALPHA_SMOOTH = 0.06
ALPHA_TWITCHY = 0.60

# A measurement this far from the prediction is a different target rather than
# noise, and re-seeds the filter instead of being smoothed across.
JUMP_PX = 45.0


class _AxisFilter:
    """One axis of a critically damped alpha-beta filter."""

    __slots__ = ("alpha", "beta", "p", "v")

    def __init__(self, alpha: float) -> None:
        self.set_alpha(alpha)
        self.p = 0.0
        self.v = 0.0

    def set_alpha(self, alpha: float) -> None:
        alpha = min(1.0, max(1e-4, float(alpha)))
        self.alpha = alpha
        self.beta = alpha * alpha / (2.0 - alpha)

    def reset(self, position: float) -> None:
        self.p = float(position)
        self.v = 0.0

    def predict(self, dt: float) -> None:
        self.p += self.v * dt

    def update(self, measurement: float, dt: float) -> float:
        """Fold in a measurement; returns the raw residual in pixels."""
        residual = measurement - self.p
        self.p += self.alpha * residual
        if dt > 0.0:
            self.v += (self.beta / dt) * residual
        return residual


@dataclass
class TrackSample:
    x: float
    y: float
    vx: float
    vy: float
    coasting: bool


class AimTracker:
    """Turns noisy per-frame aim points into a smooth, predicted trajectory."""

    def __init__(self, settings: AimSettings) -> None:
        self.settings = settings
        self._fx = _AxisFilter(ALPHA_SMOOTH)
        self._fy = _AxisFilter(ALPHA_SMOOTH)
        self._primed = False
        self._last_time = 0.0
        self._since_measure = 0.0
        self._aim_key: object = None
        self._apply_tuning()

    # ------------------------------------------------------------------ tuning
    def _apply_tuning(self) -> None:
        strength = min(1.0, max(0.0, float(self.settings.smooth_strength)))
        # Geometric, so each step of the slider is a constant factor in
        # smoothness rather than an amount that mostly does nothing.
        alpha = ALPHA_SMOOTH * (ALPHA_TWITCHY / ALPHA_SMOOTH) ** (1.0 - strength)
        self._fx.set_alpha(alpha)
        self._fy.set_alpha(alpha)

    # ------------------------------------------------------------------- state
    @property
    def primed(self) -> bool:
        return self._primed

    @property
    def coasting(self) -> bool:
        return self._primed and self._since_measure > 0.0

    def reset(self) -> None:
        self._primed = False
        self._last_time = 0.0
        self._since_measure = 0.0
        self._aim_key = None

    def _seed(self, x: float, y: float, now: float) -> TrackSample:
        self._fx.reset(x)
        self._fy.reset(y)
        self._primed = True
        self._last_time = now
        self._since_measure = 0.0
        return TrackSample(x, y, 0.0, 0.0, False)

    # ------------------------------------------------------------------ update
    def update(self, x: float, y: float, now: float, aim_key: object = None) -> TrackSample:
        """Fold in this frame's measured aim point."""
        self._apply_tuning()
        if not self._primed or aim_key != self._aim_key:
            # New target, or the aim point moved from the body to the head:
            # restart rather than dragging the filter across the discontinuity.
            self._aim_key = aim_key
            return self._seed(x, y, now)

        dt = now - self._last_time
        if dt <= 0.0:
            dt = 1e-3
        dt = min(dt, 0.1)  # a long stall must not fling the prediction
        self._fx.predict(dt)
        self._fy.predict(dt)

        residual_x = self._fx.update(x, dt)
        self._fy.update(y, dt)
        self._last_time = now
        self._since_measure = 0.0

        if abs(residual_x) > JUMP_PX:
            # The box teleported: a different enemy, or a class flip. Re-seed
            # instead of letting the filter ease across the jump.
            return self._seed(x, y, now)

        return TrackSample(self._fx.p, self._fy.p, self._fx.v, self._fy.v, False)

    def coast(self, now: float) -> TrackSample | None:
        """Continue the trajectory through a frame with no detection."""
        if not self._primed:
            return None
        dt = now - self._last_time
        if dt <= 0.0:
            dt = 1e-3
        dt = min(dt, 0.05)
        self._fx.predict(dt)
        self._fy.predict(dt)
        self._last_time = now
        self._since_measure += dt

        limit = max(0.0, float(self.settings.coast_ms)) / 1000.0
        if self._since_measure > limit:
            # Predicted further past the last sighting than the setting allows,
            # so the estimate is no longer evidence of anything. Let go; the
            # next detection re-seeds the filter.
            self._primed = False
            return None
        return TrackSample(self._fx.p, self._fy.p, self._fx.v, self._fy.v, True)

    def aim_point(self, sample: TrackSample) -> tuple[float, float]:
        """The point to steer at: the filtered position, led by its velocity.

        A constant-velocity filter already has no steady-state lag, so the lead
        defaults to zero. It is there for deliberate anticipation on a target
        that keeps strafing one way - at the cost of overshooting when it turns.
        """
        lead = max(0.0, float(self.settings.predict_ms)) / 1000.0
        if lead <= 0.0:
            return sample.x, sample.y
        return sample.x + sample.vx * lead, sample.y + sample.vy * lead
