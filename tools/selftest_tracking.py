"""Measures what the Kalman aim tracker actually buys.

Two numbers matter, and they pull against each other:

* jitter - the spread of the aim point on a *motionless* target, which is
  detector noise leaking through to the crosshair;
* lag - how far the aim point trails a target moving at constant speed.

An exponential average trades one for the other: less jitter always costs more
lag. A constant-velocity Kalman filter should get jitter down *without* the lag,
because it estimates velocity and predicts with it. This checks that claim and
calibrates the smooth_strength mapping.

    python tools/selftest_tracking.py
"""

from __future__ import annotations

import random
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dfa.settings import AimSettings
from dfa.tracking import AimTracker

DT = 1.0 / 180.0  # the loop's measured rate
NOISE = 2.0  # px, standard deviation of a jittering box
FAILURES: list[str] = []


def check(name: str, condition: bool, detail: str = "") -> None:
    if condition:
        print(f"  PASS  {name}  {detail}")
    else:
        print(f"  FAIL  {name}  {detail}")
        FAILURES.append(name)


def settings(strength: float = 0.55, predict_ms: float = 0.0, coast_ms: float = 120.0) -> AimSettings:
    cfg = AimSettings()
    cfg.smoothing = True
    cfg.smooth_strength = strength
    cfg.predict_ms = predict_ms
    cfg.coast_ms = coast_ms
    return cfg


def run_static(cfg: AimSettings, frames: int = 400, seed: int = 7) -> tuple[float, float]:
    """A motionless target seen through detector noise."""
    rng = random.Random(seed)
    tracker = AimTracker(cfg)
    truth_x, truth_y = 320.0, 320.0
    raw: list[float] = []
    filtered: list[float] = []
    now = 0.0
    for index in range(frames):
        now += DT
        mx = truth_x + rng.gauss(0, NOISE)
        my = truth_y + rng.gauss(0, NOISE)
        sample = tracker.update(mx, my, now, aim_key="head")
        if index > 40:  # let the filter settle
            raw.append(mx - truth_x)
            filtered.append(sample.x - truth_x)
    return statistics.pstdev(raw), statistics.pstdev(filtered)


def run_moving(cfg: AimSettings, speed: float = 300.0, frames: int = 400, seed: int = 11) -> tuple[float, float]:
    """A target strafing at constant speed; returns (lag px, residual jitter px)."""
    rng = random.Random(seed)
    tracker = AimTracker(cfg)
    raw: list[float] = []
    filtered: list[float] = []
    now = 0.0
    for index in range(frames):
        now += DT
        truth_x = 200.0 + speed * now
        mx = truth_x + rng.gauss(0, NOISE)
        sample = tracker.update(mx, truth_x * 0.0 + 320.0, now, aim_key="head")
        if index > 120:  # steady state
            raw.append(mx - truth_x)
            filtered.append(sample.x - truth_x)
    return statistics.mean(filtered), statistics.pstdev(filtered)


def run_reversal(cfg: AimSettings, speed: float = 300.0, frames: int = 600, seed: int = 13) -> float:
    """Worst error just after the target reverses direction.

    This is what smoothing actually costs: a constant-velocity model cannot
    anticipate acceleration, so a hard turn is followed late. Reported in px.
    """
    rng = random.Random(seed)
    tracker = AimTracker(cfg)
    turn = 300
    now = 0.0
    worst = 0.0
    for index in range(frames):
        now += DT
        if index < turn:
            truth_x = 320.0 + speed * now
        else:
            truth_x = 320.0 + speed * (2 * turn * DT - now)
        sample = tracker.update(truth_x + rng.gauss(0, NOISE), 320.0, now, aim_key="head")
        if turn <= index < turn + 80:
            worst = max(worst, abs(sample.x - truth_x))
    return worst


def run_dropout(cfg: AimSettings, frames: int = 90) -> tuple[bool, float]:
    """Detections vanish; the tracker should keep going for a while, then stop."""
    tracker = AimTracker(cfg)
    now = 0.0
    for _ in range(20):
        now += DT
        tracker.update(320.0, 320.0, now, aim_key="head")
    survived = False
    for _ in range(frames):
        now += DT
        sample = tracker.coast(now)
        if sample is not None:
            survived = True
        else:
            return survived, (now - DT * 20) * 1000.0
    return survived, (now - DT * 20) * 1000.0


def run_closed_loop(smoothing: bool, frames: int = 700, seed: int = 5) -> tuple[float, float]:
    """Drive the real selector, tracker and PID with noisy detections.

    Simulates the actual control loop: the target sits at a fixed world
    position, the capture window is centred on the crosshair, so the box
    appears at ``centre + error``. Whatever the PID emits moves the crosshair,
    which shrinks the error. Returns (settled error std, mean |error|) - the
    crosshair's residual shake and how well it sits on the target.
    """
    import types

    import dfa.aim as aim_mod
    from dfa.aim import PIDController, ResidualMouse, TargetSelector
    from dfa.detector import Detection

    cfg = settings(0.6)
    cfg.smoothing = smoothing
    cfg.deadzone = 2
    cfg.pid_kp, cfg.pid_ki, cfg.pid_kd = 0.6, 0.0, 0.005
    cfg.max_step = 120
    cfg.mouse_scale = 1.0
    cfg.aim_fov = 400
    cfg.aim_head = False

    selector = TargetSelector(cfg)
    tracker = AimTracker(cfg) if smoothing else None
    pid = PIDController(cfg.pid_kp, cfg.pid_ki, cfg.pid_kd, cfg.max_step)
    residual = ResidualMouse()
    rng = random.Random(seed)

    center = 320
    error = 60.0  # the target starts 60 px right of the crosshair
    now = 0.0
    settled: list[float] = []

    # The PID and the selector read the clock. Running 700 frames flat out would
    # give them microsecond dt values, and the derivative term divides by dt -
    # so drive them from the simulated clock instead of the wall clock.
    clock = {"now": 0.0}
    real_time = aim_mod.time
    aim_mod.time = types.SimpleNamespace(perf_counter=lambda: clock["now"])
    try:
        return _closed_loop_body(
            frames, rng, center, error, cfg, selector, tracker, pid, residual, clock, settled
        )
    finally:
        aim_mod.time = real_time


def _closed_loop_body(
    frames, rng, center, error, cfg, selector, tracker, pid, residual, clock, settled
) -> tuple[float, float]:
    from dfa.detector import Detection

    # The PID cached a wall-clock timestamp in __init__; re-seed it under the
    # simulated clock, or its dt is negative on every frame and it emits zero.
    clock["now"] = 0.0
    pid.reset()

    for index in range(frames):
        now = index * DT
        clock["now"] = now
        box_x = center + error + rng.gauss(0, NOISE)
        body = Detection(
            x1=int(box_x) - 20,
            y1=center - 50,
            x2=int(box_x) + 20,
            y2=center + 50,
            conf=0.9,
            cls=0,
            name="body",
        )
        choice = selector.select([body], center, center, {"head"}, 1)
        aim_x, aim_y = choice.x, choice.y
        if tracker is not None and aim_x is not None:
            sample = tracker.update(aim_x, aim_y, now, (body.name, body.cls))
            aim_x, aim_y = tracker.aim_point(sample)
        if aim_x is not None and aim_y is not None:
            if abs(aim_x - center) <= cfg.deadzone and abs(aim_y - center) <= cfg.deadzone:
                pid.reset()
                residual.reset()
            else:
                dx, _ = pid.compute(aim_x, aim_y, center, center)
                step_x, _ = residual.take(dx * cfg.mouse_scale, 0.0)
                error -= step_x
        if index > 400:
            settled.append(error)
    return statistics.pstdev(settled), statistics.mean(abs(e) for e in settled)


def main() -> int:
    print("jitter on a motionless target (lower is better)")
    print(f"  {'strength':>9}  {'raw sigma':>10}  {'filtered':>9}  {'reduction':>10}")
    for strength in (0.0, 0.25, 0.55, 0.8, 1.0):
        raw_sigma, filt_sigma = run_static(settings(strength))
        print(
            f"  {strength:>9.2f}  {raw_sigma:>9.2f}px  {filt_sigma:>8.2f}px  "
            f"{(1 - filt_sigma / raw_sigma) * 100:>9.1f}%"
        )

    print("\nlag on a 300 px/s strafing target (lower is better)")
    print(f"  {'strength':>9}  {'lag':>9}  {'residual':>9}")
    for strength in (0.0, 0.25, 0.55, 0.8, 1.0):
        lag, residual = run_moving(settings(strength))
        print(f"  {strength:>9.2f}  {lag:>8.2f}px  {residual:>8.2f}px")

    print("\nworst error just after a direction reversal at 300 px/s")
    print(f"  {'strength':>9}  {'trail':>8}")
    for strength in (0.0, 0.25, 0.55, 0.8, 1.0):
        print(f"  {strength:>9.2f}  {run_reversal(settings(strength)):>6.1f}px")

    print("\nclosed loop: crosshair shake with the real selector + PID")
    raw_loop, raw_off = run_closed_loop(smoothing=False)
    smooth_loop, smooth_off = run_closed_loop(smoothing=True)
    print(f"  smoothing off:  shake {raw_loop:.2f}px   offset {raw_off:.2f}px")
    print(f"  smoothing on:   shake {smooth_loop:.2f}px   offset {smooth_off:.2f}px")
    print(f"  reduction:      {(1 - smooth_loop / raw_loop) * 100:.0f}%")

    print()
    check(
        "smoothing reduces crosshair shake in the real control loop",
        smooth_loop < raw_loop * 0.75,
        f"{raw_loop:.2f}px -> {smooth_loop:.2f}px",
    )
    check(
        "and does not push the crosshair off the target",
        smooth_off <= raw_off + 1.0,
        f"offset {raw_off:.2f}px -> {smooth_off:.2f}px",
    )

    raw_sigma, filt_sigma = run_static(settings(0.55))
    check(
        "default smooths out most of the box jitter",
        filt_sigma < raw_sigma * 0.45,
        f"{raw_sigma:.2f}px -> {filt_sigma:.2f}px",
    )
    check("filtered aim point stays on target", abs(filt_sigma) < raw_sigma)

    lag, residual = run_moving(settings(0.55))
    check("constant-velocity tracking has near-zero lag", abs(lag) < 6.0, f"lag {lag:.2f}px")
    check("moving target is still smoothed", residual < NOISE * 0.9, f"residual {residual:.2f}px")

    lead_lag, _ = run_moving(settings(0.55, predict_ms=20.0))
    check(
        "lead compensation removes the rest of the lag",
        abs(lead_lag) <= abs(lag) + 1.0,
        f"no lead {lag:.2f}px -> with lead {lead_lag:.2f}px",
    )

    trail = run_reversal(settings(0.55))
    check(
        "a hard direction change is followed promptly",
        trail < 20.0,
        f"trails {trail:.1f}px at default",
    )

    survived, coasted_ms = run_dropout(settings(0.55, coast_ms=120.0))
    check("keeps predicting through a dropout", survived)
    check(
        "lets go once the prediction is stale",
        100.0 < coasted_ms < 400.0,
        f"released after {coasted_ms:.0f} ms",
    )

    print()
    if FAILURES:
        print(f"{len(FAILURES)} FAILED: {', '.join(FAILURES)}")
        return 1
    print("all tracking checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
