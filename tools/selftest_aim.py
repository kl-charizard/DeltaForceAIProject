"""Checks the target-lock and trigger-latch logic with synthetic detections.

The aim loop needs a game to exercise, so the parts that decide *what* to aim at
are tested directly here. Run: python tools/selftest_aim.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dfa import input as dfa_input
from dfa.aim import TargetSelector
from dfa.detector import Detection
from dfa.input import Trigger
from dfa.settings import AimSettings

FAILURES: list[str] = []


def check(name: str, condition: bool, detail: str = "") -> None:
    if condition:
        print(f"  PASS  {name}")
    else:
        print(f"  FAIL  {name}  {detail}")
        FAILURES.append(name)


def box(cx: int, cy: int, w: int = 40, h: int = 100, name: str = "body") -> Detection:
    return Detection(
        x1=cx - w // 2,
        y1=cy - h // 2,
        x2=cx + w // 2,
        y2=cy + h // 2,
        conf=0.9,
        cls=0 if name == "body" else 1,
        name=name,
    )


def settings(**overrides) -> AimSettings:
    cfg = AimSettings()
    cfg.aim_fov = 400
    cfg.lock_stickiness = 40
    cfg.lock_tolerance_ms = 180
    for key, value in overrides.items():
        setattr(cfg, key, value)
    return cfg


def test_keep_lock_holds_the_same_body() -> None:
    print("\nkeep_lock: stays on the acquired body")
    cfg = settings(keep_lock=True)
    selector = TargetSelector(cfg)
    center = 320

    # Enemy A is nearest the crosshair, so it is acquired.
    first = selector.select([box(340, 300), box(600, 300)], center, center, {"head"}, 1)
    check("acquires the nearest body", first.detection is not None and first.detection.cx == 340)

    # B slides in closer. A held lock must ignore it.
    second = selector.select([box(352, 300), box(360, 300)], center, center, {"head"}, 1)
    check(
        "keeps aiming at the original body",
        second.kind == "LOCKED" and second.detection is not None and second.detection.cx == 352,
        f"got kind={second.kind} x={second.x}",
    )


def test_without_keep_lock_it_repicks() -> None:
    print("\nkeep_lock off: re-picks the nearest every frame")
    cfg = settings(keep_lock=False)
    selector = TargetSelector(cfg)
    center = 320
    selector.select([box(340, 300), box(600, 300)], center, center, {"head"}, 1)
    second = selector.select([box(340, 300), box(330, 300)], center, center, {"head"}, 1)
    check(
        "switches to the now-nearer body",
        second.detection is not None and second.detection.cx == 330,
        f"got x={second.x}",
    )


def test_head_preferred_within_locked_body() -> None:
    print("\nprefer head: rides this body's head, not any head")
    cfg = settings(keep_lock=True, aim_head=True)
    selector = TargetSelector(cfg)
    center = 320

    body = box(340, 320, 60, 140, "body")
    head = box(340, 260, 30, 30, "head")
    # A different enemy's head sits nearer the crosshair than this body's head.
    rival_head = box(330, 300, 30, 30, "head")

    first = selector.select([body, head, rival_head], center, center, {"head"}, 1)
    first_cy = (first.detection.y1 + first.detection.y2) // 2 if first.detection else -1
    check(
        "aims at the acquired body's head",
        first.detection is not None and first.detection.name == "head" and first_cy < 290,
        f"got {first.detection}",
    )

    # Next frame: same body, head still attached. The rival head must not steal it.
    body2 = box(346, 320, 60, 140, "body")
    head2 = box(346, 260, 30, 30, "head")
    rival2 = box(330, 300, 30, 30, "head")
    second = selector.select([body2, head2, rival2], center, center, {"head"}, 1)
    check(
        "keeps the lock on that body's head",
        second.detection is not None and second.detection.cx == 346,
        f"got {second.detection}",
    )


def test_target_loss_holds_then_drops() -> None:
    print("\ntarget loss: hold fire, then release")
    cfg = settings(keep_lock=True, lock_tolerance_ms=120)
    selector = TargetSelector(cfg)
    center = 320
    selector.select([box(340, 300)], center, center, {"head"}, 1)

    waiting = selector.select([], center, center, {"head"}, 1)
    check("waits instead of snapping to nothing", waiting.kind == "WAITING", f"got {waiting.kind}")

    time.sleep(0.18)
    dropped = selector.select([], center, center, {"head"}, 1)
    check("releases after the grace window", dropped.kind == "NONE", f"got {dropped.kind}")


def test_out_of_fov_is_ignored() -> None:
    print("\nFOV: targets outside the ring are ignored")
    cfg = settings(aim_fov=100)
    selector = TargetSelector(cfg)
    center = 320
    choice = selector.select([box(320, 700)], center, center, {"head"}, 1)
    check("ignores a distant body", choice.kind == "NONE", f"got {choice.kind}")


def test_latch_trigger() -> None:
    print("\nlatch: one press engages, the next releases")

    state = {"down": False}
    original = dfa_input.key_pressed
    dfa_input.key_pressed = lambda name: state["down"]  # type: ignore[assignment]
    try:
        for mode in ("toggle", "latch"):
            trigger = Trigger("right_mouse", mode)
            check(f"{mode}: idle before any press", trigger.active() is False)

            state["down"] = True  # press
            engaged = trigger.active()
            check(f"{mode}: one press engages", engaged is True)

            state["down"] = False  # release, as the game would
            still_on = trigger.active()
            check(f"{mode}: stays engaged after release", still_on is True)

            state["down"] = True  # press again
            released = trigger.active()
            check(f"{mode}: second press releases", released is False)

            state["down"] = False
            trigger.active()

        # Hold must track the key, not latch.
        trigger = Trigger("right_mouse", "hold")
        state["down"] = True
        check("hold: engaged while down", trigger.active() is True)
        state["down"] = False
        check("hold: released when up", trigger.active() is False)
    finally:
        dfa_input.key_pressed = original


def main() -> int:
    test_keep_lock_holds_the_same_body()
    test_without_keep_lock_it_repicks()
    test_head_preferred_within_locked_body()
    test_target_loss_holds_then_drops()
    test_out_of_fov_is_ignored()
    test_latch_trigger()

    print()
    if FAILURES:
        print(f"{len(FAILURES)} FAILED: {', '.join(FAILURES)}")
        return 1
    print("all aim-logic checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
