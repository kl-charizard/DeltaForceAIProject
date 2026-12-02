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

    head_aim_y = selector.aim_point(head, True)[1]
    body_aim_y = selector.aim_point(body, False)[1]
    first = selector.select([body, head, rival_head], center, center, {"head"}, 1)
    check(
        "aims at the acquired body's head",
        first.y is not None and abs(first.y - head_aim_y) <= 2 and head_aim_y < body_aim_y,
        f"aim_y={first.y} head={head_aim_y} body={body_aim_y}",
    )
    check(
        "the lock is held on the body, not the head",
        first.detection is not None and first.detection.name == "body",
        f"locked {first.detection.name if first.detection else None}",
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


def test_head_flicker_does_not_move_aim_point() -> None:
    """The head box is detected intermittently; the aim point must not bounce.

    This was a real bug: the aim point followed whichever box happened to be
    detected, so a flickering head made it jump between the head and the chest
    - measured at 163 times in 400 frames.
    """
    print("\nhead flicker: a missing head box must not move the aim point")
    cfg = settings(keep_lock=True, aim_head=True)
    selector = TargetSelector(cfg)
    center = 320
    body = box(340, 320, 60, 140, "body")
    head = box(340, 260, 30, 30, "head")

    selector.select([body, head], center, center, {"head"}, 1)  # learn the offset

    ys: list[int] = []
    kinds: list[str] = []
    for index in range(60):
        detections = [box(340, 320, 60, 140, "body")]
        if index % 3 == 0:  # head visible only every third frame
            detections.append(box(340, 260, 30, 30, "head"))
        choice = selector.select(detections, center, center, {"head"}, 1)
        if choice.y is not None:
            ys.append(choice.y)
        kinds.append(choice.kind)

    spread = max(ys) - min(ys)
    check(
        "aim point holds the head through flicker",
        spread <= 6,
        f"y spread {spread}px over {len(ys)} frames",
    )
    check(
        "lock never drops to WAITING",
        kinds.count("WAITING") == 0,
        f"{kinds.count('WAITING')} waiting frames",
    )


def test_small_head_high_on_a_tall_body() -> None:
    """A head can be too small and too far up to match on overlap alone.

    Tall body, small head near the top: the head's IoU with the body falls
    below the matching floor and its centre is further from the body centre
    than the stickiness radius, so neither association rule fires. The head is
    still inside the body, though, and must not break the lock.
    """
    print("\nsmall head high on a tall body")
    cfg = settings(keep_lock=True, aim_head=True, lock_stickiness=40)
    selector = TargetSelector(cfg)
    center = 320

    tall_body = box(340, 340, 40, 160, "body")  # y 260..420
    small_head = box(340, 255, 20, 20, "head")  # 85px above the body centre

    first = selector.select([tall_body, small_head], center, center, {"head"}, 1)
    check("acquires the tall body", first.detection is not None and first.detection.name == "body")

    # Next frame the body is there and the head is inside it, so it must hold.
    second = selector.select(
        [box(340, 340, 40, 160, "body"), box(340, 255, 20, 20, "head")],
        center,
        center,
        {"head"},
        1,
    )
    check("lock survives a head that cannot match on IoU", second.kind == "LOCKED", f"got {second.kind}")

    # And with the head missing for a frame it still holds, aiming at the head.
    third = selector.select([box(340, 340, 40, 160, "body")], center, center, {"head"}, 1)
    check("and still holds when the head box is absent", third.kind == "LOCKED", f"got {third.kind}")
    check(
        "aim point stays up near the head",
        third.y is not None and third.y < 300,
        f"aim_y={third.y}",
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
    test_head_flicker_does_not_move_aim_point()
    test_small_head_high_on_a_tall_body()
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
