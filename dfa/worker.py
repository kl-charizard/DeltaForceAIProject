"""Subprocess entry points for training and export.

Both run out-of-process on purpose: ultralytics training owns a CUDA context and
spawns dataloader workers, which does not coexist happily with the live aim loop
inside one interpreter. Running them here keeps the GUI thread free and lets the
user cancel cleanly.

Invoked either as ``python -m dfa.worker train payload.json`` or, in the frozen
exe, ``DeltaForceAI.exe --worker train payload.json``.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

RESULT_PREFIX = "##DFA_RESULT##"
RESULT_FILE_ENV = "DFA_RESULT_FILE"


def _emit(payload: dict) -> None:
    """Report the outcome on stdout, and mirror it to a file when asked.

    The stdout channel is the normal path. In a frozen windowed build the child
    may not have a usable stdout handle, so the parent also reads the file.
    """
    print(RESULT_PREFIX + json.dumps(payload), flush=True)
    target = os.environ.get(RESULT_FILE_ENV)
    if target:
        try:
            Path(target).write_text(json.dumps(payload), encoding="utf-8")
        except OSError:
            pass


def run_train(payload: dict) -> int:
    from ultralytics import YOLO

    kwargs = dict(payload["kwargs"])
    model = YOLO(payload["base_model"])
    try:
        model.train(**kwargs)
    except Exception as exc:  # noqa: BLE001
        _emit({"ok": False, "error": f"{type(exc).__name__}: {exc}"})
        raise
    save_dir = Path(model.trainer.save_dir) if getattr(model, "trainer", None) else None
    best = None
    if save_dir is not None:
        candidate = save_dir / "weights" / "best.pt"
        if candidate.exists():
            best = str(candidate)
    _emit({"ok": True, "save_dir": str(save_dir) if save_dir else "", "best": best or ""})
    return 0


def run_export(payload: dict) -> int:
    from ultralytics import YOLO

    model = YOLO(payload["model"])
    try:
        out = model.export(**payload["kwargs"])
    except Exception as exc:  # noqa: BLE001
        _emit({"ok": False, "error": f"{type(exc).__name__}: {exc}"})
        raise
    _emit({"ok": True, "path": str(out)})
    return 0


def run_validate(payload: dict) -> int:
    from ultralytics import YOLO

    model = YOLO(payload["model"])
    try:
        metrics = model.val(**payload.get("kwargs", {}))
    except Exception as exc:  # noqa: BLE001
        _emit({"ok": False, "error": f"{type(exc).__name__}: {exc}"})
        raise
    box = getattr(metrics, "box", None)
    _emit(
        {
            "ok": True,
            "map50": float(getattr(box, "map50", 0.0)) if box else 0.0,
            "map": float(getattr(box, "map", 0.0)) if box else 0.0,
            "precision": float(getattr(box, "mp", 0.0)) if box else 0.0,
            "recall": float(getattr(box, "mr", 0.0)) if box else 0.0,
        }
    )
    return 0


HANDLERS = {"train": run_train, "export": run_export, "validate": run_validate}


def main(argv: list[str]) -> int:
    if len(argv) < 3:
        print("usage: worker <train|export|validate> <payload.json>", file=sys.stderr)
        return 2
    action = argv[1]
    handler = HANDLERS.get(action)
    if handler is None:
        print(f"unknown action: {action}", file=sys.stderr)
        return 2
    payload = json.loads(Path(argv[2]).read_text(encoding="utf-8"))
    return handler(payload)


if __name__ == "__main__":
    sys.exit(main(sys.argv))
