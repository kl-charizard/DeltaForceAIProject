"""Verify the frozen exe works as a Job worker (the Train tab's subprocess path)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EXE = ROOT / "dist" / "DeltaForceAI" / "DeltaForceAI.exe"
APP = EXE.parent


def main() -> int:
    if not EXE.exists():
        print(f"missing exe: {EXE}")
        return 1

    dataset = APP / "my_yolo_dataset" / "data.yaml"
    if not dataset.exists():
        print(f"missing dataset: {dataset}")
        return 1

    payload = {
        "base_model": str(ROOT / "yolov8n.pt"),
        "kwargs": {
            "data": str(dataset),
            "epochs": 1,
            "imgsz": 320,
            "batch": 4,
            "workers": 2,
            "device": "0",
            "project": str(APP / "runs" / "detect"),
            "name": "job_test",
            "exist_ok": True,
            "val": False,
            "plots": False,
        },
    }

    handle, name = tempfile.mkstemp(prefix="dfa_job_", suffix=".json")
    os.close(handle)
    payload_path = Path(name)
    payload_path.write_text(json.dumps(payload), encoding="utf-8")
    result_path = payload_path.with_suffix(".result.json")

    env = dict(os.environ)
    env["DFA_RESULT_FILE"] = str(result_path)
    env["PYTHONUNBUFFERED"] = "1"

    print(f"launching {EXE.name} --worker train ...")
    process = subprocess.Popen(
        [str(EXE), "--worker", "train", str(payload_path)],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        stdin=subprocess.DEVNULL,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
    )
    captured, _ = process.communicate(timeout=900)
    result_channels = []

    if "##DFA_RESULT##" in (captured or ""):
        result_channels.append("stdout")

    file_data = None
    if result_path.exists():
        file_data = json.loads(result_path.read_text(encoding="utf-8"))
        result_channels.append("file")

    print(f"returncode      : {process.returncode}")
    print(f"result channels : {result_channels or 'NONE'}")
    print(f"result payload  : {file_data}")
    print(f"stdout lines    : {len((captured or '').splitlines())}")

    weights = APP / "runs" / "detect" / "job_test" / "weights"
    produced = sorted(p.name for p in weights.glob("*.pt")) if weights.exists() else []
    print(f"weights written : {produced or 'none'}")

    payload_path.unlink(missing_ok=True)
    result_path.unlink(missing_ok=True)

    ok = bool(result_channels) and (file_data or {}).get("ok") and produced
    print("VERDICT:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
