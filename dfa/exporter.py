"""Model export (ONNX / TensorRT engine) via the out-of-process worker."""

from __future__ import annotations

from pathlib import Path

from . import paths
from .runner import Job

EXPORT_FORMATS = {
    "engine": "TensorRT engine (fastest, GPU + TensorRT version locked)",
    "onnx": "ONNX (portable, GPU accelerated through onnxruntime)",
}


def build_payload(
    model_path: str | Path,
    fmt: str = "engine",
    imgsz: int = 640,
    half: bool = True,
    device: int = 0,
    dynamic: bool = False,
    simplify: bool = True,
    workspace: float = 4.0,
) -> dict:
    kwargs = {
        "format": fmt,
        "imgsz": int(imgsz),
        "device": int(device),
        "dynamic": bool(dynamic),
    }
    if fmt == "engine":
        kwargs["half"] = bool(half)
        kwargs["workspace"] = float(workspace)
    if fmt == "onnx":
        kwargs["half"] = bool(half)
        kwargs["simplify"] = bool(simplify)
        kwargs["opset"] = 12
    return {"model": str(paths.resolve(model_path)), "kwargs": kwargs}


def start_export(payload: dict, on_log=None, on_done=None) -> Job:
    job = Job("export", payload, on_log=on_log, on_done=on_done)
    job.start()
    return job
