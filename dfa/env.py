"""Environment probes used by the GUI to pick sane defaults."""

from __future__ import annotations

import platform
from dataclasses import dataclass


@dataclass(frozen=True)
class GpuInfo:
    index: int
    name: str
    vram_gb: float
    capability: str

    @property
    def label(self) -> str:
        return f"{self.index}: {self.name} ({self.vram_gb:.0f} GB, sm_{self.capability.replace('.', '')})"


def list_gpus() -> list[GpuInfo]:
    try:
        import torch

        if not torch.cuda.is_available():
            return []
        gpus = []
        for index in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(index)
            gpus.append(
                GpuInfo(
                    index=index,
                    name=props.name,
                    vram_gb=props.total_memory / (1024**3),
                    capability=f"{props.major}.{props.minor}",
                )
            )
        return gpus
    except Exception:
        return []


def recommended_batch(vram_gb: float, imgsz: int = 640) -> int:
    """Rough ultralytics batch sizing for yolov8n at a given resolution."""
    if vram_gb <= 0:
        return 4
    scale = (imgsz / 640) ** 2
    budget = vram_gb * 1.6
    batch = int(budget / max(scale, 0.25))
    for candidate in (64, 48, 32, 24, 16, 12, 8, 4):
        if batch >= candidate:
            return candidate
    return 4


def version_report() -> dict[str, str]:
    report = {
        "Python": platform.python_version(),
        "OS": f"{platform.system()} {platform.release()}",
    }
    try:
        import torch

        report["PyTorch"] = torch.__version__
        report["CUDA"] = torch.version.cuda or "cpu build"
    except Exception:
        report["PyTorch"] = "missing"
    for name, module in (("ultralytics", "ultralytics"), ("TensorRT", "tensorrt"), ("onnxruntime", "onnxruntime")):
        try:
            mod = __import__(module)
            report[name] = getattr(mod, "__version__", "installed")
        except Exception:
            report[name] = "not installed"
    try:
        import mss

        report["mss"] = getattr(mss, "__version__", "installed")
    except Exception:
        report["mss"] = "not installed"
    try:
        import cv2

        report["OpenCV"] = cv2.__version__
    except Exception:
        report["OpenCV"] = "not installed"
    return report
