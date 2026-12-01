"""Model loading and inference with automatic backend fallback.

The original main.py hard-pointed at a ``.engine`` file and died with
``ModuleNotFoundError: tensorrt``. Here the backend is negotiated: the requested
one is tried first, and a failure degrades to the next supported format instead
of crashing the app. TensorRT engines are also version- and GPU-locked, so a
stale ``.engine`` shipped from another machine falls back cleanly.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from . import paths

BACKEND_ORDER = ("engine", "onnx", "pt")
BACKEND_SUFFIX = {"engine": ".engine", "onnx": ".onnx", "pt": ".pt"}


class DetectorError(RuntimeError):
    pass


@dataclass(frozen=True)
class Detection:
    x1: int
    y1: int
    x2: int
    y2: int
    conf: float
    cls: int
    name: str

    @property
    def width(self) -> int:
        return self.x2 - self.x1

    @property
    def height(self) -> int:
        return self.y2 - self.y1

    @property
    def cx(self) -> int:
        return (self.x1 + self.x2) // 2


def _supports_quantize() -> bool:
    """ultralytics 8.4 replaced the `half` kwarg with `quantize`."""
    try:
        from ultralytics.cfg import DEFAULT_CFG_DICT

        return "quantize" in DEFAULT_CFG_DICT
    except Exception:
        return False


def tensorrt_available() -> bool:
    try:
        import tensorrt  # noqa: F401

        return True
    except Exception:
        return False


def onnxruntime_available() -> bool:
    try:
        import onnxruntime  # noqa: F401

        return True
    except Exception:
        return False


def backend_usable(backend: str) -> tuple[bool, str]:
    if backend == "engine":
        if not tensorrt_available():
            return False, "tensorrt is not installed"
        return True, ""
    if backend == "onnx":
        if not onnxruntime_available():
            return False, "onnxruntime is not installed"
        return True, ""
    return True, ""


_PROFILE_PATCHED = False


def _patch_profile_sync() -> bool:
    """Stop ultralytics timing its own stages with a full CUDA sync.

    ``predict`` wraps preprocess, inference and postprocess in
    ``ultralytics.utils.ops.Profile``, and ``Profile.time()`` calls
    ``torch.cuda.synchronize()`` on both enter and exit. The predictor builds
    those three profilers fresh inside every ``stream_inference`` call, so this
    costs six device synchronisations per frame. Measured here that is ~1.4 ms
    of a ~5 ms call, and it is pure stall: it forces the CPU to wait for the
    GPU three extra times per frame, which is exactly what keeps the GPU idle.

    The timings are only used for ultralytics' own "speed: x ms" log line, so
    dropping the synchronisation costs nothing we read. Guarded because the
    attribute is private to ultralytics and could move between versions.
    """
    global _PROFILE_PATCHED
    if _PROFILE_PATCHED:
        return True
    try:
        from ultralytics.utils import ops as ul_ops
    except Exception:
        return False
    profile_cls = getattr(ul_ops, "Profile", None)
    if profile_cls is None or not hasattr(profile_cls, "time"):
        return False
    try:
        original_init = profile_cls.__init__

        def __init__(self, t: float = 0.0, device=None):  # noqa: N807 - matching ultralytics' signature
            original_init(self, t, device)
            self.accelerator = None

        profile_cls.__init__ = __init__
    except Exception:
        return False
    _PROFILE_PATCHED = True
    return True


def pick_model(explicit: str | None, backend: str) -> Path | None:
    """Best available weight file: explicit path, else newest artifact."""
    if explicit:
        candidate = paths.resolve(explicit)
        if candidate.exists():
            return candidate
    available = paths.find_weights()
    if not available:
        return None
    order: Iterable[str] = BACKEND_ORDER if backend == "auto" else (backend,)
    for wanted in order:
        suffix = BACKEND_SUFFIX[wanted]
        for candidate in available:  # already newest-first
            if candidate.suffix == suffix:
                ok, _ = backend_usable(wanted)
                if ok:
                    return candidate
    return available[0]


class Detector:
    def __init__(
        self,
        model_path: str | Path | None = None,
        backend: str = "auto",
        imgsz: int = 640,
        half: bool = True,
        conf: float = 0.4,
        device: int | str | None = None,
    ) -> None:
        self.imgsz = int(imgsz)
        self.half = bool(half)
        self.conf = float(conf)
        self.device = device
        self.requested_backend = backend
        self.backend = ""
        self.fallbacks: list[str] = []
        self._model: Any = None
        self._kwargs: dict[str, Any] | None = None
        self._quantize = _supports_quantize()
        self.path = self._resolve(backend, model_path)
        self._load()

    # ------------------------------------------------------------------ setup
    def _resolve(self, backend: str, model_path: str | Path | None) -> Path:
        if model_path:
            resolved = paths.resolve(model_path)
            if resolved.exists():
                return resolved
            raise DetectorError(f"Model not found: {resolved}")
        picked = pick_model(None, backend)
        if picked is None:
            raise DetectorError(
                "No model found. Train one on the Train tab, or drop a .pt/.onnx "
                "file into the runs/ folder."
            )
        return picked

    def _load(self) -> None:
        from ultralytics import YOLO

        suffix = self.path.suffix.lower()
        inferred = {v: k for k, v in BACKEND_SUFFIX.items()}.get(suffix, "pt")
        order = [inferred]
        if self.requested_backend == "auto":
            order += [b for b in BACKEND_ORDER if b != inferred]

        errors: list[str] = []
        for backend in order:
            ok, reason = backend_usable(backend)
            if not ok:
                errors.append(f"{backend}: {reason}")
                continue
            try:
                self._model = YOLO(str(self.path), task="detect")
                self.backend = backend
                self._warmup()
                if errors:
                    self.fallbacks = errors
                return
            except Exception as exc:  # noqa: BLE001 - any backend failure degrades
                errors.append(f"{backend}: {type(exc).__name__}: {exc}")
                self._model = None

        if inferred == "engine" or self.requested_backend == "engine":
            errors.append(
                "TensorRT engines are locked to the TensorRT version and GPU that "
                "built them - re-export this model on this PC."
            )
        raise DetectorError("Could not load model.\n" + "\n".join(errors))

    def _warmup(self) -> None:
        blank = np.zeros((self.imgsz, self.imgsz, 3), dtype=np.uint8)
        self.detect(blank)
        self._drop_profiler_syncs()

    def _drop_profiler_syncs(self) -> None:
        _patch_profile_sync()

    # -------------------------------------------------------------- inference
    def _predict_kwargs(self) -> dict[str, Any]:
        # Rebuilt once: predict() copies whatever it is given, and at these
        # frame rates the dict construction showed up in the profile.
        if self._kwargs is None:
            kwargs: dict[str, Any] = {
                "imgsz": self.imgsz,
                "conf": self.conf,
                "verbose": False,
            }
            if self.device is not None:
                kwargs["device"] = self.device
            if self._quantize:
                kwargs["quantize"] = 16 if self.half else 32
            else:
                kwargs["half"] = self.half
            self._kwargs = kwargs
        return self._kwargs

    def detect(self, frame: np.ndarray) -> list[Detection]:
        if self._model is None:
            return []
        results = self._model.predict(frame, **self._predict_kwargs())
        names = getattr(self._model, "names", {}) or {}
        detections: list[Detection] = []
        for result in results:
            boxes = result.boxes
            if boxes is None:
                continue
            # One device-to-host copy. Reading xyxy/conf/cls separately issued
            # three, and each one stalls on the GPU.
            data = boxes.data.cpu().numpy()
            for x1, y1, x2, y2, conf, cls in data:
                cls = int(cls)
                detections.append(
                    Detection(
                        x1=int(x1),
                        y1=int(y1),
                        x2=int(x2),
                        y2=int(y2),
                        conf=float(conf),
                        cls=int(cls),
                        name=str(names.get(int(cls), str(cls))),
                    )
                )
        return detections

    def class_names(self) -> dict[int, str]:
        names = getattr(self._model, "names", None) or {}
        return {int(k): str(v) for k, v in names.items()}

    def describe(self) -> str:
        bits = [self.path.name, self.backend.upper(), f"{self.imgsz}px"]
        if self.fallbacks:
            bits.append("fallback: " + "; ".join(self.fallbacks))
        return " | ".join(bits)

    def benchmark(self, runs: int = 20) -> float:
        """Median inference latency in milliseconds."""
        import time

        blank = np.zeros((self.imgsz, self.imgsz, 3), dtype=np.uint8)
        timings: list[float] = []
        for _ in range(max(1, runs)):
            start = time.perf_counter()
            self.detect(blank)
            timings.append((time.perf_counter() - start) * 1000.0)
        timings.sort()
        return timings[len(timings) // 2]
