"""Persisted application settings.

One JSON file next to the exe. Every field has a sane default so a missing or
partially-written config still boots; unknown keys from older versions are kept
on save so downgrading does not wipe them.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields
from typing import Any

from . import paths


@dataclass
class CaptureSettings:
    monitor_index: int = 0
    grab_size: int = 640
    # None => recompute from the monitor every start, so a resolution change
    # never leaves the capture box off-centre again.
    offset_x: int | None = None
    offset_y: int | None = None
    # auto | dxcam | mss. DXGI duplication is ~18x faster than GDI here, and
    # capture - not inference - is what limits the loop, so auto prefers it.
    backend: str = "auto"
    # continuous=True keeps duplication on dxcam's own thread and lets grab()
    # read the newest frame (~0.8 ms). False duplicates on demand in the caller
    # (~1.3 ms) and returns the previous frame when nothing changed, which
    # avoids a background thread competing with inference for CPU.
    continuous: bool = True
    # Cap for continuous mode. 0 = as fast as possible, which measurably starves
    # the inference thread on this machine; ~2x the display rate is a good cap.
    target_fps: int = 240


@dataclass
class AimSettings:
    enabled: bool = True
    trigger_key: str = "right_mouse"
    # hold   - aim only while the key is down
    # toggle - one press latches the assist on, next press releases it
    # latch  - one press latches it on and keeps the lock on the acquired body
    #          (head preferred) every frame until pressed again
    trigger_mode: str = "hold"
    # Track the body that was acquired instead of re-picking the nearest one
    # every frame. Implied by the latch mode.
    keep_lock: bool = True
    # Global panic key: works even when the game window has focus, so the loop
    # can always be stopped without alt-tabbing.
    panic_key: str = "end"
    aim_head: bool = True
    aim_fov: int = 200
    pid_kp: float = 0.60
    pid_ki: float = 0.0
    pid_kd: float = 0.005
    max_step: int = 120
    deadzone: int = 2
    lock_stickiness: int = 40
    lock_tolerance_ms: int = 180
    # Kalman smoothing of the aim point. The detector jitters a few pixels per
    # frame; steering at the raw box makes the crosshair shake.
    smoothing: bool = True
    # 0 = follow every box (twitchy), 1 = trust the motion model (very smooth).
    smooth_strength: float = 0.6
    # Velocity feed-forward. Optional anticipation: the filter already tracks a
    # strafing target with no lag, so this only adds deliberate lead.
    predict_ms: float = 0.0
    # How long to keep predicting through a detection dropout before letting go.
    coast_ms: float = 120.0
    head_offset_ratio: float = 0.6
    body_offset_ratio: float = 0.2
    body_offset_ratio_no_head: float = 0.5
    offset_px_head: int = 0
    offset_px_body: int = 0
    conf_threshold: float = 0.40
    mouse_scale: float = 1.0
    invert_pointer_accel: bool = True


@dataclass
class ModelSettings:
    model_path: str = ""
    backend: str = "auto"  # auto | engine | onnx | pt
    imgsz: int = 640
    half: bool = True


@dataclass
class LabelSettings:
    auto_label_conf: float = 0.35
    auto_label_iou: float = 0.45
    last_dir: str = ""


@dataclass
class TrainSettings:
    base_model: str = "yolov8n.pt"
    epochs: int = 100
    patience: int = 50
    imgsz: int = 640
    batch: int = 16
    workers: int = 4
    device: str = "0"
    run_name: str = "delta_force"
    scale: float = 0.8
    degrees: float = 15.0
    fliplr: float = 0.5
    mosaic: float = 1.0
    mixup: float = 0.1
    amp: bool = True
    resume: bool = False


@dataclass
class DatasetSettings:
    split_ratio: float = 0.9
    seed: int = 1337
    include_backgrounds: bool = True
    crop_mode: str = "full"  # full | center_square
    crop_size: int = 640
    frame_interval: float = 1.0
    max_frames_per_video: int = 0


@dataclass
class UISettings:
    theme: str = "dark"
    preview_fps: int = 20
    show_overlay: bool = True


@dataclass
class AppSettings:
    capture: CaptureSettings = field(default_factory=CaptureSettings)
    aim: AimSettings = field(default_factory=AimSettings)
    model: ModelSettings = field(default_factory=ModelSettings)
    label: LabelSettings = field(default_factory=LabelSettings)
    train: TrainSettings = field(default_factory=TrainSettings)
    dataset: DatasetSettings = field(default_factory=DatasetSettings)
    ui: UISettings = field(default_factory=UISettings)
    classes: list[str] = field(default_factory=lambda: list(paths.DEFAULT_CLASSES))
    _unknown: dict[str, Any] = field(default_factory=dict, repr=False)

    # ---------------------------------------------------------------- persist
    @classmethod
    def load(cls, path=None) -> "AppSettings":
        target = path or paths.CONFIG_FILE
        data: dict[str, Any] = {}
        if target.exists():
            try:
                data = json.loads(target.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError):
                data = {}
        return cls.from_dict(data)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "AppSettings":
        kwargs: dict[str, Any] = {}
        known_sections = {f.name for f in fields(cls)}
        for section in (
            CaptureSettings,
            AimSettings,
            ModelSettings,
            LabelSettings,
            TrainSettings,
            DatasetSettings,
            UISettings,
        ):
            name = _section_name(section)
            raw = data.get(name)
            if isinstance(raw, dict):
                valid = {f.name: f.type for f in fields(section)}
                clean = {k: v for k, v in raw.items() if k in valid}
                kwargs[name] = section(**clean)
        if isinstance(data.get("classes"), list) and data["classes"]:
            kwargs["classes"] = [str(c) for c in data["classes"]]
        settings = cls(**kwargs)
        settings._unknown = {k: v for k, v in data.items() if k not in known_sections}
        return settings

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {}
        for section in (
            CaptureSettings,
            AimSettings,
            ModelSettings,
            LabelSettings,
            TrainSettings,
            DatasetSettings,
            UISettings,
        ):
            name = _section_name(section)
            data[name] = asdict(getattr(self, name))
        data["classes"] = list(self.classes)
        data.update(self._unknown)
        return data

    def save(self, path=None) -> None:
        target = path or paths.CONFIG_FILE
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(target)


_SECTION_NAMES = {
    "CaptureSettings": "capture",
    "AimSettings": "aim",
    "ModelSettings": "model",
    "LabelSettings": "label",
    "TrainSettings": "train",
    "DatasetSettings": "dataset",
    "UISettings": "ui",
}


def _section_name(cls: type) -> str:
    return _SECTION_NAMES[cls.__name__]
