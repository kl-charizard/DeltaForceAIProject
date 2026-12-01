"""Training orchestration: payload building, run directory bookkeeping, progress."""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path

from . import paths
from .runner import Job, JobResult
from .settings import TrainSettings


@dataclass
class TrainProgress:
    epoch: int = 0
    epochs: int = 0
    map50: float = 0.0
    map50_95: float = 0.0
    precision: float = 0.0
    recall: float = 0.0
    box_loss: float = 0.0
    cls_loss: float = 0.0

    @property
    def fraction(self) -> float:
        if self.epochs <= 0:
            return 0.0
        return min(1.0, self.epoch / self.epochs)


def resolve_base_model(name: str) -> str:
    """Prefer a local checkpoint so training works offline."""
    candidate = paths.resolve(name)
    if candidate.exists():
        return str(candidate)
    local = paths.ROOT / Path(name).name
    if local.exists():
        return str(local)
    return name


def build_payload(settings: TrainSettings, data_yaml: Path, run_name: str, resume: bool = False) -> dict:
    project_dir = paths.RUNS_DIR / "detect"
    project_dir.mkdir(parents=True, exist_ok=True)
    kwargs = {
        "data": str(data_yaml),
        "epochs": int(settings.epochs),
        "patience": int(settings.patience),
        "imgsz": int(settings.imgsz),
        "batch": int(settings.batch),
        "workers": int(settings.workers),
        "device": str(settings.device),
        "project": str(project_dir),
        "name": run_name,
        "exist_ok": True,
        "scale": float(settings.scale),
        "degrees": float(settings.degrees),
        "fliplr": float(settings.fliplr),
        "mosaic": float(settings.mosaic),
        "mixup": float(settings.mixup),
        "amp": bool(settings.amp),
        "resume": bool(resume or settings.resume),
        "plots": True,
        "val": True,
    }
    return {"base_model": resolve_base_model(settings.base_model), "kwargs": kwargs}


@dataclass
class TrainRun:
    run_dir: Path
    job: Job
    settings: TrainSettings
    progress: TrainProgress = field(default_factory=TrainProgress)
    _last_rows: int = 0

    @property
    def results_csv(self) -> Path:
        return self.run_dir / "results.csv"

    @property
    def best_weights(self) -> Path:
        return self.run_dir / "weights" / "best.pt"

    def poll(self) -> TrainProgress:
        """Read results.csv so the UI can show live metrics."""
        csv_path = self.results_csv
        if not csv_path.exists():
            return self.progress
        try:
            with csv_path.open("r", encoding="utf-8", newline="") as handle:
                rows = list(csv.DictReader(handle))
        except (OSError, csv.Error):
            return self.progress
        if not rows:
            return self.progress
        last = rows[-1]
        self.progress.epoch = len(rows)
        self.progress.epochs = int(self.settings.epochs)
        self.progress.map50 = _to_float(last.get("metrics/mAP50(B)"))
        self.progress.map50_95 = _to_float(last.get("metrics/mAP50-95(B)"))
        self.progress.precision = _to_float(last.get("metrics/precision(B)"))
        self.progress.recall = _to_float(last.get("metrics/recall(B)"))
        self.progress.box_loss = _to_float(last.get("train/box_loss"))
        self.progress.cls_loss = _to_float(last.get("train/cls_loss"))
        self._last_rows = len(rows)
        return self.progress


def _to_float(value) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def start_training(
    settings: TrainSettings,
    data_yaml: Path,
    run_name: str,
    on_log=None,
    on_done=None,
    resume: bool = False,
) -> TrainRun:
    payload = build_payload(settings, data_yaml, run_name, resume=resume)
    run_dir = Path(payload["kwargs"]["project"]) / run_name
    job = Job("train", payload, on_log=on_log, on_done=on_done)
    job.start()
    return TrainRun(run_dir=run_dir, job=job, settings=settings)


def list_runs() -> list[Path]:
    """Every completed training run, newest first."""
    detect_dir = paths.RUNS_DIR / "detect"
    if not detect_dir.exists():
        return []
    runs = [p for p in detect_dir.iterdir() if p.is_dir() and (p / "weights").exists()]
    return sorted(runs, key=lambda p: p.stat().st_mtime, reverse=True)


def summarize_run(run_dir: Path) -> dict:
    info: dict = {"name": run_dir.name, "best": "", "map50": 0.0, "epochs": 0}
    best = run_dir / "weights" / "best.pt"
    if best.exists():
        info["best"] = str(best)
    csv_path = run_dir / "results.csv"
    if csv_path.exists():
        try:
            with csv_path.open("r", encoding="utf-8", newline="") as handle:
                rows = list(csv.DictReader(handle))
            if rows:
                info["epochs"] = len(rows)
                info["map50"] = _to_float(rows[-1].get("metrics/mAP50(B)"))
        except (OSError, csv.Error):
            pass
    return info
