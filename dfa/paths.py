"""Filesystem layout for the app, frozen-aware.

Every path is resolved relative to a single root so the packaged exe stays
portable: when frozen, the root is the folder containing the exe, which means
runs/, datasets and config.json travel with the app instead of landing in
PyInstaller's temporary _MEIPASS directory.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path


def app_root() -> Path:
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent.parent


ROOT = app_root()

CONFIG_FILE = ROOT / "config.json"
RUNS_DIR = ROOT / "runs"
LOGS_DIR = ROOT / "logs"
VIDEO_DIR = ROOT / "video"
FRAMES_DIR = ROOT / "battle_images"
DATASET_DIR = ROOT / "my_yolo_dataset"
RAW_DIR = ROOT / "raw_images"

DEFAULT_CLASSES = ["body", "head"]

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VIDEO_EXTENSIONS = {".mp4", ".mkv", ".avi", ".mov", ".flv", ".wmv", ".webm"}


def ensure_dirs() -> None:
    for path in (RUNS_DIR, LOGS_DIR, VIDEO_DIR, FRAMES_DIR, DATASET_DIR):
        path.mkdir(parents=True, exist_ok=True)


def resource_path(*parts: str) -> Path:
    """Locate a bundled read-only asset (icon, etc.).

    PyInstaller unpacks data files into ``sys._MEIPASS`` (``_internal`` in a
    one-folder build), which is not the same directory as the exe. Checking both
    keeps the icon working in source runs and frozen builds.
    """
    bundle = getattr(sys, "_MEIPASS", None)
    if bundle:
        candidate = Path(bundle).joinpath(*parts)
        if candidate.exists():
            return candidate
    return ROOT.joinpath(*parts)


def rel_to_root(path: str | os.PathLike[str]) -> str:
    """Store paths in config.json as root-relative so the folder stays movable."""
    try:
        return Path(path).resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return str(Path(path).resolve())


def resolve(path: str | os.PathLike[str] | None) -> Path:
    if not path:
        return ROOT
    candidate = Path(path)
    if candidate.is_absolute():
        return candidate
    return (ROOT / candidate).resolve()


def find_weights() -> list[Path]:
    """All model artifacts under runs/, newest first."""
    found: list[Path] = []
    if RUNS_DIR.exists():
        for pattern in ("*.pt", "*.onnx", "*.engine"):
            found.extend(RUNS_DIR.rglob(pattern))
    return sorted(found, key=lambda p: p.stat().st_mtime, reverse=True)
