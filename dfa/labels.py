"""YOLO label file IO."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from . import paths


@dataclass
class Box:
    cls: int
    cx: float  # normalised 0..1
    cy: float
    w: float
    h: float

    def to_xyxy(self, width: int, height: int) -> tuple[int, int, int, int]:
        x1 = int((self.cx - self.w / 2) * width)
        y1 = int((self.cy - self.h / 2) * height)
        x2 = int((self.cx + self.w / 2) * width)
        y2 = int((self.cy + self.h / 2) * height)
        return x1, y1, x2, y2

    @classmethod
    def from_xyxy(
        cls, class_id: int, x1: float, y1: float, x2: float, y2: float, width: int, height: int
    ) -> "Box":
        width = max(1, width)
        height = max(1, height)
        x1, x2 = sorted((max(0.0, x1), min(float(width), x2)))
        y1, y2 = sorted((max(0.0, y1), min(float(height), y2)))
        return cls(
            cls=int(class_id),
            cx=((x1 + x2) / 2) / width,
            cy=((y1 + y2) / 2) / height,
            w=max(0.0, (x2 - x1)) / width,
            h=max(0.0, (y2 - y1)) / height,
        )

    def line(self) -> str:
        return f"{self.cls} {self.cx:.6f} {self.cy:.6f} {self.w:.6f} {self.h:.6f}"


def label_path_for(image_path: Path, labels_dir: Path | None = None) -> Path:
    directory = labels_dir if labels_dir is not None else image_path.parent
    return directory / f"{image_path.stem}.txt"


def read_labels(image_path: Path, labels_dir: Path | None = None) -> list[Box]:
    target = label_path_for(image_path, labels_dir)
    if not target.exists():
        return []
    boxes: list[Box] = []
    for raw in target.read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = raw.split()
        if len(parts) < 5:
            continue
        try:
            boxes.append(Box(int(float(parts[0])), *(float(v) for v in parts[1:5])))
        except ValueError:
            continue
    return boxes


def write_labels(image_path: Path, boxes: list[Box], labels_dir: Path | None = None) -> Path:
    target = label_path_for(image_path, labels_dir)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("\n".join(box.line() for box in boxes), encoding="utf-8")
    return target


def count_labelled(directory: Path, labels_dir: Path | None = None) -> tuple[int, int]:
    """(images, images with at least one box)."""
    images = [p for p in directory.iterdir() if p.suffix.lower() in paths.IMAGE_EXTENSIONS] if directory.exists() else []
    labelled = sum(1 for image in images if read_labels(image, labels_dir))
    return len(images), labelled


def read_image(image_path: Path):
    """cv2.imread fails on non-ASCII paths on Windows; go through numpy instead."""
    import cv2
    import numpy as np

    try:
        buffer = np.fromfile(str(image_path), dtype=np.uint8)
        if buffer.size == 0:
            return None
        return cv2.imdecode(buffer, cv2.IMREAD_COLOR)
    except (OSError, ValueError):
        return None


def write_image(image_path: Path, frame) -> bool:
    import cv2

    suffix = image_path.suffix.lower() or ".jpg"
    params = [int(cv2.IMWRITE_JPEG_QUALITY), 95] if suffix in {".jpg", ".jpeg"} else []
    ok, buffer = cv2.imencode(suffix, frame, params)
    if not ok:
        return False
    image_path.parent.mkdir(parents=True, exist_ok=True)
    buffer.tofile(str(image_path))
    return True
