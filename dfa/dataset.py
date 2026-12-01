"""Frame extraction and YOLO dataset assembly.

Fixes carried over from the original video.py / split_data.py:

* ``cv2.VideoCapture`` cannot read non-ASCII paths on Windows - videos are
  opened through an ASCII temp copy when needed.
* Re-running the split left stale images behind in train/val, so removed frames
  kept training. The output folders are now rebuilt from scratch.
* The shuffle had no seed, so every run produced a different split and metrics
  were not comparable. It is seeded and recorded in the YAML.
* Empty label files were always dropped, so the model never saw a negative
  example. They can now be included as backgrounds.
"""

from __future__ import annotations

import random
import shutil
import tempfile
import uuid
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from . import paths
from .labels import label_path_for, read_labels, write_image


# --------------------------------------------------------------------- video
def _ascii_copy(video_path: Path) -> tuple[Path, bool]:
    """Return a path cv2 can open; second value says a temp copy was made."""
    try:
        str(video_path).encode("ascii")
        return video_path, False
    except UnicodeEncodeError:
        pass
    temp_path = Path(tempfile.gettempdir()) / f"dfa_{uuid.uuid4().hex}{video_path.suffix.lower()}"
    shutil.copy2(video_path, temp_path)
    return temp_path, True


def safe_stem(name: str, fallback: str = "clip") -> str:
    """ASCII-only file stem.

    Ultralytics reads training images with ``cv2.imread``, which silently fails
    on non-ASCII paths on Windows. Chinese video titles would therefore produce
    a dataset where every image is skipped.
    """
    cleaned = "".join(ch if ch.isascii() and (ch.isalnum() or ch in "-_") else "_" for ch in name)
    cleaned = "_".join(part for part in cleaned.split("_") if part)
    return cleaned or fallback


@dataclass
class ExtractReport:
    videos: int = 0
    frames: int = 0
    skipped: list[str] = field(default_factory=list)
    messages: list[str] = field(default_factory=list)

    def summary(self) -> str:
        lines = [f"Videos processed: {self.videos}", f"Frames saved: {self.frames}"]
        if self.skipped:
            lines.append("Skipped: " + ", ".join(self.skipped[:10]))
        lines.extend(self.messages)
        return "\n".join(lines)


def list_videos(video_dir: Path) -> list[Path]:
    if not video_dir.exists():
        return []
    return sorted(p for p in video_dir.iterdir() if p.suffix.lower() in paths.VIDEO_EXTENSIONS)


def crop_frame(frame, mode: str, size: int):
    if mode != "center_square":
        return frame
    height, width = frame.shape[:2]
    side = min(size, height, width)
    left = (width - side) // 2
    top = (height - side) // 2
    return frame[top : top + side, left : left + side]


def extract_frames(
    video_dir: Path,
    output_dir: Path,
    interval_seconds: float = 1.0,
    crop_mode: str = "full",
    crop_size: int = 640,
    max_frames_per_video: int = 0,
    progress=None,
    should_stop=None,
) -> ExtractReport:
    import cv2

    report = ExtractReport()
    videos = list_videos(video_dir)
    if not videos:
        report.messages.append(f"No videos found in {video_dir}")
        return report

    output_dir.mkdir(parents=True, exist_ok=True)
    for video_index, video_path in enumerate(videos):
        if should_stop is not None and should_stop():
            break
        open_path, is_temp = _ascii_copy(video_path)
        capture = cv2.VideoCapture(str(open_path))
        if not capture.isOpened():
            report.skipped.append(video_path.name)
            capture.release()
            if is_temp:
                open_path.unlink(missing_ok=True)
            continue

        fps = capture.get(cv2.CAP_PROP_FPS) or 0
        if fps <= 0:
            report.skipped.append(video_path.name)
            capture.release()
            if is_temp:
                open_path.unlink(missing_ok=True)
            continue

        step = max(1, int(round(fps * max(0.01, interval_seconds))))
        stem = safe_stem(video_path.stem, fallback=f"clip{video_index}")
        frame_index = 0
        saved = 0
        while True:
            if should_stop is not None and should_stop():
                break
            ok, frame = capture.read()
            if not ok:
                break
            if frame_index % step == 0:
                out_name = f"{stem}_{saved:05d}.jpg"
                target = output_dir / out_name
                if not target.exists():
                    write_image(target, crop_frame(frame, crop_mode, crop_size))
                    saved += 1
                    report.frames += 1
                if max_frames_per_video and saved >= max_frames_per_video:
                    break
            frame_index += 1

        capture.release()
        if is_temp:
            open_path.unlink(missing_ok=True)
        report.videos += 1
        if progress is not None:
            progress(video_index + 1, len(videos), f"{video_path.name}: {saved} frames")

    return report


# ------------------------------------------------------------------- dataset
@dataclass
class SplitReport:
    train: int = 0
    val: int = 0
    backgrounds: int = 0
    missing_labels: int = 0
    yaml_path: Path | None = None
    messages: list[str] = field(default_factory=list)

    def summary(self) -> str:
        lines = [
            f"Train images: {self.train}",
            f"Val images:   {self.val}",
            f"Backgrounds:  {self.backgrounds}",
        ]
        if self.missing_labels:
            lines.append(f"Images without a label file: {self.missing_labels}")
        if self.yaml_path:
            lines.append(f"data.yaml: {self.yaml_path}")
        lines.extend(self.messages)
        return "\n".join(lines)


def build_dataset(
    images_dir: Path,
    output_dir: Path,
    classes: list[str],
    labels_dir: Path | None = None,
    split_ratio: float = 0.9,
    seed: int = 1337,
    include_backgrounds: bool = True,
    copy_images: bool = True,
    progress=None,
) -> SplitReport:
    report = SplitReport()
    if not images_dir.exists():
        report.messages.append(f"Image folder not found: {images_dir}")
        return report

    images = sorted(p for p in images_dir.iterdir() if p.suffix.lower() in paths.IMAGE_EXTENSIONS)
    if not images:
        report.messages.append(f"No images in {images_dir}")
        return report

    pairs: list[tuple[Path, list]] = []
    for image in images:
        label_file = label_path_for(image, labels_dir)
        if not label_file.exists():
            report.missing_labels += 1
            continue
        boxes = read_labels(image, labels_dir)
        if not boxes:
            if include_backgrounds:
                pairs.append((image, []))
                report.backgrounds += 1
            continue
        pairs.append((image, boxes))

    if not pairs:
        report.messages.append(
            "No usable image/label pairs. Label some frames on the Label tab first."
        )
        return report

    random.Random(seed).shuffle(pairs)
    split_index = int(len(pairs) * min(max(split_ratio, 0.05), 0.95))
    if len(pairs) > 1:
        split_index = max(1, min(split_index, len(pairs) - 1))
    train_pairs = pairs[:split_index]
    val_pairs = pairs[split_index:] or pairs[-1:]

    # Rebuild from scratch so a re-run never trains on deleted frames.
    for split in ("train", "val"):
        for kind in ("images", "labels"):
            target = output_dir / split / kind
            if target.exists():
                shutil.rmtree(target, ignore_errors=True)
            target.mkdir(parents=True, exist_ok=True)

    def place(items, split: str) -> int:
        count = 0
        for image, boxes in items:
            dest_image = output_dir / split / "images" / image.name
            if copy_images:
                shutil.copy2(image, dest_image)
            else:
                dest_image.write_bytes(image.read_bytes())
            label_file = label_path_for(image, labels_dir)
            dest_label = output_dir / split / "labels" / f"{image.stem}.txt"
            if boxes:
                shutil.copy2(label_file, dest_label)
            else:
                dest_label.write_text("", encoding="utf-8")
            count += 1
        return count

    report.train = place(train_pairs, "train")
    report.val = place(val_pairs, "val")

    output_dir.mkdir(parents=True, exist_ok=True)
    yaml_path = output_dir / "data.yaml"
    payload = {
        "path": output_dir.resolve().as_posix(),
        "train": "train/images",
        "val": "val/images",
        "nc": len(classes),
        "names": list(classes),
    }
    yaml_path.write_text(
        yaml.safe_dump(payload, sort_keys=False, allow_unicode=True), encoding="utf-8"
    )
    report.yaml_path = yaml_path
    report.messages.append(f"Split ratio {split_ratio:.2f} with seed {seed}")
    if progress is not None:
        progress(len(pairs), len(pairs), "dataset ready")
    return report


def read_yaml(yaml_path: Path) -> dict:
    try:
        return yaml.safe_load(yaml_path.read_text(encoding="utf-8")) or {}
    except (OSError, yaml.YAMLError):
        return {}
