"""Dataset tab: extract frames from videos, then build a YOLO train/val split."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QThread, Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QProgressBar,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from dfa import paths
from dfa.dataset import build_dataset, extract_frames, list_videos
from dfa.labels import count_labelled
from dfa.settings import AppSettings

from ..widgets import LogView, button, hint, pick_folder, row, title


class _ExtractWorker(QThread):
    progress = Signal(int, int, str)
    finished_report = Signal(object)

    def __init__(self, video_dir: Path, out_dir: Path, interval: float, crop_mode: str, crop_size: int, max_frames: int) -> None:
        super().__init__()
        self._args = (video_dir, out_dir, interval, crop_mode, crop_size, max_frames)
        self._stop = False

    def stop(self) -> None:
        self._stop = True

    def run(self) -> None:
        video_dir, out_dir, interval, crop_mode, crop_size, max_frames = self._args
        report = extract_frames(
            video_dir,
            out_dir,
            interval_seconds=interval,
            crop_mode=crop_mode,
            crop_size=crop_size,
            max_frames_per_video=max_frames,
            progress=lambda done, total, name: self.progress.emit(done, total, name),
            should_stop=lambda: self._stop,
        )
        self.finished_report.emit(report)


class DatasetTab(QWidget):
    status = Signal(str)
    datasetReady = Signal(str)

    def __init__(self, settings: AppSettings, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.settings = settings
        self._worker: _ExtractWorker | None = None

        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(10)
        layout.addWidget(title("Dataset builder"))
        layout.addWidget(
            hint("Record gameplay, drop the videos in the video folder, extract frames, label them, then build the split.")
        )

        layout.addWidget(self._build_extract_group())
        layout.addWidget(self._build_split_group())

        self.log = LogView(max_lines=800)
        layout.addWidget(self.log, 1)

    # ------------------------------------------------------------------ build
    def _build_extract_group(self) -> QWidget:
        group = QGroupBox("1. Extract frames from videos")
        outer = QVBoxLayout(group)

        self.video_dir = QLineEdit(str(paths.VIDEO_DIR))
        self.frames_dir = QLineEdit(str(paths.FRAMES_DIR))
        outer.addLayout(self._path_row("Video folder", self.video_dir, "Choose video folder"))
        outer.addLayout(self._path_row("Frames folder", self.frames_dir, "Choose frames output folder"))

        form = QFormLayout()
        self.interval = QDoubleSpinBox()
        self.interval.setRange(0.05, 60.0)
        self.interval.setSingleStep(0.25)
        self.interval.setValue(self.settings.dataset.frame_interval)
        self.interval.setSuffix(" s")
        self.interval.valueChanged.connect(lambda v: setattr(self.settings.dataset, "frame_interval", float(v)))
        form.addRow("Save one frame every", self.interval)

        self.crop_mode = QComboBox()
        self.crop_mode.addItem("Full frame (recommended)", "full")
        self.crop_mode.addItem("Center square crop (matches the aim window)", "center_square")
        self.crop_mode.currentIndexChanged.connect(
            lambda: setattr(self.settings.dataset, "crop_mode", self.crop_mode.currentData())
        )
        form.addRow("Crop mode", self.crop_mode)

        self.crop_size = QSpinBox()
        self.crop_size.setRange(160, 1920)
        self.crop_size.setSingleStep(32)
        self.crop_size.setValue(self.settings.dataset.crop_size)
        self.crop_size.valueChanged.connect(lambda v: setattr(self.settings.dataset, "crop_size", int(v)))
        form.addRow("Crop size", self.crop_size)

        self.max_frames = QSpinBox()
        self.max_frames.setRange(0, 100000)
        self.max_frames.setValue(self.settings.dataset.max_frames_per_video)
        self.max_frames.setSpecialValueText("unlimited")
        self.max_frames.valueChanged.connect(lambda v: setattr(self.settings.dataset, "max_frames_per_video", int(v)))
        form.addRow("Max frames per video", self.max_frames)
        outer.addLayout(form)

        outer.addWidget(
            hint("Center-square cropping makes training frames look exactly like the 640x640 window the aim assist sees.")
        )

        controls = QHBoxLayout()
        self.extract_btn = button("Extract frames", primary=True, on_click=self.start_extract)
        self.cancel_btn = button("Cancel", danger=True, on_click=self.cancel_extract)
        self.cancel_btn.setEnabled(False)
        controls.addWidget(self.extract_btn)
        controls.addWidget(self.cancel_btn)
        controls.addStretch(1)
        outer.addLayout(controls)

        self.extract_progress = QProgressBar()
        self.extract_progress.setVisible(False)
        outer.addWidget(self.extract_progress)
        return group

    def _build_split_group(self) -> QWidget:
        group = QGroupBox("2. Build train / val split")
        outer = QVBoxLayout(group)

        self.images_dir = QLineEdit(str(paths.FRAMES_DIR))
        self.output_dir = QLineEdit(str(paths.DATASET_DIR))
        outer.addLayout(self._path_row("Labelled images", self.images_dir, "Choose labelled image folder"))
        outer.addLayout(self._path_row("Dataset output", self.output_dir, "Choose dataset output folder"))

        form = QFormLayout()
        self.split_ratio = QDoubleSpinBox()
        self.split_ratio.setRange(0.5, 0.95)
        self.split_ratio.setSingleStep(0.05)
        self.split_ratio.setValue(self.settings.dataset.split_ratio)
        self.split_ratio.valueChanged.connect(lambda v: setattr(self.settings.dataset, "split_ratio", float(v)))
        form.addRow("Train ratio", self.split_ratio)

        self.seed = QSpinBox()
        self.seed.setRange(0, 999999)
        self.seed.setValue(self.settings.dataset.seed)
        self.seed.valueChanged.connect(lambda v: setattr(self.settings.dataset, "seed", int(v)))
        form.addRow("Shuffle seed", self.seed)

        self.include_bg = QCheckBox("Include images with no boxes as background samples")
        self.include_bg.setChecked(self.settings.dataset.include_backgrounds)
        self.include_bg.toggled.connect(lambda v: setattr(self.settings.dataset, "include_backgrounds", bool(v)))
        form.addRow("", self.include_bg)
        outer.addLayout(form)

        self.stats_label = hint("No folder scanned yet.")
        outer.addWidget(self.stats_label)

        controls = QHBoxLayout()
        controls.addWidget(button("Scan folder", on_click=self.scan_folder))
        controls.addWidget(button("Build dataset", primary=True, on_click=self.build))
        controls.addStretch(1)
        outer.addLayout(controls)
        return group

    def _path_row(self, label: str, line_edit: QLineEdit, caption: str) -> QHBoxLayout:
        layout = QHBoxLayout()
        layout.addWidget(QLabel(label))
        layout.addWidget(line_edit, 1)
        layout.addWidget(button("Browse...", on_click=lambda: self._browse(line_edit, caption)))
        return layout

    def _browse(self, line_edit: QLineEdit, caption: str) -> None:
        chosen = pick_folder(self, caption, line_edit.text())
        if chosen:
            line_edit.setText(chosen)

    # ----------------------------------------------------------------- actions
    def scan_folder(self) -> None:
        folder = Path(self.images_dir.text())
        images, labelled = count_labelled(folder)
        self.stats_label.setText(f"{images} images, {labelled} with labels in {folder}")
        self.log.append(f"Scanned {folder}: {images} images, {labelled} labelled")

    def start_extract(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            return
        video_dir = Path(self.video_dir.text())
        videos = list_videos(video_dir)
        if not videos:
            self.log.append(f"No videos in {video_dir}. Drop .mp4/.mkv files there first.")
            return
        self.log.append(f"Found {len(videos)} video(s) in {video_dir}")
        self._worker = _ExtractWorker(
            video_dir,
            Path(self.frames_dir.text()),
            float(self.interval.value()),
            self.crop_mode.currentData(),
            int(self.crop_size.value()),
            int(self.max_frames.value()),
        )
        self._worker.progress.connect(self._on_extract_progress)
        self._worker.finished_report.connect(self._on_extract_done)
        self.extract_progress.setVisible(True)
        self.extract_progress.setRange(0, len(videos))
        self.extract_progress.setValue(0)
        self.extract_btn.setEnabled(False)
        self.cancel_btn.setEnabled(True)
        self._worker.start()

    def cancel_extract(self) -> None:
        if self._worker is not None:
            self._worker.stop()
            self.log.append("Cancelling extraction...")

    def _on_extract_progress(self, done: int, total: int, name: str) -> None:
        self.extract_progress.setRange(0, max(1, total))
        self.extract_progress.setValue(done)
        self.status.emit(f"Extracting {name}")

    def _on_extract_done(self, report) -> None:
        self.extract_btn.setEnabled(True)
        self.cancel_btn.setEnabled(False)
        self.extract_progress.setVisible(False)
        for line in report.summary().splitlines():
            self.log.append(line)
        self.status.emit(f"Extracted {report.frames} frames")
        self.images_dir.setText(self.frames_dir.text())
        self.scan_folder()

    def build(self) -> None:
        report = build_dataset(
            Path(self.images_dir.text()),
            Path(self.output_dir.text()),
            self.settings.classes,
            split_ratio=float(self.split_ratio.value()),
            seed=int(self.seed.value()),
            include_backgrounds=self.include_bg.isChecked(),
        )
        for line in report.summary().splitlines():
            self.log.append(line)
        if report.yaml_path is not None:
            self.status.emit(f"Dataset ready: {report.train} train / {report.val} val")
            self.datasetReady.emit(str(report.yaml_path))
        else:
            self.status.emit("Dataset build failed - see log")

    def refresh(self) -> None:
        self.scan_folder()
