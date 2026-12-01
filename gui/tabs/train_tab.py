"""Training tab: configure, launch and monitor a YOLO training run."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QTimer, Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QProgressBar,
    QScrollArea,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from dfa import env, paths
from dfa.runner import JobResult
from dfa.settings import AppSettings
from dfa.trainer import list_runs, start_training, summarize_run

from ..widgets import LogView, button, hint, pick_file, row, title

BASE_MODELS = ["yolov8n.pt", "yolov8s.pt", "yolov8m.pt", "yolo11n.pt", "yolo11s.pt"]


class TrainTab(QWidget):
    status = Signal(str)
    modelReady = Signal(str)

    def __init__(self, settings: AppSettings, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.settings = settings
        self._run = None
        self._timer = QTimer(self)
        self._timer.setInterval(1000)
        self._timer.timeout.connect(self._poll)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(10)
        layout.addWidget(title("Train a model"))

        inner = QWidget()
        inner_layout = QVBoxLayout(inner)
        inner_layout.setContentsMargins(0, 0, 8, 0)
        inner_layout.setSpacing(10)
        inner_layout.addWidget(self._build_data_group())
        inner_layout.addWidget(self._build_params_group())
        inner_layout.addWidget(self._build_augment_group())
        inner_layout.addStretch(1)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        scroll.setWidget(inner)
        layout.addWidget(scroll, 3)

        controls = QHBoxLayout()
        self.start_btn = button("Start training", primary=True, on_click=self.start)
        self.stop_btn = button("Stop", danger=True, on_click=self.stop)
        self.stop_btn.setEnabled(False)
        self.use_btn = button("Use best weights", on_click=self.use_best)
        self.use_btn.setEnabled(False)
        controls.addWidget(self.start_btn)
        controls.addWidget(self.stop_btn)
        controls.addWidget(self.use_btn)
        controls.addStretch(1)
        layout.addLayout(controls)

        self.progress = QProgressBar()
        self.progress.setFormat("idle")
        layout.addWidget(self.progress)

        self.metrics = QLabel("mAP50 - | mAP50-95 - | P - | R -")
        self.metrics.setProperty("role", "stat")
        layout.addWidget(self.metrics)

        self.log = LogView(max_lines=3000)
        self.log.setMinimumHeight(140)
        layout.addWidget(self.log, 1)

    # ------------------------------------------------------------------ build
    def _build_data_group(self) -> QWidget:
        group = QGroupBox("Data")
        layout = QVBoxLayout(group)

        self.yaml_edit = QLineEdit(str(paths.DATASET_DIR / "data.yaml"))
        layout.addLayout(self._file_row("data.yaml", self.yaml_edit, "Choose data.yaml", "YAML (*.yaml *.yml)"))

        self.base_combo = QComboBox()
        self.base_combo.setEditable(True)
        for name in BASE_MODELS:
            self.base_combo.addItem(name)
        local = paths.ROOT / self.settings.train.base_model
        if self.settings.train.base_model and local.exists():
            self.base_combo.setCurrentText(self.settings.train.base_model)
        layout.addLayout(self._file_row("Base weights", self.base_combo, "Choose starting .pt", "PyTorch (*.pt)"))

        self.dataset_hint = hint("")
        layout.addWidget(self.dataset_hint)
        self._refresh_dataset_hint()
        return group

    def _build_params_group(self) -> QWidget:
        group = QGroupBox("Training parameters")
        grid = QGridLayout(group)
        grid.setHorizontalSpacing(18)
        grid.setVerticalSpacing(8)

        self.epochs = self._spin(1, 2000, self.settings.train.epochs)
        self.patience = self._spin(0, 500, self.settings.train.patience)
        self.imgsz = self._spin(160, 1600, self.settings.train.imgsz, step=32)
        self.batch = self._spin(-1, 256, self.settings.train.batch)
        self.batch.setSpecialValueText("auto")
        self.workers = self._spin(0, 32, self.settings.train.workers)
        self.run_name = QLineEdit(self.settings.train.run_name)

        self.device_combo = QComboBox()
        self.device_combo.addItem("CPU", "cpu")
        for gpu in env.list_gpus():
            self.device_combo.addItem(gpu.label, str(gpu.index))
        self.device_combo.setCurrentIndex(min(1, self.device_combo.count() - 1))

        pairs = [
            ("Epochs", self.epochs),
            ("Patience", self.patience),
            ("Image size", self.imgsz),
            ("Batch", self.batch),
            ("Workers", self.workers),
            ("Device", self.device_combo),
        ]
        for index, (label, widget) in enumerate(pairs):
            grid.addWidget(QLabel(label), index // 3 * 2, index % 3)
            grid.addWidget(widget, index // 3 * 2 + 1, index % 3)

        grid.addWidget(QLabel("Run name"), 4, 0)
        grid.addWidget(self.run_name, 5, 0, 1, 3)

        self.amp_check = QCheckBox("AMP (mixed precision)")
        self.amp_check.setChecked(self.settings.train.amp)
        self.resume_check = QCheckBox("Resume last run")
        grid.addWidget(self.amp_check, 6, 0, 1, 2)
        grid.addWidget(self.resume_check, 6, 2)

        for widget, field in (
            (self.epochs, "epochs"),
            (self.patience, "patience"),
            (self.imgsz, "imgsz"),
            (self.batch, "batch"),
            (self.workers, "workers"),
        ):
            widget.valueChanged.connect(lambda v, f=field: setattr(self.settings.train, f, int(v)))
        self.device_combo.currentIndexChanged.connect(
            lambda: setattr(self.settings.train, "device", self.device_combo.currentData())
        )
        self.run_name.textChanged.connect(lambda v: setattr(self.settings.train, "run_name", v))
        self.amp_check.toggled.connect(lambda v: setattr(self.settings.train, "amp", bool(v)))
        self.resume_check.toggled.connect(lambda v: setattr(self.settings.train, "resume", bool(v)))

        gpus = env.list_gpus()
        if gpus:
            recommended = env.recommended_batch(gpus[0].vram_gb, self.settings.train.imgsz)
            grid.addWidget(
                hint(f"{gpus[0].name} with {gpus[0].vram_gb:.0f} GB VRAM - batch {recommended} at 640px is a safe start."),
                7,
                0,
                1,
                3,
            )
        return group

    def _build_augment_group(self) -> QWidget:
        group = QGroupBox("Augmentation")
        grid = QGridLayout(group)
        grid.setHorizontalSpacing(18)
        grid.setVerticalSpacing(8)

        specs = [
            ("Scale", "scale", 0.0, 1.0, 0.05, self.settings.train.scale),
            ("Rotate deg", "degrees", 0.0, 180.0, 1.0, self.settings.train.degrees),
            ("Flip LR", "fliplr", 0.0, 1.0, 0.05, self.settings.train.fliplr),
            ("Mosaic", "mosaic", 0.0, 1.0, 0.05, self.settings.train.mosaic),
            ("Mixup", "mixup", 0.0, 1.0, 0.05, self.settings.train.mixup),
        ]
        for index, (label, field, low, high, step, value) in enumerate(specs):
            spin = QDoubleSpinBox()
            spin.setRange(low, high)
            spin.setSingleStep(step)
            spin.setValue(value)
            spin.valueChanged.connect(
                lambda v, f=field: setattr(self.settings.train, f, round(float(v), 3))
            )
            grid.addWidget(QLabel(label), index // 3 * 2, index % 3)
            grid.addWidget(spin, index // 3 * 2 + 1, index % 3)
        return group

    def _spin(self, low: int, high: int, value: int, step: int = 1) -> QSpinBox:
        spin = QSpinBox()
        spin.setRange(low, high)
        spin.setSingleStep(step)
        spin.setValue(value)
        return spin

    def _file_row(self, label: str, widget, caption: str, filters: str) -> QHBoxLayout:
        layout = QHBoxLayout()
        layout.addWidget(QLabel(label))
        layout.addWidget(widget, 1)
        layout.addWidget(button("Browse...", on_click=lambda: self._browse(widget, caption, filters)))
        return layout

    def _browse(self, widget, caption: str, filters: str) -> None:
        current = widget.text() if isinstance(widget, QLineEdit) else widget.currentText()
        chosen = pick_file(self, caption, filters, current)
        if not chosen:
            return
        if isinstance(widget, QLineEdit):
            widget.setText(chosen)
        else:
            widget.setCurrentText(chosen)

    # ----------------------------------------------------------------- actions
    def set_yaml(self, yaml_path: str) -> None:
        self.yaml_edit.setText(yaml_path)
        self._refresh_dataset_hint()

    def _refresh_dataset_hint(self) -> None:
        yaml_path = Path(self.yaml_edit.text())
        if not yaml_path.exists():
            self.dataset_hint.setText("data.yaml not found yet - build a dataset on the Dataset tab first.")
            return
        from dfa.dataset import read_yaml

        payload = read_yaml(yaml_path)
        names = payload.get("names") or []
        train_dir = yaml_path.parent / str(payload.get("train", ""))
        count = len(list(train_dir.glob("*"))) if train_dir.exists() else 0
        self.dataset_hint.setText(f"classes: {names} | {count} training files")

    def start(self) -> None:
        if self._run is not None and self._run.job.running:
            return
        yaml_path = Path(self.yaml_edit.text())
        if not yaml_path.exists():
            self.log.append(f"data.yaml missing: {yaml_path}")
            self.status.emit("Training needs a data.yaml")
            return

        base = self.base_combo.currentText().strip()
        self.settings.train.base_model = base
        self.settings.train.run_name = self.run_name.text().strip() or "delta_force"

        self.log.append("=" * 60)
        self.log.append(f"Starting training: {base} -> {yaml_path}")
        self.progress.setFormat("starting...")
        self.progress.setRange(0, 0)

        try:
            self._run = start_training(
                self.settings.train,
                yaml_path,
                self.settings.train.run_name,
                on_log=self._on_log,
                on_done=self._on_done,
            )
        except Exception as exc:  # noqa: BLE001
            self.log.append(f"Could not start: {exc}")
            self.progress.setRange(0, 1)
            self.progress.setValue(0)
            self.progress.setFormat("failed")
            return

        self._timer.start()
        self.start_btn.setEnabled(False)
        self.stop_btn.setEnabled(True)
        self.use_btn.setEnabled(False)
        self.status.emit("Training started")

    def _on_log(self, line: str) -> None:
        self.log.append(line)

    def _poll(self) -> None:
        if self._run is None:
            return
        progress = self._run.poll()
        if progress.epochs:
            self.progress.setRange(0, progress.epochs)
            self.progress.setValue(progress.epoch)
            self.progress.setFormat(f"epoch {progress.epoch}/{progress.epochs} - mAP50 {progress.map50:.3f}")
        self.metrics.setText(
            f"mAP50 {progress.map50:.3f} | mAP50-95 {progress.map50_95:.3f} | "
            f"P {progress.precision:.3f} | R {progress.recall:.3f}"
        )

    def _on_done(self, result: JobResult) -> None:
        self._timer.stop()
        self.start_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)
        self.progress.setRange(0, 1)
        if result.ok:
            self.progress.setValue(1)
            self.progress.setFormat("done")
            best = (result.data or {}).get("best") or ""
            if best:
                self.use_btn.setEnabled(True)
                self.log.append(f"Best weights: {best}")
                self.status.emit("Training finished")
            else:
                self.status.emit("Training finished (no best.pt found)")
        else:
            self.progress.setValue(0)
            self.progress.setFormat("failed")
            self.log.append(f"Training failed: {result.error}")
            self.status.emit("Training failed")

    def stop(self) -> None:
        if self._run is None:
            return
        self._run.job.cancel()
        self.log.append("Cancelling training...")

    def use_best(self) -> None:
        if self._run is None:
            return
        best = (self._run.job.result.data or {}).get("best") or ""
        if not best:
            best = str(self._run.best_weights)
        if Path(best).exists():
            self.settings.model.model_path = paths.rel_to_root(best)
            self.modelReady.emit(str(best))
            self.log.append(f"Active model set to {best}")

    def existing_runs(self) -> list[dict]:
        return [summarize_run(run) for run in list_runs()]
