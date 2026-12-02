"""Run tab: live aim assist with an on-screen preview of what the model sees."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import QTimer, Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QScrollArea,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from dfa import paths
from dfa.capture import ScreenCapture, enable_dpi_awareness
from dfa.input import PANIC_CHOICES, TRIGGER_CHOICES
from dfa.loop import AimEngine, LoopStats, PreviewFrame
from dfa.settings import AppSettings

from ..widgets import LogView, StatChip, button, hint, pick_file, row, title

LOCK_COLORS = {
    "HEAD": (0, 215, 255),
    "LOCKED": (0, 215, 255),
    "BODY": (60, 220, 120),
    "COAST": (200, 160, 60),
    "WAITING": (0, 80, 255),
    "NONE": (150, 150, 150),
    "IDLE": (110, 110, 110),
}


class RunTab(QWidget):
    status = Signal(str)

    def __init__(self, settings: AppSettings, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.settings = settings
        self._engine: AimEngine | None = None
        self._last_frame: np.ndarray | None = None
        self._last_stats = LoopStats()
        self._preview_queue: PreviewFrame | None = None

        enable_dpi_awareness()

        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(10)

        header = row(
            title("Aim assist"),
            hint("Press the panic key to stop from anywhere. Latch mode needs one click to engage."),
            stretch_last=True,
        )
        layout.addWidget(header)

        body = QHBoxLayout()
        body.setSpacing(12)
        layout.addLayout(body, 1)

        left = QVBoxLayout()
        left.setSpacing(8)
        self.preview = QLabel("Press Start to begin")
        self.preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.preview.setMinimumSize(420, 420)
        self.preview.setStyleSheet("background: #0b0f14; border: 1px solid #2a3441; border-radius: 8px;")
        left.addWidget(self.preview, 1)

        chips = QHBoxLayout()
        self.fps_chip = StatChip("FPS")
        self.infer_chip = StatChip("Infer")
        self.capture_chip = StatChip("Capture")
        self.lock_chip = StatChip("Lock")
        self.det_chip = StatChip("Targets")
        for chip in (self.fps_chip, self.infer_chip, self.capture_chip, self.lock_chip, self.det_chip):
            chips.addWidget(chip)
        left.addLayout(chips)

        controls = QHBoxLayout()
        self.start_btn = button("Start", primary=True, on_click=self.toggle)
        self.pause_btn = button("Pause", on_click=self.toggle_pause)
        self.pause_btn.setEnabled(False)
        self.save_btn = button("Save settings", on_click=self.save_settings)
        controls.addWidget(self.start_btn)
        controls.addWidget(self.pause_btn)
        controls.addWidget(self.save_btn)
        controls.addStretch(1)
        left.addLayout(controls)

        self.region_label = hint("capture region: -")
        left.addWidget(self.region_label)
        body.addLayout(left, 3)

        body.addWidget(self._build_side_panel(), 2)

        self.log = LogView(max_lines=600)
        self.log.setMaximumHeight(120)
        layout.addWidget(self.log)

        self._ui_timer = QTimer(self)
        self._ui_timer.setInterval(60)
        self._ui_timer.timeout.connect(self._tick)

    # ------------------------------------------------------------------ build
    def _build_side_panel(self) -> QWidget:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        inner = QWidget()
        layout = QVBoxLayout(inner)
        layout.setContentsMargins(0, 0, 8, 0)
        layout.setSpacing(10)

        layout.addWidget(self._build_model_group())
        layout.addWidget(self._build_trigger_group())
        layout.addWidget(self._build_tuning_group())
        layout.addStretch(1)
        scroll.setWidget(inner)
        return scroll

    def _build_model_group(self) -> QWidget:
        group = QGroupBox("Model")
        layout = QVBoxLayout(group)
        self.model_combo = QComboBox()
        self.model_combo.setEditable(True)
        self.refresh_models()
        layout.addWidget(self.model_combo)
        layout.addWidget(button("Browse...", on_click=self._browse_model))

        form = QFormLayout()
        self.backend_combo = QComboBox()
        for label, value in (
            ("Auto (recommended)", "auto"),
            ("TensorRT engine", "engine"),
            ("ONNX Runtime", "onnx"),
            ("PyTorch .pt", "pt"),
        ):
            self.backend_combo.addItem(label, value)
        self.backend_combo.currentIndexChanged.connect(self._on_backend_changed)
        form.addRow("Backend", self.backend_combo)

        self.imgsz_spin = QSpinBox()
        self.imgsz_spin.setRange(160, 1600)
        self.imgsz_spin.setSingleStep(32)
        self.imgsz_spin.setValue(self.settings.model.imgsz)
        self.imgsz_spin.valueChanged.connect(lambda v: setattr(self.settings.model, "imgsz", int(v)))
        form.addRow("Image size", self.imgsz_spin)

        self.conf_spin = QDoubleSpinBox()
        self.conf_spin.setRange(0.05, 0.95)
        self.conf_spin.setSingleStep(0.05)
        self.conf_spin.setValue(self.settings.aim.conf_threshold)
        self.conf_spin.valueChanged.connect(lambda v: setattr(self.settings.aim, "conf_threshold", float(v)))
        form.addRow("Confidence", self.conf_spin)
        layout.addLayout(form)

        self.dry_check = QCheckBox("Dry run (do not move the mouse)")
        self.dry_check.setToolTip("Detect and show the preview without touching the cursor. Great for testing.")
        layout.addWidget(self.dry_check)
        return group

    def _build_trigger_group(self) -> QWidget:
        group = QGroupBox("Trigger")
        layout = QVBoxLayout(group)
        form = QFormLayout()

        self.key_combo = QComboBox()
        for key in TRIGGER_CHOICES:
            self.key_combo.addItem(key.replace("_", " "), key)
        index = self.key_combo.findData(self.settings.aim.trigger_key)
        if index >= 0:
            self.key_combo.setCurrentIndex(index)
        self.key_combo.currentIndexChanged.connect(
            lambda: setattr(self.settings.aim, "trigger_key", self.key_combo.currentData())
        )
        form.addRow("Aim key", self.key_combo)

        self.mode_combo = QComboBox()
        self.mode_combo.addItem("Hold", "hold")
        self.mode_combo.addItem("Toggle", "toggle")
        self.mode_combo.addItem("Latch (one click)", "latch")
        self.mode_combo.setItemData(
            0, "Aim only while the key is held.", Qt.ItemDataRole.ToolTipRole
        )
        self.mode_combo.setItemData(
            1, "One press latches the assist on, the next press releases it.", Qt.ItemDataRole.ToolTipRole
        )
        self.mode_combo.setItemData(
            2,
            "One press latches the assist on and pins the lock to the body it acquired, "
            "riding that enemy's head every frame until you press again.",
            Qt.ItemDataRole.ToolTipRole,
        )
        mode_index = self.mode_combo.findData(self.settings.aim.trigger_mode)
        if mode_index >= 0:
            self.mode_combo.setCurrentIndex(mode_index)
        self.mode_combo.currentIndexChanged.connect(self._on_mode_changed)
        form.addRow("Mode", self.mode_combo)

        self.panic_combo = QComboBox()
        for key in PANIC_CHOICES:
            self.panic_combo.addItem(key.replace("_", " "), key)
        panic_index = self.panic_combo.findData(self.settings.aim.panic_key)
        if panic_index >= 0:
            self.panic_combo.setCurrentIndex(panic_index)
        self.panic_combo.currentIndexChanged.connect(
            lambda: setattr(self.settings.aim, "panic_key", self.panic_combo.currentData())
        )
        form.addRow("Panic stop", self.panic_combo)
        layout.addLayout(form)

        self.head_check = QCheckBox("Prefer head")
        self.head_check.setChecked(self.settings.aim.aim_head)
        self.head_check.toggled.connect(lambda v: setattr(self.settings.aim, "aim_head", bool(v)))
        layout.addWidget(self.head_check)

        self.keep_check = QCheckBox("Keep lock on the acquired body")
        self.keep_check.setChecked(self.settings.aim.keep_lock)
        self.keep_check.setToolTip(
            "Stay on the enemy already locked instead of re-picking the nearest box each frame. "
            "Stops the crosshair flicking between two enemies that overlap."
        )
        self.keep_check.toggled.connect(lambda v: setattr(self.settings.aim, "keep_lock", bool(v)))
        layout.addWidget(self.keep_check)
        return group

    def _on_mode_changed(self) -> None:
        # Keep lock stays an independent setting even in latch mode: silently
        # forcing it on would leave the checkbox disagreeing with what the
        # engine actually does.
        self.settings.aim.trigger_mode = self.mode_combo.currentData()

    def _build_tuning_group(self) -> QWidget:
        group = QGroupBox("Tuning")
        layout = QVBoxLayout(group)
        form = QFormLayout()

        specs = [
            ("FOV radius (px)", "aim_fov", 20, 400, 5, 0),
            ("Kp", "pid_kp", 0.0, 2.0, 0.05, 2),
            ("Ki", "pid_ki", 0.0, 1.0, 0.005, 3),
            ("Kd", "pid_kd", 0.0, 0.2, 0.001, 3),
            ("Max step (px)", "max_step", 5, 400, 5, 0),
            ("Deadzone (px)", "deadzone", 0, 20, 1, 0),
            ("Stickiness (px)", "lock_stickiness", 0, 200, 5, 0),
            ("Lock memory (ms)", "lock_tolerance_ms", 0, 1000, 10, 0),
            ("Mouse scale", "mouse_scale", 0.1, 4.0, 0.05, 2),
            ("Head offset ratio", "head_offset_ratio", 0.0, 1.0, 0.05, 2),
            ("Body offset ratio", "body_offset_ratio", 0.0, 1.0, 0.05, 2),
            ("Smooth strength", "smooth_strength", 0.0, 1.0, 0.05, 2),
            ("Lead (ms)", "predict_ms", 0, 100, 5, 0),
            ("Coast (ms)", "coast_ms", 0, 500, 10, 0),
        ]
        for label, field, low, high, step, decimals in specs:
            value = getattr(self.settings.aim, field)
            if decimals == 0:
                widget = QSpinBox()
                widget.setRange(int(low), int(high))
                widget.setSingleStep(int(step))
                widget.setValue(int(value))
                widget.valueChanged.connect(lambda v, f=field: setattr(self.settings.aim, f, int(v)))
            else:
                widget = QDoubleSpinBox()
                widget.setRange(low, high)
                widget.setSingleStep(step)
                widget.setDecimals(decimals)
                widget.setValue(float(value))
                widget.valueChanged.connect(lambda v, f=field: setattr(self.settings.aim, f, round(float(v), 4)))
            form.addRow(label, widget)
        layout.addLayout(form)

        self.smooth_check = QCheckBox("Smooth aim (Kalman tracking)")
        self.smooth_check.setChecked(self.settings.aim.smoothing)
        self.smooth_check.setToolTip(
            "Track the target's position and velocity instead of following each box. "
            "Averaged detector noise stops shaking the crosshair, and the velocity "
            "estimate keeps a strafing target from being left behind."
        )
        self.smooth_check.toggled.connect(lambda v: setattr(self.settings.aim, "smoothing", bool(v)))
        layout.addWidget(self.smooth_check)
        layout.addWidget(
            hint(
                "Smooth strength trades jitter for how fast a direction change is followed: "
                "0.6 removes about two thirds of the box jitter and trails a hard turn by ~10 px. "
                "Lead adds deliberate anticipation; coast bridges brief detection dropouts."
            )
        )

        self.accel_check = QCheckBox("Compensate Windows pointer acceleration")
        self.accel_check.setChecked(self.settings.aim.invert_pointer_accel)
        self.accel_check.toggled.connect(
            lambda v: setattr(self.settings.aim, "invert_pointer_accel", bool(v))
        )
        layout.addWidget(self.accel_check)
        layout.addWidget(hint("Turn this off if the aim feels sluggish; leave it on for consistent pixel deltas."))
        return group

    # ------------------------------------------------------------------ model
    def refresh_models(self) -> None:
        current = self.model_combo.currentText() if hasattr(self, "model_combo") else ""
        if hasattr(self, "model_combo"):
            self.model_combo.clear()
        for weight in paths.find_weights():
            label = paths.rel_to_root(weight)
            if hasattr(self, "model_combo"):
                self.model_combo.addItem(label)
        target = current or self.settings.model.model_path
        if target and hasattr(self, "model_combo"):
            self.model_combo.setCurrentText(target)

    def _browse_model(self) -> None:
        chosen = pick_file(self, "Choose a model", "Models (*.pt *.onnx *.engine)", self.model_combo.currentText())
        if chosen:
            self.model_combo.setCurrentText(paths.rel_to_root(chosen))

    def _on_backend_changed(self) -> None:
        self.settings.model.backend = self.backend_combo.currentData()

    # ------------------------------------------------------------------ state
    def save_settings(self) -> None:
        model_path = self.model_combo.currentText().strip()
        if model_path:
            self.settings.model.model_path = model_path
        self.settings.save()
        self.status.emit("Settings saved")
        self.log.append(f"Saved settings to {paths.CONFIG_FILE}")

    def load_settings(self) -> None:
        index = self.backend_combo.findData(self.settings.model.backend)
        if index >= 0:
            self.backend_combo.setCurrentIndex(index)
        self.imgsz_spin.setValue(self.settings.model.imgsz)
        self.conf_spin.setValue(self.settings.aim.conf_threshold)
        self.head_check.setChecked(self.settings.aim.aim_head)
        self.accel_check.setChecked(self.settings.aim.invert_pointer_accel)
        self.keep_check.setChecked(self.settings.aim.keep_lock)
        self.smooth_check.setChecked(self.settings.aim.smoothing)
        mode_index = self.mode_combo.findData(self.settings.aim.trigger_mode)
        if mode_index >= 0:
            self.mode_combo.setCurrentIndex(mode_index)
        self.refresh_models()

    # ------------------------------------------------------------------ engine
    @property
    def running(self) -> bool:
        return self._engine is not None and self._engine.running

    def toggle(self) -> None:
        if self.running:
            self.stop()
        else:
            self.start()

    def start(self) -> None:
        model_path = self.model_combo.currentText().strip()
        if not model_path:
            self.log.append("No model selected.")
            self.status.emit("Select a model first")
            return
        self.settings.model.model_path = model_path
        self.settings.model.imgsz = int(self.imgsz_spin.value())

        region = "unknown"
        try:
            with ScreenCapture(self.settings.capture) as probe:
                monitor = probe.monitor()
                box = probe.region
                region = f"{box.width}x{box.height} at ({box.left},{box.top}) on {monitor.label}"
        except Exception as exc:  # noqa: BLE001
            self.log.append(f"Capture probe failed: {exc}")

        self.log.append(f"Starting with {model_path} ({self.backend_combo.currentData()})")
        self.log.append(f"Capture region: {region}")
        if self.settings.aim.trigger_mode == "latch":
            self.log.append("Latch mode: one press engages, the next press releases.")
        self.region_label.setText(f"capture region: {region}")

        self._engine = AimEngine(
            self.settings,
            on_stats=self._on_stats,
            on_preview=self._on_preview,
            dry_run=self.dry_check.isChecked(),
        )
        self._engine.start()
        self._ui_timer.start()
        self.start_btn.setText("Stop")
        self.pause_btn.setEnabled(True)
        self.preview.setText("Loading model...")
        self.status.emit("Aim assist running")

    def stop(self) -> None:
        if self._engine is not None:
            self._engine.stop()
            self._engine = None
        self._ui_timer.stop()
        self.start_btn.setText("Start")
        self.pause_btn.setText("Pause")
        self.pause_btn.setEnabled(False)
        self.status.emit("Aim assist stopped")
        self.log.append("Stopped")

    def toggle_pause(self) -> None:
        if self._engine is None:
            return
        paused = self._engine.toggle_pause()
        self.pause_btn.setText("Resume" if paused else "Pause")
        self.status.emit("Paused" if paused else "Resumed")

    # ------------------------------------------------------------------ events
    def _on_stats(self, stats: LoopStats) -> None:
        self._last_stats = stats

    def _on_preview(self, frame: PreviewFrame) -> None:
        self._preview_queue = frame

    def _tick(self) -> None:
        stats = self._last_stats
        self.fps_chip.set_value(f"{stats.fps:.0f}")
        self.infer_chip.set_value(f"{stats.infer_ms:.1f} ms")
        self.capture_chip.set_value(f"{stats.capture_ms:.1f} ms {stats.backend}".strip())
        self.lock_chip.set_value(stats.lock)
        self.det_chip.set_value(str(stats.detections))

        if stats.error:
            self.log.append(stats.error)
            self.status.emit("Aim assist error")
            self.stop()
            return

        if self._engine is not None and self._engine.finished:
            if stats.lock == "PANIC-STOP":
                self.log.append("Stopped by panic key")
            else:
                self.log.append("Loop ended")
            self.stop()
            return

        frame = self._preview_queue
        if frame is not None:
            self._preview_queue = None
            self._render(frame)

    def _render(self, frame: PreviewFrame) -> None:
        image = frame.image.copy()
        center_x, center_y = frame.center
        cv2.circle(image, (center_x, center_y), frame.fov, (90, 90, 90), 1)
        cv2.line(image, (center_x - 8, center_y), (center_x + 8, center_y), (0, 255, 0), 1)
        cv2.line(image, (center_x, center_y - 8), (center_x, center_y + 8), (0, 255, 0), 1)

        for detection in frame.detections:
            colour = (0, 0, 255) if detection.name.lower() == "head" else (0, 255, 255)
            cv2.rectangle(image, (detection.x1, detection.y1), (detection.x2, detection.y2), colour, 1)
            cv2.putText(
                image,
                f"{detection.name} {detection.conf:.2f}",
                (detection.x1, max(10, detection.y1 - 4)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                colour,
                1,
                cv2.LINE_AA,
            )

        choice = frame.choice
        if choice is not None and choice.x is not None and choice.y is not None:
            colour = LOCK_COLORS.get(choice.kind, (200, 200, 200))
            cv2.circle(image, (choice.x, choice.y), 4, colour, -1)
            cv2.line(image, (center_x, center_y), (choice.x, choice.y), colour, 1)

        cv2.putText(
            image,
            f"{frame.stats.lock}  {frame.stats.fps:.0f} FPS  infer {frame.stats.infer_ms:.1f} ms"
            f"  grab {frame.stats.capture_ms:.1f} ms",
            (8, 18),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (230, 230, 230),
            1,
            cv2.LINE_AA,
        )

        from ..widgets import numpy_to_pixmap

        pixmap = numpy_to_pixmap(image)
        self.preview.setPixmap(
            pixmap.scaled(
                self.preview.size(),
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
        )
