"""Settings tab: capture region, classes, environment report."""

from __future__ import annotations

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QComboBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from dfa import env, paths
from dfa.capture import ScreenCapture
from dfa.settings import AppSettings

from ..widgets import LogView, button, hint, row, title


class SettingsTab(QWidget):
    status = Signal(str)
    applied = Signal()

    def __init__(self, settings: AppSettings, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.settings = settings

        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(10)
        layout.addWidget(title("Settings"))
        layout.addWidget(hint("Capture is centred on the chosen monitor automatically, so a resolution change cannot shift it."))

        layout.addWidget(self._build_capture_group())
        layout.addWidget(self._build_general_group())
        layout.addWidget(self._build_env_group())

        controls = QHBoxLayout()
        controls.addWidget(button("Apply", primary=True, on_click=self.apply))
        controls.addWidget(button("Rescan monitors", on_click=self.rescan))
        controls.addWidget(button("Reset capture to centre", on_click=self.reset_offsets))
        controls.addStretch(1)
        layout.addLayout(controls)

        self.log = LogView(max_lines=300)
        self.log.setMaximumHeight(120)
        layout.addWidget(self.log)
        layout.addStretch(1)

        self.load()

    # ------------------------------------------------------------------ build
    def _build_capture_group(self) -> QWidget:
        group = QGroupBox("Capture")
        form = QFormLayout(group)

        self.monitor_combo = QComboBox()
        form.addRow("Monitor", self.monitor_combo)

        self.grab_size = QSpinBox()
        self.grab_size.setRange(160, 1280)
        self.grab_size.setSingleStep(32)
        form.addRow("Capture size (px)", self.grab_size)

        self.offset_x = QSpinBox()
        self.offset_x.setRange(-4000, 4000)
        self.offset_x.setSingleStep(10)
        self.offset_y = QSpinBox()
        self.offset_y.setRange(-4000, 4000)
        self.offset_y.setSingleStep(10)
        offsets = QHBoxLayout()
        offsets.addWidget(QLabel("x"))
        offsets.addWidget(self.offset_x)
        offsets.addWidget(QLabel("y"))
        offsets.addWidget(self.offset_y)
        holder = QWidget()
        holder.setLayout(offsets)
        form.addRow("Offset from centre", holder)
        form.addRow("", hint("Offsets are only applied when the capture box should sit off-centre."))

        self.backend_combo = QComboBox()
        for label, value in (
            ("Auto (DXGI, falls back to GDI)", "auto"),
            ("DXGI duplication (fast)", "dxcam"),
            ("GDI / mss (compatible)", "mss"),
        ):
            self.backend_combo.addItem(label, value)
        form.addRow("Capture backend", self.backend_combo)
        form.addRow(
            "",
            hint(
                "DXGI duplication is roughly 18x faster than GDI here, and capture - not the "
                "model - is usually what caps the frame rate. Switch to GDI if the game runs "
                "exclusive fullscreen or the grab comes back black."
            ),
        )
        return group

    def _build_general_group(self) -> QWidget:
        group = QGroupBox("General")
        form = QFormLayout(group)

        self.classes_edit = QLineEdit(", ".join(self.settings.classes))
        form.addRow("Classes", self.classes_edit)

        self.preview_fps = QSpinBox()
        self.preview_fps.setRange(1, 60)
        form.addRow("Preview FPS", self.preview_fps)

        self.config_label = QLabel(str(paths.CONFIG_FILE))
        self.config_label.setStyleSheet("color: #8b98a8;")
        form.addRow("Config file", self.config_label)
        return group

    def _build_env_group(self) -> QWidget:
        group = QGroupBox("Environment")
        layout = QVBoxLayout(group)
        self.env_label = QLabel("-")
        self.env_label.setProperty("role", "stat")
        self.env_label.setWordWrap(True)
        layout.addWidget(self.env_label)
        layout.addWidget(button("Refresh", on_click=self.refresh_env))
        return group

    # ----------------------------------------------------------------- actions
    def load(self) -> None:
        self.rescan()
        self.grab_size.setValue(self.settings.capture.grab_size)
        self.offset_x.setValue(self.settings.capture.offset_x or 0)
        self.offset_y.setValue(self.settings.capture.offset_y or 0)
        self.preview_fps.setValue(self.settings.ui.preview_fps)
        backend_index = self.backend_combo.findData(self.settings.capture.backend)
        if backend_index >= 0:
            self.backend_combo.setCurrentIndex(backend_index)
        self.refresh_env()

    def rescan(self) -> None:
        self.monitor_combo.clear()
        try:
            with ScreenCapture(self.settings.capture) as capture:
                for monitor in capture.list_monitors():
                    self.monitor_combo.addItem(monitor.label, monitor.index)
        except Exception as exc:  # noqa: BLE001
            self.log.append(f"Monitor scan failed: {exc}")
            return
        index = self.monitor_combo.findData(self.settings.capture.monitor_index)
        if index >= 0:
            self.monitor_combo.setCurrentIndex(index)

    def reset_offsets(self) -> None:
        self.offset_x.setValue(0)
        self.offset_y.setValue(0)
        self.settings.capture.offset_x = None
        self.settings.capture.offset_y = None
        self.log.append("Capture offset cleared; the box will be re-centred on next start.")

    def refresh_env(self) -> None:
        report = env.version_report()
        self.env_label.setText("\n".join(f"{key}: {value}" for key, value in report.items()))

    def apply(self) -> None:
        self.settings.capture.monitor_index = int(self.monitor_combo.currentData() or 0)
        self.settings.capture.grab_size = int(self.grab_size.value())
        x = int(self.offset_x.value())
        y = int(self.offset_y.value())
        self.settings.capture.offset_x = None if (x == 0 and y == 0) else x
        self.settings.capture.offset_y = None if (x == 0 and y == 0) else y
        self.settings.ui.preview_fps = int(self.preview_fps.value())
        self.settings.capture.backend = self.backend_combo.currentData() or "auto"

        classes = [part.strip() for part in self.classes_edit.text().split(",") if part.strip()]
        if classes:
            self.settings.classes = classes

        self.settings.save()
        self.status.emit("Settings applied")
        self.log.append(f"Applied. Config saved to {paths.CONFIG_FILE}")
        self.applied.emit()
