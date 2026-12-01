"""Export tab: convert a trained .pt to TensorRT or ONNX, then benchmark it."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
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
from dfa.exporter import EXPORT_FORMATS, build_payload, start_export
from dfa.runner import JobResult
from dfa.settings import AppSettings

from ..widgets import LogView, button, hint, pick_file, row, title


class ExportTab(QWidget):
    status = Signal(str)
    modelReady = Signal(str)

    def __init__(self, settings: AppSettings, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.settings = settings
        self._job = None

        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(10)
        layout.addWidget(title("Export & benchmark"))
        layout.addWidget(
            hint(
                "TensorRT engines are tied to the TensorRT version and GPU that built them. "
                "If an engine fails to load, re-export it here on this PC."
            )
        )

        layout.addWidget(self._build_export_group())
        layout.addWidget(self._build_bench_group())

        self.log = LogView(max_lines=1200)
        layout.addWidget(self.log, 1)
        self.refresh_models()

    # ------------------------------------------------------------------ build
    def _build_export_group(self) -> QWidget:
        group = QGroupBox("Convert model")
        outer = QVBoxLayout(group)

        self.model_combo = QComboBox()
        self.model_combo.setEditable(True)
        outer.addLayout(self._row("Source .pt", self.model_combo, "Choose model", "PyTorch (*.pt)"))

        form = QFormLayout()
        self.format_combo = QComboBox()
        for key, description in EXPORT_FORMATS.items():
            self.format_combo.addItem(f"{key} - {description}", key)
        form.addRow("Format", self.format_combo)

        self.imgsz = QSpinBox()
        self.imgsz.setRange(160, 1600)
        self.imgsz.setSingleStep(32)
        self.imgsz.setValue(self.settings.model.imgsz)
        form.addRow("Image size", self.imgsz)

        self.device_combo = QComboBox()
        for gpu in env.list_gpus():
            self.device_combo.addItem(gpu.label, gpu.index)
        if self.device_combo.count() == 0:
            self.device_combo.addItem("CPU", -1)
        form.addRow("Device", self.device_combo)

        self.half_check = QCheckBox("FP16 (half precision)")
        self.half_check.setChecked(True)
        form.addRow("", self.half_check)

        self.dynamic_check = QCheckBox("Dynamic input shapes (ONNX)")
        form.addRow("", self.dynamic_check)

        self.workspace = QDoubleSpinBox()
        self.workspace.setRange(1.0, 16.0)
        self.workspace.setValue(4.0)
        self.workspace.setSuffix(" GB")
        form.addRow("TensorRT workspace", self.workspace)
        outer.addLayout(form)

        controls = QHBoxLayout()
        self.export_btn = button("Export", primary=True, on_click=self.run_export)
        self.use_btn = button("Use exported model", on_click=self.use_exported)
        self.use_btn.setEnabled(False)
        controls.addWidget(self.export_btn)
        controls.addWidget(self.use_btn)
        controls.addStretch(1)
        outer.addLayout(controls)
        return group

    def _build_bench_group(self) -> QWidget:
        group = QGroupBox("Benchmark")
        layout = QHBoxLayout(group)
        self.bench_btn = button("Benchmark current model", on_click=self.benchmark)
        self.bench_label = QLabel("not run yet")
        self.bench_label.setProperty("role", "stat")
        layout.addWidget(self.bench_btn)
        layout.addWidget(self.bench_label, 1)
        return group

    def _row(self, label: str, widget, caption: str, filters: str) -> QHBoxLayout:
        layout = QHBoxLayout()
        layout.addWidget(QLabel(label))
        layout.addWidget(widget, 1)
        layout.addWidget(button("Browse...", on_click=lambda: self._browse(widget, caption, filters)))
        return layout

    def _browse(self, widget, caption: str, filters: str) -> None:
        current = widget.currentText() if isinstance(widget, QComboBox) else widget.text()
        chosen = pick_file(self, caption, filters, current)
        if chosen:
            if isinstance(widget, QComboBox):
                widget.setCurrentText(chosen)
            else:
                widget.setText(chosen)

    # ----------------------------------------------------------------- actions
    def refresh_models(self) -> None:
        current = self.model_combo.currentText()
        self.model_combo.clear()
        for weight in paths.find_weights():
            if weight.suffix.lower() == ".pt":
                self.model_combo.addItem(paths.rel_to_root(weight))
        if current:
            self.model_combo.setCurrentText(current)
        elif self.settings.model.model_path:
            self.model_combo.setCurrentText(self.settings.model.model_path)

    def run_export(self) -> None:
        if self._job is not None and self._job.running:
            return
        source = self.model_combo.currentText().strip()
        if not source or not paths.resolve(source).exists():
            self.log.append(f"Model not found: {source}")
            self.status.emit("Export needs a .pt file")
            return
        payload = build_payload(
            source,
            fmt=self.format_combo.currentData(),
            imgsz=int(self.imgsz.value()),
            half=self.half_check.isChecked(),
            device=int(self.device_combo.currentData() or 0),
            dynamic=self.dynamic_check.isChecked(),
            workspace=float(self.workspace.value()),
        )
        self.log.append(f"Exporting {source} -> {self.format_combo.currentData()} ...")
        self.export_btn.setEnabled(False)
        self._job = start_export(payload, on_log=self.log.append, on_done=self._on_done)
        self.status.emit("Export started")

    def _on_done(self, result: JobResult) -> None:
        self.export_btn.setEnabled(True)
        if result.ok:
            out = (result.data or {}).get("path", "")
            self.log.append(f"Export complete: {out}")
            self.status.emit(f"Exported {Path(out).name}")
            self._exported = out
            self.use_btn.setEnabled(bool(out))
            self.refresh_models()
        else:
            self.log.append(f"Export failed: {result.error}")
            self.status.emit("Export failed")

    def use_exported(self) -> None:
        out = getattr(self, "_exported", "")
        if out and Path(out).exists():
            self.settings.model.model_path = paths.rel_to_root(out)
            self.modelReady.emit(str(out))
            self.log.append(f"Active model set to {out}")

    def benchmark(self) -> None:
        source = self.model_combo.currentText().strip()
        self.bench_label.setText("loading...")
        try:
            from dfa.detector import Detector

            detector = Detector(
                model_path=source or None,
                backend="auto",
                imgsz=int(self.imgsz.value()),
                half=self.half_check.isChecked(),
            )
            median_ms = detector.benchmark(20)
            self.bench_label.setText(
                f"{detector.backend.upper()} | {median_ms:.2f} ms | {1000.0 / max(median_ms, 0.001):.0f} FPS"
            )
            self.log.append(f"Benchmark {detector.describe()}: {median_ms:.2f} ms/frame")
        except Exception as exc:  # noqa: BLE001
            self.bench_label.setText("failed")
            self.log.append(f"Benchmark failed: {exc}")
