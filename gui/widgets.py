"""Shared GUI helpers: image conversion, log pane, settings binding."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QPushButton,
    QSpinBox,
    QWidget,
)

from .theme import TEXT_DIM


def numpy_to_qimage(frame: np.ndarray) -> QImage:
    """BGR uint8 (OpenCV order) to a QImage that owns its buffer."""
    if frame.ndim == 2:
        frame = np.stack([frame] * 3, axis=-1)
    rgb = np.ascontiguousarray(frame[:, :, ::-1])
    height, width, _ = rgb.shape
    return QImage(rgb.data, width, height, 3 * width, QImage.Format.Format_RGB888).copy()


def numpy_to_pixmap(frame: np.ndarray) -> QPixmap:
    return QPixmap.fromImage(numpy_to_qimage(frame))


class LogView(QPlainTextEdit):
    def __init__(self, max_lines: int = 4000, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setReadOnly(True)
        self.setMaximumBlockCount(max_lines)
        self.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        self.setStyleSheet(
            "font-family: 'Cascadia Mono','Consolas',monospace; font-size: 12px;"
        )

    def append(self, text: str) -> None:
        self.appendPlainText(text)
        bar = self.verticalScrollBar()
        bar.setValue(bar.maximum())

    def append_many(self, lines: list[str]) -> None:
        if not lines:
            return
        for line in lines:
            self.appendPlainText(line)
        bar = self.verticalScrollBar()
        bar.setValue(bar.maximum())


class StatChip(QLabel):
    def __init__(self, title: str, value: str = "-", parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setProperty("role", "stat")
        self._title = title
        self.set_value(value)

    def set_value(self, value: str) -> None:
        self.setText(f"{self._title}  {value}")


def hint(text: str) -> QLabel:
    label = QLabel(text)
    label.setProperty("role", "hint")
    label.setWordWrap(True)
    return label


def title(text: str) -> QLabel:
    label = QLabel(text)
    label.setProperty("role", "title")
    return label


def button(text: str, primary: bool = False, danger: bool = False, on_click=None) -> QPushButton:
    btn = QPushButton(text)
    if primary:
        btn.setProperty("primary", "true")
    if danger:
        btn.setProperty("danger", "true")
    btn.setCursor(Qt.CursorShape.PointingHandCursor)
    if on_click is not None:
        btn.clicked.connect(on_click)
    return btn


def row(*widgets: QWidget, spacing: int = 8, stretch_last: bool = False) -> QWidget:
    container = QWidget()
    layout = QHBoxLayout(container)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.setSpacing(spacing)
    for index, widget in enumerate(widgets):
        layout.addWidget(widget, 1 if (stretch_last and index == len(widgets) - 1) else 0)
    if not stretch_last:
        layout.addStretch(1)
    return container


def pick_folder(parent: QWidget, caption: str, start: str = "") -> str:
    chosen = QFileDialog.getExistingDirectory(parent, caption, start or str(Path.home()))
    return chosen or ""


def pick_file(parent: QWidget, caption: str, filters: str, start: str = "") -> str:
    chosen, _ = QFileDialog.getOpenFileName(parent, caption, start or str(Path.home()), filters)
    return chosen or ""
