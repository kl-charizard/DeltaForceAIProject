"""Built-in labelling tab: draw body/head boxes and write YOLO txt files."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QDoubleSpinBox,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QProgressDialog,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from dfa import paths
from dfa.labels import Box, read_image, read_labels, write_labels
from dfa.settings import AppSettings

from ..canvas import BoxCanvas
from ..widgets import LogView, button, hint, pick_folder, row, title


class LabelTab(QWidget):
    status = Signal(str)

    def __init__(self, settings: AppSettings, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.settings = settings
        self._folder: Path | None = None
        self._images: list[Path] = []
        self._index = -1
        self._detector = None
        self._dirty = False

        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(10)

        header = row(title("Label frames"), hint("Drag to draw a box. Right-click removes. Delete removes the selected box."), stretch_last=True)
        layout.addWidget(header)

        toolbar = row(
            button("Open folder...", on_click=self.open_folder),
            button("Auto-label this", on_click=lambda: self.auto_label(current_only=True)),
            button("Auto-label all", on_click=lambda: self.auto_label(current_only=False)),
            self._counts_label(),
            stretch_last=True,
        )
        layout.addWidget(toolbar)

        self.folder_label = hint("No folder selected")
        layout.addWidget(self.folder_label)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        layout.addWidget(splitter, 1)

        self.image_list = QListWidget()
        self.image_list.setMinimumWidth(200)
        self.image_list.currentRowChanged.connect(self._on_row_changed)
        splitter.addWidget(self.image_list)

        self.canvas = BoxCanvas()
        self.canvas.boxesChanged.connect(self._on_boxes_changed)
        splitter.addWidget(self.canvas)

        splitter.addWidget(self._build_side_panel())
        splitter.setSizes([220, 640, 260])

        nav = QHBoxLayout()
        nav.addWidget(button("< Prev", on_click=lambda: self.step(-1)))
        nav.addWidget(self._index_label())
        nav.addWidget(button("Next >", on_click=lambda: self.step(1)))
        nav.addStretch(1)
        nav.addWidget(button("Save labels", primary=True, on_click=self.save_current))
        layout.addLayout(nav)

        self.log = LogView(max_lines=400)
        self.log.setMaximumHeight(110)
        layout.addWidget(self.log)

        for keys, slot in (
            ("Right", lambda: self.step(1)),
            ("D", lambda: self.step(1)),
            ("Left", lambda: self.step(-1)),
            ("A", lambda: self.step(-1)),
            ("Ctrl+S", self.save_current),
        ):
            shortcut = QShortcut(QKeySequence(keys), self)
            shortcut.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
            shortcut.activated.connect(slot)

        for digit in range(1, 10):
            shortcut = QShortcut(QKeySequence(str(digit)), self)
            shortcut.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
            shortcut.activated.connect(lambda index=digit - 1: self._pick_class(index))

    def _pick_class(self, index: int) -> None:
        if 0 <= index < self.class_combo.count():
            self.class_combo.setCurrentIndex(index)

    # ------------------------------------------------------------------ build
    def _counts_label(self) -> QLabel:
        self.counts = QLabel("0 images")
        self.counts.setProperty("role", "badge")
        return self.counts

    def _index_label(self) -> QLabel:
        self.index_badge = QLabel("- / -")
        self.index_badge.setProperty("role", "badge")
        return self.index_badge

    def _build_side_panel(self) -> QWidget:
        panel = QWidget()
        panel.setMinimumWidth(240)
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(8, 0, 0, 0)
        layout.setSpacing(8)

        class_box = QGroupBox("Class")
        class_layout = QVBoxLayout(class_box)
        self.class_combo = QComboBox()
        self.class_combo.addItems(self.settings.classes)
        self.class_combo.currentIndexChanged.connect(self.canvas.set_current_class)
        class_layout.addWidget(self.class_combo)
        class_layout.addWidget(hint("Keys 1-9 switch class."))
        layout.addWidget(class_box)

        list_box = QGroupBox("Boxes on this image")
        list_layout = QVBoxLayout(list_box)
        self.box_list = QListWidget()
        self.box_list.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.box_list.currentRowChanged.connect(self._on_box_row)
        list_layout.addWidget(self.box_list)
        list_layout.addWidget(button("Clear all boxes", danger=True, on_click=self.canvas.clear_boxes))
        layout.addWidget(list_box, 1)

        auto_box = QGroupBox("Auto-label")
        auto_layout = QVBoxLayout(auto_box)
        self.conf_spin = QDoubleSpinBox()
        self.conf_spin.setRange(0.05, 0.95)
        self.conf_spin.setSingleStep(0.05)
        self.conf_spin.setValue(self.settings.label.auto_label_conf)
        self.conf_spin.valueChanged.connect(lambda v: setattr(self.settings.label, "auto_label_conf", float(v)))
        auto_layout.addWidget(QLabel("Confidence threshold"))
        auto_layout.addWidget(self.conf_spin)
        auto_layout.addWidget(hint("Uses the current model to pre-fill boxes, then you fix them."))
        layout.addWidget(auto_box)

        layout.addStretch(1)
        return panel

    # ------------------------------------------------------------- navigation
    def _on_row_changed(self, row_index: int) -> None:
        if row_index == self._index or row_index < 0 or row_index >= len(self._images):
            return
        self._flush()
        self._index = row_index
        self.load_current()

    def _on_box_row(self, row_index: int) -> None:
        if 0 <= row_index < len(self.canvas.boxes):
            self.canvas._selected = row_index
            self.canvas.update()

    def step(self, delta: int) -> None:
        if not self._images:
            return
        target = max(0, min(len(self._images) - 1, self._index + delta))
        self.image_list.setCurrentRow(target)

    # --------------------------------------------------------------- loading
    def open_folder(self) -> None:
        start = self.settings.label.last_dir or str(paths.FRAMES_DIR)
        chosen = pick_folder(self, "Choose a folder of frames to label", start)
        if not chosen:
            return
        self.settings.label.last_dir = chosen
        self.set_folder(Path(chosen))

    def set_folder(self, folder: Path) -> None:
        self._folder = folder
        self._images = sorted(p for p in folder.iterdir() if p.suffix.lower() in paths.IMAGE_EXTENSIONS)
        self.folder_label.setText(str(folder))
        self.image_list.clear()
        labelled = 0
        for image in self._images:
            boxes = read_labels(image)
            if boxes:
                labelled += 1
            item = QListWidgetItem(f"{'[x]' if boxes else '[ ]'} {image.name}")
            item.setData(Qt.ItemDataRole.UserRole, str(image))
            self.image_list.addItem(item)
        self.counts.setText(f"{len(self._images)} images | {labelled} labelled")
        self._index = -1
        if self._images:
            self.image_list.setCurrentRow(0)
        self.log.append(f"Loaded {len(self._images)} images from {folder}")

    def load_current(self) -> None:
        if not (0 <= self._index < len(self._images)):
            return
        image_path = self._images[self._index]
        frame = read_image(image_path)
        if frame is None:
            self.log.append(f"Could not read {image_path.name}")
            return
        height, width = frame.shape[:2]
        from ..widgets import numpy_to_pixmap

        self.canvas.set_image(numpy_to_pixmap(frame), (width, height))
        self.canvas.set_boxes(read_labels(image_path))
        self._refresh_box_list()
        self.index_badge.setText(f"{self._index + 1} / {len(self._images)}")
        self._dirty = False

    def _refresh_box_list(self) -> None:
        self.box_list.clear()
        for box in self.canvas.boxes:
            name = self.settings.classes[box.cls] if 0 <= box.cls < len(self.settings.classes) else str(box.cls)
            self.box_list.addItem(f"{name}  {box.w:.2f} x {box.h:.2f}")

    def _on_boxes_changed(self) -> None:
        self._dirty = True
        self._refresh_box_list()

    # ----------------------------------------------------------------- saving
    def _flush(self) -> None:
        if self._dirty:
            self.save_current(silent=True)

    def save_current(self, silent: bool = False) -> None:
        if not (0 <= self._index < len(self._images)):
            return
        image_path = self._images[self._index]
        write_labels(image_path, self.canvas.boxes)
        self._dirty = False
        item = self.image_list.item(self._index)
        if item is not None:
            item.setText(f"{'[x]' if self.canvas.boxes else '[ ]'} {image_path.name}")
        if not silent:
            self.log.append(f"Saved {len(self.canvas.boxes)} boxes to {image_path.stem}.txt")
            self.status.emit(f"Saved labels for {image_path.name}")
        self._update_counts()

    def _update_counts(self) -> None:
        labelled = sum(1 for image in self._images if read_labels(image))
        self.counts.setText(f"{len(self._images)} images | {labelled} labelled")

    # ------------------------------------------------------------- auto-label
    def _ensure_detector(self):
        if self._detector is not None:
            return self._detector
        from dfa.detector import Detector

        self.log.append("Loading model for auto-labelling...")
        try:
            self._detector = Detector(
                model_path=self.settings.model.model_path or None,
                backend=self.settings.model.backend,
                imgsz=self.settings.model.imgsz,
                half=self.settings.model.half,
                conf=self.settings.label.auto_label_conf,
            )
            self.log.append(f"Model ready: {self._detector.describe()}")
        except Exception as exc:  # noqa: BLE001
            self.log.append(f"Model failed to load: {exc}")
            QMessageBox.warning(self, "Auto-label", f"Could not load a model:\n{exc}")
            return None
        return self._detector

    def auto_label(self, current_only: bool = True) -> None:
        if not self._images:
            QMessageBox.information(self, "Auto-label", "Open a folder of frames first.")
            return
        detector = self._ensure_detector()
        if detector is None:
            return
        detector.conf = float(self.conf_spin.value())

        targets = [self._images[self._index]] if current_only else list(self._images)
        targets = [t for t in targets if t is not None]
        if not targets:
            return

        progress = QProgressDialog("Auto-labelling...", "Cancel", 0, len(targets), self)
        progress.setWindowModality(Qt.WindowModality.WindowModal)
        progress.setMinimumDuration(0)

        written = 0
        for index, image_path in enumerate(targets):
            progress.setValue(index)
            progress.setLabelText(f"Auto-labelling {image_path.name}")
            if progress.wasCanceled():
                break
            frame = read_image(image_path)
            if frame is None:
                continue
            height, width = frame.shape[:2]
            detections = detector.detect(frame)
            boxes = [
                Box.from_xyxy(det.cls, det.x1, det.y1, det.x2, det.y2, width, height)
                for det in detections
                if det.conf >= float(self.conf_spin.value())
            ]
            write_labels(image_path, boxes)
            written += 1
        progress.setValue(len(targets))

        self.log.append(f"Auto-labelled {written} image(s)")
        self.status.emit(f"Auto-labelled {written} image(s)")
        self._reload_current()
        self._refresh_list_marks()

    def _reload_current(self) -> None:
        if 0 <= self._index < len(self._images):
            self.load_current()

    def _refresh_list_marks(self) -> None:
        for index, image in enumerate(self._images):
            item = self.image_list.item(index)
            if item is not None:
                item.setText(f"{'[x]' if read_labels(image) else '[ ]'} {image.name}")
        self._update_counts()

    def save_settings(self) -> None:
        self._flush()
