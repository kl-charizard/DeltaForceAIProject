"""Interactive bounding-box canvas used by the label tab."""

from __future__ import annotations

from PySide6.QtCore import QPoint, QRect, Qt, Signal
from PySide6.QtGui import QColor, QFont, QPainter, QPen, QPixmap
from PySide6.QtWidgets import QWidget

from dfa.labels import Box

from .theme import ACCENT, BG, BORDER, OK, TEXT, WARN

CLASS_COLORS = [QColor("#38bdf8"), QColor("#fb7185"), QColor("#a3e635"), QColor("#c084fc"), QColor("#fbbf24")]


class BoxCanvas(QWidget):
    boxesChanged = Signal()
    selectionChanged = Signal(int)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumSize(320, 240)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setCursor(Qt.CursorShape.CrossCursor)

        self._pixmap: QPixmap | None = None
        self._image_size = (0, 0)
        self._boxes: list[Box] = []
        self._class_names: list[str] = ["body", "head"]
        self._current_class = 0
        self._selected = -1
        self._drag_start: QPoint | None = None
        self._drag_current: QPoint | None = None

    # ------------------------------------------------------------------ state
    def set_class_names(self, names: list[str]) -> None:
        self._class_names = list(names)

    def set_current_class(self, index: int) -> None:
        self._current_class = index

    def set_image(self, pixmap: QPixmap | None, size: tuple[int, int] = (0, 0)) -> None:
        self._pixmap = pixmap
        self._image_size = size
        self._selected = -1
        self.update()

    def set_boxes(self, boxes: list[Box]) -> None:
        self._boxes = list(boxes)
        self._selected = -1
        self.update()

    @property
    def boxes(self) -> list[Box]:
        return self._boxes

    @property
    def selected(self) -> int:
        return self._selected

    # -------------------------------------------------------------- geometry
    def _transform(self) -> tuple[float, float, float]:
        if self._pixmap is None or self._image_size[0] == 0:
            return 1.0, 0.0, 0.0
        img_w, img_h = self._image_size
        scale = min(self.width() / img_w, self.height() / img_h)
        offset_x = (self.width() - img_w * scale) / 2
        offset_y = (self.height() - img_h * scale) / 2
        return scale, offset_x, offset_y

    def _to_image(self, point: QPoint) -> tuple[float, float]:
        scale, offset_x, offset_y = self._transform()
        if scale <= 0:
            return 0.0, 0.0
        return (point.x() - offset_x) / scale, (point.y() - offset_y) / scale

    def _to_widget_rect(self, box: Box) -> QRect:
        scale, offset_x, offset_y = self._transform()
        img_w, img_h = self._image_size
        x1 = offset_x + (box.cx - box.w / 2) * img_w * scale
        y1 = offset_y + (box.cy - box.h / 2) * img_h * scale
        width = box.w * img_w * scale
        height = box.h * img_h * scale
        return QRect(int(x1), int(y1), max(2, int(width)), max(2, int(height)))

    def _box_at(self, point: QPoint) -> int:
        for index in range(len(self._boxes) - 1, -1, -1):
            if self._to_widget_rect(self._boxes[index]).contains(point):
                return index
        return -1

    # ----------------------------------------------------------------- events
    def mousePressEvent(self, event) -> None:  # noqa: N802
        if self._pixmap is None:
            return
        if event.button() == Qt.MouseButton.RightButton:
            index = self._box_at(event.position().toPoint())
            if index >= 0:
                del self._boxes[index]
                self._selected = -1
                self.boxesChanged.emit()
                self.selectionChanged.emit(-1)
                self.update()
            return
        if event.button() != Qt.MouseButton.LeftButton:
            return
        index = self._box_at(event.position().toPoint())
        if index >= 0:
            self._selected = index
            self.selectionChanged.emit(index)
            self.update()
            return
        self._drag_start = event.position().toPoint()
        self._drag_current = self._drag_start
        self.update()

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        if self._drag_start is not None:
            self._drag_current = event.position().toPoint()
            self.update()

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        if self._drag_start is None or event.button() != Qt.MouseButton.LeftButton:
            return
        start = self._drag_start
        end = event.position().toPoint()
        self._drag_start = None
        self._drag_current = None

        if abs(end.x() - start.x()) < 4 or abs(end.y() - start.y()) < 4:
            self._selected = -1
            self.selectionChanged.emit(-1)
            self.update()
            return

        x1, y1 = self._to_image(start)
        x2, y2 = self._to_image(end)
        img_w, img_h = self._image_size
        box = Box.from_xyxy(self._current_class, x1, y1, x2, y2, img_w, img_h)
        if box.w > 0.001 and box.h > 0.001:
            self._boxes.append(box)
            self._selected = len(self._boxes) - 1
            self.boxesChanged.emit()
            self.selectionChanged.emit(self._selected)
        self.update()

    def keyPressEvent(self, event) -> None:  # noqa: N802
        if event.key() in (Qt.Key.Key_Delete, Qt.Key.Key_Backspace) and self._selected >= 0:
            del self._boxes[self._selected]
            self._selected = -1
            self.boxesChanged.emit()
            self.selectionChanged.emit(-1)
            self.update()
            return
        if event.key() == Qt.Key.Key_Escape:
            self._drag_start = None
            self._drag_current = None
            self._selected = -1
            self.selectionChanged.emit(-1)
            self.update()
            return
        super().keyPressEvent(event)

    # ----------------------------------------------------------------- paint
    def paintEvent(self, event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor(BG))
        if self._pixmap is None:
            painter.setPen(QColor(TEXT))
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "No image loaded")
            painter.end()
            return

        scale, offset_x, offset_y = self._transform()
        img_w, img_h = self._image_size
        target = QRect(
            int(offset_x), int(offset_y), int(img_w * scale), int(img_h * scale)
        )
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
        painter.drawPixmap(target, self._pixmap)
        painter.setPen(QPen(QColor(BORDER), 1))
        painter.drawRect(target)

        font = QFont("Segoe UI", 8)
        font.setBold(True)
        painter.setFont(font)

        for index, box in enumerate(self._boxes):
            color = CLASS_COLORS[box.cls % len(CLASS_COLORS)]
            rect = self._to_widget_rect(box)
            pen = QPen(color, 2 if index != self._selected else 3)
            if index == self._selected:
                pen.setColor(QColor(ACCENT))
            painter.setPen(pen)
            painter.drawRect(rect)

            name = self._class_names[box.cls] if 0 <= box.cls < len(self._class_names) else str(box.cls)
            text = name
            metrics = painter.fontMetrics()
            text_rect = metrics.boundingRect(text).adjusted(-4, -2, 4, 2)
            label_rect = QRect(rect.left(), max(0, rect.top() - text_rect.height()), text_rect.width(), text_rect.height())
            painter.fillRect(label_rect, QColor(color.red(), color.green(), color.blue(), 190))
            painter.setPen(QColor("#0b1016"))
            painter.drawText(label_rect, Qt.AlignmentFlag.AlignCenter, name)

        if self._drag_start is not None and self._drag_current is not None:
            rect = QRect(self._drag_start, self._drag_current).normalized()
            painter.setPen(QPen(QColor(WARN), 2, Qt.PenStyle.DashLine))
            painter.drawRect(rect)

        painter.end()

    def clear_boxes(self) -> None:
        self._boxes = []
        self._selected = -1
        self.boxesChanged.emit()
        self.selectionChanged.emit(-1)
        self.update()
