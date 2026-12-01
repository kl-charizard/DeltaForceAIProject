"""Render each tab of the GUI to PNG for visual verification."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication

from dfa import paths
from dfa.settings import AppSettings
from gui.main_window import MainWindow


def main() -> int:
    out_dir = Path(__file__).resolve().parent / "shots"
    out_dir.mkdir(exist_ok=True)

    app = QApplication(sys.argv[:1])
    settings = AppSettings.load()
    # These renders end up in the README, so show a repo-relative model path
    # instead of whatever absolute path this machine's config.json holds, and
    # show the latch mode rather than a stale value from an older config.
    settings.model.model_path = "runs/detect/delta_force_v6/weights/best.engine"
    settings.aim.trigger_mode = "latch"
    window = MainWindow(settings)
    window.resize(1360, 900)
    window.show()

    names = ["run", "label", "dataset", "train", "export", "settings"]

    def shoot(index: int = 0) -> None:
        if index >= len(names):
            app.quit()
            return
        window.tabs.setCurrentIndex(index)
        app.processEvents()
        pixmap = window.grab()
        target = out_dir / f"{index}_{names[index]}.png"
        pixmap.save(str(target))
        print(f"wrote {target} ({pixmap.width()}x{pixmap.height()})")
        QTimer.singleShot(120, lambda: shoot(index + 1))

    QTimer.singleShot(400, shoot)
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
