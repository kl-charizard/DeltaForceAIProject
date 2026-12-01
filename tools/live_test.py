"""Launch the GUI, start the aim loop in dry-run mode, and capture the result."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication

from dfa.settings import AppSettings
from gui.main_window import MainWindow

OUT = Path(__file__).resolve().parent / "shots"


def main() -> int:
    OUT.mkdir(exist_ok=True)
    app = QApplication(sys.argv[:1])
    settings = AppSettings.load()
    settings.aim.trigger_key = "shift"
    settings.aim.trigger_mode = "hold"
    window = MainWindow(settings)
    window.resize(1360, 900)
    window.tabs.setCurrentIndex(0)
    window.show()

    run_tab = window.run_tab
    run_tab.dry_check.setChecked(True)
    run_tab.key_combo.setCurrentIndex(max(0, run_tab.key_combo.findData("shift")))

    def start() -> None:
        run_tab.start()
        print("started, model:", run_tab.model_combo.currentText())

    def snap(name: str) -> None:
        window.grab().save(str(OUT / name))
        stats = run_tab._last_stats
        print(f"{name}: fps={stats.fps:.1f} infer={stats.infer_ms:.1f}ms frames={stats.frames} err={stats.error!r}")

    def finish() -> None:
        snap("live_run.png")
        run_tab.stop()
        app.quit()

    QTimer.singleShot(500, start)
    QTimer.singleShot(16000, finish)
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
