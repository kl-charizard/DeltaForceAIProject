"""Main application window."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QAction, QIcon, QPixmap
from PySide6.QtWidgets import QMainWindow, QMessageBox, QTabWidget, QWidget

from dfa import __version__, paths
from dfa.settings import AppSettings

from .tabs.dataset_tab import DatasetTab
from .tabs.export_tab import ExportTab
from .tabs.label_tab import LabelTab
from .tabs.run_tab import RunTab
from .tabs.settings_tab import SettingsTab
from .tabs.train_tab import TrainTab
from .theme import ACCENT, DARK_QSS, TEXT_DIM


class MainWindow(QMainWindow):
    def __init__(self, settings: AppSettings) -> None:
        super().__init__()
        self.settings = settings
        self.setWindowTitle(f"Delta Force AI - YOLO toolkit  v{__version__}")
        self.resize(1360, 900)
        self.setMinimumSize(1100, 720)
        self.setStyleSheet(DARK_QSS)

        paths.ensure_dirs()

        self.tabs = QTabWidget()
        self.setCentralWidget(self.tabs)

        self.run_tab = RunTab(settings)
        self.label_tab = LabelTab(settings)
        self.dataset_tab = DatasetTab(settings)
        self.train_tab = TrainTab(settings)
        self.export_tab = ExportTab(settings)
        self.settings_tab = SettingsTab(settings)

        self.tabs.addTab(self.run_tab, "Run")
        self.tabs.addTab(self.label_tab, "Label")
        self.tabs.addTab(self.dataset_tab, "Dataset")
        self.tabs.addTab(self.train_tab, "Train")
        self.tabs.addTab(self.export_tab, "Export")
        self.tabs.addTab(self.settings_tab, "Settings")

        for tab in (self.run_tab, self.label_tab, self.dataset_tab, self.train_tab, self.export_tab, self.settings_tab):
            tab.status.connect(self.show_status)

        self.dataset_tab.datasetReady.connect(self._on_dataset_ready)
        self.train_tab.modelReady.connect(self._on_model_ready)
        self.export_tab.modelReady.connect(self._on_model_ready)
        self.settings_tab.applied.connect(self._on_settings_applied)

        self._build_menu()
        status = self.statusBar()
        status.showMessage(f"Ready. Config: {paths.CONFIG_FILE}")

        self._active_model_badge = None
        self._refresh_badges()

    # ------------------------------------------------------------------- menu
    def _build_menu(self) -> None:
        menubar = self.menuBar()

        file_menu = menubar.addMenu("File")
        open_config = QAction("Open config folder", self)
        open_config.triggered.connect(self._open_config_folder)
        file_menu.addAction(open_config)

        save_action = QAction("Save settings", self)
        save_action.setShortcut("Ctrl+S")
        save_action.triggered.connect(self._save_all)
        file_menu.addAction(save_action)

        file_menu.addSeparator()
        quit_action = QAction("Exit", self)
        quit_action.setShortcut("Ctrl+Q")
        quit_action.triggered.connect(self.close)
        file_menu.addAction(quit_action)

        help_menu = menubar.addMenu("Help")
        about = QAction("About", self)
        about.triggered.connect(self._about)
        help_menu.addAction(about)

    def _open_config_folder(self) -> None:
        import os

        os.startfile(str(paths.ROOT))

    def _about(self) -> None:
        from dfa import env

        report = env.version_report()
        body = "\n".join(f"{k}: {v}" for k, v in report.items())
        QMessageBox.information(
            self,
            "About",
            f"Delta Force AI v{__version__}\n\nYOLO detection, labelling, training and aim assist.\n\n{body}",
        )

    # ---------------------------------------------------------------- wiring
    def _on_dataset_ready(self, yaml_path: str) -> None:
        self.train_tab.set_yaml(yaml_path)
        self.show_status(f"Dataset ready: {yaml_path}")

    def _on_model_ready(self, model_path: str) -> None:
        self.settings.model.model_path = paths.rel_to_root(model_path)
        self.run_tab.refresh_models()
        self.run_tab.model_combo.setCurrentText(self.settings.model.model_path)
        self.export_tab.refresh_models()
        self.settings.save()
        self.show_status(f"Active model: {Path(model_path).name}")

    def _on_settings_applied(self) -> None:
        self.run_tab.load_settings()
        self.label_tab.class_combo.clear()
        self.label_tab.class_combo.addItems(self.settings.classes)
        self.label_tab.canvas.set_class_names(self.settings.classes)

    def _refresh_badges(self) -> None:
        model = self.settings.model.model_path or "(none selected)"
        self.statusBar().showMessage(f"Model: {model}    |    Config: {paths.CONFIG_FILE}")

    def show_status(self, message: str) -> None:
        self.statusBar().showMessage(message, 6000)

    # ---------------------------------------------------------------- persist
    def _save_all(self) -> None:
        self.run_tab.save_settings()
        self.settings_tab.apply()
        self.show_status("Settings saved")

    def closeEvent(self, event) -> None:  # noqa: N802
        try:
            if self.run_tab.running:
                self.run_tab.stop()
            self.label_tab.save_settings()
            self.settings.save()
        finally:
            super().closeEvent(event)


def build_window(settings: AppSettings) -> MainWindow:
    return MainWindow(settings)
