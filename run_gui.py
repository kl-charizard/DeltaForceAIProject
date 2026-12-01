"""Delta Force AI launcher.

GUI:      python run_gui.py
Frozen:   DeltaForceAI.exe
Worker:   python run_gui.py --worker train payload.json   (used internally)
"""

from __future__ import annotations

import multiprocessing
import sys


def ensure_std_streams() -> None:
    """Give sys.stdout/stderr a real target in a windowed build.

    A PyInstaller ``console=False`` exe has ``sys.stdout is None``. Anything that
    writes to it then fails - ultralytics' tqdm calls ``self.file.write`` inside
    the training loop and raises ``AttributeError: 'NoneType' object has no
    attribute 'write'``. Redirecting to a log file keeps training working and
    still captures the output for diagnosis.
    """
    if sys.stdout is not None and sys.stderr is not None:
        return

    from pathlib import Path

    stream = None
    try:
        base = Path(sys.executable).resolve().parent if getattr(sys, "frozen", False) else Path(__file__).resolve().parent
        log_dir = base / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        stream = open(log_dir / "runtime.log", "a", buffering=1, encoding="utf-8", errors="replace")
    except Exception:  # noqa: BLE001
        import io

        stream = io.StringIO()

    if sys.stdout is None:
        sys.stdout = stream
    if sys.stderr is None:
        sys.stderr = stream


def run_selftest(out_dir: str, do_train: bool = False) -> int:
    """Headless smoke test for the packaged app.

    Renders every tab to PNG and runs one real inference, then writes
    selftest.json. Used to verify a frozen build without a visible desktop.
    """
    import json
    import traceback
    from pathlib import Path

    from PySide6.QtWidgets import QApplication

    from dfa import __version__, env, paths
    from dfa.settings import AppSettings
    from gui.main_window import MainWindow

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    report: dict = {"version": __version__, "frozen": bool(getattr(sys, "frozen", False)), "ok": False}

    try:
        app = QApplication(sys.argv[:1])
        settings = AppSettings.load()
        window = MainWindow(settings)
        window.resize(1360, 900)
        window.show()
        app.processEvents()

        shots = []
        for index in range(window.tabs.count()):
            window.tabs.setCurrentIndex(index)
            app.processEvents()
            name = window.tabs.tabText(index).lower().replace(" ", "_")
            target = out / f"{index}_{name}.png"
            window.grab().save(str(target))
            shots.append(target.name)
        report["screenshots"] = shots

        from dfa.detector import Detector

        detector = Detector(
            model_path=settings.model.model_path or None,
            backend=settings.model.backend,
            imgsz=settings.model.imgsz,
            half=settings.model.half,
        )
        report["model"] = detector.describe()
        report["class_names"] = detector.class_names()
        report["median_ms"] = round(detector.benchmark(10), 2)

        report["env"] = env.version_report()
        report["root"] = str(paths.ROOT)
        window.close()

        if do_train:
            # Exercises the child-process worker path, which is where a frozen
            # build is most likely to break (multiprocessing + DataLoader).
            from dfa.trainer import build_payload
            from dfa.worker import run_train

            yaml_path = paths.DATASET_DIR / "data.yaml"
            if not yaml_path.exists():
                report["train"] = "skipped: no dataset"
            else:
                settings.train.epochs = 1
                settings.train.workers = 2
                settings.train.batch = 4
                settings.train.run_name = "selftest"
                payload = build_payload(settings.train, yaml_path, "selftest")
                code = run_train(payload)
                report["train"] = {"exit": code, "run_dir": payload["kwargs"]["project"] + "/selftest"}

        report["ok"] = True
    except Exception:  # noqa: BLE001
        report["error"] = traceback.format_exc()

    (out / "selftest.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return 0 if report.get("ok") else 1


def main(argv: list[str]) -> int:
    if len(argv) >= 2 and argv[1] == "--worker":
        from dfa.worker import main as worker_main

        return worker_main(argv[1:])

    if len(argv) >= 2 and argv[1] == "--selftest":
        rest = [a for a in argv[2:] if not a.startswith("--")]
        return run_selftest(rest[0] if rest else "selftest", do_train="--train" in argv)

    from dfa.capture import enable_dpi_awareness

    enable_dpi_awareness()

    from PySide6.QtCore import Qt
    from PySide6.QtGui import QIcon
    from PySide6.QtWidgets import QApplication

    from dfa import paths
    from dfa.settings import AppSettings
    from gui.main_window import MainWindow

    paths.ensure_dirs()
    settings = AppSettings.load()

    QApplication.setHighDpiScaleFactorRoundingPolicy(
        Qt.HighDpiScaleFactorRoundingPolicy.PassThrough
    )
    app = QApplication(sys.argv[:1])
    app.setApplicationName("Delta Force AI")
    app.setOrganizationName("DeltaForceAI")

    icon_path = paths.resource_path("assets", "app.ico")
    if icon_path.exists():
        app.setWindowIcon(QIcon(str(icon_path)))

    window = MainWindow(settings)
    if icon_path.exists():
        window.setWindowIcon(QIcon(str(icon_path)))
    window.show()

    if len(argv) > 1 and argv[1] == "--tab":
        names = {"run": 0, "label": 1, "dataset": 2, "train": 3, "export": 4, "settings": 5}
        if len(argv) > 2:
            window.tabs.setCurrentIndex(names.get(argv[2], 0))

    return app.exec()


if __name__ == "__main__":
    multiprocessing.freeze_support()
    ensure_std_streams()
    sys.exit(main(sys.argv))
