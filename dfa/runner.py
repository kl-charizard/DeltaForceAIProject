"""Generic subprocess job runner shared by training, export and validation."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from .worker import RESULT_FILE_ENV, RESULT_PREFIX


def _worker_command(action: str, payload_path: Path) -> list[str]:
    if getattr(sys, "frozen", False):
        return [sys.executable, "--worker", action, str(payload_path)]
    return [sys.executable, "-m", "dfa.worker", action, str(payload_path)]


@dataclass
class JobResult:
    ok: bool = False
    data: dict | None = None
    error: str = ""
    returncode: int | None = None


class Job:
    """Runs a worker action in a child process and streams its output."""

    def __init__(
        self,
        action: str,
        payload: dict,
        on_log: Callable[[str], None] | None = None,
        on_done: Callable[[JobResult], None] | None = None,
        cwd: Path | None = None,
    ) -> None:
        self.action = action
        self.payload = payload
        self.on_log = on_log
        self.on_done = on_done
        self.cwd = cwd
        self.result = JobResult()
        self._process: subprocess.Popen | None = None
        self._thread: threading.Thread | None = None
        self._cancelled = False
        self._payload_path: Path | None = None

    @property
    def running(self) -> bool:
        return self._process is not None and self._process.poll() is None

    def start(self) -> None:
        handle, name = tempfile.mkstemp(prefix="dfa_job_", suffix=".json")
        os.close(handle)
        payload_path = Path(name)
        payload_path.write_text(json.dumps(self.payload), encoding="utf-8")
        self._payload_path = payload_path

        self._result_path = payload_path.with_suffix(".result.json")
        env = dict(os.environ)
        env["PYTHONUNBUFFERED"] = "1"
        env["PYTHONIOENCODING"] = "utf-8"
        env[RESULT_FILE_ENV] = str(self._result_path)
        env.setdefault("YOLO_VERBOSE", "true")

        creationflags = 0
        if os.name == "nt":
            creationflags = subprocess.CREATE_NO_WINDOW

        self._process = subprocess.Popen(
            _worker_command(self.action, payload_path),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            cwd=str(self.cwd) if self.cwd else None,
            env=env,
            creationflags=creationflags,
        )
        self._thread = threading.Thread(target=self._pump, name=f"job-{self.action}", daemon=True)
        self._thread.start()

    def _pump(self) -> None:
        process = self._process
        assert process is not None and process.stdout is not None
        try:
            for raw in process.stdout:
                line = raw.rstrip("\r\n")
                if line.startswith(RESULT_PREFIX):
                    try:
                        self.result.data = json.loads(line[len(RESULT_PREFIX) :])
                        self.result.ok = bool(self.result.data.get("ok"))
                        if not self.result.ok:
                            self.result.error = str(self.result.data.get("error", "unknown error"))
                    except json.JSONDecodeError:
                        pass
                    continue
                if line.strip() and self.on_log is not None:
                    self.on_log(line)
        finally:
            process.stdout.close()
            self.result.returncode = process.wait()
            if self.result.data is None:
                self._read_result_file()
            if self.result.data is None:
                if self._cancelled:
                    self.result.error = "cancelled"
                elif self.result.returncode != 0:
                    self.result.error = f"process exited with code {self.result.returncode}"
                else:
                    self.result.ok = True
            if self._payload_path is not None:
                self._payload_path.unlink(missing_ok=True)
            result_path = getattr(self, "_result_path", None)
            if result_path is not None:
                result_path.unlink(missing_ok=True)
            if self.on_done is not None:
                self.on_done(self.result)

    def _read_result_file(self) -> None:
        path = getattr(self, "_result_path", None)
        if path is None or not path.exists():
            return
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return
        self.result.data = data
        self.result.ok = bool(data.get("ok"))
        if not self.result.ok:
            self.result.error = str(data.get("error", "unknown error"))

    def cancel(self) -> None:
        self._cancelled = True
        process = self._process
        if process is None or process.poll() is not None:
            return
        if os.name == "nt":
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(process.pid)],
                capture_output=True,
                creationflags=subprocess.CREATE_NO_WINDOW,
            )
        else:
            process.terminate()

    def wait(self, timeout: float | None = None) -> JobResult:
        if self._thread is not None:
            self._thread.join(timeout=timeout)
        return self.result
