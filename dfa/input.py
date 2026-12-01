"""Mouse and keyboard access via the Win32 API.

Adds two things the original script lacked:

* ``SendInput`` based relative movement instead of ``mouse_event``.
* Optional compensation for the Windows "Enhance pointer precision" curve. With
  it on, the same logical delta moves the cursor by a varying number of pixels,
  which makes any tuned PID feel inconsistent between machines. Reading the live
  ``SPI_GETMOUSE`` thresholds lets us invert the curve so a delta means pixels.
"""

from __future__ import annotations

import ctypes
from ctypes import wintypes

_user32 = ctypes.windll.user32

INPUT_MOUSE = 0
MOUSEEVENTF_MOVE = 0x0001
MOUSEEVENTF_ABSOLUTE = 0x8000
MOUSEEVENTF_MOVE_NOCOALESCE = 0x2000

SPI_GETMOUSE = 0x0003
SPI_GETMOUSESPEED = 0x0070

KEY_CODES: dict[str, int] = {
    "right_mouse": 0x02,
    "left_mouse": 0x01,
    "middle_mouse": 0x04,
    "x1_mouse": 0x05,
    "x2_mouse": 0x06,
    "shift": 0x10,
    "ctrl": 0x11,
    "alt": 0x12,
    "space": 0x20,
    "capslock": 0x14,
    "tab": 0x09,
    "end": 0x23,
    "home": 0x24,
    "insert": 0x2D,
    "delete": 0x2E,
    "escape": 0x1B,
    "shift_l": 0xA0,
    "ctrl_l": 0xA2,
    "alt_l": 0xA4,
}
for _i in range(1, 13):
    KEY_CODES[f"f{_i}"] = 0x6F + _i
for _ch in "abcdefghijklmnopqrstuvwxyz":
    KEY_CODES[_ch] = ord(_ch.upper())
for _d in "0123456789":
    KEY_CODES[_d] = ord(_d)

PANIC_CHOICES = ["end", "home", "insert", "delete", "escape", "f8", "f9", "f10", "f11", "f12"]

TRIGGER_CHOICES = [
    "right_mouse",
    "left_mouse",
    "middle_mouse",
    "x1_mouse",
    "x2_mouse",
    "shift",
    "ctrl",
    "alt",
    "space",
    "capslock",
    "tab",
    "escape",
    "c",
    "v",
    "q",
    "e",
    "f",
    "z",
    "x",
]


class MOUSEINPUT(ctypes.Structure):
    _fields_ = [
        ("dx", wintypes.LONG),
        ("dy", wintypes.LONG),
        ("mouseData", wintypes.DWORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ctypes.POINTER(wintypes.ULONG)),
    ]


class _INPUTUNION(ctypes.Union):
    _fields_ = [("mi", MOUSEINPUT)]


class INPUT(ctypes.Structure):
    _anonymous_ = ("u",)
    _fields_ = [("type", wintypes.DWORD), ("u", _INPUTUNION)]


class PointerAcceleration:
    """Reads and inverts the Windows pointer acceleration curve."""

    def __init__(self) -> None:
        self.refresh()

    def refresh(self) -> None:
        params = (ctypes.c_int * 3)()
        if _user32.SystemParametersInfoW(SPI_GETMOUSE, 0, ctypes.byref(params), 0):
            self.threshold1, self.threshold2, self.accel = params[0], params[1], params[2]
        else:
            self.threshold1, self.threshold2, self.accel = 6, 10, 1
        speed = wintypes.UINT()
        if _user32.SystemParametersInfoW(SPI_GETMOUSESPEED, 0, ctypes.byref(speed), 0):
            self.speed = int(speed.value) or 10
        else:
            self.speed = 10

    @property
    def enabled(self) -> bool:
        return bool(self.accel)

    def _factor(self, raw: float) -> float:
        magnitude = abs(raw)
        if not self.accel:
            return self.speed / 10.0
        if magnitude <= self.threshold1:
            return 1.0
        if magnitude <= self.threshold2:
            return 2.0
        return max(2.0, self.speed / 10.0)

    def to_raw(self, delta: float) -> float:
        """Invert the curve so ``delta`` becomes the on-screen pixel movement."""
        if not self.enabled:
            return delta
        raw = delta
        for _ in range(3):
            factor = self._factor(raw)
            if factor <= 0:
                break
            raw = delta / factor
        return raw

    def describe(self) -> str:
        if not self.enabled:
            return f"acceleration off (speed {self.speed}/20)"
        return f"acceleration on (thresholds {self.threshold1}/{self.threshold2}, speed {self.speed}/20)"


class Mouse:
    def __init__(self, compensate_acceleration: bool = True) -> None:
        self._accel = PointerAcceleration()
        self._compensate = compensate_acceleration

    def refresh(self) -> None:
        self._accel.refresh()

    @property
    def acceleration(self) -> PointerAcceleration:
        return self._accel

    def set_compensation(self, enabled: bool) -> None:
        self._compensate = enabled

    def move_relative(self, dx: int, dy: int) -> None:
        if dx == 0 and dy == 0:
            return
        if self._compensate:
            dx = int(round(self._accel.to_raw(dx)))
            dy = int(round(self._accel.to_raw(dy)))
            if dx == 0 and dy == 0:
                return
        event = INPUT(
            type=INPUT_MOUSE,
            mi=MOUSEINPUT(
                dx=dx,
                dy=dy,
                mouseData=0,
                dwFlags=MOUSEEVENTF_MOVE | MOUSEEVENTF_MOVE_NOCOALESCE,
                time=0,
                dwExtraInfo=None,
            ),
        )
        _user32.SendInput(1, ctypes.byref(event), ctypes.sizeof(INPUT))

    def position(self) -> tuple[int, int]:
        point = wintypes.POINT()
        _user32.GetCursorPos(ctypes.byref(point))
        return point.x, point.y


def key_code(name: str) -> int | None:
    return KEY_CODES.get(name.strip().lower())


def key_pressed(name: str) -> bool:
    code = key_code(name)
    if code is None:
        return False
    return _user32.GetAsyncKeyState(code) < 0


TRIGGER_MODES = ("hold", "toggle", "latch")
LATCHING_MODES = ("toggle", "latch")


class Trigger:
    """Hold, toggle, or latch behaviour for the aim key.

    ``toggle`` and ``latch`` both work on the key's rising edge, so a single tap
    engages the assist and it stays engaged after the key is released - which is
    what you want when the trigger doubles as the game's aim-down-sights key.
    The difference is in the engine, not here: ``latch`` also pins the lock to
    the body it acquired, while ``toggle`` keeps re-picking the nearest target.
    """

    def __init__(self, key: str = "right_mouse", mode: str = "hold") -> None:
        self.key = key
        self.mode = mode
        self._latched = False
        self._was_down = False

    def configure(self, key: str, mode: str) -> None:
        if key != self.key:
            self._latched = False
        self.key = key
        self.mode = mode

    def reset(self) -> None:
        self._latched = False
        self._was_down = False

    @property
    def latched(self) -> bool:
        return self._latched

    def active(self) -> bool:
        down = key_pressed(self.key)
        if self.mode in LATCHING_MODES:
            if down and not self._was_down:
                self._latched = not self._latched
            self._was_down = down
            return self._latched
        self._was_down = down
        self._latched = down
        return down
