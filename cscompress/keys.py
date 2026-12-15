"""Watch the keyboard for one stop key (default Ctrl+F) in a background thread.

Works in a normal terminal on Windows (msvcrt) and on Linux/macOS (termios).
When the input is not a terminal (e.g. piped or run from another program) the
watcher does nothing; Ctrl+C still works there.

Some terminals use Ctrl+F themselves ("Find" in VS Code's terminal and in the
legacy Windows console when "Ctrl key shortcuts" is on). Then pick another key
with --stop-key esc or --stop-key q.
"""
from __future__ import annotations

import os
import sys
import threading

KEYS = {"ctrl+f": "\x06", "esc": "\x1b", "q": "q"}


class KeyWatcher:
    """with KeyWatcher("ctrl+f", on_press): ...   - calls on_press() each time the key is pressed."""

    def __init__(self, key: str = "ctrl+f", on_press=lambda: None):
        if key not in KEYS:
            raise ValueError(f"stop key must be one of: {', '.join(KEYS)}")
        self.key, self.char, self.on_press = key, KEYS[key], on_press
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._restore = None
        self.active = False

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, *exc):
        self.stop()

    def start(self) -> None:
        if not sys.stdin or not sys.stdin.isatty():
            return
        target = self._loop_windows if os.name == "nt" else self._loop_posix
        if os.name != "nt" and not self._enter_cbreak():
            return
        self.active = True
        self._thread = threading.Thread(target=target, name="csa-keys", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=0.5)
        if self._restore:
            self._restore()
            self._restore = None
        self.active = False

    # ------------------------------------------------------------ Windows
    def _loop_windows(self) -> None:
        import msvcrt
        while not self._stop.wait(0.05):
            while msvcrt.kbhit():
                ch = msvcrt.getwch()
                if ch in ("\x00", "\xe0"):              # arrow / function keys: two codes, skip both
                    msvcrt.getwch()
                    continue
                if ch == self.char or (self.char == "q" and ch == "Q"):
                    self.on_press()

    # ------------------------------------------------------------ Linux / macOS
    def _enter_cbreak(self) -> bool:
        try:
            import termios
            import tty
            fd = sys.stdin.fileno()
            old = termios.tcgetattr(fd)
            tty.setcbreak(fd)                            # keys arrive one by one; Ctrl+C still works
            self._restore = lambda: termios.tcsetattr(fd, termios.TCSADRAIN, old)
            return True
        except Exception:  # noqa: BLE001
            return False

    def _loop_posix(self) -> None:
        import select
        fd = sys.stdin.fileno()
        while not self._stop.is_set():
            ready, _, _ = select.select([fd], [], [], 0.05)
            if not ready:
                continue
            ch = os.read(fd, 1).decode("latin-1", "ignore")
            if ch == self.char or (self.char == "q" and ch == "Q"):
                self.on_press()
