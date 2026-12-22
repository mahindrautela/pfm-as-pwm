"""Cooperative GPU pause on macOS thermal pressure, using NSProcessInfo."""
import ctypes
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time

STATES = ("nominal", "fair", "serious", "critical")
_guard = None


def mac_reader():
    """The public thermalState property reports pressure, not a temperature."""
    if sys.platform != "darwin":
        raise RuntimeError("macOS thermal monitoring requires Darwin")
    ctypes.CDLL("/System/Library/Frameworks/Foundation.framework/Foundation")
    objc = ctypes.CDLL("/usr/lib/libobjc.A.dylib")
    ptr = ctypes.c_void_p
    for fn in (objc.objc_getClass, objc.sel_registerName):
        fn.argtypes, fn.restype = [ctypes.c_char_p], ptr
    get = ctypes.CFUNCTYPE(ptr, ptr, ptr)(("objc_msgSend", objc))
    state = ctypes.CFUNCTYPE(ctypes.c_long, ptr, ptr)(("objc_msgSend", objc))
    cls = objc.objc_getClass(b"NSProcessInfo")
    info = get(cls, objc.sel_registerName(b"processInfo"))
    if not info:
        raise RuntimeError("NSProcessInfo unavailable")
    selector = objc.sel_registerName(b"thermalState")
    def read():
        code = state(info, selector)
        if code not in range(len(STATES)):
            raise RuntimeError(f"Unexpected thermal state {code}")
        return STATES[code]
    return read


class ThermalGuard:
    def __init__(self, directory, reader=None, interval=5, cool_seconds=60):
        self.read = reader or mac_reader()
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.interval = interval
        self.cool_seconds = cool_seconds
        self.next_check = 0
        self.previous = None
        self.paused_seconds = 0.

    def check(self):
        if time.monotonic() < self.next_check:
            return
        started = cool_since = None
        while True:
            now = time.monotonic()
            try:
                state = self.read()
                if state not in STATES:
                    raise ValueError(state)
            except Exception as exc:
                state = "unknown"
                print("Thermal sensor unavailable", repr(exc), flush=True)
            if state not in ("nominal", "fair"):
                if started is None:
                    started = now
                cool_since = None
            elif started is not None:
                if cool_since is None:
                    cool_since = now
                if now - cool_since >= self.cool_seconds:
                    self.paused_seconds += now - started
                    started = None
            paused = started is not None
            record = dict(utc=datetime.now(timezone.utc).isoformat(), state=state,
                          paused=paused, pause_seconds=round(self.paused_seconds +
                                                           (now-started if paused else 0), 2))
            text = json.dumps(record) + "\n"
            with (self.directory/"thermal.jsonl").open("a", encoding="utf-8") as f:
                f.write(text)
            tmp = self.directory/"thermal.json.tmp"
            tmp.write_text(text, encoding="utf-8")
            tmp.replace(self.directory/"thermal.json")
            if (state, paused) != self.previous:
                print("Thermal", text.strip(), flush=True)
                self.previous = state, paused
            if not paused:
                self.next_check = now + self.interval
                return
            time.sleep(self.interval)


def enable(directory):
    global _guard
    _guard = ThermalGuard(directory)
    _guard.check()


def checkpoint():
    if _guard is not None:
        _guard.check()


def pause_seconds():
    return _guard.paused_seconds if _guard is not None else 0.


if __name__ == "__main__":
    print(mac_reader()())
