"""CUPTI provider: runs the ``gso-pmsample`` helper and feeds a RingBuffer.

The helper runs until stopped (``--seconds 0``) and is respawned only after it fails: a
respawn after the sudo cache expires would need a password. Leftover helpers are prevented by
closing its stdin (the only stop path behind ``docker exec -i``) and then terminating it.
Failures are retried with exponential backoff; the explained ones (no permission, no PM
sampling, sudo password) wait ``retry_max_s`` since retrying sooner cannot help.
"""

from __future__ import annotations

import collections
import os
import subprocess
import threading
import time
from collections.abc import Sequence

from gso.buffer import RingBuffer
from gso.counters import (
    CUPTI_METRIC,
    EXIT_NO_PERMISSION,
    EXIT_NO_PM_SAMPLING,
    KINDS,
    SOURCE,
    Header,
    explain_failure,
    parse_header_line,
    parse_row,
)
from gso.providers import _child
from gso.record import Quality, Record, Scope, unsupported


def _close_stdin(proc) -> None:
    try:
        proc.stdin.close()
    except (OSError, ValueError, AttributeError):
        pass


class CuptiProvider:
    def __init__(
        self,
        gpu_uuid: str,
        buffer: RingBuffer,
        cmd: Sequence[str],
        *,
        device: int | None = 0,
        uuid: str | None = None,
        interval_ms: int = 1000,
        popen=subprocess.Popen,
        clock_ns=time.time_ns,
        retry_min_s: float = 1.0,
        retry_max_s: float = 30.0,
        environ=None,
    ) -> None:
        if not 0 < retry_min_s <= retry_max_s:
            raise ValueError(
                f"need 0 < retry_min_s <= retry_max_s, got {retry_min_s!r}, {retry_max_s!r}"
            )
        self.gpu_uuid = gpu_uuid
        self._buffer = buffer
        self._cmd = list(cmd)
        self._device = device
        self._uuid = uuid
        self._interval_ms = interval_ms
        self._popen = popen
        self._environ = environ
        self._clock_ns = clock_ns
        self._retry_min_s = retry_min_s
        self._retry_max_s = retry_max_s
        self._proc = None
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self.error: str | None = None
        self.failures = 0
        self.last_failure: str | None = None
        self.header: Header | None = None

    @property
    def running(self) -> bool:
        t = self._thread
        return t is not None and t.is_alive()

    @property
    def trigger(self) -> str | None:
        return (self.header.trigger or None) if self.header else None

    def _argv(self) -> list[str]:
        target = (
            ["--uuid", self._uuid]
            if self._uuid
            else ["--device", str(self._device if self._device is not None else 0)]
        )
        return [
            *self._cmd,
            *target,
            "--interval-ms",
            str(self._interval_ms),
            "--seconds",
            "0",
        ]

    def _spawn_locked(self):
        if self._stop.is_set():
            return None
        try:
            proc = self._popen(
                self._argv(),
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
                encoding="utf-8",
                errors="replace",
                env={
                    **(os.environ if self._environ is None else self._environ),
                    "LC_ALL": "C",
                },
            )
        except OSError as e:
            self.error = f"failed to start gso-pmsample: {e}"
            return None
        self._proc = proc
        return proc

    def start(self) -> None:
        with self._lock:
            if self.running:
                return
            self.error = None
            self.failures = 0
            self.last_failure = None
            self.header = None
            self._stop.clear()
            proc = self._spawn_locked()
            if proc is None:
                return
            self._thread = threading.Thread(
                target=self._run, args=(proc,), name="gso-cupti", daemon=True
            )
            self._thread.start()

    def _emit(self, row: dict[str, float | None], header: Header) -> None:
        ts = self._clock_ns()
        for kind in KINDS:
            metric = CUPTI_METRIC[kind]
            if kind not in header.fields or kind in header.dropped:
                rec = unsupported(ts, self.gpu_uuid, metric, "%", SOURCE, Scope.DEVICE)
            else:
                v = row.get(kind)
                rec = Record(
                    ts,
                    self.gpu_uuid,
                    metric,
                    v,
                    "%",
                    SOURCE,
                    Scope.DEVICE,
                    Quality.DROPPED if v is None else Quality.MEASURED,
                )
            self._buffer.push(rec)

    def _shutdown(self, proc) -> None:
        _close_stdin(proc)
        _child.reap(proc)

    def _fail(self, msg: str) -> None:
        self.failures += 1
        self.last_failure = msg
        self.error = msg

    def _run(self, proc) -> None:
        delay = self._retry_min_s
        try:
            while not self._stop.is_set():
                explained = False
                if proc is None:
                    self._fail(self.error or "failed to start gso-pmsample")
                    good = False
                else:
                    good, explained = self._consume(proc)
                    proc = None
                if self._stop.is_set():
                    break
                if good:
                    delay = self._retry_min_s
                else:
                    wait_s = self._retry_max_s if explained else delay
                    if self._stop.wait(wait_s):
                        break
                    delay = min(delay * 2, self._retry_max_s)
                with self._lock:
                    proc = self._spawn_locked()
        except Exception as e:  # noqa: BLE001 - reader must never die silently
            if not self._stop.is_set():
                self.error = f"{type(e).__name__}: {e}"
            p = proc if proc is not None else self._proc
            if p is not None:
                self._shutdown(p)

    def _consume(self, proc) -> tuple[bool, bool]:
        """Read one child to its end. Returns ``(clean_after_rows, explained_failure)``."""
        header = Header()
        self.header = header
        tail: collections.deque[str] = collections.deque(maxlen=5)
        rows = 0
        it = iter(proc.stdout)
        while True:
            try:
                line = next(it)
            except StopIteration:
                break
            except (OSError, ValueError):
                break
            if parse_header_line(line, header):
                continue
            row = parse_row(line, header.fields)
            if row is None:
                if line.strip():
                    tail.append(line.strip())
                continue
            rows += 1
            if rows == 1:
                self.error = None
            self._emit(row, header)
        try:
            rc = proc.wait(timeout=2)
        except (subprocess.TimeoutExpired, OSError):
            rc = proc.poll()
        self._shutdown(proc)
        if self._stop.is_set():
            return False, False
        if rc == 0 and rows > 0:
            return True, False
        text = "\n".join(tail)
        if rc == 0:
            self._fail(
                "gso-pmsample stream ended without data"
                + (f": {tail[-1]}" if tail else "")
            )
            return False, False
        self._fail(explain_failure(rc, text))
        explained = (
            rc in (EXIT_NO_PERMISSION, EXIT_NO_PM_SAMPLING)
            or "a password is required" in text
        )
        return False, explained

    def stop(self) -> None:
        with self._lock:
            self._stop.set()
            proc, thread = self._proc, self._thread
        if proc is not None:
            self._shutdown(proc)
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=2)
        if proc is not None:
            self._shutdown(proc)
