"""Tegra provider: Jetson Orin iGPU를 sysfs/procfs에서 샘플링한다(root 불필요).

읽을 수 없는 값은 지표 단위로 내려앉는다: 파일이 없으면 UNSUPPORTED, 있는데 읽기에
실패하면(EAGAIN 포함) DROPPED. 예외가 TUI까지 올라가지 않는다. 프로세스 목록은
``<root>/proc/*/fd``에서 GPU 디바이스 노드를 연 프로세스를 찾는다.
"""

from __future__ import annotations

import os
import re
import time
from collections.abc import Callable

from gso.record import Quality, Record, Scope, unsupported
from gso.tegra import TegraInfo, query_power_mode

SOURCE = "tegra"
PROC_SCAN_EVERY_S = 5
POWER_MODE_REFRESH_S = 30
GPU_DEVICES = (
    "/dev/nvhost-gpu",
    "/dev/nvhost-as-gpu",
    "/dev/nvgpu/igpu0/channel",
    "/dev/nvgpu/igpu0/as",
    "/dev/nvgpu/igpu0/tsg",
)


def _default_read_text(path: str) -> str:
    with open(path, encoding="utf-8", errors="replace") as f:
        return f.read()


class _Missing(Exception):
    """The file does not exist (as opposed to existing but unreadable)."""


class TegraProvider:
    def __init__(
        self,
        info: TegraInfo,
        uuid: str,
        root: str = "/",
        read_text: Callable[[str], str] | None = None,
        power_mode_query: Callable[[], str | None] | None = None,
        clock_s: Callable[[], float] = time.monotonic,
    ) -> None:
        self._info = info
        self._uuid = uuid
        self._root = root
        self._read_text = read_text or _default_read_text
        self._query = power_mode_query or query_power_mode
        self._clock = clock_s
        self.power_mode: str | None = None
        self._mode_at: float | None = None
        self._scan_at: float | None = None
        self._procs: list[int] = []

    # -- 수명주기 -------------------------------------------------------
    def open(self) -> None:
        self._refresh_power_mode()

    def close(self) -> None:
        pass

    def __enter__(self):
        self.open()
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def _refresh_power_mode(self) -> None:
        self._mode_at = self._clock()
        try:
            mode = self._query()
        except Exception:  # noqa: BLE001 - never stop sampling over nvpmodel
            mode = None
        if mode:
            self.power_mode = mode

    # -- 레코드 ---------------------------------------------------------
    def _rec(
        self, now_ns, metric, value, unit, scope, pid=None, quality=Quality.MEASURED
    ):
        return Record(
            now_ns, self._uuid, metric, value, unit, SOURCE, scope, quality, pid=pid
        )

    def _unsup(self, now_ns, metric, unit, scope, pid=None):
        return unsupported(now_ns, self._uuid, metric, unit, SOURCE, scope, pid=pid)

    def _dropped(self, now_ns, metric, unit, scope, pid=None):
        return self._rec(now_ns, metric, None, unit, scope, pid, Quality.DROPPED)

    # -- 읽기 도우미 ----------------------------------------------------
    def _text(self, path: str) -> str:
        try:
            return self._read_text(path)
        except FileNotFoundError as e:
            raise _Missing from e

    def _num(self, path: str | None, scale: float) -> float:
        if path is None:
            raise _Missing
        return float(self._text(path).strip()) / scale

    def _power_w(self, rail) -> float:
        if rail is None:
            raise _Missing
        mv = float(self._text(rail.volt_path).strip())
        ma = float(self._text(rail.curr_path).strip())
        return mv * ma / 1e6

    def _mem_used_mib(self) -> float:
        text = self._text(os.path.join(self._root, "proc/meminfo"))
        total = re.search(r"^MemTotal:\s+(\d+)\s*kB", text, re.MULTILINE)
        avail = re.search(r"^MemAvailable:\s+(\d+)\s*kB", text, re.MULTILINE)
        if not total or not avail:
            raise ValueError("meminfo")
        return (int(total.group(1)) - int(avail.group(1))) / 1024

    def _clock_pct(self) -> float:
        hw = self._info.hw_max_mhz
        if not hw:
            raise _Missing
        return (
            self._num(os.path.join(self._info.devfreq_dir, "cur_freq"), 1e6) / hw * 100
        )

    # -- 샘플링 ---------------------------------------------------------
    def sample(self, now_ns: int) -> list[Record]:
        now = self._clock()
        if self._mode_at is None or now - self._mode_at >= POWER_MODE_REFRESH_S:
            self._refresh_power_mode()
        recs = self._device_records(now_ns)
        recs.extend(self._process_records(now_ns, now))
        return recs

    def _device_records(self, now_ns: int) -> list[Record]:
        i = self._info
        fd = i.devfreq_dir
        queries: list[tuple[str, str, Callable[[], float] | None]] = [
            ("gpu.util", "%", lambda: self._num(i.load_path, 10)),
            ("gpu.mem_used", "MiB", self._mem_used_mib),
            ("gpu.power", "W", lambda: self._power_w(i.gpu_rail)),
            ("gpu.temp", "C", lambda: self._num(i.gpu_temp_path, 1000)),
            ("gpu.temp_tj", "C", lambda: self._num(i.tj_temp_path, 1000)),
            ("gpu.clock", "MHz", lambda: self._num(os.path.join(fd, "cur_freq"), 1e6)),
            (
                "gpu.clock_max",
                "MHz",
                lambda: self._num(os.path.join(fd, "max_freq"), 1e6),
            ),
            ("gpu.clock_pct", "%", self._clock_pct),
            ("board.power", "W", lambda: self._power_w(i.board_rail)),
            ("gpu.enc_util", "%", None),
            ("gpu.dec_util", "%", None),
        ]
        out = []
        for metric, unit, query in queries:
            if query is None:
                out.append(self._unsup(now_ns, metric, unit, Scope.DEVICE))
                continue
            try:
                value = query()
            except _Missing:
                out.append(self._unsup(now_ns, metric, unit, Scope.DEVICE))
            except (OSError, ValueError, ArithmeticError):
                out.append(self._dropped(now_ns, metric, unit, Scope.DEVICE))
            else:
                out.append(self._rec(now_ns, metric, value, unit, Scope.DEVICE))
        return out

    def _scan(self) -> list[int]:
        proc = os.path.join(self._root, "proc")
        try:
            names = os.listdir(proc)
        except OSError:
            return []
        pids = []
        for name in names:
            if not name.isdigit():
                continue
            fd_dir = os.path.join(proc, name, "fd")
            try:
                entries = os.listdir(fd_dir)
            except OSError:  # PermissionError (other users) or exited process
                continue
            for e in entries:
                try:
                    target = os.readlink(os.path.join(fd_dir, e))
                except OSError:
                    continue
                if target in GPU_DEVICES:
                    pids.append(int(name))
                    break
        return sorted(pids)

    def _process_records(self, now_ns: int, now: float) -> list[Record]:
        if self._scan_at is None or now - self._scan_at >= PROC_SCAN_EVERY_S:
            self._scan_at = now
            self._procs = self._scan()
        out: list[Record] = []
        P = Scope.PROCESS
        for pid in self._procs:
            out.append(self._unsup(now_ns, "proc.mem_used", "MiB", P, pid))
            out.append(self._rec(now_ns, "proc.is_mps", 0.0, "", P, pid))
            out.append(self._unsup(now_ns, "proc.sm_util", "%", P, pid))
        return out
