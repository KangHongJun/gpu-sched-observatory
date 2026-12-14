"""Live metrics screen (F2). Reads only ``buffer.snapshot()`` and the collector's status."""

from __future__ import annotations

import asyncio
import shutil
import tempfile
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import ClassVar

from rich.text import Text
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Vertical, VerticalScroll
from textual.widgets import Static
from textual.worker import Worker, WorkerState

from gso.bench import report as bench_report
from gso.buffer import RingBuffer
from gso.capability import Capabilities, effective_counters
from gso.counters import CUPTI_METRIC, LABEL
from gso.record import Quality, Record
from gso.trace.container_session import (
    STILL_RECORDING,
    ContainerError,
    WrappedContainer,
    containers_on_gpu,
    list_wrapped,
    still_recording,
)
from gso.tui.capture_job import (
    CaptureOutcome,
    CaptureReport,
    CaptureRunner,
    container_runner,
    run_global_capture,
    run_job,
)
from gso.tui.timeline_view import (
    Choice,
    ConfirmCaptureScreen,
    capture_label,
    timeline_text,
)
from gso.tui.widgets import (
    NA,
    fmt_pct,
    fmt_power,
    fmt_temp,
    fmt_vram,
    latest,
    level_style,
    line_chart,
    meter,
    process_rows,
    time_axis,
)

# /proc/<pid>/comm is cut to 15 chars, so the MPS server appears as "nvidia-cuda-mps".
# The full name matches too. nvidia-cuda-mps-control truncates to the same prefix, but it
# never holds a compute context on the watched GPU, so it cannot cause a false ON.
MPS_COMM_PREFIX = "nvidia-cuda-mps"
_S = 1_000_000_000
HISTORY_MAX_S = 300  # the live buffer keeps about five minutes
# history charts: (label, metric, colour), one small chart each, in this order.
# SM Occupancy (dcgm.sm_occupancy) is still collected and exported, but not charted: it is
# a secondary figure that was easy to misread next to SM Active.
_CHART_DCGM = [
    ("GPU Active (GR)", "dcgm.gr_engine_active", "green"),
    ("SM Active", "dcgm.sm_active", "cyan"),
    ("Tensor Active", "dcgm.tensor_active", "magenta"),
    ("DRAM Active", "dcgm.dram_active", "yellow"),
]
# Jetson: no DCGM; the load and the clock against the hardware maximum
_CHART_TEGRA = [
    ("GPU Load", "gpu.util", "green"),
    ("GPU Clock % of max", "gpu.clock_pct", "cyan"),
]
# shown on top only when DCGM is unavailable, so the screen still has a measured line
_CHART_LOAD = ("GPU Load", "gpu.util", "white")
_CHART_NVML = ("GPU Util (NVML)", "gpu.util", "white")
_COUNTER_COLOURS = {
    "gr_active": "green",
    "sm_active": "cyan",
    "tensor_active": "magenta",
    "dram_active": "yellow",
    "sm_occupancy": "yellow",
}
NOTICE_S = 5
# (key, label, view it shows or None), drawn nvtop style: the key, then its label on a bar
FOOTER_KEYS = [
    ("F2", "Metrics", "F2"),
    ("F3", "Timeline", "F3"),
    ("F4", "Capture", None),
    ("F5", "Compare", "F5"),
    ("q", "Quit", None),
]
ACCENT = "#5fafaf"  # nvtop-like teal for badges, the table header and the key bar
_KEY_BAR = f"black on {ACCENT}"
_KEY_BAR_ACTIVE = "bold black on #87d75f"
_LABEL_W = 18  # chart legend column: "● label" on the first row, the value under it
_TICK_W = 4  # "100┤", "   │", "  0┤"
_AXIS_W = _LABEL_W + _TICK_W
EXIT_WAIT_S = 15
# quit during a container capture: nsys stop + docker cp can take long; wait this much at
# most, then exit and say the session may still be recording
CONTAINER_EXIT_WAIT_S = 40
CAPTURING = "캡처 중"  # DCGM charts stay visible but are marked while nsys runs (RESULTS, Task 8)


# (PIDs of the Processes rows) -> (gso-wrapped containers on this GPU, note or None)
ContainerFinder = Callable[[list[int]], tuple[list[WrappedContainer], str | None]]


def find_containers(pids: list[int]) -> tuple[list[WrappedContainer], str | None]:
    """Default finder (runs docker; call it off the UI thread)."""
    try:
        mine, _skipped = list_wrapped()
    except ContainerError as e:  # DockerUnavailable included: fall back to global
        return [], _first_line(str(e))
    return containers_on_gpu(mine, pids), None


def _first_line(msg: str) -> str:
    return next((ln.strip() for ln in msg.splitlines() if ln.strip()), "unknown error")


def _truncate(text: str, width: int) -> str:
    if width <= 0 or len(text) <= width:
        return text
    return text[: max(width - 3, 0)] + "..." if width > 3 else text[:width]


class GsoApp(App):
    CSS = """
    Screen { layout: vertical; }
    #header, #proc-table, #history, #footer { text-wrap: nowrap; text-overflow: clip; }
    #header { height: 2; padding: 0 1; }
    #metrics-view { height: 1fr; }
    #timeline-view { height: 1fr; display: none; overflow: hidden; }
    #compare-view { height: 1fr; display: none; overflow-x: auto; overflow-y: auto; }
    #compare-text { width: auto; height: auto; text-wrap: nowrap; text-overflow: clip; }
    #proc-table {
        height: auto; max-height: 12; min-height: 4; overflow: hidden;
        border: round #3a7a7a; border-title-style: bold; border-title-color: #87d7d7;
    }
    #history {
        height: 1fr; min-height: 8; overflow: hidden; padding: 0 1;
        border: round #3a7a7a; border-title-style: bold; border-title-color: #87d7d7;
        border-subtitle-color: #5f8787;
    }
    #status { height: 1; padding: 0 1; color: $warning; }
    #footer { height: 1; }
    """
    BINDINGS: ClassVar = [
        Binding("q", "quit", "Quit", show=False),
        Binding("ctrl+c", "quit", "Quit", show=False, priority=True),
        Binding("f2", "view('F2 Metrics')", show=False),
        Binding("f3", "view('F3 Timeline')", show=False),
        Binding("f4", "capture", show=False),
        Binding("f5", "view('F5 Compare')", show=False),
    ]

    def __init__(
        self,
        buffer: RingBuffer,
        caps: Capabilities,
        gpu_index: int,
        collector=None,
        interval_s: float = 1.0,
        dcgm_interval_ms: int = 1000,
        clock_ns=time.time_ns,
        capture_runner: CaptureRunner | None = None,
        capture_duration_s: int = 10,
        bench_dir: str | Path | None = None,
        container_finder: ContainerFinder | None = None,
        container_runner_factory: Callable[
            [WrappedContainer], CaptureRunner
        ] = container_runner,
    ) -> None:
        super().__init__()
        self._buffer = buffer
        self._caps = caps
        self._gpu_index = gpu_index
        self._collector = collector
        self._interval_s = interval_s
        self._clock_ns = clock_ns
        # a value is stale after three missed samples of the slower of the two sources
        self._max_age_ns = int(3 * max(interval_s, dcgm_interval_ms / 1000) * _S)
        # one chart column per sample of the slower source, never finer than 1 s
        self._bucket_ns = int(max(1.0, interval_s, dcgm_interval_ms / 1000) * _S)
        self._notice: tuple[str, int] | None = None
        self._runner = capture_runner or run_global_capture
        self._container_finder = container_finder or find_containers
        self._container_runner_factory = container_runner_factory
        self._finding = False  # F4 container discovery is running
        self._proc_pids: list[int] = []  # PIDs of the latest Processes rows
        self._job_runner: CaptureRunner = self._runner
        self._job_container: WrappedContainer | None = None
        self._gave_up = False  # quit stopped waiting for a container capture
        # set by the worker thread before ``_done``, so quit can read it right away
        self._job_outcome: CaptureOutcome | None = None
        self._capture_duration_s = capture_duration_s
        self._capture_report: CaptureReport | None = None
        self._capture_running = False
        self._capture_started = 0.0
        self._capture_error: str | None = None
        self._cancel = threading.Event()
        self._done = threading.Event()
        self._done.set()
        self._tmpdir: Path | None = None
        self._quitting = False
        self._view = "F2"
        self._compare_text = bench_report.view_text(bench_dir)  # static: read once

    @property
    def buffer(self) -> RingBuffer:
        return self._buffer

    @property
    def collector(self):
        return self._collector

    # -- layout -----------------------------------------------------------
    def compose(self) -> ComposeResult:
        yield Static("", id="header", markup=False)
        with Vertical(id="metrics-view"):  # nvtop order: charts, then the processes
            yield Static("", id="history", markup=False)
            yield Static("", id="proc-table", markup=False)
        yield Static("", id="timeline-view", markup=False)
        with VerticalScroll(id="compare-view"):
            yield Static(self._compare_text, id="compare-text", markup=False)
        yield Static("", id="status", markup=False)
        yield Static("", id="footer", markup=False)

    def on_mount(self) -> None:
        if self._collector is not None:
            self._collector.start()
        self.refresh_view()
        # the first frame is drawn before layout gives the widgets their sizes
        self.call_after_refresh(self.refresh_view)
        self.set_interval(self._interval_s, self.refresh_view)

    def on_resize(self) -> None:
        self.call_after_refresh(self.refresh_view)

    async def on_unmount(self) -> None:
        if self._collector is not None:
            self._collector.stop()
        self._cancel.set()  # ends a running capture through the wrapper's own cancel path
        if not self._gave_up:
            await asyncio.to_thread(self._done.wait, EXIT_WAIT_S)
        if self._tmpdir is not None:
            shutil.rmtree(self._tmpdir, ignore_errors=True)

    # -- actions ----------------------------------------------------------
    def _set_notice(self, text: str) -> None:
        self._notice = (text, self._clock_ns() + NOTICE_S * _S)

    def action_view(self, name: str) -> None:
        if name.startswith(("F2", "F3", "F5")):
            self._notice = None
            self._view = name[:2]
            self._show_view()
        else:
            self._set_notice(f"{name}: not available yet")
        self.refresh_view()

    def _show_view(self) -> None:
        self.query_one("#metrics-view").display = self._view == "F2"
        self.query_one("#timeline-view").display = self._view == "F3"
        self.query_one("#compare-view").display = self._view == "F5"

    def action_capture(self) -> None:
        if self._capture_running or self._finding:
            self._set_notice("capture already running")
            self.refresh_view()
        elif not isinstance(self.screen, ConfirmCaptureScreen):
            self._finding = True
            self.run_worker(
                self._find_and_confirm(list(self._proc_pids)),
                name="find-containers",
                exit_on_error=False,
            )

    async def _find_and_confirm(self, pids: list[int]) -> None:
        try:
            # the default finder runs docker: keep it off the UI thread
            containers, note = await asyncio.to_thread(self._container_finder, pids)
        except (ContainerError, OSError, ValueError) as e:  # F4 still offers global
            containers, note = [], _first_line(str(e))
        finally:
            self._finding = False
        if self._quitting or self._capture_running:
            return
        self.push_screen(
            ConfirmCaptureScreen(
                self._capture_duration_s, self._gpu_index, containers, note
            ),
            self._confirmed,
        )

    def _confirmed(self, choice: Choice) -> None:
        if choice is None or self._capture_running:
            return
        if choice == "global":
            self._job_runner, self._job_container = self._runner, None
        else:
            self._job_container = choice
            self._job_runner = self._container_runner_factory(choice)
        if self._tmpdir is None:
            self._tmpdir = Path(tempfile.mkdtemp(prefix="gso-capture-"))
        self._capture_error = None
        self._capture_running = True
        self._capture_started = time.monotonic()
        self._cancel.clear()
        self._job_outcome = None
        self._done.clear()
        self.run_worker(
            self._capture_job, thread=True, name="capture", exit_on_error=False
        )
        self.refresh_view()

    def _capture_job(self):
        # worker thread: nsys, SQLite loading and metric computation all happen here
        try:
            self._job_outcome = run_job(
                self._job_runner,
                self._capture_duration_s,
                self._tmpdir,
                self._caps,
                self._gpu_index,
                self._cancel,
            )
            return self._job_outcome
        finally:
            self._done.set()

    def on_worker_state_changed(self, event: Worker.StateChanged) -> None:
        if event.worker.name != "capture" or event.state not in (
            WorkerState.SUCCESS,
            WorkerState.ERROR,
            WorkerState.CANCELLED,
        ):
            return
        outcome = event.worker.result if event.state is WorkerState.SUCCESS else None
        self._capture_running = False
        if outcome is not None and outcome.report is not None:
            self._capture_report = outcome.report
        elif outcome is not None:
            self._capture_error = outcome.error
        elif event.state is WorkerState.ERROR:
            self._capture_error = f"capture failed: {event.worker.error}"
        if self.is_mounted:
            self.refresh_view()

    async def action_quit(self) -> None:
        if not self._capture_running and STILL_RECORDING in (self._capture_error or ""):
            self.exit(message=self._capture_error)  # an earlier stop failed
            return
        if self._capture_running:
            elapsed = time.monotonic() - self._capture_started
            self._quitting = True
            self.refresh_view()
            await asyncio.sleep(0.05)  # let the notice paint
            self._cancel.set()
            c = self._job_container
            if c is not None:
                # nsys stop and the in-container rm run even on cancel; bound the wait
                done = await asyncio.to_thread(self._done.wait, CONTAINER_EXIT_WAIT_S)
                if not done:
                    self._gave_up = True
                    self.exit(message=still_recording(c.name))
                    return
                err = self._job_outcome.error if self._job_outcome else None
                if (
                    err and STILL_RECORDING in err
                ):  # nsys stop failed on the cancel path
                    self.exit(message=err)
                    return
            else:
                wait = max(self._capture_duration_s - elapsed, 0) + EXIT_WAIT_S
                await asyncio.to_thread(self._done.wait, wait)
        self.exit()

    # -- rendering --------------------------------------------------------
    def _cstatus(self):
        return self._collector.status if self._collector is not None else None

    def _mps_state(self, rows, cst) -> str:
        """Per watched GPU, from its NVML process list: ON when any process there is an MPS
        client or the MPS server. The host-wide control-pipe answer is not the GPU's state."""
        if cst is not None and cst.nvml_error is not None:
            return NA
        names = cst.process_names if cst is not None else {}
        for r in rows:
            if r.is_mps or names.get(r.pid, "").startswith(MPS_COMM_PREFIX):
                return "ON"
        return "OFF"

    def _mps_host_daemon(self, cst) -> bool:
        if cst is not None and cst.mps is not None:
            return cst.mps.active
        return self._caps.mps_active

    def _gpu_name(self, cst) -> str:
        if cst is not None and cst.gpu_name:
            return cst.gpu_name
        for g in self._caps.gpus:
            if g.index == self._gpu_index:
                return g.name
        return NA

    def _gpu_info(self):
        return next((g for g in self._caps.gpus if g.index == self._gpu_index), None)

    def refresh_view(self) -> None:
        now = self._clock_ns()
        recs = self._buffer.snapshot(since_ns=now - (HISTORY_MAX_S + 2) * _S)
        cst = self._cstatus()
        age = self._max_age_ns

        def val(metric: str) -> float | None:
            r = latest(recs, metric, None, now_ns=now, max_age_ns=age)
            return None if r is None else r.value

        names = dict(cst.process_names) if cst is not None else {}
        rows = process_rows(recs, names, now, self._max_age_ns)
        self._proc_pids = [r.pid for r in rows]
        mps_state = self._mps_state(rows, cst)
        self.query_one("#header", Static).update(self._header_text(cst, mps_state, val))
        self.query_one("#timeline-view", Static).update(
            timeline_text(self._capture_report)
        )
        table = self.query_one("#proc-table", Static)
        title = f"Processes on GPU {self._gpu_index}"
        if self._global_report() is not None and mps_state != "ON":
            title += f" · CTX SW/s ({capture_label(self._capture_report)})"
        table.border_title = title
        table.update(self._process_text(rows, recs, now, mps_state == "ON"))
        self.query_one("#history", Static).update(self._history_text(recs, now))
        self.query_one("#status", Static).update(self._status_text(cst, now))
        self.query_one("#footer", Static).update(self._footer_text())

    def _header_text(self, cst, mps_state: str, val) -> Text:
        """Two lines, nvtop style: device badge, name, MPS and sensors; then the GPU and
        memory bars (NVML: whole-GPU utilisation and memory, which the charts do not show)."""
        width = max(
            20, self.query_one("#header", Static).size.width or self.size.width - 2
        )
        t = Text(no_wrap=True, overflow="crop")
        if self._is_tegra():
            return self._tegra_header(t, cst, val, width)
        t.append(f" GPU {self._gpu_index} ", style=f"bold {_KEY_BAR}")
        t.append(f" {self._gpu_name(cst)}", style="bold")
        mps_text = f"MPS {mps_state}"
        if mps_state != "ON" and self._mps_host_daemon(cst):
            mps_text += " (MPS daemon on host)"
        mps_style = {"ON": "bold yellow", "OFF": "green"}.get(mps_state, "dim")
        t.append("  ")
        t.append(mps_text, style=mps_style)
        sensors: list[tuple[str, str, str | None]] = [
            ("TEMP ", fmt_temp(val("gpu.temp")), None),
            ("POW ", self._power_text(val("gpu.power")), None),
            ("NVDEC ", fmt_pct(val("gpu.dec_util")), level_style(val("gpu.dec_util"))),
            ("NVENC ", fmt_pct(val("gpu.enc_util")), level_style(val("gpu.enc_util"))),
        ]
        right = "  ".join(k + v for k, v, _ in sensors)
        t.append(" " * max(2, width - len(t.plain) - len(right)))
        for i, (k, v, style) in enumerate(sensors):
            if i:
                t.append("  ")
            t.append(k, style="bold cyan")
            t.append(v, style=style if v != NA else "dim")

        util = val("gpu.util")
        used = val("gpu.mem_used")
        info = self._gpu_info()
        total = info.mem_total_mib if info is not None else None
        mem_pct = used / total * 100 if used is not None and total else None
        if used is None:
            mem_text = NA
        elif total:
            mem_text = f"{fmt_vram(used)}/{fmt_vram(total)}"
        else:
            mem_text = fmt_vram(used)
        half = (width - 2) // 2
        t.append("\n")
        for text, style in meter("GPU", util, fmt_pct(util), half):
            t.append(text, style=style)
        t.append("  ")
        for text, style in meter("MEM", mem_pct, mem_text, width - 2 - half):
            t.append(text, style=style)
        return t

    def _is_tegra(self) -> bool:
        return self._caps.platform == "tegra"

    def _tegra_header(self, t: Text, cst, val, width: int) -> Text:
        """Jetson: no MPS, NVDEC or NVENC; the clock, both temperatures and the GPU rail,
        then the GPU load and the shared RAM."""
        tg = self._caps.tegra
        info = self._gpu_info()
        mode = (cst.power_mode if cst is not None else None) or NA
        l4t = f"  L4T {info.driver}" if info is not None and info.driver else ""
        name = self._gpu_name(cst)

        clk, clk_max = val("gpu.clock"), val("gpu.clock_max")
        clk_text = f"{NA if clk is None else f'{clk:.0f}'} / "
        clk_text += f"{NA if clk_max is None else f'{clk_max:.0f}'} MHz"
        hw = tg.hw_max_mhz if tg is not None else None
        # compare the shown numbers: the hardware max can be 1300.5 and print as 1300
        capped = ""
        if (
            clk_max is not None
            and hw
            and clk_max < hw
            and f"{clk_max:.0f}" != f"{hw:.0f}"
        ):
            capped = f" (capped {clk_max:.0f} of {hw:.0f})"
        temp, tj = val("gpu.temp"), val("gpu.temp_tj")
        if temp is not None and tj is not None:
            temp_text = f"{temp:.0f} C (tj {tj:.0f})"
        elif tj is not None:
            temp_text = f"tj {tj:.0f} C"
        elif temp is not None:
            temp_text = f"{temp:.0f} C"
        else:
            temp_text = NA
        pw = val("gpu.power")
        rail = tg.gpu_rail.label if tg is not None and tg.gpu_rail else None
        rail_text = f" ({rail})" if rail else ""

        badge = f" GPU {self._gpu_index} "

        def parts(show_l4t: bool, name_w: int | None, show_rail: bool, show_cap: bool):
            nm = name
            if name_w is not None and len(nm) > name_w:
                nm = nm[: max(0, name_w - 1)] + "…" if name_w > 0 else ""
            left = badge + (f" {nm}" if nm else "") + (l4t if show_l4t else "")
            pow_text = NA
            if pw is not None:
                pow_text = f"{pw:.1f} W" + (rail_text if show_rail else "")
            right = [
                ("power mode ", mode),
                ("CLK ", clk_text + (capped if show_cap else "")),
                ("TEMP ", temp_text),
                ("POW ", pow_text),
            ]
            return left, nm, right

        def right_len(right) -> int:
            return len("  ".join(k + v for k, v in right))

        steps = [
            (True, None, True, True),
            (False, None, True, True),  # a: drop L4T
            (False, 16, True, True),  # b: model down to 16 chars
            (False, 16, False, True),  # c: drop the rail label
            (False, 16, False, False),  # d: drop the capped note
            (False, 0, False, False),  # e: model away
        ]
        for step in steps:
            left, nm, right = parts(*step)
            if len(left) + 2 + right_len(right) <= width:
                break
        else:
            left, nm, right = parts(*steps[-1])
        t.append(badge, style=f"bold {_KEY_BAR}")
        if nm:
            t.append(f" {nm}", style="bold")
        if step[0] or not l4t:
            t.append(l4t)
        t.append(" " * max(0, width - len(left) - right_len(right)))
        for i, (k, v) in enumerate(right):
            if i:
                t.append("  ")
            t.append(k, style="bold cyan")
            t.append(v, style=None if v != NA else "dim")

        util, used = val("gpu.util"), val("gpu.mem_used")
        total = info.mem_total_mib if info is not None else None
        ram_pct = used / total * 100 if used is not None and total else None
        if used is None:
            ram_text = NA
        elif total:
            ram_text = f"{fmt_vram(used)}/{fmt_vram(total)} shared"
        else:
            ram_text = f"{fmt_vram(used)} shared"
        half = (width - 2) // 2
        t.append("\n")
        for text, style in meter("GPU", util, fmt_pct(util), half):
            t.append(text, style=style)
        t.append("  ")
        for text, style in meter("RAM", ram_pct, ram_text, width - 2 - half):
            t.append(text, style=style)
        return t

    def _power_text(self, watts: float | None) -> str:
        """``135 / 230 W`` with the enforced limit when NVML gave one, else ``135 W``."""
        info = self._gpu_info()
        limit = info.power_limit_w if info is not None else None
        if watts is None or not limit:
            return fmt_power(watts)
        return f"{watts:.0f} / {limit:.0f} W"

    def _footer_text(self) -> Text:
        t = Text(no_wrap=True, overflow="crop")
        for key, label, view in FOOTER_KEYS:
            t.append(key, style="bold")
            t.append(
                f"{label} ", style=_KEY_BAR_ACTIVE if view == self._view else _KEY_BAR
            )
            t.append(" ")
        return t

    def _process_text(self, rows, recs: list[Record], now: int, mps_on: bool) -> Text:
        """nvtop-style table: a full-width header bar, then one row per process with the
        command last so it can use the rest of the line."""
        width = max(
            20, self.query_one("#proc-table", Static).size.width or self.size.width - 2
        )
        rates = self._ctx_rates() if not mps_on else {}
        out = Text(no_wrap=True, overflow="crop")
        head = f"{'PID':>8}  {'SM UTIL':>7}  {'VRAM':>6}  {'CTX SW/s':>9}  PROCESS"
        out.append(f"{head:<{width}}", style=f"bold {_KEY_BAR}")
        for r in rows:
            sm = NA if r.sm_util is None else f"{r.sm_util:.0f}%"
            if mps_on:
                ctx = "N/A (MPS)"
            else:
                rate = rates.get(r.pid)
                ctx = NA if rate is None else f"{rate:.1f}"
            out.append("\n")
            out.append(f"{r.pid:>8}", style="cyan")
            out.append("  ")
            out.append(f"{sm:>7}", style=level_style(r.sm_util) or "dim")
            out.append(f"  {fmt_vram(r.vram_mib):>6}  ")
            out.append(f"{ctx:>9}", style="dim" if ctx.startswith(NA) else None)
            out.append(f"  {r.name}", style="bold")
        if not rows:
            seen = latest(
                recs, "gpu.util", None, now_ns=now, max_age_ns=self._max_age_ns
            )
            out.append("\n")
            out.append(
                "(no GPU processes)" if seen is not None else NA, style="dim italic"
            )
        return out

    def _global_report(self) -> CaptureReport | None:
        """The last report when it came from a global capture (context switches)."""
        rep = self._capture_report
        return rep if rep is not None and rep.summary.get("mode") == "global" else None

    def _ctx_rates(self) -> dict[int, float | None]:
        rep = self._global_report()
        if rep is None:
            return {}
        pcs = rep.summary.get("ctx", {}).get("per_context", [])
        return {
            pc["pid"]: pc["restores_per_s"] for pc in pcs if pc.get("pid") is not None
        }

    def _series(
        self, recs: list[Record], metric: str, now: int, n: int
    ) -> list[float | None]:
        """The newest value per bucket for the last ``n`` buckets, oldest first."""
        out: list[float | None] = [None] * n
        newest = [-1] * n
        for r in recs:
            if r.metric != metric or r.pid is not None:
                continue
            b = (now - r.ts_ns) // self._bucket_ns
            if 0 <= b < n and r.ts_ns > newest[b]:
                newest[b] = r.ts_ns
                out[b] = r.value
        out.reverse()
        return out

    def _counter_charts(
        self, recs: list[Record], source: str, now: int
    ) -> list[tuple[str, str, str]]:
        """Counter charts for ``source``; for cupti the fourth is DRAM Active while a
        recent dram_active record is measured, else SM Occupancy."""
        if source != "cupti":
            return list(_CHART_DCGM)
        dram = latest(
            recs,
            CUPTI_METRIC["dram_active"],
            None,
            now_ns=now,
            max_age_ns=self._max_age_ns,
        )
        fourth = (
            "dram_active"
            if dram is not None and dram.quality is not Quality.UNSUPPORTED
            else "sm_occupancy"
        )
        return [
            (LABEL[k], CUPTI_METRIC[k], _COUNTER_COLOURS[k])
            for k in ("gr_active", "sm_active", "tensor_active", fourth)
        ]

    def _cupti_idle(self, recs: list[Record], cst, now: int) -> bool:
        """Jetson, cupti selected, collector reports an error and no recent cupti.* record."""
        if not self._is_tegra() or cst is None or not cst.counters_error:
            return False
        return not any(
            latest(recs, m, None, now_ns=now, max_age_ns=self._max_age_ns) is not None
            for m in CUPTI_METRIC.values()
        )

    def _history_text(self, recs: list[Record], now: int) -> Text:
        """One small 0-100 % chart per metric, stacked (small multiples): the DCGM lines
        sit close together under load, so overlaid lines would hide each other. The span
        and the capture mark go in the frame's title; each baseline carries the ages."""
        hist = self.query_one("#history", Static)
        plot_w = max(10, (hist.size.width or self.size.width - 4) - _AXIS_W)
        plot_h = max(2, hist.size.height or 6)
        bucket_s = self._bucket_ns / _S
        cols = min(plot_w, int(HISTORY_MAX_S / bucket_s))  # one bucket per cell
        plot_w = cols
        source = effective_counters(self._caps).source
        lines = self._counter_charts(recs, source, now)
        cst = self._cstatus()
        if source == "cupti" and self._cupti_idle(recs, cst, now):
            # Jetson without a running collector: keep today's charts, status shows why
            lines = list(_CHART_TEGRA)
        elif source == "cupti":
            lines.insert(0, _CHART_LOAD if self._is_tegra() else _CHART_NVML)
        elif source == "none":
            lines = list(_CHART_TEGRA) if self._is_tegra() else [_CHART_NVML]
        elif not self._caps.dcgm.available or (cst is not None and cst.dcgm_error):
            # DCGM missing at start or failing now (e.g. another profiler holds the GPU):
            # keep a measured line on screen instead of only empty DCGM charts
            lines.insert(0, _CHART_NVML)
        base, extra = divmod(plot_h, len(lines))  # spread the leftover rows

        title = f"History, 0-100 % · last {cols * bucket_s:.0f} s"
        if self._capture_running:
            title += f" · DCGM {CAPTURING}"
        hist.border_title = title

        out = Text(no_wrap=True, overflow="crop")
        first = True
        for i, (label, metric, colour) in enumerate(lines):
            panel_h = max(2, base + (1 if i < extra else 0))
            cur = latest(recs, metric, None, now_ns=now, max_age_ns=self._max_age_ns)
            value = fmt_pct(None if cur is None else cur.value)
            # nvtop style: the plot rows, then a dim 0 baseline closing the panel
            data_h = panel_h - 1
            grid = line_chart(self._series(recs, metric, now, cols), plot_w, data_h)
            grid.append(time_axis(plot_w, bucket_s))
            for r, row in enumerate(grid):
                if not first:
                    out.append("\n")
                first = False
                if r == 0:
                    out.append("● ", style=colour)
                    out.append(f"{label:<{_LABEL_W - 2}}", style="bold")
                elif r == 1:
                    out.append("  ")
                    style = f"bold {colour}" if value != NA else "dim"
                    out.append(f"{value:<{_LABEL_W - 2}}", style=style)
                else:
                    out.append(" " * _LABEL_W)
                if r == data_h:
                    out.append("   └" + row, style="dim")
                    continue
                tick = "100┤" if r == 0 else ("  0┤" if r == data_h - 1 else "   │")
                out.append(tick, style="dim")
                out.append(row, style=colour)
        return out

    def _status_text(self, cst, now: int) -> str:
        parts: list[str] = []
        if self._quitting and self._job_container is not None:
            parts.append(f"stopping nsys session in {self._job_container.name}…")
        elif self._quitting:
            parts.append("waiting for capture to finish…")
        elif self._capture_running:
            elapsed = int(time.monotonic() - self._capture_started)
            c = self._job_container
            if c is not None:
                k = min(elapsed, self._capture_duration_s)
                parts.append(
                    f"recording kernels in {c.name} · {k} / {self._capture_duration_s} s"
                )
            else:
                parts.append(f"capture running… {elapsed} s")
        elif self._capture_error:
            parts.append(f"capture: {self._capture_error}")
        if self._notice is not None and now < self._notice[1]:
            parts.append(self._notice[0])
        counters = effective_counters(self._caps)
        dcgm_err = None
        if counters.source != "dcgm":
            pass  # DCGM is not the counter source (Jetson, cupti, or turned off)
        elif cst is not None:
            dcgm_err = cst.dcgm_error
        elif not self._caps.dcgm.available:
            dcgm_err = self._caps.dcgm.reason or "unavailable"
        if dcgm_err:
            parts.append(f"DCGM: {dcgm_err}")
        if counters.source == "cupti":
            if cst is not None and cst.counters_error:
                parts.append(f"counters: {cst.counters_error}")
            elif cst is not None and cst.counters_trigger:
                parts.append(f"counters: cupti ({cst.counters_trigger})")
            else:
                parts.append("counters: cupti")
        elif counters.source == "none" and counters.reason:
            parts.append(f"counters: {counters.reason}")
        nvml_err = cst.nvml_error if cst is not None else self._caps.nvml_error
        if nvml_err:
            # the Tegra collector already prefixes its errors with "Tegra: "
            parts.append(nvml_err if self._is_tegra() else f"NVML: {nvml_err}")
        if self._buffer.dropped:
            parts.append(f"dropped: {self._buffer.dropped}")
        return _truncate(" | ".join(parts), self.size.width)
