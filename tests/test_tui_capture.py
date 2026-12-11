import asyncio
import threading
import time

from textual.widgets import Button, Static

from gso.record import Quality, Record, Scope
from gso.trace.container_session import ContainerError, WrappedContainer
from gso.trace.nsys_capture import CaptureCancelled, CaptureError, CaptureUnavailable
from gso.tui import app as app_mod
from gso.tui.app import GsoApp
from gso.tui.capture_job import CaptureReport
from gso.tui.timeline_view import ConfirmCaptureScreen
from tests.test_tui_live import (
    NOW,
    add_procs,
    caps,
    full_buffer,
    screen_text,
    settle,
    text,
)

STARTED_NS = 1_700_000_000_000_000_000
TIMELINE = "GPU 1 | mode: global | window: 5.00 s | on-demand capture\n\n[hold] estimate\n    1420 |====    |\n"


def report():
    summary = {
        "mode": "global",
        "ctx": {"per_context": [{"pid": 1420, "restores_per_s": 123.456}]},
    }
    return CaptureReport(summary, TIMELINE, STARTED_NS, 5)


INFER = WrappedContainer("c0ffee" + "0" * 58, "infer", "infer", 4242)
K_TIMELINE = "GPU 2 | mode: container | window: 5.00 s\n\nkernels: 12 launches\n"


def kreport():
    summary = {
        "mode": "container",
        "container": "infer",
        "gpu": 2,
        "ctx": {"per_context": [{"pid": 1420, "restores_per_s": 77.7}]},
    }
    return CaptureReport(summary, K_TIMELINE, STARTED_NS, 5)


class FakeRunner:
    def __init__(self, rep=None, raises=None, block=False, ignore_cancel=False):
        self.rep, self.raises, self.block = rep or report(), raises, block
        self.ignore_cancel = ignore_cancel
        self.calls = []
        self.started = threading.Event()
        self.release = threading.Event()
        self.thread_names = []

    def __call__(self, duration_s, out_dir, caps_, gpu, cancel):
        self.calls.append((duration_s, gpu))
        self.thread_names.append(threading.current_thread().name)
        self.started.set()
        if self.block:
            while not (
                self.release.is_set() or (cancel.is_set() and not self.ignore_cancel)
            ):
                time.sleep(0.01)
            if cancel.is_set() and not self.ignore_cancel:
                raise CaptureCancelled("capture cancelled")
        if self.raises:
            raise self.raises
        return self.rep


class Finder:
    def __init__(self, containers=(), note=None, block=False):
        self.result = (list(containers), note)
        self.block = block
        self.calls = []
        self.release = threading.Event()

    def __call__(self, pids):
        self.calls.append(sorted(pids))
        if self.block:
            self.release.wait(5)
        return self.result


class Factory:
    def __init__(self, runner=None):
        self.runner = runner or FakeRunner(rep=kreport())
        self.calls = []

    def __call__(self, c):
        self.calls.append(c)
        return self.runner


_DEFAULT = object()


def make(runner, c=None, finder=_DEFAULT, factory=None, gpu=1):
    buf = full_buffer()
    add_procs(buf)
    return GsoApp(
        buf,
        c or caps(),
        gpu,
        clock_ns=lambda: NOW,
        capture_runner=runner,
        capture_duration_s=5,
        container_finder=Finder() if finder is _DEFAULT else finder,
        container_runner_factory=factory or Factory(),
    )


async def until(pilot, cond, tries=300):
    for _ in range(tries):
        if cond():
            return True
        await pilot.pause(0.02)
    return False


async def open_confirm(app, pilot):
    await pilot.press("f4")
    assert await until(pilot, lambda: isinstance(app.screen, ConfirmCaptureScreen))
    await settle(pilot)


async def start_capture(app, pilot):
    await open_confirm(app, pilot)
    await pilot.click("#capture-ok")


def confirm_text(app):
    return "\n".join(str(w.content) for w in app.screen.query(Static))


def buttons(app):
    return [str(b.label) for b in app.screen.query(Button)]


def row(app, pid):
    """Cells of one process row: PID, SM UTIL, VRAM, CTX SW/s, PROCESS."""
    return next(
        ln.split()
        for ln in text(app, "proc-table").splitlines()
        if ln.split()[:1] == [str(pid)]
    )


def table_title(app):
    return str(app.query_one("#proc-table", Static).border_title)


def history_title(app):
    return str(app.query_one("#history", Static).border_title)


async def test_f4_confirm_runs_worker_and_fills_ctx_column():
    r = FakeRunner()
    app = make(r)
    async with app.run_test(size=(120, 35)) as pilot:
        await settle(pilot)
        assert row(app, 1420)[3] == "N/A"
        await start_capture(app, pilot)
        assert await until(pilot, lambda: "123.5" in text(app, "proc-table"))
        assert r.calls == [(5, 1)]
        assert (
            r.thread_names[0] != threading.main_thread().name
        )  # worker thread, not the UI
        assert row(app, 1420)[3] == "123.5"
        assert row(app, 1421)[3] == "N/A"
        t = time.strftime("%H:%M:%S", time.localtime(STARTED_NS / 1e9))
        assert f"CTX SW/s (capture {t}, 5 s)" in table_title(app)


async def test_confirm_text_is_honest():
    app = make(FakeRunner())
    async with app.run_test(size=(120, 35)) as pilot:
        await settle(pilot)
        await open_confirm(app, pilot)
        t = confirm_text(app)
        assert (
            "on-demand capture" in t and "5 s" in t and "GPU 1" in t and "GLOBAL" in t
        )
        flat = " ".join(t.split())
        assert "about -7 %" in flat and "30 s run" in flat
        assert "larger and was not measured" in flat
        assert "every GPU" in flat and "every user's processes" in flat
        assert "roughly 7 %" not in flat
        assert "real-time" not in t.lower() and "실시간" not in t
        await pilot.click("#capture-cancel")


async def test_cancel_runs_nothing():
    r = FakeRunner()
    app = make(r)
    async with app.run_test(size=(120, 35)) as pilot:
        await settle(pilot)
        await open_confirm(app, pilot)
        await pilot.click("#capture-cancel")
        await pilot.pause(0.2)
        assert r.calls == []
        assert "capture running" not in text(app, "status")
        await open_confirm(app, pilot)
        await pilot.press("escape")
        await pilot.pause(0.2)
        assert r.calls == []


async def test_mps_overrides_ctx_column():
    app = make(FakeRunner())
    app._buffer.push(
        Record(
            NOW,
            "GPU-test-0001",
            "proc.is_mps",
            1.0,
            "",
            "t",
            Scope.PROCESS,
            Quality.MEASURED,
            pid=1420,
        )
    )
    async with app.run_test(size=(120, 35)) as pilot:
        await settle(pilot)
        await start_capture(app, pilot)
        await until(pilot, lambda: app._capture_report is not None)
        await settle(pilot)
        assert row(app, 1420)[3:5] == ["N/A", "(MPS)"]
        assert "123.5" not in text(app, "proc-table")
        assert "CTX SW/s" not in table_title(app)


async def test_running_state_f4_ignored_and_dcgm_marked():
    r = FakeRunner(block=True)
    app = make(r)
    async with app.run_test(size=(120, 35)) as pilot:
        await settle(pilot)
        assert "캡처 중" not in history_title(app)
        await start_capture(app, pilot)
        assert await until(pilot, r.started.is_set)
        await settle(pilot)
        assert "capture running" in text(app, "status")
        assert "DCGM 캡처 중" in history_title(app)  # DCGM charts stay, marked
        assert "캡처 중" not in text(app, "header")  # NVML values are not marked
        await pilot.press("f4")
        await settle(pilot)
        assert "already running" in text(app, "status")
        assert len(r.calls) == 1
        r.release.set()
        assert await until(pilot, lambda: not app._capture_running)
        await settle(pilot)
        assert "캡처 중" not in history_title(app)
        assert "capture running" not in text(app, "status")
        assert len(r.calls) == 1


async def test_unavailable_shows_hint_and_changes_nothing_else():
    r = FakeRunner(
        raises=CaptureUnavailable("nsys not found: set the NSYS environment variable")
    )
    app = make(r)
    async with app.run_test(size=(120, 35)) as pilot:
        await settle(pilot)
        before = text(app, "proc-table")
        await start_capture(app, pilot)
        assert await until(pilot, lambda: "nsys not found" in text(app, "status"))
        assert text(app, "proc-table") == before
        assert app._capture_report is None


async def test_failed_shows_first_line_only():
    r = FakeRunner(
        raises=CaptureError("nsys profile failed (exit code 1):\nsecret second line")
    )
    app = make(r)
    async with app.run_test(size=(120, 35)) as pilot:
        await settle(pilot)
        await start_capture(app, pilot)
        assert await until(pilot, lambda: "nsys profile failed" in text(app, "status"))
        assert "secret second line" not in text(app, "status")


async def test_f3_before_and_after_capture_and_f2_returns():
    app = make(FakeRunner())
    async with app.run_test(size=(120, 35)) as pilot:
        await settle(pilot)
        await pilot.press("f3")
        await settle(pilot)
        assert "no capture yet" in text(app, "timeline-view") and "F4" in text(
            app, "timeline-view"
        )
        assert app.query_one("#timeline-view").display
        assert not app.query_one("#metrics-view").display
        await pilot.press("f2")
        await settle(pilot)
        assert (
            app.query_one("#metrics-view").display
            and not app.query_one("#timeline-view").display
        )
        await start_capture(app, pilot)
        assert await until(pilot, lambda: app._capture_report is not None)
        await pilot.press("f3")
        await settle(pilot)
        tl = text(app, "timeline-view")
        assert "1420 |====    |" in tl and "[hold]" in tl and "on-demand capture" in tl
        await pilot.press("f2")
        await settle(pilot)
        assert "PID" in screen_text(app)


async def test_f5_without_bench_dir_says_na():
    app = make(FakeRunner())
    async with app.run_test(size=(120, 35)) as pilot:
        await settle(pilot)
        await pilot.press("f5")
        await settle(pilot)
        assert "N/A — no benchmark results loaded (--bench-dir DIR)" in text(
            app, "compare-text"
        )


async def test_exit_during_running_capture_is_bounded():
    r = FakeRunner(block=True)
    app = make(r)
    t0 = time.monotonic()
    async with app.run_test(size=(120, 35)) as pilot:
        await settle(pilot)
        await start_capture(app, pilot)
        assert await until(pilot, r.started.is_set)
        await pilot.press("q")
        await asyncio.sleep(0.5)
    assert time.monotonic() - t0 < 10
    assert app._done.is_set()


async def test_quit_action_waits_for_the_capture_to_end():
    r = FakeRunner(block=True, ignore_cancel=True)
    app = make(r)
    async with app.run_test(size=(120, 35)) as pilot:
        await settle(pilot)
        await start_capture(app, pilot)
        assert await until(pilot, r.started.is_set)
        t0 = time.monotonic()
        threading.Timer(0.6, r.release.set).start()
        quit_task = asyncio.create_task(app.action_quit())
        assert await until(
            pilot, lambda: "waiting for capture to finish…" in text(app, "status")
        )
        assert not quit_task.done()  # still blocked on the capture
        await quit_task
        assert time.monotonic() - t0 >= 0.5  # returned only after the release
        assert r.release.is_set() and app._done.is_set()


async def test_temp_dir_removed_on_exit():
    r = FakeRunner()
    app = make(r)
    async with app.run_test(size=(120, 35)) as pilot:
        await settle(pilot)
        await start_capture(app, pilot)
        assert await until(pilot, lambda: app._capture_report is not None)
        assert app._tmpdir is not None and app._tmpdir.is_dir()
        tmp = app._tmpdir
    assert not tmp.exists()


def test_late_cancel_removes_capture_files(tmp_path, monkeypatch):
    import shutil
    from pathlib import Path

    import pytest

    from gso.trace.nsys_capture import CaptureResult
    from gso.tui import capture_job

    def fake_capture(duration_s, out_dir, caps_, run=None, name="capture", **kw):
        sq, rep = Path(out_dir) / "capture.sqlite", Path(out_dir) / "capture.nsys-rep"
        shutil.copy(Path(__file__).parent / "fixtures" / "nsys_ctxsw_min.sqlite", sq)
        rep.write_bytes(b"x")
        return CaptureResult(sq, rep, "global", True, duration_s, 0, 1.0, ())

    monkeypatch.setattr(capture_job, "capture", fake_capture)
    cancel = threading.Event()
    cancel.set()
    with pytest.raises(CaptureCancelled):
        capture_job.run_global_capture(5, tmp_path, caps(), 1, cancel)
    assert list(tmp_path.iterdir()) == []
    ok = capture_job.run_global_capture(5, tmp_path, caps(), 1, threading.Event())
    assert ok.summary["gpu"] == 1 and list(tmp_path.iterdir()) == []


# -- containers (nsys launch session) --------------------------------------


async def test_f4_with_container_offers_container_first():
    f = Finder([INFER])
    app = make(FakeRunner(), finder=f, gpu=2)
    async with app.run_test(size=(120, 35)) as pilot:
        await settle(pilot)
        await open_confirm(app, pilot)
        assert f.calls == [[1420, 1421]]
        t = confirm_text(app)
        assert 'Capture kernels in container "infer" (GPU 2)' in t
        flat = " ".join(t.split())
        assert "container infer" in flat and "duration 5 s" in flat
        assert (
            "none while waiting; about -20 % for the first second and about -3 % "
            "for the rest of the capture" in flat
        )
        assert "this container only, not other users' processes" in flat
        assert buttons(app) == ["Capture infer", "Global capture", "Cancel"]
        await pilot.click("#capture-cancel")


async def test_f4_enter_runs_container_runner():
    r, fac = FakeRunner(), Factory()
    app = make(r, finder=Finder([INFER]), factory=fac, gpu=2)
    async with app.run_test(size=(120, 35)) as pilot:
        await settle(pilot)
        await open_confirm(app, pilot)
        await pilot.press("enter")
        assert await until(pilot, lambda: app._capture_report is not None)
        assert fac.calls == [INFER]
        assert fac.runner.calls == [(5, 2)] and r.calls == []
        await pilot.press("f3")
        await settle(pilot)
        t = time.strftime("%H:%M:%S", time.localtime(STARTED_NS / 1e9))
        tl = text(app, "timeline-view")
        assert f"kernels: infer · {t}" in tl and "kernels: 12 launches" in tl


async def test_f4_y_runs_first_container():
    fac = Factory()
    other = WrappedContainer("beef" + "0" * 60, "train", "train", 4343)
    app = make(FakeRunner(), finder=Finder([INFER, other]), factory=fac)
    async with app.run_test(size=(120, 35)) as pilot:
        await settle(pilot)
        await open_confirm(app, pilot)
        assert buttons(app) == [
            "Capture infer",
            "Capture train",
            "Global capture",
            "Cancel",
        ]
        await pilot.press("y")
        assert await until(pilot, lambda: app._capture_report is not None)
        assert fac.calls == [INFER]


async def test_f4_global_button_runs_global_runner():
    r, fac = FakeRunner(), Factory()
    app = make(r, finder=Finder([INFER]), factory=fac)
    async with app.run_test(size=(120, 35)) as pilot:
        await settle(pilot)
        await start_capture(app, pilot)
        assert await until(pilot, lambda: app._capture_report is not None)
        assert r.calls == [(5, 1)] and fac.calls == []


async def test_f4_docker_unavailable_note_and_global():
    r, fac = FakeRunner(), Factory()
    app = make(r, finder=None, factory=fac)  # default finder; conftest has no docker
    async with app.run_test(size=(120, 35)) as pilot:
        await settle(pilot)
        await open_confirm(app, pilot)
        t = confirm_text(app)
        assert "nsys containers: docker ps failed to run" in t
        assert "GLOBAL" in t and buttons(app) == ["Capture", "Cancel"]
        await pilot.press("y")
        assert await until(pilot, lambda: app._capture_report is not None)
        assert r.calls == [(5, 1)] and fac.calls == []


async def test_f4_no_container_points_to_nsys_wrap():
    app = make(FakeRunner(), finder=Finder())
    async with app.run_test(size=(120, 35)) as pilot:
        await settle(pilot)
        await open_confirm(app, pilot)
        t = confirm_text(app)
        assert "no gso-wrapped container on this GPU — see gso nsys-wrap" in t
        assert "nsys containers:" not in t
        await pilot.click("#capture-cancel")


async def test_f4_twice_while_finding_says_already_running():
    f = Finder([INFER], block=True)
    app = make(FakeRunner(), finder=f)
    async with app.run_test(size=(120, 35)) as pilot:
        await settle(pilot)
        await pilot.press("f4")
        assert await until(pilot, lambda: len(f.calls) == 1)
        await pilot.press("f4")
        await settle(pilot)
        assert "capture already running" in text(app, "status")
        f.release.set()
        assert await until(pilot, lambda: isinstance(app.screen, ConfirmCaptureScreen))
        await settle(pilot)
        assert len(f.calls) == 1
        assert sum(isinstance(s, ConfirmCaptureScreen) for s in app.screen_stack) == 1
        await pilot.click("#capture-cancel")


async def test_ctxsw_title_only_for_global_report():
    r, fac = FakeRunner(), Factory()
    app = make(r, finder=Finder([INFER]), factory=fac)
    async with app.run_test(size=(120, 35)) as pilot:
        await settle(pilot)
        await open_confirm(app, pilot)
        await pilot.press("enter")
        assert await until(pilot, lambda: app._capture_report is not None)
        await settle(pilot)
        assert "CTX SW/s" not in table_title(app)
        assert row(app, 1420)[3] == "N/A"  # no context-switch numbers from a container
        await start_capture(app, pilot)
        assert await until(pilot, lambda: "123.5" in text(app, "proc-table"))
        assert "CTX SW/s (capture" in table_title(app)


async def test_container_status_while_recording():
    fac = Factory(FakeRunner(rep=kreport(), block=True))
    app = make(FakeRunner(), finder=Finder([INFER]), factory=fac)
    async with app.run_test(size=(120, 35)) as pilot:
        await settle(pilot)
        await open_confirm(app, pilot)
        await pilot.press("enter")
        assert await until(pilot, fac.runner.started.is_set)
        await settle(pilot)
        assert "recording kernels in infer · 0 / 5 s" in text(app, "status")
        await pilot.press("f4")
        await settle(pilot)
        assert "capture already running" in text(app, "status")
        fac.runner.release.set()
        assert await until(pilot, lambda: not app._capture_running)


async def test_container_error_becomes_status_text():
    boom = ContainerError("nsys session may still be recording in infer: timeout\nx")
    fac = Factory(FakeRunner(raises=boom))
    app = make(FakeRunner(), finder=Finder([INFER]), factory=fac)
    async with app.run_test(size=(120, 35)) as pilot:
        await settle(pilot)
        await open_confirm(app, pilot)
        await pilot.press("enter")
        assert await until(
            pilot,
            lambda: (
                "nsys session may still be recording in infer" in text(app, "status")
            ),
        )
        assert app._capture_report is None


async def test_quit_during_container_capture_waits_and_reports(monkeypatch):
    monkeypatch.setattr(app_mod, "CONTAINER_EXIT_WAIT_S", 0.3)  # stands in for 40 s
    blocked = FakeRunner(rep=kreport(), block=True, ignore_cancel=True)
    app = make(FakeRunner(), finder=Finder([INFER]), factory=Factory(blocked))
    async with app.run_test(size=(120, 35)) as pilot:
        await settle(pilot)
        await open_confirm(app, pilot)
        await pilot.press("enter")
        assert await until(pilot, blocked.started.is_set)
        try:
            t0 = time.monotonic()
            await app.action_quit()
            waited = time.monotonic() - t0
            assert app._cancel.is_set()
            assert 0.3 <= waited < 5
            assert app._exit_renderables == [
                "nsys session may still be recording in infer"
            ]
            assert "stopping nsys session in infer…" in text(app, "status")
        finally:
            blocked.release.set()  # let the worker end before unmount
            await pilot.pause(0.2)


class StopFailsOnCancel:
    """Container runner whose nsys stop fails when quit cancels it."""

    MSG = "nsys session may still be recording in infer: nsys stop timed out after 120s"

    def __init__(self):
        self.started = threading.Event()

    def __call__(self, duration_s, out_dir, caps_, gpu, cancel):
        self.started.set()
        cancel.wait(5)
        raise ContainerError(self.MSG + "\nmore detail")


async def test_quit_reports_failed_stop_of_container_capture():
    r = StopFailsOnCancel()
    app = make(FakeRunner(), finder=Finder([INFER]), factory=Factory(r))
    async with app.run_test(size=(120, 35)) as pilot:
        await settle(pilot)
        await open_confirm(app, pilot)
        await pilot.press("enter")
        assert await until(pilot, r.started.is_set)
        t0 = time.monotonic()
        await app.action_quit()
        assert time.monotonic() - t0 < 5
        assert app._exit_renderables == [StopFailsOnCancel.MSG]


async def test_quit_after_failed_stop_still_reports_it():
    fac = Factory(FakeRunner(raises=ContainerError(StopFailsOnCancel.MSG)))
    app = make(FakeRunner(), finder=Finder([INFER]), factory=fac)
    async with app.run_test(size=(120, 35)) as pilot:
        await settle(pilot)
        await open_confirm(app, pilot)
        await pilot.press("enter")
        assert await until(pilot, lambda: app._capture_error is not None)
        await app.action_quit()
        assert app._exit_renderables == [StopFailsOnCancel.MSG]


def test_container_exit_wait_is_40_s():
    assert app_mod.CONTAINER_EXIT_WAIT_S == 40


def test_container_runner_reports_and_passes_args(tmp_path, monkeypatch):
    from gso.tui import capture_job

    seen = []

    def fake(c, duration_s, out_dir, caps_, gpu, cancel, **kw):
        seen.append((c, duration_s, out_dir, gpu, cancel, kw))
        return {"mode": "container", "container": c.name, "gpu": gpu}, "tl"

    monkeypatch.setattr(capture_job, "capture_container", fake)
    ev = threading.Event()
    rep = capture_job.container_runner(INFER)(5, tmp_path, caps(), 2, ev)
    assert seen == [(INFER, 5, tmp_path, 2, ev, {})]  # keep_files stays False
    assert seen[0][4] is ev
    assert rep.summary["container"] == "infer" and rep.timeline == "tl"
    assert rep.duration_s == 5 and rep.started_ns > 0


def test_run_job_turns_container_error_into_text():
    from gso.tui.capture_job import run_job

    def boom(*a):
        raise ContainerError("nsys stop failed (exit 1):\ndetail")

    out = run_job(boom, 5, None, None, 1, threading.Event())
    assert out.report is None and out.error == "nsys stop failed (exit 1):"


def test_tui_uses_the_container_session_still_recording_text():
    from gso.trace import container_session

    assert app_mod.STILL_RECORDING is container_session.STILL_RECORDING
