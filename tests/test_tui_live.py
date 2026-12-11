import pytest
from textual.widgets import Static

from gso.buffer import RingBuffer
from gso.capability import Capabilities, DcgmStatus, GpuInfo
from gso.collector import CollectorStatus
from gso.providers.mps import MpsStatus
from gso.record import Quality, Record, Scope, unsupported
from gso.tui.app import GsoApp

NOW = 1_000_000_000_000
UUID = "GPU-test-0001"
CHART_LABELS = [
    "GPU Active (GR)",
    "SM Active",
    "Tensor Active",
    "DRAM Active",
]


def caps(dcgm_ok=False, reason="host engine not running", mps=False):
    return Capabilities(
        gpus=[GpuInfo(1, UUID, "Test GPU 9000", "535", False)],
        dcgm=DcgmStatus(dcgm_ok, "" if dcgm_ok else reason, {}),
        nsys_path=None,
        is_root=False,
        mps_active=mps,
    )


def put(buf, metric, value, ts=NOW, pid=None, scope=None, quality=Quality.MEASURED):
    if value is None and quality is Quality.MEASURED:
        quality = Quality.DROPPED
    scope = scope or (Scope.PROCESS if pid is not None else Scope.DEVICE)
    buf.push(Record(ts, UUID, metric, value, "%", "t", scope, quality, pid=pid))


def full_buffer(ts=NOW):
    buf = RingBuffer(10_000)
    for m, v in [
        ("gpu.util", 37.0),
        ("gpu.temp", 64.0),
        ("gpu.power", 178.0),
        ("gpu.dec_util", 84.0),
        ("dcgm.gr_engine_active", 90.0),
        ("dcgm.sm_active", 78.0),
        ("dcgm.sm_occupancy", 42.0),
        ("dcgm.tensor_active", 32.0),
        ("dcgm.dram_active", 67.0),
    ]:
        put(buf, m, v, ts)
    return buf


def add_procs(buf, ts=NOW):
    for pid, sm, mem in [(1420, 8.0, 2457.6), (1421, 62.0, 512.0)]:
        put(buf, "proc.sm_util", sm, ts, pid=pid)
        put(buf, "proc.mem_used", mem, ts, pid=pid)
        put(buf, "proc.is_mps", 0.0, ts, pid=pid)


def make_app(buf, c=None, collector=None, now=NOW):
    return GsoApp(buf, c or caps(), 1, collector=collector, clock_ns=lambda: now)


def text(app, wid):
    return str(app.query_one(f"#{wid}", Static).content)


def screen_text(app):
    return "\n".join(str(w.content) for w in app.query(Static))


LEGEND_W = 18  # "● label" row, then the value row under it
PLOT_X = LEGEND_W + 4  # after the "100┤" tick column


def chart_values(app):
    """{chart label: value text} from the history charts' legend column."""
    side = [ln[:LEGEND_W].strip() for ln in text(app, "history").splitlines()]
    return {
        side[i][2:]: side[i + 1]
        for i in range(len(side) - 1)
        if side[i].startswith("● ")
    }


async def settle(pilot):
    await pilot.pause()
    await pilot.pause()


def unsupported_buffer(metric):
    buf = RingBuffer(100)
    buf.push(unsupported(NOW, UUID, metric, "%", "dcgm", Scope.DEVICE))
    return buf


async def test_unsupported_dcgm_shows_na():
    app = make_app(unsupported_buffer("dcgm.tensor_active"))
    async with app.run_test() as pilot:
        await settle(pilot)
        assert chart_values(app)["Tensor Active"] == "N/A"


async def test_narrow_terminal_does_not_crash():
    app = make_app(RingBuffer(10))
    async with app.run_test(size=(60, 20)) as pilot:
        await settle(pilot)
        add_procs_buf = full_buffer()
        add_procs(add_procs_buf)
    app2 = make_app(add_procs_buf)
    async with app2.run_test(size=(60, 20)) as pilot:
        await settle(pilot)
        assert "1421" in text(app2, "proc-table")


async def test_measured_values_and_header():
    app = make_app(full_buffer())
    async with app.run_test() as pilot:
        await settle(pilot)
        assert chart_values(app) == {
            "GPU Util (NVML)": "37%",  # DCGM unavailable in caps(): NVML line on top
            "GPU Active (GR)": "90%",
            "SM Active": "78%",
            "Tensor Active": "32%",
            "DRAM Active": "67%",
        }
        h = text(app, "header")
        assert h.startswith(" GPU 1  Test GPU 9000  MPS OFF")
        assert "TEMP 64°C" in h and "POW 178 W" in h and "NVDEC 84%" in h
        bars = h.splitlines()[1]
        assert bars.startswith("GPU[|") and "37%]" in bars
        assert "MEM[" in bars  # no memory record in this buffer
        f = text(app, "footer")
        for key in ("F2Metrics", "F3Timeline", "F4Capture", "F5Compare", "qQuit"):
            assert key in f


async def test_empty_buffer_is_all_na_and_no_zero_percent():
    app = make_app(RingBuffer(10))
    async with app.run_test() as pilot:
        await settle(pilot)
        values = chart_values(app)
        assert all(values[label] == "N/A" for label in CHART_LABELS)
        h = text(app, "header")
        # temp, power, NVDEC, NVENC, and the GPU and MEM bars; the bars stay empty
        assert h.count("N/A") == 6
        assert "|" not in h.splitlines()[1]
        assert "0%" not in screen_text(app)


async def test_stale_values_are_na_not_old_numbers():
    buf = full_buffer(ts=NOW - 10_000_000_000)  # 10 s old, window is 3 s
    add_procs(buf, ts=NOW - 10_000_000_000)
    app = make_app(buf)
    async with app.run_test() as pilot:
        await settle(pilot)
        values = chart_values(app)
        assert all(values[label] == "N/A" for label in CHART_LABELS)
        assert "78" not in text(app, "history")
        assert "64°C" not in text(app, "header")
        assert "1420" not in text(app, "proc-table")
        assert "0%" not in screen_text(app)


async def test_process_table_rows():
    buf = full_buffer()
    add_procs(buf)

    class C:
        status = CollectorStatus(
            gpu_name="Test GPU 9000", process_names={1420: "decoder"}
        )
        started = stopped = 0

        def start(self):
            pass

        def stop(self):
            pass

    app = make_app(buf, collector=C())
    async with app.run_test() as pilot:
        await settle(pilot)
        t = text(app, "proc-table")
        for col in ("PID", "PROCESS", "SM UTIL", "VRAM", "CTX SW/s"):
            assert col in t
        rows = t.splitlines()[1:]
        # PID, SM UTIL, VRAM, CTX SW/s, PROCESS; sorted by SM util desc
        assert rows[0].split() == ["1421", "62%", "512M", "N/A", "?"]
        assert rows[1].split() == ["1420", "8%", "2.4G", "N/A", "decoder"]
        assert all("N/A (MPS)" not in r for r in rows)


class _C:
    def __init__(self, status):
        self.status = status

    def start(self):
        pass

    def stop(self):
        pass


def mps_buffer(is_mps=1.0, pids=(1420, 1421)):
    buf = full_buffer()
    for pid in pids:
        put(buf, "proc.sm_util", 8.0, pid=pid)
        put(buf, "proc.mem_used", 100.0, pid=pid)
        put(buf, "proc.is_mps", is_mps if pid == pids[0] else 0.0, pid=pid)
    return buf


async def test_mps_client_on_watched_gpu_is_on_and_ctx_na():
    # another user's MPS client: the control pipe cannot see it, NVML can
    app = make_app(mps_buffer(), collector=_C(CollectorStatus(mps=None)))
    async with app.run_test() as pilot:
        await settle(pilot)
        rows = text(app, "proc-table").splitlines()[1:]
        assert len(rows) == 2 and all(r.split()[3:5] == ["N/A", "(MPS)"] for r in rows)
        assert "MPS ON" in text(app, "header")


@pytest.mark.parametrize("comm", ["nvidia-cuda-mps", "nvidia-cuda-mps-server"])
async def test_mps_server_process_on_watched_gpu_is_on(comm):
    # /proc/<pid>/comm is truncated to 15 chars, so the server shows up as "nvidia-cuda-mps"
    buf = mps_buffer(is_mps=0.0)
    status = CollectorStatus(process_names={1420: comm})
    app = make_app(buf, collector=_C(status))
    async with app.run_test() as pilot:
        await settle(pilot)
        assert "MPS ON" in text(app, "header")
        assert "N/A (MPS)" in text(app, "proc-table")


async def test_mps_elsewhere_only_is_off_for_watched_gpu():
    # host-wide control-pipe query and caps say a daemon exists; nothing on this GPU is MPS
    buf = mps_buffer(is_mps=0.0)
    status = CollectorStatus(mps=MpsStatus(True, [1], [2], None))
    app = make_app(buf, caps(mps=True), collector=_C(status))
    async with app.run_test() as pilot:
        await settle(pilot)
        h = text(app, "header")
        assert "MPS OFF" in h and "MPS ON" not in h
        assert "MPS daemon on host" in h  # secondary text only
        assert "N/A (MPS)" not in text(app, "proc-table")


async def test_no_processes_is_off_even_with_host_daemon():
    app = make_app(
        full_buffer(),
        caps(mps=True),
        collector=_C(CollectorStatus(mps=MpsStatus(True, [1], [], None))),
    )
    async with app.run_test() as pilot:
        await settle(pilot)
        h = text(app, "header")
        assert "MPS OFF" in h and "MPS daemon on host" in h


async def test_no_processes_no_daemon_is_off_without_note():
    app = make_app(full_buffer())
    async with app.run_test() as pilot:
        await settle(pilot)
        h = text(app, "header")
        assert "MPS OFF" in h and "daemon" not in h


async def test_nvml_failure_shows_mps_na():
    app = make_app(
        full_buffer(), collector=_C(CollectorStatus(nvml_error="NVMLError: boom"))
    )
    async with app.run_test() as pilot:
        await settle(pilot)
        assert "MPS N/A" in text(app, "header")


async def test_dropped_process_value_shows_na_in_cell():
    buf = full_buffer()
    put(buf, "proc.sm_util", None, pid=1500)
    put(buf, "proc.mem_used", 100.0, pid=1500)
    app = make_app(buf)
    async with app.run_test() as pilot:
        await settle(pilot)
        row = text(app, "proc-table").splitlines()[1]
        assert row.split() == ["1500", "N/A", "100M", "N/A", "?"]


async def test_dcgm_unavailable_reason_on_status_line():
    app = make_app(RingBuffer(10), caps(reason="host engine is not running"))
    async with app.run_test(size=(100, 30)) as pilot:
        await settle(pilot)
        assert "DCGM: host engine is not running" in text(app, "status")


async def test_nvml_error_and_dropped_on_status_line():
    buf = RingBuffer(2)
    for i in range(5):
        put(buf, "gpu.util", 1.0, NOW + i)

    class C:
        status = CollectorStatus(nvml_error="boom")

        def start(self):
            pass

        def stop(self):
            pass

    app = make_app(buf, caps(dcgm_ok=True), collector=C())
    async with app.run_test(size=(100, 30)) as pilot:
        await settle(pilot)
        s = text(app, "status")
        assert "boom" in s and "dropped: 3" in s


async def test_function_keys_show_notice_and_q_quits():
    app = make_app(full_buffer(), caps(dcgm_ok=True))
    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.press("f5")
        await settle(pilot)
        assert "no benchmark results loaded" in text(app, "compare-text")
        await pilot.press("f2")
        await settle(pilot)
        assert "not available yet" not in text(app, "status")
        await pilot.press("q")
        await pilot.pause()
    assert not app.is_running


async def test_ctrl_c_quits():
    app = make_app(RingBuffer(10))
    async with app.run_test() as pilot:
        await pilot.press("ctrl+c")
        await pilot.pause()
    assert not app.is_running


async def test_collector_started_on_mount_and_stopped_on_exit():
    class C:
        status = CollectorStatus()

        def __init__(self):
            self.log = []

        def start(self):
            self.log.append("start")

        def stop(self):
            self.log.append("stop")

    c = C()
    app = make_app(RingBuffer(10), collector=c)
    async with app.run_test() as pilot:
        await settle(pilot)
        assert c.log == ["start"]
        await pilot.press("q")
        await pilot.pause()
    assert c.log == ["start", "stop"]


async def test_history_chart_draws_known_values_and_gaps_for_unknown():
    buf = RingBuffer(100)
    put(buf, "gpu.util", 100.0, NOW - 1_000_000_000)
    app = make_app(buf)  # DCGM unavailable: the chart plots NVML GPU Util
    async with app.run_test(size=(100, 30)) as pilot:
        await settle(pilot)
        hist = app.query_one("#history", Static)
        assert str(hist.border_title).startswith("History, 0-100 % · last ")
        lines = text(app, "history").splitlines()
        assert lines[0].startswith("● GPU Util (NVML)") and lines[0][18:22] == "100┤"
        assert lines[1].startswith("  100%")
        # each panel ends with a dim 0 baseline under the plot rows, with the ages
        axis = [i for i, ln in enumerate(lines) if ln[18:22] == "   └"]
        assert axis and all(lines[i].endswith("───now") for i in axis)
        base = lines[axis[0]][PLOT_X:]
        # 1 s buckets: the "15s" label ends on the column 15 cells left of "now"'s end
        assert base[len(base) - 1 - 15 - 2 : len(base) - 15] == "15s"
        assert lines[axis[0] - 1][18:22] == "  0┤"  # 0 sits right above the baseline
        plot = [ln[PLOT_X:] for i, ln in enumerate(lines) if i not in axis]
        # one known sample is one line segment at the top (100 %) row; every other
        # bucket is unknown and stays blank
        cells = [
            (r, c) for r, p in enumerate(plot) for c, ch in enumerate(p) if ch != " "
        ]
        assert len(cells) == 1
        ((r, c),) = cells
        # one cell per 1 s bucket: the sample 1 s old sits next to the (empty) "now" cell
        assert r == 0 and plot[0][c] == "─"
        assert c == len(plot[0]) - 2 and plot[0][-1] == " "


async def test_history_chart_has_one_panel_per_dcgm_metric():
    buf = full_buffer()
    app = make_app(buf, c=caps(dcgm_ok=True))
    async with app.run_test(size=(120, 40)) as pilot:
        await settle(pilot)
        assert chart_values(app) == {
            "GPU Active (GR)": "90%",
            "SM Active": "78%",
            "Tensor Active": "32%",
            "DRAM Active": "67%",
        }
        # collected (the buffer holds 42 %) but not charted
        assert "SM Occupancy" not in text(app, "history")


async def test_memory_bar_uses_total_from_nvml():
    buf = full_buffer()
    put(buf, "gpu.mem_used", 6144.0)
    c = caps()
    c.gpus[0].mem_total_mib = 24576.0
    app = make_app(buf, c)
    async with app.run_test(size=(100, 30)) as pilot:
        await settle(pilot)
        bars = text(app, "header").splitlines()[1]
        mem = bars[bars.index("MEM[") :]
        assert mem.endswith("6.0G/24.0G]")
        assert mem.count("|") == round(0.25 * (len(mem) - 5))  # 25 % of the bar


async def test_header_fits_the_terminal_from_the_first_frame():
    app = make_app(full_buffer())
    async with app.run_test(size=(90, 30)) as pilot:
        await settle(pilot)
        lines = text(app, "header").splitlines()
        assert len(lines) == 2 and all(len(ln) <= 88 for ln in lines)
        assert lines[0].rstrip().endswith("NVENC N/A")


async def test_power_shows_the_limit_when_known():
    c = caps()
    c.gpus[0].power_limit_w = 230.0
    app = make_app(full_buffer(), c)
    async with app.run_test(size=(100, 30)) as pilot:
        await settle(pilot)
        assert "POW 178 / 230 W" in text(app, "header")
    # without a reading there is no "N/A / 230 W": the value alone says N/A
    app = make_app(RingBuffer(10), c)
    async with app.run_test(size=(100, 30)) as pilot:
        await settle(pilot)
        h = text(app, "header")
        assert "POW N/A" in h and "/ 230 W" not in h


async def test_nvml_chart_appears_when_dcgm_fails_at_runtime():
    # DCGM was available at start, then the collector reports an error (e.g. -37 when
    # another profiler holds the GPU): the NVML line comes back instead of empty charts
    status = CollectorStatus(
        dcgm_error="dcgmi exited with code 219: Error setting watches"
    )
    app = make_app(full_buffer(), caps(dcgm_ok=True), collector=_C(status))
    async with app.run_test(size=(100, 30)) as pilot:
        await settle(pilot)
        assert chart_values(app)["GPU Util (NVML)"] == "37%"
    status.dcgm_error = None
    app = make_app(full_buffer(), caps(dcgm_ok=True), collector=_C(status))
    async with app.run_test(size=(100, 30)) as pilot:
        await settle(pilot)
        assert "GPU Util (NVML)" not in chart_values(app)
