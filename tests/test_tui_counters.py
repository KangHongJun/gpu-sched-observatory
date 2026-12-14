from gso.buffer import RingBuffer
from gso.capability import CountersStatus
from gso.collector import CollectorStatus
from gso.record import Quality, Record, Scope, unsupported
from gso.tui.app import GsoApp
from tests.test_tui_live import _C, NOW, UUID, caps, full_buffer, settle, text
from tests.test_tui_tegra import make, tegra_buffer, tegra_caps

BUILD_HINT = 'gso-pmsample not built (run "gso cupti build")'


def add_cupti(buf, uuid, dram="measured"):
    for kind in ("gr_active", "sm_active", "sm_occupancy", "tensor_active"):
        buf.push(
            Record(
                NOW, uuid, f"cupti.{kind}", 50.0, "%", "cupti", Scope.DEVICE,
                Quality.MEASURED,
            )
        )  # fmt: skip
    if dram == "measured":
        buf.push(
            Record(
                NOW, uuid, "cupti.dram_active", 30.0, "%", "cupti", Scope.DEVICE,
                Quality.MEASURED,
            )
        )  # fmt: skip
    else:
        buf.push(
            unsupported(NOW, uuid, "cupti.dram_active", "%", "cupti", Scope.DEVICE)
        )


def labels(app):
    return [
        ln[2:18].strip()
        for ln in text(app, "history").splitlines()
        if ln.startswith("●")
    ]


def status(app):
    return text(app, "status")


async def test_tegra_cupti_charts_and_load_line(tmp_path):
    c = tegra_caps(tmp_path)
    c.counters = CountersStatus("cupti", ["h"], "env")
    buf = tegra_buffer(c)
    add_cupti(buf, c.gpus[0].uuid)
    app = make(c, buf)
    async with app.run_test(size=(200, 60)) as pilot:
        await settle(pilot)
        assert labels(app) == [
            "GPU Load",
            "GPU Active (GR)",
            "SM Active",
            "Tensor Active",
            "DRAM Active",
        ]


async def test_tegra_cupti_no_occupancy_chart_without_dram(tmp_path):
    c = tegra_caps(tmp_path)
    c.counters = CountersStatus("cupti", ["h"], "env")
    buf = tegra_buffer(c)
    add_cupti(buf, c.gpus[0].uuid, dram="unsupported")
    app = make(c, buf)
    async with app.run_test(size=(200, 60)) as pilot:
        await settle(pilot)
        assert labels(app) == [
            "GPU Load",
            "GPU Active (GR)",
            "SM Active",
            "Tensor Active",
        ]


async def test_tegra_without_counters_keeps_load_charts(tmp_path):
    c = tegra_caps(tmp_path)
    c.counters = CountersStatus(reason=BUILD_HINT)
    app = make(c, tegra_buffer(c))
    async with app.run_test(size=(200, 40)) as pilot:
        await settle(pilot)
        assert labels(app) == ["GPU Load", "GPU Clock % of m"]
        assert "gso cupti build" in status(app)
        assert "DCGM:" not in status(app)


async def test_cupti_status_shows_trigger_and_error(tmp_path):
    c = tegra_caps(tmp_path)
    c.counters = CountersStatus("cupti", ["h"], "env")
    buf = tegra_buffer(c)
    st = CollectorStatus(counters_source="cupti", counters_trigger="sysclk")
    app = GsoApp(buf, c, 0, collector=_C(st), clock_ns=lambda: NOW)
    async with app.run_test(size=(200, 40)) as pilot:
        await settle(pilot)
        assert "counters: cupti (sysclk)" in status(app)
    st = CollectorStatus(counters_source="cupti", counters_error="needs sudo — x")
    app = GsoApp(buf, c, 0, collector=_C(st), clock_ns=lambda: NOW)
    async with app.run_test(size=(200, 40)) as pilot:
        await settle(pilot)
        assert "counters: needs sudo — x" in status(app)
        assert "DCGM:" not in status(app)
        assert "counters: cupti (" not in status(app)


async def test_server_cupti_has_nvml_line_on_top():
    c = caps()
    c.counters = CountersStatus("cupti", ["h"], "env")
    buf = RingBuffer(1000)
    buf.push(
        Record(NOW, UUID, "gpu.util", 5.0, "%", "nvml", Scope.DEVICE, Quality.MEASURED)
    )
    add_cupti(buf, UUID)
    app = GsoApp(buf, c, 0, clock_ns=lambda: NOW)
    async with app.run_test(size=(200, 60)) as pilot:
        await settle(pilot)
        assert labels(app)[:2] == ["GPU Util (NVML)", "GPU Active (GR)"]


async def test_server_counters_none_is_nvml_alone():
    c = caps()
    c.counters = CountersStatus(reason="turned off (--counters none)")
    app = GsoApp(full_buffer(), c, 0, clock_ns=lambda: NOW)
    async with app.run_test(size=(200, 40)) as pilot:
        await settle(pilot)
        assert labels(app) == ["GPU Util (NVML)"]


async def test_server_dcgm_screen_unchanged():
    app = GsoApp(full_buffer(), caps(dcgm_ok=True), 0, clock_ns=lambda: NOW)
    async with app.run_test(size=(200, 40)) as pilot:
        await settle(pilot)
        assert labels(app) == [
            "GPU Active (GR)",
            "SM Active",
            "Tensor Active",
            "DRAM Active",
        ]
    app = GsoApp(full_buffer(), caps(), 0, clock_ns=lambda: NOW)
    async with app.run_test(size=(200, 40)) as pilot:
        await settle(pilot)
        assert "DCGM: host engine not running" in status(app)
        assert labels(app)[0] == "GPU Util (NVML)"


async def test_tegra_cupti_not_running_keeps_tegra_charts(tmp_path):
    c = tegra_caps(tmp_path)
    c.counters = CountersStatus("cupti", ["h"], "env")
    st = CollectorStatus(counters_source="cupti", counters_error="needs sudo — x")
    app = GsoApp(tegra_buffer(c), c, 0, collector=_C(st), clock_ns=lambda: NOW)
    async with app.run_test(size=(200, 40)) as pilot:
        await settle(pilot)
        assert labels(app) == ["GPU Load", "GPU Clock % of m"]
        assert "counters: needs sudo — x" in status(app)


async def test_tegra_cupti_error_with_recent_records_keeps_cupti_charts(tmp_path):
    c = tegra_caps(tmp_path)
    c.counters = CountersStatus("cupti", ["h"], "env")
    buf = tegra_buffer(c)
    add_cupti(buf, c.gpus[0].uuid)
    st = CollectorStatus(counters_source="cupti", counters_error="x")
    app = GsoApp(buf, c, 0, collector=_C(st), clock_ns=lambda: NOW)
    async with app.run_test(size=(200, 60)) as pilot:
        await settle(pilot)
        assert "GPU Active (GR)" in labels(app)
