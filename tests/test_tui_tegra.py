from gso.buffer import RingBuffer
from gso.capability import detect
from gso.collector import CollectorStatus
from gso.record import Quality, Record, Scope, unsupported
from gso.tui.app import GsoApp
from tests.tegra_fixtures import make_agx
from tests.test_tui_live import _C, NOW, caps, full_buffer, screen_text, settle, text

SRC = "tegra"


def tegra_caps(tmp_path):
    make_agx(tmp_path)
    c = detect(root=str(tmp_path), environ={}, is_root=lambda: False)
    assert c.platform == "tegra"
    return c


def tegra_buffer(c, **over):
    uuid = c.gpus[0].uuid
    vals = {
        "gpu.util": 42.0,
        "gpu.clock": 612.0,
        "gpu.clock_max": 816.0,
        "gpu.clock_pct": 47.1,
        "gpu.temp": None,
        "gpu.temp_tj": 56.0,
        "gpu.power": 2.4,
        "board.power": "U",
        "gpu.mem_used": 14027.0,
    }
    vals.update(over)
    buf = RingBuffer(1000)
    for m, v in vals.items():
        if v == "U":
            buf.push(unsupported(NOW, uuid, m, "W", SRC, Scope.DEVICE))
        else:
            q = Quality.MEASURED if v is not None else Quality.DROPPED
            buf.push(Record(NOW, uuid, m, v, "u", SRC, Scope.DEVICE, q))
    return buf


def make(c, buf, mode="MODE_50W", err=None):
    st = CollectorStatus(power_mode=mode, nvml_error=err)
    return GsoApp(buf, c, 0, collector=_C(st), clock_ns=lambda: NOW)


def header_plain(app):
    return str(app.query_one("#header").content).split("\n")


async def test_tegra_header(tmp_path):
    c = tegra_caps(tmp_path)
    app = make(c, tegra_buffer(c))
    async with app.run_test(size=(200, 40)) as pilot:
        await settle(pilot)
        line1, line2 = header_plain(app)
        assert (
            "NVIDIA Jetson AGX Orin Developer Kit" in line1 and "L4T R36.4.3" in line1
        )
        assert "power mode MODE_50W" in line1 and "MPS" not in line1
        assert "CLK 612 / 816 MHz (capped 816 of 1300)" in line1
        assert "TEMP tj 56 C" in line1
        assert "POW 2.4 W (VDD_GPU_SOC)" in line1
        assert "NVDEC" not in line1 and "NVENC" not in line1
        assert "RAM" in line2 and "shared" in line2 and "MEM" not in line2


async def test_tegra_power_mode_without_collector(tmp_path):
    c = tegra_caps(tmp_path)
    app = GsoApp(tegra_buffer(c), c, 0, clock_ns=lambda: NOW)
    async with app.run_test(size=(200, 40)) as pilot:
        await settle(pilot)
        assert "power mode N/A" in header_plain(app)[0]


async def test_tegra_header_gpu_temp_present(tmp_path):
    c = tegra_caps(tmp_path)
    app = make(c, tegra_buffer(c, **{"gpu.temp": 54.0}))
    async with app.run_test(size=(200, 40)) as pilot:
        await settle(pilot)
        assert "TEMP 54 C (tj 56)" in header_plain(app)[0]


async def test_tegra_temp_missing_cases(tmp_path):
    c = tegra_caps(tmp_path)
    app = make(c, tegra_buffer(c, **{"gpu.temp": 54.0, "gpu.temp_tj": None}))
    async with app.run_test(size=(200, 40)) as pilot:
        await settle(pilot)
        assert "TEMP 54 C " in header_plain(app)[0]
        assert "(tj" not in header_plain(app)[0]
    app = make(c, tegra_buffer(c, **{"gpu.temp_tj": None}))
    async with app.run_test(size=(200, 40)) as pilot:
        await settle(pilot)
        assert "TEMP N/A" in header_plain(app)[0]


async def test_tegra_not_capped(tmp_path):
    c = tegra_caps(tmp_path)
    app = make(c, tegra_buffer(c, **{"gpu.clock_max": 1300.0}))
    async with app.run_test(size=(200, 40)) as pilot:
        await settle(pilot)
        line1 = header_plain(app)[0]
        assert "CLK 612 / 1300 MHz" in line1 and "capped" not in line1


async def test_tegra_charts(tmp_path):
    c = tegra_caps(tmp_path)
    app = make(c, tegra_buffer(c))
    async with app.run_test(size=(200, 40)) as pilot:
        await settle(pilot)
        h = text(app, "history")
        assert "GPU Load" in h and "GPU Clock % of max" in h
        assert "GPU Active (GR)" not in h and "NVML" not in h


async def test_tegra_status_no_dcgm_line(tmp_path):
    c = tegra_caps(tmp_path)
    app = make(c, tegra_buffer(c), err="Tegra: boom")
    async with app.run_test(size=(200, 40)) as pilot:
        await settle(pilot)
        s = text(app, "status")
        assert "DCGM:" not in s and "NVML" not in s
        assert s.count("Tegra:") == 1 and "boom" in s
    app = GsoApp(tegra_buffer(c), c, 0, clock_ns=lambda: NOW)
    async with app.run_test(size=(200, 40)) as pilot:
        await settle(pilot)
        assert "DCGM:" not in text(app, "status")


async def test_server_header_unchanged():
    app = GsoApp(full_buffer(), caps(), 1, clock_ns=lambda: NOW)
    async with app.run_test() as pilot:
        await settle(pilot)
        s = screen_text(app)
        assert "MEM" in s and "NVDEC" in s and "Jetson" not in s


async def test_tegra_narrow_header_keeps_sensors(tmp_path):
    c = tegra_caps(tmp_path)
    app = make(c, tegra_buffer(c))
    async with app.run_test(size=(120, 40)) as pilot:
        await settle(pilot)
        line1 = header_plain(app)[0]
        print(line1)
        for want in (
            "power mode MODE_50W",
            "CLK 612 / 816 MHz (capped 816 of 1300)",
            "TEMP tj 56 C",
            "POW 2.4 W",
        ):
            assert want in line1
        assert len(line1) <= 120
    app = make(c, tegra_buffer(c))
    async with app.run_test(size=(80, 40)) as pilot:
        await settle(pilot)
        line1 = header_plain(app)[0]
        print(line1)
        for want in ("CLK 612 / 816 MHz", "TEMP", "POW"):
            assert want in line1
        assert len(line1) <= 80


async def test_tegra_empty_buffer_renders(tmp_path):
    c = tegra_caps(tmp_path)
    app = make(c, RingBuffer(10), mode=None)
    async with app.run_test(size=(200, 40)) as pilot:
        await settle(pilot)
        line1, line2 = header_plain(app)
        assert "CLK N/A / N/A MHz" in line1
        assert "TEMP N/A" in line1 and "POW N/A" in line1
        assert "power mode N/A" in line1
        assert "RAM" in line2
