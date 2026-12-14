import os

from gso.providers.tegra import TegraProvider
from gso.record import Quality, Scope
from gso.tegra import probe
from tests.tegra_fixtures import make_agx, make_nano


def vals(recs):
    return {r.metric: r.value for r in recs if r.scope == Scope.DEVICE}


def quals(recs):
    return {r.metric: r.quality for r in recs if r.scope == Scope.DEVICE}


def mk(root, **kw):
    kw.setdefault("power_mode_query", lambda: None)
    return TegraProvider(probe(str(root)), "TEGRA-x", root=str(root), **kw)


def test_sample_agx_values(tmp_path):
    root = make_agx(tmp_path)
    p = mk(root, power_mode_query=lambda: "MODE_50W")
    p.open()
    v = vals(p.sample(1))
    assert v["gpu.util"] == 0.0
    assert v["gpu.clock"] == 306.0 and v["gpu.clock_max"] == 816.0
    assert round(v["gpu.clock_pct"], 1) == round(306 / 1300.5 * 100, 1)
    assert round(v["gpu.power"], 3) == round(19880 * 120 / 1e6, 3)
    assert v["gpu.temp_tj"] == 50.375
    assert p.power_mode == "MODE_50W"
    assert all(r.source == "tegra" for r in p.sample(2))


def test_board_power_unsupported_on_agx(tmp_path):
    p = mk(make_agx(tmp_path))
    p.open()
    recs = p.sample(1)
    assert quals(recs)["board.power"] == Quality.UNSUPPORTED
    assert vals(recs)["board.power"] is None


def test_board_power_nano(tmp_path):
    p = mk(make_nano(tmp_path))
    p.open()
    v = vals(p.sample(1))
    assert v["board.power"] == 5040 * 904 / 1e6


def test_mem_used_is_total_minus_available(tmp_path):
    p = mk(make_nano(tmp_path))
    p.open()
    assert vals(p.sample(1))["gpu.mem_used"] == (7802744 - 3972696) / 1024


def test_gpu_thermal_eagain_is_dropped(tmp_path):
    root = make_agx(tmp_path)
    info = probe(str(root))

    def rt(path):
        if path == info.gpu_temp_path:
            raise BlockingIOError(11, "Resource temporarily unavailable")
        with open(path, encoding="utf-8", errors="replace") as f:
            return f.read()

    p = mk(root, read_text=rt)
    p.open()
    recs = p.sample(1)
    q = quals(recs)
    assert q["gpu.temp"] == Quality.DROPPED
    assert q["gpu.temp_tj"] == Quality.MEASURED
    assert q["gpu.util"] == Quality.MEASURED


def test_missing_file_is_unsupported(tmp_path):
    root = make_nano(tmp_path)
    os.remove(probe(str(root)).tj_temp_path)
    p = mk(root)
    p.open()
    assert quals(p.sample(1))["gpu.temp_tj"] == Quality.UNSUPPORTED


def test_enc_dec_unsupported(tmp_path):
    p = mk(make_nano(tmp_path))
    p.open()
    q = quals(p.sample(1))
    assert q["gpu.enc_util"] == Quality.UNSUPPORTED
    assert q["gpu.dec_util"] == Quality.UNSUPPORTED


def _link(root, pid, n, target):
    d = root / "proc" / str(pid) / "fd"
    d.mkdir(parents=True, exist_ok=True)
    os.symlink(target, d / str(n))


def test_process_scan_finds_own_gpu_processes(tmp_path):
    root = make_nano(tmp_path)
    _link(root, 100, 3, "/dev/nvgpu/igpu0/channel")
    _link(root, 100, 4, "/dev/null")
    _link(root, 200, 3, "/dev/nvgpu/igpu0/ctrl")
    _link(root, 300, 3, "/dev/nvgpu/igpu0/channel")
    fd300 = root / "proc/300/fd"
    fd300.chmod(0)
    try:
        p = mk(root)
        p.open()
        recs = [r for r in p.sample(1) if r.scope == Scope.PROCESS]
    finally:
        fd300.chmod(0o755)
    assert {r.pid for r in recs} == {100}
    by = {r.metric: r for r in recs}
    assert by["proc.mem_used"].quality == Quality.UNSUPPORTED
    assert by["proc.sm_util"].quality == Quality.UNSUPPORTED
    assert by["proc.is_mps"].value == 0.0


def test_process_scan_runs_every_5_s(tmp_path):
    root = make_nano(tmp_path)
    _link(root, 100, 3, "/dev/nvhost-gpu")
    t = [0.0]
    p = mk(root, clock_s=lambda: t[0])
    p.open()

    def pids():
        return {r.pid for r in p.sample(1) if r.scope == Scope.PROCESS}

    assert pids() == {100}
    _link(root, 101, 3, "/dev/nvhost-as-gpu")
    t[0] = 4
    assert pids() == {100}
    t[0] = 5
    assert pids() == {100, 101}


def test_power_mode_refresh_keeps_last_good(tmp_path):
    answers = iter(["MAXN_SUPER", None])
    t = [0.0]
    p = mk(
        make_nano(tmp_path),
        power_mode_query=lambda: next(answers),
        clock_s=lambda: t[0],
    )
    p.open()
    assert p.power_mode == "MAXN_SUPER"
    t[0] = 30
    p.sample(1)
    assert p.power_mode == "MAXN_SUPER"


def test_power_mode_not_queried_every_tick(tmp_path):
    calls = []
    t = [0.0]

    def q():
        calls.append(1)
        return "M"

    p = mk(make_nano(tmp_path), power_mode_query=q, clock_s=lambda: t[0])
    p.open()
    for i in range(10):
        t[0] = i * 2.9
        p.sample(i)
    assert len(calls) == 1
