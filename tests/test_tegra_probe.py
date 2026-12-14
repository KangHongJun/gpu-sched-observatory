import subprocess

from gso.tegra import NVPMODEL_FALLBACK, gpu_info, is_tegra, probe, query_power_mode
from tests.tegra_fixtures import make_agx, make_nano


def test_probe_nano(tmp_path):
    info = probe(str(make_nano(tmp_path)))
    assert info.model.startswith("NVIDIA Jetson Orin Nano")
    assert info.l4t == "R36.4.7"
    assert info.hw_max_mhz == 1020.0
    assert [r.label for r in info.rails] == ["VDD_IN", "VDD_CPU_GPU_CV", "VDD_SOC"]
    assert info.gpu_rail.label == "VDD_CPU_GPU_CV"
    assert info.board_rail.label == "VDD_IN"
    assert info.gpu_temp_path.endswith("/temp") and info.tj_temp_path.endswith("/temp")
    assert info.load_path.endswith("17000000.gpu/load")
    assert info.devfreq_dir.endswith("class/devfreq/17000000.gpu")
    assert round(info.mem_total_mib, 1) == round(7802744 / 1024, 1)


def test_probe_agx_two_chips_no_vdd_in(tmp_path):
    info = probe(str(make_agx(tmp_path)))
    assert info.l4t == "R36.4.3"
    assert info.hw_max_mhz == 1300.5
    assert [r.label for r in info.rails] == [
        "VDD_GPU_SOC",
        "VDD_CPU_CV",
        "VIN_SYS_5V0",
        "VDDQ_VDD2_1V8AO",
    ]
    assert info.gpu_rail.label == "VDD_GPU_SOC"
    assert info.board_rail is None  # rails are never summed
    assert info.rails[0].volt_path.endswith("in1_input")
    assert info.rails[0].curr_path.endswith("curr1_input")


def test_sum_of_shunt_voltages_is_not_a_rail(tmp_path):
    for make in (make_nano, make_agx):
        root = tmp_path / make.__name__
        info = probe(str(make(root)))
        assert not any("shunt" in r.label for r in info.rails)


def test_is_tegra_false_without_device_tree(tmp_path):
    assert not is_tegra(str(tmp_path))


def test_is_tegra_false_for_other_arm(tmp_path):
    p = tmp_path / "proc/device-tree/compatible"
    p.parent.mkdir(parents=True)
    p.write_text("raspberrypi,4-model-b\0brcm,bcm2711\0")
    assert not is_tegra(str(tmp_path))
    assert probe(str(tmp_path)) is None


def test_is_tegra_true_on_fixture(tmp_path):
    assert is_tegra(str(make_nano(tmp_path)))


def test_probe_none_without_gpu_devfreq(tmp_path):
    p = tmp_path / "proc/device-tree/compatible"
    p.parent.mkdir(parents=True)
    p.write_text("nvidia,p3767-0005\0nvidia,tegra234\0")
    assert is_tegra(str(tmp_path))
    assert probe(str(tmp_path)) is None


def test_gpu_info_row(tmp_path):
    g = gpu_info(probe(str(make_agx(tmp_path))))
    assert (g.index, g.uuid, g.driver, g.mig_enabled, g.power_limit_w) == (
        0,
        "TEGRA-nvidia-jetson-agx-orin-developer-kit",
        "R36.4.3",
        False,
        None,
    )
    assert g.name == "NVIDIA Jetson AGX Orin Developer Kit"
    assert round(g.mem_total_mib) == round(64349184 / 1024)


class _Done:
    def __init__(self, stdout="", returncode=0):
        self.stdout = stdout
        self.returncode = returncode


def test_query_power_mode_parses_first_line():
    calls = []

    def run(argv, **kw):
        calls.append((argv, kw))
        return _Done("NV Power Mode: MODE_50W\n3\n")

    assert query_power_mode(run=run, which=lambda n: "/usr/bin/nvpmodel") == "MODE_50W"
    assert calls[0][0] == ["/usr/bin/nvpmodel", "-q"]


def test_query_power_mode_fallback_path():
    calls = []

    def run(argv, **kw):
        calls.append(argv)
        return _Done("NV Power Mode: MAXN_SUPER\n2\n")

    assert query_power_mode(run=run, which=lambda n: None) == "MAXN_SUPER"
    assert calls[0][0] == NVPMODEL_FALLBACK == "/usr/sbin/nvpmodel"


def test_query_power_mode_timeout_or_error_is_none():
    seen = {}

    def timeout(argv, **kw):
        seen.update(kw)
        raise subprocess.TimeoutExpired(argv, 2)

    def missing(argv, **kw):
        raise FileNotFoundError

    def fail(argv, **kw):
        return _Done("", 1)

    assert query_power_mode(run=timeout, which=lambda n: None) is None
    assert seen["timeout"] == 2
    assert query_power_mode(run=missing, which=lambda n: None) is None
    assert query_power_mode(run=fail, which=lambda n: None) is None


def _move_load(root, dest_rel):
    import shutil

    src = root / "sys/devices/platform/17000000.gpu"
    dest = root / dest_rel
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(src), str(dest))
    return dest / "load" if dest.name == "17000000.gpu" else dest


def test_load_found_under_bus_at_0(tmp_path):
    root = make_nano(tmp_path)
    want = _move_load(root, "sys/devices/platform/bus@0/17000000.gpu")
    assert probe(str(root)).load_path == str(want)


def test_load_found_under_gpu_0(tmp_path):
    root = make_nano(tmp_path)
    shutil_dir = root / "sys/devices/platform/17000000.gpu"
    import shutil

    shutil.rmtree(shutil_dir)
    want = root / "sys/devices/platform/gpu.0/load"
    want.parent.mkdir(parents=True)
    want.write_text("0\n")
    assert probe(str(root)).load_path == str(want)


def test_load_missing_with_symlink_loop_returns_promptly(tmp_path):
    import shutil
    import time

    root = make_nano(tmp_path)
    shutil.rmtree(root / "sys/devices/platform/17000000.gpu")
    plat = root / "sys/devices/platform"
    (plat / "a").mkdir()
    (plat / "a/loop").symlink_to(plat / "a")
    start = time.monotonic()
    info = probe(str(root))
    assert time.monotonic() - start < 5
    assert info.load_path == str(plat / "17000000.gpu/load")


def test_query_power_mode_skips_other_lines():
    def run(argv, **kw):
        return _Done(
            "NVPM WARN: something\nNV Fan Mode:quiet\nNV Power Mode: MODE_30W\n2\n"
        )

    assert query_power_mode(run=run, which=lambda n: None) == "MODE_30W"
