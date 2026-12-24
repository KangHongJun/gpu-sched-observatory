import subprocess
from pathlib import Path

import pytest

from gso import capability, cli
from gso.capability import (
    Capabilities,
    DcgmStatus,
    GpuInfo,
    detect,
    parse_profile_fields,
)
from tests.fakes import FakeNvml, fake_run

FIXTURE = Path(__file__).parent / "fixtures" / "dcgmi_profile_l_a5000.txt"
PROFILE_TEXT = FIXTURE.read_text()
DOCKER_CMD = ["docker", "exec", "gso-dcgm", "dcgmi"]


@pytest.fixture(autouse=True)
def hermetic(monkeypatch, tmp_path):
    """기본 인자(실제 환경 변수, ~/opt/nsys 글롭, pgrep)가 호스트 상태에 좌우되지 않게 한다."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("NSYS", raising=False)
    monkeypatch.setattr(capability, "_default_mps_listing", lambda: False)


NO_ROOT = "/nonexistent-gso-test-root"  # never a Jetson, whatever the host is


def any_which(n):
    return "/usr/bin/" + n


def no_mps():
    return False


def det(**kw):
    kw.setdefault("nvml", FakeNvml())
    kw.setdefault("which", lambda _: None)
    kw.setdefault("environ", {})
    kw.setdefault("glob", lambda _: [])
    kw.setdefault("is_root", lambda: False)
    kw.setdefault("mps_listing", no_mps)
    kw.setdefault("root", NO_ROOT)
    return detect(**kw)


# --- 브리프 테스트 -------------------------------------------------------
def test_dcgmi_missing():
    caps = detect(nvml=FakeNvml(), which=lambda _: None, root=NO_ROOT)
    assert caps.dcgm.available is False and "dcgmi not found" in caps.dcgm.reason


def test_hostengine_down():
    caps = detect(
        nvml=FakeNvml(),
        root=NO_ROOT,
        which=lambda n: "/usr/bin/" + n,
        run=fake_run(returncode=1, stdout="Unable to connect to host engine"),
    )
    assert caps.dcgm.available is False and "host engine" in caps.dcgm.reason


def test_nsys_missing_is_not_an_error():
    assert detect(nvml=FakeNvml(), which=lambda _: None, root=NO_ROOT).nsys_path is None


# --- DCGM ---------------------------------------------------------------
def test_parse_profile_fields_fixture():
    fields = parse_profile_fields(PROFILE_TEXT)
    assert all(fields[i] for i in (1001, 1002, 1003, 1004, 1005))
    assert 1006 not in fields


def test_parse_profile_fields_negative_cases():
    no_1004 = "| A.1 | 1002 | sm_active |\n| D.0 | 1001 | gr_engine_active |\n"
    assert parse_profile_fields(no_1004)[1004] is False
    lookalike = "| A.1 | 11001 | something |\n"
    fields = parse_profile_fields(lookalike)
    assert fields[1001] is False and fields[1004] is False


def test_dcgm_available_path():
    run = fake_run(stdout=PROFILE_TEXT)
    caps = det(which=any_which, run=run)
    assert caps.dcgm.available is True
    assert caps.dcgm.fields == {i: True for i in (1001, 1002, 1003, 1004, 1005)}
    assert run.argvs[0] == ["dcgmi", "discovery", "-l"]
    assert run.argvs[-1] == ["dcgmi", "profile", "-l", "-i", "0"]
    assert run.kwargs[0]["timeout"] == 5


def test_dcgm_partial_fields():
    text = "| A.1 | 1002 | sm_active |\n| D.0 | 1001 | gr_engine_active |\n"
    caps = det(which=any_which, run=fake_run(stdout=text))
    assert caps.dcgm.fields[1001] and caps.dcgm.fields[1002]
    assert not caps.dcgm.fields[1004]


def test_dcgm_unavailable_fields_all_false():
    caps = det()
    assert caps.dcgm.fields == {i: False for i in (1001, 1002, 1003, 1004, 1005)}


def test_docker_missing_names_docker():
    caps = det(dcgmi_cmd=DOCKER_CMD, run=fake_run(stdout=PROFILE_TEXT))
    assert caps.dcgm.available is False
    assert "docker" in caps.dcgm.reason


def test_dcgm_gpu_index_passed():
    run = fake_run(stdout=PROFILE_TEXT)
    det(
        nvml=FakeNvml(gpus=[{}, {}]),
        which=any_which,
        run=run,
        dcgmi_cmd=DOCKER_CMD,
        dcgm_gpu_index=0,
    )
    argv = run.argvs[-1]
    assert argv[:4] == DOCKER_CMD
    assert argv[argv.index("-i") + 1] == "0"


def test_dcgm_default_index_is_first_gpu_host_index():
    run = fake_run(stdout=PROFILE_TEXT)
    det(nvml=FakeNvml(gpus=[{}, {}]), which=any_which, run=run)
    assert run.argvs[-1][-1] == "0"


@pytest.mark.parametrize("exc", [FileNotFoundError, OSError])
def test_run_oserror_is_unavailable(exc):
    caps = det(which=any_which, run=fake_run(raises=exc))
    assert caps.dcgm.available is False and caps.dcgm.reason


def test_run_timeout_is_unavailable():
    exc = subprocess.TimeoutExpired(cmd="dcgmi", timeout=5)
    caps = det(which=any_which, run=fake_run(raises=exc))
    assert caps.dcgm.available is False and "timed out" in caps.dcgm.reason


@pytest.mark.parametrize(
    "out, needle",
    [
        ("Error: unable to find GPU id 9", "GPU id 9"),
        (
            "Error response from daemon: No such container: gso-dcgm",
            "No such container",
        ),
    ],
)
def test_nonzero_exit_not_host_engine(out, needle):
    caps = det(which=any_which, run=fake_run(returncode=1, stderr=out))
    reason = caps.dcgm.reason
    assert "exited with code 1" in reason and needle in reason
    assert "host engine" not in reason
    assert "--dcgm-gpu-index" in reason


def test_connection_failure_is_host_engine():
    caps = det(
        which=any_which,
        run=fake_run(returncode=1, stdout="Error: unable to establish a connection"),
    )
    assert "host engine" in caps.dcgm.reason


def test_zero_exit_no_fields_quotes_output():
    caps = det(which=any_which, run=fake_run(stdout="\nsomething odd happened\n"))
    assert "something odd happened" in caps.dcgm.reason


def test_zero_exit_but_no_fields_is_unavailable():
    caps = det(which=any_which, run=fake_run(stdout="garbage"))
    assert caps.dcgm.available is False


# --- NVML ---------------------------------------------------------------
def test_gpus_enumerated():
    caps = det(nvml=FakeNvml(gpus=[{}, {"name": "X"}], driver="550.1"))
    assert caps.gpus == [
        GpuInfo(0, "GPU-test-0000", "NVIDIA RTX A5000", "550.1", False),
        GpuInfo(1, "GPU-test-0001", "X", "550.1", False),
    ]
    assert caps.nvml_error is None


def test_bytes_normalised():
    caps = det(nvml=FakeNvml(as_bytes=True))
    g = caps.gpus[0]
    assert (g.name, g.uuid, g.driver) == (
        "NVIDIA RTX A5000",
        "GPU-test-0000",
        "535.00.00",
    )


def test_mig_enabled_and_not_supported():
    assert det(nvml=FakeNvml(gpus=[{"mig": 1}])).gpus[0].mig_enabled is True
    f = FakeNvml(errors={"nvmlDeviceGetMigMode": FakeNvml.NVMLError_NotSupported})
    assert det(nvml=f).gpus[0].mig_enabled is False


def test_nvml_init_failure():
    f = FakeNvml(errors={"nvmlInit": FakeNvml.NVMLError("no driver")})
    caps = det(nvml=f)
    assert caps.gpus == [] and caps.nvml_error


def test_init_shutdown_paired():
    f = FakeNvml()
    det(nvml=f)
    assert f.calls[0] == "nvmlInit" and f.calls[-1] == "nvmlShutdown"
    f2 = FakeNvml(errors={"nvmlDeviceGetCount": FakeNvml.NVMLError("x")})
    caps = det(nvml=f2)
    assert f2.calls[-1] == "nvmlShutdown" and caps.gpus == []


# --- MPS / root / nsys --------------------------------------------------
def test_mps_via_listing():
    assert det(mps_listing=lambda: True).mps_active is True


def test_mps_via_nvml():
    assert det(nvml=FakeNvml(mps_procs={0: [1]})).mps_active is True


def test_mps_false_when_both_empty():
    assert det().mps_active is False


def test_mps_listing_error_is_false():
    def boom():
        raise OSError("x")

    assert det(mps_listing=boom).mps_active is False


def test_is_root_injected():
    assert det(is_root=lambda: True).is_root is True
    assert det(is_root=lambda: False).is_root is False


def test_nsys_resolution_order(tmp_path):
    exe = tmp_path / "nsys_env"
    exe.write_text("#!/bin/sh\n")
    exe.chmod(0o755)
    which = lambda n: "/usr/bin/nsys" if n == "nsys" else None
    globbed = lambda _: ["/o/1/bin/nsys", "/o/2/bin/nsys"]
    # env var wins
    assert det(environ={"NSYS": str(exe)}, which=which, glob=globbed).nsys_path == str(
        exe
    )
    # env var not executable -> PATH
    bad = tmp_path / "nope"
    assert (
        det(environ={"NSYS": str(bad)}, which=which, glob=globbed).nsys_path
        == "/usr/bin/nsys"
    )
    # glob (newest = last in sorted order)
    assert det(which=lambda _: None, glob=globbed).nsys_path == "/o/2/bin/nsys"
    # none
    assert det().nsys_path is None


def test_import_does_not_touch_gpu():
    assert callable(capability.detect)


# --- doctor -------------------------------------------------------------
def canned(dcgm_ok=False, nsys=None):
    return Capabilities(
        gpus=[GpuInfo(0, "GPU-test-0000", "NVIDIA RTX A5000", "535.00", False)],
        dcgm=DcgmStatus(
            dcgm_ok,
            "ok" if dcgm_ok else "host engine is not running; start it first",
            {i: dcgm_ok for i in (1001, 1002, 1003, 1004, 1005)},
        ),
        nsys_path=nsys,
        is_root=False,
        mps_active=False,
    )


def test_doctor_cli(monkeypatch, capsys):
    monkeypatch.setattr(cli, "detect", lambda **kw: canned())
    assert cli.main(["doctor"]) == 0
    out = capsys.readouterr().out
    assert "NVIDIA RTX A5000" in out
    assert "host engine is not running" in out
    assert "N/A" in out
    assert "1001" not in out


def test_doctor_cli_available_shows_fields_and_options(monkeypatch, capsys):
    seen = {}

    def fake_detect(**kw):
        seen.update(kw)
        return canned(dcgm_ok=True, nsys="/opt/nsys/bin/nsys")

    monkeypatch.setattr(cli, "detect", fake_detect)
    rc = cli.main(
        ["doctor", "--dcgmi-cmd", "docker exec gso-dcgm dcgmi", "--dcgm-gpu-index", "0"]
    )
    out = capsys.readouterr().out
    assert rc == 0
    assert seen["dcgmi_cmd"] == DOCKER_CMD and seen["dcgm_gpu_index"] == 0
    assert "1004" in out and "/opt/nsys/bin/nsys" in out


# --- 기본 MPS listing (autouse 스텁을 우회) ---------------------------------
REAL_MPS_LISTING = capability._default_mps_listing


@pytest.mark.parametrize("rc, expected", [(0, True), (1, False)])
def test_default_mps_listing_pgrep(monkeypatch, rc, expected):
    run = fake_run(returncode=rc)
    monkeypatch.setattr(capability.subprocess, "run", run)
    assert REAL_MPS_LISTING() is expected
    # 15자로 잘린 comm 이름에 대한 정확 일치여야 한다(전체 이름은 매칭되지 않는다).
    assert run.argvs == [["pgrep", "-x", "nvidia-cuda-mps"]]


def test_default_mps_listing_oserror_is_false_via_detect(monkeypatch):
    monkeypatch.setattr(capability.subprocess, "run", fake_run(raises=OSError))
    monkeypatch.setattr(capability, "_default_mps_listing", REAL_MPS_LISTING)
    assert det(mps_listing=None).mps_active is False


# --- 장치별 NVML 오류 --------------------------------------------------------
def test_per_device_error_keeps_others():
    f = FakeNvml(
        gpus=[{}, {}, {}],
        mps_procs={2: [1]},
        errors={"nvmlDeviceGetUUID": {1: FakeNvml.NVMLError("boom")}},
    )
    caps = det(nvml=f)
    assert [g.index for g in caps.gpus] == [0, 2]
    assert "1" in caps.nvml_error and "nvmlDeviceGetUUID" in caps.nvml_error
    assert caps.mps_active is True
    assert f.calls.count("nvmlShutdown") == 1


def test_per_device_non_nvml_exception_skips():
    f = FakeNvml(
        gpus=[{}, {}],
        errors={"nvmlDeviceGetName": {0: RuntimeError("weird")}},
    )
    caps = det(nvml=f)
    assert [g.index for g in caps.gpus] == [1]
    assert caps.nvml_error


def test_nvml_error_none_when_all_ok():
    assert det(nvml=FakeNvml(gpus=[{}, {}])).nvml_error is None


# --- DCGM GPU id mapping ------------------------------------------------------
DISCOVERY_TEXT = (
    Path(__file__).parent / "fixtures" / "dcgmi_discovery_l_3gpu.txt"
).read_text()
U = [f"GPU-aaaaaaa{i}-0000-0000-0000-00000000000{i}" for i in range(3)]
# A container that was given only host GPU 2 lists it as its GPU 0.
SUBSET_TEXT = (
    "1 GPU found.\n"
    "+--------+------------------------------+\n"
    "| GPU ID | Device Information           |\n"
    "+--------+------------------------------+\n"
    "| 0      | Name: NVIDIA RTX A5000       |\n"
    "|        | PCI Bus ID: 00000000:30:00.0 |\n"
    f"|        | Device UUID: {U[2]} |\n"
    "+--------+------------------------------+\n"
)


def three_gpus():
    return FakeNvml(gpus=[{"uuid": u} for u in U])


def test_parse_discovery_fixture():
    assert capability.parse_discovery(DISCOVERY_TEXT) == {U[0]: 0, U[1]: 1, U[2]: 2}
    assert capability.parse_discovery(SUBSET_TEXT) == {U[2]: 0}
    assert capability.parse_discovery(PROFILE_TEXT) == {}
    assert capability.parse_discovery("") == {}


def test_target_gpu_is_matched_by_uuid():
    run = fake_run(results=[(0, SUBSET_TEXT, ""), (0, PROFILE_TEXT, "")])
    caps = det(nvml=three_gpus(), which=any_which, run=run, gpu_index=2)
    assert run.argvs[0] == ["dcgmi", "discovery", "-l"]
    assert run.argvs[1] == ["dcgmi", "profile", "-l", "-i", "0"]
    d = caps.dcgm
    assert d.available and d.gpu_index == 0 and d.index_source == "matched by UUID"
    assert d.gpu_map == {U[2]: 0} and d.warning is None
    assert capability.dcgm_index_for(caps, 2, None) == 0


def test_target_gpu_not_listed_by_dcgm_is_unavailable():
    run = fake_run(results=[(0, SUBSET_TEXT, ""), (0, PROFILE_TEXT, "")])
    caps = det(nvml=three_gpus(), which=any_which, run=run, gpu_index=1)
    assert caps.dcgm.available is False
    assert "does not list host GPU 1" in caps.dcgm.reason
    assert U[1] in caps.dcgm.reason and "--dcgm-gpu-index" in caps.dcgm.reason
    assert len(run.argvs) == 1  # no profile probe on some other GPU


def test_explicit_index_wins_but_a_mismatch_is_warned():
    run = fake_run(results=[(0, DISCOVERY_TEXT, ""), (0, PROFILE_TEXT, "")])
    caps = det(
        nvml=three_gpus(), which=any_which, run=run, gpu_index=2, dcgm_gpu_index=1
    )
    d = caps.dcgm
    assert d.available and d.gpu_index == 1 and d.index_source == "--dcgm-gpu-index"
    assert run.argvs[1][-1] == "1"
    assert "--dcgm-gpu-index 1" in d.warning and "GPU 2" in d.warning
    ok = det(
        nvml=three_gpus(),
        which=any_which,
        run=fake_run(results=[(0, DISCOVERY_TEXT, ""), (0, PROFILE_TEXT, "")]),
        gpu_index=2,
        dcgm_gpu_index=2,
    )
    assert ok.dcgm.warning is None


def test_unreadable_discovery_falls_back_to_the_host_index():
    run = fake_run(results=[(1, "", "unknown command"), (0, PROFILE_TEXT, "")])
    caps = det(nvml=three_gpus(), which=any_which, run=run, gpu_index=2)
    d = caps.dcgm
    assert d.available and d.gpu_index == 2 and d.gpu_map == {}
    assert "host index" in d.index_source
    assert capability.dcgm_index_for(caps, 2, None) == 2


def test_discovery_timeout_is_unavailable_without_a_second_wait():
    exc = subprocess.TimeoutExpired(cmd="dcgmi", timeout=5)
    run = fake_run(raises=exc)
    caps = det(nvml=three_gpus(), which=any_which, run=run, gpu_index=2)
    assert caps.dcgm.available is False and "timed out" in caps.dcgm.reason
    assert len(run.argvs) == 1


def test_doctor_shows_dcgm_ids_and_warning(monkeypatch, capsys):
    run = fake_run(results=[(0, SUBSET_TEXT, ""), (0, PROFILE_TEXT, "")])
    caps = det(nvml=three_gpus(), which=any_which, run=run, dcgm_gpu_index=1)
    out = cli.format_doctor(caps)
    rows = [ln for ln in out.splitlines() if "RTX A5000" in ln]
    assert [r.split()[-1] for r in rows] == ["-", "-", "0"]
    assert "DCGM id" in out and "probed DCGM GPU 1: --dcgm-gpu-index" in out
    assert "warning:" not in out  # host GPU 0 (the default target) is not in the map


def test_gpu_info_carries_total_memory_without_changing_equality():
    caps = det(nvml=FakeNvml(mem_total=24 * 1024**3, power_limit_mw=230000))
    assert caps.gpus and all(g.mem_total_mib == 24 * 1024 for g in caps.gpus)
    assert all(g.power_limit_w == 230 for g in caps.gpus)
    g = caps.gpus[0]
    assert g == GpuInfo(g.index, g.uuid, g.name, g.driver, g.mig_enabled)


def test_format_doctor_without_containers_unchanged():
    caps = det(nvml=three_gpus(), which=any_which, run=fake_run(results=[]))
    assert "nsys container" not in cli.format_doctor(caps)


def test_doctor_lists_containers_and_skips():
    from gso.trace.container_session import WrappedContainer

    caps = det(nvml=three_gpus(), which=any_which, run=fake_run(results=[]))
    c = WrappedContainer("ab" * 32, "c1", "aaaa", 1)
    out = cli.format_doctor(
        caps, containers=([(c, "recording")], [("other", "not yours")])
    )
    assert "nsys container c1: session gso-aaaa recording" in out
    assert "nsys container other: skipped (not yours)" in out
    out = cli.format_doctor(caps, containers=([(c, None)], []))
    assert "nsys container c1: session gso-aaaa missing" in out
    out = cli.format_doctor(caps, containers=([(c, "(boom)")], []))
    assert "session gso-aaaa (boom)" in out
    assert "nsys containers: none labelled gso.nsys" in cli.format_doctor(
        caps, containers=([], [])
    )
    assert "nsys containers: docker unavailable (no docker)" in cli.format_doctor(
        caps, containers="no docker"
    )


def _doctor_out(monkeypatch, capsys, list_wrapped, session_state):
    from gso.trace import container_session as cs

    caps = det(nvml=three_gpus(), which=any_which, run=fake_run(results=[]))
    monkeypatch.setattr(cli, "detect", lambda **kw: caps)
    monkeypatch.setattr(cs, "list_wrapped", list_wrapped)
    monkeypatch.setattr(cs, "session_state", session_state)
    assert cli.main(["doctor"]) == 0
    return capsys.readouterr().out


def test_doctor_main_container_lines(monkeypatch, capsys):
    from gso.trace import container_session as cs

    a = cs.WrappedContainer("ab" * 32, "ca", "aaaa", 1)
    b = cs.WrappedContainer("cd" * 32, "cb", "bbbb", 2)

    def state(c, run=None):
        if c is b:
            raise cs.ContainerError("nsys sessions list failed\nsecond line")
        return "Launched"

    out = _doctor_out(
        monkeypatch, capsys, lambda *x, **k: ([a, b], [("cc", "not yours")]), state
    )
    assert "nsys container ca: session gso-aaaa Launched" in out
    assert "nsys container cb: session gso-bbbb (nsys sessions list failed)" in out
    assert "nsys container cc: skipped (not yours)" in out


def test_doctor_main_docker_unavailable(monkeypatch, capsys):
    from gso.trace import container_session as cs

    def boom(*a, **k):
        raise cs.DockerUnavailable("docker not found\nmore")

    out = _doctor_out(monkeypatch, capsys, boom, lambda *a, **k: None)
    assert "nsys containers: docker unavailable (docker not found)" in out


# --- Jetson (Tegra) ------------------------------------------------------
from gso.cli import resolve_gpu
from tests.tegra_fixtures import make_nano


class _RaisingNvml(FakeNvml):
    def nvmlInit(self):
        raise AssertionError("nvmlInit must not be called on Tegra")


def test_detect_tegra(tmp_path):
    caps = det(nvml=_RaisingNvml(), root=str(make_nano(tmp_path)))
    assert caps.platform == "tegra" and caps.tegra is not None
    assert [g.index for g in caps.gpus] == [0] and caps.nvml_error is None
    assert caps.dcgm.available is False
    assert caps.dcgm.reason == "not available on Jetson"
    assert caps.mps_active is False


def test_detect_tegra_does_not_touch_nvml(tmp_path):
    nvml = FakeNvml()
    det(nvml=nvml, root=str(make_nano(tmp_path)))
    assert nvml.calls == []


def test_detect_non_tegra_uses_nvml(tmp_path):
    caps = det(nvml=FakeNvml(), root=str(tmp_path))
    assert caps.platform == "nvml" and caps.tegra is None
    assert [g.index for g in caps.gpus] == [0]


def _caps_with(indices):
    return Capabilities(
        gpus=[GpuInfo(i, f"GPU-{i}", "g", "1", False) for i in indices],
        dcgm=DcgmStatus(False, "x", {}),
        nsys_path=None,
        is_root=False,
        mps_active=False,
    )


def test_resolve_gpu_single_gpu_default():
    assert resolve_gpu(None, _caps_with([0])) == 0
    assert resolve_gpu(None, _caps_with([3])) == 3


def test_resolve_gpu_many_needs_flag():
    msg = resolve_gpu(None, _caps_with([0, 1, 2]))
    assert isinstance(msg, str) and "--gpu" in msg and "0, 1, 2" in msg


def test_resolve_gpu_none_found():
    assert isinstance(resolve_gpu(None, _caps_with([])), str)


def test_resolve_gpu_explicit_kept():
    assert resolve_gpu(2, _caps_with([0, 1, 2])) == 2
    assert resolve_gpu(7, _caps_with([0])) == 7


def test_doctor_tegra_agx(tmp_path):
    from tests.tegra_fixtures import make_agx

    root = make_agx(tmp_path)
    caps = det(nvml=_RaisingNvml(), root=str(root))
    out = cli.format_doctor(caps, power_mode="MODE_50W")
    expected = [
        "platform: tegra (NVIDIA Jetson AGX Orin Developer Kit, L4T R36.4.3)",
        f"gpu load: {root}/sys/devices/platform/17000000.gpu/load",
        "gpu clock: 306 / 816 MHz (hardware max 1300 MHz)",
        (
            "power rails: VDD_GPU_SOC, VDD_CPU_CV, VIN_SYS_5V0, VDDQ_VDD2_1V8AO "
            "(gpu: VDD_GPU_SOC, board: none)"
        ),
        "power mode: MODE_50W",
        "memory bandwidth (EMC): not available without root",
    ]
    lines = out.splitlines()
    for e in expected:
        assert e in lines
    assert "DCGM:" not in out and "MPS active:" not in out
    assert "dcgmi command" not in out
    assert "nsys:" in out and "root:" in out


def test_doctor_tegra_unknowns(tmp_path):
    caps = det(nvml=_RaisingNvml(), root=str(make_nano(tmp_path)))
    out = cli.format_doctor(caps)
    assert "power mode: N/A" in out
    assert "gpu clock: " in out and "MHz (hardware max" in out


def test_doctor_server_unchanged():
    out = cli.format_doctor(det(nvml=FakeNvml()), dcgmi=("dcgmi", "default"))
    assert out == (
        "GPUs\n"
        "  idx name                        driver        MIG  DCGM id\n"
        "  0   NVIDIA RTX A5000            535.00.00     off  N/A\n"
        "DCGM: unavailable - dcgmi not found in PATH; "
        "install DCGM or pass --dcgmi-cmd.\n"
        "  dcgmi command: dcgmi (default)\n"
        "nsys: N/A\n"
        "root: no (captures mask other users' PIDs)\n"
        "MPS active: no"
    )


def test_detect_tegra_without_gpu_adds_reason(tmp_path):
    p = tmp_path / "proc/device-tree/compatible"
    p.parent.mkdir(parents=True)
    p.write_text("nvidia,p3767-0005\0nvidia,tegra234\0")
    caps = det(
        nvml=FakeNvml(errors={"nvmlInit": RuntimeError("no driver")}),
        root=str(tmp_path),
    )
    assert caps.platform == "nvml"
    assert "NVML init failed" in caps.nvml_error
    assert "no Tegra GPU found" in caps.nvml_error


def _caps_for(platform, counters=None):
    kw = {} if counters is None else {"counters": counters}
    return Capabilities(
        gpus=[],
        dcgm=DcgmStatus(False, "x", {}),
        nsys_path=None,
        is_root=False,
        mps_active=False,
        platform=platform,
        **kw,
    )


def test_effective_counters_default_server_is_dcgm():
    assert capability.effective_counters(_caps_for("nvml")).source == "dcgm"


def test_effective_counters_default_tegra_stays_none():
    c = capability.effective_counters(_caps_for("tegra"))
    assert c.source == "none" and not c.reason


def test_effective_counters_keeps_selected_and_reasoned():
    cupti = capability.CountersStatus("cupti", ["h"], "env")
    assert capability.effective_counters(_caps_for("tegra", cupti)) is cupti
    off = capability.CountersStatus(reason="turned off (--counters none)")
    assert capability.effective_counters(_caps_for("nvml", off)) is off
