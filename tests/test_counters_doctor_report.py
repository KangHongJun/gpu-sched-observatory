import json
import subprocess
from types import SimpleNamespace

from gso import cli
from gso.capability import (
    Capabilities,
    CountersStatus,
    DcgmStatus,
    GpuInfo,
)
from gso.counters import CounterProbe, Header, probe_counters
from gso.live_report import build, load_records, to_html, to_text

HEADER = (
    "# gso-pmsample 1 chip=GA10B device=0 trigger=sysclk\n"
    "# fields gr_active sm_active sm_occupancy tensor_active dram_active\n"
    "# dropped dram_active: needs 2 passes\n"
)
ROWS = "GPU 0 10.0 20.0 30.0 40.0 N/A\nGPU 0 11.0 21.0 31.0 41.0 N/A\n"
CMD = ["sudo", "-n", "/usr/local/bin/gso-pmsample"]


class FakeRun:
    def __init__(self, rc=0, out="", raises=None):
        self.rc, self.out, self.raises = rc, out, raises
        self.calls = []

    def __call__(self, argv, **kw):
        self.calls.append((argv, kw))
        if self.raises:
            raise self.raises
        return SimpleNamespace(returncode=self.rc, stdout=self.out, stderr="")


def test_probe_ok():
    run = FakeRun(0, HEADER + ROWS)
    p = probe_counters(CMD, device=0, uuid=None, run=run)
    assert p.ok and p.rows == 2 and p.error is None
    assert p.header.chip == "GA10B" and p.header.trigger == "sysclk"
    argv, kw = run.calls[0]
    assert argv == [
        *CMD,
        "--device",
        "0",
        "--interval-ms",
        "1000",
        "--seconds",
        "2",
    ]
    assert kw["stdin"] == subprocess.DEVNULL


def test_probe_uuid_target():
    run = FakeRun(0, HEADER + ROWS)
    probe_counters(CMD, device=None, uuid="GPU-x", run=run)
    assert run.calls[0][0][len(CMD) : len(CMD) + 2] == ["--uuid", "GPU-x"]


def test_probe_password_required():
    p = probe_counters(
        CMD, device=0, uuid=None, run=FakeRun(1, "sudo: a password is required\n")
    )
    assert not p.ok and p.error.startswith("needs sudo")


def test_probe_exit_codes_and_no_rows():
    p = probe_counters(CMD, device=0, uuid=None, run=FakeRun(3, ""))
    assert p.error.startswith("no permission")
    p = probe_counters(CMD, device=0, uuid=None, run=FakeRun(0, HEADER))
    assert not p.ok and p.error and p.header.chip == "GA10B"


def test_probe_timeout_and_oserror():
    exc = subprocess.TimeoutExpired("x", 20)
    p = probe_counters(CMD, device=0, uuid=None, run=FakeRun(raises=exc))
    assert p.error == "gso-pmsample test run timed out"
    p = probe_counters(CMD, device=0, uuid=None, run=FakeRun(raises=OSError("boom")))
    assert p.error == "failed to start gso-pmsample: boom"


def _caps(tegra):
    c = Capabilities(
        gpus=[GpuInfo(0, "GPU-t", "Test", "535", False)],
        dcgm=DcgmStatus(True, "", {1001: True}),
        nsys_path=None,
        is_root=False,
        mps_active=False,
    )
    if tegra:
        c.platform = "tegra"
        c.tegra = SimpleNamespace(
            model="Jetson",
            l4t="R36",
            load_path="/l",
            devfreq_dir="/nonexistent",
            hw_max_mhz=None,
            rails=[],
            gpu_rail=None,
            board_rail=None,
        )
    return c


def _ok_probe():
    h = Header(
        "GA10B",
        "0",
        "sysclk",
        ["gr_active", "sm_active", "sm_occupancy", "tensor_active", "dram_active"],
        {"dram_active": "needs 2 passes"},
    )
    return CounterProbe(True, h, 2, None)


def test_doctor_tegra_counters_lines():
    st = CountersStatus("cupti", CMD, "/usr/local/bin/gso-pmsample")
    out = cli.format_doctor(_caps(True), counters=st, probe=_ok_probe())
    assert "counters: cupti (/usr/local/bin/gso-pmsample)" in out
    assert "  gso-pmsample command: sudo -n /usr/local/bin/gso-pmsample" in out
    assert (
        "  test run: chip GA10B, trigger sysclk, kinds gr_active sm_active "
        "sm_occupancy tensor_active"
    ) in out.splitlines()
    assert "  dropped dram_active: needs 2 passes" in out
    assert (
        '  sudoers (unattended runs): install a root-owned copy, see "gso cupti build"'
        in out
    )


def test_doctor_tegra_probe_failed():
    st = CountersStatus("cupti", CMD, "x")
    out = cli.format_doctor(
        _caps(True), counters=st, probe=CounterProbe(False, None, 0, "boom")
    )
    assert "  test run failed: boom" in out


def test_doctor_tegra_not_built():
    reason = 'gso-pmsample not built (run "gso cupti build")'
    out = cli.format_doctor(_caps(True), counters=CountersStatus(reason=reason))
    assert f"counters: none - {reason}" in out
    assert "gso-pmsample command" not in out
    assert "sudoers (unattended runs)" in out


def test_doctor_server_default_unchanged():
    caps = _caps(False)
    assert cli.format_doctor(
        caps, counters=CountersStatus("dcgm")
    ) == cli.format_doctor(caps)
    out = cli.format_doctor(caps, counters=CountersStatus(reason="turned off"))
    assert "counters:" not in out


def test_doctor_server_cupti_lines():
    st = CountersStatus(
        "cupti",
        ["docker", "exec", "-i", "gso-cupti", "gso-pmsample"],
        "container gso-cupti",
    )
    out = cli.format_doctor(_caps(False), counters=st, probe=_ok_probe())
    assert "counters: cupti (container gso-cupti)" in out
    assert "sudoers" not in out


# ---- report ----------------------------------------------------------------------

S = 1_000_000_000


def _rec(t, metric, value, source):
    return {
        "ts_ns": int(t * S),
        "gpu_uuid": "GPU-a",
        "metric": metric,
        "value": value,
        "unit": "%",
        "source": source,
        "scope": "device",
        "quality": "measured",
        "pid": None,
        "context_id": None,
        "stream_id": None,
    }


def _report(tmp_path, recs):
    p = tmp_path / "r.jsonl"
    p.write_text("".join(json.dumps(r) + "\n" for r in recs))
    rs, info = load_records([p])
    r = build(rs)
    return r, info


def test_report_maps_cupti_to_counter_rows(tmp_path):
    recs = []
    for t in range(5):
        recs.append(_rec(t, "gpu.util", 50.0, "nvml"))
        recs.append(_rec(t, "cupti.sm_active", 80.0, "cupti"))
        recs.append(_rec(t, "cupti.tensor_active", 50.0, "cupti"))
    r, info = _report(tmp_path, recs)
    txt = to_text(r, info)
    assert "counters: CUPTI" in txt
    assert r["active"]["means"]["dcgm.sm_active"] == 80.0
    assert "SM active" in txt and "80.0" in txt
    assert "Device activity (CUPTI) and NVML util" in to_html(r, info)


def test_report_dcgm_file_unchanged_except_counters_line(tmp_path):
    recs = [_rec(t, "dcgm.sm_active", 40.0, "dcgm") for t in range(5)]
    recs += [_rec(t, "gpu.util", 50.0, "nvml") for t in range(5)]
    r, info = _report(tmp_path, recs)
    txt = to_text(r, info)
    assert "counters: DCGM" in txt
    assert r["active"]["means"]["dcgm.sm_active"] == 40.0
    assert "Device activity (DCGM) and NVML util" in to_html(r, info)


def test_report_both_keeps_dcgm_and_none_is_dash(tmp_path):
    recs = []
    for t in range(5):
        recs.append(_rec(t, "dcgm.sm_active", 40.0, "dcgm"))
        recs.append(_rec(t, "cupti.sm_active", 80.0, "cupti"))
    r, info = _report(tmp_path, recs)
    assert r["counters"] == "DCGM"
    assert r["active"]["means"]["dcgm.sm_active"] == 40.0
    r, info = _report(tmp_path, [_rec(t, "gpu.util", 5.0, "nvml") for t in range(3)])
    assert r["counters"] == "-" and "counters: -" in to_text(r, info)


def test_probe_forces_c_locale():
    run = FakeRun(0, HEADER + ROWS)
    probe_counters(CMD, device=0, uuid=None, run=run, environ={"LANG": "ko_KR"})
    env = run.calls[0][1]["env"]
    assert env["LC_ALL"] == "C" and env["LANG"] == "ko_KR"


def _gpu(i):
    return GpuInfo(i, f"GPU-{i}", "n", "d", False)


def _server_caps(*idx):
    return SimpleNamespace(platform="nvml", gpus=[_gpu(i) for i in idx])


def test_doctor_probe_tries_each_gpu_until_ok():
    ok = CounterProbe(True, Header(), 2, None)
    seen = []

    def fn(cmd, *, device, uuid):
        seen.append(uuid)
        return ok if uuid == "GPU-2" else CounterProbe(False, None, 0, f"no {uuid}")

    p = cli._doctor_probe(_server_caps(0, 1, 2, 3), SimpleNamespace(cmd=CMD), fn)
    assert seen == ["GPU-0", "GPU-1", "GPU-2"] and p.ok and p.gpu_index == 2


def test_doctor_probe_all_fail_reports_first():
    def fn(cmd, *, device, uuid):
        return CounterProbe(False, None, 0, f"no {uuid}")

    p = cli._doctor_probe(_server_caps(0, 1), SimpleNamespace(cmd=CMD), fn)
    assert not p.ok and p.error == "no GPU-0" and p.gpu_index == 0


def test_doctor_probe_jetson_uses_device_zero():
    calls = []

    def fn(cmd, *, device, uuid):
        calls.append((device, uuid))
        return CounterProbe(True, Header(), 1, None)

    caps = SimpleNamespace(platform="tegra", gpus=[_gpu(0)])
    cli._doctor_probe(caps, SimpleNamespace(cmd=CMD), fn)
    assert calls == [(0, None)]
