from types import SimpleNamespace

import gso.capability
from gso.counters import (
    CUPTI_METRIC,
    DCGM_METRIC,
    KINDS,
    LABEL,
    ROOT_COPY,
    Header,
    built_path,
    parse_header_line,
    parse_row,
    resolve_pmsample_cmd,
)


def _raise(path):
    raise OSError("absent")


def test_kinds_and_names():
    assert KINDS == (
        "gr_active",
        "sm_active",
        "sm_occupancy",
        "tensor_active",
        "dram_active",
    )
    assert CUPTI_METRIC["tensor_active"] == "cupti.tensor_active"
    assert DCGM_METRIC["gr_active"] == "dcgm.gr_engine_active"
    assert LABEL["sm_occupancy"] == "SM Occupancy"


def test_parse_header_lines():
    h = Header()
    assert parse_header_line("# gso-pmsample 1 chip=GA10B device=0 trigger=sysclk", h)
    assert parse_header_line(
        "# fields gr_active sm_active sm_occupancy tensor_active dram_active", h
    )
    assert parse_header_line("# dropped dram_active: needs 2 passes", h)
    assert (h.chip, h.device, h.trigger) == ("GA10B", "0", "sysclk")
    assert h.fields == list(KINDS)
    assert h.dropped == {"dram_active": "needs 2 passes"}
    assert not parse_header_line("hello", h)


def test_parse_row():
    f = list(KINDS)
    assert parse_row("GPU 0 99.3 89.7 23.9 56.5 N/A", f) == {
        "gr_active": 99.3,
        "sm_active": 89.7,
        "sm_occupancy": 23.9,
        "tensor_active": 56.5,
        "dram_active": None,
    }


def test_parse_row_short_and_bad_values():
    f = list(KINDS)
    assert parse_row("GPU 0 1.0 nan", f) == {
        "gr_active": 1.0,
        "sm_active": None,
        "sm_occupancy": None,
        "tensor_active": None,
        "dram_active": None,
    }
    assert parse_row("FAIL cuptiPmSamplingEnable: ...", f) is None
    assert parse_row("", f) is None


def test_built_path_honours_xdg():
    assert built_path({"XDG_DATA_HOME": "/x"}) == "/x/gso/bin/gso-pmsample"
    assert built_path({"HOME": "/h"}) == "/h/.local/share/gso/bin/gso-pmsample"


def test_resolve_order_arg_env():
    assert resolve_pmsample_cmd("my helper", platform="tegra", environ={})[0] == [
        "my",
        "helper",
    ]
    cmd, src = resolve_pmsample_cmd(
        None, platform="tegra", environ={"GSO_PMSAMPLE_CMD": "a b"}
    )
    assert (cmd, src) == (["a", "b"], "GSO_PMSAMPLE_CMD")


def test_resolve_tegra_prefers_root_copy():
    env = {"HOME": "/h"}
    cmd, _ = resolve_pmsample_cmd(
        None,
        platform="tegra",
        environ=env,
        isfile=lambda p: True,
        stat=lambda p: SimpleNamespace(st_uid=0),
    )
    assert cmd == ["sudo", "-n", ROOT_COPY]


def test_resolve_tegra_ignores_root_copy_not_owned_by_root():
    env = {"HOME": "/h"}
    cmd, _ = resolve_pmsample_cmd(
        None,
        platform="tegra",
        environ=env,
        isfile=lambda p: True,
        stat=lambda p: SimpleNamespace(st_uid=1000),
    )
    assert cmd == ["sudo", "-n", built_path(env)]


def test_resolve_tegra_built_binary():
    env = {"HOME": "/h"}
    built = built_path(env)
    cmd, _ = resolve_pmsample_cmd(
        None,
        platform="tegra",
        environ=env,
        isfile=lambda p: p == built,
        stat=_raise,
    )
    assert cmd == ["sudo", "-n", built]


def test_resolve_tegra_nothing_built():
    cmd, reason = resolve_pmsample_cmd(
        None,
        platform="tegra",
        environ={"HOME": "/h"},
        isfile=lambda p: False,
        stat=_raise,
    )
    assert cmd is None
    assert reason == 'gso-pmsample not built (run "gso cupti build")'


def test_resolve_server_container(monkeypatch):
    seen = []

    def fake_running(name, run=None, which=None):
        seen.append(name)
        return True

    monkeypatch.setattr(gso.capability, "container_running", fake_running)
    cmd, _ = resolve_pmsample_cmd(None, platform="nvml", environ={})
    assert cmd == ["docker", "exec", "-i", "gso-cupti", "gso-pmsample"]
    assert seen == ["gso-cupti"]


def test_resolve_server_no_container():
    cmd, reason = resolve_pmsample_cmd(
        None, platform="nvml", environ={}, which=lambda n: None
    )
    assert cmd is None
    assert reason == 'gso-cupti container not running (run "gso cupti start --gpus N")'


def test_explain_failure_messages():
    from gso.counters import explain_failure

    assert explain_failure(3, "") == "no permission for GPU counters (needs root)"
    assert explain_failure(4, "x") == (
        "PM sampling not available (needs CUDA 12.6+ and a Turing or newer GPU)"
    )
    sudo = 'needs sudo — run "sudo -v" first, or add a sudoers rule (gso doctor)'
    assert explain_failure(1, "sudo: a password is required") == sudo
    assert explain_failure(3, "sudo: a password is required") == sudo
    assert explain_failure(2, "boom\nlast") == "gso-pmsample exited with code 2: last"
    assert explain_failure(None, "") == "gso-pmsample exited with code None"


def test_resolve_tegra_ignores_group_writable_root_copy():
    env = {"HOME": "/h"}
    cmd, _ = resolve_pmsample_cmd(
        None,
        platform="tegra",
        environ=env,
        isfile=lambda p: True,
        stat=lambda p: SimpleNamespace(st_uid=0, st_mode=0o100775),
    )
    assert cmd == ["sudo", "-n", built_path(env)]
