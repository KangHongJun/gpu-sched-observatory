import subprocess
from types import SimpleNamespace

import pytest

import gso.capability as cap
from gso import cli, cli_dcgm

# captured at import, before the autouse conftest fixture stubs it for each test
REAL_CONTAINER_RUNNING = cap.container_running


def proc(rc=0, out="", err=""):
    return subprocess.CompletedProcess([], rc, out, err)


# --- resolve_dcgmi_cmd -------------------------------------------------------


def test_flag_wins_over_env_and_container(monkeypatch):
    monkeypatch.setattr(cap, "container_running", lambda *a, **k: True)
    cmd, src = cap.resolve_dcgmi_cmd(
        "docker exec other dcgmi", environ={"GSO_DCGMI_CMD": "x dcgmi"}
    )
    assert cmd == ["docker", "exec", "other", "dcgmi"]
    assert src == "--dcgmi-cmd"


def test_env_wins_over_container(monkeypatch):
    monkeypatch.setattr(cap, "container_running", lambda *a, **k: True)
    cmd, src = cap.resolve_dcgmi_cmd(None, environ={"GSO_DCGMI_CMD": "ssh h dcgmi"})
    assert cmd == ["ssh", "h", "dcgmi"]
    assert src == "GSO_DCGMI_CMD"


def test_running_container_is_used(monkeypatch):
    monkeypatch.setattr(cap, "container_running", lambda *a, **k: True)
    cmd, src = cap.resolve_dcgmi_cmd(None, environ={"GSO_DCGMI_CMD": "  "})
    assert cmd == ["docker", "exec", "gso-dcgm", "dcgmi"]
    assert "gso-dcgm" in src


def test_default_is_plain_dcgmi():
    assert cap.resolve_dcgmi_cmd(None, environ={}) == (["dcgmi"], "default")


# --- container_running (the real function, not the conftest stub) -------------


@pytest.fixture
def real_container_running():
    return REAL_CONTAINER_RUNNING


def test_container_running_reads_docker_inspect(real_container_running):
    seen = []

    def run(cmd, **kw):
        seen.append(cmd)
        return proc(0, "true\n")

    assert real_container_running("gso-dcgm", run=run, which=lambda n: "/x/docker")
    assert seen == [["docker", "inspect", "-f", "{{.State.Running}}", "gso-dcgm"]]


@pytest.mark.parametrize(
    "result",
    [proc(0, "false\n"), proc(1, "", "No such object"), OSError("boom")],
)
def test_container_running_false_cases(real_container_running, result):
    def run(cmd, **kw):
        if isinstance(result, Exception):
            raise result
        return result

    assert not real_container_running("gso-dcgm", run=run, which=lambda n: "/x/docker")


def test_container_running_without_docker(real_container_running):
    assert not real_container_running("gso-dcgm", which=lambda n: None)


# --- CLI wiring --------------------------------------------------------------


def test_dcgmi_cmd_flag_defaults_to_none():
    p = cli.build_parser()
    assert p.parse_args(["doctor"]).dcgmi_cmd is None
    assert p.parse_args(["live", "--gpu", "0"]).dcgmi_cmd is None


def test_doctor_uses_resolved_command_and_prints_it(monkeypatch, capsys):
    monkeypatch.setattr(cap, "container_running", lambda *a, **k: True)
    seen = {}

    def fake_detect(**kw):
        seen.update(kw)
        return cap.Capabilities(
            gpus=[],
            dcgm=cap.DcgmStatus(False, "test", {}),
            nsys_path=None,
            is_root=False,
            mps_active=False,
            nvml_error=None,
        )

    monkeypatch.setattr(cli, "detect", fake_detect)
    assert cli.main(["doctor"]) == 0
    assert seen["dcgmi_cmd"] == ["docker", "exec", "gso-dcgm", "dcgmi"]
    out = capsys.readouterr().out
    assert (
        "dcgmi command: docker exec gso-dcgm dcgmi (container gso-dcgm is running)"
        in out
    )


# --- gso dcgm ------------------------------------------------------------------


class FakeDocker:
    def __init__(self, state, ready_after=0, fail=()):
        self.state = state  # "running" | "stopped" | None
        self.ready_after = ready_after
        self.fail = set(fail)
        self.calls = []

    def __call__(self, cmd, **kw):
        self.calls.append(cmd)
        verb = cmd[1]
        if verb in self.fail:
            return proc(1, "", f"{verb} error")
        if verb == "inspect":
            if self.state is None:
                return proc(1, "", "No such object")
            return proc(0, "true\n" if self.state == "running" else "false\n")
        if verb == "exec":
            if self.ready_after > 0:
                self.ready_after -= 1
                return proc(1)
            return proc(0)
        if verb in ("run", "start"):
            self.state = "running"
        if verb == "stop":
            self.state = "stopped"
        return proc(0)

    def verbs(self):
        return [c[1] for c in self.calls]


def dcgm(action, docker, gpus=None, image=cli_dcgm.IMAGE, clock=None):
    out, err = [], []

    class W:
        def __init__(self, sink):
            self.sink = sink

        def write(self, s):
            self.sink.append(s)

        def flush(self):
            pass

    t = [0.0]

    def sleep(s):
        t[0] += s

    rc = cli_dcgm.run(
        SimpleNamespace(action=action, gpus=gpus, image=image),
        run=docker,
        sleep=sleep,
        clock=clock or (lambda: t[0]),
        out=W(out),
        err=W(err),
    )
    return rc, "".join(out), "".join(err)


def test_parser_has_dcgm_subcommand():
    a = cli.build_parser().parse_args(["dcgm", "start", "--gpus", "2"])
    assert (a.command, a.action, a.gpus, a.image) == (
        "dcgm",
        "start",
        "2",
        cli_dcgm.IMAGE,
    )


def test_start_creates_container_for_chosen_gpus_and_waits():
    d = FakeDocker(None, ready_after=2)
    rc, out, _ = dcgm("start", d, gpus="0,2")
    assert rc == 0
    run_cmd = next(c for c in d.calls if c[1] == "run")
    assert run_cmd == [
        "docker", "run", "-d", "--name", "gso-dcgm",
        "--gpus", '"device=0,2"', "--cap-add", "SYS_ADMIN", cli_dcgm.IMAGE,
    ]  # fmt: skip
    assert d.verbs().count("exec") == 3
    assert "running" in out


def test_start_all_gpus():
    d = FakeDocker(None)
    assert dcgm("start", d, gpus="all")[0] == 0
    assert "all" in next(c for c in d.calls if c[1] == "run")


def test_start_without_gpus_refuses_to_create():
    d = FakeDocker(None)
    rc, _, err = dcgm("start", d)
    assert rc == 2
    assert "--gpus" in err
    assert "run" not in d.verbs()


def test_start_restarts_stopped_container_and_ignores_gpus():
    d = FakeDocker("stopped")
    rc, _, err = dcgm("start", d, gpus="1")
    assert rc == 0
    assert "start" in d.verbs() and "run" not in d.verbs()
    assert "ignored" in err


def test_start_is_noop_when_running():
    d = FakeDocker("running")
    rc, out, _ = dcgm("start", d)
    assert rc == 0 and "already running" in out
    assert d.verbs() == ["inspect"]


def test_start_reports_engine_that_never_answers():
    d = FakeDocker(None, ready_after=10**6)
    rc, _, err = dcgm("start", d, gpus="2")
    assert rc == 1
    assert "docker logs gso-dcgm" in err


def test_start_reports_docker_run_failure():
    d = FakeDocker(None, fail={"run"})
    rc, _, err = dcgm("start", d, gpus="2")
    assert rc == 1 and "run error" in err


def test_stop_and_status():
    d = FakeDocker("running")
    assert dcgm("status", d)[1].strip() == "gso-dcgm: running"
    rc, out, _ = dcgm("stop", d)
    assert rc == 0 and "stopped" in out and "stop" in d.verbs()
    assert dcgm("status", d)[1].strip() == "gso-dcgm: stopped"
    assert "nothing to stop" in dcgm("stop", d)[1]
    assert dcgm("status", FakeDocker(None))[1].strip() == "gso-dcgm: not created"


def test_missing_docker():
    def run(cmd, **kw):
        raise FileNotFoundError("docker")

    rc, _, err = dcgm("status", run)
    assert rc == 1 and "docker not found" in err
