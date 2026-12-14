import subprocess
from types import SimpleNamespace

from gso import cli, cli_cupti


def proc(rc=0, out="", err=""):
    return subprocess.CompletedProcess([], rc, out, err)


class FakeDocker:
    def __init__(self, state, fail=(), build_err="", helper=True):
        self.helper = helper
        self.state = state  # "running" | "stopped" | None
        self.fail = set(fail)
        self.build_err = build_err
        self.calls = []

    def __call__(self, cmd, **kw):
        self.calls.append(cmd)
        verb = cmd[1]
        if verb == "exec" and cmd[3] == "test":
            return proc(0 if self.helper else 1)
        if verb == "exec" and "exec" in self.fail:
            return proc(1, "", self.build_err)
        if verb in self.fail:
            return proc(1, "", f"{verb} error")
        if verb == "inspect":
            if self.state is None:
                return proc(1, "", "No such object")
            return proc(0, "true\n" if self.state == "running" else "false\n")
        if verb in ("run", "start"):
            self.state = "running"
        if verb == "stop":
            self.state = "stopped"
        return proc(0)

    def verbs(self):
        return [c[1] for c in self.calls]


class W:
    def __init__(self):
        self.parts = []

    def write(self, s):
        self.parts.append(s)

    def flush(self):
        pass

    def text(self):
        return "".join(self.parts)


def cupti(action, docker, gpus=None, image=cli_cupti.IMAGE, tegra=False):
    out, err = W(), W()
    rc = cli_cupti.run(
        SimpleNamespace(action=action, gpus=gpus, image=image),
        run=docker,
        out=out,
        err=err,
        is_tegra=lambda: tegra,
    )
    return rc, out.text(), err.text()


def test_parser_has_gpus_and_image():
    a = cli.build_parser().parse_args(["cupti", "start", "--gpus", "2"])
    assert (a.action, a.gpus, a.image) == ("start", "2", cli_cupti.IMAGE)
    assert cli_cupti.IMAGE == "nvcr.io/nvidia/cuda:12.8.1-devel-ubuntu24.04"


def test_status_not_created():
    rc, out, _ = cupti("status", FakeDocker(None))
    assert rc == 0
    assert out.strip() == "gso-cupti: not created"


def test_status_running_and_stopped():
    assert cupti("status", FakeDocker("running"))[1].strip() == "gso-cupti: running"
    assert cupti("status", FakeDocker("stopped"))[1].strip() == "gso-cupti: stopped"


def test_start_requires_gpus():
    d = FakeDocker(None)
    rc, _, err = cupti("start", d)
    assert rc == 2
    assert "--gpus" in err
    assert d.verbs() == ["inspect"]


def test_start_creates_with_sys_admin_and_mount():
    d = FakeDocker(None)
    rc, _, _ = cupti("start", d, gpus="2")
    assert rc == 0
    run_cmd = next(c for c in d.calls if c[1] == "run")
    assert run_cmd == [
        "docker", "run", "-d", "--name", "gso-cupti",
        "--gpus", '"device=2"', "--cap-add", "SYS_ADMIN",
        "-v", f"{cli_cupti.source_path()}:/opt/gso/pmsample.cpp:ro",
        cli_cupti.IMAGE, "sleep", "infinity",
    ]  # fmt: skip


def test_start_builds_inside_container():
    d = FakeDocker(None)
    cupti("start", d, gpus="all")
    build = d.calls[2]
    assert build[:5] == ["docker", "exec", "gso-cupti", "sh", "-c"]
    assert "g++" in build[5]
    assert "/usr/local/bin/gso-pmsample" in build[5]
    assert "/opt/gso/pmsample.cpp" in build[5]
    assert "/usr/local/cuda" in build[5]
    assert d.verbs() == ["inspect", "run", "exec"]


def test_build_failure_reports_and_exits_1():
    d = FakeDocker(None, fail=("exec",), build_err="warn\nfatal: no cupti header\n")
    rc, _, err = cupti("start", d, gpus="2")
    assert rc == 1
    assert "fatal: no cupti header" in err
    assert "rm" not in d.verbs()


def test_run_failure_exits_1():
    rc, _, err = cupti("start", FakeDocker(None, fail=("run",)), gpus="2")
    assert rc == 1
    assert "run error" in err


def test_start_existing_stopped_ignores_gpus_and_rebuilds():
    d = FakeDocker("stopped")
    rc, _, err = cupti("start", d, gpus="2")
    assert rc == 0
    assert "--gpus is ignored" in err
    assert "run" not in d.verbs()
    assert d.verbs() == ["inspect", "start", "exec"]


def test_start_already_running_with_helper():
    d = FakeDocker("running")
    rc, out, _ = cupti("start", d)
    assert rc == 0
    assert "already running" in out
    assert d.verbs() == ["inspect", "exec"]
    assert d.calls[1][3] == "test"


def test_start_running_without_helper_builds():
    d = FakeDocker("running", helper=False)
    rc, out, _ = cupti("start", d)
    assert rc == 0
    assert d.verbs() == ["inspect", "exec", "exec"]
    assert d.calls[2][3:5] == ["sh", "-c"]
    assert "running" in out


def test_start_running_without_helper_build_failure():
    d = FakeDocker("running", helper=False, fail=("exec",), build_err="boom")
    rc, _, err = cupti("start", d)
    assert rc == 1
    assert "boom" in err


def test_stop_running():
    d = FakeDocker("running")
    rc, out, _ = cupti("stop", d)
    assert rc == 0
    assert d.verbs() == ["inspect", "stop"]
    assert "gso-cupti: stopped" in out


def test_stop_not_running():
    rc, out, _ = cupti("stop", FakeDocker("stopped"))
    assert rc == 0
    assert "nothing to stop" in out


def test_refuses_on_tegra():
    d = FakeDocker(None)
    for action in ("start", "stop", "status"):
        rc, _, err = cupti(action, d, gpus="2", tegra=True)
        assert rc == 1
        assert "Jetson" in err
    assert d.calls == []


def test_docker_missing():
    def run(cmd, **kw):
        raise FileNotFoundError

    rc, _, err = cupti("status", run)
    assert rc == 1
    assert "docker not found" in err
