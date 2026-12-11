"""container_session: docker와 /proc는 가짜로 대체한다."""

from __future__ import annotations

import shutil
import sqlite3
import subprocess
import threading
from pathlib import Path

import pytest

from gso import capability
from gso.trace import container_session as cs
from gso.trace import nsys_capture
from gso.trace.nsys_capture import CaptureCancelled

ID_A = "a" * 64
ID_B = "b" * 64
NSYS = "/opt/gso-nsys/bin/nsys"


class FakeDocker:
    """subprocess.run 호환. argv 앞부분(접두사)으로 응답한다."""

    def __init__(self, answers=None):
        self.calls: list[list[str]] = []
        self.answers = answers or []  # (prefix list, result | exception | callable)

    def on(self, prefix, result):
        self.answers.append((prefix, result))

    def __call__(self, argv, **kw):
        argv = list(argv)
        self.calls.append(argv)
        for prefix, result in self.answers:
            if argv[: len(prefix)] == prefix:
                if callable(result):
                    result = result(argv)
                if isinstance(result, BaseException):
                    raise result
                return result
        return done(argv)


def done(argv, out="", err="", rc=0):
    return subprocess.CompletedProcess(argv, rc, out, err)


def write_proc(root: Path, pid: int, uid: int | None = None, cgroup: str = "0::/"):
    d = root / str(pid)
    d.mkdir(parents=True, exist_ok=True)
    if uid is not None:
        (d / "status").write_text(f"Name:\tx\nUid:\t{uid}\t{uid}\t{uid}\t{uid}\n")
    (d / "cgroup").write_text(cgroup + "\n")


def ps_fake(rows, inspect_rows):
    f = FakeDocker()
    f.on(
        ["docker", "ps"],
        done([], "".join(f"{i[:12]}\t{n}\t{lb}\n" for i, n, lb in rows)),
    )
    f.on(
        ["docker", "inspect"], done([], "".join(f"{i}\t{p}\n" for i, p in inspect_rows))
    )
    return f


def c(label="infer", name="infer", id=ID_A, pid=100):
    return cs.WrappedContainer(id=id, name=name, label=label, pid=pid)


def test_list_wrapped_keeps_only_my_containers(tmp_path):
    write_proc(tmp_path, 100, 1003)
    write_proc(tmp_path, 200, 1001)
    f = ps_fake(
        [(ID_A, "infer", "infer"), (ID_B, "other", "other")],
        [(ID_A, 100), (ID_B, 200)],
    )
    mine, skipped = cs.list_wrapped(run=f, uid=1003, proc_root=tmp_path)
    assert f.calls[0] == [
        "docker",
        "ps",
        "--filter",
        "label=gso.nsys",
        "--format",
        '{{.ID}}\t{{.Names}}\t{{.Label "gso.nsys"}}',
    ]
    assert f.calls[1] == [
        "docker",
        "inspect",
        "--format",
        "{{.Id}}\t{{.State.Pid}}",
        ID_A[:12],
        ID_B[:12],
    ]
    assert mine == [cs.WrappedContainer(id=ID_A, name="infer", label="infer", pid=100)]
    assert skipped == [("other", "started by another user")]


def test_list_wrapped_skips_unreadable_owner(tmp_path):
    f = ps_fake([(ID_A, "infer", "infer")], [(ID_A, 100)])
    mine, skipped = cs.list_wrapped(run=f, uid=1003, proc_root=tmp_path)
    assert mine == []
    assert skipped == [("infer", "cannot read owner")]


def test_list_wrapped_docker_missing_raises_unavailable():
    def boom(argv, **kw):
        raise FileNotFoundError("docker")

    with pytest.raises(cs.DockerUnavailable):
        cs.list_wrapped(run=boom, uid=1)


def test_list_wrapped_docker_failure_includes_stderr():
    f = FakeDocker()
    f.on(["docker", "ps"], done([], "", "Cannot connect to the Docker daemon", 1))
    with pytest.raises(cs.DockerUnavailable, match="Cannot connect"):
        cs.list_wrapped(run=f, uid=1)


def test_containers_on_gpu_matches_cgroup(tmp_path):
    write_proc(tmp_path, 300, cgroup=f"0::/system.slice/docker-{ID_A}.scope")
    write_proc(tmp_path, 400, cgroup="0::/user.slice")
    a, b = c(), c(label="other", name="other", id=ID_B, pid=200)
    assert cs.containers_on_gpu([a, b], [300, 400], proc_root=tmp_path) == [a]
    assert cs.containers_on_gpu([a, b], [400, 999], proc_root=tmp_path) == []


def test_resolve_by_label_then_name_then_id():
    a = c()
    b = c(label="x", name="infer-2", id=ID_B, pid=200)
    assert cs.resolve([a, b], "infer") is a
    assert cs.resolve([a, b], "infer-2") is b
    assert cs.resolve([a, b], ID_B[:12]) is b
    with pytest.raises(cs.ContainerError):
        cs.resolve([a, b], "nope")
    dup = c(label="infer", name="infer-3", id=ID_B, pid=200)
    with pytest.raises(cs.ContainerError) as e:
        cs.resolve([a, dup], "infer")
    assert "infer-3" in str(e.value) and "infer" in str(e.value)


SESSIONS_HEADER = "              ID         TIME                                      STATE LAUNCH NAME\n"


def sessions_out(state=None, session="gso-infer"):
    if state is None:
        return SESSIONS_HEADER
    return (
        SESSIONS_HEADER + f"            1034        00:05{state:>43} {1:>6} {session}\n"
    )


def test_session_state_parses_list():
    f = FakeDocker()
    f.on(
        ["docker", "exec", ID_A, NSYS, "sessions", "list"],
        done([], sessions_out("Launched")),
    )
    assert cs.session_state(c(), run=f) == "Launched"
    g = FakeDocker()
    g.on(["docker", "exec"], done([], sessions_out(None)))
    assert cs.session_state(c(), run=g) is None


def record_fake(state=None, **over):
    f = FakeDocker()
    f.on(["docker", "exec", ID_A, NSYS, "sessions"], done([], sessions_out(state)))
    for prefix, result in over.items():
        f.answers.insert(0, (prefix.split(), result))
    return f


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def make_cancel_for_wait(clock):
    """cancel.wait가 시계를 앞으로 돌린다."""

    class Ev(threading.Event):
        def wait(self, timeout=None):
            clock.t += timeout
            return super().wait(0)

    return Ev()


def test_record_runs_start_wait_stop_copy_rm_in_order(tmp_path):
    f = record_fake("Launched")
    clock = Clock()
    ev = make_cancel_for_wait(clock)
    out = cs.record(c(), 5, tmp_path, ev, run=f, clock_ns=lambda: 42, monotonic=clock)
    assert out == tmp_path / "capture.nsys-rep"
    assert clock.t >= 5
    assert f.calls == [
        ["docker", "exec", ID_A, NSYS, "sessions", "list"],
        [
            "docker",
            "exec",
            ID_A,
            NSYS,
            "start",
            "--session=gso-infer",
            "--sample=none",
            "--cpuctxsw=none",
            "-o",
            "/tmp/gso-cap-42",
            "--force-overwrite=true",
        ],
        ["docker", "exec", ID_A, NSYS, "stop", "--session=gso-infer"],
        [
            "docker",
            "cp",
            f"{ID_A}:/tmp/gso-cap-42.nsys-rep",
            str(tmp_path / "capture.nsys-rep"),
        ],
        ["docker", "exec", ID_A, "rm", "-f", "/tmp/gso-cap-42.nsys-rep"],
    ]


def test_record_refuses_busy_session(tmp_path):
    f = record_fake("Started")
    with pytest.raises(cs.ContainerError, match="gso capture --container infer --stop"):
        cs.record(c(), 5, tmp_path, threading.Event(), run=f)
    assert not any("start" in a for a in f.calls)


def test_record_cancel_stops_and_removes(tmp_path):
    f = record_fake("Launched")
    ev = threading.Event()
    ev.set()
    with pytest.raises(CaptureCancelled):
        cs.record(c(), 5, tmp_path, ev, run=f, clock_ns=lambda: 1)
    verbs = [a[4] if a[1] == "exec" and len(a) > 4 else a[1] for a in f.calls]
    assert "stop" in verbs
    assert f.calls[-1][-3:] == ["rm", "-f", "/tmp/gso-cap-1.nsys-rep"]
    assert not any(a[1] == "cp" for a in f.calls)


def test_record_stop_failure_reports_may_still_be_recording(tmp_path):
    clock = Clock()
    f = record_fake(
        "Launched",
        **{f"docker exec {ID_A} {NSYS} stop": done([], "", "boom", 1)},
    )
    with pytest.raises(
        cs.ContainerError, match="nsys session may still be recording in infer"
    ):
        cs.record(
            c(),
            5,
            tmp_path,
            make_cancel_for_wait(clock),
            run=f,
            clock_ns=lambda: 1,
            monotonic=clock,
        )
    assert f.calls[-1][-3:] == ["rm", "-f", "/tmp/gso-cap-1.nsys-rep"]


def test_record_copy_failure_cleans_up(tmp_path):
    clock = Clock()
    f = record_fake(
        "Launched",
        **{"docker cp": done([], "", "Error: No such container", 1)},
    )
    with pytest.raises(cs.ContainerError, match="No such container"):
        cs.record(
            c(),
            5,
            tmp_path,
            make_cancel_for_wait(clock),
            run=f,
            clock_ns=lambda: 1,
            monotonic=clock,
        )
    assert f.calls[-1][1:3] == ["exec", ID_A] and f.calls[-1][-3] == "rm"
    assert list(tmp_path.iterdir()) == []


def test_record_start_failure_does_not_stop(tmp_path):
    f = record_fake(
        "Launched",
        **{f"docker exec {ID_A} {NSYS} start": done([], "", "cannot start", 1)},
    )
    with pytest.raises(cs.ContainerError, match="cannot start"):
        cs.record(c(), 5, tmp_path, threading.Event(), run=f, clock_ns=lambda: 1)
    assert not any("stop" in a or "rm" in a for a in f.calls)


def test_record_interrupt_during_wait_still_stops_and_removes(tmp_path):
    f = record_fake("Launched")

    class Boom(threading.Event):
        def wait(self, timeout=None):
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        cs.record(c(), 5, tmp_path, Boom(), run=f, clock_ns=lambda: 1)
    assert ["docker", "exec", ID_A, NSYS, "stop", "--session=gso-infer"] in f.calls
    assert f.calls[-1] == [
        "docker",
        "exec",
        ID_A,
        "rm",
        "-f",
        "/tmp/gso-cap-1.nsys-rep",
    ]
    assert not any(a[1] == "cp" for a in f.calls)


# ---- capture_container ----


FIX = Path(__file__).parent / "fixtures"
FAKE_UUID_2 = "GPU-00000000-0000-0000-0000-000000000002"
FAKE_UUID_1 = "GPU-00000000-0000-0000-0000-000000000001"


def _caps(nsys="/x/nsys"):
    gpus = [
        capability.GpuInfo(1, FAKE_UUID_1, "T", "535", False),
        capability.GpuInfo(2, FAKE_UUID_2, "T", "535", False),
    ]
    return capability.Capabilities(
        gpus=gpus,
        dcgm=capability.DcgmStatus(False, "down", {}),
        nsys_path=nsys,
        is_root=False,
        mps_active=False,
    )


def _container():
    return cs.WrappedContainer(id=ID_A, name="infer", label="infer", pid=4242)


def _fake_export(uuid_by_id, calls):
    """Export stand-in: writes the launched fixture with uuids set per file GPU id."""

    def run(argv, **kw):
        calls.append((list(argv), kw))
        sq = Path(argv[argv.index("-o") + 1])
        shutil.copy(FIX / "nsys_launched_min.sqlite", sq)
        conn = sqlite3.connect(sq)
        for gid, u in uuid_by_id.items():
            conn.execute("UPDATE TARGET_INFO_GPU SET uuid = ? WHERE id = ?", (u, gid))
        conn.commit()
        conn.close()
        return subprocess.CompletedProcess(argv, 0, "", "")

    return run


@pytest.fixture
def fake_record(monkeypatch):
    def rec(c, duration_s, host_dir, cancel, run=None, **kw):
        p = Path(host_dir) / "capture.nsys-rep"
        p.write_bytes(b"rep")
        return p

    monkeypatch.setattr(cs, "record", rec)


def test_capture_container_maps_file_gpu_to_host_index(tmp_path, fake_record):
    calls = []
    run = _fake_export(
        {1: FAKE_UUID_2.upper()}, calls
    )  # fixture kernels sit on file id 1
    summary, _ = cs.capture_container(
        _container(), 5, tmp_path, _caps(), 2, threading.Event(), run=run
    )
    assert summary["gpu"] == 2
    assert summary["mode"] == "container"
    assert summary["container"] == "infer"
    assert "nsys session in container infer (host GPU 2)" in summary["notes"]
    assert "GPU matched by assumption (no UUID match)" not in summary["notes"]
    assert calls[0][0][:3] == ["/x/nsys", "export", "--type=sqlite"]
    assert calls[0][1]["timeout"] == nsys_capture.EXPORT_TIMEOUT_S
    assert list(tmp_path.iterdir()) == []


def test_capture_container_single_gpu_fallback_note(tmp_path, fake_record):
    run = _fake_export({}, [])
    summary, _ = cs.capture_container(
        _container(), 5, tmp_path, _caps(), 2, threading.Event(), run=run
    )
    assert summary["gpu"] == 2
    assert "GPU matched by assumption (no UUID match)" in summary["notes"]
    assert list(tmp_path.iterdir()) == []


def test_capture_container_gpu_none_uses_file_uuid(tmp_path, fake_record):
    run = _fake_export({1: FAKE_UUID_1}, [])
    summary, _ = cs.capture_container(
        _container(), 5, tmp_path, _caps(), None, threading.Event(), run=run
    )
    assert summary["gpu"] == 1


def test_capture_container_gpu_none_without_match_raises(tmp_path, fake_record):
    run = _fake_export({}, [])
    with pytest.raises(ValueError):
        cs.capture_container(
            _container(), 5, tmp_path, _caps(), None, threading.Event(), run=run
        )
    assert list(tmp_path.iterdir()) == []


def test_capture_container_matches_uuid_on_non_kernel_file_id(tmp_path, fake_record):
    # host GPU 2 is in the file as id 0 (no kernels there); kernels are on id 1
    run = _fake_export({0: FAKE_UUID_2, 1: FAKE_UUID_1}, [])
    summary, _ = cs.capture_container(
        _container(), 5, tmp_path, _caps(), 2, threading.Event(), run=run
    )
    assert summary["gpu"] == 2
    assert "GPU matched by assumption (no UUID match)" not in summary["notes"]


def test_capture_container_no_nsys_raises_unavailable(tmp_path):
    with pytest.raises(nsys_capture.CaptureUnavailable):
        cs.capture_container(
            _container(), 5, tmp_path, _caps(nsys=None), 2, threading.Event()
        )


def test_capture_container_export_failure_is_container_error(tmp_path, fake_record):
    def run(argv, **kw):
        return subprocess.CompletedProcess(argv, 1, "", "boom")

    with pytest.raises(cs.ContainerError):
        cs.capture_container(
            _container(), 5, tmp_path, _caps(), 2, threading.Event(), run=run
        )
    assert list(tmp_path.iterdir()) == []


def test_capture_container_keep_files(tmp_path, fake_record):
    run = _fake_export({1: FAKE_UUID_2}, [])
    cs.capture_container(
        _container(),
        5,
        tmp_path,
        _caps(),
        2,
        threading.Event(),
        run=run,
        keep_files=True,
    )
    assert {p.name for p in tmp_path.iterdir()} == {
        "capture.nsys-rep",
        "capture.sqlite",
    }


# ---- final review fixes: interrupted/timed-out start and stop ----

START = f"docker exec {ID_A} {NSYS} start"
STOP = f"docker exec {ID_A} {NSYS} stop"
STOP_ARGV = ["docker", "exec", ID_A, NSYS, "stop", "--session=gso-infer"]
RM_ARGV = ["docker", "exec", ID_A, "rm", "-f", "/tmp/gso-cap-1.nsys-rep"]


def test_still_recording_constant_and_text():
    assert cs.STILL_RECORDING == "nsys session may still be recording in"
    assert cs.still_recording("infer") == "nsys session may still be recording in infer"


def test_record_interrupt_during_start_stops_and_removes(tmp_path):
    f = record_fake("Launched", **{START: KeyboardInterrupt()})
    with pytest.raises(KeyboardInterrupt):
        cs.record(c(), 5, tmp_path, threading.Event(), run=f, clock_ns=lambda: 1)
    assert STOP_ARGV in f.calls
    assert f.calls[-1] == RM_ARGV


def test_record_interrupt_during_start_with_failed_stop_says_still_recording(
    tmp_path,
):
    f = record_fake(
        "Launched",
        **{START: KeyboardInterrupt(), STOP: done([], "", "boom", 1)},
    )
    with pytest.raises(cs.StillRecording, match="may still be recording in infer") as e:
        cs.record(c(), 5, tmp_path, threading.Event(), run=f, clock_ns=lambda: 1)
    assert e.value.interrupted is True
    assert isinstance(e.value.__cause__, KeyboardInterrupt)
    assert f.calls[-1] == RM_ARGV


def test_record_interrupt_during_stop_says_still_recording(tmp_path):
    clock = Clock()
    f = record_fake("Launched", **{STOP: KeyboardInterrupt()})
    with pytest.raises(cs.StillRecording, match="may still be recording in infer") as e:
        cs.record(
            c(),
            5,
            tmp_path,
            make_cancel_for_wait(clock),
            run=f,
            clock_ns=lambda: 1,
            monotonic=clock,
        )
    assert e.value.interrupted is True
    assert isinstance(e.value.__cause__, KeyboardInterrupt)
    assert not any(a[1] == "cp" for a in f.calls)
    assert f.calls[-1] == RM_ARGV


def test_record_interrupt_during_wait_with_failed_stop_says_still_recording(
    tmp_path,
):
    f = record_fake("Launched", **{STOP: done([], "", "boom", 1)})

    class Boom(threading.Event):
        def wait(self, timeout=None):
            raise KeyboardInterrupt

    with pytest.raises(cs.StillRecording, match="may still be recording in infer") as e:
        cs.record(c(), 5, tmp_path, Boom(), run=f, clock_ns=lambda: 1)
    assert e.value.interrupted is True
    assert isinstance(e.value.__cause__, KeyboardInterrupt)
    assert f.calls[-1] == RM_ARGV


def test_record_cancel_with_failed_stop_says_still_recording(tmp_path):
    f = record_fake("Launched", **{STOP: done([], "", "boom", 1)})
    ev = threading.Event()
    ev.set()
    with pytest.raises(cs.StillRecording, match="may still be recording in infer") as e:
        cs.record(c(), 5, tmp_path, ev, run=f, clock_ns=lambda: 1)
    assert e.value.interrupted is True
    assert f.calls[-1] == RM_ARGV


def test_record_stop_failure_after_full_wait_is_not_interrupted(tmp_path):
    clock = Clock()
    f = record_fake("Launched", **{STOP: done([], "", "boom", 1)})
    with pytest.raises(cs.StillRecording) as e:
        cs.record(
            c(),
            5,
            tmp_path,
            make_cancel_for_wait(clock),
            run=f,
            clock_ns=lambda: 1,
            monotonic=clock,
        )
    assert e.value.interrupted is False


def test_record_start_timeout_stops_and_says_so(tmp_path):
    f = record_fake(
        "Launched", **{START: subprocess.TimeoutExpired(["nsys", "start"], 30)}
    )
    with pytest.raises(cs.ContainerError) as e:
        cs.record(c(), 5, tmp_path, threading.Event(), run=f, clock_ns=lambda: 1)
    msg = str(e.value)
    assert "nsys start timed out after 30s" in msg and "stopped" in msg
    assert cs.STILL_RECORDING not in msg
    assert STOP_ARGV in f.calls
    assert f.calls[-1] == RM_ARGV


def test_record_start_timeout_with_failed_stop_says_still_recording(tmp_path):
    f = record_fake(
        "Launched",
        **{
            START: subprocess.TimeoutExpired(["nsys", "start"], 30),
            STOP: done([], "", "boom", 1),
        },
    )
    with pytest.raises(cs.StillRecording, match="may still be recording in infer") as e:
        cs.record(c(), 5, tmp_path, threading.Event(), run=f, clock_ns=lambda: 1)
    assert "timed out" in str(e.value)
    assert e.value.interrupted is False
    assert f.calls[-1] == RM_ARGV


@pytest.mark.parametrize("state", [None, "Stopped"])
def test_record_refuses_missing_or_not_launched_session(tmp_path, state):
    f = record_fake(state)
    with pytest.raises(cs.ContainerError):
        cs.record(c(), 5, tmp_path, threading.Event(), run=f)
    assert not any("start" in a for a in f.calls)


def test_resolve_ambiguous_id_prefix_says_ambiguous():
    a = c(label="x", name="one", id="ab" + "0" * 62)
    b = c(label="y", name="two", id="ab" + "1" * 62)
    with pytest.raises(cs.ContainerError, match="several containers") as e:
        cs.resolve([a, b], "ab")
    assert "one" in str(e.value) and "two" in str(e.value)
