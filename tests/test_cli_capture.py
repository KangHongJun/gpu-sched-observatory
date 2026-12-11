import json
import shutil
from pathlib import Path

import pytest

from gso import cli, cli_capture
from gso.capability import Capabilities, DcgmStatus, GpuInfo
from gso.trace.nsys_capture import CaptureError, CaptureResult, CaptureUnavailable

FIX = Path(__file__).parent / "fixtures"


def caps(root=False):
    return Capabilities(
        gpus=[GpuInfo(1, "GPU-test-0001", "Test GPU", "535", False)],
        dcgm=DcgmStatus(False, "down", {}),
        nsys_path="/x/nsys",
        is_root=root,
        mps_active=False,
    )


class Fake:
    """Stands in for nsys_capture.capture; copies a fixture SQLite as the capture output."""

    def __init__(self, fixture="nsys_ctxsw_min.sqlite", mode="global", raises=None):
        self.fixture, self.mode, self.raises, self.calls = fixture, mode, raises, []

    def __call__(self, duration_s, out_dir, caps, **kw):
        self.calls.append((duration_s, Path(out_dir), kw))
        if self.raises:
            raise self.raises
        out = Path(out_dir)
        sq = out / f"{kw['name']}.sqlite"
        rep = out / f"{kw['name']}.nsys-rep"
        shutil.copy(FIX / self.fixture, sq)
        rep.write_bytes(b"rep")
        return CaptureResult(
            sq,
            rep,
            self.mode,
            True,
            duration_s,
            1_700_000_000_000_000_000,
            duration_s + 1.0,
            ("warn one", "warn two"),
        )


@pytest.fixture
def fake(monkeypatch):
    f = Fake()
    monkeypatch.setattr(cli_capture, "detect", lambda **kw: caps())
    monkeypatch.setattr(cli_capture, "capture", f)
    return f


def run(argv):
    return cli.main(["capture", *argv])


@pytest.mark.parametrize(
    "argv",
    [
        ["--out", "{out}"],  # missing --gpu
        ["--gpu", "1", "--duration", "4", "--out", "{out}"],
        ["--gpu", "1", "--duration", "11", "--out", "{out}"],
        ["--gpu", "1", "--duration", "6.5", "--out", "{out}"],
        ["--gpu", "1", "--out", "{out}", "--end-target"],
        ["--gpu", "1", "--out", "{file}"],
        ["--gpu", "1"],  # missing --out
        ["--gpu", "1", "--out", "{out}", "--"],  # empty target
    ],
)
def test_validation_exits_2_without_capture(argv, tmp_path, fake):
    f = tmp_path / "afile"
    f.write_text("x")
    argv = [a.format(out=tmp_path / "o", file=f) for a in argv]
    with pytest.raises(SystemExit) as e:
        run(argv)
    assert e.value.code == 2
    assert fake.calls == []


def test_unavailable_exit_4(tmp_path, fake, capsys):
    fake.raises = CaptureUnavailable("nsys not found: set NSYS")
    assert run(["--gpu", "1", "--out", str(tmp_path)]) == 4
    assert "nsys not found" in capsys.readouterr().err


def test_failed_exit_5(tmp_path, fake, capsys):
    fake.raises = CaptureError("nsys profile failed (exit code 1)")
    assert run(["--gpu", "1", "--out", str(tmp_path)]) == 5
    assert "nsys profile failed" in capsys.readouterr().err
    assert not (tmp_path / "summary.json").exists()


def test_interrupt_exit_130(tmp_path, fake):
    fake.raises = KeyboardInterrupt()
    assert run(["--gpu", "1", "--out", str(tmp_path)]) == 130


def test_success_writes_files_and_removes_rep(tmp_path, fake, capsys):
    out = tmp_path / "new" / "dir"
    assert run(["--gpu", "1", "--duration", "5", "--out", str(out)]) == 0
    assert (out / "summary.json").is_file()
    assert (out / "timeline.txt").is_file()
    assert (out / "capture.sqlite").is_file()
    assert not (out / "capture.nsys-rep").exists()
    s = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert s["gpu"] == 1 and s["mode"] == "global" and s["masked"] is True
    assert "\n  " in (out / "summary.json").read_text(encoding="utf-8")  # pretty
    dur, d, kw = fake.calls[0]
    assert dur == 5 and d == out and kw["name"] == "capture"
    assert kw.get("target") is None and kw.get("env") is None
    err = capsys.readouterr().err
    assert "warn one" in err and "summary.json" in err and "timeline.txt" in err
    assert "restore_save" in err and "hold" in err
    assert "N/A" in err  # no kernels in a global capture
    assert "real-time" not in err and "실시간" not in err


def test_keep_rep(tmp_path, fake):
    assert run(["--gpu", "1", "--out", str(tmp_path), "--keep-rep"]) == 0
    assert (tmp_path / "capture.nsys-rep").exists()


def test_default_duration_is_10(tmp_path, fake):
    run(["--gpu", "1", "--out", str(tmp_path)])
    assert fake.calls[0][0] == 10


def test_target_passthrough_and_env_defaults(tmp_path, fake, monkeypatch, capsys):
    fake.fixture, fake.mode = "nsys_launched_min.sqlite", "launched"
    monkeypatch.delenv("CUDA_DEVICE_ORDER", raising=False)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    argv = [
        "--gpu",
        "1",
        "--out",
        str(tmp_path),
        "--",
        "uv",
        "run",
        "python",
        "-m",
        "w",
        "--gpu",
        "1",
        "--duration",
        "8",
    ]
    assert run(argv) == 0
    kw = fake.calls[0][2]
    assert kw["target"] == [
        "uv",
        "run",
        "python",
        "-m",
        "w",
        "--gpu",
        "1",
        "--duration",
        "8",
    ]
    assert kw["env"]["CUDA_DEVICE_ORDER"] == "PCI_BUS_ID"
    assert kw["env"]["CUDA_VISIBLE_DEVICES"] == "1"
    assert kw["end_target"] is False
    assert "may still be running" in capsys.readouterr().err
    assert (
        json.loads((tmp_path / "summary.json").read_text())["kernel"]["count"] == 2000
    )


def test_env_cuda_visible_devices_set_and_order_forced(tmp_path, fake, monkeypatch):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setenv("CUDA_DEVICE_ORDER", "FASTEST_FIRST")
    run(["--gpu", "2", "--out", str(tmp_path), "--", "true"])
    env = fake.calls[0][2]["env"]
    assert env["CUDA_VISIBLE_DEVICES"] == "2"
    assert env["CUDA_DEVICE_ORDER"] == "PCI_BUS_ID"  # never inherited


def test_env_matching_cuda_visible_devices_is_accepted(tmp_path, fake, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2")
    assert run(["--gpu", "2", "--out", str(tmp_path), "--", "true"]) == 0
    assert fake.calls[0][2]["env"]["CUDA_VISIBLE_DEVICES"] == "2"


@pytest.mark.parametrize("inherited", ["1", "0,2", "", "GPU-abc"])
def test_conflicting_inherited_cuda_visible_devices_refused(
    tmp_path, fake, monkeypatch, capsys, inherited
):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", inherited)
    with pytest.raises(SystemExit) as e:
        run(["--gpu", "2", "--out", str(tmp_path), "--", "true"])
    assert e.value.code == 2
    err = capsys.readouterr().err
    assert "CUDA_VISIBLE_DEVICES" in err and "--gpu 2" in err
    assert fake.calls == []


def test_inherited_cuda_visible_devices_ignored_without_target(
    tmp_path, fake, monkeypatch
):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    assert run(["--gpu", "2", "--out", str(tmp_path)]) == 0


def test_end_target_passed(tmp_path, fake):
    run(["--gpu", "1", "--out", str(tmp_path), "--end-target", "--", "true"])
    assert fake.calls[0][2]["end_target"] is True


def test_na_for_nulls_and_lower_bound(tmp_path, fake, capsys, monkeypatch):
    import gso.trace.report as r

    monkeypatch.setattr(
        r, "switch_rate_is_lower_bound_by_gpu", lambda *a, **k: {1: True}
    )
    run(["--gpu", "1", "--out", str(tmp_path)])
    err = capsys.readouterr().err
    assert "≥" in err
    run(["--gpu", "0", "--out", str(tmp_path)])  # masked-only GPU: rate unknown
    err = capsys.readouterr().err
    assert "context switch rate: N/A" in err


def test_atomic_write_failure_leaves_no_partial(tmp_path, fake, monkeypatch, capsys):
    def boom(src, dst):
        raise OSError("disk full")

    monkeypatch.setattr(cli_capture.os, "replace", boom)
    assert run(["--gpu", "1", "--out", str(tmp_path)]) == 3
    assert not (tmp_path / "summary.json").exists()
    assert not list(tmp_path.glob("*.tmp")) and not list(tmp_path.glob(".*tmp*"))
    assert "disk full" in capsys.readouterr().err


def test_help_mentions_env_and_no_realtime(capsys):
    with pytest.raises(SystemExit):
        cli.main(["capture", "--help"])
    out = capsys.readouterr().out
    assert "CUDA_VISIBLE_DEVICES" in out and "on-demand" in out
    assert "real-time" not in out.lower() and "실시간" not in out


def test_global_stderr_kernels_na_notes_and_dropped(
    tmp_path, fake, capsys, monkeypatch
):
    import gso.trace.report as r

    monkeypatch.setattr(
        r, "dropped_hints", lambda p: ["Some CUPTI events might be missing."]
    )
    run(["--gpu", "1", "--out", str(tmp_path)])
    err = capsys.readouterr().err
    assert "kernels: N/A (global capture records no kernels)" in err
    assert "kernels: 0" not in err
    s = json.loads((tmp_path / "summary.json").read_text())
    for n in s["notes"]:
        assert f"note: {n}" in err
    assert "warning: dropped: Some CUPTI events might be missing." in err


def test_launched_stderr_rate_na_and_no_context_lines(tmp_path, fake, capsys):
    fake.fixture, fake.mode = "nsys_launched_min.sqlite", "launched"
    run(["--gpu", "1", "--out", str(tmp_path), "--", "true"])
    err = capsys.readouterr().err
    assert (
        "context switch rate: N/A (launched capture: only around the launched process)"
        in err
    )
    assert "context pid" not in err and "share restore_save" not in err
    assert "kernels: 2000" in err
    s = json.loads((tmp_path / "summary.json").read_text())
    assert s["ctx"]["per_context"]  # still in the file
    assert any("note: " + n in err for n in s["notes"])


def test_unmapped_kernels_print_lower_bound(tmp_path, fake, capsys, monkeypatch):
    import gso.trace.report as r

    monkeypatch.setattr(r, "_kernel_gpu_map", lambda p: {})
    fake.fixture, fake.mode = "nsys_launched_min.sqlite", "launched"
    run(["--gpu", "1", "--out", str(tmp_path), "--", "true"])
    err = capsys.readouterr().err
    assert "kernels: N/A" in err and "could not be mapped" in err


def test_out_dir_not_created_before_capture_runs(tmp_path, fake, monkeypatch):
    out = tmp_path / "late"
    seen = {}
    orig = fake.__call__

    def spy(duration_s, out_dir, caps, **kw):
        seen["existed"] = Path(out_dir).is_dir()
        return orig(duration_s, out_dir, caps, **kw)

    monkeypatch.setattr(cli_capture, "capture", spy)
    with pytest.raises(SystemExit):
        run(["--gpu", "1", "--duration", "4", "--out", str(out)])
    assert not out.exists()
    parser = cli.build_parser()
    args = parser.parse_args(["capture", "--gpu", "1", "--out", str(out)])
    cli_capture.validate(parser, args, None)
    assert not out.exists()  # validation alone creates nothing
    assert run(["--gpu", "1", "--out", str(out)]) == 0
    assert seen["existed"]


def test_format_breakdown_lines():
    from gso.cli_capture import format_breakdown_lines
    from gso.trace.report import build_summary

    fix = Path(__file__).parent / "fixtures" / "nsys_launched_min.sqlite"
    s = build_summary(fix, gpu=1, mode="launched", masked=True)
    lines = format_breakdown_lines(s["kernel_breakdown"], name_width=20)
    text = "\n".join(lines)
    assert "kernel time by category" in text and "gemm" in text
    assert "tensor core 0.0%, fp32 100.0%" in text
    assert "attention kernels: 0.0%" in text
    tops = lines[lines.index("top kernels by time:") + 1 :]
    assert tops and all(len(t.split("x  ", 1)[1]) <= 20 for t in tops)
    assert format_breakdown_lines(None) == []
    assert format_breakdown_lines({"kernel_time_ms": None}) == []


def test_format_summary_lines_container():
    from gso.cli_capture import format_summary_lines
    from gso.trace.report import build_summary

    fix = Path(__file__).parent / "fixtures" / "nsys_launched_min.sqlite"
    s = build_summary(fix, gpu=1, mode="container", masked=False)
    lines = format_summary_lines(s)
    assert "mode container" in lines[0]
    assert "context switch rate: N/A (container capture: kernels only)" in lines
    assert not any(ln.startswith("context pid") for ln in lines)
    assert any(ln.startswith("kernels:") for ln in lines)
    assert any("kernel time by category" in ln for ln in lines)


# ---- gso capture --container -------------------------------------------------

from gso.trace import container_session as cs
from gso.trace.nsys_capture import CaptureCancelled

CID = "0123456789abcdef" * 4


def wc(name="c1", label="aaaa"):
    return cs.WrappedContainer(CID, name, label, 4242)


def container_summary():
    from gso.trace.report import build_summary

    fix = FIX / "nsys_launched_min.sqlite"
    return build_summary(fix, gpu=1, mode="container", masked=False), "TIMELINE\n"


@pytest.fixture
def cfake(monkeypatch):
    calls = {"capture": [], "stop": []}
    monkeypatch.setattr(cli_capture, "detect", lambda **kw: caps())
    monkeypatch.setattr(cs, "list_wrapped", lambda *a, **k: ([wc()], []))

    def cap(c, duration_s, out_dir, caps_, gpu, cancel, run=None, keep_files=False):
        calls["capture"].append((c, duration_s, Path(out_dir), gpu, keep_files))
        if keep_files:
            (Path(out_dir) / "capture.nsys-rep").write_bytes(b"r")
            (Path(out_dir) / "capture.sqlite").write_bytes(b"s")
        return container_summary()

    monkeypatch.setattr(cs, "capture_container", cap)
    monkeypatch.setattr(cs, "stop", lambda c, run=None: calls["stop"].append(c))
    return calls


def test_container_without_gpu_and_out_is_allowed(cfake, capsys):
    assert run(["--container", "c1"]) == 0
    (c, dur, _out, gpu, keep) = cfake["capture"][0]
    assert (c.name, dur, gpu, keep) == ("c1", 5, None, False)
    assert "mode container" in capsys.readouterr().err


@pytest.mark.parametrize("argv", [["--out", "{o}"], ["--gpu", "1"]])
def test_gpu_and_out_still_required_without_container(argv, tmp_path, fake, capsys):
    with pytest.raises(SystemExit) as e:
        run([a.format(o=tmp_path) for a in argv])
    assert e.value.code == 2
    err = capsys.readouterr().err
    assert ("--gpu" if "--out" in argv else "--out") in err


@pytest.mark.parametrize("argv", [["--", "true"], ["--end-target"]])
def test_container_with_command_is_usage_error(argv, cfake):
    with pytest.raises(SystemExit) as e:
        run(["--container", "c1", *argv])
    assert e.value.code == 2 and cfake["capture"] == []


def test_stop_needs_container(fake):
    with pytest.raises(SystemExit) as e:
        run(["--gpu", "1", "--out", "x", "--stop"])
    assert e.value.code == 2


def test_container_capture_prints_summary(cfake, capsys):
    assert run(["--container", "c1", "--duration", "6"]) == 0
    assert cfake["capture"][0][1] == 6
    err = capsys.readouterr().err
    assert "context switch rate: N/A (container capture: kernels only)" in err


def test_container_capture_docker_missing_exit_unavailable(monkeypatch, capsys):
    monkeypatch.setattr(cli_capture, "detect", lambda **kw: caps())

    def boom(*a, **k):
        raise cs.DockerUnavailable("docker not found")

    monkeypatch.setattr(cs, "list_wrapped", boom)
    assert run(["--container", "c1"]) == 4
    assert "docker not found" in capsys.readouterr().err


def test_container_errors_map_to_exit_codes(cfake, monkeypatch):
    def raiser(exc):
        def f(*a, **k):
            raise exc

        return f

    for exc, code in [
        (CaptureUnavailable("no nsys"), 4),
        (cs.ContainerError("export failed"), 5),
        (ValueError("bad file"), 5),
        (CaptureCancelled("cancelled"), 130),
        (KeyboardInterrupt(), 130),
    ]:
        monkeypatch.setattr(cs, "capture_container", raiser(exc))
        assert run(["--container", "c1"]) == code


def test_container_unknown_name_is_failed(cfake, capsys):
    assert run(["--container", "nope"]) == 5
    assert cfake["capture"] == []


def test_container_gpu_not_on_machine_is_usage(cfake, capsys):
    assert run(["--container", "c1", "--gpu", "7"]) == 2
    assert "--gpu 7 is not a GPU on this machine" in capsys.readouterr().err
    assert cfake["capture"] == []


def test_container_gpu_passed_through(cfake):
    assert run(["--container", "c1", "--gpu", "1"]) == 0
    assert cfake["capture"][0][3] == 1


def test_container_out_keeps_rep_and_sqlite(cfake, tmp_path):
    out = tmp_path / "o"
    assert run(["--container", "c1", "--out", str(out)]) == 0
    assert cfake["capture"][0][4] is True and cfake["capture"][0][2] == out
    for n in ("summary.json", "timeline.txt", "capture.nsys-rep", "capture.sqlite"):
        assert (out / n).is_file()
    assert (out / "timeline.txt").read_text() == "TIMELINE\n"
    assert json.loads((out / "summary.json").read_text())["mode"] == "container"


def test_stop_prints_stopped(cfake, capsys):
    assert run(["--container", "c1", "--stop"]) == 0
    assert cfake["capture"] == [] and [c.name for c in cfake["stop"]] == ["c1"]
    assert "gso: stopped nsys session gso-aaaa in c1" in capsys.readouterr().err


# ---- Ctrl+C during gso capture --container ----

import signal


def test_container_sigint_sets_cancel_and_is_restored(cfake, monkeypatch, capsys):
    before = signal.getsignal(signal.SIGINT)
    seen = {}

    def cap(c, duration_s, out_dir, caps_, gpu, cancel, run=None, keep_files=False):
        handler = signal.getsignal(signal.SIGINT)
        seen["installed"] = handler is not before and callable(handler)
        handler(signal.SIGINT, None)  # first Ctrl+C: ask record to cancel
        seen["cancel"] = cancel.is_set()
        raise CaptureCancelled("capture cancelled")

    monkeypatch.setattr(cs, "capture_container", cap)
    assert run(["--container", "c1"]) == 130
    assert seen == {"installed": True, "cancel": True}
    assert signal.getsignal(signal.SIGINT) is before
    assert "gso: interrupted" in capsys.readouterr().err


def test_container_second_sigint_raises_keyboard_interrupt(cfake, monkeypatch):
    before = signal.getsignal(signal.SIGINT)

    def cap(c, duration_s, out_dir, caps_, gpu, cancel, run=None, keep_files=False):
        handler = signal.getsignal(signal.SIGINT)
        handler(signal.SIGINT, None)
        handler(signal.SIGINT, None)  # second Ctrl+C aborts as today

    monkeypatch.setattr(cs, "capture_container", cap)
    assert run(["--container", "c1"]) == 130
    assert signal.getsignal(signal.SIGINT) is before


def test_container_sigint_restored_after_success(cfake):
    before = signal.getsignal(signal.SIGINT)
    assert run(["--container", "c1"]) == 0
    assert signal.getsignal(signal.SIGINT) is before


@pytest.mark.parametrize("interrupted,code", [(True, 130), (False, 5)])
def test_container_still_recording_is_printed(
    cfake, monkeypatch, capsys, interrupted, code
):
    def cap(*a, **k):
        raise cs.StillRecording("c1", "nsys stop failed", interrupted=interrupted)

    monkeypatch.setattr(cs, "capture_container", cap)
    assert run(["--container", "c1"]) == code
    assert "nsys session may still be recording in c1" in capsys.readouterr().err
