import json
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

from gso import cli, cli_analyze

FIX = Path(__file__).parent / "fixtures"
GLOBAL = FIX / "nsys_ctxsw_min.sqlite"
LAUNCHED = FIX / "nsys_launched_min.sqlite"


def test_launched_sqlite_auto_gpu(capsys):
    assert cli.main(["analyze", str(LAUNCHED)]) == 0
    out = capsys.readouterr().out
    assert "GPU 1, mode launched" in out
    assert "kernel time by category" in out and "gemm" in out
    assert "attention kernels:" in out


def test_global_needs_gpu(capsys):
    assert cli.main(["analyze", str(GLOBAL)]) == 2
    assert "give --gpu" in capsys.readouterr().err
    assert cli.main(["analyze", str(GLOBAL), "--gpu", "1"]) == 0
    out = capsys.readouterr().out
    assert "mode global" in out and "masked: yes" in out
    assert "kernel time" not in out


def test_out_writes_summary(tmp_path, capsys):
    out = tmp_path / "o"
    assert cli.main(["analyze", str(LAUNCHED), "--out", str(out)]) == 0
    s = json.loads((out / "summary.json").read_text())
    assert s["source_file"] == LAUNCHED.name
    assert s["kernel_breakdown"]["kernels"] == 2000
    assert (out / "timeline.txt").read_text().startswith("GPU 1")


def test_missing_and_garbage_files(tmp_path, capsys):
    assert cli.main(["analyze", str(tmp_path / "nope.sqlite")]) == 2
    bad = tmp_path / "bad.sqlite"
    bad.write_text("not a database")
    assert cli.main(["analyze", str(bad), "--gpu", "0"]) == 5
    assert "could not read" in capsys.readouterr().err


def test_rep_without_nsys(tmp_path, monkeypatch, capsys):
    rep = tmp_path / "x.nsys-rep"
    rep.write_bytes(b"rep")
    monkeypatch.setattr(
        "gso.capability.detect", lambda: SimpleNamespace(nsys_path=None)
    )
    assert cli.main(["analyze", str(rep)]) == 4
    assert "nsys not found" in capsys.readouterr().err


def test_rep_is_exported_then_read(tmp_path, monkeypatch, capsys):
    rep = tmp_path / "app.nsys-rep"
    rep.write_bytes(b"rep")
    monkeypatch.setattr(
        "gso.capability.detect", lambda: SimpleNamespace(nsys_path="/x/nsys")
    )
    seen = {}

    def fake_run(argv, **kw):
        seen["argv"] = argv
        shutil.copy(LAUNCHED, argv[argv.index("-o") + 1])
        return subprocess.CompletedProcess(argv, 0, "", "")

    monkeypatch.setattr(cli_analyze.subprocess, "run", fake_run)
    out = tmp_path / "o"
    assert cli.main(["analyze", str(rep), "--out", str(out)]) == 0
    assert seen["argv"][:2] == ["/x/nsys", "export"]
    assert (out / "app.sqlite").is_file()  # kept next to the report with --out


def test_rep_export_failure(tmp_path, monkeypatch, capsys):
    rep = tmp_path / "app.nsys-rep"
    rep.write_bytes(b"rep")
    monkeypatch.setattr(
        "gso.capability.detect", lambda: SimpleNamespace(nsys_path="/x/nsys")
    )
    monkeypatch.setattr(
        cli_analyze.subprocess,
        "run",
        lambda argv, **kw: subprocess.CompletedProcess(argv, 1, "", "bad file\n"),
    )
    assert cli.main(["analyze", str(rep)]) == 5
    assert "export failed (exit 1): bad file" in capsys.readouterr().err


def test_help_lists_analyze(capsys):
    try:
        cli.main(["--help"])
    except SystemExit:
        pass
    assert "analyze" in capsys.readouterr().out
