import argparse

from gso import cli_nsys_wrap
from gso.cli_capture import EXIT_UNAVAILABLE, EXIT_USAGE


def _nsys(tmp_path):
    root = tmp_path / "nsys" / "2026.6.1"
    (root / "bin").mkdir(parents=True)
    exe = root / "bin" / "nsys"
    exe.write_text("")
    return root, exe


def _args(name="job"):
    return argparse.Namespace(name=name)


def test_render_mounts_install_root(tmp_path):
    root, exe = _nsys(tmp_path)
    out = cli_nsys_wrap.render(str(exe), "job", uid=1000, gid=1001)
    assert f"-v {root.resolve()}:/opt/gso-nsys:ro" in out
    assert f'volumes: ["{root.resolve()}:/opt/gso-nsys:ro"]' in out
    assert "-u $(id -u):$(id -g)" in out
    assert 'user: "1000:1001"' in out


def test_render_uses_session_and_label(tmp_path):
    _, exe = _nsys(tmp_path)
    out = cli_nsys_wrap.render(str(exe), "job", uid=1, gid=2)
    assert "--label gso.nsys=job" in out
    assert 'labels: {gso.nsys: "job"}' in out
    assert (
        "/opt/gso-nsys/bin/nsys launch --session-new=gso-job --trace=cuda "
        "--cuda-flush-interval=1000 --" in out
    )
    assert (
        '["/opt/gso-nsys/bin/nsys", "launch", "--session-new=gso-job", '
        '"--trace=cuda", "--cuda-flush-interval=1000", "--"]' in out
    )
    assert "F4 in `gso live`" in out


def test_bad_name_is_usage_error(tmp_path, capsys):
    _, exe = _nsys(tmp_path)
    assert cli_nsys_wrap.run(_args("a b"), find=lambda: str(exe)) == EXIT_USAGE
    assert capsys.readouterr().err.startswith("gso nsys-wrap: ")


def test_no_nsys_is_unavailable(capsys):
    assert cli_nsys_wrap.run(_args(), find=lambda: None) == EXIT_UNAVAILABLE
    err = capsys.readouterr().err
    assert err.startswith("gso nsys-wrap: ") and "nsys not found" in err


def test_root_without_bin_nsys_is_unavailable(tmp_path, capsys):
    odd = tmp_path / "x" / "nsys"
    odd.parent.mkdir()
    odd.write_text("")
    assert cli_nsys_wrap.run(_args(), find=lambda: str(odd)) == EXIT_UNAVAILABLE
    assert "bin/nsys" in capsys.readouterr().err


def test_run_prints(tmp_path, capsys):
    _, exe = _nsys(tmp_path)
    assert cli_nsys_wrap.run(_args(), find=lambda: str(exe)) == 0
    assert "# add to `docker run`:" in capsys.readouterr().out


def test_cli_parses_name_option(tmp_path, monkeypatch, capsys):
    from gso import cli

    root, exe = _nsys(tmp_path)
    exe.chmod(0o755)
    monkeypatch.setenv("NSYS", str(exe))
    assert cli.main(["nsys-wrap", "--name", "job"]) == 0
    assert f"-v {root.resolve()}:/opt/gso-nsys:ro" in capsys.readouterr().out


def test_default_lookup_finds_deep_install(tmp_path, monkeypatch):
    from gso import capability

    exe = tmp_path / "opt" / "nsys" / "a" / "b" / "c" / "bin" / "nsys"
    exe.parent.mkdir(parents=True)
    exe.write_text("")
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("NSYS", raising=False)
    assert capability.find_nsys(which=lambda _n: None) == str(exe)
