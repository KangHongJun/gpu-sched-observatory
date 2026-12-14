from types import SimpleNamespace

from gso import cli, cli_cupti
from gso.counters import ROOT_COPY


def _never(*a, **kw):
    raise AssertionError("must not run anything")


def _ok():
    return SimpleNamespace(returncode=0, stdout="", stderr="")


def _cuda_tree(root, *, header=True, lib=True, stubs=True):
    t = root / "targets" / "aarch64-linux"
    inc, libdir = t / "include", t / "lib"
    inc.mkdir(parents=True)
    libdir.mkdir(parents=True)
    if header:
        (inc / "cupti_pmsampling.h").write_text("")
    if lib:
        (libdir / "libcupti.so.12").write_text("")
    if stubs:
        (root / "lib64" / "stubs").mkdir(parents=True)
    return str(inc), str(libdir)


def test_source_is_packaged():
    assert cli_cupti.source_path().name == "pmsample.cpp"
    assert cli_cupti.source_path().is_file()


def test_build_argv():
    argv = cli_cupti.build_argv(
        "s.cpp", "/o/gso-pmsample", "/cuda", "/cuda/inc", "/cuda/lib", True
    )
    assert argv[:4] == ["g++", "-O2", "-std=c++17", "s.cpp"]
    assert argv[4:6] == ["-o", "/o/gso-pmsample"]
    assert "-I/cuda/include" in argv and "-I/cuda/inc" in argv
    assert "-L/cuda/lib" in argv
    assert "-L/cuda/lib64/stubs" in argv and "-Wl,-rpath,/cuda/lib" in argv
    assert argv[-2:] == ["-lcupti", "-lcuda"]


def test_build_argv_without_stubs():
    argv = cli_cupti.build_argv("s.cpp", "o", "/cuda", "/i", "/l", False)
    assert not any("stubs" in a for a in argv)


def test_find_cupti_targets_layout(tmp_path):
    inc, lib = _cuda_tree(tmp_path)
    assert cli_cupti.find_cupti(str(tmp_path)) == (inc, lib)


def test_find_cupti_extras_layout(tmp_path):
    inc = tmp_path / "extras" / "CUPTI" / "include"
    lib = tmp_path / "extras" / "CUPTI" / "lib64"
    inc.mkdir(parents=True)
    lib.mkdir(parents=True)
    (inc / "cupti_pmsampling.h").write_text("")
    (lib / "libcupti.so").write_text("")
    assert cli_cupti.find_cupti(str(tmp_path)) == (str(inc), str(lib))


def test_find_cupti_missing(tmp_path):
    _cuda_tree(tmp_path, header=False)
    assert cli_cupti.find_cupti(str(tmp_path)) is None


def test_build_without_header_fails(tmp_path, capsys):
    rc = cli_cupti.main_build(
        cuda_home=str(tmp_path), out=str(tmp_path / "o"), run=_never
    )
    err = capsys.readouterr().err
    assert rc == 1 and "PM sampling needs CUDA 12.6 or newer" in err
    assert f"cupti_pmsampling.h not found under {tmp_path}" in err


def test_build_without_libcupti_fails(tmp_path, capsys):
    _cuda_tree(tmp_path, lib=False)
    rc = cli_cupti.main_build(
        cuda_home=str(tmp_path), out=str(tmp_path / "o"), run=_never
    )
    assert rc == 1 and "libcupti.so" in capsys.readouterr().err


def test_build_without_gxx_fails(tmp_path, capsys):
    _cuda_tree(tmp_path)
    rc = cli_cupti.main_build(
        cuda_home=str(tmp_path),
        out=str(tmp_path / "o"),
        run=_never,
        which=lambda name: None,
    )
    assert rc == 1 and "g++" in capsys.readouterr().err


def test_build_prints_root_copy_hint_and_never_sudo(tmp_path, capsys):
    _cuda_tree(tmp_path)
    out_path = tmp_path / "bin" / "sub" / "gso-pmsample"
    calls = []
    rc = cli_cupti.main_build(
        cuda_home=str(tmp_path),
        out=str(out_path),
        run=lambda argv, **kw: calls.append(argv) or _ok(),
        which=lambda name: "/usr/bin/" + name,
        stat=lambda p: SimpleNamespace(st_uid=0, st_mode=0o40755),
    )
    out = capsys.readouterr().out
    assert rc == 0 and all(a[0] != "sudo" for a in calls)
    assert len(calls) == 1 and calls[0][0] == "g++"
    assert str(cli_cupti.source_path()) in calls[0]
    assert "-L" + str(tmp_path / "lib64" / "stubs") in calls[0]
    assert out_path.parent.is_dir()
    assert str(out_path) in out
    assert f"sudo install -o root -g root -m 755 {out_path} {ROOT_COPY}" in out
    assert (
        f'echo "$USER ALL=(root) NOPASSWD: {ROOT_COPY}" '
        "| sudo tee /etc/sudoers.d/gso-pmsample"
    ) in out


def test_build_compiler_failure(tmp_path, capsys):
    _cuda_tree(tmp_path)
    rc = cli_cupti.main_build(
        cuda_home=str(tmp_path),
        out=str(tmp_path / "o" / "p"),
        run=lambda argv, **kw: SimpleNamespace(returncode=1),
        which=lambda name: "/usr/bin/" + name,
    )
    captured = capsys.readouterr()
    assert rc == 1 and "g++ failed" in captured.err
    assert "sudo install" not in captured.out


def test_parser_defaults(monkeypatch, tmp_path):
    monkeypatch.setenv("CUDA_HOME", "/opt/cuda-x")
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
    seen = {}

    def fake(cuda_home, out, **kw):
        seen.update(cuda_home=cuda_home, out=out)
        return 0

    monkeypatch.setattr(cli_cupti, "main_build", fake)
    assert cli.main(["cupti", "build"]) == 0
    assert seen == {
        "cuda_home": "/opt/cuda-x",
        "out": str(tmp_path / "gso" / "bin" / "gso-pmsample"),
    }


def test_parser_default_cuda_home(monkeypatch):
    monkeypatch.delenv("CUDA_HOME", raising=False)
    seen = {}
    monkeypatch.setattr(
        cli_cupti, "main_build", lambda cuda_home, out, **kw: seen.update(c=cuda_home)
    )
    cli.main(["cupti", "build", "--out", "/x/p"])
    assert seen == {"c": "/usr/local/cuda"}


def _stat(uid=0, mode=0o40755):
    return lambda p: SimpleNamespace(st_uid=uid, st_mode=mode)


def _build(tmp_path, stat):
    _cuda_tree(tmp_path)
    return cli_cupti.main_build(
        cuda_home=str(tmp_path),
        out=str(tmp_path / "bin" / "gso-pmsample"),
        run=lambda argv, **kw: _ok(),
        which=lambda name: "/usr/bin/" + name,
        stat=stat,
    )


def test_build_hint_has_visudo_and_rebuild_note(tmp_path, capsys):
    assert _build(tmp_path, _stat()) == 0
    out = capsys.readouterr().out
    assert "sudo visudo -cf /etc/sudoers.d/gso-pmsample" in out
    assert "re-run the install line" in out


def test_build_warns_when_lib_dir_not_root_owned(tmp_path, capsys):
    assert _build(tmp_path, _stat(uid=1000)) == 0
    out = capsys.readouterr().out
    assert "NOPASSWD: " not in out and "sudo install" not in out
    assert "user-writable" in out and "sudo -v" in out


def test_build_warns_when_a_parent_is_group_writable(tmp_path, capsys):
    def stat(p):
        return SimpleNamespace(st_uid=0, st_mode=0o40775 if p == "/" else 0o40755)

    assert _build(tmp_path, stat) == 0
    assert "user-writable" in capsys.readouterr().out


def test_lib_dir_trusted_stat_error_is_untrusted():
    def boom(p):
        raise OSError

    assert cli_cupti.lib_dir_trusted("/a/b", boom) is False
    assert cli_cupti.lib_dir_trusted("/a/b", _stat()) is True
