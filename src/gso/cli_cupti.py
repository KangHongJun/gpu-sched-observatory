"""``gso cupti build|start|stop|status``: the gso-pmsample CUPTI counter helper.

``build`` compiles ``gso/native/pmsample.cpp`` with g++ against the local CUDA toolkit
(CUPTI PM sampling needs CUDA 12.6 or newer). It never runs sudo: it prints how to install
the root-owned copy that sudoers may allow.
"""

from __future__ import annotations

import glob
import importlib.resources
import os
import shlex
import shutil
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

from gso.cli_dcgm import DOCKER_TIMEOUT_S, _docker, _gpus_value
from gso.counters import CONTAINER, ROOT_COPY, built_path

HEADER = "cupti_pmsampling.h"
DEFAULT_CUDA_HOME = "/usr/local/cuda"
IMAGE = "nvcr.io/nvidia/cuda:12.8.1-devel-ubuntu24.04"
CONTAINER_SRC = "/opt/gso/pmsample.cpp"
CONTAINER_BIN = "/usr/local/bin/gso-pmsample"

# Relative to CUDA_HOME, in order: toolkit, extras/CUPTI, cross targets, pip wheel layout.
_INCLUDE_DIRS = ("include", "extras/CUPTI/include", "targets/*/include")
_LIB_DIRS = (
    "lib64",
    "lib",
    "extras/CUPTI/lib64",
    "extras/CUPTI/lib",
    "targets/*/lib",
    "targets/*/lib64",
)


def add_parser(sub) -> None:
    p = sub.add_parser(
        "cupti",
        help="build the gso-pmsample CUPTI counter helper",
        description=(
            "Build gso-pmsample, the small helper that reads GPU-wide activity counters "
            "with CUPTI PM sampling (CUDA 12.6 or newer). start/stop/status manage the "
            "server container (untested on hardware); not for Jetson."
        ),
    )
    p.add_argument("action", choices=("build", "start", "stop", "status"))
    p.add_argument(
        "--cuda-home",
        default=None,
        help=f"CUDA toolkit root (default $CUDA_HOME, else {DEFAULT_CUDA_HOME})",
    )
    p.add_argument(
        "--out",
        default=None,
        help="where to write the helper (default $XDG_DATA_HOME/gso/bin/gso-pmsample, "
        "i.e. ~/.local/share/gso/bin/gso-pmsample)",
    )
    p.add_argument(
        "--gpus",
        default=None,
        help='start: GPUs the container may see, as for docker --gpus: "all" or host '
        'indexes like "2" or "0,2". Required when the container has to be created.',
    )
    p.add_argument(
        "--image", default=IMAGE, help=f"start: CUDA image (default {IMAGE})"
    )


def source_path() -> Path:
    return Path(str(importlib.resources.files("gso") / "native" / "pmsample.cpp"))


def _first_dir(
    cuda_home: str, patterns: tuple[str, ...], wanted: str, find: Callable
) -> str | None:
    for pat in patterns:
        for d in sorted(find(os.path.join(cuda_home, pat))):
            if find(os.path.join(d, wanted)):
                return d
    return None


def _find_include(cuda_home: str, find: Callable = glob.glob) -> str | None:
    return _first_dir(cuda_home, _INCLUDE_DIRS, HEADER, find)


def _find_lib(cuda_home: str, find: Callable = glob.glob) -> str | None:
    return _first_dir(cuda_home, _LIB_DIRS, "libcupti.so*", find)


def find_cupti(cuda_home: str, find: Callable = glob.glob) -> tuple[str, str] | None:
    """``(include_dir, lib_dir)`` holding ``cupti_pmsampling.h`` / ``libcupti.so*``."""
    inc = _find_include(cuda_home, find)
    lib = _find_lib(cuda_home, find)
    if inc is None or lib is None:
        return None
    return inc, lib


def build_argv(
    src: str, out: str, cuda_home: str, inc: str, lib: str, has_stubs: bool
) -> list[str]:
    argv = ["g++", "-O2", "-std=c++17", src, "-o", out]
    argv += [f"-I{cuda_home}/include", f"-I{inc}", f"-L{lib}"]
    if has_stubs:
        argv.append(f"-L{cuda_home}/lib64/stubs")
    argv += [f"-Wl,-rpath,{lib}", "-lcupti", "-lcuda"]
    return argv


def lib_dir_trusted(lib: str, stat: Callable = os.stat) -> bool:
    """True when ``lib`` and every parent up to ``/`` is root-owned and not group/world-writable."""
    d = os.path.abspath(lib)
    while True:
        try:
            st = stat(d)
        except OSError:
            return False
        if st.st_uid != 0 or st.st_mode & 0o022:
            return False
        parent = os.path.dirname(d)
        if parent == d:
            return True
        d = parent


def root_copy_hint(out: str, lib_trusted: bool = True) -> list[str]:
    if not lib_trusted:
        return [
            (
                "warning: the CUDA lib dir is user-writable, so a NOPASSWD sudoers rule "
                "would be unsafe (a root copy would load libcupti from it);"
            ),
            "use `sudo -v` in each terminal that runs gso instead.",
        ]
    return [
        "for long or unattended runs, install a root-owned copy and allow it in sudoers:",
        f"  sudo install -o root -g root -m 755 {out} {ROOT_COPY}",
        (
            f'  echo "$USER ALL=(root) NOPASSWD: {ROOT_COPY}" '
            "| sudo tee /etc/sudoers.d/gso-pmsample"
        ),
        "  sudo visudo -cf /etc/sudoers.d/gso-pmsample",
        "after rebuilding, re-run the install line: gso prefers /usr/local/bin/gso-pmsample",
    ]


def main_build(
    cuda_home: str,
    out: str,
    run: Callable = subprocess.run,
    which: Callable = shutil.which,
    stat: Callable = os.stat,
) -> int:
    inc = _find_include(cuda_home)
    if inc is None:
        print(
            f"gso: {HEADER} not found under {cuda_home}: "
            "PM sampling needs CUDA 12.6 or newer",
            file=sys.stderr,
        )
        return 1
    lib = _find_lib(cuda_home)
    if lib is None:
        print(f"gso: libcupti.so not found under {cuda_home}", file=sys.stderr)
        return 1
    if which("g++") is None:
        print("gso: g++ not found in PATH (install g++)", file=sys.stderr)
        return 1
    out_dir = os.path.dirname(os.path.abspath(out))
    try:
        os.makedirs(out_dir, exist_ok=True)
    except OSError as e:
        print(f"gso: cannot create {out_dir}: {e}", file=sys.stderr)
        return 1
    has_stubs = os.path.isdir(os.path.join(cuda_home, "lib64", "stubs"))
    argv = build_argv(str(source_path()), out, cuda_home, inc, lib, has_stubs)
    try:
        r = run(argv, check=False)
    except FileNotFoundError:
        print("gso: g++ not found in PATH", file=sys.stderr)
        return 1
    if r.returncode != 0:
        print(f"gso: g++ failed (exit {r.returncode})", file=sys.stderr)
        return 1
    print(f"built {out}")
    for line in root_copy_hint(out, lib_dir_trusted(lib, stat)):
        print(line)
    return 0


def container_build_cmd() -> str:
    cuda = DEFAULT_CUDA_HOME
    argv = build_argv(
        CONTAINER_SRC, CONTAINER_BIN, cuda, f"{cuda}/include", f"{cuda}/lib64", True
    )
    return shlex.join(argv)


def _state(name: str, run: Callable) -> str | None:
    r = run(
        ["docker", "inspect", "-f", "{{.State.Running}}", name],
        capture_output=True,
        text=True,
        timeout=DOCKER_TIMEOUT_S,
        check=False,
    )
    if r.returncode != 0:
        return None
    return "running" if r.stdout.strip() == "true" else "stopped"


def _build_in_container(name: str, run: Callable, err) -> bool:
    cmd = ["docker", "exec", name, "sh", "-c", container_build_cmd()]
    r = run(cmd, capture_output=True, text=True, timeout=600, check=False)
    if r.returncode != 0:
        lines = (r.stderr or r.stdout or "").strip().splitlines()
        print(
            f"gso: building gso-pmsample in {name} failed: "
            f"{lines[-1] if lines else 'no output'}",
            file=err,
        )
        return False
    return True


def run_container(
    args, *, run: Callable = subprocess.run, out=None, err=None, is_tegra=None
) -> int:
    out = out or sys.stdout
    err = err or sys.stderr
    if is_tegra is None:
        from gso.tegra import is_tegra
    if is_tegra():
        print(
            "gso: gso cupti start/stop/status manage a server container and do not "
            'apply on Jetson; use "gso cupti build" instead',
            file=err,
        )
        return 1
    name = CONTAINER
    try:
        state = _state(name, run)
    except FileNotFoundError:
        print("gso: docker not found in PATH", file=err)
        return 1

    if args.action == "status":
        print(f"{name}: {state or 'not created'}", file=out)
        return 0

    if args.action == "stop":
        if state != "running":
            print(f"{name}: {state or 'not created'}, nothing to stop", file=out)
            return 0
        if not _docker(["docker", "stop", name], run, err):
            return 1
        print(f"{name}: stopped", file=out)
        return 0

    # start
    if state == "running":
        has_helper = run(
            ["docker", "exec", name, "test", "-x", CONTAINER_BIN],
            capture_output=True,
            text=True,
            timeout=DOCKER_TIMEOUT_S,
            check=False,
        )
        if has_helper.returncode == 0:
            print(f"{name}: already running", file=out)
            return 0
        if not _build_in_container(name, run, err):
            return 1
        print(
            f"{name}: running; gso live/doctor will use it with --counters cupti",
            file=out,
        )
        return 0
    if state == "stopped":
        if args.gpus:
            print(
                f"gso: note: {name} already exists, --gpus is ignored; "
                f"remove it with `docker rm {name}` to change the GPUs",
                file=err,
            )
        if not _docker(["docker", "start", name], run, err):
            return 1
    else:
        if not args.gpus:
            print(
                f'gso: {name} does not exist yet; pass --gpus ("all", or host indexes '
                'like "2" or "0,2")',
                file=err,
            )
            return 2
        cmd = [
            "docker", "run", "-d", "--name", name,
            "--gpus", _gpus_value(args.gpus),
            "--cap-add", "SYS_ADMIN",
            "-v", f"{source_path()}:{CONTAINER_SRC}:ro",
            args.image, "sleep", "infinity",
        ]  # fmt: skip
        if not _docker(cmd, run, err):
            return 1
    if not _build_in_container(name, run, err):
        return 1
    print(
        f"{name}: running; gso live/doctor will use it with --counters cupti", file=out
    )
    return 0


def run(
    args, *, run: Callable = subprocess.run, out=None, err=None, is_tegra=None
) -> int:
    if args.action == "build":
        cuda_home = args.cuda_home or os.environ.get("CUDA_HOME") or DEFAULT_CUDA_HOME
        return main_build(cuda_home=cuda_home, out=args.out or built_path())
    return run_container(args, run=run, out=out, err=err, is_tegra=is_tegra)
