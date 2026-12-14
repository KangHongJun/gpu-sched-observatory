"""``gso cupti build|start|stop|status``: the gso-pmsample CUPTI counter helper.

``build`` compiles ``gso/native/pmsample.cpp`` with g++ against the local CUDA toolkit
(CUPTI PM sampling needs CUDA 12.6 or newer). It never runs sudo: it prints how to install
the root-owned copy that sudoers may allow.
"""

from __future__ import annotations

import glob
import importlib.resources
import os
import shutil
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

from gso.counters import ROOT_COPY, built_path

HEADER = "cupti_pmsampling.h"
DEFAULT_CUDA_HOME = "/usr/local/cuda"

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
            "server container (not implemented yet)."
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


def root_copy_hint(out: str) -> list[str]:
    return [
        "for long or unattended runs, install a root-owned copy and allow it in sudoers:",
        f"  sudo install -o root -g root -m 755 {out} {ROOT_COPY}",
        (
            f'  echo "$USER ALL=(root) NOPASSWD: {ROOT_COPY}" '
            "| sudo tee /etc/sudoers.d/gso-pmsample"
        ),
    ]


def main_build(
    cuda_home: str,
    out: str,
    run: Callable = subprocess.run,
    which: Callable = shutil.which,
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
    for line in root_copy_hint(out):
        print(line)
    return 0


def run(args) -> int:
    if args.action == "build":
        cuda_home = args.cuda_home or os.environ.get("CUDA_HOME") or DEFAULT_CUDA_HOME
        return main_build(cuda_home=cuda_home, out=args.out or built_path())
    print(f"gso: cupti {args.action}: not implemented yet", file=sys.stderr)
    return 2
