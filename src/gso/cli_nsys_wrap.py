"""``gso nsys-wrap``: print how to start a docker container under ``nsys launch``.

It only prints; it never runs docker or nsys. ``gso live`` (F4) later records the
container's CUDA kernels through the session named here.
"""

from __future__ import annotations

import os
import sys
from collections.abc import Callable
from pathlib import Path

from gso.capability import find_nsys
from gso.cli_capture import EXIT_UNAVAILABLE, EXIT_USAGE
from gso.trace.container_session import (
    FLUSH_INTERVAL_MS,
    LABEL,
    NSYS_MOUNT,
    SESSION_PREFIX,
)
from gso.trace.nsys_capture import _validate_name


def add_parser(sub) -> None:
    p = sub.add_parser(
        "nsys-wrap",
        help="print how to start a docker container under nsys launch (for gso live F4)",
        description=(
            "Print the docker run flags, command prefix and compose lines that start a "
            "container under `nsys launch`, so `gso live` can record its CUDA kernels. "
            "Prints only; runs nothing."
        ),
    )
    p.add_argument(
        "--name",
        required=True,
        help="session name: a plain label (letters, digits, - _ .) for the container",
    )


def render(
    nsys_path: str, name: str, uid: int | None = None, gid: int | None = None
) -> str:
    uid = os.getuid() if uid is None else uid
    gid = os.getgid() if gid is None else gid
    root = Path(nsys_path).resolve().parent.parent
    session = f"{SESSION_PREFIX}{name}"
    nsys = f"{NSYS_MOUNT}/bin/nsys"
    flush = f"--cuda-flush-interval={FLUSH_INTERVAL_MS}"
    return (
        "# add to `docker run`:\n"
        f"  -u $(id -u):$(id -g) -v {root}:{NSYS_MOUNT}:ro --label {LABEL}={name}\n"
        "# put in front of the container command:\n"
        f"  {nsys} launch --session-new={session} --trace=cuda {flush} --\n"
        "# docker compose:\n"
        f'  user: "{uid}:{gid}"\n'
        f'  volumes: ["{root}:{NSYS_MOUNT}:ro"]\n'
        f'  labels: {{{LABEL}: "{name}"}}\n'
        f'  entrypoint: ["{nsys}", "launch", "--session-new={session}", '
        f'"--trace=cuda", "{flush}", "--"]\n'
        "# note: nsys from the host needs a container glibc at least as new as the host's\n"
        "#       (checked on Ubuntu 24.04 images). Then press F4 in `gso live`.\n"
    )


def run(args, find: Callable[[], str | None] = find_nsys) -> int:
    try:
        _validate_name(args.name)
    except ValueError as exc:
        print(f"gso nsys-wrap: {exc}", file=sys.stderr)
        return EXIT_USAGE
    nsys = find()
    if not nsys:
        print(
            "gso nsys-wrap: nsys not found (set NSYS or put it on PATH)",
            file=sys.stderr,
        )
        return EXIT_UNAVAILABLE
    root = Path(nsys).resolve().parent.parent
    if not (root / "bin" / "nsys").is_file():
        print(
            f"gso nsys-wrap: {nsys} is not inside an install root with bin/nsys "
            f"(looked for {root / 'bin' / 'nsys'})",
            file=sys.stderr,
        )
        return EXIT_UNAVAILABLE
    print(render(nsys, args.name), end="")
    return 0
