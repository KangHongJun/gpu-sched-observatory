"""``gso dcgm start|stop|status``: the DCGM host engine container gso uses.

The container is named ``gso-dcgm``; while it runs, the other commands find it on their own
(see ``capability.resolve_dcgmi_cmd``). Needs docker with the NVIDIA runtime, never sudo.
"""

from __future__ import annotations

import subprocess
import sys
import time
from collections.abc import Callable

from gso.capability import DCGM_CONTAINER

IMAGE = "nvcr.io/nvidia/cloud-native/dcgm:4.8.0-ubuntu24.04"
READY_TIMEOUT_S = 30
DOCKER_TIMEOUT_S = 120


def add_parser(sub) -> None:
    p = sub.add_parser(
        "dcgm",
        help=f"start, stop or show the DCGM container ({DCGM_CONTAINER})",
        description=(
            f"Manage the DCGM host engine container {DCGM_CONTAINER}. While it runs, "
            "live, doctor and bench use it without --dcgmi-cmd."
        ),
    )
    p.add_argument("action", choices=("start", "stop", "status"))
    p.add_argument(
        "--gpus",
        default=None,
        help='GPUs the container may see, as for docker --gpus: "all" or host indexes '
        'like "2" or "0,2". Required when the container has to be created.',
    )
    p.add_argument("--image", default=IMAGE, help=f"DCGM image (default {IMAGE})")


def _state(name: str, run: Callable) -> str | None:
    """'running', 'stopped', or None if the container does not exist."""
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


def _wait_ready(name: str, run: Callable, sleep: Callable, clock: Callable) -> bool:
    deadline = clock() + READY_TIMEOUT_S
    while True:
        r = run(
            ["docker", "exec", name, "dcgmi", "discovery", "-l"],
            capture_output=True,
            text=True,
            timeout=DOCKER_TIMEOUT_S,
            check=False,
        )
        if r.returncode == 0:
            return True
        if clock() >= deadline:
            return False
        sleep(1)


def _docker(cmd: list[str], run: Callable, err) -> bool:
    r = run(cmd, capture_output=True, text=True, timeout=DOCKER_TIMEOUT_S, check=False)
    if r.returncode != 0:
        msg = (r.stderr or r.stdout).strip()
        print(f"gso: {' '.join(cmd[:2])} failed: {msg}", file=err)
        return False
    return True


def _gpus_value(spec: str) -> str:
    return spec if spec == "all" else f'"device={spec}"'


def run(
    args,
    *,
    run: Callable = subprocess.run,
    sleep: Callable = time.sleep,
    clock: Callable = time.monotonic,
    out=None,
    err=None,
) -> int:
    out = out or sys.stdout
    err = err or sys.stderr
    name = DCGM_CONTAINER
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
        print(f"{name}: already running", file=out)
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
            args.image,
        ]  # fmt: skip
        if not _docker(cmd, run, err):
            return 1
    if not _wait_ready(name, run, sleep, clock):
        print(
            f"gso: {name} started but the DCGM host engine did not answer within "
            f"{READY_TIMEOUT_S}s; see `docker logs {name}`",
            file=err,
        )
        return 1
    print(f"{name}: running; gso live/doctor/bench will use it", file=out)
    return 0
