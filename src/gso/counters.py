"""GPU counter kinds, the gso-pmsample stdout protocol, and helper resolution."""

from __future__ import annotations

import math
import os
import shlex
import shutil
import subprocess
from collections.abc import Sequence
from dataclasses import dataclass, field

from gso import capability

KINDS: tuple[str, ...] = (
    "gr_active",
    "sm_active",
    "sm_occupancy",
    "tensor_active",
    "dram_active",
)
CUPTI_METRIC: dict[str, str] = {k: f"cupti.{k}" for k in KINDS}
DCGM_METRIC: dict[str, str] = {
    "gr_active": "dcgm.gr_engine_active",
    "sm_active": "dcgm.sm_active",
    "sm_occupancy": "dcgm.sm_occupancy",
    "tensor_active": "dcgm.tensor_active",
    "dram_active": "dcgm.dram_active",
}
LABEL: dict[str, str] = {
    "gr_active": "GPU Active (GR)",
    "sm_active": "SM Active",
    "sm_occupancy": "SM Occupancy",
    "tensor_active": "Tensor Active",
    "dram_active": "DRAM Active",
}

SOURCE = "cupti"
CONTAINER = "gso-cupti"
CMD_ENV = "GSO_PMSAMPLE_CMD"
ROOT_COPY = "/usr/local/bin/gso-pmsample"
EXIT_NO_PERMISSION = 3
EXIT_NO_PM_SAMPLING = 4


def built_path(environ=None) -> str:
    env = os.environ if environ is None else environ
    base = env.get("XDG_DATA_HOME") or os.path.join(
        env.get("HOME") or os.path.expanduser("~"), ".local", "share"
    )
    return os.path.join(base, "gso", "bin", "gso-pmsample")


@dataclass
class Header:
    chip: str = ""
    device: str = ""
    trigger: str = ""
    fields: list[str] = field(default_factory=list)
    dropped: dict[str, str] = field(default_factory=dict)


def parse_header_line(line: str, header: Header) -> bool:
    """Update ``header`` from a protocol ``#`` line; True if it was one."""
    if not line.startswith("#"):
        return False
    body = line[1:].strip()
    if body.startswith("gso-pmsample"):
        for tok in body.split()[1:]:
            key, sep, val = tok.partition("=")
            if sep and key in ("chip", "device", "trigger"):
                setattr(header, key, val)
        return True
    if body.startswith("fields"):
        header.fields = body.split()[1:]
        return True
    if body.startswith("dropped"):
        kind, sep, reason = body[len("dropped") :].strip().partition(":")
        if sep:
            header.dropped[kind.strip()] = reason.strip()
        return True
    return False


def _value(tok: str) -> float | None:
    try:
        v = float(tok)
    except ValueError:
        return None
    return v if math.isfinite(v) else None


def parse_row(line: str, fields: Sequence[str]) -> dict[str, float | None] | None:
    parts = line.split()
    if len(parts) < 2 or parts[0] != "GPU" or not parts[1].isdigit():
        return None
    vals = parts[2:]
    return {
        k: (_value(vals[i]) if i < len(vals) else None) for i, k in enumerate(fields)
    }


def resolve_pmsample_cmd(
    arg: str | None,
    *,
    platform: str,
    environ=None,
    run=subprocess.run,
    which=shutil.which,
    stat=os.stat,
    isfile=os.path.isfile,
) -> tuple[list[str] | None, str]:
    """Return ``(argv, source)`` or ``(None, reason)``."""
    env = os.environ if environ is None else environ
    if arg:
        return shlex.split(arg), "--pmsample-cmd"
    if env.get(CMD_ENV):
        return shlex.split(env[CMD_ENV]), CMD_ENV
    if platform == "tegra":
        try:
            st = stat(ROOT_COPY) if isfile(ROOT_COPY) else None
            root_owned = (
                st is not None
                and st.st_uid == 0
                and not getattr(st, "st_mode", 0) & 0o022
            )
        except OSError:
            root_owned = False
        if root_owned:
            return ["sudo", "-n", ROOT_COPY], ROOT_COPY
        built = built_path(env)
        if isfile(built):
            return ["sudo", "-n", built], built
        return None, 'gso-pmsample not built (run "gso cupti build")'
    if capability.container_running(CONTAINER, run=run, which=which):
        return [
            "docker",
            "exec",
            "-i",
            CONTAINER,
            "gso-pmsample",
        ], f"container {CONTAINER}"
    return None, f'{CONTAINER} container not running (run "gso cupti start --gpus N")'


def explain_failure(rc: int | None, tail: str) -> str:
    """Human-readable reason for a failed gso-pmsample run (``tail`` is its last output)."""
    if "a password is required" in tail:
        return 'needs sudo — run "sudo -v" first, or add a sudoers rule (gso doctor)'
    if rc == EXIT_NO_PERMISSION:
        return "no permission for GPU counters (needs root)"
    if rc == EXIT_NO_PM_SAMPLING:
        return "PM sampling not available (needs CUDA 12.6+ and a Turing or newer GPU)"
    last = tail.strip().splitlines()[-1] if tail.strip() else ""
    msg = f"gso-pmsample exited with code {rc}"
    return f"{msg}: {last}" if last else msg


@dataclass
class CounterProbe:
    ok: bool
    header: Header | None
    rows: int
    error: str | None
    gpu_index: int | None = None


def probe_counters(
    cmd: list[str],
    *,
    device: int | None,
    uuid: str | None,
    run=subprocess.run,
    timeout_s: float = 20,
    environ=None,
) -> CounterProbe:
    """Run gso-pmsample for two seconds and report whether it produced counter rows."""
    target = ["--device", str(device)] if uuid is None else ["--uuid", uuid]
    argv = [*cmd, *target, "--interval-ms", "1000", "--seconds", "2"]
    try:
        res = run(
            argv,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            env={**(os.environ if environ is None else environ), "LC_ALL": "C"},
        )
    except subprocess.TimeoutExpired:
        return CounterProbe(False, None, 0, "gso-pmsample test run timed out")
    except OSError as e:
        return CounterProbe(False, None, 0, f"failed to start gso-pmsample: {e}")
    header = Header()
    rows = 0
    tail = ""
    text = f"{res.stdout or ''}\n{res.stderr or ''}"
    for line in text.splitlines():
        if not line.strip():
            continue
        if parse_header_line(line, header):
            continue
        if parse_row(line, header.fields) is not None:
            rows += 1
            continue
        tail = line
    if res.returncode == 0 and rows > 0:
        return CounterProbe(True, header, rows, None)
    return CounterProbe(False, header, rows, explain_failure(res.returncode, tail))
