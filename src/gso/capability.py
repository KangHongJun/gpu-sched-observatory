"""시작 시 한 번, 이 머신에서 무엇을 측정할 수 있는지 감지한다.

GPU 목록, DCGM 프로파일링 필드 지원, nsys 설치, root 여부, MPS 활성 여부.
감지 실패는 예외가 아니라 이유가 붙은 "사용 불가"로 돌려준다.
"""

from __future__ import annotations

import contextlib
import glob as _glob
import os
import re
import shlex
import shutil
import subprocess
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # gso.tegra imports GpuInfo from here, so only type checkers see it
    from gso.tegra import TegraInfo

DCGM_FIELD_IDS = (1001, 1002, 1003, 1004, 1005)
RUN_TIMEOUT_S = 5
_PROFILE_ROW = re.compile(r"^\|\s*\S+\s*\|\s*(\d+)\s*\|", re.MULTILINE)
_DISCOVERY_ID = re.compile(r"^\|\s*(\d+)\s*\|")
_DISCOVERY_UUID = re.compile(r"Device UUID:\s*(GPU-[0-9A-Za-z-]+)")


@dataclass
class GpuInfo:
    index: int
    uuid: str
    name: str
    driver: str
    mig_enabled: bool
    # total device memory, for the live screen's memory bar; None when NVML did not say
    mem_total_mib: float | None = field(default=None, compare=False)
    # enforced power limit in W, shown as the live screen's "POW used / limit W"
    power_limit_w: float | None = field(default=None, compare=False)


@dataclass
class DcgmStatus:
    available: bool
    reason: str
    fields: dict[int, bool]
    # DCGM's own GPU ids by device UUID, from `dcgmi discovery -l`. Empty when the list
    # could not be read. A container can number GPUs differently from the host.
    gpu_map: dict[str, int] = field(default_factory=dict)
    gpu_index: int | None = None  # the DCGM id probed for the target GPU
    index_source: str = ""  # how gpu_index was chosen, for `gso doctor`
    warning: str | None = None  # e.g. --dcgm-gpu-index names a different GPU


@dataclass
class CountersStatus:
    source: str = "none"  # "dcgm" | "cupti" | "none"
    cmd: list[str] = field(default_factory=list)
    cmd_source: str = ""
    reason: str = ""


@dataclass
class Capabilities:
    gpus: list[GpuInfo]
    dcgm: DcgmStatus
    nsys_path: str | None
    is_root: bool
    mps_active: bool
    nvml_error: str | None = None
    platform: str = "nvml"  # "nvml" | "tegra"
    tegra: TegraInfo | None = None
    counters: CountersStatus = field(default_factory=CountersStatus)


def effective_counters(caps: Capabilities) -> CountersStatus:
    """The counter source in force. A bare default (``none`` with no reason: nothing was
    selected) means DCGM on servers, as before ``--counters``; Jetson keeps ``none``."""
    c = caps.counters
    if c.source == "none" and not c.reason and caps.platform != "tegra":
        return CountersStatus("dcgm")
    return c


def select_counters(
    caps: Capabilities,
    requested: str,
    pmsample_arg: str | None,
    *,
    resolve: Callable | None = None,
) -> CountersStatus:
    """Which counter source to use: DCGM, CUPTI (the gso-pmsample helper) or none."""
    if requested == "none":
        return CountersStatus(reason="turned off (--counters none)")
    tegra = caps.platform == "tegra"
    if requested == "dcgm" and tegra:
        return CountersStatus(reason="DCGM is not available on Jetson")
    if requested == "dcgm" or (requested == "auto" and not tegra):
        return CountersStatus("dcgm")
    if resolve is None:
        from gso.counters import resolve_pmsample_cmd  # lazy: it imports this module

        resolve = resolve_pmsample_cmd
    try:
        cmd, info = resolve(pmsample_arg, platform=caps.platform)
    except ValueError as e:
        return CountersStatus(reason=f"bad gso-pmsample command: {e}")
    if not cmd:
        return CountersStatus(reason=info or "no gso-pmsample command")
    return CountersStatus("cupti", list(cmd), info)


def parse_profile_fields(text: str) -> dict[int, bool]:
    """`dcgmi profile -l` 출력에서 1001~1005 각각의 지원 여부를 돌려준다."""
    present = {int(m) for m in _PROFILE_ROW.findall(text)}
    return {fid: fid in present for fid in DCGM_FIELD_IDS}


def parse_discovery(text: str) -> dict[str, int]:
    """`dcgmi discovery -l` output -> {device UUID: DCGM GPU id}.

    Each GPU is a table row whose first cell holds the id, followed by continuation rows
    with an empty first cell; the UUID is on one of them.
    """
    out: dict[str, int] = {}
    current: int | None = None
    for line in text.splitlines():
        m = _DISCOVERY_ID.match(line)
        if m:
            current = int(m.group(1))
        elif line.startswith("+"):
            current = None
        u = _DISCOVERY_UUID.search(line)
        if u and current is not None:
            out[u.group(1)] = current
    return out


def dcgm_index_for(caps: Capabilities, gpu_index: int, explicit: int | None) -> int:
    """The DCGM GPU id for host GPU ``gpu_index``: --dcgm-gpu-index, else the id DCGM lists
    for the GPU's UUID, else the host index."""
    if explicit is not None:
        return explicit
    gpu = next((g for g in caps.gpus if g.index == gpu_index), None)
    if gpu is not None and gpu.uuid in caps.dcgm.gpu_map:
        return caps.dcgm.gpu_map[gpu.uuid]
    return gpu_index


def _s(value) -> str:
    return value.decode() if isinstance(value, bytes) else str(value)


def _query_nvml(nvml) -> tuple[list[GpuInfo], bool, str | None]:
    """(gpus, nvml 기준 MPS 활성, 오류 문자열). 항상 init/shutdown을 짝지어 호출한다."""
    try:
        nvml.nvmlInit()
    except Exception as e:  # noqa: BLE001 - NVMLError 계열 전부
        return [], False, f"NVML init failed: {e}"
    try:
        driver = _s(nvml.nvmlSystemGetDriverVersion())
        gpus: list[GpuInfo] = []
        mps = False
        skipped: list[str] = []
        for i in range(nvml.nvmlDeviceGetCount()):
            call = "nvmlDeviceGetHandleByIndex"
            try:
                h = nvml.nvmlDeviceGetHandleByIndex(i)
                try:
                    mig = nvml.nvmlDeviceGetMigMode(h)[0] == 1
                except nvml.NVMLError:
                    mig = False
                call = "nvmlDeviceGetUUID"
                uuid = _s(nvml.nvmlDeviceGetUUID(h))
                call = "nvmlDeviceGetName"
                name = _s(nvml.nvmlDeviceGetName(h))
            except Exception as e:  # noqa: BLE001 - 이 장치만 건너뛴다
                skipped.append(f"GPU {i}: {call} failed ({e})")
                continue
            mem_total = None
            with contextlib.suppress(Exception):
                mem_total = nvml.nvmlDeviceGetMemoryInfo(h).total / (1024 * 1024)
            power_limit = None
            with contextlib.suppress(Exception):
                power_limit = nvml.nvmlDeviceGetEnforcedPowerLimit(h) / 1000
            gpus.append(GpuInfo(i, uuid, name, driver, mig, mem_total, power_limit))
            with contextlib.suppress(Exception):
                if nvml.nvmlDeviceGetMPSComputeRunningProcesses(h):
                    mps = True
        error = "skipped " + "; ".join(skipped) if skipped else None
        return gpus, mps, error
    except Exception as e:  # noqa: BLE001
        return [], False, f"NVML query failed: {e}"
    finally:
        with contextlib.suppress(Exception):
            nvml.nvmlShutdown()


def _first_line(text: str) -> str:
    return next((ln.strip() for ln in text.splitlines() if ln.strip()), "")


def _timeout_reason() -> str:
    return (
        f"dcgmi timed out after {RUN_TIMEOUT_S}s; the DCGM host engine "
        "may be hung or unreachable."
    )


def _detect_dcgm(cmd, gpus, gpu_index, explicit, run, which) -> DcgmStatus:
    none = {fid: False for fid in DCGM_FIELD_IDS}
    gpu_map: dict[str, int] = {}

    def no(reason: str) -> DcgmStatus:
        return DcgmStatus(False, reason, dict(none), gpu_map=dict(gpu_map))

    if which(cmd[0]) is None:
        hint = (
            "install DCGM or pass --dcgmi-cmd"
            if cmd[0] == "dcgmi"
            else "install it or fix --dcgmi-cmd"
        )
        return no(f"{cmd[0]} not found in PATH; {hint}.")

    # DCGM's GPU ids can differ from the host's (a container that sees a subset of GPUs
    # numbers them from 0), so the target is looked up by UUID.
    try:
        d = run(
            [*cmd, "discovery", "-l"],
            capture_output=True,
            text=True,
            timeout=RUN_TIMEOUT_S,
        )
        if d.returncode == 0:
            gpu_map = parse_discovery(d.stdout or "")
    except subprocess.TimeoutExpired:
        return no(_timeout_reason())
    except OSError as e:
        return no(f"could not run {' '.join(cmd)}: {e}")

    target = next((g for g in gpus if g.index == gpu_index), None)
    if target is None and gpu_index is None and gpus:
        target = gpus[0]
    host_index = target.index if target else (gpu_index or 0)
    mapped = gpu_map.get(target.uuid) if target else None
    warning = None
    if explicit is not None:
        index, source = explicit, "--dcgm-gpu-index"
        # only for a named target: `gso doctor` has no --gpu and must not guess one
        if gpu_index is not None and mapped is not None and mapped != explicit:
            warning = (
                f"--dcgm-gpu-index {explicit} is not host GPU {host_index} in DCGM; "
                f"DCGM lists {target.uuid} as GPU {mapped}"
            )
    elif mapped is not None:
        index, source = mapped, "matched by UUID"
    elif gpu_map and target is not None:
        return no(
            f"DCGM does not list host GPU {host_index} ({target.uuid}); "
            "the DCGM host engine or container may not see this GPU. "
            "Pass --dcgm-gpu-index to override."
        )
    else:
        index, source = host_index, "host index (DCGM GPU list not read)"

    argv = [*cmd, "profile", "-l", "-i", str(index)]
    try:
        r = run(argv, capture_output=True, text=True, timeout=RUN_TIMEOUT_S)
    except subprocess.TimeoutExpired:
        return no(_timeout_reason())
    except OSError as e:
        return no(f"could not run {' '.join(cmd)}: {e}")
    out = (r.stdout or "") + (r.stderr or "")
    if r.returncode != 0:
        detail = _first_line(out)
        low = out.lower()
        if "host engine" in low or "hostengine" in low or "connection" in low:
            return no(
                "dcgmi could not reach the DCGM host engine"
                + (f" ({detail})" if detail else "")
                + "; start nv-hostengine (or the DCGM container) and retry."
            )
        return no(
            f"dcgmi exited with code {r.returncode}"
            + (f": {detail}" if detail else "")
            + "; check the dcgmi command and --dcgm-gpu-index."
        )
    fields = parse_profile_fields(out)
    if not any(fields.values()):
        return no(
            "dcgmi profile -l listed none of the profiling fields 1001-1005 "
            f"for GPU index {index}"
            + (f" (output: {_first_line(out)})" if _first_line(out) else "")
            + "; check --dcgm-gpu-index."
        )
    return DcgmStatus(
        True,
        "ok",
        fields,
        gpu_map=gpu_map,
        gpu_index=index,
        index_source=source,
        warning=warning,
    )


def _is_exec(path: str) -> bool:
    return os.path.isfile(path) and os.access(path, os.X_OK)


def _mtime(path: str) -> float:
    try:
        return os.path.getmtime(path)
    except OSError:
        return 0.0


DCGM_CONTAINER = "gso-dcgm"
DCGMI_CMD_ENV = "GSO_DCGMI_CMD"
DCGMI_CMD_HELP = (
    'dcgmi command, e.g. "docker exec my-dcgm dcgmi". Default: $GSO_DCGMI_CMD if set, '
    "else the gso-dcgm container if it is running (gso dcgm start), else dcgmi"
)


def container_running(
    name: str, run: Callable = subprocess.run, which=shutil.which
) -> bool:
    """True if docker is on PATH and the container ``name`` is running."""
    if which("docker") is None:
        return False
    try:
        r = run(
            ["docker", "inspect", "-f", "{{.State.Running}}", name],
            capture_output=True,
            text=True,
            timeout=RUN_TIMEOUT_S,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    return r.returncode == 0 and r.stdout.strip() == "true"


def resolve_dcgmi_cmd(
    arg: str | None,
    *,
    environ=None,
    run: Callable = subprocess.run,
    which: Callable = shutil.which,
) -> tuple[list[str], str]:
    """The dcgmi command to use and where it came from, first match wins:
    ``--dcgmi-cmd``, the GSO_DCGMI_CMD environment variable, a running ``gso-dcgm``
    container (``docker exec gso-dcgm dcgmi``), else plain ``dcgmi``.
    """
    environ = os.environ if environ is None else environ
    if arg:
        return shlex.split(arg), "--dcgmi-cmd"
    env = environ.get(DCGMI_CMD_ENV, "").strip()
    if env:
        return shlex.split(env), DCGMI_CMD_ENV
    if container_running(DCGM_CONTAINER, run=run, which=which):
        return ["docker", "exec", DCGM_CONTAINER, "dcgmi"], (
            f"container {DCGM_CONTAINER} is running"
        )
    return ["dcgmi"], "default"


def _find_nsys(environ, which, glob) -> str | None:
    env = environ.get("NSYS")
    if env and _is_exec(env):
        return env
    found = which("nsys")
    if found:
        return found
    matches = glob(os.path.expanduser("~/opt/nsys/**/bin/nsys"))
    if matches:
        return max(matches, key=lambda p: (_mtime(p), p))
    return None


def find_nsys(environ=None, which=None, glob=None) -> str | None:
    """nsys as ``detect`` finds it: $NSYS, PATH, then ~/opt/nsys/**/bin/nsys (recursive)."""
    return _find_nsys(
        os.environ if environ is None else environ,
        which or shutil.which,
        glob or (lambda p: _glob.glob(p, recursive=True)),
    )


def _default_mps_listing() -> bool:
    # pgrep은 15자로 잘린 comm과 비교하므로 전체 이름 nvidia-cuda-mps-control은
    # 매칭되지 않는다. 잘린 이름 nvidia-cuda-mps(control·server 공통)를 정확 일치로 찾는다.
    r = subprocess.run(
        ["pgrep", "-x", "nvidia-cuda-mps"],
        capture_output=True,
        text=True,
        timeout=RUN_TIMEOUT_S,
        check=False,
    )
    return r.returncode == 0


def detect(
    nvml=None,
    run: Callable = subprocess.run,
    which: Callable = shutil.which,
    dcgmi_cmd: list[str] | None = None,
    dcgm_gpu_index: int | None = None,
    *,
    gpu_index: int | None = None,
    environ=None,
    glob: Callable | None = None,
    is_root: Callable[[], bool] | None = None,
    mps_listing: Callable[[], bool] | None = None,
    root: str = "/",
) -> Capabilities:
    from gso import tegra  # lazy: gso.tegra imports GpuInfo from this module

    environ = os.environ if environ is None else environ
    glob = glob or (lambda p: _glob.glob(p, recursive=True))
    is_root = is_root or (lambda: os.geteuid() == 0)
    tegra_note = ""
    if tegra.is_tegra(root):
        info = tegra.probe(root)
        if info is None:
            tegra_note = "no Tegra GPU found under /sys/class/devfreq"
        else:
            return Capabilities(
                gpus=[tegra.gpu_info(info)],
                dcgm=DcgmStatus(False, "not available on Jetson", {}),
                nsys_path=_find_nsys(environ, which, glob),
                is_root=bool(is_root()),
                mps_active=False,
                platform="tegra",
                tegra=info,
            )
    if nvml is None:
        import pynvml as nvml  # 지연 import: 모듈 import 시 GPU를 건드리지 않는다
    cmd = list(dcgmi_cmd) if dcgmi_cmd else ["dcgmi"]
    mps_listing = mps_listing or _default_mps_listing

    gpus, nvml_mps, nvml_error = _query_nvml(nvml)
    if tegra_note and not gpus:
        nvml_error = f"{nvml_error}; {tegra_note}" if nvml_error else tegra_note
    try:
        listing_mps = bool(mps_listing())
    except Exception:  # noqa: BLE001
        listing_mps = False
    return Capabilities(
        gpus=gpus,
        dcgm=_detect_dcgm(cmd, gpus, gpu_index, dcgm_gpu_index, run, which),
        nsys_path=_find_nsys(environ, which, glob),
        is_root=bool(is_root()),
        mps_active=nvml_mps or listing_mps,
        nvml_error=nvml_error,
    )
