"""Jetson Orin(Tegra234) iGPU 탐색: sysfs/procfs에서 GPU 관련 경로를 찾아 TegraInfo로 돌려준다.

모든 경로는 주입 가능한 ``root`` 아래에서 읽는다(테스트는 가짜 루트를 쓴다). hwmon 번호나
i2c 주소는 보드마다 다르므로 고정 경로 대신 glob으로 찾는다. root 권한은 필요 없고,
읽을 수 없는 선택 항목은 None이 된다.
"""

from __future__ import annotations

import glob
import os
import re
import shutil
import subprocess
from collections.abc import Callable
from dataclasses import dataclass

from gso.capability import GpuInfo

BOARD_RAILS = ("VDD_IN",)
NVPMODEL_FALLBACK = "/usr/sbin/nvpmodel"
NVPMODEL_TIMEOUT_S = 2


@dataclass(frozen=True)
class Rail:
    label: str  # "VDD_GPU_SOC"
    volt_path: str  # .../inN_input (mV)
    curr_path: str  # .../currN_input (mA)


@dataclass(frozen=True)
class TegraInfo:
    model: str  # "NVIDIA Jetson AGX Orin Developer Kit"
    l4t: str | None  # "R36.4.3"
    load_path: str
    devfreq_dir: str  # .../class/devfreq/17000000.gpu
    hw_max_mhz: float | None  # max of available_frequencies
    rails: tuple[Rail, ...]  # every rail found, hwmon order
    gpu_rail: Rail | None  # first label containing "GPU"
    board_rail: Rail | None  # label in BOARD_RAILS
    gpu_temp_path: str | None  # thermal_zone*/temp whose type == "gpu-thermal"
    tj_temp_path: str | None  # type == "tj-thermal"
    mem_total_mib: float | None


def _read(path: str) -> str | None:
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            return f.read()
    except OSError:
        return None


def _natural(path: str) -> list:
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", path)]


def is_tegra(root: str = "/") -> bool:
    text = _read(os.path.join(root, "proc/device-tree/compatible"))
    return text is not None and "nvidia,tegra" in text


def _model(root: str) -> str:
    text = _read(os.path.join(root, "proc/device-tree/model"))
    return text.replace("\0", "").strip() if text else "NVIDIA Jetson"


def _l4t(root: str) -> str | None:
    text = _read(os.path.join(root, "etc/nv_tegra_release"))
    if not text:
        return None
    first = text.splitlines()[0] if text.splitlines() else ""
    m = re.search(r"#\s*(R\d+)\b.*?REVISION:\s*([\d.]+)", first)
    return f"{m.group(1)}.{m.group(2)}" if m else None


def _mem_total_mib(root: str) -> float | None:
    text = _read(os.path.join(root, "proc/meminfo"))
    if text:
        m = re.search(r"^MemTotal:\s+(\d+)\s*kB", text, re.MULTILINE)
        if m:
            return int(m.group(1)) / 1024
    return None


def _hw_max_mhz(devfreq_dir: str) -> float | None:
    text = _read(os.path.join(devfreq_dir, "available_frequencies"))
    if text is None:
        return None
    try:
        return max(int(t) for t in text.split()) / 1e6
    except ValueError:  # 빈 파일 포함
        return None


def _load_path(root: str, name: str) -> str:
    # 고정 후보만 확인한다. 재귀 glob은 sysfs 심볼릭 링크 루프에서 끝나지 않을 수 있다.
    plat = os.path.join(root, "sys/devices/platform")
    candidates = [
        os.path.join(plat, name, "load"),
        os.path.join(plat, "bus@0", name, "load"),
        os.path.join(plat, "gpu.0", "load"),
    ]
    for c in candidates:
        if os.path.exists(c):
            return c
    return candidates[0]


def _rails(root: str) -> tuple[Rail, ...]:
    pattern = os.path.join(
        glob.escape(root), "sys/bus/i2c/drivers/ina3221/*/hwmon/hwmon*/in*_label"
    )
    entries: list[tuple[list, int, Rail]] = []
    for label_path in glob.glob(pattern):
        m = re.search(r"/in(\d+)_label$", label_path)
        if not m:
            continue
        n = int(m.group(1))
        d = os.path.dirname(label_path)
        curr = os.path.join(d, f"curr{n}_input")
        if not os.path.exists(curr):  # e.g. "sum of shunt voltages"
            continue
        label = _read(label_path)
        if not label or not label.strip():
            continue
        rail = Rail(label.strip(), os.path.join(d, f"in{n}_input"), curr)
        entries.append((_natural(d), n, rail))
    entries.sort(key=lambda e: (e[0], e[1]))
    rails = [e[2] for e in entries]
    return tuple(rails)


def _thermal(root: str, zone_type: str) -> str | None:
    pattern = os.path.join(glob.escape(root), "sys/class/thermal/thermal_zone*/type")
    for type_path in sorted(glob.glob(pattern), key=_natural):
        text = _read(type_path)
        if text is not None and text.strip() == zone_type:
            return os.path.join(os.path.dirname(type_path), "temp")
    return None


def probe(root: str = "/") -> TegraInfo | None:
    if not is_tegra(root):
        return None
    dirs = sorted(glob.glob(os.path.join(glob.escape(root), "sys/class/devfreq/*.gpu")))
    if not dirs:
        return None
    devfreq_dir = dirs[0]
    name = os.path.basename(devfreq_dir)
    rails = _rails(root)
    gpu_rail = next((r for r in rails if "GPU" in r.label), None)
    board_rail = next((r for r in rails if r.label in BOARD_RAILS), None)
    return TegraInfo(
        model=_model(root),
        l4t=_l4t(root),
        load_path=_load_path(root, name),
        devfreq_dir=devfreq_dir,
        hw_max_mhz=_hw_max_mhz(devfreq_dir),
        rails=rails,
        gpu_rail=gpu_rail,
        board_rail=board_rail,
        gpu_temp_path=_thermal(root, "gpu-thermal"),
        tj_temp_path=_thermal(root, "tj-thermal"),
        mem_total_mib=_mem_total_mib(root),
    )


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def gpu_info(info: TegraInfo) -> GpuInfo:
    return GpuInfo(
        index=0,
        uuid="TEGRA-" + _slug(info.model),
        name=info.model,
        driver=info.l4t or "",
        mig_enabled=False,
        mem_total_mib=info.mem_total_mib,
        power_limit_w=None,
    )


def query_power_mode(
    run: Callable = subprocess.run, which: Callable = shutil.which
) -> str | None:
    """``nvpmodel -q``의 'NV Power Mode:' 줄에서 모드 이름을 뽑는다. 실패는 모두 None(샘플링을 막지 않는다)."""
    exe = which("nvpmodel") or NVPMODEL_FALLBACK
    try:
        proc = run(
            [exe, "-q"],
            capture_output=True,
            text=True,
            timeout=NVPMODEL_TIMEOUT_S,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0:
        return None
    for line in (proc.stdout or "").splitlines():
        if line.startswith("NV Power Mode:"):
            return line.split(":", 1)[1].strip() or None
    return None
