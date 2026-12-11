"""Fake Jetson Orin sysfs/procfs trees built from values seen on real boards."""

from __future__ import annotations

from pathlib import Path

_ZONES = [
    "cpu-thermal",
    "gpu-thermal",
    "cv0-thermal",
    "cv1-thermal",
    "cv2-thermal",
    "soc0-thermal",
    "soc1-thermal",
    "soc2-thermal",
    "tj-thermal",
]


def _w(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def _common(
    root: Path,
    *,
    model: str,
    compatible: str,
    release: str,
    memtotal: int,
    memavail: int,
    cur: int,
    mx: int,
    avail: str,
    temps: dict[str, int],
) -> None:
    _w(root / "proc/device-tree/compatible", compatible)
    _w(root / "proc/device-tree/model", model + "\0")
    _w(root / "etc/nv_tegra_release", release + "\n# KERNEL_VARIANT: oot\n")
    _w(
        root / "proc/meminfo",
        f"MemTotal:       {memtotal} kB\nMemFree:         100000 kB\n"
        f"MemAvailable:   {memavail} kB\n",
    )
    _w(root / "sys/devices/platform/17000000.gpu/load", "0\n")
    d = root / "sys/class/devfreq/17000000.gpu"
    _w(d / "cur_freq", f"{cur}\n")
    _w(d / "max_freq", f"{mx}\n")
    _w(d / "available_frequencies", avail + " \n")
    _w(d / "governor", "nvhost_podgov\n")
    for i, name in enumerate(_ZONES):
        z = root / f"sys/class/thermal/thermal_zone{i}"
        _w(z / "type", name + "\n")
        _w(z / "temp", f"{temps.get(name, 0)}\n")


def _chip(root: Path, addr: str, hwmon: int, rails: list[tuple[str, int, int]]) -> None:
    base = root / f"sys/bus/i2c/drivers/ina3221/{addr}/hwmon/hwmon{hwmon}"
    for n, (label, mv, ma) in enumerate(rails, start=1):
        _w(base / f"in{n}_label", label + "\n")
        _w(base / f"in{n}_input", f"{mv}\n")
        _w(base / f"curr{n}_input", f"{ma}\n")
    # real boards also expose the shunt-voltage sum, which has no current file
    _w(base / "in7_label", "sum of shunt voltages\n")
    _w(base / "in7_input", "0\n")


def make_nano(root: Path) -> Path:
    _common(
        root,
        model="NVIDIA Jetson Orin Nano Engineering Reference Developer Kit Super",
        compatible=(
            "nvidia,p3768-0000+p3767-0005-super\0nvidia,p3767-0005\0nvidia,tegra234\0"
        ),
        release=(
            "# R36 (release), REVISION: 4.7, GCID: 42132812, BOARD: generic, "
            "EABI: aarch64, DATE: Thu Sep 18 22:54:44 UTC 2025"
        ),
        memtotal=7802744,
        memavail=3972696,
        cur=306000000,
        mx=1020000000,
        avail="306000000 408000000 510000000 612000000 714000000 816000000 918000000 1020000000",
        temps={
            "cpu-thermal": 53375,
            "gpu-thermal": 54156,
            "soc0-thermal": 52750,
            "soc1-thermal": 52625,
            "soc2-thermal": 51937,
            "tj-thermal": 54125,
        },
    )
    _chip(
        root,
        "1-0040",
        1,
        [("VDD_IN", 5040, 904), ("VDD_CPU_GPU_CV", 5040, 192), ("VDD_SOC", 5040, 288)],
    )
    return root


def make_agx(root: Path) -> Path:
    _common(
        root,
        model="NVIDIA Jetson AGX Orin Developer Kit",
        compatible="nvidia,p3737-0000+p3701-0005\0nvidia,p3701-0005\0nvidia,tegra234\0",
        release=(
            "# R36 (release), REVISION: 4.3, GCID: 38968081, BOARD: generic, "
            "EABI: aarch64, DATE: Wed Jan  8 01:49:37 UTC 2025"
        ),
        memtotal=64349184,
        memavail=50000000,
        cur=306000000,
        mx=816000000,
        avail="306000000 408000000 510000000 612000000 714000000 816000000 1007250000 1300500000",
        temps={
            "cpu-thermal": 50406,
            "gpu-thermal": 0,  # EAGAIN on a real board while the GPU idles
            "soc0-thermal": 46906,
            "soc1-thermal": 46562,
            "soc2-thermal": 45968,
            "tj-thermal": 50375,
        },
    )
    _chip(
        root,
        "1-0040",
        1,
        [
            ("VDD_GPU_SOC", 19880, 120),
            ("VDD_CPU_CV", 19880, 40),
            ("VIN_SYS_5V0", 5032, 840),
        ],
    )
    _chip(root, "1-0041", 2, [("VDDQ_VDD2_1V8AO", 5032, 140)])
    return root
