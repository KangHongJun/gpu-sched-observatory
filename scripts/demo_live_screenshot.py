"""Render the README's live-view screenshot from synthetic data. Touches no GPU.

    uv run python scripts/demo_live_screenshot.py docs/images/live.svg

The numbers are a scripted load pattern (idle, then a steady load, then a wavy one), not a
measurement. The PIDs, process names and the GPU UUID are made up.
"""

from __future__ import annotations

import asyncio
import math
import sys
from pathlib import Path

from gso.buffer import RingBuffer
from gso.capability import Capabilities, DcgmStatus, GpuInfo
from gso.collector import CollectorStatus
from gso.record import Quality, Record, Scope
from gso.tui.app import GsoApp

NOW = 1_000_000_000_000_000
UUID = "GPU-00000000-0000-0000-0000-000000000000"
SECOND = 1_000_000_000
SIZE = (120, 36)


def synthetic_buffer() -> RingBuffer:
    buf = RingBuffer(200_000)

    def put(ts: int, metric: str, value: float, pid: int | None = None) -> None:
        scope = Scope.PROCESS if pid is not None else Scope.DEVICE
        buf.push(
            Record(
                ts, UUID, metric, value, "", "demo", scope, Quality.MEASURED, pid=pid
            )
        )

    for k in range(240, -1, -1):  # k seconds ago
        ts = NOW - k * SECOND
        load = 0.0 if k > 150 else (1.0 if k > 60 else 0.55 + 0.3 * math.sin(k / 6))
        wobble = 3 * math.sin(k / 3)
        put(ts, "gpu.util", 3 + 95 * load)
        put(ts, "gpu.temp", 38 + 30 * load)
        put(ts, "gpu.power", 25 + 200 * load)
        put(ts, "gpu.mem_used", 600 + (9800 if load else 0))
        put(ts, "gpu.dec_util", 0.0)
        put(ts, "gpu.enc_util", 0.0)
        put(ts, "dcgm.gr_engine_active", min(100.0, 2 + 97 * load + wobble))
        put(ts, "dcgm.sm_active", min(100.0, 1 + 96 * load + wobble))
        put(ts, "dcgm.sm_occupancy", 1 + 16 * load)
        put(ts, "dcgm.tensor_active", max(0.0, 92 * load + wobble))
        put(ts, "dcgm.dram_active", 1 + 22 * load + wobble / 2)
        if load:
            for pid, sm, mem in ((4242, 97 * load, 9216.0), (4317, 2.0, 512.0)):
                put(ts, "proc.sm_util", sm, pid)
                put(ts, "proc.mem_used", mem, pid)
                put(ts, "proc.is_mps", 0.0, pid)
    return buf


class _Collector:
    status = CollectorStatus(
        gpu_uuid=UUID,
        gpu_name="NVIDIA RTX A5000",
        process_names={4242: "python train.py", 4317: "decoder"},
    )

    def start(self) -> None:
        pass

    def stop(self) -> None:
        pass


async def render(out: Path) -> None:
    caps = Capabilities(
        gpus=[GpuInfo(0, UUID, "NVIDIA RTX A5000", "580", False, 24564.0, 230.0)],
        dcgm=DcgmStatus(True, "", {}),
        nsys_path=None,
        is_root=False,
        mps_active=False,
    )
    app = GsoApp(
        synthetic_buffer(), caps, 0, collector=_Collector(), clock_ns=lambda: NOW
    )
    async with app.run_test(size=SIZE) as pilot:
        await pilot.pause()
        await pilot.pause()
        app.save_screenshot(out.name, str(out.parent))


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: demo_live_screenshot.py OUT.svg")
    asyncio.run(render(Path(sys.argv[1])))
