"""Pure formatting helpers for the live screen (no Textual import).

Rule: an unknown value is "N/A", never 0 and never a stale number shown as current.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from gso.record import Record

NA = "N/A"


def fmt_pct(value: float | None) -> str:
    """``78%``; None or non-finite -> N/A (never 0)."""
    if value is None or not math.isfinite(value):
        return NA
    return f"{value:.0f}%"


def latest(
    records: list[Record],
    metric: str,
    pid: int | None = None,
    *,
    now_ns: int,
    max_age_ns: int,
) -> Record | None:
    """Newest record for ``metric`` (and ``pid``), or None if absent or older than max_age_ns."""
    best: Record | None = None
    for r in records:
        if (
            r.metric == metric
            and r.pid == pid
            and (best is None or r.ts_ns >= best.ts_ns)
        ):
            best = r
    if best is None or now_ns - best.ts_ns > max_age_ns:
        return None
    return best


@dataclass(frozen=True)
class ProcessRow:
    pid: int
    name: str
    sm_util: float | None
    vram_mib: float | None
    is_mps: bool | None


def process_rows(
    records: list[Record], names: dict[int, str], now_ns: int, max_age_ns: int
) -> list[ProcessRow]:
    pids = {
        r.pid
        for r in records
        if r.pid is not None
        and r.metric.startswith("proc.")
        and now_ns - r.ts_ns <= max_age_ns
    }

    def val(metric: str, pid: int) -> float | None:
        r = latest(records, metric, pid, now_ns=now_ns, max_age_ns=max_age_ns)
        return None if r is None else r.value

    rows = []
    for pid in pids:
        mps = val("proc.is_mps", pid)
        rows.append(
            ProcessRow(
                pid,
                names.get(pid, "?"),
                val("proc.sm_util", pid),
                val("proc.mem_used", pid),
                None if mps is None else bool(mps),
            )
        )
    rows.sort(key=lambda r: (r.sm_util is None, -(r.sm_util or 0.0), r.pid))
    return rows


def level_style(pct: float | None) -> str | None:
    """Colour for a 0-100 value, htop/nvtop style: green, yellow from 50, red from 80."""
    if pct is None or not math.isfinite(pct):
        return None
    return "green" if pct < 50 else ("yellow" if pct < 80 else "red")


def meter(
    label: str, pct: float | None, text: str, width: int
) -> list[tuple[str, str | None]]:
    """``GPU[||||||     37%]`` as (text, style) segments, ``width`` cells in all.

    ``pct`` (0-100) sets how many cells carry a ``|``; each cell is coloured by its own
    position (green, yellow, red) so a fuller bar turns warmer. ``text`` is right-aligned
    inside the brackets, over the bar. None draws no bar (never an empty-looking 0).
    """
    inner = max(1, width - len(label) - 2)
    text = text[:inner]
    filled = 0
    if pct is not None and math.isfinite(pct):
        filled = round(min(max(pct, 0.0), 100.0) / 100.0 * inner)
    start_text = inner - len(text)
    segs: list[tuple[str, str | None]] = [(label, "bold cyan"), ("[", "bold")]
    for i in range(inner):
        if i >= start_text:
            segs.append((text[i - start_text], "bold"))
        elif i < filled:
            segs.append(("|", level_style(100.0 * (i + 1) / inner)))
        else:
            segs.append((" ", None))
    segs.append(("]", "bold"))
    return segs


# eighth blocks, empty to full: a known value always shows at least the lowest one
_BLOCKS = " ▁▂▃▄▅▆▇█"


def block_chart(values: list[float | None], width: int, height: int) -> list[str]:
    """A filled 0-100 area chart of solid block characters, ``height`` rows of ``width``.

    One value per column, oldest first; only the newest ``width`` are drawn, right-aligned.
    Each row holds eight levels, so the chart resolves ``8 * height`` steps. A known value,
    0 included, fills at least the lowest eighth of the bottom row (a baseline); None
    leaves the column blank (a gap, never 0).
    """
    if width < 1 or height < 1:
        return []
    vals = list(values[-width:])
    vals = [None] * (width - len(vals)) + vals
    steps = 8 * height
    levels: list[int | None] = []
    for v in vals:
        if v is None or not math.isfinite(v):
            levels.append(None)
        else:
            frac = min(max(v, 0.0), 100.0) / 100.0
            levels.append(max(1, round(frac * steps)))
    rows = []
    for r in range(height):  # r = 0 is the top row
        floor = (height - 1 - r) * 8  # levels below this row
        rows.append(
            "".join(
                " " if lv is None else _BLOCKS[min(max(lv - floor, 0), 8)]
                for lv in levels
            )
        )
    return rows


def fmt_vram(mib: float | None) -> str:
    if mib is None:
        return NA
    if mib >= 1024:
        return f"{mib / 1024:.1f}G"
    return f"{mib:.0f}M"


def fmt_temp(c: float | None) -> str:
    return NA if c is None else f"{c:.0f}°C"


def fmt_power(w: float | None) -> str:
    return NA if w is None else f"{w:.0f} W"


def render_timeline(
    by_key: dict[int, list[tuple[int, int]]], t0: int, t1: int, width: int
) -> dict[int, str]:
    """One text row per key: ``=`` where any ``[start, end)`` interval overlaps the cell's
    half-open time slice, a space elsewhere. The window ``[t0, t1)`` is cut into ``width``
    equal cells. Empty (zero-length) intervals mark nothing; ``t1 <= t0`` gives blank rows.
    """
    if width < 1:
        raise ValueError(f"width must be >= 1, got {width}")
    span = t1 - t0
    out: dict[int, str] = {}
    for key, ivs in by_key.items():
        cells = [" "] * width
        if span > 0:
            for s, e in ivs:
                s, e = max(s, t0), min(e, t1)
                if e <= s:
                    continue
                first = (s - t0) * width // span
                last = ((e - t0) * width + span - 1) // span - 1
                for c in range(first, min(last, width - 1) + 1):
                    cells[c] = "="
        out[key] = "".join(cells)
    return out
