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


def line_chart(values: list[float | None], width: int, height: int) -> list[str]:
    """A thin 0-100 step line of box-drawing characters, nvtop style: ``height`` rows of
    ``width``, row 0 at the top.

    One value per column, oldest first; only the newest ``width`` are drawn, right-aligned.
    A value sits on row ``round(v / 100 * (height - 1))`` from the bottom, so 0 is the
    bottom row (a baseline). A change between neighbours is drawn in the later column as
    ``╯``/``╮`` at the old level, ``│`` between and ``╭``/``╰`` at the new one. None
    leaves the column blank (a gap, never 0).
    """
    if width < 1 or height < 1:
        return []
    vals = list(values[-width:])
    vals = [None] * (width - len(vals)) + vals
    grid = [[" "] * width for _ in range(height)]

    def level(v: float) -> int:  # from the bottom
        return round(min(max(v, 0.0), 100.0) / 100.0 * (height - 1))

    prev: int | None = None
    for x, v in enumerate(vals):
        if v is None or not math.isfinite(v):
            prev = None
            continue
        y = level(v)
        top = height - 1 - y  # as a row index from the top
        if prev is None or prev == y:
            grid[top][x] = "─"
        else:
            old = height - 1 - prev
            up = y > prev
            grid[old][x] = "╯" if up else "╮"
            grid[top][x] = "╭" if up else "╰"
            for r in range(min(old, top) + 1, max(old, top)):
                grid[r][x] = "│"
        prev = y
    return ["".join(row) for row in grid]


_AXIS_STEPS_S = (5, 10, 15, 30, 60, 120, 300)
_AXIS_MIN_GAP = 12  # columns between two labels, at least


def time_axis(width: int, bucket_s: float) -> str:
    """The baseline under a chart with ages, nvtop style: ``───30s───20s───10s──now``.

    Column ``c`` of a ``width``-column chart shows the bucket ``(width - 1 - c) *
    bucket_s`` seconds old, so "now" ends at the right edge and each label ends on the
    column of its age, always in seconds. The step is the smallest of 5, 10, 15, 30, 60,
    120, 300 s that keeps labels at least twelve columns apart; a label that would not fit
    is left out.
    """
    if width < 1:
        return ""
    cells = ["─"] * width
    if width < 3 or bucket_s <= 0:
        return "".join(cells)
    cells[width - 3 :] = list("now")
    step = next(
        (s for s in _AXIS_STEPS_S if s / bucket_s >= _AXIS_MIN_GAP), _AXIS_STEPS_S[-1]
    )
    free_end = width - 4  # keep one "─" before "now"
    age = step
    while True:
        end = width - 1 - round(age / bucket_s)
        label = f"{age}s"
        start = end - len(label) + 1
        if start < 0:
            break
        if end < free_end:
            cells[start : end + 1] = list(label)
            free_end = start - 1
        age += step
    return "".join(cells)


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
