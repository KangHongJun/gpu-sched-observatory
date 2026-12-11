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


# braille dot bits by (column 0-1, row 0-3 from the top) inside one character cell
_DOT = ((0x01, 0x02, 0x04, 0x40), (0x08, 0x10, 0x20, 0x80))
BRAILLE_BLANK = 0x2800


def braille_chart(
    series: list[list[float | None]], width: int, height: int, *, fill: bool = False
) -> list[list[tuple[str, int | None]]]:
    """Overlaid 0-100 line plots in braille, nvtop style.

    Each series holds one value per dot column (two per character cell), oldest first;
    only the newest ``2 * width`` are drawn, right-aligned. Consecutive known values are
    joined by a vertical run so a series reads as a line; None draws nothing (a gap, never
    0). Returns ``height`` rows of ``width`` cells as ``(char, owner)``: owner is the index
    of the last series that set a dot in that cell (later series draw on top), None if the
    cell is empty (char is a space). With ``fill`` every known value also sets the dots
    below it down to the baseline (an area chart); a 0 is then the baseline row alone,
    still distinct from a gap.
    """
    if width < 1 or height < 1:
        return []
    cols, rows = 2 * width, 4 * height
    bits = [[0] * width for _ in range(height)]
    owner: list[list[int | None]] = [[None] * width for _ in range(height)]

    def ydot(v: float) -> int:  # dot row from the top
        if not math.isfinite(v):
            v = 0.0
        return rows - 1 - round(min(max(v, 0.0), 100.0) / 100.0 * (rows - 1))

    for si, values in enumerate(series):
        vals = list(values[-cols:])
        vals = [None] * (cols - len(vals)) + vals
        prev: int | None = None
        for x, v in enumerate(vals):
            if v is None:
                prev = None
                continue
            y = ydot(v)
            if fill:
                lo, hi = y, rows - 1
            else:
                lo, hi = (y, y) if prev is None else (min(y, prev), max(y, prev))
            for yy in range(lo, hi + 1):
                if not fill and prev is not None and yy == prev and yy != y:
                    continue  # the previous column already holds this dot
                cy, cx = yy // 4, x // 2
                bits[cy][cx] |= _DOT[x % 2][yy % 4]
                owner[cy][cx] = si
            prev = y
    return [
        [
            (chr(BRAILLE_BLANK + b) if b else " ", owner[r][c])
            for c, b in enumerate(bits[r])
        ]
        for r in range(height)
    ]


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
