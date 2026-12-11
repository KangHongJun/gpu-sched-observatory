import pytest

from gso.record import Quality, Record, Scope, unsupported
from gso.tui.widgets import (
    ProcessRow,
    braille_chart,
    fmt_pct,
    fmt_power,
    fmt_temp,
    fmt_vram,
    latest,
    level_style,
    meter,
    process_rows,
)

NOW = 100_000_000_000
AGE = 3_000_000_000


def rec(metric, value, ts=NOW, pid=None, quality=Quality.MEASURED, scope=Scope.DEVICE):
    if value is None:
        quality = Quality.DROPPED if quality is Quality.MEASURED else quality
    return Record(ts, "GPU-x", metric, value, "%", "t", scope, quality, pid=pid)


def test_fmt_pct():
    assert fmt_pct(78.4) == "78%"
    assert fmt_pct(250) == "250%" and fmt_pct(-5) == "-5%"
    assert fmt_pct(None) == "N/A"


def test_latest_absent_stale_fresh_pid():
    recs = [
        rec("a", 1.0, ts=NOW - 1),
        rec("a", 2.0, ts=NOW - 10),
        rec("a", 7.0, ts=NOW, pid=5),
        rec("b", 3.0, ts=NOW - AGE - 1),
    ]
    assert latest(recs, "zz", None, now_ns=NOW, max_age_ns=AGE) is None
    assert latest(recs, "b", None, now_ns=NOW, max_age_ns=AGE) is None
    assert latest(recs, "a", None, now_ns=NOW, max_age_ns=AGE).value == 1.0
    assert latest(recs, "a", 5, now_ns=NOW, max_age_ns=AGE).value == 7.0
    assert latest(recs, "a", 6, now_ns=NOW, max_age_ns=AGE) is None


def test_latest_newest_by_timestamp_not_order():
    recs = [rec("a", 2.0, ts=NOW - 1), rec("a", 1.0, ts=NOW - 5)]
    assert latest(recs, "a", None, now_ns=NOW, max_age_ns=AGE).value == 2.0


def test_latest_returns_unknown_record_as_is():
    r = unsupported(NOW, "g", "a", "%", "t", Scope.DEVICE)
    assert latest([r], "a", None, now_ns=NOW, max_age_ns=AGE).value is None


def prec(metric, value, pid, ts=NOW):
    return rec(metric, value, ts=ts, pid=pid, scope=Scope.PROCESS)


def test_process_rows_sort_none_and_names():
    recs = [
        prec("proc.sm_util", 8.0, 10),
        prec("proc.mem_used", 2048.0, 10),
        prec("proc.sm_util", 62.0, 20),
        prec("proc.mem_used", 512.0, 20),
        prec("proc.mem_used", 100.0, 5),
        prec("proc.sm_util", None, 5),
        prec("proc.is_mps", 1.0, 20),
        prec("proc.is_mps", 0.0, 10),
    ]
    rows = process_rows(recs, {10: "dec", 20: "det"}, NOW, AGE)
    assert [r.pid for r in rows] == [20, 10, 5]
    assert rows[0] == ProcessRow(20, "det", 62.0, 512.0, True)
    assert rows[1].is_mps is False
    assert rows[2].sm_util is None and rows[2].name == "?" and rows[2].is_mps is None


def test_process_rows_ties_by_pid_and_stale_omitted():
    recs = [
        prec("proc.sm_util", 5.0, 9),
        prec("proc.sm_util", 5.0, 3),
        prec("proc.sm_util", 50.0, 4, ts=NOW - AGE - 1),
        prec("proc.mem_used", 1.0, 4, ts=NOW - AGE - 1),
    ]
    assert [r.pid for r in process_rows(recs, {}, NOW, AGE)] == [3, 9]


def test_process_rows_stale_field_is_none_not_old_value():
    recs = [
        prec("proc.sm_util", 50.0, 4, ts=NOW - AGE - 1),
        prec("proc.mem_used", 9.0, 4),
    ]
    (row,) = process_rows(recs, {}, NOW, AGE)
    assert row.sm_util is None and row.vram_mib == 9.0


def chars(grid):
    return ["".join(ch for ch, _ in row) for row in grid]


def test_braille_chart_shape_and_blank():
    grid = braille_chart([[None] * 8], 4, 3)
    assert len(grid) == 3 and all(len(row) == 4 for row in grid)
    assert chars(grid) == ["    "] * 3
    assert all(who is None for row in grid for _, who in row)
    assert braille_chart([[50.0]], 0, 3) == [] and braille_chart([[50.0]], 3, 0) == []


def test_braille_chart_extremes_land_on_top_and_bottom_dot_rows():
    # one cell high, one cell wide: left column 0 -> bottom dot, right column 100 -> top dot
    (row,) = braille_chart([[0.0, 100.0]], 1, 1)
    ch, who = row[0]
    bits = ord(ch) - 0x2800
    assert bits & 0x40  # left column, bottom row
    assert bits & 0x08  # right column, top row
    assert who == 0


def test_braille_chart_joins_neighbours_and_leaves_gaps_for_none():
    # the jump from 0 to 100 is drawn as a vertical run in the second column
    top, bottom = braille_chart([[0.0, 100.0]], 1, 2)
    right = 0x08 | 0x10 | 0x20 | 0x80
    assert (ord(top[0][0]) - 0x2800) & right == right
    # the bottom dot of the run is the left column's own sample, not repeated on the right
    assert (ord(bottom[0][0]) - 0x2800) & right == 0x08 | 0x10 | 0x20
    assert (ord(bottom[0][0]) - 0x2800) & 0x40
    # None breaks the line: nothing is drawn for the unknown sample
    (row,) = braille_chart([[None, None, 50.0, None]], 2, 1)
    assert row[0] == (" ", None) and row[1][0] != " "


def test_braille_chart_newest_right_aligned_and_clamped():
    (row,) = braille_chart([[100.0] * 10 + [-20.0, 500.0]], 2, 1)
    assert row[0][0] != " "  # only the newest four samples are drawn
    (short,) = braille_chart([[50.0]], 3, 1)
    assert [ch == " " for ch, _ in short] == [True, True, False]


def test_braille_chart_later_series_owns_shared_cells():
    (row,) = braille_chart([[50.0, 50.0], [50.0, 50.0]], 1, 1)
    assert row[0][1] == 1


def test_formatters():
    assert fmt_vram(2457.6) == "2.4G"
    assert fmt_vram(512) == "512M"
    assert fmt_vram(None) == "N/A"
    assert fmt_temp(64.0) == "64°C"
    assert fmt_temp(None) == "N/A"
    assert fmt_power(178.4) == "178 W"
    assert fmt_power(None) == "N/A"


@pytest.mark.parametrize("v", [float("nan"), float("inf"), float("-inf")])
def test_fmt_pct_non_finite_is_na(v):
    assert fmt_pct(v) == "N/A"


def test_braille_chart_fill_reaches_the_baseline_and_keeps_gaps():
    # 1 cell wide, 2 high = 8 dot rows; left column 100 %, right column unknown
    grid = braille_chart([[100.0, None]], 1, 2, fill=True)
    left = (0x01, 0x02, 0x04, 0x40)  # every dot of the left column in a cell
    assert [ord(ch) - 0x2800 for row in grid for ch, _ in row] == [sum(left)] * 2
    # 0 % is the baseline dot alone (right-aligned: the right dot column), so it is
    # not mistaken for a gap
    (top, bottom) = braille_chart([[0.0]], 1, 2, fill=True)
    assert top[0] == (" ", None) and ord(bottom[0][0]) - 0x2800 == 0x80
    assert braille_chart([[None]], 1, 2, fill=True) == [[(" ", None)]] * 2


def test_level_style_bands():
    assert [level_style(v) for v in (0, 49.9, 50, 79.9, 80, 100)] == [
        "green", "green", "yellow", "yellow", "red", "red",
    ]  # fmt: skip
    assert level_style(None) is None and level_style(float("nan")) is None


def plain(segs):
    return "".join(t for t, _ in segs)


def test_meter_layout_and_colours():
    segs = meter("GPU", 50.0, "50%", 25)
    assert plain(segs) == "GPU[||||||||||       50%]"
    assert len(plain(segs)) == 25
    bar = [s for t, s in segs if t == "|"]
    assert bar[0] == "green" and bar[-1] == "yellow"  # warmer towards the right
    full = meter("GPU", 100.0, "", 14)
    assert [s for t, s in full if t == "|"][-1] == "red"


def test_meter_unknown_draws_no_bar_and_text_is_clipped():
    assert plain(meter("MEM", None, "N/A", 12)) == "MEM[    N/A]"
    # too long: keep the start (the used amount), never a tail that reads as usage
    assert plain(meter("MEM", 10.0, "10.8G/24.0G", 10)) == "MEM[10.8G]"
