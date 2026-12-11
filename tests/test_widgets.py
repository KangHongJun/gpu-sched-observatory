import pytest

from gso.record import Quality, Record, Scope, unsupported
from gso.tui.widgets import (
    ProcessRow,
    fmt_pct,
    fmt_power,
    fmt_temp,
    fmt_vram,
    latest,
    level_style,
    line_chart,
    meter,
    process_rows,
    time_axis,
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


def test_line_chart_shape_and_blank():
    assert line_chart([None] * 8, 4, 3) == ["    "] * 3
    assert line_chart([50.0], 0, 3) == [] and line_chart([50.0], 3, 0) == []


def test_line_chart_steps_up_and_down():
    # 3 rows: 0 -> bottom, 50 -> middle, 100 -> top
    assert line_chart([0.0, 0.0, 100.0, 100.0, 50.0], 5, 3) == [
        "  ╭─╮",
        "  │ ╰",
        "──╯  ",
    ]


def test_line_chart_zero_is_a_baseline_and_none_a_gap():
    assert line_chart([0.0, None, 0.0], 3, 2) == ["   ", "─ ─"]
    # a gap breaks the line: the value after it starts fresh, without a connector
    assert line_chart([0.0, None, 100.0], 3, 2) == ["  ─", "─  "]
    assert line_chart([float("nan")], 1, 1) == [" "]


def test_line_chart_newest_right_aligned_and_clamped():
    assert line_chart([100.0] * 10 + [-20.0, 500.0], 2, 2) == [" ╭", "─╯"]
    assert line_chart([50.0], 3, 1) == ["  ─"]


def test_time_axis_labels_end_on_their_age_column():
    axis = time_axis(40, 1.0)
    assert axis == "───────30s────────────15s────────────now"
    assert len(axis) == 40
    # column c shows the bucket (39 - c) s old: "15s" ends on column 24, "30s" on 9
    assert axis[22:25] == "15s" and axis[7:10] == "30s"


def test_time_axis_step_grows_with_the_bucket_and_drops_what_does_not_fit():
    # 2 s buckets: 15 s would be 7.5 columns, so the step is 30 s (15 columns)
    assert time_axis(40, 2.0) == "───────60s────────────30s────────────now"
    assert time_axis(16, 1.0) == "─" * 13 + "now"  # 15s would touch "now"
    assert time_axis(2, 1.0) == "──" and time_axis(0, 1.0) == ""
