import json
import math
import sqlite3
from pathlib import Path

import pytest

from gso.trace.report import build_report, build_summary

FIX = Path(__file__).parent / "fixtures"
GLOBAL = FIX / "nsys_ctxsw_min.sqlite"
LAUNCHED = FIX / "nsys_launched_min.sqlite"
KEYS = {
    "schema_version",
    "mode",
    "gpu",
    "masked",
    "window_s",
    "ctx",
    "kernel",
    "kernel_breakdown",
    "interprocess_overlap",
    "dropped_hints",
    "raw_counts",
    "notes",
}
PCT = {"n", "p50_ms", "p95_ms", "p99_ms"}


def g(gpu=1):
    return build_summary(GLOBAL, gpu=gpu, mode="global", masked=True)


def test_key_set_is_exact():
    s = g()
    assert set(s) == KEYS
    assert set(s["ctx"]) == {
        "switch_rate_per_s",
        "switch_rate_is_lower_bound",
        "masked_restore_events",
        "per_context",
    }
    assert set(s["kernel"]) == {
        "count",
        "duration_ms",
        "launch_to_start_ms",
        "ambiguous_api_matches",
        "pids",
    }
    assert s["schema_version"] == 1


def test_global_fixture_gpu1():
    s = g()
    assert s["mode"] == "global" and s["gpu"] == 1 and s["masked"] is True
    assert s["window_s"] > 0
    assert isinstance(s["ctx"]["switch_rate_per_s"], float)
    assert s["ctx"]["switch_rate_is_lower_bound"] is False
    pcs = s["ctx"]["per_context"]
    assert len(pcs) == 2
    for pc in pcs:
        assert pc["restores_per_s"] > 0
        rs, hold = pc["restore_save"], pc["hold"]
        assert 0 <= rs["share"] <= 1 and 0 <= hold["share"] <= 1
        assert rs["share"] < hold["share"]
        assert set(rs["slice_ms"]) == PCT
    k = s["kernel"]  # a global capture measures no kernels: unknown, not zero
    assert (
        k["count"] is None and k["ambiguous_api_matches"] is None and k["pids"] is None
    )
    assert k["duration_ms"]["n"] is None and k["duration_ms"]["p50_ms"] is None
    assert k["launch_to_start_ms"]["p50_ms"] is None
    assert s["interprocess_overlap"] is None
    assert s["kernel_breakdown"] is None
    joined = " ".join(s["notes"])
    assert "restore_save" in joined and "hold" in joined
    assert "SM" in joined  # overlap is not simultaneous SM execution
    assert "마스킹" in joined
    assert any("커널" in n and "외부" in n for n in s["notes"])


def test_global_fixture_masked_only_gpu0():
    s = g(0)
    assert s["ctx"]["switch_rate_per_s"] is None
    assert s["ctx"]["per_context"] == []
    assert s["ctx"]["masked_restore_events"] > 0


def test_launched_fixture():
    s = build_summary(LAUNCHED, gpu=1, mode="launched", masked=True)
    assert s["kernel"]["count"] == 2000
    assert isinstance(s["kernel"]["launch_to_start_ms"]["p50_ms"], float)
    assert isinstance(s["kernel"]["duration_ms"]["p50_ms"], float)
    assert len(s["kernel"]["pids"]) == 1
    assert s["interprocess_overlap"] is None
    assert any("실행한 프로세스" in n for n in s["notes"])
    b = s["kernel_breakdown"]
    assert b["kernels"] == 2000
    cats = {c["category"]: c for c in b["categories"]}
    assert cats["gemm"]["count"] == 1998 and cats["gemm"]["share"] > 0.9
    assert b["matrix_precision"]["fp32_share"] == 1.0  # ampere_sgemm: SIMT fp32
    assert b["attention_upper_bound_share"] == 0.0
    assert b["memory_ops"] == []  # the fixture has no memcpy table
    assert 0 < b["gpu"]["busy_share"] <= 1


def test_launched_other_gpu_has_empty_breakdown():
    s = build_summary(LAUNCHED, gpu=0, mode="launched", masked=True)
    assert s["kernel_breakdown"]["kernel_time_ms"] is None


def _with_memcpy(tmp_path):
    import shutil

    dst = tmp_path / "m.sqlite"
    shutil.copy(LAUNCHED, dst)
    c = sqlite3.connect(dst)
    gpid, dev, start = c.execute(
        "SELECT globalPid, deviceId, start FROM CUPTI_ACTIVITY_KIND_KERNEL LIMIT 1"
    ).fetchone()
    c.execute(
        "CREATE TABLE CUPTI_ACTIVITY_KIND_MEMCPY (start INT, end INT, deviceId INT,"
        " globalPid INT, copyKind INT, srcKind INT, dstKind INT, bytes INT)"
    )
    c.execute("CREATE TABLE ENUM_CUDA_MEMCPY_OPER (id INT, name TEXT, label TEXT)")
    c.execute(
        "INSERT INTO ENUM_CUDA_MEMCPY_OPER VALUES (1, 'CUDA_MEMCPY_KIND_HTOD', 'Host-to-Device')"
    )
    c.execute("CREATE TABLE ENUM_CUDA_MEM_KIND (id INT, name TEXT, label TEXT)")
    c.execute("INSERT INTO ENUM_CUDA_MEM_KIND VALUES (0, 'X', 'Pageable')")
    rows = [(start - 2000, start - 1000, dev, gpid, 1, 0, 2, 1 << 20)] * 2
    # another device: excluded
    rows.append((start - 900, start - 800, dev + 5, gpid, 1, 0, 2, 8))
    c.executemany(
        "INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES (?,?,?,?,?,?,?,?)", rows
    )
    c.execute(
        "CREATE TABLE CUPTI_ACTIVITY_KIND_MEMSET (start INT, end INT, deviceId INT,"
        " globalPid INT, bytes INT)"
    )
    c.execute(
        "INSERT INTO CUPTI_ACTIVITY_KIND_MEMSET VALUES (?,?,?,?,?)",
        (start - 500, start - 400, dev, gpid, 64),
    )
    c.commit()
    c.close()
    return dst


def test_launched_memory_ops(tmp_path):
    s = build_summary(_with_memcpy(tmp_path), gpu=1, mode="launched", masked=True)
    ops = {m["kind"]: m for m in s["kernel_breakdown"]["memory_ops"]}
    assert set(ops) == {"memcpy Host-to-Device (Pageable)", "memset"}
    assert ops["memcpy Host-to-Device (Pageable)"]["count"] == 2
    assert ops["memcpy Host-to-Device (Pageable)"]["bytes"] == 2 << 20
    assert ops["memcpy Host-to-Device (Pageable)"]["time_ms"] == pytest.approx(0.002)


def test_launched_other_gpu_excludes_kernels():
    s = build_summary(LAUNCHED, gpu=0, mode="launched", masked=True)
    assert s["kernel"]["count"] == 0
    assert s["kernel"]["pids"] == []


def test_empty_sqlite_is_all_null(tmp_path):
    p = tmp_path / "e.sqlite"
    sqlite3.connect(p).close()
    s = build_summary(p, gpu=1, mode="global", masked=True)
    assert s["ctx"]["switch_rate_per_s"] is None
    assert s["ctx"]["per_context"] == []
    assert s["window_s"] is None
    assert s["interprocess_overlap"] is None
    assert s["kernel"]["duration_ms"]["p50_ms"] is None
    json.dumps(s, allow_nan=False)


@pytest.mark.parametrize(
    "args", [(GLOBAL, 1, "global"), (GLOBAL, 0, "global"), (LAUNCHED, 1, "launched")]
)
def test_json_clean(args):
    path, gpu, mode = args
    s = build_summary(path, gpu=gpu, mode=mode, masked=False)
    text = json.dumps(s, allow_nan=False)
    assert "NaN" not in text and "Infinity" not in text
    assert not any(isinstance(v, float) and not math.isfinite(v) for v in _walk(s))
    assert "real-time" not in text and "실시간" not in text


def _walk(o):
    if isinstance(o, dict):
        for v in o.values():
            yield from _walk(v)
    elif isinstance(o, list):
        for v in o:
            yield from _walk(v)
    else:
        yield o


def test_lower_bound_note_when_masked_rows_mix(monkeypatch):
    import gso.trace.report as r

    monkeypatch.setattr(
        r, "switch_rate_is_lower_bound_by_gpu", lambda *a, **k: {1: True}
    )
    s = g()
    assert s["ctx"]["switch_rate_is_lower_bound"] is True
    assert any("하한" in n for n in s["notes"])


def test_timeline_text_global():
    _, tl = build_report(GLOBAL, gpu=1, mode="global", masked=True)
    lines = tl.splitlines()
    assert (
        "GPU 1" in lines[0] and "global" in lines[0] and "on-demand capture" in lines[0]
    )
    assert "[restore_save]" in tl and "[hold]" in tl
    assert max(len(ln) for ln in lines) <= 120
    assert "real-time" not in tl and "실시간" not in tl
    rows = [ln for ln in lines if "|" in ln and "=" in ln]
    assert len(rows) >= 4  # two contexts x two constructions


def test_timeline_text_launched_has_kernel_block():
    _, tl = build_report(LAUNCHED, gpu=1, mode="launched", masked=True)
    assert "[kernels]" in tl and "[hold]" not in tl


def test_timeline_note_when_nothing_to_draw(tmp_path):
    p = tmp_path / "e.sqlite"
    sqlite3.connect(p).close()
    _, tl = build_report(p, gpu=1, mode="global", masked=True)
    assert "N/A" in tl


def test_launched_without_kernel_table_is_null(tmp_path):
    p = tmp_path / "e.sqlite"
    sqlite3.connect(p).close()
    k = build_summary(p, gpu=1, mode="launched", masked=True)["kernel"]
    assert (
        k["count"] is None and k["pids"] is None and k["ambiguous_api_matches"] is None
    )


def _zoom_rows(tl, name):
    lines = tl.splitlines()
    i = next(n for n, ln in enumerate(lines) if ln.startswith(f"[{name} zoom]"))
    rows = []
    for ln in lines[i + 1 :]:
        if ln.startswith("[") or not ln.strip():
            break
        if "|" in ln:
            rows.append(ln.split("|")[1])
    return rows


def test_zoomed_blocks_alternate_on_global_fixture():
    _, tl = build_report(GLOBAL, gpu=1, mode="global", masked=True)
    assert "zoom: +" in tl and "1 cell = 50 µs" in tl
    assert tl.index("[restore_save zoom]") < tl.index("[restore_save]")  # zoom first
    rows = _zoom_rows(tl, "restore_save")
    assert len(rows) == 2 and all(len(r) == 100 for r in rows)
    for r in rows:
        assert "=" in r and " " in r
    assert rows[0] != rows[1]
    assert _zoom_rows(tl, "hold")


def test_zoomed_kernel_block_in_launched_mode():
    _, tl = build_report(LAUNCHED, gpu=1, mode="launched", masked=True)
    (row,) = _zoom_rows(tl, "kernels")
    assert "=" in row


def test_masked_only_gpu_timeline_says_masked():
    _, tl = build_report(GLOBAL, gpu=0, mode="global", masked=True)
    assert "masked" in tl and "no intervals" not in tl


def test_mixed_masked_header_line(monkeypatch):
    import gso.trace.report as r

    real = r.load_ctx_events

    def with_masked(path, gpu_id=None):
        ev = real(path, gpu_id=gpu_id)
        from dataclasses import replace

        first = next(e for e in ev if e.tag == 8)
        masked = [replace(first, pid=None, global_pid=1 << 48, ts_ns=first.ts_ns + 1)]
        return ev + masked

    monkeypatch.setattr(r, "load_ctx_events", with_masked)
    s, tl = build_report(GLOBAL, gpu=1, mode="global", masked=True)
    n = s["ctx"]["masked_restore_events"]
    assert n >= 1
    assert f"masked contexts not shown: {n} restore events" in tl


def _hand_built(path, events):
    """events: (timestamp_ns, pid or None, tag) on gpu 1."""
    c = sqlite3.connect(path)
    c.execute(
        "CREATE TABLE GPU_CONTEXT_SWITCH_EVENTS (timestamp INTEGER, gpuId INTEGER,"
        " contextId INTEGER, globalPid INTEGER, tag INTEGER, seqNo INTEGER)"
    )
    for i, (ts, pid, tag) in enumerate(events):
        gp = (1 << 48) if pid is None else pid << 24
        c.execute(
            "INSERT INTO GPU_CONTEXT_SWITCH_EVENTS VALUES (?,1,1,?,?,?)",
            (ts, gp, tag, i),
        )
    c.commit()
    c.close()


def test_zoom_is_clipped_to_the_capture_window(tmp_path):
    p = tmp_path / "c.sqlite"
    _hand_built(
        p, [(1_000_000, 100, 8), (3_000_000, 200, 8)]
    )  # w1 = 3 ms; anchor 2 ms before
    _, tl = build_report(p, gpu=1, mode="global", masked=True)
    rows = _zoom_rows(tl, "hold")
    assert rows and all(len(r) == 40 for r in rows)  # 2 ms / 50 us
    assert "+0.001 s .. +2.000 ms, 1 cell = 50 µs" in tl
    assert "+5 ms" not in tl


def test_zoom_anchor_at_or_after_window_end_is_na(tmp_path):
    p = tmp_path / "c.sqlite"
    _hand_built(p, [(5_000_000, 100, 8)])  # the only restore is at w1
    _, tl = build_report(p, gpu=1, mode="global", masked=True)
    zoom = tl[tl.index("[restore_save zoom]") : tl.index("[hold zoom]")]
    assert "N/A" in zoom and "|" not in zoom


def test_zoom_label_offset_is_relative_to_window_start(tmp_path):
    p = tmp_path / "c.sqlite"
    _hand_built(p, [(1_500_000_000, 100, 8), (1_520_000_000, 200, 8)])
    _, tl = build_report(p, gpu=1, mode="global", masked=True)
    assert "zoom: +1.500 s .. +5.000 ms, 1 cell = 50 µs" in tl


def test_container_mode_notes():
    s = build_summary(LAUNCHED, gpu=1, mode="container", masked=False)
    text = "\n".join(s["notes"])
    assert "직접 실행한 프로세스 주변" not in text
    assert "컨테이너 nsys 세션 캡처는 컨텍스트 전환을 기록하지 않습니다." in s["notes"]
