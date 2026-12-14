import json

import pytest

from gso import cli
from gso.live_report import (
    ReportError,
    build,
    detect_phases,
    load_records,
    to_html,
    to_text,
)

U = "GPU-aaaa"
S = 1_000_000_000


def rec(t_s, metric, value, pid=None, uuid=U, unit="%", quality="measured"):
    return {
        "ts_ns": int(t_s * S),
        "gpu_uuid": uuid,
        "metric": metric,
        "value": value,
        "unit": unit,
        "source": "dcgm" if metric.startswith("dcgm") else "nvml",
        "scope": "process" if pid is not None else "device",
        "quality": quality,
        "pid": pid,
        "context_id": None,
        "stream_id": None,
    }


def write(path, recs, tail=""):
    path.write_text("".join(json.dumps(r) + "\n" for r in recs) + tail)
    return path


def run_recs(t0, t1, step=1.0, mem=lambda t: 1000.0, pid_mem=None):
    out = []
    t = t0
    while t < t1:
        out.append(rec(t, "gpu.mem_used", mem(t), unit="MiB"))
        out.append(rec(t, "gpu.util", 50.0))
        out.append(rec(t, "dcgm.sm_active", 40.0))
        out.append(rec(t, "gpu.power", 100.0, unit="W"))
        if pid_mem:
            for pid, f in pid_mem.items():
                v = f(t)
                if v is not None:
                    out.append(rec(t, "proc.mem_used", v, pid=pid, unit="MiB"))
                    out.append(rec(t, "proc.sm_util", 30.0, pid=pid))
        t += step
    return out


# ---- load_records -----------------------------------------------------------------


def test_stitch_later_file_wins_from_its_start(tmp_path):
    a = write(tmp_path / "a.jsonl", [rec(t, "gpu.util", 10.0) for t in range(20)])
    b = write(tmp_path / "b.jsonl", [rec(t, "gpu.util", 90.0) for t in range(10, 30)])
    for order in ([a, b], [b, a]):  # order on the command line does not matter
        recs, info = load_records(order)
        vals = [(r.ts_ns // S, r.value) for r in recs]
        assert vals[:10] == [(t, 10.0) for t in range(10)]
        assert vals[10:] == [(t, 90.0) for t in range(10, 30)]
        assert info["files"] == 2 and info["bad_lines"] == 0


def test_partial_with_torn_line(tmp_path):
    p = write(
        tmp_path / "x.jsonl.partial", [rec(0, "gpu.util", 1.0)], tail='{"ts_ns": 12'
    )
    recs, info = load_records([p])
    assert len(recs) == 1 and info["bad_lines"] == 1


def test_empty_or_missing(tmp_path):
    with pytest.raises(ReportError):
        load_records([tmp_path / "none.jsonl"])
    with pytest.raises(ReportError):
        load_records([write(tmp_path / "e.jsonl", [])])


def test_several_gpus_need_uuid(tmp_path):
    p = write(
        tmp_path / "m.jsonl",
        [rec(0, "gpu.util", 1.0), rec(0, "gpu.util", 2.0, uuid="GPU-b")],
    )
    recs, _ = load_records([p])
    with pytest.raises(ReportError, match="GPU-b"):
        build(recs)
    r = build(recs, uuid="GPU-b")
    assert r["gpu_uuid"] == "GPU-b"


# ---- detect_phases --------------------------------------------------------------------


def test_phases_from_memory_steps():
    # 0-60 s at 1000 MiB, a 5 s blip, 60-130 s at 3000 MiB, then 130-200 s at 6000 MiB
    def mem(t):
        if 30 <= t < 35:
            return 1600.0  # blip shorter than the minimum: absorbed
        return 1000.0 if t < 60 else 3000.0 if t < 130 else 6000.0

    pts = [(float(t), mem(t)) for t in range(200)]
    ph = detect_phases(pts, 0.0, 199.0, quantum_mib=256, min_s=20)
    assert [(round(a), round(b)) for a, b in ph] == [(0, 60), (60, 130), (130, 199)]


def test_phases_without_memory():
    assert detect_phases([], 0.0, 10.0, quantum_mib=256, min_s=20) == [(0.0, 10.0)]


# ---- build ----------------------------------------------------------------------------


def test_build_active_window_phases_and_anonymous_processes(tmp_path):
    recs_raw = run_recs(
        0,
        200,
        mem=lambda t: 1000.0 if t < 100 else 5000.0,
        pid_mem={
            4242: lambda t: 800.0 if 20 <= t < 180 else None,
            777: lambda t: 3000.0 if 100 <= t < 180 else None,
        },
    )
    recs_raw.append(rec(50, "dcgm.tensor_active", None, quality="unsupported"))
    recs, _ = load_records([write(tmp_path / "r.jsonl", recs_raw)])
    r = build(recs)
    assert r["span_s"] == pytest.approx(199)
    assert r["active"]["start_s"] == pytest.approx(20) and r["active"][
        "end_s"
    ] == pytest.approx(179)
    assert r["active"]["means"]["dcgm.sm_active"] == pytest.approx(40.0)
    assert len(r["phases"]) == 2
    names = [p["name"] for p in r["processes"]]
    assert names == ["process A", "process B"]  # first-seen order, no PIDs
    assert "4242" not in json.dumps(r) and "777" not in json.dumps(r)
    ph2 = r["phases"][1]
    assert ph2["mem_max"] == 5000.0
    assert {p["name"]: p["mem_max"] for p in ph2["processes"]} == {
        "process A": 800.0,
        "process B": 3000.0,
    }
    assert r["na"]["dcgm.tensor_active"] == (1, 1)
    shown = build(recs, show_pids=True)
    assert [p["name"] for p in shown["processes"]] == ["pid 4242", "pid 777"]


def test_text_and_html(tmp_path):
    recs, info = load_records(
        [write(tmp_path / "r.jsonl", run_recs(0, 60, pid_mem={9: lambda t: 100.0}))]
    )
    r = build(recs)
    text = to_text(r, info)
    assert "active window" in text and "SM active" in text and "process A" in text
    assert "N/A" in text  # tensor active never measured
    page = to_html(r, info)
    assert (
        page.startswith("<!doctype html>") and "<title>gso live report</title>" in page
    )
    assert "process A" in page and '"pid 9"' not in page
    assert "</script>" in page and page.count("<script>") == 1
    assert "prefers-color-scheme:dark" in page


def test_report_ignores_tegra_only_metrics(tmp_path):
    recs_raw = run_recs(0, 60)
    for r in recs_raw:
        r["source"] = "tegra"
    for t in range(60):
        for metric, v, unit in (
            ("gpu.clock", 612.0, "MHz"),
            ("gpu.clock_pct", 60.0, "%"),
            ("gpu.temp_tj", 56.0, "C"),
            ("board.power", 4.5, "W"),
        ):
            r = rec(t, metric, v, unit=unit)
            r["source"] = "tegra"
            recs_raw.append(r)
    recs, info = load_records([write(tmp_path / "r.jsonl", recs_raw)])
    r = build(recs)
    text = to_text(r, info)
    assert "GPU util" in text or "util" in text.lower()
    assert "50" in text and "100" in text  # gpu.util and gpu.power means
    assert "Traceback" not in text
    assert "<title>" in to_html(r, info)


def test_html_escapes_untrusted_strings(tmp_path):
    recs, info = load_records([write(tmp_path / "r.jsonl", run_recs(0, 30, step=1.0))])
    r = build(recs)
    r["gpu_uuid"] = "<script>alert(1)</script>"
    page = to_html(r, info)
    assert "<script>alert(1)" not in page


# ---- CLI ------------------------------------------------------------------------------


def test_cli_report(tmp_path, capsys):
    p = write(tmp_path / "r.jsonl", run_recs(0, 60, pid_mem={9: lambda t: 100.0}))
    out = tmp_path / "rep.html"
    assert cli.main(["report", str(p), "--html", str(out)]) == 0
    assert "process A" in capsys.readouterr().out
    assert out.read_text().startswith("<!doctype html>")


def test_cli_report_errors(tmp_path, capsys):
    assert cli.main(["report", str(tmp_path / "none.jsonl")]) == 2
    assert "gso report:" in capsys.readouterr().err
    p = write(tmp_path / "r.jsonl", run_recs(0, 30))
    assert cli.main(["report", str(p), "--html", str(tmp_path / "no" / "x.html")]) == 3
