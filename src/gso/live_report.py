"""``gso report``: a summary (text, optional self-contained HTML) of ``gso live`` JSONL exports.

Several exports of one observation can be stitched together, e.g. after a restart. Files are
ordered by their first timestamp, and a file that starts later wins from that point on, so
the command-line order does not matter and overlapping samples are not counted twice.
``.partial`` files from an interrupted run are accepted; a torn line is skipped and counted.

Phases are estimated from steps in total device memory: the memory is rounded to
``quantum_mib`` and a level held for ``min_s`` or longer starts a phase. Shorter blips stay in
the phase before them. A workload's own phases (batch size, model) are not observable, so
this is labelled an estimate.

Processes are anonymized as "process A", "process B", ... in first-seen order unless
``show_pids`` is set: an export can contain other users' PIDs.
"""

from __future__ import annotations

import html
import itertools
import json
from collections import defaultdict
from datetime import datetime
from pathlib import Path

from gso.counters import CUPTI_METRIC, DCGM_METRIC
from gso.record import Record, from_json

PHASE_QUANTUM_MIB = 256
PHASE_MIN_S = 20.0
MAX_POINTS = 1200

# (metric, label, unit, decimals) shown as means over the active window and per phase
DEVICE_METRICS = (
    ("gpu.util", "GPU util (NVML)", "%", 0),
    ("dcgm.sm_active", "SM active", "%", 1),
    ("dcgm.sm_occupancy", "SM occupancy", "%", 1),
    ("dcgm.tensor_active", "tensor active", "%", 1),
    ("dcgm.dram_active", "DRAM active", "%", 1),
    ("gpu.dec_util", "NVDEC", "%", 0),
    ("gpu.enc_util", "NVENC", "%", 0),
    ("gpu.power", "power", "W", 0),
)


class ReportError(Exception):
    pass


# ------------------------------------------------------------------------------ loading


def _read(path: Path) -> tuple[list[Record], int]:
    recs, bad = [], 0
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                recs.append(from_json(line))
            except (ValueError, KeyError, TypeError):
                bad += 1
    return recs, bad


def load_records(paths) -> tuple[list[Record], dict]:
    parts = []
    bad = 0
    for p in paths:
        p = Path(p)
        if not p.is_file():
            raise ReportError(f"not a file: {p}")
        try:
            recs, b = _read(p)
        except OSError as e:
            raise ReportError(f"cannot read {p}: {e}") from e
        bad += b
        if recs:
            parts.append(recs)
    if not parts:
        raise ReportError("no records in the given files")
    parts.sort(key=lambda rs: min(r.ts_ns for r in rs))
    out: list[Record] = []
    for i, rs in enumerate(parts):
        nxt = min(r.ts_ns for r in parts[i + 1]) if i + 1 < len(parts) else None
        out.extend(r for r in rs if nxt is None or r.ts_ns < nxt)
    out.sort(key=lambda r: r.ts_ns)
    return out, {"files": len(paths), "records": len(out), "bad_lines": bad}


# ------------------------------------------------------------------------------ analysis


def detect_phases(
    mem_pts: list[tuple[float, float | None]],
    t0: float,
    t1: float,
    *,
    quantum_mib: float = PHASE_QUANTUM_MIB,
    min_s: float = PHASE_MIN_S,
) -> list[tuple[float, float]]:
    runs: list[list] = []
    for t, v in mem_pts:
        if v is None:
            continue
        q = round(v / quantum_mib)
        if runs and runs[-1][2] == q:
            runs[-1][1] = t
        else:
            runs.append([t, t, q])
    merged: list[list] = []
    for r in runs:
        if merged and (r[1] - r[0] < min_s or merged[-1][2] == r[2]):
            merged[-1][1] = r[1]
        else:
            merged.append(r)
    if len(merged) > 1 and merged[0][1] - merged[0][0] < min_s:
        merged[1][0] = merged[0][0]
        merged.pop(0)
    if not merged:
        return [(t0, t1)]
    out = []
    for i, (a, _, _) in enumerate(merged):
        end = merged[i + 1][0] if i + 1 < len(merged) else t1
        out.append((t0 if i == 0 else a, end))
    return out


def _vals(pts, a, b):
    return [v for t, v in pts if a <= t <= b and v is not None]


def _mean(pts, a, b):
    vs = _vals(pts, a, b)
    return sum(vs) / len(vs) if vs else None


def _max(pts, a, b):
    vs = _vals(pts, a, b)
    return max(vs) if vs else None


def _median_step(pts) -> float | None:
    ts = sorted({t for t, _ in pts})
    d = sorted(b - a for a, b in itertools.pairwise(ts))
    return d[len(d) // 2] if d else None


def build(
    recs: list[Record],
    *,
    uuid: str | None = None,
    show_pids: bool = False,
    quantum_mib: float = PHASE_QUANTUM_MIB,
    min_s: float = PHASE_MIN_S,
) -> dict:
    uuids = sorted({r.gpu_uuid for r in recs})
    if uuid is None:
        if len(uuids) != 1:
            raise ReportError(
                f"records from several GPUs, pick one with --uuid: {', '.join(uuids)}"
            )
        uuid = uuids[0]
    recs = [r for r in recs if r.gpu_uuid == uuid]
    if not recs:
        raise ReportError(f"no records for {uuid} (have: {', '.join(uuids)})")
    dev: dict[str, list] = defaultdict(list)
    proc: dict[str, dict[int, list]] = defaultdict(lambda: defaultdict(list))
    for r in recs:
        t = r.ts_ns / 1e9
        if r.pid is None:
            dev[r.metric].append((t, r.value))
        else:
            proc[r.metric][r.pid].append((t, r.value))
    t0, t1 = recs[0].ts_ns / 1e9, recs[-1].ts_ns / 1e9
    has_dcgm = any(m.startswith("dcgm.") for m in dev)
    has_cupti = any(m.startswith("cupti.") for m in dev)
    counters = "DCGM" if has_dcgm else "CUPTI" if has_cupti else "-"
    if counters == "CUPTI":
        for kind, cupti in CUPTI_METRIC.items():
            if cupti in dev:
                dev[DCGM_METRIC[kind]] = dev.pop(cupti)

    first: dict[int, float] = {}
    for by in proc.values():
        for pid, pts in by.items():
            first[pid] = min(first.get(pid, pts[0][0]), pts[0][0])
    order = sorted(first, key=lambda p: (first[p], p))

    def name(i: int, pid: int) -> str:
        if show_pids:
            return f"pid {pid}"
        return f"process {chr(65 + i)}" if i < 26 else f"process {i + 1}"

    label = {pid: name(i, pid) for i, pid in enumerate(order)}
    all_t = [t for by in proc.values() for pts in by.values() for t, _ in pts]
    a0, a1 = (min(all_t), max(all_t)) if all_t else (t0, t1)

    processes = []
    for pid in order:
        mem = proc.get("proc.mem_used", {}).get(pid, [])
        sm = proc.get("proc.sm_util", {}).get(pid, [])
        ts = [t for by in proc.values() for t, _ in by.get(pid, [])]
        processes.append(
            {
                "name": label[pid],
                "first_s": min(ts) - t0,
                "last_s": max(ts) - t0,
                "mem_max": _max(mem, t0, t1),
                "sm_mean": _mean(sm, t0, t1),
            }
        )

    phases = []
    for i, (a, b) in enumerate(
        detect_phases(
            dev.get("gpu.mem_used", []), t0, t1, quantum_mib=quantum_mib, min_s=min_s
        )
    ):
        b_in = b if b == t1 else b - 1e-9  # a boundary sample belongs to the next phase
        entry = {
            "start_s": a - t0,
            "end_s": b - t0,
            "mem_max": _max(dev.get("gpu.mem_used", []), a, b_in),
            "temp_max": _max(dev.get("gpu.temp", []), a, b_in),
            "means": {m: _mean(dev.get(m, []), a, b_in) for m, *_ in DEVICE_METRICS},
            "processes": [],
        }
        for pid in order:
            mm = _max(proc.get("proc.mem_used", {}).get(pid, []), a, b_in)
            if mm is not None:
                entry["processes"].append(
                    {
                        "name": label[pid],
                        "mem_max": mm,
                        "sm_mean": _mean(
                            proc.get("proc.sm_util", {}).get(pid, []), a, b_in
                        ),
                    }
                )
        phases.append(entry)

    na = {}
    for metric, pts in dev.items():
        na[metric] = (sum(1 for _, v in pts if v is None), len(pts))
    for metric, by in proc.items():
        na[metric] = (
            sum(1 for pts in by.values() for _, v in pts if v is None),
            sum(len(pts) for pts in by.values()),
        )

    steps = {
        src: _median_step(
            [p for m, pts in dev.items() if m.startswith(src) for p in pts]
        )
        for src in ("gpu.", "dcgm.")
    }
    charts = _charts(dev, proc, order, label, t0, t1, counters)
    return {
        "gpu_uuid": uuid,
        "start_ns": recs[0].ts_ns,
        "end_ns": recs[-1].ts_ns,
        "span_s": t1 - t0,
        "counters": counters,
        "interval_s": {"nvml": steps["gpu."], "dcgm": steps["dcgm."]},
        "active": {
            "start_s": a0 - t0,
            "end_s": a1 - t0,
            "means": {m: _mean(dev.get(m, []), a0, a1) for m, *_ in DEVICE_METRICS},
            "mem_max": _max(dev.get("gpu.mem_used", []), t0, t1),
            "temp_max": _max(dev.get("gpu.temp", []), t0, t1),
        },
        "processes": processes,
        "phases": phases,
        "na": na,
        "charts": charts,
        "show_pids": show_pids,
    }


def _downsample(pts, t0, t1, agg="mean"):
    if not pts:
        return []
    span = max(t1 - t0, 1e-9)
    nb = min(MAX_POINTS, len(pts))
    buckets: dict[int, list] = defaultdict(list)
    for t, v in pts:
        buckets[min(nb - 1, int((t - t0) / span * nb))].append((t, v))
    out = []
    for b in sorted(buckets):
        ts = [t for t, _ in buckets[b]]
        vs = [v for _, v in buckets[b] if v is not None]
        tm = round(sum(ts) / len(ts) - t0, 2)
        if not vs:
            out.append([tm, None])
        else:
            out.append([tm, round(max(vs) if agg == "max" else sum(vs) / len(vs), 2)])
    return out


def _charts(dev, proc, order, label, t0, t1, counters="DCGM") -> list[dict]:
    def plines(metric, agg="mean"):
        return [
            {"name": label[pid], "data": _downsample(pts, t0, t1, agg)}
            for pid in order
            if (pts := proc.get(metric, {}).get(pid))
        ]

    def dline(metric, name, agg="mean"):
        pts = dev.get(metric)
        return [{"name": name, "data": _downsample(pts, t0, t1, agg)}] if pts else []

    charts = [
        ("Device memory per process", "MiB", 0, plines("proc.mem_used", "max"), None),
        (
            "SM util per process (NVML, mean over the sample period)",
            "%",
            0,
            plines("proc.sm_util"),
            100,
        ),
        (
            f"Device activity ({'CUPTI' if counters == 'CUPTI' else 'DCGM'}) and NVML util",
            "%",
            1,
            dline("dcgm.sm_active", "SM active")
            + dline("dcgm.tensor_active", "tensor active")
            + dline("dcgm.dram_active", "DRAM active")
            + dline("gpu.util", "GPU util (NVML)"),
            100,
        ),
        (
            "Video engines",
            "%",
            0,
            dline("gpu.dec_util", "NVDEC") + dline("gpu.enc_util", "NVENC"),
            100,
        ),
        ("Power", "W", 0, dline("gpu.power", "power"), None),
        ("Temperature", "°C", 0, dline("gpu.temp", "temperature", "max"), None),
    ]
    return [
        {"title": t, "unit": u, "nd": nd, "lines": lines[:4], "ymax": ymax}
        for t, u, nd, lines, ymax in charts
        if lines
    ]


# ------------------------------------------------------------------------------ output


def _f(v, nd=1, unit=""):
    return "N/A" if v is None else f"{v:,.{nd}f}{unit}"


def _when(ns: int) -> str:
    return (
        datetime.fromtimestamp(ns / 1e9).astimezone().strftime("%Y-%m-%d %H:%M:%S %z")
    )


def _mins(s: float) -> str:
    return f"{s / 60:.1f} min"


def to_text(r: dict, info: dict) -> str:
    act = r["active"]
    iv = r["interval_s"]
    lines = [
        f"gso live report: {r['gpu_uuid']}",
        (
            f"observed {_mins(r['span_s'])}: {_when(r['start_ns'])} .. {_when(r['end_ns'])}; "
            f"sample interval NVML {_f(iv['nvml'], 2, ' s')}, DCGM {_f(iv['dcgm'], 2, ' s')}"
        ),
        f"{info['records']} records from {info['files']} file(s)"
        + (
            f", {info['bad_lines']} unreadable line(s) skipped"
            if info["bad_lines"]
            else ""
        ),
        f"counters: {r['counters']}",
        "",
        f"active window (a process was seen): +{_mins(act['start_s'])} .. +{_mins(act['end_s'])}",
    ]
    for m, lbl, unit, nd in DEVICE_METRICS:
        lines.append(f"  {lbl:<16} mean {_f(act['means'][m], nd, ' ' + unit)}")
    lines.append(f"  {'device memory':<16} max  {_f(act['mem_max'], 0, ' MiB')}")
    lines.append(f"  {'temperature':<16} max  {_f(act['temp_max'], 0, ' °C')}")
    lines.append("")
    lines.append(
        "processes"
        + ("" if r["show_pids"] else " (anonymized; --show-pids shows PIDs)")
        + ":"
    )
    if not r["processes"]:
        lines.append("  none seen")
    for p in r["processes"]:
        lines.append(
            f"  {p['name']:<12} +{_mins(p['first_s'])} .. +{_mins(p['last_s'])}, "
            f"memory max {_f(p['mem_max'], 0, ' MiB')}, SM util mean {_f(p['sm_mean'], 0, ' %')}"
        )
    lines.append("")
    lines.append(
        "phases (estimated from steps in device memory; the workload's own phases are not "
        "observable):"
    )
    head = (
        f"  {'#':>2} {'window':<17} {'mem MiB':>8} {'util':>5} {'SM':>6} {'tensor':>6} "
        f"{'DRAM':>6} {'NVDEC':>5} {'W':>5}  processes (mem max, SM mean)"
    )
    lines.append(head)
    for i, ph in enumerate(r["phases"], 1):
        mm = ph["means"]
        procs = (
            "; ".join(
                f"{p['name']} {_f(p['mem_max'], 0)} MiB {_f(p['sm_mean'], 0, '%')}"
                for p in ph["processes"]
            )
            or "-"
        )
        win = f"{ph['start_s'] / 60:.1f}-{ph['end_s'] / 60:.1f} min"
        lines.append(
            f"  {i:>2} {win:<17} {_f(ph['mem_max'], 0):>8} {_f(mm['gpu.util'], 0):>5} "
            f"{_f(mm['dcgm.sm_active']):>6} {_f(mm['dcgm.tensor_active']):>6} "
            f"{_f(mm['dcgm.dram_active']):>6} {_f(mm['gpu.dec_util'], 0):>5} "
            f"{_f(mm['gpu.power'], 0):>5}  {procs}"
        )
    na = [f"{k} {n}/{t}" for k, (n, t) in sorted(r["na"].items()) if n]
    lines.append("")
    lines.append("N/A samples: " + (", ".join(na) if na else "none"))
    lines.append(
        "note: DCGM values are for the whole device and cannot be split by process; NVML "
        "per-process SM util is sampled and can read low for short kernels."
    )
    return "\n".join(lines) + "\n"


def to_html(r: dict, info: dict) -> str:
    e = html.escape
    act = r["active"]
    tiles = [
        (
            "observed",
            _mins(r["span_s"]),
            f"{_when(r['start_ns'])} .. {_when(r['end_ns'])[11:]}",
        ),
        (
            "active window",
            _mins(act["end_s"] - act["start_s"]),
            "means below are over this window",
        ),
    ]
    for m, lbl, unit, nd in DEVICE_METRICS:
        if r["na"].get(m, (0, 0))[1]:
            tiles.append((f"{lbl} mean", _f(act["means"][m], nd, " " + unit), m))
    tiles.append(("device memory max", _f(act["mem_max"], 0, " MiB"), "gpu.mem_used"))
    tiles_html = "".join(
        f'<div class="tile"><div class="tl">{e(a)}</div><div class="tv">{e(b)}</div>'
        f'<div class="ts">{e(c)}</div></div>'
        for a, b, c in tiles
    )
    rows = []
    for i, ph in enumerate(r["phases"], 1):
        mm = ph["means"]
        procs = (
            "<br>".join(
                f"{e(p['name'])}: {_f(p['mem_max'], 0)} MiB · SM {_f(p['sm_mean'], 0, ' %')}"
                for p in ph["processes"]
            )
            or "-"
        )
        cells = "".join(
            f"<td class=num>{_f(mm[m], nd)}</td>" for m, _, _, nd in DEVICE_METRICS
        )
        rows.append(
            f"<tr><td>{i}</td><td>{ph['start_s'] / 60:.1f}–{ph['end_s'] / 60:.1f} min<br>"
            f"<span class=mut>{ph['end_s'] - ph['start_s']:.0f} s</span></td>"
            f"<td class=num>{_f(ph['mem_max'], 0)}</td><td>{procs}</td>{cells}"
            f"<td class=num>{_f(ph['temp_max'], 0)}</td></tr>"
        )
    heads = "".join(
        f"<th class=num>{e(lbl)}<br>{e(unit)}</th>"
        for _, lbl, unit, _ in DEVICE_METRICS
    )
    na = [f"{e(k)}: {n}/{t}" for k, (n, t) in sorted(r["na"].items()) if n]
    iv = r["interval_s"]
    sub = (
        f"{e(r['gpu_uuid'])} · gso live (NVML {_f(iv['nvml'], 2, ' s')}, DCGM "
        f"{_f(iv['dcgm'], 2, ' s')}) · {len(r['processes'])} process(es)"
        + ("" if r["show_pids"] else ", anonymized")
        + " · dashed lines = estimated phase boundaries"
    )
    payload = {
        "charts": r["charts"],
        "phases": [[p["start_s"], p["end_s"]] for p in r["phases"]],
        "span": r["span_s"],
    }
    data = json.dumps(payload, ensure_ascii=False, allow_nan=False).replace(
        "</", "<\\/"
    )
    return (
        _TEMPLATE.replace("{{SUB}}", sub)
        .replace("{{TILES}}", tiles_html)
        .replace("{{HEADS}}", heads)
        .replace("{{ROWS}}", "".join(rows))
        .replace("{{NA}}", ", ".join(na) if na else "none")
        .replace("{{BAD}}", str(info["bad_lines"]))
        .replace("{{DATA}}", data)
    )


_TEMPLATE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>gso live report</title>
<style>
:root{--surface-0:#f4f4f2;--surface-1:#fcfcfb;--text-primary:#0b0b0b;--text-secondary:#52514e;--text-muted:#77766f;
--grid:#e6e5e0;--axis:#c9c8c1;--band:rgba(42,120,214,.06);--band-line:#d7d6cf;
--series-1:#2a78d6;--series-2:#eb6834;--series-3:#1baf7a;--series-4:#eda100;--other:#9a9991}
@media (prefers-color-scheme:dark){:root:not([data-theme="light"]){--surface-0:#121211;--surface-1:#1a1a19;--text-primary:#f0efec;
--text-secondary:#c3c2b7;--text-muted:#94938a;--grid:#2c2c2a;--axis:#45453f;--band:rgba(57,135,229,.08);--band-line:#3a3a36;
--series-1:#3987e5;--series-2:#d95926;--series-3:#199e70;--series-4:#c98500;--other:#77766f}}
:root[data-theme="dark"]{--surface-0:#121211;--surface-1:#1a1a19;--text-primary:#f0efec;--text-secondary:#c3c2b7;--text-muted:#94938a;
--grid:#2c2c2a;--axis:#45453f;--band:rgba(57,135,229,.08);--band-line:#3a3a36;--series-1:#3987e5;--series-2:#d95926;--series-3:#199e70;--series-4:#c98500;--other:#77766f}
*{box-sizing:border-box}
body{margin:0;background:var(--surface-0);color:var(--text-primary);font:14px/1.5 system-ui,-apple-system,"Noto Sans KR",sans-serif}
main{max-width:1100px;margin:0 auto;padding:24px 16px 48px}
h1{font-size:22px;margin:0 0 4px}h2{font-size:16px;margin:32px 0 8px}
.sub{color:var(--text-secondary);margin:0 0 20px;overflow-wrap:anywhere}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(160px,1fr));gap:8px}
.tile{background:var(--surface-1);border:1px solid var(--grid);border-radius:8px;padding:12px}
.tl{color:var(--text-secondary);font-size:12px}.tv{font-size:22px;font-weight:600;font-variant-numeric:tabular-nums}.ts{color:var(--text-muted);font-size:12px}
.card{background:var(--surface-1);border:1px solid var(--grid);border-radius:8px;padding:12px 12px 4px;margin-top:10px;position:relative}
.ct{font-weight:600;font-size:13px}.legend{display:flex;flex-wrap:wrap;gap:4px 14px;font-size:12px;color:var(--text-secondary);margin:4px 0}
.sw{display:inline-block;width:14px;height:3px;border-radius:2px;vertical-align:middle;margin-right:5px}
svg{display:block;width:100%;height:auto;overflow:visible}
.tip{position:absolute;pointer-events:none;background:var(--surface-1);border:1px solid var(--axis);border-radius:6px;padding:6px 8px;font-size:12px;
box-shadow:0 2px 8px rgba(0,0,0,.12);display:none;white-space:nowrap;z-index:2}
.tip b{font-weight:600}.tip .row{display:flex;gap:8px;justify-content:space-between}
.tablewrap{overflow-x:auto;background:var(--surface-1);border:1px solid var(--grid);border-radius:8px}
table{border-collapse:collapse;width:100%;font-size:12.5px}th,td{padding:7px 8px;border-bottom:1px solid var(--grid);text-align:left;vertical-align:top}
th{color:var(--text-secondary);font-weight:600;white-space:nowrap}td.num,th.num{text-align:right;font-variant-numeric:tabular-nums}
.mut{color:var(--text-muted)}ul{padding-left:18px;color:var(--text-secondary)}li{margin:3px 0}
</style></head><body><main>
<h1>gso live report</h1>
<p class="sub">{{SUB}}</p>
<div class="tiles">{{TILES}}</div>
<h2>Over time</h2>
<div id="charts"></div>
<h2>Phases</h2>
<p class="sub" style="margin-bottom:8px">A phase starts where total device memory moves to a new level and holds it. The workload's own phases (batch size, model) are not observable, so phases are an estimate.</p>
<div class="tablewrap"><table>
<thead><tr><th>#</th><th>window</th><th class=num>device memory<br>max MiB</th><th>processes (memory max · SM mean)</th>{{HEADS}}<th class=num>max<br>°C</th></tr></thead>
<tbody>{{ROWS}}</tbody></table></div>
<h2>Reading it</h2>
<ul>
<li>DCGM values (SM active, SM occupancy, tensor active, DRAM active) are for the whole device and cannot be split by process.</li>
<li>Per-process SM util comes from NVML samples and can read low when kernels are short. A missing value is N/A, never 0.</li>
<li>NVDEC and NVENC are separate video engines, not SM work.</li>
<li>N/A samples: {{NA}}. Unreadable input lines skipped: {{BAD}}.</li>
</ul>
</main>
<script>
const P={{DATA}};
const COLORS=["--series-1","--series-2","--series-3","--series-4"];
const W=1060,H=190,ML=48,MR=12,MT=8,MB=24;
const NS="http://www.w3.org/2000/svg";
function el(t,a,p){const n=document.createElementNS(NS,t);for(const k in a)n.setAttribute(k,a[k]);if(p)p.appendChild(n);return n}
function niceMax(v){if(v<=0)return 1;const e=Math.pow(10,Math.floor(Math.log10(v)));const f=v/e;return (f<=1?1:f<=2?2:f<=5?5:10)*e}
function fmtT(s){const m=Math.floor(s/60),r=Math.round(s%60);return m+":"+String(r).padStart(2,"0")}
const root=document.getElementById("charts");
P.charts.forEach(c=>{
  const card=document.createElement("div");card.className="card";root.appendChild(card);
  const t=document.createElement("div");t.className="ct";t.textContent=c.title+" ("+c.unit+")";card.appendChild(t);
  if(c.lines.length>1){const lg=document.createElement("div");lg.className="legend";c.lines.forEach((l,i)=>{const s=document.createElement("span");
    const sw=document.createElement("span");sw.className="sw";sw.style.background="var("+(COLORS[i]||"--other")+")";s.appendChild(sw);s.appendChild(document.createTextNode(l.name));lg.appendChild(s)});card.appendChild(lg)}
  let ymax=c.ymax;if(ymax==null){let mx=0;c.lines.forEach(l=>l.data.forEach(d=>{if(d[1]!=null&&d[1]>mx)mx=d[1]}));ymax=niceMax(mx*1.05)}
  const svg=el("svg",{viewBox:`0 0 ${W} ${H}`,role:"img","aria-label":c.title},card);
  const x=s=>ML+(W-ML-MR)*s/Math.max(P.span,1e-9), y=v=>MT+(H-MT-MB)*(1-v/ymax);
  P.phases.forEach((p,i)=>{if(i%2===1)el("rect",{x:x(p[0]),y:MT,width:Math.max(0,x(p[1])-x(p[0])),height:H-MT-MB,fill:"var(--band)"},svg);
    if(i>0)el("line",{x1:x(p[0]),x2:x(p[0]),y1:MT,y2:H-MB,stroke:"var(--band-line)","stroke-width":1,"stroke-dasharray":"3 3"},svg)});
  for(let k=0;k<=4;k++){const v=ymax*k/4;el("line",{x1:ML,x2:W-MR,y1:y(v),y2:y(v),stroke:k?"var(--grid)":"var(--axis)","stroke-width":1},svg);
    const tx=el("text",{x:ML-6,y:y(v)+4,"text-anchor":"end","font-size":11,fill:"var(--text-muted)"},svg);tx.textContent=Math.round(v).toLocaleString()}
  const nt=6;for(let k=0;k<=nt;k++){const s=P.span*k/nt;const tx=el("text",{x:x(s),y:H-6,"text-anchor":k===0?"start":k===nt?"end":"middle","font-size":11,fill:"var(--text-muted)"},svg);tx.textContent=fmtT(s)}
  c.lines.forEach((l,i)=>{let d="",pen=false;l.data.forEach(p=>{if(p[1]==null){pen=false;return}d+=(pen?"L":"M")+x(p[0]).toFixed(1)+","+y(p[1]).toFixed(1);pen=true});
    el("path",{d,fill:"none",stroke:"var("+(COLORS[i]||"--other")+")","stroke-width":2,"stroke-linejoin":"round","stroke-linecap":"round"},svg)});
  const hair=el("line",{y1:MT,y2:H-MB,stroke:"var(--text-muted)","stroke-width":1,visibility:"hidden"},svg);
  const dots=c.lines.map((l,i)=>el("circle",{r:4,fill:"var("+(COLORS[i]||"--other")+")",stroke:"var(--surface-1)","stroke-width":2,visibility:"hidden"},svg));
  const tip=document.createElement("div");tip.className="tip";card.appendChild(tip);
  const hit=el("rect",{x:ML,y:MT,width:W-ML-MR,height:H-MT-MB,fill:"transparent"},svg);
  function near(arr,s){let lo=0,hi=arr.length-1;while(hi-lo>1){const m=(lo+hi)>>1;if(arr[m][0]<s)lo=m;else hi=m}return Math.abs(arr[lo][0]-s)<=Math.abs(arr[hi][0]-s)?arr[lo]:arr[hi]}
  hit.addEventListener("pointermove",ev=>{const r=svg.getBoundingClientRect();const sx=(ev.clientX-r.left)/r.width*W;const s=Math.min(P.span,Math.max(0,(sx-ML)/(W-ML-MR)*P.span));
    hair.setAttribute("x1",x(s));hair.setAttribute("x2",x(s));hair.setAttribute("visibility","visible");
    while(tip.firstChild)tip.removeChild(tip.firstChild);const hd=document.createElement("b");hd.textContent=fmtT(s);tip.appendChild(hd);
    c.lines.forEach((l,i)=>{if(!l.data.length)return;const p=near(l.data,s);const row=document.createElement("div");row.className="row";
      const a=document.createElement("span");const sw=document.createElement("span");sw.className="sw";sw.style.background="var("+(COLORS[i]||"--other")+")";a.appendChild(sw);a.appendChild(document.createTextNode(l.name));
      const b=document.createElement("span");b.textContent=p[1]==null?"N/A":p[1].toLocaleString(undefined,{maximumFractionDigits:c.nd})+" "+c.unit;row.appendChild(a);row.appendChild(b);tip.appendChild(row);
      if(p[1]!=null){dots[i].setAttribute("cx",x(p[0]));dots[i].setAttribute("cy",y(p[1]));dots[i].setAttribute("visibility","visible")}else dots[i].setAttribute("visibility","hidden")});
    tip.style.display="block";const cr=card.getBoundingClientRect();let left=ev.clientX-cr.left+14;if(left+tip.offsetWidth>cr.width)left=ev.clientX-cr.left-tip.offsetWidth-14;
    tip.style.left=left+"px";tip.style.top=(ev.clientY-cr.top-10)+"px"});
  hit.addEventListener("pointerleave",()=>{hair.setAttribute("visibility","hidden");dots.forEach(d=>d.setAttribute("visibility","hidden"));tip.style.display="none"});
});
</script></body></html>
"""
