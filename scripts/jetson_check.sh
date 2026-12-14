#!/usr/bin/env bash
# Check of gso on a Jetson Orin. Builds the CUPTI helper; needs a cached sudo password
# (the script runs `sudo -v`).
#   bash scripts/jetson_check.sh
#   GSO="uv run gso" bash scripts/jetson_check.sh
set -u

GSO=${GSO:-gso}
OUT="${TMPDIR:-/tmp}/gso-jetson.jsonl"
READY="${TMPDIR:-/tmp}/gso-jetson-load.ready"
PHASES="${TMPDIR:-/tmp}/gso-jetson-phases.txt"
LOGS="${TMPDIR:-/tmp}/gso-jetson-logs.txt"

echo "== board =="
uname -m
{ tr -d '\0' </proc/device-tree/model; } 2>/dev/null || echo "(no device-tree model)"
echo

rm -f "$LOGS"
echo "== gso cupti build =="
$GSO cupti build 2>&1 | tee -a "$LOGS"
[ "${PIPESTATUS[0]}" -eq 0 ] || echo "WARNING: gso cupti build failed; the CUPTI check below will likely fail"
echo

echo "== helper without sudo (expect 3 = no permission) =="
"$HOME/.local/share/gso/bin/gso-pmsample" --device 0 --seconds 2 >/dev/null 2>&1
rc=$?
echo "gso-pmsample exit code: $rc (expect 3 (no permission))"
[ "$rc" -eq 4 ] && echo "WARNING: exit 4 means PM sampling is not available on this board/CUDA"
echo

echo "== sudo -v (for the CUPTI helper) =="
sudo -v || echo "WARNING: sudo -v failed; the CUPTI helper may not be allowed to run"
echo

echo "== gso doctor =="
$GSO doctor 2>&1 | tee -a "$LOGS"
echo

LOAD_PID=""
if python3 -c "import torch; assert torch.cuda.is_available()" >/dev/null 2>&1; then
    echo "== starting a CUDA load (waits for CUDA init, then 10 s FP16 and 10 s FP32) =="
    rm -f "$READY" "$PHASES"
    READY="$READY" PHASES="$PHASES" python3 - <<'PY' &
import os
import time

import torch

a = torch.randn(4096, 4096, device="cuda", dtype=torch.half)
for _ in range(20):
    a @ a
torch.cuda.synchronize()
open(os.environ["READY"], "w").close()


def phase(name, x, seconds=10):
    start = time.time()
    while time.time() - start < seconds:
        for _ in range(20):
            x @ x
        torch.cuda.synchronize()
    with open(os.environ["PHASES"], "a") as f:
        f.write(f"{name} {start} {time.time()}\n")


phase("fp16", a)
torch.backends.cuda.matmul.allow_tf32 = False
b = torch.randn(4096, 4096, device="cuda", dtype=torch.float32)
phase("fp32", b)
PY
    LOAD_PID=$!
    waited=0
    while [ ! -e "$READY" ] && [ "$waited" -lt 60 ]; do
        sleep 1
        waited=$((waited + 1))
    done
    if [ ! -e "$READY" ]; then
        echo "The CUDA load did not become ready within 60 s; the result below may show no load."
    fi
else
    echo "== torch with CUDA not found =="
    echo "Start any CUDA program now (it will be observed for 30 s)."
    sleep 3
fi

echo "== gso live --headless =="
rm -f "$OUT"
timeout 40 $GSO live --headless --duration 30 --export "$OUT" 2>&1 | tee -a "$LOGS"
echo "exit code: ${PIPESTATUS[0]}"

if [ -n "$LOAD_PID" ]; then
    wait "$LOAD_PID" 2>/dev/null
fi
echo

echo "== summary =="
python3 - "$OUT" "$PHASES" "$LOAD_PID" "$LOGS" <<'PY'
import collections
import json
import sys

path = sys.argv[1]
counts = collections.Counter()
vals = collections.defaultdict(list)
try:
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            counts[(r.get("source"), r.get("metric"))] += 1
            if r.get("value") is not None:
                vals[r.get("metric")].append(r["value"])
except OSError as e:
    print("cannot read export:", e)
    print(f"cupti check: FAIL (cannot read export: {e})")
    sys.exit(0)
for (src, metric), n in sorted(counts.items(), key=lambda kv: (str(kv[0][0]), str(kv[0][1]))):
    print(f"{src}\t{metric}\t{n}")
for m in ("gpu.util", "gpu.clock", "gpu.power"):
    v = vals.get(m)
    print(f"{m}: min {min(v)} max {max(v)}" if v else f"{m}: no values")

# Per-phase check of the CUPTI counters.
phases = {}
if sys.argv[3]:
    try:
        with open(sys.argv[2]) as f:
            for line in f:
                parts = line.split()
                if len(parts) == 3:
                    phases[parts[0]] = (float(parts[1]), float(parts[2]))
    except OSError:
        pass
series = collections.defaultdict(list)
try:
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            m = r.get("metric")
            if m in ("cupti.sm_active", "cupti.tensor_active") and r.get("value") is not None:
                series[m].append((r.get("ts_ns", 0) / 1e9, r["value"]))
except OSError:
    pass


def mean_in(metric, lo, hi):
    v = [x for t, x in series[metric] if isinstance(t, (int, float)) and lo <= t <= hi]
    return sum(v) / len(v) if v else None


def fmt(x):
    return "no rows" if x is None else f"{x:.1f}"


print()
ok = True
if not any(series.values()):
    print("FAIL: no cupti.sm_active / cupti.tensor_active rows in the export")
    ok = False
elif not phases:
    print("FAIL: no phase times recorded (no CUDA load ran), cannot check per phase")
    ok = False
else:
    for name in ("fp16", "fp32"):
        if name not in phases:
            print(f"{name}: FAIL, phase did not finish")
            ok = False
            continue
        lo, hi = phases[name]
        # A row is stamped when gso reads it and covers the interval before
        # it, so the first rows of a phase still hold the previous phase.
        # Skip the edges: 2 s at the start, 0.5 s at the end.
        lo, hi = lo + 2.0, hi - 0.5
        sm = mean_in("cupti.sm_active", lo, hi)
        tc = mean_in("cupti.tensor_active", lo, hi)
        print(f"{name}: mean cupti.sm_active {fmt(sm)}  mean cupti.tensor_active {fmt(tc)}")
        if sm is None or tc is None:
            print(f"  FAIL: no cupti rows in the {name} phase")
            ok = False
            continue
        if sm <= 50:
            print("  FAIL: SM active should be > 50")
            ok = False
        if name == "fp16" and tc <= 20:
            print("  FAIL: FP16 tensor active should be > 20")
            ok = False
        if name == "fp32" and tc >= 5:
            print("  FAIL: FP32 tensor active should be < 5")
            ok = False
try:
    with open(sys.argv[4]) as f:
        if "Traceback" in f.read():
            print("FAIL: Traceback in the logs")
            ok = False
        else:
            print("no Traceback in the logs")
except OSError:
    pass
print("cupti check:", "PASS" if ok else "FAIL")
PY
echo "exported: $OUT"

