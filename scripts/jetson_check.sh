#!/usr/bin/env bash
# Read-only check of gso on a Jetson Orin. No sudo.
#   bash scripts/jetson_check.sh
#   GSO="uv run gso" bash scripts/jetson_check.sh
set -u

GSO=${GSO:-gso}
OUT="${TMPDIR:-/tmp}/gso-jetson.jsonl"

echo "== board =="
uname -m
tr -d '\0' </proc/device-tree/model 2>/dev/null || echo "(no device-tree model)"
echo

echo "== gso doctor =="
$GSO doctor
echo

LOAD_PID=""
if python3 -c "import torch; assert torch.cuda.is_available()" >/dev/null 2>&1; then
    echo "== starting a CUDA load (about 12 s) =="
    python3 - <<'PY' &
import time
import torch

a = torch.randn(4096, 4096, device="cuda", dtype=torch.half)
end = time.time() + 12
while time.time() < end:
    for _ in range(20):
        a @ a
    torch.cuda.synchronize()
PY
    LOAD_PID=$!
    sleep 2
else
    echo "== torch with CUDA not found =="
    echo "Start any CUDA program now (it will be observed for 10 s)."
    sleep 3
fi

echo "== gso live --headless =="
rm -f "$OUT"
timeout 20 $GSO live --headless --duration 10 --export "$OUT"
echo "exit code: $?"

if [ -n "$LOAD_PID" ]; then
    wait "$LOAD_PID" 2>/dev/null
fi
echo

echo "== summary =="
python3 - "$OUT" <<'PY'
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
    sys.exit(0)
for (src, metric), n in sorted(counts.items(), key=lambda kv: (str(kv[0][0]), str(kv[0][1]))):
    print(f"{src}\t{metric}\t{n}")
for m in ("gpu.util", "gpu.clock", "gpu.power"):
    v = vals.get(m)
    print(f"{m}: min {min(v)} max {max(v)}" if v else f"{m}: no values")
PY
echo "exported: $OUT"
