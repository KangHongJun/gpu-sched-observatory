#!/usr/bin/env bash
# Build pm_probe on the Jetson against its own CUDA/CUPTI (JetPack 6.2: CUDA 12.6).
set -eu
cd "$(dirname "$0")"
CUDA=${CUDA:-/usr/local/cuda}

hdr=$(find "$CUDA"/ "$CUDA"/extras/CUPTI/ -name cupti_pmsampling.h 2>/dev/null | head -1 || true)
if [ -z "$hdr" ]; then
    echo "cupti_pmsampling.h not found under $CUDA: this CUPTI has no PM sampling API (needs CUDA 12.6+)."
    echo "Installed CUPTI headers:"; find "$CUDA"/ -name 'cupti*.h' 2>/dev/null | head
    exit 1
fi
inc=$(dirname "$hdr")
lib=$(dirname "$(find "$CUDA"/ "$CUDA"/extras/CUPTI/ -name 'libcupti.so*' 2>/dev/null | head -1)")
stubs=""
[ -d "$CUDA/lib64/stubs" ] && stubs="-L$CUDA/lib64/stubs"
echo "CUPTI include: $inc"
echo "CUPTI lib:     $lib"

g++ -O2 -std=c++17 pm_probe.cpp -o pm_probe \
    -I"$CUDA/include" -I"$inc" -L"$lib" $stubs -Wl,-rpath,"$lib" -lcupti -lcuda
echo "built ./pm_probe"
