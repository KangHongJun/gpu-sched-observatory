"""GPU load for the PM sampling spike: tensor-core phase, then a no-tensor-core phase.

FP16 matmul runs on tensor cores; FP32 matmul with TF32 off runs on the FMA pipes.
If pm_probe works, "Tensor" is high in phase 1 and near 0 in phase 2 while "SM active"
stays high in both. Run as your normal user, in a second terminal.
"""

import sys
import time

import torch

PHASE_S = float(sys.argv[1]) if len(sys.argv) > 1 else 10.0
N = 2048


def phase(label: str, dtype: torch.dtype, tf32: bool) -> None:
    torch.backends.cuda.matmul.allow_tf32 = tf32
    a = torch.randn(N, N, device="cuda", dtype=dtype)
    b = torch.randn(N, N, device="cuda", dtype=dtype)
    torch.cuda.synchronize()
    print(f"{time.strftime('%H:%M:%S')} start {label}", flush=True)
    end = time.monotonic() + PHASE_S
    n = 0
    while time.monotonic() < end:
        a @ b
        n += 1
        if n % 20 == 0:
            torch.cuda.synchronize()
    torch.cuda.synchronize()
    print(f"{time.strftime('%H:%M:%S')} end   {label} ({n} matmuls)", flush=True)


print(f"{time.strftime('%H:%M:%S')} idle 3 s", flush=True)
time.sleep(3)
phase("FP16 (tensor cores)", torch.float16, tf32=False)
phase("FP32, TF32 off (no tensor cores)", torch.float32, tf32=False)
print(f"{time.strftime('%H:%M:%S')} done", flush=True)
