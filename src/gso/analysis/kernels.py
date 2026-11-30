"""Kernel time breakdown: where GPU time goes, by kernel kind and math precision.

The category and precision are read from kernel names only (no counters), so they are
estimates. The rules are ordered substring checks against the demangled name in lower case;
the first match wins. A name no rule matches is ``other`` / ``unknown``, never guessed.

Shares are of summed kernel time (sum of ``end - start``), which can exceed wall time when
kernels overlap on several streams. ``gpu`` describes wall time instead: the union of
kernel and memory-op intervals between the first start and the last end.
"""

from __future__ import annotations

import itertools
import re
from collections.abc import Iterable, Sequence

from gso.analysis.intervals import _merge, summarize_ns
from gso.trace.nsys_sqlite import KernelInterval, MemOp

CATEGORIES = (
    "attention",
    "gemm",
    "conv",
    "norm",
    "softmax",
    "reduce",
    "copy/layout",
    "elementwise",
    "other",
)
MATRIX = ("attention", "gemm", "conv")
LONG_GAP_NS = (
    1_000_000  # an idle gap this long is not launch overhead: CPU, data or sync
)
TOP_N = 15

# (category, substrings); checked in this order, the first hit wins.
_RULES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("attention", ("flash", "fmha", "attention", "attn", "sdpa", "xformers")),
    (
        "conv",
        ("conv", "fprop", "dgrad", "wgrad", "winograd", "cudnn::cnn", "implicit_gemm"),
        # "conv" must not match "convert" (e.g. at::native::converting_copy_kernel)
    ),
    (
        "norm",
        (
            "layer_norm",
            "layernorm",
            "batch_norm",
            "batchnorm",
            "group_norm",
            "groupnorm",
            "rms_norm",
            "rmsnorm",
            "instance_norm",
            "instancenorm",
        ),
    ),
    ("softmax", ("softmax",)),
    ("gemm", ("gemm", "gemv", "cublas", "cutlass", "matmul", "splitkreduce")),
    ("reduce", ("reduce_kernel", "triton_red", "triton_per", "reduction")),
    (
        "copy/layout",
        (
            "copy",
            "transpose",
            "catarray",
            "index_select",
            "gather",
            "scatter",
            "permute",
            "contiguous",
            "fill_kernel",
        ),
    ),
    ("elementwise", ("elementwise", "pointwise", "triton_poi")),
)

# Checked in this order: an explicit tensor-core marker, then an explicit SIMT marker
# (a SIMT kernel may still take bf16 inputs, e.g. cuDNN implicit_convolve_sgemm<bfloat16>),
# then a half-precision data type, which on matrix kernels means tensor cores.
_TENSOR_TOKENS = ("tensorop", "hmma", "imma", "wmma", "tf32")
_TENSOR_RE = re.compile(r"[hsi]\d{3,5}gemm")
_FP32_TOKENS = ("sgemm", "simt")
_HALF_TOKENS = ("bf16", "fp16", "f16", "half", "bfloat16")


_RULE_RES = tuple(
    (
        cat,
        re.compile(
            "|".join(
                r"conv(?!ert)" if sub == "conv" else re.escape(sub) for sub in subs
            )
        ),
    )
    for cat, subs in _RULES
)


def categorize(name: str) -> str:
    n = name.lower()
    for cat, rx in _RULE_RES:
        if rx.search(n):
            return cat
    return "other"


def precision(name: str) -> str:
    """``tensor`` (half, bf16, tf32 or int8 tensor-core kernel), ``fp32`` (SIMT) or
    ``unknown``. Meaningful for matrix kernels only."""
    n = name.lower()
    if any(t in n for t in _TENSOR_TOKENS) or _TENSOR_RE.search(n):
        return "tensor"
    if any(t in n for t in _FP32_TOKENS):
        return "fp32"
    if any(t in n for t in _HALF_TOKENS):
        return "tensor"
    return "unknown"


def gpu_idle(intervals: Iterable[tuple[int, int]]) -> dict:
    """Busy and idle time between the first start and the last end of ``intervals``."""
    merged = _merge(intervals)
    if not merged:
        return {
            "span_ms": None,
            "busy_share": None,
            "gaps": summarize_ns([]),
            "long_gaps": None,
            "long_gap_share": None,
        }
    span = merged[-1][1] - merged[0][0]
    busy = sum(e - s for s, e in merged)
    gaps = [b[0] - a[1] for a, b in itertools.pairwise(merged)]
    long = [g for g in gaps if g >= LONG_GAP_NS]
    return {
        "span_ms": span / 1e6,
        "busy_share": busy / span if span else None,
        "gaps": summarize_ns(gaps),
        "long_gaps": len(long),
        "long_gap_share": sum(long) / span if span else None,
    }


def _share(part: int, whole: int) -> float | None:
    return part / whole if whole else None


def breakdown(kernels: Sequence[KernelInterval], mem_ops: Sequence[MemOp]) -> dict:
    """Kernel time by category and precision, top kernels, memory ops and GPU idle time."""
    total = 0
    by_cat: dict[str, list[int]] = {}
    by_name: dict[str, list[int]] = {}
    prec_time = {"tensor": 0, "fp32": 0, "unknown": 0}
    matrix = 0
    for k in kernels:
        d = k.end_ns - k.start_ns
        if d < 0:
            raise ValueError(f"kernel end {k.end_ns} is before start {k.start_ns}")
        total += d
        cat = categorize(k.name)
        c = by_cat.setdefault(cat, [0, 0])
        c[0] += 1
        c[1] += d
        nm = by_name.setdefault(k.name, [0, 0])
        nm[0] += 1
        nm[1] += d
        if cat in MATRIX:
            matrix += d
            prec_time[precision(k.name)] += d

    categories = [
        {
            "category": cat,
            "count": n,
            "time_ms": t / 1e6,
            "share": _share(t, total),
        }
        for cat, (n, t) in sorted(by_cat.items(), key=lambda kv: (-kv[1][1], kv[0]))
    ]
    top = [
        {
            "name": name,
            "category": categorize(name),
            "precision": precision(name) if categorize(name) in MATRIX else None,
            "count": n,
            "time_ms": t / 1e6,
            "share": _share(t, total),
        }
        for name, (n, t) in sorted(by_name.items(), key=lambda kv: (-kv[1][1], kv[0]))[
            :TOP_N
        ]
    ]
    mem: dict[str, list[int]] = {}
    for m in mem_ops:
        e = mem.setdefault(m.kind, [0, 0, 0])
        e[0] += 1
        e[1] += m.end_ns - m.start_ns
        e[2] += m.bytes or 0
    memory_ops = [
        {"kind": kind, "count": n, "time_ms": t / 1e6, "bytes": b}
        for kind, (n, t, b) in sorted(mem.items(), key=lambda kv: (-kv[1][1], kv[0]))
    ]

    notes = []
    attention = by_cat.get("attention", [0, 0])[1]
    if total and not attention and "softmax" in by_cat:
        notes.append(
            "No attention kernel was found, but softmax kernels were: attention may run "
            "through the math path (matmul + softmax), so its time sits in gemm and softmax."
        )
    if prec_time["unknown"]:
        notes.append(
            "Some matrix kernels have no precision hint in their names (precision unknown)."
        )
    return {
        "kernel_time_ms": total / 1e6 if total else None,
        "kernels": len(kernels),
        "categories": categories,
        "attention_upper_bound_share": _share(attention, total),
        "matrix_precision": {
            "matrix_time_ms": matrix / 1e6,
            "tensor_share": _share(prec_time["tensor"], matrix),
            "fp32_share": _share(prec_time["fp32"], matrix),
            "unknown_share": _share(prec_time["unknown"], matrix),
        },
        "top_kernels": top,
        "memory_ops": memory_ops,
        "gpu": gpu_idle(
            [(k.start_ns, k.end_ns) for k in kernels]
            + [(m.start_ns, m.end_ns) for m in mem_ops]
        ),
        "notes": notes,
    }
