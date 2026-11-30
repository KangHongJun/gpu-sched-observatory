import pytest

from gso.analysis.kernels import (
    CATEGORIES,
    breakdown,
    categorize,
    gpu_idle,
    precision,
)
from gso.trace.nsys_sqlite import KernelInterval, MemOp


def K(name, start, end, pid=1):
    return KernelInterval(pid, 0, 1, 7, start, end, None, name, None)


# ---- categorize ----------------------------------------------------------------


@pytest.mark.parametrize(
    "name,cat",
    [
        (
            (
                "void flash_fwd_kernel<Flash_fwd_kernel_traits<64, 128, 128, 4, false, "
                "false, cutlass::bfloat16_t>, true>(Flash_fwd_params)"
            ),
            "attention",
        ),
        (
            "fmha_cutlassF_f16_aligned_64x64_rf_sm80(PyTorchMemEffAttention::AttentionKernel)",
            "attention",
        ),
        ("void pytorch_flash::flash_fwd_kernel<...>", "attention"),
        ("ampere_bf16_s16816gemm_bf16_128x128_ldg8_f2f_stages_64x3_tn", "gemm"),
        ("ampere_sgemm_32x32_sliced1x4_nn", "gemm"),
        ("cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_64x64_64x4_tn_align8", "gemm"),
        ("sm80_xmma_gemm_f32f32_tf32f32_f32_nn_n_tilesize128x128x16", "gemm"),
        (
            "void gemv2T_kernel_val<int, int, float, float, float, 128, 16, 4, 4>",
            "gemm",
        ),
        ("void cublasLt::splitKreduce_kernel<32, 16, int, float, float>", "gemm"),
        (
            "sm80_xmma_fprop_implicit_gemm_indexed_f16f16_f16f32_f32_nhwckrsc_nhwc",
            "conv",
        ),
        ("void cudnn::cnn::wgrad_alg0_engine<float, 128, 6>", "conv"),
        ("void implicit_convolve_sgemm<float, float, 128, 5, 5>", "conv"),
        (
            "void at::native::(anonymous namespace)::vectorized_layer_norm_kernel<float>",
            "norm",
        ),
        ("void at::native::batch_norm_collect_statistics_kernel<...>", "norm"),
        (
            "void at::native::(anonymous namespace)::cunn_SoftMaxForward<4, float>",
            "softmax",
        ),
        (
            "void at::native::vectorized_elementwise_kernel<4, at::native::GeluCUDAKernelImpl>",
            "elementwise",
        ),
        ("triton_poi_fused_add_mul_0", "elementwise"),
        ("triton_red_fused_mean_1", "reduce"),
        (
            "void at::native::reduce_kernel<512, 1, at::native::ReduceOp<float>>",
            "reduce",
        ),
        (
            "void at::native::unrolled_elementwise_kernel<at::native::direct_copy_kernel_cuda>",
            "copy/layout",
        ),
        (
            "void at::native::(anonymous namespace)::CatArrayBatchedCopy<float>",
            "copy/layout",
        ),
        ("void at::native::index_select_large_index<float>", "copy/layout"),
        ("void nvjpeg::decode_kernel<...>", "other"),
        (
            (
                "void at::native::vectorized_elementwise_kernel<(int)4, void "
                "at::native::converting_copy_kernel_cuda<c10::BFloat16, float>>"
            ),
            "copy/layout",
        ),
    ],
)
def test_categorize(name, cat):
    assert categorize(name) == cat
    assert cat in CATEGORIES


@pytest.mark.parametrize(
    "name,prec",
    [
        ("ampere_bf16_s16816gemm_bf16_128x128_ldg8_f2f_stages_64x3_tn", "tensor"),
        (
            "cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_64x64_64x4_tn_align8",
            "tensor",
        ),
        ("sm80_xmma_gemm_f32f32_tf32f32_f32_nn_n_tilesize128x128x16", "tensor"),
        (
            "flash_fwd_kernel<Flash_fwd_kernel_traits<64, 128, 128, 4, cutlass::half_t>>",
            "tensor",
        ),
        ("fmha_cutlassF_f16_aligned_64x64_rf_sm80", "tensor"),
        ("volta_h884gemm_64x64_ldg8_nn", "tensor"),
        ("ampere_sgemm_32x32_sliced1x4_nn", "fp32"),
        ("cutlass_80_simt_sgemm_128x64_8x5_nn_align1", "fp32"),
        (
            "void gemv2T_kernel_val<int, int, float, float, float, 128, 16, 4, 4>",
            "unknown",
        ),
        # real names from an A5000 capture
        ("ampere_bf16_s1688gemm_bf16_128x128_ldg8_f2f_stages_32x1_nn", "tensor"),
        ("ampere_sgemm_128x64_tn", "fp32"),
        # SIMT cuDNN kernel with bf16 inputs: the SIMT marker wins over the data type
        (
            "void implicit_convolve_sgemm<__nv_bfloat16, __nv_bfloat16, int, 1024, 5, 5>",
            "fp32",
        ),
    ],
)
def test_precision(name, prec):
    assert precision(name) == prec


# ---- gpu_idle -------------------------------------------------------------------


def test_gpu_idle_merges_overlap_and_measures_gaps():
    # busy [0,10) and [5,20) merge to [0,20); gap 20..30; busy [30,40); gap 40..2_000_040; busy
    ivs = [(0, 10), (5, 20), (30, 40), (2_000_040, 2_000_050)]
    g = gpu_idle(ivs)
    assert g["span_ms"] == pytest.approx(2.00005)
    assert g["busy_share"] == pytest.approx(40 / 2_000_050)
    assert g["gaps"]["n"] == 2
    assert g["long_gap_share"] == pytest.approx(2_000_000 / 2_000_050)  # gaps >= 1 ms
    assert g["long_gaps"] == 1


def test_gpu_idle_empty():
    g = gpu_idle([])
    assert g["span_ms"] is None and g["busy_share"] is None and g["long_gaps"] is None


# ---- breakdown ----------------------------------------------------------------------


def test_breakdown_shares_tensor_and_top():
    ks = [
        K("flash_fwd_kernel<cutlass::bfloat16_t>", 0, 300),
        K("ampere_bf16_s16816gemm_bf16_128x128", 300, 800),
        K("ampere_sgemm_32x32_sliced1x4_nn", 800, 1000),
        K("vectorized_elementwise_kernel<4, Gelu>", 1000, 1100),
        K("vectorized_elementwise_kernel<4, Gelu>", 1200, 1300),
    ]
    mem = [MemOp(1, 0, 1300, 1400, "memcpy HtoD", 4096)]
    b = breakdown(ks, mem)
    assert b["kernel_time_ms"] == pytest.approx(0.0012)
    cats = {c["category"]: c for c in b["categories"]}
    assert cats["gemm"]["share"] == pytest.approx(700 / 1200)
    assert cats["attention"]["share"] == pytest.approx(300 / 1200)
    assert cats["elementwise"]["count"] == 2
    assert next(c["category"] for c in b["categories"]) == "gemm"  # sorted by time
    # matrix work = attention + gemm + conv = 1000 ns; tensor 800, fp32 200
    assert b["matrix_precision"]["tensor_share"] == pytest.approx(0.8)
    assert b["matrix_precision"]["fp32_share"] == pytest.approx(0.2)
    assert b["matrix_precision"]["unknown_share"] == pytest.approx(0.0)
    assert b["attention_upper_bound_share"] == pytest.approx(300 / 1200)
    top = b["top_kernels"]
    assert top[0]["name"].startswith("ampere_bf16") and top[0]["precision"] == "tensor"
    assert top[-1]["count"] == 2 and top[-1]["category"] == "elementwise"
    assert top[-1]["precision"] is None  # precision is only given for matrix kernels
    assert b["memory_ops"] == [
        {
            "kind": "memcpy HtoD",
            "count": 1,
            "time_ms": pytest.approx(0.0001),
            "bytes": 4096,
        }
    ]
    # GPU busy over the span 0..1400 includes memcpy; idle 1100..1200
    assert b["gpu"]["busy_share"] == pytest.approx(1300 / 1400)


def test_breakdown_math_attention_note():
    # attention through the math path shows up as gemm + softmax only
    ks = [
        K("ampere_sgemm_64x64_nn", 0, 100),
        K("cunn_SoftMaxForward<4, float>", 100, 150),
    ]
    b = breakdown(ks, [])
    assert b["attention_upper_bound_share"] == 0.0
    assert any("softmax" in n for n in b["notes"])


def test_breakdown_empty():
    b = breakdown([], [])
    assert b["kernel_time_ms"] is None
    assert b["categories"] == [] and b["top_kernels"] == []
    assert b["attention_upper_bound_share"] is None
    assert b["matrix_precision"]["tensor_share"] is None
