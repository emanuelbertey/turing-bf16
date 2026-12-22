"""fp8/fp4 emulation vs fp16/tbf16 on a Turing GPU (run on the T4 / Colab).

    python -m bench.lowprec

Expectation, stated before measuring: sm_75 has no fp8/fp4 tensor cores, so
fp8/fp4 math is fp16 math plus quantize/dequantize overhead and should NOT
beat native fp16 GEMM; the win there is weight bytes (1/2, 1/4 of bf16) and
decode (M=1) bandwidth. The fp8->int8 row is different: int8 tensor cores
run at 2x the fp16 rate on a T4, but per-block GEMMs (K/128 launches) plus
activation quantization eat into that; M=1 falls back off _int_mm (M > 16
required on CUDA), so decode should NOT win there. Measure, do not assume.
"""
import time

import torch

import tbf16
from tbf16.lowprec import (prepare_weight_fp4, prepare_weight_fp8, prepare_weight_int8,
                            prepare_weight_mxfp8, prepare_weight_nvfp4, prepare_weight_nvfp8, scaled_linear_fp4, scaled_linear_fp8,
                            scaled_linear_int8, scaled_linear_int8_fp16scale, scaled_linear_mxfp8, scaled_linear_nvfp4, scaled_linear_nvfp8)
from tbf16.lowprec import prepare_weight_int8_fp16scale


def bench(fn, iters=50):
    for _ in range(10):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / iters * 1e3  # ms


def main():
    assert torch.cuda.is_available(), "needs a GPU (T4)"
    print(torch.cuda.get_device_name(), torch.cuda.get_device_capability())
    torch.manual_seed(0)
    for M, K, N in [(4096, 4096, 4096), (512, 4096, 11008), (1, 4096, 4096), (1, 5120, 13824)]:
        x = torch.randn(M, K, device="cuda").bfloat16()
        w = (torch.randn(N, K, device="cuda") * K ** -0.5).bfloat16()
        ref = x.double() @ w.double().t()
        w16, ws = tbf16.prepare_weight(w)
        p8 = prepare_weight_fp8(w.float(), "e4m3")
        p4 = prepare_weight_fp4(w.float())
        p8i = prepare_weight_int8(w.float())
        pnv = prepare_weight_nvfp4(w.float())
        pnv8 = prepare_weight_nvfp8(w.float())
        pmx8 = prepare_weight_mxfp8(w.float())
        pi8s32 = prepare_weight_int8_fp16scale(w.float(), 32)
        pi8s128 = prepare_weight_int8_fp16scale(w.float(), 128)
        rows = [
            ("fp16 native", lambda: x.half() @ w.half().t(), None),
            ("tbf16 bf16", lambda: tbf16.scaled_linear(x, w16, ws), None),
            ("fp8 e4m3 emu", lambda: scaled_linear_fp8(x.float(), p8), p8.nbytes),
            ("fp4 e2m1 emu", lambda: scaled_linear_fp4(x.float(), p4), p4.nbytes),
            ("fp8->int8", lambda: scaled_linear_int8(x.float(), p8i), p8i.nbytes),
            ("nvfp4 emu", lambda: scaled_linear_nvfp4(x.float(), pnv), pnv.nbytes),
            ("nvfp4 Wonly", lambda: scaled_linear_nvfp4(x.float(), pnv, quantize_act=False),
             pnv.nbytes),
            ("nvfp8 emu", lambda: scaled_linear_nvfp8(x.float(), pnv8), pnv8.nbytes),
            ("nvfp8 Wonly", lambda: scaled_linear_nvfp8(x.float(), pnv8, quantize_act=False),
             pnv8.nbytes),
            ("mxfp8 emu", lambda: scaled_linear_mxfp8(x.float(), pmx8), pmx8.nbytes),
            ("mxfp8 Wonly", lambda: scaled_linear_mxfp8(x.float(), pmx8, quantize_act=False),
             pmx8.nbytes),
            ("int8+f16s b32", lambda: scaled_linear_int8_fp16scale(x.float(), pi8s32),
             pi8s32.nbytes),
            ("int8+f16s b128", lambda: scaled_linear_int8_fp16scale(x.float(), pi8s128),
             pi8s128.nbytes),
        ]
        print(f"\nM={M} K={K} N={N}  weight bf16 {w.numel() * 2 / 1e6:.1f} MB")
        for name, fn, nbytes in rows:
            ms = bench(fn)
            y = fn()
            err = ((y.double() - ref).norm() / ref.norm()).item()
            tf = 2 * M * K * N / ms / 1e9
            extra = f"  weight {nbytes / 1e6:.1f} MB" if nbytes else ""
            print(f"  {name:<14} {ms:8.3f} ms  {tf:6.1f} TFLOPS  rel err {err:.2e}{extra}")


if __name__ == "__main__":
    main()
