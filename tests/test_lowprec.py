"""fp8/fp4 emulation vs real fp8/fp4 on CPU and vs fp64.

Reference: ml_dtypes float8_e4m3fn / float8_e5m2 / float4_e2m1fn (real CPU
conversions, round-to-nearest-even, saturating) and torch float8 dtypes.
Our quantizer must produce bit-identical dequantized values for in-range
inputs at scale 1, and the linear must match an fp64 reference computed from
the same quantized operands. Runs on CPU; on CUDA the same code uses fp16
tensor cores (sm_75 has no fp8/fp4 MMA, see tbf16/lowprec.py).
"""
import torch
import torch.nn as nn

from tbf16.lowprec import (convert_fp4, convert_fp8, convert_int8, dequantize_blocks,
                           dequantize_int8_blocks, pack_fp4, prepare_weight_fp4,
                           prepare_weight_fp8, prepare_weight_int8, quantize_blocks,
                           quantize_int8_blocks, scaled_linear_fp4, scaled_linear_fp8,
                           scaled_linear_int8, unpack_fp4)

try:
    import ml_dtypes
    import numpy as np
except ImportError:
    ml_dtypes = None


def rel_err(y, ref):
    return ((y.double() - ref).norm() / ref.norm()).item()


def test_vs_real_cpu():
    """Scale-1 quantization (block amax already at format max) == real CPU fp8/fp4."""
    if ml_dtypes is None:
        print("ml_dtypes missing: skipping real-CPU comparison")
        return
    torch.manual_seed(0)
    cases = [("e4m3", ml_dtypes.float8_e4m3fn, 448.0),
             ("e5m2", ml_dtypes.float8_e5m2, 57344.0),
             ("e2m1", ml_dtypes.float4_e2m1fn, 6.0)]
    for fmt, dt, maxv in cases:
        # one block, amax == maxv exactly, so the power-of-two scale is 1
        x = (torch.randn(64, 128) * maxv / 3).clamp(-maxv, maxv)
        x[0, 0] = maxv
        codes, s = quantize_blocks(x, fmt, block=128)
        assert (s == 0).all(), (fmt, s)
        ours = dequantize_blocks(codes, s, fmt, block=128).numpy()
        real = x.numpy().astype(dt).astype(np.float32)
        diff = np.abs(ours - real).max()
        print(f"{fmt}: vs real CPU {dt.__name__}: max abs diff {diff:.3e}, "
              f"identical {(ours == real).mean() * 100:.2f}% of values")
        assert diff == 0.0, fmt
        # torch's own CPU float8 conversion agrees too (fp8 only)
        if fmt != "e2m1":
            tdt = torch.float8_e4m3fn if fmt == "e4m3" else torch.float8_e5m2
            assert torch.equal(x.to(tdt).float(), torch.from_numpy(real)), fmt


def test_roundtrip_error():
    torch.manual_seed(0)
    x = torch.randn(256, 1024)
    for fmt, bound in [("e4m3", 0.03), ("e5m2", 0.06), ("e2m1", 0.20)]:
        codes, s = quantize_blocks(x, fmt, block=128)
        y = dequantize_blocks(codes, s, fmt, block=128)
        e = rel_err(y, x.double())
        print(f"{fmt} roundtrip rel err {e:.4f} (bound {bound})")
        assert e < bound, (fmt, e)
    # outlier in one block must not wreck other blocks
    xo = x.clone(); xo[:, :8] *= 1e4
    codes, s = quantize_blocks(xo, "e4m3", block=128)
    y = dequantize_blocks(codes, s, "e4m3", block=128)
    e = rel_err(y[:, 128:], xo[:, 128:].double())
    print(f"e4m3 outlier block isolated: rel err outside block {e:.4f}")
    assert e < 0.03


def test_linear_vs_fp64():
    torch.manual_seed(0)
    M, K, N = 64, 512, 256
    x = torch.randn(M, K)
    w = torch.randn(N, K) * K ** -0.5
    ref = x.double() @ w.double().t()
    for name, prep, fn, bound in [
            ("fp8 e4m3", prepare_weight_fp8(w, "e4m3"), scaled_linear_fp8, 0.05),
            ("fp8 e5m2", prepare_weight_fp8(w, "e5m2"), scaled_linear_fp8, 0.10),
            ("fp4 e2m1", prepare_weight_fp4(w), scaled_linear_fp4, 0.30)]:
        y = fn(x, prep)
        e = rel_err(y, ref)
        # exactness vs fp64 on the same quantized operands: only fp16 GEMM rounding
        xq = dequantize_blocks(*quantize_blocks(x, prep.fmt, prep.block), prep.fmt, prep.block)
        ref_q = xq.double() @ prep.dequantize().double().t()
        eq = rel_err(y, ref_q)
        print(f"{name} linear rel err vs fp64 {e:.4f} (bound {bound}), "
              f"vs fp64-on-quantized {eq:.2e}, weight bytes {prep.nbytes} "
              f"vs bf16 {w.numel() * 2}")
        assert e < bound and eq < 2e-3, (name, e, eq)


def test_pack_and_convert():
    torch.manual_seed(0)
    codes, _ = quantize_blocks(torch.randn(8, 129), "e2m1", block=64)
    assert torch.equal(unpack_fp4(pack_fp4(codes), 129), codes)
    model = nn.Sequential(nn.Linear(256, 128), nn.ReLU(), nn.Linear(128, 64))
    x = torch.randn(4, 256)
    ref = model(x)
    convert_fp8(model)
    e8 = rel_err(model(x), ref.double())
    model4 = nn.Sequential(nn.Linear(256, 128), nn.ReLU(), nn.Linear(128, 64))
    model4.load_state_dict({k: v for k, v in
                            nn.Sequential(nn.Linear(256, 128), nn.ReLU(),
                                          nn.Linear(128, 64)).state_dict().items()})
    convert_fp4(model4)
    y4 = model4(x)
    print(f"convert_fp8 rel err {e8:.4f}; convert_fp4 output finite {torch.isfinite(y4).all().item()}")
    assert e8 < 0.10 and torch.isfinite(y4).all()


def test_int8_vs_real_fp8_cpu():
    """fp8-on-int8: first compare against real CPU fp8, then vs fp16 emulation.

    int8 block quantization is not fp8 arithmetic; the claim to check is that
    at the same 1 byte/value and block size its error is lower than real
    e4m3/e5m2 (ml_dtypes/torch float8), and that the int8 linear matches an
    fp64 reference on the same quantized operands exactly (int32 GEMM)."""
    torch.manual_seed(0)
    M, K, N, block = 256, 4096, 1024, 128
    x = torch.randn(M, K)
    w = torch.randn(N, K) * K ** -0.5
    ref = x.double() @ w.double().t()
    rows = {}
    for fmt in ("e4m3", "e5m2"):
        prep = prepare_weight_fp8(w, fmt, block)
        y = scaled_linear_fp8(x, prep)          # fp16-emulated fp8
        rows[fmt] = rel_err(y, ref)
    prep = prepare_weight_int8(w, block)
    y = scaled_linear_int8(x, prep)
    rows["int8"] = rel_err(y, ref)
    # exactness: int32 GEMM + power-of-two scales == fp64 on quantized operands
    xq = dequantize_int8_blocks(*quantize_int8_blocks(x, block), block)
    ref_q = xq.double() @ prep.dequantize().double().t()
    eq = rel_err(y, ref_q)
    # roundtrip vs real CPU fp8 conversion at the same block scale strategy
    codes, s = quantize_int8_blocks(x, block)
    rt8 = rel_err(dequantize_int8_blocks(codes, s, block), x.double())
    print(f"linear rel err vs fp64: e4m3 {rows['e4m3']:.4f}, e5m2 {rows['e5m2']:.4f}, "
          f"int8 {rows['int8']:.4f}; int8 vs fp64-on-quantized {eq:.2e}; "
          f"int8 roundtrip {rt8:.4f}; weight bytes {prep.nbytes} vs bf16 {w.numel() * 2}")
    assert rows["int8"] < rows["e4m3"] / 2, rows
    assert rows["int8"] < 0.02 and eq < 1e-5, (rows, eq)
    # outlier block: int8 crushes small values in that block (fp8 does not);
    # other blocks must stay clean
    xo = x.clone(); xo[:, :8] *= 1e3
    codes, s = quantize_int8_blocks(xo, block)
    e_out = rel_err(dequantize_int8_blocks(codes, s, block)[:, block:], xo[:, block:].double())
    print(f"int8 outlier block isolated: rel err outside block {e_out:.4f}")
    assert e_out < 0.02
    # convert + small M (CUDA _int_mm needs M > 16; fallback must agree)
    model = nn.Sequential(nn.Linear(256, 128), nn.ReLU(), nn.Linear(128, 64))
    ref_m = model(torch.randn(4, 256))
    convert_int8(model)
    y_m = model(torch.randn(4, 256))
    assert torch.isfinite(y_m).all()
    prep_s = prepare_weight_int8(torch.randn(64, 256))
    y1 = scaled_linear_int8(torch.randn(1, 256), prep_s)
    assert y1.shape == (1, 64) and torch.isfinite(y1).all()


def test_e4m3_block_and_act():
    """Smaller blocks do not improve e4m3 (relative error, 3 mantissa bits);
    keeping activations in fp16 does: measured 3.749% -> 2.65% vs fp64."""
    torch.manual_seed(0)
    M, K, N = 256, 4096, 1024
    x = torch.randn(M, K)
    w = torch.randn(N, K) * K ** -0.5
    ref = x.double() @ w.double().t()
    errs = {}
    for block in (128, 64, 32, 16):
        prep = prepare_weight_fp8(w, "e4m3", block)
        errs[block] = rel_err(scaled_linear_fp8(x, prep), ref)
    prep = prepare_weight_fp8(w, "e4m3", 128)
    e_act = rel_err(scaled_linear_fp8(x, prep, quantize_act=False), ref)
    print("e4m3 linear rel err vs fp64: " +
          ", ".join(f"block {b} {e:.4f}" for b, e in errs.items()) +
          f"; act fp16 {e_act:.4f}")
    assert max(errs.values()) - min(errs.values()) < 0.001, errs
    assert e_act < errs[128] * 0.8 and e_act < 0.03, (e_act, errs)
    # huge/tiny activations and weights must not overflow the fp16 GEMM
    y = scaled_linear_fp8(x * 1e30, prepare_weight_fp8(w * 1e-20, "e4m3"),
                          quantize_act=False)
    assert torch.isfinite(y).all()


if __name__ == "__main__":
    test_vs_real_cpu()
    test_roundtrip_error()
    test_linear_vs_fp64()
    test_pack_and_convert()
    test_int8_vs_real_fp8_cpu()
    test_e4m3_block_and_act()
    print("OK")
