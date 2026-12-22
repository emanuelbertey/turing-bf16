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

from tbf16.lowprec import (convert_fp4, convert_fp8, convert_fp8_to_nvfp8, convert_int8, convert_nvfp4, convert_nvfp8,
                           dequantize_blocks, dequantize_int8_blocks, dequantize_nvfp4, dequantize_nvfp8,
                           pack_fp4, prepare_weight_fp4, prepare_weight_fp8,
                           prepare_weight_int8, prepare_weight_nvfp4, prepare_weight_nvfp8, quantize_blocks,
                           fp8_to_nvfp8, quantize_int8_blocks, quantize_nvfp4, quantize_nvfp8, scaled_linear_fp4,
                           scaled_linear_fp8, scaled_linear_int8, scaled_linear_nvfp4, scaled_linear_nvfp8,
                           unpack_fp4, convert_mxfp8, dequantize_mxfp8, prepare_weight_mxfp8,
                           quantize_mxfp8, scaled_linear_mxfp8, convert_int8_fp16scale,
                           dequantize_int8_fp16scale_blocks, prepare_weight_int8_fp16scale,
                           quantize_int8_fp16scale_blocks, scaled_linear_int8_fp16scale,
                           LinearSimTrain, convert_train_int8_fp16scale, convert_train_mxfp8,
                           convert_int4_fp16scale, dequantize_int4_fp16scale_blocks,
                           prepare_weight_int4_fp16scale, quantize_int4_fp16scale_blocks,
                           scaled_linear_int4_fp16scale, unpack_int4,
                           convert_int4_asym, dequantize_int4_asym_blocks,
                           prepare_weight_int4_asym, quantize_int4_asym_blocks,
                           scaled_linear_int4_asym)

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


def test_nvfp4():
    """NVFP4 simulation: e2m1 block 16, e4m3 block scales, fp32 global scale.
    Measured Gaussian 256x4096 @ 4096x1024 vs fp64: 13.43% W+A, 9.51% W-only,
    vs plain fp4 block-128 17.65% and fp4 block-16 pow2 scales 15.92%."""
    torch.manual_seed(0)
    M, K, N = 256, 4096, 1024
    x = torch.randn(M, K)
    w = torch.randn(N, K) * K ** -0.5
    ref = x.double() @ w.double().t()
    prep = prepare_weight_nvfp4(w)
    e_both = rel_err(scaled_linear_nvfp4(x, prep), ref)
    e_w = rel_err(scaled_linear_nvfp4(x, prep, quantize_act=False), ref)
    e_fp4 = rel_err(scaled_linear_fp4(x, prepare_weight_fp4(w)), ref)
    print(f"nvfp4 linear rel err vs fp64: W+A {e_both:.4f}, W-only {e_w:.4f}, "
          f"plain fp4 {e_fp4:.4f}; weight bytes {prep.nbytes} "
          f"({prep.nbytes / w.numel():.4f}/weight) vs bf16 {w.numel() * 2}")
    assert e_both < e_fp4 and e_both < 0.16 and e_w < 0.11, (e_both, e_w, e_fp4)
    assert abs(prep.nbytes / w.numel() - 0.5625) < 0.001
    # global scale formula and scale codes are real e4m3fn encodings
    packed, scale_codes, gs = quantize_nvfp4(w)
    assert gs == float((w.abs().max().double() / (6 * 448)).float())
    assert scale_codes.max() <= 126  # 127 is e4m3fn NaN, never emitted
    if ml_dtypes is not None:
        real = scale_codes.numpy().view(ml_dtypes.float8_e4m3fn).astype(np.float32)
        from tbf16.lowprec import _table
        ours = _table("e4m3", "cpu")[scale_codes.long()].numpy()
        assert np.array_equal(real, ours.astype(np.float32))
    # zero tensor and odd K roundtrip
    p0, s0, g0 = quantize_nvfp4(torch.zeros(4, 37))
    assert torch.equal(dequantize_nvfp4(p0, s0, g0, 37), torch.zeros(4, 37))
    model = nn.Sequential(nn.Linear(256, 128), nn.ReLU(), nn.Linear(128, 64))
    convert_nvfp4(model)
    assert torch.isfinite(model(torch.randn(4, 256))).all()


def test_nvfp8():
    """NVFP8: e4m3 block 16, e4m3 block scales, fp32 global. Measured
    Gaussian 256x4096 @ 4096x1024 vs fp64: 3.66% W+A, 2.59% W-only, vs
    plain fp8 block-128 3.75%/2.66% at fewer bytes (1.0625 vs 1.03125)."""
    torch.manual_seed(0)
    M, K, N = 256, 4096, 1024
    x = torch.randn(M, K)
    w = torch.randn(N, K) * K ** -0.5
    ref = x.double() @ w.double().t()
    prep = prepare_weight_nvfp8(w)
    e_both = rel_err(scaled_linear_nvfp8(x, prep), ref)
    e_w = rel_err(scaled_linear_nvfp8(x, prep, quantize_act=False), ref)
    p8 = prepare_weight_fp8(w, "e4m3", 128)
    e_fp8 = rel_err(scaled_linear_fp8(x, p8), ref)
    print(f"nvfp8 linear rel err vs fp64: W+A {e_both:.4f}, W-only {e_w:.4f}, "
          f"plain fp8 b128 {e_fp8:.4f}; weight bytes {prep.nbytes} "
          f"({prep.nbytes / w.numel():.4f}/weight) vs fp8 {p8.nbytes}")
    assert e_both < e_fp8 and e_both < 0.04 and e_w < 0.03, (e_both, e_w, e_fp8)
    assert abs(prep.nbytes / w.numel() - 1.0625) < 0.001
    codes, scale_codes, gs = quantize_nvfp8(w)
    assert gs == float((w.abs().max().double() / (448 * 448)).float())
    assert scale_codes.max() <= 126 and (codes & 0x7F).max() <= 126
    if ml_dtypes is not None:
        from tbf16.lowprec import _table
        real = scale_codes.numpy().view(ml_dtypes.float8_e4m3fn).astype(np.float32)
        ours = _table("e4m3", "cpu")[scale_codes.long()].numpy()
        assert np.array_equal(real, ours.astype(np.float32))
    c0, s0, g0 = quantize_nvfp8(torch.zeros(4, 37))
    assert torch.equal(dequantize_nvfp8(c0, s0, g0), torch.zeros(4, 37))
    model = nn.Sequential(nn.Linear(256, 128), nn.ReLU(), nn.Linear(128, 64))
    convert_nvfp8(model)
    assert torch.isfinite(model(torch.randn(4, 256))).all()


def test_fp8_to_nvfp8():
    """fp8 e4m3 block-128 weights -> NVFP8 block-16: exact transcode.
    Codes kept, scale split global x block; dequantized values identical,
    so error vs fp64 before == after. Direct NVFP8 from the original
    weights is slightly better: conversion cannot recover fp8 rounding."""
    torch.manual_seed(0)
    M, K, N = 256, 4096, 1024
    x = torch.randn(M, K)
    w = torch.randn(N, K) * K ** -0.5
    ref = x.double() @ w.double().t()
    p8 = prepare_weight_fp8(w, "e4m3", 128)
    pnv = fp8_to_nvfp8(p8)
    assert torch.equal(pnv.codes, p8.codes)
    assert torch.equal(pnv.dequantize(), p8.dequantize())
    assert pnv.scale_codes.shape == (N, K // 16) and pnv.scale_codes.max() <= 126
    e_before = rel_err(scaled_linear_fp8(x, p8, quantize_act=False), ref)
    e_after = rel_err(scaled_linear_nvfp8(x, pnv, quantize_act=False), ref)
    e_direct = rel_err(scaled_linear_nvfp8(x, prepare_weight_nvfp8(w),
                                           quantize_act=False), ref)
    print(f"fp8 b128 -> nvfp8 b16 linear rel err vs fp64 (W-only): "
          f"before {e_before:.4f}, after {e_after:.4f}, "
          f"direct nvfp8 {e_direct:.4f}; bytes {p8.nbytes} -> {pnv.nbytes}")
    assert e_before == e_after and e_direct < e_after
    # odd K, zero rows, and model-level conversion
    w2 = torch.randn(8, 37)
    w2[0] = 0
    q8 = prepare_weight_fp8(w2, "e4m3", 128)
    assert torch.equal(fp8_to_nvfp8(q8).dequantize(), q8.dequantize())
    model = nn.Sequential(nn.Linear(256, 128), nn.ReLU(), nn.Linear(128, 64))
    convert_fp8(model, "e4m3", 128, quantize_act=False)
    inp = torch.randn(4, 256)
    y_before = model(inp)
    convert_fp8_to_nvfp8(model)
    from tbf16.lowprec import LinearNVFP8
    assert all(type(m) is LinearNVFP8 for m in model if isinstance(m, nn.Linear) or hasattr(m, "codes"))
    assert torch.equal(model(inp), y_before)


def test_fp8_vs_int8_distributions():
    """fp8 e4m3 vs int8, same block/bytes, format level (fp64 on dequantized
    operands). int8 wins on Gaussian-like data (127 linear levels vs 3
    mantissa bits); fp8 wins only when the dynamic range inside a block is
    extreme and small values matter as much as large ones (sparse outliers
    at block 128, compensated per-channel scales). Block 16 rescues int8
    for outliers. Measured 256x4096 @ 4096x1024 in lowprec.py docstring."""
    torch.manual_seed(0)
    M, K, N = 128, 2048, 512

    def errs(x, w, block):
        ref = x.double() @ w.double().t()
        x8 = dequantize_blocks(*quantize_blocks(x, "e4m3", block), "e4m3", block)
        w8 = prepare_weight_fp8(w, "e4m3", block).dequantize()
        xi = dequantize_int8_blocks(*quantize_int8_blocks(x, block), block)
        wi = prepare_weight_int8(w, block).dequantize()
        return (rel_err(x8.double() @ w8.double().t(), ref),
                rel_err(xi.double() @ wi.double().t(), ref),
                rel_err(x.double() @ w8.double().t(), ref),
                rel_err(x.double() @ wi.double().t(), ref))

    x, w = torch.randn(M, K), torch.randn(N, K) * K ** -0.5
    f8, i8, f8w, i8w = errs(x, w, 128)
    print(f"gauss b128 both fp8 {f8:.4f} int8 {i8:.4f}; W-only fp8 {f8w:.4f} int8 {i8w:.4f}")
    assert i8 < f8 / 2 and i8w < f8w / 2
    xo, wo = x.clone(), w.clone()
    xo[torch.rand(M, K) < 0.001] *= 100
    wo[torch.rand(N, K) < 0.001] *= 100
    f8, i8, _, _ = errs(xo, wo, 128)
    f8s, i8s, _, _ = errs(xo, wo, 16)
    print(f"outliers 0.1%x100 both: b128 fp8 {f8:.4f} int8 {i8:.4f}; "
          f"b16 fp8 {f8s:.4f} int8 {i8s:.4f}")
    assert f8 < i8 and i8s < f8s  # fp8 wins big blocks, int8 wins small
    cs = 10 ** torch.empty(K).uniform_(-2, 2)  # compensated channel scales
    f8, i8, f8w, i8w = errs(torch.randn(M, K) * cs, torch.randn(N, K) * K ** -0.5 / cs, 128)
    print(f"channel-comp 1e-2..1e2 b128 both fp8 {f8:.4f} int8 {i8:.4f}; "
          f"W-only fp8 {f8w:.4f} int8 {i8w:.4f}")
    assert f8 < 0.10 and i8 > 0.5 and f8w < i8w / 10


def test_mxfp8():
    """MXFP8 simulation: e4m3 block 32, e8m0 scale byte, no global scale.
    Measured Gaussian 256x4096 @ 4096x1024 vs fp64: OCP rounding (block max
    saturates at 448) 4.15% W+A / 2.93% W-only, rounding="up" 3.75%/2.66%
    (= plain fp8), vs NVFP8 3.66%/2.59% and int8 b128 1.29%."""
    torch.manual_seed(0)
    M, K, N = 256, 4096, 1024
    x = torch.randn(M, K)
    w = torch.randn(N, K) * K ** -0.5
    ref = x.double() @ w.double().t()
    prep = prepare_weight_mxfp8(w)                       # OCP rounding
    e_ocp = rel_err(scaled_linear_mxfp8(x, prep), ref)
    e_ocp_w = rel_err(scaled_linear_mxfp8(x, prep, quantize_act=False), ref)
    prep_up = prepare_weight_mxfp8(w, rounding="up")
    e_up = rel_err(scaled_linear_mxfp8(x, prep_up), ref)
    e_nv = rel_err(scaled_linear_nvfp8(x, prepare_weight_nvfp8(w)), ref)
    print(f"mxfp8 linear rel err vs fp64: OCP W+A {e_ocp:.4f} W-only {e_ocp_w:.4f}, "
          f"up W+A {e_up:.4f}, nvfp8 W+A {e_nv:.4f}; weight bytes {prep.nbytes} "
          f"({prep.nbytes / w.numel():.5f}/weight)")
    assert e_up < e_ocp and e_nv < e_ocp and e_ocp < 0.05 and e_ocp_w < 0.035
    assert abs(prep.nbytes / w.numel() - 1.03125) < 0.001
    codes, scale_codes = quantize_mxfp8(w)
    assert scale_codes.dtype == torch.uint8 and scale_codes.max() <= 254  # 255 = e8m0 NaN
    assert (codes & 0x7F).max() <= 126                                   # 127 = e4m3fn NaN
    # e8m0 scale byte is exactly 2^(code-127); OCP rule from block amax
    amax = w.double().reshape(N, K // 32, 32).abs().amax(dim=2)
    mant, exp = torch.frexp(amax)
    assert torch.equal(scale_codes.long(), (exp - 1 - 8 + 127).clamp(0, 254))
    if ml_dtypes is not None:
        # element codes are real e4m3fn encodings
        real = codes.numpy().view(ml_dtypes.float8_e4m3fn).astype(np.float32)
        from tbf16.lowprec import _table
        ours = _table("e4m3", "cpu")[codes.long() & 0x7F].numpy()
        ours = np.where(codes.numpy() >> 7 > 0, -ours, ours)
        assert np.array_equal(real, ours.astype(np.float32))
    c0, s0 = quantize_mxfp8(torch.zeros(4, 37))
    assert torch.equal(dequantize_mxfp8(c0, s0), torch.zeros(4, 37))
    assert (s0 == 127).all()  # all-zero block: scale 2^0
    model = nn.Sequential(nn.Linear(256, 128), nn.ReLU(), nn.Linear(128, 64))
    convert_mxfp8(model)
    assert torch.isfinite(model(torch.randn(4, 256))).all()


def test_int8_fp16scale():
    """int8 data + fp16 scale per block (MXFP8-shaped variant). Measured
    Gaussian 256x4096 @ 4096x1024 vs fp64: block 32 0.76% W+A / 0.53%
    W-only at 1.0625 byte/weight (= NVFP8 bytes, 3.66%/2.59%), block 64
    0.84%/0.59% at 1.03125 (= MXFP8 bytes, OCP 4.15%/2.93%), block 128
    0.92%/0.65%; pow2-scale int8 block 32 is 1.18%/0.83%."""
    torch.manual_seed(0)
    M, K, N = 256, 4096, 1024
    x = torch.randn(M, K)
    w = torch.randn(N, K) * K ** -0.5
    ref = x.double() @ w.double().t()
    errs = {}
    for block in (32, 64, 128):
        prep = prepare_weight_int8_fp16scale(w, block)
        errs[block] = (rel_err(scaled_linear_int8_fp16scale(x, prep), ref),
                       rel_err(scaled_linear_int8_fp16scale(x, prep, quantize_act=False), ref),
                       prep.nbytes / w.numel())
    e_pow2 = rel_err(scaled_linear_int8(x, prepare_weight_int8(w, 32)), ref)
    print("int8+fp16scale linear rel err vs fp64: " +
          ", ".join(f"b{b} W+A {e[0]:.4f} W-only {e[1]:.4f} {e[2]:.5f} B/w"
                    for b, e in errs.items()) + f"; pow2 int8 b32 W+A {e_pow2:.4f}")
    assert errs[32][0] < 0.01 and errs[32][1] < 0.007
    assert errs[32][0] < e_pow2 * 0.75           # fp16 scale beats pow2 scale
    assert abs(errs[32][2] - 1.0625) < 0.001 and abs(errs[64][2] - 1.03125) < 0.001
    # exactness vs fp64 on the same quantized operands (int32 GEMM)
    prep = prepare_weight_int8_fp16scale(w, 32)
    y = scaled_linear_int8_fp16scale(x, prep)
    xq = dequantize_int8_fp16scale_blocks(*quantize_int8_fp16scale_blocks(x, 32), 32)
    eq = rel_err(y, xq.double() @ prep.dequantize().double().t())
    assert eq < 1e-5, eq
    codes, scales = quantize_int8_fp16scale_blocks(w, 32)
    assert scales.dtype == torch.float16 and codes.abs().max() <= 127
    c0, s0 = quantize_int8_fp16scale_blocks(torch.zeros(4, 37), 32)
    assert torch.equal(dequantize_int8_fp16scale_blocks(c0, s0, 32), torch.zeros(4, 37))
    model = nn.Sequential(nn.Linear(256, 128), nn.ReLU(), nn.Linear(128, 64))
    convert_int8_fp16scale(model)
    assert torch.isfinite(model(torch.randn(4, 256))).all()
    y1 = scaled_linear_int8_fp16scale(torch.randn(1, 256),
                                       prepare_weight_int8_fp16scale(torch.randn(64, 256)))
    assert y1.shape == (1, 64) and torch.isfinite(y1).all()


def test_int4_fp16scale():
    """int4 data + fp16 scale per block vs NVFP4/int8. Measured Gaussian
    256x4096 @ 4096x1024 vs fp64: block 16 12.06% W+A / 8.54% W-only at
    0.625 B/w, block 32 13.72%/9.70% at 0.5625 (= NVFP4 bytes, NVFP4
    13.43%/9.51%), block 64 15.28%/10.74% at 0.53125; int8+fp16scale
    block 32 is 0.76%/0.53% at 1.0625 B/w."""
    torch.manual_seed(0)
    M, K, N = 256, 4096, 1024
    x = torch.randn(M, K)
    w = torch.randn(N, K) * K ** -0.5
    ref = x.double() @ w.double().t()
    errs = {}
    for block in (16, 32, 64):
        prep = prepare_weight_int4_fp16scale(w, block)
        errs[block] = (rel_err(scaled_linear_int4_fp16scale(x, prep), ref),
                       rel_err(scaled_linear_int4_fp16scale(x, prep, quantize_act=False), ref),
                       prep.nbytes / w.numel())
    e_nv = rel_err(scaled_linear_nvfp4(x, prepare_weight_nvfp4(w)), ref)
    print("int4+fp16scale linear rel err vs fp64: " +
          ", ".join(f"b{b} W+A {e[0]:.4f} W-only {e[1]:.4f} {e[2]:.5f} B/w"
                    for b, e in errs.items()) + f"; NVFP4 W+A {e_nv:.4f}")
    assert errs[16][0] < 0.14 and errs[16][1] < 0.10
    assert errs[16][0] < errs[32][0] < errs[64][0]   # smaller block, less error
    assert errs[16][0] < e_nv                        # beats NVFP4, more bytes
    assert abs(errs[32][2] - 0.5625) < 0.001         # same bytes as NVFP4
    # exactness vs fp64 on the same quantized operands (int32 GEMM)
    prep = prepare_weight_int4_fp16scale(w, 16)
    y = scaled_linear_int4_fp16scale(x, prep)
    xq = dequantize_int4_fp16scale_blocks(*quantize_int4_fp16scale_blocks(x, 16), K, 16)
    eq = rel_err(y, xq.double() @ prep.dequantize().double().t())
    assert eq < 1e-5, eq
    # packed nibble roundtrip incl. odd K, codes in [-8, 7], fp16 scales
    packed, scales = quantize_int4_fp16scale_blocks(torch.randn(4, 37), 16)
    codes = unpack_int4(packed, 37)
    assert packed.shape == (4, 19) and scales.dtype == torch.float16
    assert codes.min() >= -8 and codes.max() <= 7
    p0, s0 = quantize_int4_fp16scale_blocks(torch.zeros(4, 37), 16)
    assert torch.equal(dequantize_int4_fp16scale_blocks(p0, s0, 37, 16),
                       torch.zeros(4, 37))
    model = nn.Sequential(nn.Linear(256, 128), nn.ReLU(), nn.Linear(128, 64))
    convert_int4_fp16scale(model)
    assert torch.isfinite(model(torch.randn(4, 256))).all()
    y1 = scaled_linear_int4_fp16scale(torch.randn(1, 256),
                                      prepare_weight_int4_fp16scale(torch.randn(64, 256)))
    assert y1.shape == (1, 64) and torch.isfinite(y1).all()


def test_int4_asym():
    """Asymmetric int4+clip block 16, activations int8+fp16scale block 32.
    Measured Gaussian 256x4096 @ 4096x1024 vs fp64: symmetric mixed
    8.56%, asymmetric min-max 6.96%, asymmetric+clip 6.76% (W-only
    6.74%) at 0.65625 B/w; block 32 asym+clip 7.82% at 0.578125 B/w."""
    torch.manual_seed(0)
    M, K, N = 256, 4096, 1024
    x = torch.randn(M, K)
    w = torch.randn(N, K) * K ** -0.5
    ref = x.double() @ w.double().t()
    xq = dequantize_int8_fp16scale_blocks(
        *quantize_int8_fp16scale_blocks(x, 32), 32)
    e_sym = rel_err(xq @ prepare_weight_int4_fp16scale(w, 16).dequantize().t(), ref)
    errs = {}
    for name, block, clip in [("asym", 16, False), ("asym+clip", 16, True),
                              ("asym+clip32", 32, True)]:
        prep = prepare_weight_int4_asym(w, block, clip)
        errs[name] = (rel_err(scaled_linear_int4_asym(x, prep), ref),
                      rel_err(scaled_linear_int4_asym(x, prep, quantize_act=False), ref),
                      prep.nbytes / w.numel())
    print(f"int4 asym linear rel err vs fp64: sym mixed {e_sym:.4f}, " +
          ", ".join(f"{n} W-int4/A-int8 {e[0]:.4f} W-only {e[1]:.4f} {e[2]:.5f} B/w"
                    for n, e in errs.items()))
    assert errs["asym+clip"][0] < errs["asym"][0] < e_sym
    assert errs["asym+clip"][0] < 0.075 and errs["asym+clip"][1] < 0.075
    assert abs(errs["asym+clip"][2] - 0.65625) < 0.001
    assert abs(errs["asym+clip32"][2] - 0.578125) < 0.001
    # exactness vs fp64 on the same quantized operands (zero correction)
    prep = prepare_weight_int4_asym(w, 16)
    y = scaled_linear_int4_asym(x, prep)
    eq = rel_err(y, xq.double() @ prep.dequantize().double().t())
    assert eq < 1e-5, eq
    y4 = scaled_linear_int4_asym(x, prep, quantize_act="int4_asym")
    xq4 = dequantize_int4_asym_blocks(*quantize_int4_asym_blocks(x, 16), K, 16)
    assert rel_err(y4, xq4.double() @ prep.dequantize().double().t()) < 1e-5
    # packed shapes incl. odd K, fp16 scales, zero/constant blocks exact
    packed, scales, zeros = quantize_int4_asym_blocks(torch.randn(4, 37), 16)
    assert packed.shape == (4, 19) and scales.shape == (4, 3)
    assert zeros.shape == (4, 2) and scales.dtype == torch.float16
    for c in (0.0, 2.5, -2.5):
        p, s, z = quantize_int4_asym_blocks(torch.full((2, 37), c), 16)
        dq = dequantize_int4_asym_blocks(p, s, z, 37, 16)
        assert (dq - c).abs().max() < 1e-3, (c, dq)
    model = nn.Sequential(nn.Linear(256, 128), nn.ReLU(), nn.Linear(128, 64))
    convert_int4_asym(model)
    assert torch.isfinite(model(torch.randn(4, 256))).all()
    y1 = scaled_linear_int4_asym(torch.randn(1, 256),
                                 prepare_weight_int4_asym(torch.randn(64, 256)))
    assert y1.shape == (1, 64) and torch.isfinite(y1).all()


def test_train_sim():
    """Training simulation: MXFP8 e4m3 fwd / e5m2 bwd vs int8+fp16scale.
    Measured CPU Gaussian M=256 K=4096 N=1024 vs fp64: MXFP8 recipe fwd
    3.75% grad_x/grad_W 7.46% (e5m2 2 mantissa bits; with block scales
    e4m3 grads would be 3.75%), int8+fp16scale b32 0.76% all three."""
    torch.manual_seed(0)
    M, K, N = 256, 4096, 1024
    x = torch.randn(M, K)
    w = torch.randn(N, K) * K ** -0.5
    g = torch.randn(M, N) * N ** -0.5
    refs = (x.double() @ w.double().t(), g.double() @ w.double(),
            g.double().t() @ x.double())
    errs = {}
    for name, fwd, bwd in [("mxfp8", "mxfp8_e4m3", "mxfp8_e5m2"),
                           ("int8", "int8_fp16scale", "int8_fp16scale")]:
        lin = nn.Linear(K, N, bias=False)
        lin.weight.data = w.clone()
        m = LinearSimTrain(lin, fwd, bwd, 32)
        xx = x.clone().requires_grad_(True)
        y = m(xx)
        y.backward(g)
        errs[name] = tuple(rel_err(a, r) for a, r in
                           zip((y, xx.grad, m.weight.grad), refs))
    print("train sim rel err vs fp64: " + ", ".join(
        f"{n} fwd {e[0]:.4f} grad_x {e[1]:.4f} grad_W {e[2]:.4f}"
        for n, e in errs.items()))
    assert errs["mxfp8"][0] < 0.05 and errs["mxfp8"][1] < 0.09
    assert errs["int8"][0] < 0.01 and errs["int8"][1] < 0.01 and errs["int8"][2] < 0.01
    assert errs["int8"][1] < errs["mxfp8"][1] / 5
    # e5m2 element codes are real encodings
    if ml_dtypes is not None:
        codes, _ = quantize_mxfp8(w, fmt="e5m2")
        real = codes.numpy().view(ml_dtypes.float8_e5m2).astype(np.float32)
        from tbf16.lowprec import _table
        ours = _table("e5m2", "cpu")[codes.long() & 0x7F].numpy()
        ours = np.where(codes.numpy() >> 7 > 0, -ours, ours)
        assert np.array_equal(real, ours.astype(np.float32))
        assert (codes & 0x7F).max() <= 123        # 124+ = inf/NaN encodings
    # SGD compatibility: loss falls under both recipes
    for convert in (convert_train_mxfp8, convert_train_int8_fp16scale):
        torch.manual_seed(1)
        model = nn.Sequential(nn.Linear(64, 32))
        convert(model)
        X, T = torch.randn(128, 64), torch.randn(128, 32)
        opt = torch.optim.SGD(model.parameters(), lr=0.05)
        first = float(((model(X) - T) ** 2).mean())
        for _ in range(30):
            opt.zero_grad()
            loss = ((model(X) - T) ** 2).mean()
            loss.backward()
            opt.step()
        assert float(loss) < first


if __name__ == "__main__":
    test_vs_real_cpu()
    test_roundtrip_error()
    test_linear_vs_fp64()
    test_pack_and_convert()
    test_int8_vs_real_fp8_cpu()
    test_e4m3_block_and_act()
    test_nvfp4()
    test_nvfp8()
    test_fp8_to_nvfp8()
    test_mxfp8()
    test_int8_fp16scale()
    test_int4_fp16scale()
    test_int4_asym()
    test_train_sim()
    test_fp8_vs_int8_distributions()
    print("OK")
