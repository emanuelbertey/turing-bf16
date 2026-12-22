"""fp8/fp4 emulation on fp16 tensor cores, next to the bf16 path in ops.py.

Turing (sm_75, Tesla T4) tensor cores do fp16, int8 and int4. They do NOT do
fp8 or fp4: there is no fp8/fp4 MMA instruction, and torch/cuBLAS/cuDNN have
no fp8/fp4 GEMM kernel for sm_75 (torch._scaled_mm and friends need sm_89+).
So this module applies tbf16's strategy in reverse: values are *stored* as
fp8 (e4m3/e5m2, 1 byte) or fp4 (e2m1, half a byte), each block of a row gets
an exact power-of-two scale, blocks are dequantized to fp16 (normalized to
<= 1 so the fp16 GEMM output cannot overflow), the GEMM runs on the fp16
tensor cores with fp32 accumulation, and the scales are undone per block.

Honest limit: the math is fp16 math, so this is never faster than native fp16
GEMM at the same shape. The win is memory and bandwidth: weights occupy 1/2
(fp8) or 1/4 (fp4) of bf16/fp16, which helps weight-bound decoding and lets
bigger models fit. Precision is fp8/fp4 precision, not bf16 precision.

Measured (CPU, Gaussian 256x4096 @ 4096x1024, linear rel err vs fp64):
e4m3 block 128/64/32/16 all give 3.749% -- smaller blocks do NOT help fp8,
because e4m3 error is relative (3 mantissa bits), not range-limited like
int8; the same holds with channel scales, Student-t and sparse outliers.
Optimal (non-power-of-two) scales only reach 3.55% at block 16, and keeping
the top 5% of weights exact only 3.42%. What does help: not quantizing the
activations (quantize_act=False, W8A16-style): 3.749% -> 2.65%, one GEMM
instead of K/block, same 1 byte/weight. int8 blocks (below) reach 1.29%.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

# format -> (exponent bits, mantissa bits, max finite value, has inf/nan encoding)
_FORMATS = {
    "e4m3": (4, 3, 448.0, False),      # OCP e4m3fn: no inf, NaN is S.1111.111
    "e5m2": (5, 2, 57344.0, True),     # IEEE-like: inf and NaN exist
    "e2m1": (2, 1, 6.0, False),        # OCP e2m1: values 0,.5,1,1.5,2,3,4,6
}


def _magnitudes(fmt):
    """Sorted finite non-negative values of the format, as a float64 list."""
    ebits, mbits, maxv, _ = _FORMATS[fmt]
    bias = 2 ** (ebits - 1) - 1
    vals = []
    for e in range(2 ** ebits):
        for m in range(2 ** mbits):
            if e == 0:
                v = (m / 2 ** mbits) * 2.0 ** (1 - bias)
            elif fmt == "e4m3" and e == 15 and m == 7:
                continue  # NaN encoding
            elif fmt == "e5m2" and e == 31:
                continue  # inf/NaN
            else:
                v = (1 + m / 2 ** mbits) * 2.0 ** (e - bias)
            if v <= maxv:
                vals.append(v)
    return sorted(set(vals))


_TABLES = {fmt: _magnitudes(fmt) for fmt in _FORMATS}


def _table(fmt, device):
    return torch.tensor(_TABLES[fmt], dtype=torch.float64, device=device)


def _block_scale_exp(amax, fmt):
    """Power-of-two scale exponent s (per block) with amax / 2^s in (max/2, max].
    Built from frexp exponent bits, like ops.py: no log2 approximations."""
    maxv = _FORMATS[fmt][2]
    # maxv = frac * 2^E with frac in [0.5, 1)
    frac, E = math.frexp(maxv)
    mant, exp = torch.frexp(amax.double())  # amax = mant * 2^exp, mant in [0.5, 1)
    s = exp - E
    s = torch.where(mant > frac, s + 1, s)  # would exceed maxv: scale one more bit
    return torch.where(amax > 0, s, torch.zeros_like(s))


def quantize_blocks(x, fmt, block=128):
    """(R, K) float -> (codes uint8 (R, K), scale_exp int32 (R, ceil(K/block))).

    Each row is split into blocks along K; each block gets one power-of-two
    scale. Codes are sign<<7 | magnitude index for fp8, sign<<3 | magnitude
    index (a nibble, unpacked) for fp4. Rounding is round-to-nearest-even on
    the format's value table, matching CPU fp8/fp4 conversion (ml_dtypes /
    torch float8 dtypes) for in-range values; see tests/test_lowprec.py.
    """
    assert x.dim() == 2
    R, K = x.shape
    nb = math.ceil(K / block)
    pad = nb * block - K
    xf = x.double()
    if pad:
        xf = F.pad(xf, (0, pad))
    xb = xf.reshape(R, nb, block)
    amax = xb.abs().amax(dim=2)
    s = _block_scale_exp(amax, fmt)                       # (R, nb)
    scaled = xb / torch.ldexp(torch.ones_like(amax), s)[:, :, None]
    table = _table(fmt, x.device)
    mag = scaled.abs()
    idx = torch.searchsorted(table, mag.contiguous())
    idx = idx.clamp(1, len(table) - 1)
    lo, hi = table[idx - 1], table[idx]
    # nearest; ties go to the even magnitude index (RNE on the encoding)
    pick_hi = (mag - lo > hi - mag) | ((mag - lo == hi - mag) & (idx % 2 == 1))
    mag_idx = torch.where(pick_hi, idx, idx - 1)
    sign_bit = 7 if fmt != "e2m1" else 3
    codes = (mag_idx | ((scaled < 0).long() << sign_bit)).to(torch.uint8)
    return codes.reshape(R, nb * block)[:, :K].contiguous(), s.to(torch.int32)


def dequantize_blocks(codes, scale_exp, fmt, block=128, dtype=torch.float32):
    """Inverse of quantize_blocks: codes (R, K) + scales -> (R, K) float."""
    R, K = codes.shape
    nb = scale_exp.shape[1]
    pad = nb * block - K
    c = codes.long()
    if pad:
        c = F.pad(c, (0, pad))
    sign_bit = 7 if fmt != "e2m1" else 3
    table = _table(fmt, codes.device)
    mag = table[c & ((1 << sign_bit) - 1)]
    vals = torch.where(c >> sign_bit > 0, -mag, mag).reshape(R, nb, block)
    vals = vals * torch.ldexp(torch.ones_like(vals[:, :, 0]), scale_exp.long())[:, :, None]
    return vals.reshape(R, nb * block)[:, :K].to(dtype)


def pack_fp4(codes):
    """fp4 nibble codes (R, K) -> uint8 (R, ceil(K/2)), low nibble first."""
    if codes.shape[1] % 2:
        codes = F.pad(codes, (0, 1))
    return (codes[:, 0::2] | (codes[:, 1::2] << 4)).contiguous()


def unpack_fp4(packed, K):
    """Inverse of pack_fp4."""
    lo = packed & 0xF
    hi = packed >> 4
    codes = torch.stack([lo, hi], dim=2).reshape(packed.shape[0], -1)
    return codes[:, :K].contiguous()


class _Prepared:
    """Quantized weight: packed codes + per-block scale exponents."""

    def __init__(self, w, fmt, block):
        self.fmt, self.block, self.shape = fmt, block, w.shape
        codes, self.scale_exp = quantize_blocks(w.contiguous(), fmt, block)
        self.codes = pack_fp4(codes) if fmt == "e2m1" else codes

    def unpacked(self):
        if self.fmt == "e2m1":
            return unpack_fp4(self.codes, self.shape[1])
        return self.codes

    def dequantize(self, dtype=torch.float32):
        return dequantize_blocks(self.unpacked(), self.scale_exp, self.fmt, self.block, dtype)

    @property
    def nbytes(self):
        return self.codes.numel() + self.scale_exp.numel() * 4


def prepare_weight_fp8(w, fmt="e4m3", block=128):
    """nn.Linear weight (N, K) -> fp8 codes (1 byte/weight) + block scales. Once."""
    assert fmt in ("e4m3", "e5m2")
    return _Prepared(w, fmt, block)


def prepare_weight_fp4(w, block=128):
    """nn.Linear weight (N, K) -> packed fp4 codes (half byte/weight) + block scales."""
    return _Prepared(w, "e2m1", block)


@torch.autocast("cuda", enabled=False)  # autocast would turn the fp16 GEMM back into bf16
def _lowprec_linear(x, prep, bias=None):
    """y = x @ W^T + b with x quantized per row-block and W pre-quantized.

    Per K-block: fp16 GEMM of values normalized by the format max (so |C| <=
    block, no fp16 overflow), fp32 accumulation across blocks, scales undone
    in fp32. On CUDA the GEMM is cuBLAS fp16 tensor cores; on CPU it is the
    same math in fp16/fp32, which is what the CPU reference tests check.
    """
    fmt, block = prep.fmt, prep.block
    maxv = _FORMATS[fmt][2]
    shape = x.shape
    x2 = x.reshape(-1, shape[-1]).contiguous()
    M, K = x2.shape
    N = prep.shape[0]
    x_codes, x_s = quantize_blocks(x2, fmt, block)
    w_codes = prep.unpacked()
    out = torch.zeros((M, N), device=x.device, dtype=torch.float32)
    for b in range(x_s.shape[1]):
        k0, k1 = b * block, min(K, (b + 1) * block)
        # dequantized block values / maxv, in fp16: exactly representable ratios
        # are not required, fp16 has 11 significand bits vs fp8's 4 / fp4's 2.
        xb = dequantize_blocks(x_codes[:, k0:k1], torch.zeros_like(x_s[:, b:b + 1]), fmt,
                               block=k1 - k0) / maxv
        wb = dequantize_blocks(w_codes[:, k0:k1], torch.zeros_like(prep.scale_exp[:, b:b + 1]),
                               fmt, block=k1 - k0) / maxv
        c = xb.half() @ wb.half().t()          # fp16 tensor cores on sm_75
        scale = torch.ldexp(torch.ones((M, N), device=x.device),
                            x_s[:, b:b + 1].long() + prep.scale_exp[None, :, b].long())
        out += c.float() * scale * (maxv * maxv)
    if bias is not None:
        out += bias.float()
    return out.reshape(*shape[:-1], N).to(x.dtype)


@torch.autocast("cuda", enabled=False)
def _weight_only_linear(x, prep, bias=None):
    """y = x @ W^T + b, W stored fp8/fp4, x NOT quantized (W8A16-style).

    Measured e4m3 linear rel err vs fp64: 2.65% vs 3.749% quantizing x too
    (block size does not change either number; see module doc). One fp16
    GEMM: x rows and dequantized W rows are scaled by exact powers of two
    (amax into [0.5, 1)) so neither side can overflow fp16, fp32 output,
    scales undone in fp32. Dequantized fp8/fp4 values are exact in fp16
    after a power-of-two scale (<= 3 mantissa bits vs fp16's 10)."""
    shape = x.shape
    x2 = x.reshape(-1, shape[-1]).contiguous().float()
    w = prep.dequantize()                                  # (N, K) fp32
    def row_scale(t):
        amax = t.abs().amax(dim=1)
        mant, exp = torch.frexp(amax)
        exp = torch.where(amax > 0, exp, torch.zeros_like(exp))
        return t / torch.ldexp(torch.ones_like(amax), exp)[:, None], exp
    xs, xe = row_scale(x2)
    ws, we = row_scale(w)
    c = xs.half() @ ws.half().t()                          # fp16 tensor cores
    out = c.float() * torch.ldexp(torch.ones_like(c, dtype=torch.float32),
                                  xe[:, None] + we[None, :])
    if bias is not None:
        out += bias.float()
    return out.reshape(*shape[:-1], prep.shape[0]).to(x.dtype)


def scaled_linear_fp8(x, prep, bias=None, quantize_act=True):
    """fp8 (e4m3/e5m2) linear, W from prepare_weight_fp8. quantize_act=False
    keeps x in fp16: measured 2.65% vs 3.749% linear rel err (e4m3, CPU)."""
    if not quantize_act:
        return _weight_only_linear(x, prep, bias)
    return _lowprec_linear(x, prep, bias)


def scaled_linear_fp4(x, prep, bias=None, quantize_act=True):
    """fp4 (e2m1) linear, W from prepare_weight_fp4. See scaled_linear_fp8."""
    if not quantize_act:
        return _weight_only_linear(x, prep, bias)
    return _lowprec_linear(x, prep, bias)


class LinearFP8(nn.Module):
    """nn.Linear with fp8 weight storage, fp16 tensor-core math (see module doc)."""

    def __init__(self, lin, fmt="e4m3", block=128, quantize_act=True):
        super().__init__()
        self.in_features, self.out_features = lin.in_features, lin.out_features
        prep = prepare_weight_fp8(lin.weight.data, fmt, block)
        self.fmt, self.block, self.quantize_act = fmt, block, quantize_act
        self.register_buffer("codes", prep.codes)
        self.register_buffer("scale_exp", prep.scale_exp)
        self.bias = lin.bias

    def _prep(self):
        p = _Prepared.__new__(_Prepared)
        p.fmt, p.block = self.fmt, self.block
        p.shape = (self.out_features, self.in_features)
        p.codes, p.scale_exp = self.codes, self.scale_exp
        return p

    @property
    def weight(self):
        return self._prep().dequantize(torch.bfloat16)

    def forward(self, x):
        return scaled_linear_fp8(x, self._prep(), self.bias, self.quantize_act)

    def extra_repr(self):
        return f"in_features={self.in_features}, out_features={self.out_features}, fmt={self.fmt}, block={self.block}"


class LinearFP4(LinearFP8):
    """nn.Linear with packed fp4 weight storage, fp16 tensor-core math."""

    def __init__(self, lin, block=128, quantize_act=True):
        nn.Module.__init__(self)
        self.quantize_act = quantize_act
        self.in_features, self.out_features = lin.in_features, lin.out_features
        prep = prepare_weight_fp4(lin.weight.data, block)
        self.fmt, self.block = "e2m1", block
        self.register_buffer("codes", prep.codes)
        self.register_buffer("scale_exp", prep.scale_exp)
        self.bias = lin.bias

    def forward(self, x):
        return scaled_linear_fp4(x, self._prep(), self.bias, self.quantize_act)


def _convert_lowprec(model, make):
    owners = {}
    for mod in model.modules():
        for p in mod.parameters(recurse=False):
            owners[id(p)] = owners.get(id(p), 0) + 1
    for mod in list(model.modules()):
        for cname, child in list(mod.named_children()):
            if type(child) is nn.Linear and owners[id(child.weight)] == 1:
                setattr(mod, cname, make(child))
    return model


def convert_fp8(model, fmt="e4m3", block=128, quantize_act=True):
    """Replace every nn.Linear with LinearFP8, in place. Unlike convert(), this
    is a precision/memory tradeoff, not a speedup: math stays fp16. Works on
    CPU too (reference/testing); on Turing the GEMMs use fp16 tensor cores."""
    return _convert_lowprec(model, lambda lin: LinearFP8(lin, fmt, block, quantize_act))


def convert_fp4(model, block=128, quantize_act=True):
    """Replace every nn.Linear with LinearFP4 (packed e2m1), in place."""
    return _convert_lowprec(model, lambda lin: LinearFP4(lin, block, quantize_act))


# --- NVFP4 simulation -------------------------------------------------------
# NVFP4 (NVIDIA, Blackwell) is e2m1 elements in blocks of 16 along K, one fp8
# e4m3 scale per block, and one fp32 global scale per tensor:
#   value = e2m1_code * e4m3_block_scale * global_scale
#   global_scale = tensor_amax / (6 * 448), block scale ~= (block_amax / 6)
#                  / global_scale, rounded to e4m3 (RNE, saturating).
# Turing has no NVFP4 MMA either, so this simulates the format exactly
# (storage: 0.5 byte/element + 1 scale byte per 16 + 4 global bytes =
# 0.5625 byte/weight) and runs the GEMM in fp16 like the fp8/fp4 paths.
# Measured (CPU, Gaussian 256x4096 @ 4096x1024, linear rel err vs fp64):
# plain fp4 block-128 17.65%, fp4 block-16 power-of-two scales 15.92%,
# NVFP4 13.43% quantizing weights+activations, 9.51% weights only
# (quantize_act=False). Better than plain fp4, still far worse than fp8
# e4m3 (3.75% / 2.65%) and int8 blocks (1.29%): 1 mantissa bit is 1 bit.
# The win vs fp8/int8 is bytes: 0.5625 vs 1 byte/weight.

def _nearest_mag(mag, fmt):
    """Round non-negative float64 magnitudes to the format table, RNE.
    Returns (magnitude index, dequantized value). Saturates at format max."""
    table = _table(fmt, mag.device)
    idx = torch.searchsorted(table, mag.contiguous()).clamp(1, len(table) - 1)
    lo, hi = table[idx - 1], table[idx]
    pick_hi = (mag - lo > hi - mag) | ((mag - lo == hi - mag) & (idx % 2 == 1))
    mag_idx = torch.where(pick_hi, idx, idx - 1)
    return mag_idx, torch.where(pick_hi, hi, lo)


def quantize_nvfp4(x, block=16):
    """(R, K) float -> (packed e2m1 codes (R, ceil(K/2)), e4m3 block-scale
    codes uint8 (R, ceil(K/block)), global_scale float).

    Faithful NVFP4: block=16, per-block e4m3 scale, per-tensor fp32 global
    scale. Scale codes are real e4m3fn encodings (magnitude index == encoding
    bits for e4m3fn, NaN code 127 never emitted)."""
    assert x.dim() == 2
    R, K = x.shape
    nb = math.ceil(K / block)
    pad = nb * block - K
    xf = x.double()
    if pad:
        xf = F.pad(xf, (0, pad))
    xb = xf.reshape(R, nb, block)
    amax = xb.abs().amax(dim=2)                            # (R, nb)
    tensor_amax = xf.abs().max()
    if tensor_amax == 0:
        global_scale = 1.0
        scale_codes = torch.zeros((R, nb), dtype=torch.uint8, device=x.device)
        codes = torch.zeros((R, nb * block), dtype=torch.uint8, device=x.device)
        return pack_fp4(codes[:, :K]), scale_codes, global_scale
    # fp32 global scale, as stored; use the stored value for all math below
    global_scale = float((tensor_amax.detach() / (6.0 * 448.0)).float())
    desired = (amax / 6.0) / global_scale                  # e4m3 scale values
    scale_idx, scale_val = _nearest_mag(desired, "e4m3")
    scale_codes = scale_idx.to(torch.uint8)
    eff = scale_val * global_scale                         # (R, nb)
    scaled = torch.where(eff[:, :, None] > 0,
                         xb / torch.where(eff > 0, eff, torch.ones_like(eff))[:, :, None],
                         torch.zeros_like(xb))
    mag_idx, _ = _nearest_mag(scaled.abs(), "e2m1")
    codes = (mag_idx | ((scaled < 0).long() << 3)).to(torch.uint8)
    return pack_fp4(codes.reshape(R, nb * block)[:, :K]), scale_codes, global_scale


def dequantize_nvfp4(packed, scale_codes, global_scale, K, block=16,
                     dtype=torch.float32):
    """Inverse of quantize_nvfp4: packed codes + scales -> (R, K) float."""
    codes = unpack_fp4(packed, K)
    R = codes.shape[0]
    nb = scale_codes.shape[1]
    pad = nb * block - K
    c = codes.long()
    if pad:
        c = F.pad(c, (0, pad))
    table4 = _table("e2m1", codes.device)
    mag = table4[c & 0x7]
    vals = torch.where(c >> 3 > 0, -mag, mag).reshape(R, nb, block)
    table8 = _table("e4m3", codes.device)
    eff = table8[scale_codes.long()] * global_scale   # float or 0-d tensor
    vals = vals * eff[:, :, None]
    return vals.reshape(R, nb * block)[:, :K].to(dtype)


class _PreparedNVFP4:
    """NVFP4 weight: packed e2m1 codes + e4m3 block scales + fp32 global."""

    def __init__(self, w, block=16):
        self.block, self.shape = block, w.shape
        self.codes, self.scale_codes, self.global_scale = \
            quantize_nvfp4(w.contiguous(), block)

    def dequantize(self, dtype=torch.float32):
        return dequantize_nvfp4(self.codes, self.scale_codes, self.global_scale,
                                self.shape[1], self.block, dtype)

    @property
    def nbytes(self):
        return self.codes.numel() + self.scale_codes.numel() + 4


def prepare_weight_nvfp4(w, block=16):
    """nn.Linear weight (N, K) -> NVFP4 storage (0.5625 byte/weight). Once."""
    return _PreparedNVFP4(w, block)


def scaled_linear_nvfp4(x, prep, bias=None, quantize_act=True):
    """NVFP4 linear, W from prepare_weight_nvfp4. quantize_act=True (default,
    real NVFP4 W4A4) also quantizes x per row to NVFP4; False keeps x in
    fp16. Measured 13.43% vs 9.51% linear rel err vs fp64 (Gaussian, CPU).
    Math is one fp16 GEMM on dequantized values (see _weight_only_linear)."""
    if quantize_act:
        shape = x.shape
        x2 = x.reshape(-1, shape[-1]).contiguous()
        packed, scale_codes, gs = quantize_nvfp4(x2, prep.block)
        x = dequantize_nvfp4(packed, scale_codes, gs, shape[-1], prep.block,
                             dtype=torch.float32).reshape(shape)
    return _weight_only_linear(x, prep, bias)


class LinearNVFP4(nn.Module):
    """nn.Linear with NVFP4 weight storage, fp16 tensor-core math."""

    def __init__(self, lin, block=16, quantize_act=True):
        super().__init__()
        self.in_features, self.out_features = lin.in_features, lin.out_features
        prep = prepare_weight_nvfp4(lin.weight.data, block)
        self.block, self.quantize_act = block, quantize_act
        self.register_buffer("codes", prep.codes)
        self.register_buffer("scale_codes", prep.scale_codes)
        self.register_buffer("global_scale",
                             torch.tensor([prep.global_scale], dtype=torch.float32))
        self.bias = lin.bias

    def _prep(self):
        p = _PreparedNVFP4.__new__(_PreparedNVFP4)
        p.block = self.block
        p.shape = (self.out_features, self.in_features)
        p.codes, p.scale_codes = self.codes, self.scale_codes
        p.global_scale = self.global_scale[0]   # 0-d tensor: no host sync
        return p

    @property
    def weight(self):
        return self._prep().dequantize(torch.bfloat16)

    def forward(self, x):
        return scaled_linear_nvfp4(x, self._prep(), self.bias, self.quantize_act)

    def extra_repr(self):
        return f"in_features={self.in_features}, out_features={self.out_features}, block={self.block}"


def convert_nvfp4(model, block=16, quantize_act=True):
    """Replace every nn.Linear with LinearNVFP4, in place. Simulated NVFP4:
    0.5625 byte/weight, fp16 math on Turing (no NVFP4 MMA on sm_75)."""
    return _convert_lowprec(model, lambda lin: LinearNVFP4(lin, block, quantize_act))


# --- NVFP8 simulation -------------------------------------------------------
# NVFP8 as named by NVIDIA in ComfyUI is not new hardware: e4m3 elements in
# blocks of 16 along K, one fp8 e4m3 scale per block, one fp32 global scale
# per tensor (the NVFP4 layout at 8 bits):
#   value = e4m3_code * e4m3_block_scale * global_scale
#   global_scale = tensor_amax / (448 * 448), block scale ~= (block_amax / 448)
#                  / global_scale, rounded to e4m3 (RNE, saturating).
# Turing has no fp8 MMA, so this simulates the format exactly (storage:
# 1 byte/element + 1 scale byte per 16 + 4 global bytes = 1.0625 byte/weight,
# MORE than plain fp8 block-128 at 1.03125) and runs the GEMM in fp16.
# Measured (CPU, Gaussian 256x4096 @ 4096x1024, linear rel err vs fp64):
# NVFP8 3.66% weights+activations, 2.59% weights only, vs plain fp8 e4m3
# block-128 3.75% / 2.66% and int8 block-128 1.29%. The fine block scales buy
# ~2-3% relative error reduction for 3% more bytes; the 3 mantissa bits still
# set the error, same reason smaller pow2 blocks did not help (module doc).

def quantize_nvfp8(x, block=16):
    """(R, K) float -> (e4m3 codes uint8 (R, K), e4m3 block-scale codes
    uint8 (R, ceil(K/block)), global_scale float). Faithful NVFP8 layout:
    block=16, per-block e4m3 scale, per-tensor fp32 global scale. Element
    and scale codes are real e4m3fn encodings (sign<<7 | magnitude index;
    NaN magnitude 127 never emitted)."""
    assert x.dim() == 2
    R, K = x.shape
    nb = math.ceil(K / block)
    pad = nb * block - K
    xf = x.double()
    if pad:
        xf = F.pad(xf, (0, pad))
    xb = xf.reshape(R, nb, block)
    amax = xb.abs().amax(dim=2)                            # (R, nb)
    tensor_amax = xf.abs().max()
    if tensor_amax == 0:
        return (torch.zeros((R, K), dtype=torch.uint8, device=x.device),
                torch.zeros((R, nb), dtype=torch.uint8, device=x.device), 1.0)
    # fp32 global scale, as stored; use the stored value for all math below
    global_scale = float((tensor_amax.detach() / (448.0 * 448.0)).float())
    desired = (amax / 448.0) / global_scale                # e4m3 scale values
    scale_idx, scale_val = _nearest_mag(desired, "e4m3")
    scale_codes = scale_idx.to(torch.uint8)
    eff = scale_val * global_scale                         # (R, nb)
    scaled = torch.where(eff[:, :, None] > 0,
                         xb / torch.where(eff > 0, eff, torch.ones_like(eff))[:, :, None],
                         torch.zeros_like(xb))
    mag_idx, _ = _nearest_mag(scaled.abs(), "e4m3")
    codes = (mag_idx | ((scaled < 0).long() << 7)).to(torch.uint8)
    return codes.reshape(R, nb * block)[:, :K].contiguous(), scale_codes, global_scale


def dequantize_nvfp8(codes, scale_codes, global_scale, block=16,
                     dtype=torch.float32):
    """Inverse of quantize_nvfp8: codes + scales -> (R, K) float."""
    R, K = codes.shape
    nb = scale_codes.shape[1]
    pad = nb * block - K
    c = codes.long()
    if pad:
        c = F.pad(c, (0, pad))
    table = _table("e4m3", codes.device)
    mag = table[c & 0x7F]
    vals = torch.where(c >> 7 > 0, -mag, mag).reshape(R, nb, block)
    eff = table[scale_codes.long()] * global_scale   # float or 0-d tensor
    vals = vals * eff[:, :, None]
    return vals.reshape(R, nb * block)[:, :K].to(dtype)


class _PreparedNVFP8:
    """NVFP8 weight: e4m3 codes + e4m3 block scales + fp32 global."""

    def __init__(self, w, block=16):
        self.block, self.shape = block, w.shape
        self.codes, self.scale_codes, self.global_scale = \
            quantize_nvfp8(w.contiguous(), block)

    def dequantize(self, dtype=torch.float32):
        return dequantize_nvfp8(self.codes, self.scale_codes, self.global_scale,
                                self.block, dtype)

    @property
    def nbytes(self):
        return self.codes.numel() + self.scale_codes.numel() + 4


def prepare_weight_nvfp8(w, block=16):
    """nn.Linear weight (N, K) -> NVFP8 storage (1.0625 byte/weight). Once."""
    return _PreparedNVFP8(w, block)


def scaled_linear_nvfp8(x, prep, bias=None, quantize_act=True):
    """NVFP8 linear, W from prepare_weight_nvfp8. quantize_act=True (default)
    also quantizes x per row to NVFP8; False keeps x in fp16. Measured
    3.66% vs 2.59% linear rel err vs fp64 (Gaussian, CPU). Math is one fp16
    GEMM on dequantized values (see _weight_only_linear)."""
    if quantize_act:
        shape = x.shape
        x2 = x.reshape(-1, shape[-1]).contiguous()
        codes, scale_codes, gs = quantize_nvfp8(x2, prep.block)
        x = dequantize_nvfp8(codes, scale_codes, gs, prep.block,
                             dtype=torch.float32).reshape(shape)
    return _weight_only_linear(x, prep, bias)


class LinearNVFP8(nn.Module):
    """nn.Linear with NVFP8 weight storage, fp16 tensor-core math."""

    def __init__(self, lin, block=16, quantize_act=True):
        super().__init__()
        self.in_features, self.out_features = lin.in_features, lin.out_features
        prep = prepare_weight_nvfp8(lin.weight.data, block)
        self.block, self.quantize_act = block, quantize_act
        self.register_buffer("codes", prep.codes)
        self.register_buffer("scale_codes", prep.scale_codes)
        self.register_buffer("global_scale",
                             torch.tensor([prep.global_scale], dtype=torch.float32))
        self.bias = lin.bias

    def _prep(self):
        p = _PreparedNVFP8.__new__(_PreparedNVFP8)
        p.block = self.block
        p.shape = (self.out_features, self.in_features)
        p.codes, p.scale_codes = self.codes, self.scale_codes
        p.global_scale = self.global_scale[0]   # 0-d tensor: no host sync
        return p

    @property
    def weight(self):
        return self._prep().dequantize(torch.bfloat16)

    def forward(self, x):
        return scaled_linear_nvfp8(x, self._prep(), self.bias, self.quantize_act)

    def extra_repr(self):
        return f"in_features={self.in_features}, out_features={self.out_features}, block={self.block}"


def convert_nvfp8(model, block=16, quantize_act=True):
    """Replace every nn.Linear with LinearNVFP8, in place. Simulated NVFP8:
    1.0625 byte/weight, fp16 math on Turing (no fp8 MMA on sm_75)."""
    return _convert_lowprec(model, lambda lin: LinearNVFP8(lin, block, quantize_act))


def fp8_to_nvfp8(prep, block=16):
    """fp8 e4m3 weight (prepare_weight_fp8, e.g. block 128) -> NVFP8 block 16.

    Exact transcode, no requantization: the e4m3 element codes are kept
    as-is, each source block's power-of-two scale 2^s is split into the
    NVFP8 fp32 global scale 2^g times an e4m3 block scale 2^(s-g) (powers
    of two from 2^-9 to 2^8 are exact e4m3 values), repeated over the
    block-16 sub-blocks. Dequantized values are bit-identical, so the
    error vs the original weights does not change at all: converting
    already-quantized fp8 to NVFP8 cannot recover precision the fp8
    rounding already lost (direct NVFP8 from the original weights is
    slightly better; see the NVFP8 numbers above). Only if the source
    scale exponents span more than 17 octaves (no single global scale
    fits every block scale in e4m3) does it fall back to dequantize +
    requantize, which adds a second rounding.
    """
    assert prep.fmt == "e4m3", prep.fmt
    assert prep.block % block == 0, (prep.block, block)
    R, K = prep.shape
    ratio = prep.block // block
    # source scale exponent per NVFP8 block
    s = prep.scale_exp.repeat_interleave(ratio, dim=1)[:, :math.ceil(K / block)]
    codes = prep.codes
    # blocks whose codes are all zero are zero under any scale: exclude
    # them from the exponent range (their stored scale_exp is a dummy 0)
    nb = s.shape[1]
    pad = nb * block - K
    c = F.pad(codes.long(), (0, pad)) if pad else codes.long()
    nonzero = (c & 0x7F).reshape(R, nb, block).amax(dim=2) > 0
    if nonzero.any():
        s_min = int(s[nonzero].min())
        s_max = int(s[nonzero].max())
    else:
        s_min = s_max = 0
    if s_max - s_min > 17 or not -118 <= s_max <= 135:  # global 2^(s_max-8) must fit fp32
        return prepare_weight_nvfp8(prep.dequantize(), block)
    g = s_max - 8                       # largest block scale = 2^8, exact e4m3
    pow2_idx = {int(math.log2(v)): i for i, v in enumerate(_TABLES["e4m3"])
                if v > 0 and math.log2(v) == int(math.log2(v))}
    lut = torch.zeros(18, dtype=torch.uint8, device=codes.device)
    for e in range(-9, 9):
        lut[e + 9] = pow2_idx[e]
    scale_codes = torch.where(nonzero, lut[(s - g + 9).clamp(0, 17)],
                              torch.zeros_like(s, dtype=torch.uint8))
    out = _PreparedNVFP8.__new__(_PreparedNVFP8)
    out.block, out.shape = block, prep.shape
    out.codes = codes.clone()
    out.scale_codes = scale_codes.contiguous()
    out.global_scale = 2.0 ** g
    return out


def convert_fp8_to_nvfp8(model, block=16):
    """Replace every LinearFP8 (e4m3) in model with LinearNVFP8, in place,
    transcoding the stored fp8 weights exactly (see fp8_to_nvfp8)."""
    for mod in list(model.modules()):
        for cname, child in list(mod.named_children()):
            if type(child) is LinearFP8 and child.fmt == "e4m3":
                prep = fp8_to_nvfp8(child._prep(), block)
                new = LinearNVFP8.__new__(LinearNVFP8)
                nn.Module.__init__(new)
                new.in_features, new.out_features = child.in_features, child.out_features
                new.block, new.quantize_act = block, child.quantize_act
                new.register_buffer("codes", prep.codes)
                new.register_buffer("scale_codes", prep.scale_codes)
                new.register_buffer("global_scale",
                                    torch.tensor([prep.global_scale], dtype=torch.float32))
                new.bias = child.bias
                setattr(mod, cname, new)
    return model



# --- fp8-class precision on int8 tensor cores -------------------------------
# Turing has no fp8 MMA, but it has int8 MMA at twice the fp16 rate (T4:
# 130 TOPS int8 vs 65 TFLOPS fp16). So instead of storing fp8 and dequantizing
# to fp16 (above), store int8 directly: same 1 byte/weight, one exact
# power-of-two scale per row-block, GEMM on the int8 tensor cores via
# torch._int_mm (int32 accumulation), scales undone in fp32 per block.
# This is NOT fp8 arithmetic and does not reproduce fp8 rounding: measured on
# CPU against real fp8 (ml_dtypes/torch float8, tests/test_lowprec.py), int8
# block quantization has ~3x LESS error than e4m3 and ~6x less than e5m2 at
# the same block size (linear rel err vs fp64 ~1.3e-2 vs 3.7e-2 / 7.5e-2,
# Gaussian, block=128), because 127 linear levels beat 3 mantissa bits inside
# a block. The tradeoff vs fp8: no wide dynamic range inside a block, so a
# block with one huge outlier crushes its small values (fp8 keeps relative
# precision). Per-block scales bound that to one block.
# fp8 vs int8 by distribution (CPU, 256x4096 @ 4096x1024, linear rel err vs
# fp64, format level; tests/test_lowprec.py): Gaussian both b128 fp8 3.75%
# int8 1.29%, W-only 2.66% vs 0.91%; int8 b16 1.04%/0.73%. Student-t3,
# Laplace, lognormal, loguniform 1e-6..1: int8 still wins. fp8 wins only
# with extreme in-block dynamic range where small values matter equally:
# sparse outliers 0.1% x100 at b128 fp8 3.51% vs int8 4.68% (W-only 2.77%
# vs 3.29%), but int8 b16 recovers (1.65%). Compensated per-channel scales
# 1e-2..1e2: fp8 3.79% vs int8 95.4% (int8 crushes small channels; fp8
# relative precision survives). Why int8 usually wins: inside a block
# normalized by amax, int8 has 127 linear levels (step amax/127) while e4m3
# has 3 mantissa bits (relative step up to 1/8). fp8's exponent only pays
# when values span many octaves inside one block.
# Speed limit, honest: per-block GEMMs (K/block launches) plus activation
# quantization overhead; whether it beats fp16/tbf16 on a T4 is measured by
# bench/lowprec.py, not assumed. torch._int_mm on CUDA needs M > 16 and
# K, N multiples of 8; smaller shapes fall back to int32 matmul (same math).

def quantize_int8_blocks(x, block=128):
    """(R, K) float -> (codes int8 (R, K) in [-127, 127], scale_exp int32).

    Per row-block power-of-two scale with amax / 2^s in [64, 128), built from
    frexp exponent bits. Round-to-nearest-even (torch.round)."""
    assert x.dim() == 2
    R, K = x.shape
    nb = math.ceil(K / block)
    pad = nb * block - K
    xf = x.float()
    if pad:
        xf = F.pad(xf, (0, pad))
    xb = xf.reshape(R, nb, block)
    amax = xb.abs().amax(dim=2)
    mant, exp = torch.frexp(amax)          # amax = mant * 2^exp, mant in [0.5, 1)
    s = exp - 7                            # amax / 2^s in [64, 128)
    s = torch.where(mant > 127.0 / 128.0, s + 1, s)   # keep codes <= 127
    s = torch.where(amax > 0, s, torch.zeros_like(s))
    q = torch.round(xb / torch.ldexp(torch.ones_like(amax), s)[:, :, None])
    codes = q.clamp(-127, 127).reshape(R, nb * block)[:, :K].to(torch.int8)
    return codes.contiguous(), s.to(torch.int32)


def dequantize_int8_blocks(codes, scale_exp, block=128, dtype=torch.float32):
    """Inverse of quantize_int8_blocks."""
    R, K = codes.shape
    nb = scale_exp.shape[1]
    pad = nb * block - K
    c = codes.float()
    if pad:
        c = F.pad(c, (0, pad))
    vals = c.reshape(R, nb, block)
    vals = vals * torch.ldexp(torch.ones_like(vals[:, :, 0]), scale_exp.long())[:, :, None]
    return vals.reshape(R, nb * block)[:, :K].to(dtype)


class _PreparedInt8:
    """int8 weight: codes (N, K) int8 + per-block scale exponents."""

    def __init__(self, w, block):
        self.block, self.shape = block, w.shape
        self.codes, self.scale_exp = quantize_int8_blocks(w.contiguous(), block)

    def dequantize(self, dtype=torch.float32):
        return dequantize_int8_blocks(self.codes, self.scale_exp, self.block, dtype)

    @property
    def nbytes(self):
        return self.codes.numel() + self.scale_exp.numel() * 4


def prepare_weight_int8(w, block=128):
    """nn.Linear weight (N, K) -> int8 codes (1 byte/weight) + block scales. Once."""
    return _PreparedInt8(w, block)


# fp8-on-int8 aliases: the point of the path above (fp8-class storage and
# better-than-fp8 error, int8 tensor-core math).
prepare_weight_fp8_int8 = prepare_weight_int8


@torch.autocast("cuda", enabled=False)
def scaled_linear_int8(x, prep, bias=None):
    """y = x @ W^T + b: x quantized to int8 per row-block on the fly, W from
    prepare_weight_int8, per-block int8 GEMM (torch._int_mm on CUDA when the
    shape allows), fp32 accumulation with power-of-two scales undone."""
    block = prep.block
    shape = x.shape
    x2 = x.reshape(-1, shape[-1]).contiguous()
    M, K = x2.shape
    N = prep.shape[0]
    x_codes, x_s = quantize_int8_blocks(x2, block)
    out = torch.zeros((M, N), device=x.device, dtype=torch.float32)
    for b in range(x_s.shape[1]):
        k0, k1 = b * block, min(K, (b + 1) * block)
        xb = x_codes[:, k0:k1].contiguous()
        wb = prep.codes[:, k0:k1]                       # (N, kb)
        if x.is_cuda and M > 16 and (k1 - k0) % 8 == 0 and N % 8 == 0:
            c = torch._int_mm(xb, wb.t())               # int8 tensor cores, int32 out
        else:
            c = xb.int() @ wb.int().t()                 # CPU / small-M: same math
        row = torch.exp2(x_s[:, b].float())             # exact: integer exponent
        col = torch.exp2(prep.scale_exp[:, b].float())
        out += c.float() * row[:, None] * col[None, :]
    if bias is not None:
        out += bias.float()
    return out.reshape(*shape[:-1], N).to(x.dtype)


scaled_linear_fp8_int8 = scaled_linear_int8


class LinearInt8(nn.Module):
    """nn.Linear with int8 weight storage, int8 tensor-core math (see above)."""

    def __init__(self, lin, block=128):
        super().__init__()
        self.in_features, self.out_features = lin.in_features, lin.out_features
        prep = prepare_weight_int8(lin.weight.data, block)
        self.block = block
        self.register_buffer("codes", prep.codes)
        self.register_buffer("scale_exp", prep.scale_exp)
        self.bias = lin.bias

    def _prep(self):
        p = _PreparedInt8.__new__(_PreparedInt8)
        p.block = self.block
        p.shape = (self.out_features, self.in_features)
        p.codes, p.scale_exp = self.codes, self.scale_exp
        return p

    @property
    def weight(self):
        return self._prep().dequantize(torch.bfloat16)

    def forward(self, x):
        return scaled_linear_int8(x, self._prep(), self.bias)

    def extra_repr(self):
        return f"in_features={self.in_features}, out_features={self.out_features}, block={self.block}"


LinearFP8Int8 = LinearInt8


def convert_int8(model, block=128):
    """Replace every nn.Linear with LinearInt8, in place. 1 byte/weight like
    fp8, ~3x less error than e4m3 (CPU-measured), int8 tensor-core GEMM on
    Turing. Works on CPU too (reference/testing)."""
    return _convert_lowprec(model, lambda lin: LinearInt8(lin, block))


convert_fp8_int8 = convert_int8
