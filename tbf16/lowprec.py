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


# --- MXFP8 simulation -------------------------------------------------------
# MXFP8 (OCP Microscaling, Blackwell) is e4m3 elements in blocks of 32 along
# K sharing one e8m0 scale: a single byte holding only an exponent, value
# 2^(code - 127), code 255 is NaN. No global scale, no mantissa in the scale:
#   value = e4m3_code * 2^(e8m0_code - 127)
#   scale_exp = floor(log2(block_amax)) - 8     (8 = emax of e4m3, OCP rule)
# so the block max lands in [256, 512) after scaling and saturates at 448
# when it falls in (448, 512): the OCP encoder clips its own block maximum.
# NVIDIA's MXFP8 training recipe instead rounds the scale exponent UP
# (amax / 2^s in (224, 448], never clips, wastes up to one binade); that is
# rounding="up" here, and it is exactly quantize_blocks(..., "e4m3", 32)
# with the scale stored as one e8m0 byte instead of an int32 exponent.
# Turing has no MXFP8 MMA, so this simulates the format exactly (storage:
# 1 byte/element + 1 scale byte per 32 = 1.03125 byte/weight, same bytes as
# plain fp8 block-128 and int8 block-128, fewer than NVFP8's 1.0625) and
# runs the GEMM in fp16 like the fp8/NVFP8 paths.
# Measured (CPU, Gaussian 256x4096 @ 4096x1024, linear rel err vs fp64):
# MXFP8 OCP rounding 4.15% weights+activations / 2.93% weights only -- the
# OCP clip hits 16.9% of weight blocks and makes it WORSE than plain fp8
# block-128 (3.75% / 2.66%); rounding="up" 3.75% / 2.66%, identical to
# plain fp8 at any block size (3 mantissa bits set the error, see module
# doc). NVFP8 (block 16, e4m3 scales) 3.66% / 2.59% at 1.0625 byte/weight;
# int8 block-128 1.29% at the same 1.03125 byte/weight. MXFP8's win is
# only format compatibility with Blackwell checkpoints, not error or bytes
# on Turing, and its GEMM here is fp16, never faster than native fp16.

def quantize_mxfp8(x, block=32, rounding="ocp", fmt="e4m3"):
    """(R, K) float -> (e4m3 codes uint8 (R, K), e8m0 scale codes uint8
    (R, ceil(K/block))). Faithful MXFP8 layout: block=32, per-block e8m0
    power-of-two scale, no global scale. Element codes are real e4m3fn
    encodings (magnitude index == encoding bits, NaN 127 never emitted);
    scale codes are real e8m0 encodings (2^(code-127), NaN 255 never
    emitted, all-zero block gets code 127 = 2^0). rounding="ocp" is the
    OCP shared-exponent rule (block max may saturate at 448);
    rounding="up" rounds the scale exponent up so nothing clips."""
    assert x.dim() == 2 and rounding in ("ocp", "up") and fmt in ("e4m3", "e5m2")
    R, K = x.shape
    nb = math.ceil(K / block)
    pad = nb * block - K
    xf = x.double()
    if pad:
        xf = F.pad(xf, (0, pad))
    xb = xf.reshape(R, nb, block)
    amax = xb.abs().amax(dim=2)                            # (R, nb)
    # amax = mant * 2^exp, mant in [0.5, 1), so floor(log2(amax)) = exp - 1;
    # exponent from frexp bits, never log2 (see AGENTS.md).
    mant, exp = torch.frexp(amax)
    emax = 8 if fmt == "e4m3" else 15                      # max normal exponent
    maxv = _FORMATS[fmt][2]
    if rounding == "ocp":
        s = exp - 1 - emax                                 # amax / 2^s in [2^emax, 2^(emax+1))
    else:                                                  # "up": never clips at maxv
        s = _block_scale_exp(amax, fmt)
    s = torch.where(amax > 0, s.clamp(-127, 127), torch.zeros_like(s))
    scaled = (xb / torch.ldexp(torch.ones_like(amax), s)[:, :, None]).clamp(-maxv, maxv)
    mag_idx, _ = _nearest_mag(scaled.abs(), fmt)
    codes = (mag_idx | ((scaled < 0).long() << 7)).to(torch.uint8)
    return codes.reshape(R, nb * block)[:, :K].contiguous(), (s + 127).to(torch.uint8)


def dequantize_mxfp8(codes, scale_codes, block=32, dtype=torch.float32, fmt="e4m3"):
    """Inverse of quantize_mxfp8: e4m3 codes + e8m0 scale codes -> (R, K) float."""
    R, K = codes.shape
    nb = scale_codes.shape[1]
    pad = nb * block - K
    c = codes.long()
    if pad:
        c = F.pad(c, (0, pad))
    table = _table(fmt, codes.device)
    mag = table[c & 0x7F]
    vals = torch.where(c >> 7 > 0, -mag, mag).reshape(R, nb, block)
    s = scale_codes.long() - 127                           # e8m0 exponent
    vals = vals * torch.ldexp(torch.ones_like(vals[:, :, 0]), s)[:, :, None]
    return vals.reshape(R, nb * block)[:, :K].to(dtype)


class _PreparedMXFP8:
    """MXFP8 weight: e4m3 codes + e8m0 block scale codes, no global scale."""

    def __init__(self, w, block=32, rounding="ocp", fmt="e4m3"):
        self.block, self.rounding, self.fmt, self.shape = block, rounding, fmt, w.shape
        self.codes, self.scale_codes = quantize_mxfp8(w.contiguous(), block, rounding, fmt)

    def dequantize(self, dtype=torch.float32):
        return dequantize_mxfp8(self.codes, self.scale_codes, self.block, dtype, self.fmt)

    @property
    def nbytes(self):
        return self.codes.numel() + self.scale_codes.numel()


def prepare_weight_mxfp8(w, block=32, rounding="ocp", fmt="e4m3"):
    """nn.Linear weight (N, K) -> MXFP8 storage (1.03125 byte/weight). Once."""
    return _PreparedMXFP8(w, block, rounding, fmt)


def scaled_linear_mxfp8(x, prep, bias=None, quantize_act=True):
    """MXFP8 linear, W from prepare_weight_mxfp8. quantize_act=True (default)
    also quantizes x per row to MXFP8; False keeps x in fp16. Math is one
    fp16 GEMM on dequantized values (see _weight_only_linear)."""
    if quantize_act:
        shape = x.shape
        x2 = x.reshape(-1, shape[-1]).contiguous()
        codes, scale_codes = quantize_mxfp8(x2, prep.block, prep.rounding, prep.fmt)
        x = dequantize_mxfp8(codes, scale_codes, prep.block,
                             dtype=torch.float32, fmt=prep.fmt).reshape(shape)
    return _weight_only_linear(x, prep, bias)


class LinearMXFP8(nn.Module):
    """nn.Linear with MXFP8 weight storage, fp16 tensor-core math."""

    def __init__(self, lin, block=32, quantize_act=True, rounding="ocp", fmt="e4m3"):
        super().__init__()
        self.in_features, self.out_features = lin.in_features, lin.out_features
        prep = prepare_weight_mxfp8(lin.weight.data, block, rounding, fmt)
        self.block, self.quantize_act, self.rounding, self.fmt = block, quantize_act, rounding, fmt
        self.register_buffer("codes", prep.codes)
        self.register_buffer("scale_codes", prep.scale_codes)
        self.bias = lin.bias

    def _prep(self):
        p = _PreparedMXFP8.__new__(_PreparedMXFP8)
        p.block, p.rounding, p.fmt = self.block, self.rounding, self.fmt
        p.shape = (self.out_features, self.in_features)
        p.codes, p.scale_codes = self.codes, self.scale_codes
        return p

    @property
    def weight(self):
        return self._prep().dequantize(torch.bfloat16)

    def forward(self, x):
        return scaled_linear_mxfp8(x, self._prep(), self.bias, self.quantize_act)

    def extra_repr(self):
        return (f"in_features={self.in_features}, out_features={self.out_features}, "
                f"block={self.block}, rounding={self.rounding}")


def convert_mxfp8(model, block=32, quantize_act=True, rounding="ocp", fmt="e4m3"):
    """Replace every nn.Linear with LinearMXFP8, in place. Simulated MXFP8:
    1.03125 byte/weight, fp16 math on Turing (no MXFP8 MMA on sm_75).
    fmt="e5m2" is the backward/gradient element format (2 mantissa bits,
    wider range), fmt="e4m3" the forward one."""
    return _convert_lowprec(model, lambda lin: LinearMXFP8(lin, block, quantize_act, rounding, fmt))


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


# --- int8 data + fp16 scale per block (MXFP8-shaped variant) ----------------
# Emanuel's variant of the MXFP8 layout: elements are int8 (not e4m3) and
# the per-block scale is a real fp16 number, scale = block_amax / 127,
# instead of an e8m0 power of two. The fp16 scale uses the full int8 range
# every block; a power-of-two scale wastes up to half the range (amax lands
# anywhere in [64, 128) codes), which is exactly where the pow2 int8 path
# above loses error. Storage: 1 byte/element + 2 scale bytes per block =
# 1.0625 byte/weight at block 32 (same as NVFP8), 1.03125 at block 64
# (same as MXFP8), 1.015625 at block 128.
# Measured (CPU, Gaussian 256x4096 @ 4096x1024, linear rel err vs fp64):
# int8+fp16-scale block 32: 0.76% weights+activations / 0.53% weights only;
# block 64: 0.84% / 0.59%; block 128: 0.92% / 0.65%. Against MXFP8 OCP
# 4.15% / 2.93% and NVFP8 3.66% / 2.59% at the same bytes, and pow2-scale
# int8 block 32 1.18% / 0.83%: the fp16 scale alone cuts int8 error ~1.6x.
# FLOPS idea, honest: the GEMM is int8 tensor cores (T4 130 TOPS, 2x the
# 65 TFLOPS fp16 rate MXFP8/NVFP8 simulation is stuck with), but per-block
# GEMMs mean K/block launches (128 launches at K=4096, block 32; 32 at
# block 128) plus activation quantization and an fp32 scale multiply per
# block output, and torch._int_mm on CUDA needs M > 16 (decode M=1 falls
# back). Whether it beats fp16/tbf16 on a T4 is bench/lowprec.py's job to
# measure, not assumed here. Limit: the fp16 scale must represent
# amax/127, so block amax above ~8.3e6 overflows the scale to inf and
# below ~4e-6 underflows it toward zero; normal weights/activations are
# nowhere near either.

def quantize_int8_fp16scale_blocks(x, block=32):
    """(R, K) float -> (codes int8 (R, K) in [-127, 127], scales fp16
    (R, ceil(K/block))). Per row-block fp16 scale = amax / 127, stored as
    fp16 and used as stored; round-to-nearest-even (torch.round)."""
    assert x.dim() == 2
    R, K = x.shape
    nb = math.ceil(K / block)
    pad = nb * block - K
    xf = x.float()
    if pad:
        xf = F.pad(xf, (0, pad))
    xb = xf.reshape(R, nb, block)
    amax = xb.abs().amax(dim=2)
    scales = (amax / 127.0).half()                # stored fp16, used as stored
    sf = scales.float()
    q = torch.round(xb / torch.where(sf > 0, sf, torch.ones_like(sf))[:, :, None])
    codes = q.clamp(-127, 127).reshape(R, nb * block)[:, :K].to(torch.int8)
    return codes.contiguous(), scales


def dequantize_int8_fp16scale_blocks(codes, scales, block=32, dtype=torch.float32):
    """Inverse of quantize_int8_fp16scale_blocks."""
    R, K = codes.shape
    nb = scales.shape[1]
    pad = nb * block - K
    c = codes.float()
    if pad:
        c = F.pad(c, (0, pad))
    vals = c.reshape(R, nb, block) * scales.float()[:, :, None]
    return vals.reshape(R, nb * block)[:, :K].to(dtype)


class _PreparedInt8FP16Scale:
    """int8 weight: codes (N, K) int8 + per-block fp16 scales."""

    def __init__(self, w, block=32):
        self.block, self.shape = block, w.shape
        self.codes, self.scales = quantize_int8_fp16scale_blocks(w.contiguous(), block)

    def dequantize(self, dtype=torch.float32):
        return dequantize_int8_fp16scale_blocks(self.codes, self.scales, self.block, dtype)

    @property
    def nbytes(self):
        return self.codes.numel() + self.scales.numel() * 2


def prepare_weight_int8_fp16scale(w, block=32):
    """nn.Linear weight (N, K) -> int8 codes + fp16 block scales. Once."""
    return _PreparedInt8FP16Scale(w, block)


@torch.autocast("cuda", enabled=False)
def scaled_linear_int8_fp16scale(x, prep, bias=None, quantize_act=True):
    """y = x @ W^T + b: int8 data, fp16 scale per block, per-block int8
    GEMM (torch._int_mm on CUDA when the shape allows), fp32 accumulation
    with the fp16 scales undone in fp32. quantize_act=False keeps x in
    fp16 (one fp16 GEMM on dequantized weights, measured 0.53% vs 0.76%
    at block 32)."""
    if not quantize_act:
        return _weight_only_linear(x, prep, bias)
    block = prep.block
    shape = x.shape
    x2 = x.reshape(-1, shape[-1]).contiguous()
    M, K = x2.shape
    N = prep.shape[0]
    x_codes, x_scales = quantize_int8_fp16scale_blocks(x2, block)
    out = torch.zeros((M, N), device=x.device, dtype=torch.float32)
    for b in range(x_scales.shape[1]):
        k0, k1 = b * block, min(K, (b + 1) * block)
        xb = x_codes[:, k0:k1].contiguous()
        wb = prep.codes[:, k0:k1]                       # (N, kb)
        if x.is_cuda and M > 16 and (k1 - k0) % 8 == 0 and N % 8 == 0:
            c = torch._int_mm(xb, wb.t())               # int8 tensor cores, int32 out
        else:
            c = xb.int() @ wb.int().t()                 # CPU / small-M: same math
        out += c.float() * x_scales[:, b].float()[:, None] * prep.scales[:, b].float()[None, :]
    if bias is not None:
        out += bias.float()
    return out.reshape(*shape[:-1], N).to(x.dtype)


class LinearInt8FP16Scale(nn.Module):
    """nn.Linear with int8 weight storage + fp16 block scales, int8 math."""

    def __init__(self, lin, block=32, quantize_act=True):
        super().__init__()
        self.in_features, self.out_features = lin.in_features, lin.out_features
        prep = prepare_weight_int8_fp16scale(lin.weight.data, block)
        self.block, self.quantize_act = block, quantize_act
        self.register_buffer("codes", prep.codes)
        self.register_buffer("scales", prep.scales)
        self.bias = lin.bias

    def _prep(self):
        p = _PreparedInt8FP16Scale.__new__(_PreparedInt8FP16Scale)
        p.block = self.block
        p.shape = (self.out_features, self.in_features)
        p.codes, p.scales = self.codes, self.scales
        return p

    @property
    def weight(self):
        return self._prep().dequantize(torch.bfloat16)

    def forward(self, x):
        return scaled_linear_int8_fp16scale(x, self._prep(), self.bias, self.quantize_act)

    def extra_repr(self):
        return f"in_features={self.in_features}, out_features={self.out_features}, block={self.block}"


def convert_int8_fp16scale(model, block=32, quantize_act=True):
    """Replace every nn.Linear with LinearInt8FP16Scale, in place. int8
    data + fp16 scale per block: 1.0625 byte/weight at block 32, measured
    0.76% linear rel err vs fp64 (CPU), int8 tensor-core GEMM on Turing."""
    return _convert_lowprec(model, lambda lin: LinearInt8FP16Scale(lin, block, quantize_act))



# --- int4 data + fp16 scale per block (Triton-Turing int4 MMA shape) -------
# Same layout as the int8+fp16-scale variant above at 4 bits: signed int4
# codes in [-8, 7] packed two per byte, per-block fp16 scale = amax / 7
# stored as fp16 and used as stored. Storage 0.5 byte/element + 2 scale
# bytes per block: 0.625 B/weight at block 16, 0.5625 at block 32 (same
# bytes as NVFP4), 0.53125 at block 64. This is the operand shape Turing's
# int4 tensor cores eat (m8n8k32); torch has no int4 GEMM, so here it is a
# value-exact simulation (per-block int32 GEMM on CPU, unpacked to int8
# _int_mm on CUDA -- int8 cores, NOT int4 speed). Real int4 speed needs an
# int4 MMA kernel (Triton-Turing measured 82-101 TOPS on a T4, vs int8
# Triton 32-39 and cuBLAS int8 B^T-view 41.6).
# Measured (CPU, Gaussian 256x4096 @ 4096x1024, linear rel err vs fp64):
# int4+fp16scale block 16: 12.06% weights+activations / 8.54% weights
# only; block 32: 13.72% / 9.70%; block 64: 15.28% / 10.74%. NVFP4 block
# 16 (0.5625 B/weight): 13.43% / 9.51% -- int4 block 16 beats it on error
# for 11% more bytes, int4 block 32 ties it at the same bytes. Mixed
# W-int4/A-int8: 8.56% (W block 16), same as weights-only: the int4 side
# sets the error either way. Against int8+fp16scale block 32 (0.76% /
# 0.53%, 1.0625 B/weight) int4 error is ~16x: 15 linear levels per block
# is 15 levels. With 0.1% x100 activation outliers int4 block 32 W+A is
# 11.25% vs NVFP4 10.76% (e2m1 exponent helps there). Verdict: int4 is an
# inference/memory play (half the bytes of int8, ~2x int8 TOPS on Turing
# int4 MMA), not a training format at this error.

def quantize_int4_fp16scale_blocks(x, block=16):
    """(R, K) float -> (packed int4 codes uint8 (R, ceil(K/2)), scales fp16
    (R, ceil(K/block))). Codes are signed [-8, 7], stored as two's-complement
    nibbles, low nibble first (pack_fp4 layout); scale = amax / 7."""
    assert x.dim() == 2
    R, K = x.shape
    nb = math.ceil(K / block)
    pad = nb * block - K
    xf = x.float()
    if pad:
        xf = F.pad(xf, (0, pad))
    xb = xf.reshape(R, nb, block)
    amax = xb.abs().amax(dim=2)
    scales = (amax / 7.0).half()                # stored fp16, used as stored
    sf = scales.float()
    q = torch.round(xb / torch.where(sf > 0, sf, torch.ones_like(sf))[:, :, None])
    codes = q.clamp(-8, 7).reshape(R, nb * block)[:, :K].long()
    return pack_fp4((codes & 0xF).to(torch.uint8)), scales


def unpack_int4(packed, K):
    """Packed int4 nibbles -> signed codes int8 (R, K) in [-8, 7]."""
    nib = unpack_fp4(packed, K).long()
    return torch.where(nib >= 8, nib - 16, nib).to(torch.int8)


def dequantize_int4_fp16scale_blocks(packed, scales, K, block=16,
                                     dtype=torch.float32):
    """Inverse of quantize_int4_fp16scale_blocks."""
    codes = unpack_int4(packed, K)
    R = codes.shape[0]
    nb = scales.shape[1]
    pad = nb * block - K
    c = codes.float()
    if pad:
        c = F.pad(c, (0, pad))
    vals = c.reshape(R, nb, block) * scales.float()[:, :, None]
    return vals.reshape(R, nb * block)[:, :K].to(dtype)


class _PreparedInt4FP16Scale:
    """int4 weight: packed codes (N, ceil(K/2)) + per-block fp16 scales."""

    def __init__(self, w, block=16):
        self.block, self.shape = block, w.shape
        self.codes, self.scales = quantize_int4_fp16scale_blocks(w.contiguous(), block)

    def dequantize(self, dtype=torch.float32):
        return dequantize_int4_fp16scale_blocks(
            self.codes, self.scales, self.shape[1], self.block, dtype)

    @property
    def nbytes(self):
        return self.codes.numel() + self.scales.numel() * 2


def prepare_weight_int4_fp16scale(w, block=16):
    """nn.Linear weight (N, K) -> packed int4 codes + fp16 block scales."""
    return _PreparedInt4FP16Scale(w, block)


@torch.autocast("cuda", enabled=False)
def scaled_linear_int4_fp16scale(x, prep, bias=None, quantize_act=True):
    """y = x @ W^T + b: int4 data, fp16 scale per block, per-block exact
    integer GEMM (int32 accumulation), fp16 scales undone in fp32.
    Simulation of the int4 operand values: on CUDA the codes unpack to
    int8 for _int_mm (int8 cores), so this does not claim int4 MMA speed.
    quantize_act=False keeps x in fp16 (weights-only, 8.54% vs 12.06%
    measured at block 16)."""
    if not quantize_act:
        return _weight_only_linear(x, prep, bias)
    block = prep.block
    shape = x.shape
    x2 = x.reshape(-1, shape[-1]).contiguous()
    M, K = x2.shape
    N = prep.shape[0]
    x_packed, x_scales = quantize_int4_fp16scale_blocks(x2, block)
    x_codes = unpack_int4(x_packed, K)
    w_codes = unpack_int4(prep.codes, K)
    out = torch.zeros((M, N), device=x.device, dtype=torch.float32)
    for b in range(x_scales.shape[1]):
        k0, k1 = b * block, min(K, (b + 1) * block)
        xb = x_codes[:, k0:k1].contiguous()
        wb = w_codes[:, k0:k1]                          # (N, kb)
        if x.is_cuda and M > 16 and (k1 - k0) % 8 == 0 and N % 8 == 0:
            c = torch._int_mm(xb, wb.t())               # int8 cores, int32 out
        else:
            c = xb.int() @ wb.int().t()                 # CPU / small-M: same math
        out += c.float() * x_scales[:, b].float()[:, None] * prep.scales[:, b].float()[None, :]
    if bias is not None:
        out += bias.float()
    return out.reshape(*shape[:-1], N).to(x.dtype)


class LinearInt4FP16Scale(nn.Module):
    """nn.Linear with packed int4 weight storage + fp16 block scales."""

    def __init__(self, lin, block=16, quantize_act=True):
        super().__init__()
        self.in_features, self.out_features = lin.in_features, lin.out_features
        prep = prepare_weight_int4_fp16scale(lin.weight.data, block)
        self.block, self.quantize_act = block, quantize_act
        self.register_buffer("codes", prep.codes)
        self.register_buffer("scales", prep.scales)
        self.bias = lin.bias

    def _prep(self):
        p = _PreparedInt4FP16Scale.__new__(_PreparedInt4FP16Scale)
        p.block = self.block
        p.shape = (self.out_features, self.in_features)
        p.codes, p.scales = self.codes, self.scales
        return p

    @property
    def weight(self):
        return self._prep().dequantize(torch.bfloat16)

    def forward(self, x):
        return scaled_linear_int4_fp16scale(x, self._prep(), self.bias, self.quantize_act)

    def extra_repr(self):
        return f"in_features={self.in_features}, out_features={self.out_features}, block={self.block}"


def convert_int4_fp16scale(model, block=16, quantize_act=True):
    """Replace every nn.Linear with LinearInt4FP16Scale, in place. int4
    data + fp16 scale per block: 0.625 byte/weight at block 16, measured
    12.06% linear rel err vs fp64 (CPU); value simulation of the Turing
    int4 MMA operand shape, no int4 speed claim from torch."""
    return _convert_lowprec(model, lambda lin: LinearInt4FP16Scale(lin, block, quantize_act))


# --- int4 asymmetric + clip, fp16 scale + packed zero-point per block -----
# Symmetric int4 above centers its 15 levels on zero and sizes them by the
# block amax. Asymmetric uses all 16 unsigned codes [0, 15] between the
# block's real min and max: value = scale * (code - zero), scale fp16,
# zero a 4-bit point packed two per byte (0.5 code + 2/16 scale + 0.5/16
# zero = 0.65625 B/weight at block 16). clip=True additionally searches a
# per-block shrink of the [min, max] interval (alphas below, interval
# shrunk symmetrically) and keeps the candidate with least block MSE, so
# one outlier value stops sizing every level. Measured (CPU, Gaussian
# 256x4096 @ 4096x1024, linear rel err vs fp64, weights int4 block 16 +
# activations int8+fp16scale block 32): symmetric 8.56%, asymmetric
# min-max 6.96%, asymmetric+clip 6.76% (weights-only 6.74%); block 32
# asymmetric+clip 7.82% at 0.578125 B/weight. Same value-exact simulation
# caveat as symmetric int4: torch has no int4 GEMM, CUDA unpacks codes to
# int8 _int_mm (int8 cores, NOT int4 MMA speed); a real int4 kernel must
# also apply the zero-point correction fused per block (here it is the
# exact integer term zero * rowsum(act codes), subtracted per block).

_CLIP_ALPHAS = (1.0, 0.98, 0.96, 0.94, 0.92, 0.90, 0.88, 0.86, 0.84,
                0.82, 0.80, 0.75, 0.70)


def quantize_int4_asym_blocks(x, block=16, clip=True):
    """(R, K) float -> (packed unsigned int4 codes (R, ceil(K/2)), scales
    fp16 (R, ceil(K/block)), packed zero-points uint8 (R, ceil(nb/2))).
    value = scale * (code - zero) per block; clip searches interval
    shrink by block MSE (see section comment)."""
    assert x.dim() == 2
    R, K = x.shape
    nb = math.ceil(K / block)
    pad = nb * block - K
    xf = x.float()
    if pad:
        xf = F.pad(xf, (0, pad), mode="replicate")
    xb = xf.reshape(R, nb, block)
    mn, mx = xb.amin(dim=2), xb.amax(dim=2)
    best = None
    for alpha in _CLIP_ALPHAS if clip else (1.0,):
        shrink = (mx - mn) * (1.0 - alpha) / 2.0
        lo, hi = mn + shrink, mx - shrink
        scales = ((hi - lo) / 15.0).half()      # stored fp16, used as stored
        sf = scales.float()
        safe = torch.where(sf > 0, sf, torch.ones_like(sf))
        zeros = torch.round(-lo / safe).clamp(0, 15)
        codes = torch.round(xb / safe[:, :, None] + zeros[:, :, None]).clamp(0, 15)
        # constant block: range 0, park the value at code 15 (or 1 if
        # negative) against zero 8 with scale |c|/7, exact up to fp16
        const = (mx == mn) & (mn != 0)
        if bool(const.any()):
            c = mn
            scales = torch.where(const, (c.abs() / 7.0).half(), scales)
            zeros = torch.where(const, torch.full_like(zeros, 8.0), zeros)
            codes = torch.where(
                const[:, :, None],
                torch.where(c[:, :, None] > 0, 15.0, 1.0).expand_as(codes), codes)
        dq = (codes - zeros[:, :, None]) * scales.float()[:, :, None]
        mse = ((dq - xb) ** 2).mean(dim=2)
        if best is None:
            best = (mse, codes, scales, zeros)
        else:
            better = mse < best[0]
            best = (torch.where(better, mse, best[0]),
                    torch.where(better[:, :, None], codes, best[1]),
                    torch.where(better, scales, best[2]),
                    torch.where(better, zeros, best[3]))
    _, codes, scales, zeros = best
    codes = codes.reshape(R, nb * block)[:, :K].to(torch.uint8)
    return pack_fp4(codes), scales, pack_fp4(zeros.to(torch.uint8))


def dequantize_int4_asym_blocks(packed, scales, zeros_packed, K, block=16,
                                dtype=torch.float32):
    """Inverse of quantize_int4_asym_blocks."""
    codes = unpack_fp4(packed, K).float()
    zeros = unpack_fp4(zeros_packed, scales.shape[1]).float()
    R, nb = codes.shape[0], scales.shape[1]
    pad = nb * block - K
    if pad:
        codes = F.pad(codes, (0, pad))
    vals = (codes.reshape(R, nb, block) - zeros[:, :, None]) \
        * scales.float()[:, :, None]
    return vals.reshape(R, nb * block)[:, :K].to(dtype)


class _PreparedInt4Asym:
    """Asymmetric int4 weight: packed codes + fp16 scales + packed zeros."""

    def __init__(self, w, block=16, clip=True):
        self.block, self.shape = block, w.shape
        self.codes, self.scales, self.zeros = \
            quantize_int4_asym_blocks(w.contiguous(), block, clip)

    def dequantize(self, dtype=torch.float32):
        return dequantize_int4_asym_blocks(
            self.codes, self.scales, self.zeros, self.shape[1], self.block, dtype)

    @property
    def nbytes(self):
        return self.codes.numel() + self.scales.numel() * 2 + self.zeros.numel()


def prepare_weight_int4_asym(w, block=16, clip=True):
    """nn.Linear weight (N, K) -> asymmetric int4 codes + fp16 scales +
    packed zero-points (0.65625 B/weight at block 16)."""
    return _PreparedInt4Asym(w, block, clip)


@torch.autocast("cuda", enabled=False)
def scaled_linear_int4_asym(x, prep, bias=None, quantize_act=True,
                            act_block=32):
    """y = x @ W^T + b: weights asymmetric int4+clip (block 16), exact
    per-block integer GEMM with the zero-point correction subtracted in
    int32, scales undone in fp32. quantize_act=True (default) quantizes
    activations int8+fp16scale per act_block (measured 6.76% vs fp64,
    CPU Gaussian); "int4_asym" quantizes them asymmetric int4 too;
    False keeps x fp16 (weights-only, 6.74%). Simulation of operand
    values only: CUDA unpacks to int8 _int_mm, not int4 MMA speed."""
    if not quantize_act:
        return _weight_only_linear(x, prep, bias)
    block = prep.block
    shape = x.shape
    x2 = x.reshape(-1, shape[-1]).contiguous()
    M, K = x2.shape
    N = prep.shape[0]
    w_codes = unpack_fp4(prep.codes, K).to(torch.int8)   # unsigned [0, 15]
    w_zeros = unpack_fp4(prep.zeros, prep.scales.shape[1]).int()
    if quantize_act == "int4_asym":
        x_packed, x_scales, x_zeros_p = quantize_int4_asym_blocks(x2, block)
        x_codes = unpack_fp4(x_packed, K).to(torch.int8)
        x_zeros = unpack_fp4(x_zeros_p, x_scales.shape[1]).int()
        act_of = lambda b: b
    else:
        assert act_block % block == 0, "act_block must be a multiple of block"
        x_codes, x_scales = quantize_int8_fp16scale_blocks(x2, act_block)
        x_zeros = None
        act_of = lambda b: b * block // act_block
    out = torch.zeros((M, N), device=x.device, dtype=torch.float32)
    for b in range(prep.scales.shape[1]):
        k0, k1 = b * block, min(K, (b + 1) * block)
        xb = x_codes[:, k0:k1].contiguous()
        wb = w_codes[:, k0:k1]                          # (N, kb)
        if x.is_cuda and M > 16 and (k1 - k0) % 8 == 0 and N % 8 == 0:
            c = torch._int_mm(xb, wb.t()).int()         # int8 cores, int32 out
        else:
            c = xb.int() @ wb.int().t()                 # CPU / small-M: same math
        # sum (xa - za)(xw - zw) from sum xa*xw, exact in int32
        c = c - w_zeros[None, :, b] * xb.int().sum(dim=1)[:, None]
        if x_zeros is not None:
            za = x_zeros[:, b][:, None]
            c = c - za * wb.int().sum(dim=1)[None, :] \
                + (k1 - k0) * za * w_zeros[None, :, b]
        out += c.float() * x_scales[:, act_of(b)].float()[:, None] \
            * prep.scales[:, b].float()[None, :]
    if bias is not None:
        out += bias.float()
    return out.reshape(*shape[:-1], N).to(x.dtype)


class LinearInt4Asym(nn.Module):
    """nn.Linear with asymmetric int4+clip weight storage (block 16)."""

    def __init__(self, lin, block=16, quantize_act=True, act_block=32):
        super().__init__()
        self.in_features, self.out_features = lin.in_features, lin.out_features
        prep = prepare_weight_int4_asym(lin.weight.data, block)
        self.block, self.quantize_act, self.act_block = block, quantize_act, act_block
        self.register_buffer("codes", prep.codes)
        self.register_buffer("scales", prep.scales)
        self.register_buffer("zeros", prep.zeros)
        self.bias = lin.bias

    def _prep(self):
        p = _PreparedInt4Asym.__new__(_PreparedInt4Asym)
        p.block = self.block
        p.shape = (self.out_features, self.in_features)
        p.codes, p.scales, p.zeros = self.codes, self.scales, self.zeros
        return p

    @property
    def weight(self):
        return self._prep().dequantize(torch.bfloat16)

    def forward(self, x):
        return scaled_linear_int4_asym(x, self._prep(), self.bias,
                                       self.quantize_act, self.act_block)

    def extra_repr(self):
        return (f"in_features={self.in_features}, "
                f"out_features={self.out_features}, block={self.block}")


def convert_int4_asym(model, block=16, quantize_act=True, act_block=32):
    """Replace every nn.Linear with LinearInt4Asym, in place. Weights
    asymmetric int4+clip block 16 (0.65625 byte/weight), activations
    int8+fp16scale by default: measured 6.76% linear rel err vs fp64
    (CPU Gaussian), vs symmetric int4 mixed 8.56%. Value simulation of
    the Turing int4 MMA operand shape, no int4 speed claim from torch."""
    return _convert_lowprec(
        model, lambda lin: LinearInt4Asym(lin, block, quantize_act, act_block))


# --- training simulation: MXFP8 e4m3 fwd / e5m2 bwd, int8+fp16scale -------
# Algorithm-compatibility simulation only (CPU here, no speed claim): the
# standard fp8 training recipe -- forward weights+activations in e4m3
# (3 mantissa bits), backward gradients in e5m2 (2 mantissa bits, wider
# range, gradients span more binades) -- against Emanuel's T4-shaped
# variant, int8 data + fp16 scale per block in both directions, which on
# Turing would run on the int8 tensor cores (A @ B^T layout) instead of
# dequantizing to fp16. Measured (CPU, Gaussian M=256 K=4096 N=1024,
# rel err vs fp64): MXFP8 e4m3 fwd / e5m2 bwd fwd 3.75% grad_x 7.46%
# grad_W 7.46%; e4m3/e4m3 grads 3.75% (with per-block e8m0 scales the
# e5m2 range buys nothing and its 2 mantissa bits double gradient error;
# e5m2 pays only without block scaling); int8+fp16scale b32 fwd 0.76%
# grad_x 0.76% grad_W 0.76%, b128 0.92% all three. 30 SGD steps on a
# synthetic regression decrease the loss under every variant.
# Master weights stay fp32 (the Parameter), each
# GEMM operand is quantized-then-dequantized (straight-through), blocks
# run along the contraction dimension of each GEMM: fprop x (M,K) and
# W (N,K) along K; dgrad grad (M,N) along N and W along N (transposed);
# wgrad grad^T (N,M) and x^T (K,M) along M. MXFP8 uses rounding="up"
# (NVIDIA training recipe, never clips the block max).

def _qd_rows(x, kind, block):
    """Quantize-dequantize a 2D tensor per row-block; kind in
    {"mxfp8_e4m3", "mxfp8_e5m2", "int8_fp16scale", "none"}."""
    if kind == "none":
        return x.float()
    if kind == "int8_fp16scale":
        return dequantize_int8_fp16scale_blocks(
            *quantize_int8_fp16scale_blocks(x.float(), block), block)
    fmt = kind.removeprefix("mxfp8_")
    assert fmt in ("e4m3", "e5m2"), kind
    return dequantize_mxfp8(*quantize_mxfp8(x.float(), block, "up", fmt),
                            block, fmt=fmt)


class _SimTrainLinearFn(torch.autograd.Function):
    """y = x @ W^T + b with simulated low-precision fprop/dgrad/wgrad."""

    @staticmethod
    def forward(ctx, x, w, bias, fwd_kind, bwd_kind, block):
        ctx.save_for_backward(x, w)
        ctx.fwd_kind, ctx.bwd_kind, ctx.block = fwd_kind, bwd_kind, block
        ctx.has_bias = bias is not None
        y = _qd_rows(x, fwd_kind, block) @ _qd_rows(w, fwd_kind, block).t()
        if bias is not None:
            y = y + bias.float()
        return y.to(x.dtype)

    @staticmethod
    def backward(ctx, grad):
        x, w = ctx.saved_tensors
        kind, block = ctx.bwd_kind, ctx.block
        g = _qd_rows(grad, kind, block)                    # (M, N) along N
        w_b = _qd_rows(w.t().contiguous(), kind, block).t()  # W along N
        x_b = _qd_rows(x.t().contiguous(), kind, block).t()  # x along M
        grad_x = g @ w_b
        grad_w = g.t() @ x_b
        grad_bias = grad.float().sum(0) if ctx.has_bias else None
        return grad_x.to(x.dtype), grad_w.to(w.dtype), grad_bias, None, None, None


class LinearSimTrain(nn.Module):
    """nn.Linear-shaped training simulation: fp32 master weight, simulated
    fwd/bwd quantization kinds (see _qd_rows). Not a speed path."""

    def __init__(self, lin, fwd_kind, bwd_kind, block=32):
        super().__init__()
        self.in_features, self.out_features = lin.in_features, lin.out_features
        self.fwd_kind, self.bwd_kind, self.block = fwd_kind, bwd_kind, block
        self.weight = nn.Parameter(lin.weight.data.float().clone())
        self.bias = (nn.Parameter(lin.bias.data.float().clone())
                     if lin.bias is not None else None)

    def forward(self, x):
        return _SimTrainLinearFn.apply(x, self.weight, self.bias,
                                       self.fwd_kind, self.bwd_kind, self.block)

    def extra_repr(self):
        return (f"in_features={self.in_features}, out_features={self.out_features}, "
                f"fwd={self.fwd_kind}, bwd={self.bwd_kind}, block={self.block}")


def convert_train_mxfp8(model, block=32):
    """Training simulation, MXFP8 recipe: e4m3 forward (weights and
    activations), e5m2 backward (gradients), block 32, e8m0 scales."""
    return _convert_lowprec(
        model, lambda lin: LinearSimTrain(lin, "mxfp8_e4m3", "mxfp8_e5m2", block))


def convert_train_int8_fp16scale(model, block=32):
    """Training simulation, T4-shaped: int8 data + fp16 scale per block in
    forward and backward (the int8 tensor-core layout on Turing)."""
    return _convert_lowprec(
        model, lambda lin: LinearSimTrain(lin, "int8_fp16scale", "int8_fp16scale", block))
