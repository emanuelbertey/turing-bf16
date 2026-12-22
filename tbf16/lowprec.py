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


def scaled_linear_fp8(x, prep, bias=None):
    """fp8 (e4m3/e5m2) linear: x quantized on the fly, W from prepare_weight_fp8."""
    return _lowprec_linear(x, prep, bias)


def scaled_linear_fp4(x, prep, bias=None):
    """fp4 (e2m1) linear: x quantized on the fly, W from prepare_weight_fp4."""
    return _lowprec_linear(x, prep, bias)


class LinearFP8(nn.Module):
    """nn.Linear with fp8 weight storage, fp16 tensor-core math (see module doc)."""

    def __init__(self, lin, fmt="e4m3", block=128):
        super().__init__()
        self.in_features, self.out_features = lin.in_features, lin.out_features
        prep = prepare_weight_fp8(lin.weight.data, fmt, block)
        self.fmt, self.block = fmt, block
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
        return scaled_linear_fp8(x, self._prep(), self.bias)

    def extra_repr(self):
        return f"in_features={self.in_features}, out_features={self.out_features}, fmt={self.fmt}, block={self.block}"


class LinearFP4(LinearFP8):
    """nn.Linear with packed fp4 weight storage, fp16 tensor-core math."""

    def __init__(self, lin, block=128):
        nn.Module.__init__(self)
        self.in_features, self.out_features = lin.in_features, lin.out_features
        prep = prepare_weight_fp4(lin.weight.data, block)
        self.fmt, self.block = "e2m1", block
        self.register_buffer("codes", prep.codes)
        self.register_buffer("scale_exp", prep.scale_exp)
        self.bias = lin.bias

    def forward(self, x):
        return scaled_linear_fp4(x, self._prep(), self.bias)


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


def convert_fp8(model, fmt="e4m3", block=128):
    """Replace every nn.Linear with LinearFP8, in place. Unlike convert(), this
    is a precision/memory tradeoff, not a speedup: math stays fp16. Works on
    CPU too (reference/testing); on Turing the GEMMs use fp16 tensor cores."""
    return _convert_lowprec(model, lambda lin: LinearFP8(lin, fmt, block))


def convert_fp4(model, block=128):
    """Replace every nn.Linear with LinearFP4 (packed e2m1), in place."""
    return _convert_lowprec(model, lambda lin: LinearFP4(lin, block))
