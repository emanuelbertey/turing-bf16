# Working on turing-bf16 (for coding agents and contributors)

For *using* the library, see README.md. This file covers changing it.

## What the code does
bf16 tensors are multiplied on fp16 tensor cores. Each row or column (or attention head) is
scaled by an exact power of two into fp16's range, the fp16 kernel runs with fp32
accumulation, and the scale is undone afterwards. Every change must keep that exact:
scales are powers of two built from exponent bits, never `exp2`/`log2` approximations.

## Layout
| Path | What |
|---|---|
| `tbf16/ops.py` | `quantize_rows`, `prepare_weight`, `scaled_linear` (inference GEMM), Triton fallbacks, small-M GEMV routing |
| `tbf16/attention.py` | `prepare_qkv`, `head_exp`, `head_scale`, inference `sdpa` |
| `tbf16/autograd.py` | training: `ScaledLinearFn`, `ScaledSDPAFn` (torch efficient-attention ops), `FP32LinearFn`, `quantize_cols` |
| `tbf16/conv.py` | scaled Conv1d/2d/3d on fp16 cuDNN (inference) |
| `tbf16/convert.py` | `convert(model, train=...)`, `Linear` (inference), `TrainLinear`, SDPA routing |
| `tbf16/lowprec.py` | fp8 (e4m3/e5m2) / fp4 (e2m1) emulation: block power-of-two scales, packed storage, fp16 GEMM. sm_75 has no fp8/fp4 MMA; never claim it beats fp16. Also fp8-class int8 path (`convert_int8`): int8 storage + `_int_mm`, ~3x less error than e4m3 CPU-measured (fp8 wins only extreme in-block dynamic range: sparse outliers b128, compensated channel scales); T4 speed unmeasured until bench.lowprec runs there. Also NVFP4 simulation (`convert_nvfp4`): e2m1 block 16 + e4m3 block scales + fp32 global, 0.5625 B/weight, 13.43% W+A / 9.51% W-only err vs fp4 17.65% CPU-measured. Also NVFP8 simulation (`convert_nvfp8`): e4m3 block 16 + e4m3 block scales + fp32 global, 1.0625 B/weight, 3.66% W+A / 2.58% W-only vs plain fp8 b128 3.75%/2.66% CPU-measured. Also MXFP8 simulation (`convert_mxfp8`): e4m3 block 32 + e8m0 scale byte, 1.03125 B/weight, OCP rounding 4.15% W+A / 2.93% W-only (block max clips at 448), rounding="up" 3.75%/2.66% CPU-measured. Also int8+fp16-scale variant (`convert_int8_fp16scale`): int8 data, fp16 scale per block, block 32 1.0625 B/weight 0.76% W+A / 0.53% W-only, block 64 1.03125 B/weight 0.84%/0.59% CPU-measured; int8 GEMM, T4 speed unmeasured until bench.lowprec runs there. Training simulation (`convert_train_mxfp8` e4m3 fwd/e5m2 bwd, `convert_train_int8_fp16scale`): algorithm compatibility only, CPU-measured fwd/grad err MXFP8 3.75%/7.46%, int8+fp16scale b32 0.76%/0.76%. Also int4+fp16-scale simulation (`convert_int4_fp16scale`): packed signed int4 [-8,7], fp16 scale/block, block 16 0.625 B/weight 12.06% W+A / 8.54% W-only, block 32 0.5625 B/weight (=NVFP4 bytes) 13.72%/9.70% vs NVFP4 13.43%/9.51%, block 64 15.28%/10.74% CPU-measured; value-exact simulation only (torch has no int4 GEMM; CUDA unpacks to int8 `_int_mm`, not int4 MMA speed -- real int4 needs Triton-Turing-class kernel). Also asymmetric int4+clip (`convert_int4_asym`): unsigned codes [0,15] over block min-max, fp16 scale + packed 4-bit zero/block, per-block interval-shrink search by MSE, block 16 0.65625 B/weight, W-int4/A-int8 6.76% vs symmetric mixed 8.56% / asym min-max 6.96% CPU-measured; exact zero-point correction in simulation, real kernel must fuse it |
| `tbf16/patch.py` | `patch()` TorchFunctionMode (convenience; caches an fp16 weight copy) |
| `tbf16/csrc/*.cu` | CUDA kernels, JIT-built by `tbf16/_ext.py` for sm_75 |
| `tests/` | accuracy vs fp64 references (run on a GPU) |
| `bench/` | speed benchmarks and end-to-end model runs |

## Invariants
- Any fp16 GEMM output must provably fit fp16: `_target_exp(K)` keeps `|C| < K * 4^t <= 65504`.
- Wrap anything that runs an fp16 matmul in `@torch.autocast("cuda", enabled=False)`.
  Autocast(bf16) silently turns fp16 GEMMs back into bf16; this has bitten us three times.
- Training ops must keep tensors in `save_for_backward`, not on `ctx`, so activation
  checkpointing can drop and recompute them.
- Never call `.item()`/`bool()` on GPU tensors in hot paths. The only allowed host sync is the
  attention-backward overflow check (`TBF16_ATTN_CHECK=0` disables it).
- Host CPU launch overhead matters: Triton launches cost ~45 us on slow Xeons, so hot small
  kernels belong in `csrc/`.

## Testing (needs a Turing GPU)
```bash
python -m tbf16                      # environment + quick correctness + speed
python -m tests.test_ops             # linear: CUDA vs Triton backends, edge shapes, ranges
python -m tests.test_accuracy        # linear vs fp64, outliers, tiny/huge values
python -m tests.test_attention       # inference attention accuracy + speed
python -m tests.test_autograd        # gradients vs fp64 (linear, attention, GQA, masks)
python -m tests.test_conv            # scaled convs vs fp64
python -m tests.test_sdpa_api        # SDPA keyword args, masks, strides, head dims
python -m bench.e2e_diffusion --help # diffusers end to end (Wan2.1, Sana)
python -m bench.linear               # GEMM TFLOPS per shape
python -m tests.test_lowprec         # fp8/fp4 vs real CPU fp8/fp4 (ml_dtypes) + fp64; CPU ok
python -m bench.lowprec              # fp8/fp4 emulation vs fp16/tbf16 on a T4
python -m bench.e2e_llm --ref        # HF LLM end to end (needs 2 GPUs for the fp32 reference)
python -m bench.train_llm --recipe bf16+tbf16   # training recipe comparison
```
Accuracy target: relative error vs fp64 within ~5% of torch's own bf16 result (about 1.7e-3).
Report speed honestly, including regressions, in RESULTS.md.

## Conventions
- Match the existing style: short docstrings that explain why, no decorative comments.
- Commit messages: what changed and the measured effect.
- Keep `RESULTS.md` the single source of numbers; README only summarizes.
