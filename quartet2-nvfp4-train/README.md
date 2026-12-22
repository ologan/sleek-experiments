# Quartet II MS-EDEN + NVFP4 + Format-Aware Fusion + ZipSR-AdamW (Zero PyTorch)

An end-to-end, strictly PyTorch-free (`SLEEK_DSL_BLOCK=torch` clean) Blackwell 4-bit pretraining step built exclusively on public [Sleek](https://github.com/ologan/sleek) APIs (`sleek`, `sleek.ptx`, `sleek.quant`, `sleek.dsl`, `sleek_ptx` — zero `sleek._*` private imports).

Unites four frontier 2025–2026 Blackwell pretraining papers into one cohesive, `0 B`-spill PTX 8.8 + `float64`-verified training pipeline:

1. **NVIDIA NVFP4 Pretraining (`arXiv:2509.25149`)** — `1×16` NVFP4 (`E2M1` + `E4M3` microscale + FP32 global scale), 2D `16×16` weight block scaling (bit-identical `W` and `W^T`), padding-free `128×4` `tcgen05` (`SfAtom`) scale-factor swizzle, and element-wise SR (`cvt.rs.satfinite.e2m1x4.f32` on `sm_100a`/`sm_103a`, deterministic software bracket-SR fallback on `sm_120a`/`sm_100f`/`sm_103f`).
2. **Quartet II (`arXiv:2601.22813`)** — Adaptive **Four-over-Six (`4/6`)** forward scaling + **MS-EDEN** unbiased backward gradient estimation (zero-SMEM `H16` RHT + RTN elements + exact `||x||^2 / <x, q>` EDEN scale + unbiased stochastic rounding of the per-block `E4M3` microscale, delivering **`>50%` lower variance** than element-wise E2M1 SR while eliminating systemic E2M1 shrinkage bias).
3. **Format-Aware Fusion (`arXiv:2610.00053`)** & **`pytorch/ao#4932` Dual-Layout Fix** — Single-pass Dual-Layout (`[M, K]` + `[K, M]`) online quantizer and zero-BF16-materialization fused epilogues (`SwiGLU -> H16 -> NVFP4` with `0 B` SMEM, `RMSNorm -> H16 -> NVFP4` with `16 B` SMEM), slashing non-GEMM quantization glue HBM traffic by **`58.9%`** (`2.43×` bandwidth-bound speedup at `4096×4096×11008`).
4. **UFP4 Shrinkage-Bias Ablation (`arXiv:2606.20381`)** & **`ZipSR-AdamW`** — Quantitative float64 comparison of E2M1 RTN shrinkage bias vs uniform UFP4 vs native Blackwell MS-EDEN, paired with masterless 4-bit `ZipSR-AdamW` (`~1.0625 B/param` optimizer state = **`11.29×`** smaller than FP32-master AdamW; **`4.57×`** smaller total param + optimizer VRAM).

---

## Files

| File | Role |
|---|---|
| [`ptx_nvfp4_glue.py`](ptx_nvfp4_glue.py) | Five pure-PTX 8.8 `0 B`-spill Blackwell glue kernels (`nvfp4_rht_quant_1x16`, `nvfp4_weight_2d_16x16`, `nvfp4_dual_layout_quant`, `fused_swiglu_rht_nvfp4`, `fused_rmsnorm_rht_nvfp4`), strict `sleek_ptx` `fence_lint`, and `CUDAGraph`-safe GPU launchers |
| [`oracle.py`](oracle.py) | Independent NumPy `float64` reference: exact `H16` RHT, E2M1/E4M3/UFP4 codecs, `128×4` `tcgen05` swizzle bijection proof, MS-EDEN unbiasedness & `>50%` variance-reduction proof, UFP4 shrinkage-bias ablation, and full 2-layer SwiGLU+RMSNorm MLP fwd+bwd oracle |
| [`train_step.py`](train_step.py) | End-to-end 4-bit 2-layer pretraining step combining Quartet II MS-EDEN, Format-Aware Fusion, `ZipSR-AdamW`, public `@sleek.dsl.kernel` `NVFP4` GEMM contract, and exact HBM traffic / VRAM accounting |
| [`run_modal.py`](run_modal.py) | Single-container air-gapped Modal B200/B300 benchmark harness (`--build-only`, `--local-dry-run`, `--gpus B200 B300 --max-usd 0.50`) |
| [`tests/test_quartet2_cpu.py`](tests/test_quartet2_cpu.py) | Pure-CPU `$0.00` verification suite (96 cubins across 5 Blackwell targets, strict `fence_lint`, `H16` orthogonality, `128×4` swizzle bijection, MS-EDEN statistical proof, UFP4 ablation, FD gradcheck, and 10-step loss-decrease proof) |

---

## Pure-PTX 8.8 CPU Static Preflight (`0 B` Spills & Strict `fence_lint` Clean)

Every kernel compiles cleanly via `sleek.ptx.compile_ptx_to_cubin(..., allow_spill=False, lint=True)` across `sm_120a`, `sm_100f`, `sm_103f`, `sm_100a`, and `sm_103a` (`0 B` stack, `0` spill loads/stores, `0` `sleek_ptx` diagnostics):

| Kernel | `sm_120a` regs / stack | `sm_100f` regs / stack | `sm_103f` regs / stack | `sm_100a` regs / stack | Static SMEM | HW `cvt.rs.e2m1x4` |
|---|---:|---:|---:|---:|---:|:---:|
| `rht16_rtn` | `21` / `0 B` | `19` / `0 B` | `19` / `0 B` | `19` / `0 B` | `0 B` | — |
| `rht16_four_over_six` | `25` / `0 B` | `25` / `0 B` | `25` / `0 B` | `25` / `0 B` | `0 B` | — |
| `rht16_nvfp4_sr` | `25` / `0 B` | `22` / `0 B` | `22` / `0 B` | `19` / `0 B` | `0 B` | `sm_100a`/`sm_103a` |
| `rht16_ms_eden` | `27` / `0 B` | `24` / `0 B` | `24` / `0 B` | `24` / `0 B` | `0 B` | — (E4M3 SR) |
| `weight_2d_16x16_rowonly` | `29` / `0 B` | `29` / `0 B` | `29` / `0 B` | `29` / `0 B` | `0 B` | — |
| `weight_2d_16x16_wt` | `31` / `0 B` | `30` / `0 B` | `30` / `0 B` | `30` / `0 B` | `1,088 B` | — |
| `dual_layout_nvfp4_sr` | `24` / `0 B` | `24` / `0 B` | `24` / `0 B` | `21` / `0 B` | `1,088 B` | `sm_100a`/`sm_103a` |
| `dual_layout_ms_eden` | `27` / `0 B` | `25` / `0 B` | `25` / `0 B` | `25` / `0 B` | `1,088 B` | — (E4M3 SR) |
| `fused_swiglu_rht16_rtn` | `21` / `0 B` | `21` / `0 B` | `21` / `0 B` | `21` / `0 B` | `0 B` | — |
| `fused_swiglu_rht16_46` | `25` / `0 B` | `25` / `0 B` | `25` / `0 B` | `25` / `0 B` | `0 B` | — |
| `fused_rmsnorm_rht16_rtn` | `29` / `0 B` | `28` / `0 B` | `28` / `0 B` | `28` / `0 B` | `16 B` | — |
| `fused_rmsnorm_rht16_46` | `36` / `0 B` | `32` / `0 B` | `32` / `0 B` | `32` / `0 B` | `16 B` | — |

---

## Live RTX 5070 Ti (`sm_120a`) Verification & Benchmarks

Verified live on **NVIDIA GeForce RTX 5070 Ti** (`sm_120a`, `15.53 GiB`, CUDA driver `13.5`, `SLEEK_PTX_OFFLINE=1` air-gapped 12-cubin bundle, `SLEEK_DSL_BLOCK=torch` zero-PyTorch — full JSON in [`results_rtx5070ti.json`](results_rtx5070ti.json)):

### 1. Live GPU vs `float64` Oracle Parity & L2-Flushed `time_graph` Throughput (`flush_l2_mb=64`)

| Kernel (`ptx_nvfp4_glue.py`) | Live GPU Oracle Parity (`128×128`) | `4096×4096` Median / BW | `4096×11008` Median / BW |
|---|---|---:|---:|
| `rht16_rtn` | `rel_l2 = 0.0` (**bit-exact**) | `165.89 µs` (`259.2 GB/s`) | `436.22 µs` (`264.9 GB/s`) |
| `rht16_four_over_six` | `rel_l2 = 0.0` (**bit-exact**) | `219.10 µs` (`196.2 GB/s`) | `577.54 µs` (`200.1 GB/s`) |
| `rht16_nvfp4_sr` (SW bracket-SR on `sm_120a`) | `rel_l2 = 0.0` (**bit-exact**) | `212.99 µs` (`201.8 GB/s`) | `565.25 µs` (`204.4 GB/s`) |
| `rht16_ms_eden` | `rel_l2 = 1.12e-3` (PASS) | **`204.80 µs`** (`209.9 GB/s`) | **`542.72 µs`** (`212.9 GB/s`) |
| `weight_2d_16x16_wt` (`W == W^T.T`) | **`bit_exact = True`** (PASS) | **`94.21 µs`** (`556.5 GB/s`) | **`227.33 µs`** (**`619.8 GB/s`**) |
| `dual_layout_ms_eden` (single-pass `[M,K]+[K,M]`) | `row = 0.0`, `col = 1.06e-3` (PASS) | `356.35 µs` (`147.1 GB/s`) | `950.27 µs` (`148.3 GB/s`) |
| `fused_swiglu_rht16_46` | `rel_l2 = 0.0` (**bit-exact**) | `233.47 µs` (`327.9 GB/s`) | `618.50 µs` (`332.6 GB/s`) |
| `fused_rmsnorm_rht16_46` | `rel_l2 = 0.0`, `inv_rms = 1.5e-7` | `229.38 µs` (`187.5 GB/s`) | `602.11 µs` (`192.0 GB/s`) |

### 2. 15-Step Quartet II MS-EDEN + `ZipSR-AdamW` Training Convergence (`64×64×128`)

- **`ZipSR-AdamW` (`26,248 B` optimizer state, `11.26×` smaller than FP32-master):** loss drops **`0.238683 → 0.016824`** (`0.0705×`, `-93.0%`), matching `FP32-AdamW` (`295,680 B`, `0.238683 → 0.016377`). Live RTX 5070 Ti PTX quantization step verified across all 15 iterations (`0.238683 → 0.016154`).

---

## Quickstart

```bash
# 1. Pure-CPU full verification suite ($0.00, zero GPU, zero PyTorch):
SLEEK_DSL_BLOCK=torch pytest -q tests/test_quartet2_cpu.py

# 2. Precompile air-gapped Blackwell cubin bundle on CPU ($0.00):
SLEEK_DSL_BLOCK=torch python run_modal.py --build-only

# 3. Local Blackwell GPU air-gapped smoke test ($0.00):
SLEEK_DSL_BLOCK=torch python run_modal.py --local-dry-run

# 4. Single-container Modal B200 / B300 benchmark under hard USD cap (paid):
python run_modal.py --gpus B200 B300 --max-usd 0.50
```

## Licence

BSD 3-Clause — see [`../LICENSE`](../LICENSE).
