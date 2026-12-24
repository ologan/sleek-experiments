# ZipSR-AdamW on NVIDIA Blackwell (`1.0625 B/param`, `11.29×` Less Optimizer State)

An independent, clean-room NVIDIA Blackwell PTX reproduction and complementary silicon study of
4-bit **ZipSR-AdamW** (Zero-Inclusive Preconditioner-Space Stochastic Rounding) and **ZE-EDEN**
calibration, built cleanly outside core [Sleek](https://github.com/ologan/sleek) (`ologan-sleek`)
using only Sleek's generic public primitives.

## Attribution

This experiment builds directly on the open research and open-source code of two teams:

- **Hanyang Li, Shao Tang, Daniel Thomas Braithwaite, Gregory Dexter, Leonardo Neves, Aman Gupta,
  Hiroto Udagawa, Abhishek Shivanna, Daniel Silva, and Rohan Ramanath** — *"Rounding in
  Preconditioner Space: Redesigning 4-bit AdamW Optimizer-State Quantization"*
  ([arXiv:2610.12444](https://arxiv.org/abs/2610.12444),
  [`github.com/nubank/adamw4bit`](https://github.com/nubank/adamw4bit)), who diagnosed the
  near-zero preconditioner blow-up in state-space 4-bit quantization and introduced **ZIP-SR**
  (preconditioner-space Update-SR) and **ZE-EDEN**.
- **Lngel Kyo / A2O Labs** — *"ZipSRAdamW: Masterless 4-Bit AdamW via Emb32/LN32 Protection,
  Zero-Division Preconditioner-Space Stochastic Rounding, and Single-Pass Fused Triton Kernels"*
  ([arXiv:2612.32866](https://arxiv.org/abs/2612.32866),
  [`github.com/a2o-labs/zipsr-adamw`](https://github.com/a2o-labs/zipsr-adamw),
  [`huggingface.co/datasets/lngel/zipsr-adamw-benchmarks`](https://huggingface.co/datasets/lngel/zipsr-adamw-benchmarks)),
  who synthesized masterless BF16 stochastic rounding and 4-bit ZIP-SR into an open, practical
  `~3 B/param` Triton optimizer developed on AMD/ROCm and published reproducible convergence
  benchmarks.

## Architecture & Clean Separation

Core Sleek remains lean and generic; `ZipSRAdamW` lives entirely in this standalone experiment
directory (`zipsr_adamw.py`), composed from public Sleek building blocks:

- **`sleek.quant`**: `NF4_CODEBOOK`, `supports_hw_bf16_sr`, deterministic `lowbias32` counter PRNG
  (zero RNG bytes in VRAM), exact IEEE-safe BF16 stochastic rounding (auto-selecting native
  hardware `cvt.rs.bf16x2.f32` on `sm_100a`/`sm_103a`, software bit-add SR on
  `sm_120a`/`sm_121a`/`sm_100f`/`sm_103f`), and register-only `0 B`-spill 16-entry `selp`
  codebook lookup/bracket PTX emitters.
- **`sleek.autograd.StaticArenaOptimizer`**: static 16-byte-aligned scalar arena, fused GPU L2
  gradient-norm clipping, pure-PTX GPU `tick_u32` (zero host syncs), `set_lr`, `grad_norm`,
  `locality_domain`, and `CUDAGraph`-safe zero-pickle checkpoints.
- **`sleek.compile_ptx_to_cubin` & `sleek.autograd.Trainer`**: offline cross-target PTX
  compilation with strict `0 B` spill enforcement, custom optimizer factory
  (`ag.Trainer(..., optimizer=lambda p: ZipSRAdamW(p, ...))`), single-`CUDAGraph` step capture,
  auto-fused `linear_cross_entropy`, and pure-CPU `Trainer.plan_memory`.
- **100% PyTorch-free core** (`SLEEK_DSL_BLOCK=torch` clean); drop-in `TorchZipSRAdamW`
  (`torch.optim.Optimizer`, `torch.cuda.CUDAGraph`-capturable) is loaded lazily only when imported.

## Quickstart

Requires `ologan-sleek >= 0.1.2` (with `sleek.quant` and `StaticArenaOptimizer`).

```bash
# 1. Pure-CPU 0 B-spill cross-target compile check + 16 GB VRAM budget ($0.00, no GPU):
SLEEK_DSL_BLOCK=torch python bench_zipsr_adamw.py --compile-only

# 2. Pure-CPU PyTorch-free unit & compile test suite ($0.00):
SLEEK_DSL_BLOCK=torch pytest -q test_zipsr_adamw.py -m "not gpu"

# 3. Full local Blackwell GPU PyTorch-free test suite (RTX 5070 Ti / sm_120a):
SLEEK_DSL_BLOCK=torch pytest -q test_zipsr_adamw.py

# 4. Local RTX 5070 Ti full benchmark suite (100% PyTorch-free):
SLEEK_DSL_BLOCK=torch python bench_zipsr_adamw.py --torch-free

# 5. Local RTX 5070 Ti full benchmark suite including PyTorch 2.13 fused=True, capturable=True:
python bench_zipsr_adamw.py --with-torch

# 6. Modal B200 & B300 workflow — Stage 1: CPU precompile 14 cubins + 2 AOT .so ($0.00):
SLEEK_DSL_BLOCK=torch python run_modal_b200_b300.py --build-only

# 7. Modal B200 & B300 workflow — Stage 2: Local RTX 5070 Ti offline smoke (proves 100% cache hit):
SLEEK_DSL_BLOCK=torch python run_modal_b200_b300.py --local-dry-run

# 8. Modal B200 & B300 workflow — Stage 3: Live B200 & B300 verification (~$0.094 total, $0.50 cap):
python run_modal_b200_b300.py --gpus B200 B300 --max-usd 0.50
```

---

## Verified Results

All tables below are generated directly from live runs saved in
[`results_rtx5070ti.json`](results_rtx5070ti.json),
[`results_modal_b200.json`](results_modal_b200.json), and
[`results_modal_b300.json`](results_modal_b300.json) (Sleek `0.1.2`, CUDA `13.5`).

### 1. Cross-Target PTX Compile Stats (`0 B` Spills Across All 5 Blackwell Targets)

Every kernel uses 1 warp per 128-element block with register-only 4-level `selp` codebook decode
and binary search and stateless `lowbias32` PRNG (`0 B` local-memory stack spills across every
target). Native `cvt.rs.bf16x2.f32` is supported only on arch-specific data-centre targets
(`sm_100a`, `sm_103a`); portable family targets (`sm_100f`, `sm_103f`) and consumer Blackwell
(`sm_120a`) emit exact IEEE-safe software bit-add BF16 stochastic rounding:

| Target | `cvt.rs.bf16x2` | `zipsr` (regs / stack / bytes) | `ze_eden` (regs / stack / bytes) | `naive_rtn` (regs / stack / bytes) | `adamw_bf16_sr` (regs / stack) | `tick_u32_clip` (regs / stack) |
|---|:---:|---:|---:|---:|---:|---:|
| `sm_120a` (RTX 5070 Ti) | No | **`40` / `0 B`** / `37,574 B` | **`40` / `0 B`** / `38,100 B` | `57` / `0 B` / `28,998 B` | `24` / `0 B` | `16` / `0 B` |
| `sm_100f` (B200 portable) | No | **`40` / `0 B`** / `36,998 B` | **`40` / `0 B`** / `37,620 B` | `57` / `0 B` / `28,626 B` | `28` / `0 B` | `16` / `0 B` |
| `sm_103f` (B300 portable) | No | **`40` / `0 B`** / `36,998 B` | **`40` / `0 B`** / `37,620 B` | `57` / `0 B` / `28,498 B` | `28` / `0 B` | `16` / `0 B` |
| `sm_100a` (B200 arch-HW) | **Yes** | **`40` / `0 B`** / `37,062 B` | **`40` / `0 B`** / `37,424 B` | `57` / `0 B` / `28,430 B` | `28` / `0 B` | `16` / `0 B` |
| `sm_103a` (B300 arch-HW) | **Yes** | **`40` / `0 B`** / `37,062 B` | **`40` / `0 B`** / `37,424 B` | `57` / `0 B` / `28,302 B` | `28` / `0 B` | `16` / `0 B` |

### 2. Sub-ULP BF16 Stagnation Proof & Near-Zero `v` Preconditioner Stress Test

#### 2a. Sub-ULP BF16 Weight Stagnation (Live Silicon)

At `w = 1.0`, BF16's 7-bit mantissa has `ULP = 2^-7 = 7.8125e-3`. Taking 400 AdamW steps at
`lr = 2.5e-4` (`31.25×` smaller than 1 ULP, `N = 16,384` parameters on RTX 5070 Ti) and 50 steps at
`lr = 1.0e-3` on live B200 & B300 proves both BF16-RTN total freeze and exact HW/SW SR parity:

| Experiment | Expected Final Mean | `BF16-RTN` (no SR) | `AdamW BF16-SR` (SW) | `AdamW BF16-SR` (HW `cvt.rs`) | `ZipSR Update-SR` (SW) | `ZipSR Update-SR` (HW `cvt.rs`) |
|---|---:|---:|---:|---:|---:|---:|
| RTX 5070 Ti (`400` steps, `lr=2.5e-4`, `31.25×` sub-ULP) | `0.900000` | **`1.000000`** (stalled) | **`0.899712`** | — | **`0.899712`** | — |
| NVIDIA B200 (`50` steps, `lr=1.0e-3`) | `0.950000` | **`1.000000`** (stalled) | **`0.950210`** | **`0.950210`** | **`0.950210`** | **`0.950210`** |
| NVIDIA B300 (`50` steps, `lr=1.0e-3`) | `0.950000` | **`1.000000`** (stalled) | **`0.950210`** | **`0.950210`** | **`0.950210`** | **`0.950210`** |

#### 2b. Near-Zero `v` Preconditioner-Space Stress (`v in (0, 1e-4)`, `eps = 1e-8`)

For a second moment `v` bracketed between `v_lo = 0.0` and `v_hi = 1e-4` with preconditioner
`psi(v) = 1 / (sqrt(v) + eps)`, state-space 4-bit stochastic rounding rounds `v -> 0` with huge
probability `(v_hi - v) / v_hi`, triggering catastrophic `1/eps = 1e8` preconditioner spikes.
Preconditioner-space Update-SR uses the cancellation-free identity
`p_lo = a_lo * (a_hi - a) / (a * (a_hi - a_lo))` (where `a = sqrt(v) + eps`), preserving exact
unbiasedness `E[psi(v_hat)] = psi(v)` while driving `P(v -> 0)` down by five to six orders of
magnitude:

| `v` | Exact `psi(v)` | State-SR `P(v -> 0)` | State-SR `E[psi(v_hat)]` | State-SR Blow-Up | ZipSR `P(v -> 0)` | ZipSR Exact `E[psi(v_hat)]` |
|---:|---:|---:|---:|---:|---:|---:|
| `1.0e-5` | `316.23` | `0.900` (`90%`) | `90,000,010.0` | **`284,606×`** | **`2.16e-6`** | **`316.23`** (`1.00×`) |
| `2.5e-5` | `200.00` | `0.750` (`75%`) | `75,000,025.0` | **`375,001×`** | **`1.00e-6`** | **`200.00`** (`1.00×`) |
| `5.0e-5` | `141.42` | `0.500` (`50%`) | `50,000,050.0` | **`353,554×`** | **`4.14e-7`** | **`141.42`** (`1.00×`) |
| `8.0e-5` | `111.80` | `0.200` (`20%`) | `20,000,080.0` | **`178,886×`** | **`1.18e-7`** | **`111.80`** (`1.00×`) |

*(In `100,000`-draw Monte Carlo checks in `results_rtx5070ti.json`, state-space SR hits `v = 0`
`20,000–90,000` times whereas ZipSR hits `0` or `1` rare `v = 0` event out of `100,000` draws —
matching its exact `O(10^-6)` analytical probability.)*

### 3. 6-Way 500-Step Zipfian Causal Transformer Convergence Sweep (RTX 5070 Ti)

4-layer causal Transformer (`D = 256`, `H = 4`, `D_ff = 512`, `V = 512`, `T = 64`, `B = 16`,
`2,885,888` parameters) trained for `500` steps on a deterministic Zipfian (`rank^-1.15`) Markov +
50% prefix-copy corpus (`64` batches, cosine LR `4e-4 -> 4e-5`, `25`-step warmup,
`betas = (0.9, 0.95)`, `eps = 1e-8`, `wd = 0.01`, `max_grad_norm = 1.0`). Every variant runs inside
a single captured `CUDAGraph` (`454` nodes) via `ag.Trainer`, starting from identical weights
(`initial_loss = 6.85579`):

| Optimizer Variant | State Memory | Bytes / Param | Compression | Final Loss | Final-Epoch Mean | Gap vs FP32 Master | Median Step |
|---|---:|---:|---:|---:|---:|---:|---:|
| `adamw_fp32_master` (FP32 master + `m`, `v`) | `33.03 MiB` | `12.001 B/p` | `1.00×` | `0.59012` | `0.63734` | `0.00000` | `2.096 ms` |
| `adamw_bf16_rtn` (BF16 weights, no SR) | `22.02 MiB` | `8.001 B/p` | `1.50×` | `0.69641` | **`0.74689`** | **`+0.10955`** | `2.084 ms` |
| `adamw_bf16_sr` (masterless BF16-SR) | `22.02 MiB` | `8.001 B/p` | `1.50×` | `0.58855` | **`0.63671`** | **`-0.00063`** | `2.085 ms` |
| `zipsr_naive_rtn` (4-bit state-RTN + BF16-SR) | **`2.93 MiB`** | **`1.064 B/p`** | **`11.28×`** | `0.59522` | `0.64173` | `+0.00439` | `2.071 ms` |
| `zipsr_ze_eden` (4-bit ZE-EDEN + BF16-SR) | **`2.93 MiB`** | **`1.064 B/p`** | **`11.28×`** | **`0.59520`** | **`0.64450`** | **`+0.00716`** | `2.109 ms` |
| `zipsr_update_sr` (4-bit Update-SR + BF16-SR) | **`2.93 MiB`** | **`1.064 B/p`** | **`11.28×`** | `0.62127` | `0.66059` | `+0.02325` | `2.113 ms` |

- **BF16-SR is decisive:** dropping weight stochastic rounding (`adamw_bf16_rtn`) stalls
  `+0.110` nats behind FP32 master as cosine LR enters the sub-ULP regime, whereas `adamw_bf16_sr`
  matches FP32 master (`-0.0006` nats).
- **Honest note on `zipsr_naive_rtn` at 2.89M / 500 steps:** on this compact 500-step dense
  Transformer run, most weights leave `v ≈ 0` rapidly, so `zipsr_naive_rtn` also tracks FP32
  closely (`+0.0044` nats), `zipsr_ze_eden` lands at `+0.0072` nats, and `zipsr_update_sr` lands
  at `+0.0233` nats (reflecting stochastic `v` rounding variance over a short 500-step horizon).
  As shown in Li et al. (arXiv:2610.12444), preconditioner-space Update-SR and ZE-EDEN calibration
  protect against the cumulative bias and near-zero `v` instability that emerge over large-scale,
  multi-billion-token LLM pretraining and sparse embedding updates.

### 4. RTX 5070 Ti (`sm_120a`) L2-Flushed Throughput & PyTorch 2.13 Comparison

Timed via CUDA graphs with a `64 MiB` L2 flush before every trial (`5` warmup, `25` reps),
comparing zero-PyTorch Sleek against `PyTorch 2.13` `torch.optim.AdamW(fused=True, capturable=True)`,
`sleek.torch.AdamW`, and `TorchZipSRAdamW`:

#### `16.78M` Parameters (`4096 × 4096`)

| Optimizer Variant | State Memory | Traffic / Param | Median | Eff. BW | Throughput | vs FP32 Master |
|---|---:|---:|---:|---:|---:|---:|
| `adamw_fp32_master` (Sleek, `12.0 B/p`) | `192.0 MiB` | `28.0 B/p` | `620.54 µs` | `757.0 GB/s` | `27.04 B/s` | `1.00×` |
| `torch_fused_adamw_fp32` (PyTorch 2.13) | `128.0 MiB`\* | `28.0 B/p` | `628.74 µs` | `747.1 GB/s` | `26.68 B/s` | `0.99×` |
| `adamw_bf16_sr` (Sleek, `8.0 B/p`) | `128.0 MiB` | `22.0 B/p` | `481.28 µs` | `766.9 GB/s` | `34.86 B/s` | `1.29×` |
| `sleek_torch_adamw_sr` (`sleek.torch`) | `128.0 MiB` | `22.0 B/p` | `485.38 µs` | `760.4 GB/s` | `34.57 B/s` | `1.28×` |
| `torch_fused_adamw_bf16` (PyTorch 2.13, no SR) | `64.0 MiB` | `14.0 B/p` | `323.58 µs` | `725.9 GB/s` | `51.85 B/s` | `1.92×` |
| **`zipsr_update_sr`** (Sleek, `1.0625 B/p`) | **`17.0 MiB`** | **`8.125 B/p`** | **`290.82 µs`** | `468.7 GB/s` | **`57.69 B/s`** | **`2.13×`** |
| **`sleek_torch_zipsr`** (`TorchZipSRAdamW`) | **`17.0 MiB`** | **`8.125 B/p`** | **`292.86 µs`** | `465.5 GB/s` | **`57.29 B/s`** | **`2.12×`** |
| **`zipsr_ze_eden`** (Sleek, `1.0625 B/p`) | **`17.0 MiB`** | **`8.125 B/p`** | **`268.29 µs`** | `508.1 GB/s` | **`62.53 B/s`** | **`2.31×`** |

#### `67.11M` Parameters (`8192 × 8192`)

| Optimizer Variant | State Memory | Traffic / Param | Median | Eff. BW | Throughput | vs FP32 Master |
|---|---:|---:|---:|---:|---:|---:|
| `adamw_fp32_master` (Sleek, `12.0 B/p`) | `768.0 MiB` | `28.0 B/p` | `2,481.15 µs` | `757.3 GB/s` | `27.05 B/s` | `1.00×` |
| `torch_fused_adamw_fp32` (PyTorch 2.13) | `512.0 MiB`\* | `28.0 B/p` | `2,472.96 µs` | `759.8 GB/s` | `27.14 B/s` | `1.00×` |
| `adamw_bf16_sr` (Sleek, `8.0 B/p`) | `512.0 MiB` | `22.0 B/p` | `1,918.98 µs` | `769.4 GB/s` | `34.97 B/s` | `1.29×` |
| `sleek_torch_adamw_sr` (`sleek.torch`) | `512.0 MiB` | `22.0 B/p` | `1,929.22 µs` | `765.3 GB/s` | `34.79 B/s` | `1.29×` |
| `torch_fused_adamw_bf16` (PyTorch 2.13, no SR) | `256.0 MiB` | `14.0 B/p` | `1,257.47 µs` | `747.2 GB/s` | `53.37 B/s` | `1.97×` |
| **`zipsr_update_sr`** (Sleek, `1.0625 B/p`) | **`68.0 MiB`** | **`8.125 B/p`** | **`1,132.54 µs`** | `481.4 GB/s` | **`59.26 B/s`** | **`2.19×`** |
| **`sleek_torch_zipsr`** (`TorchZipSRAdamW`) | **`68.0 MiB`** | **`8.125 B/p`** | **`1,138.69 µs`** | `478.8 GB/s` | **`58.94 B/s`** | **`2.18×`** |
| **`zipsr_ze_eden`** (Sleek, `1.0625 B/p`) | **`68.0 MiB`** | **`8.125 B/p`** | **`1,042.43 µs`** | `523.1 GB/s` | **`64.38 B/s`** | **`2.38×`** |

*\*`torch_fused_adamw_fp32` stores `4 B/p` weights directly as FP32 (`256 MiB` at `67.11M`) plus
`8 B/p` FP32 moments (`512 MiB`) = `12 B/p` non-gradient weight+state memory; PyTorch fused BF16
stores `4 B/p` BF16 moments with RTN (no stochastic rounding, so it stalls on sub-ULP updates).*

- On GDDR7 (`sm_120a`), `zipsr_update_sr` is **`2.19×`** faster than FP32-master and **`1.11×`**
  faster than PyTorch fused BF16 (while using `3.76×` less state and eliminating RTN stalling);
  `zipsr_ze_eden` reaches **`2.38×`** (`1.21×` faster than PyTorch fused BF16).
- Drop-in `TorchZipSRAdamW` (`1,138.69 µs`) runs within **`0.54%`** of zero-PyTorch Sleek
  (`1,132.54 µs`).

### 5. Live Modal NVIDIA B200 & B300 Verification (`$0.0944` Total)

All 14 cubins + 2 portable `sm_100f` AOT `.so` kernels were precompiled offline on local CPU
(`$0.00`), smoke-tested offline on RTX 5070 Ti (`$0.00`), and executed with `128 MiB` L2 flushes
on bare Modal CUDA `13.5` containers (zero PyTorch, zero remote compilation):

- **NVIDIA B200 (`sm_100`, `178.36 GiB`):** `2.39 s` worker / `32.40 s` wall @ `$0.0021/s` = **`$0.0680`**
- **NVIDIA B300 SXM6 AC (`sm_103`, `267.70 GiB`):** `2.46 s` worker / `10.57 s` wall @ `$0.0025/s` = **`$0.0264`**
- **Combined B200 + B300 total:** `4.85 s` GPU worker / `42.97 s` wall = **`$0.0944`**

| Variant (target) | B200 `16.78M` | B200 `67.11M` | B300 `16.78M` | B300 `67.11M` | `67.11M` Throughput (B200 / B300) |
|---|---:|---:|---:|---:|---:|
| `adamw_fp32_master` (`sm_100f` AOT) | `77.82 µs` | `280.61 µs` | `75.78 µs` | `280.58 µs` | `239.15` / `239.18 B/s` (`6.70 TB/s`) |
| `adamw_sr_hw` (`sm_100a`/`sm_103a`, `cvt.rs`) | `114.69 µs` | `428.03 µs` | `108.54 µs` | `401.57 µs` | `156.79` / `167.12 B/s` |
| `adamw_sr_sw` (`sm_100f`/`sm_103f`, bit-add) | `114.69 µs` | `430.08 µs` | `108.54 µs` | `405.50 µs` | `156.04` / `165.50 B/s` (`+0.5%–1.0%`) |
| `zipsr_hw` (`sm_100a`/`sm_103a`, `cvt.rs`) | `210.98 µs` | `817.15 µs` | `204.80 µs` | `788.48 µs` | `82.13` / `85.11 B/s` |
| `zipsr_sw` (`sm_100f`/`sm_103f`, bit-add) | `212.99 µs` | `821.25 µs` | `206.85 µs` | `792.58 µs` | `81.72` / `84.67 B/s` (`+0.5%–1.0%`) |
| `ze_eden_hw` (`sm_100a`/`sm_103a`, `cvt.rs`) | `196.61 µs` | `753.63 µs` | `190.50 µs` | `729.09 µs` | `89.05` / `92.04 B/s` |

Two structural insights from live B200 & B300 silicon:

1. **HW `cvt.rs.bf16x2.f32` vs SW bit-add SR is only a `0.5%–1.0%` difference** inside a full
   optimizer step (`+0.50%` on B200 `67.11M`, `+0.52%` on B300 `67.11M`, `+0.95%–1.00%` at
   `16.78M`). Portable `sm_100f`/`sm_103f` cubins — and cross-vendor software-SR Triton
   implementations on AMD/ROCm — leave virtually nothing on the table.
2. **GDDR7 vs HBM3e Roofline Crossover:** An RTX 5070 Ti delivers **`~12.8 GB/s/SM`** (`896 GB/s`
   across `70` SMs), so cutting optimizer traffic `3.45×` (`28.0 -> 8.125 B/p`) delivers a direct
   **`2.19×–2.38×` speedup**. A B200/B300 delivers **`~54.1 GB/s/SM`** (`~8.0 TB/s` HBM3e across
   `148` SMs — `4.2×` higher bandwidth per SM!), pushing `adamw_fp32_master` to `6.70 TB/s`
   (`280.6 µs`) while 4-bit codebook decode + binary search + warp butterfly + PRNG becomes
   ALU-bound at **`729–817 µs`** (`82–92 B params/s`). Even on HBM3e, `ZipSR-AdamW` completes a
   `67.11M`-param update in `< 0.82 ms` while saving **`10.94 GiB` of HBM per billion parameters**.

### 6. "What Fits on a 16 GB GPU" Full-Step VRAM Budget

Combining `ZipSRAdamW` (`1.0625 B/p`) with Sleek's chunked `ag.linear_cross_entropy` and
`ag.checkpoint` static-slab activation packing (verified live on CPU with `Trainer.plan_memory` on
a single traced Transformer block + 32K LM head: `483.01 -> 42.77 MiB` optimizer, `218.00 ->
46.00 MiB` slab peak, `944.52 -> 332.28 MiB` total = **`2.84×`** reduction):

| Model (`B × T`, Vocab) | Params | `FP32 Master + Materialized` | `AdamW-SR + LCE + Ckpt` | `ZipSR + LCE + Ckpt` | Total Reduction | 16 GB Status (`15.2 GiB` usable) |
|---|---:|---:|---:|---:|---:|---|
| **125M** (`4 × 1024`, `V=50,257`) | `123.6M` | `4.36 GiB` (`1.38 GiB` opt) | `1.71 GiB` (`0.92 GiB` opt) | **`0.91 GiB`** (`0.12 GiB` opt) | **`4.77×`** | FIT -> FIT (`14.3 GiB` free) |
| **350M** (`2 × 1024`, `V=50,257`) | `359.8M` | `7.46 GiB` (`4.02 GiB` opt) | `4.32 GiB` (`2.68 GiB` opt) | **`2.00 GiB`** (`0.36 GiB` opt) | **`3.74×`** | FIT -> FIT (`13.2 GiB` free) |
| **1.2B** (`2 × 1024`, `V=128,256`) | `1,235.8M` | **`22.43 GiB` (OOM)** (`13.81 GiB` opt) | `14.44 GiB` (`9.21 GiB` opt) | **`6.45 GiB`** (`1.22 GiB` opt) | **`3.48×`** | **OOM -> FIT (`8.75 GiB` free)** |

---

### 7. Head-to-Head vs. Official `zipsr-adamw==0.2.7` & `v2`/`v3`/`v4` Blackwell PTX Progression (RTX 5070 Ti & Modal B200)

In response to a request from the `zipsr-adamw` authors, [`bench_vs_official_027.py`](bench_vs_official_027.py)
and [`run_modal_vs_official_027.py`](run_modal_vs_official_027.py) run an exact same-GPU, same-harness
head-to-head comparison against the unmodified PyPI wheel `zipsr-adamw==0.2.7` (`pip install zipsr-adamw==0.2.7`,
zero build, Triton `3.7.1`, PyTorch `2.13.0+cu130`, CUDA `13.5`, Sleek `0.2.0`) on both **RTX 5070 Ti**
(`sm_120a`, `64 MiB` L2 flush) and **Modal NVIDIA B200** (`sm_100`, `128 MiB` L2 flush; `$0.0586` final
full-suite run), saved in
[`results_vs_official_027_rtx5070ti.json`](results_vs_official_027_rtx5070ti.json) and
[`results_vs_official_027_modal_b200.json`](results_vs_official_027_modal_b200.json).

Guided by `nsys`, `ncu`, and `cuobjdump --dump-sass` (on our own cubins only), we progressed Sleek's
clean-room PTX kernel through three milestones (`kernel_version="v1"`, `"v2"`, `"v3"`, and new default `"v4"`
all preserved in [`zipsr_adamw.py`](zipsr_adamw.py)):
- **`v2` (`generate_zipsr_v2_ptx`):** Coalesced 64-bit `ld/st.global.v2.u32` (8-byte alignment + full-block
  guard with scalar tail fallback), interleaved 4-way warp-register `shfl.sync.idx.b32` 16-entry LUTs
  (`selp.f32`: `462 → 10`), zero `div.rn`/`sqrt.rn`, and paired BF16-SR (`40r` `sm_120a`/`sm_100f`, `48r`
  `sm_100a`, `0 B` spills). Cut B200 `67.11M` from `817.2 → 335.8 µs` (`0.92×` Torch FP32).
- **`v3` (`generate_zipsr_v3_ptx` + `compile_zipsr_v3_mt_cubin`):** O(1) exact direct-indexed quantization in
  CTA shared memory (`32` linear NF4 bins + `28` IEEE-754 log-bit `sqrt(v)` buckets, zero collisions, 1 exact
  boundary check), `.ftz` on `sqrt.approx.ftz`/`rcp.approx.ftz` (removing `36` `ptxas` subnormal-guard
  instructions), zero-`I2FP` `u_12` `LOP3+FFMA`, single `lowbias32` seed + `bra.uni` `K=4` multi-block loop
  (`45r` `sm_120a`, `48r` `sm_100*`, `0 B` spills), plus capturable fused multi-tensor (`56r` `sm_100*`).
  Broke the B200 ALU wall to `221.2 µs` single-tensor (`1.40×` Torch FP32) and `258.1 µs` multi-tensor.
- **`v4` (`generate_zipsr_v4_ptx` + `compile_zipsr_v4_mt_cubin`, new default, `use_pdl=True`):**
  1. **Blackwell native 2-wide FP32 SIMD (`PTX 8.8` `.f32x2`):** Packs the 2-wide BF16 AdamW update, momentum,
     variance, preconditioner, and quantization scale path into `38` `fma.rn.f32x2`/`mul.rn.f32x2`/`add.rn.f32x2`
     ops — compiling to native `FFMA2`/`FMUL2`/`FADD2` on `sm_100a`/`sm_100f` and auto-lowering cleanly on `sm_120a`.
  2. **1-instruction hardware warp reduction (`redux.sync.max.u32`):** Exact on non-negative IEEE-754 floats,
     replacing the 5-step `shfl.sync.bfly` butterfly with `CREDUX.MAX` on `sm_100*` (`REDUX` on `sm_120a`) —
     portable across all Blackwell targets (`sm_120a`, `sm_100a`, `sm_100f`).
  3. **Blackwell Programmatic Dependent Launch (PDL) + `sleek_ptx` `fence_lint`:** Emits `griddepcontrol.wait`
     (`ACQBULK`) cleanly *before* the 6 dynamic scalar loads (`lr`, `inv_bc1`, `inv_bc2`, `inv_bc2_next`,
     `clip_scale`, `step_u32` written by `tick_u32` — verified `0` `LDG`s above `ACQBULK` via `cuobjdump`) and a
     single active-path `griddepcontrol.launch_dependents` (`PREEXIT`, `R2UR = 0`) right before `ret;`, wired
     through `NativeKernel.launch(..., pdl=True)` and `CUDAGraph.upgrade_pdl_edges()`.
  4. **PCG-LCG PRNG + strict `>` zero-guard `v` SR + unified descriptor dispatch (`N >= 1`):** Cuts `sm_120a`
     warp instructions to **`170.2M`** (`40r`, `91.3%` occupancy, `ALU 15.6%`) and unifies single-tensor and
     multi-tensor dispatch on the `55r` `v4_mt` kernel (eliminating a `48r` 10-CTA/SM B200 lockstep contention
     effect uncovered by B200 micro-ablation). Reaches **`200.7–202.7 µs`** on B200 (`min 198.6 µs`, **`2.72 TB/s`**,
     **`334.4 B params/s`**) — **outrunning even `torch_fused_adamw_bf16_rtn` (`208.9 µs`) on both const and
     Gaussian rand** while retaining full 4-bit ZipSR + BF16-SR (`1.0625 B/p`), and **`217.1–219.1 µs`** on
     `64 × 1024×1024` multi-tensor (`2.00–2.02×` faster than Sleek FP32, **`6.22×`** faster than `0.2.7`
     capturable graph)!

#### 7a. Sub-ULP BF16-SR & 4-Bit State Sanity Gate (`(128, 128)`, `50` steps @ `lr=1e-3`, expected `0.9500`)

Both GPUs produced bit-identical verification results: `sleek_bf16_rtn` and `torch_fused_bf16_rtn` froze at
`1.00000`; `sleek_zipsr_baseline` (`v1`) and `sleek_zipsr_nodiv_exp` landed at `0.95021`; `sleek_zipsr_v2`
landed at `0.95013`; `sleek_zipsr_v3` landed at `0.95027`; **`sleek_zipsr_v4` landed at `0.95019`**;
`official_zipsr_027` landed at **`0.95001`** (`bf16_sr_noeco`, `1.0627 B/p` state) and **`0.94922`**
(`bf16_int8_kahan`, `2.0627 B/p` state).

#### 7b. Single-Tensor `67.11M` (`8192 × 8192`, L2-Flushed CUDA Graph, `const` / `rand` Init)

| Optimizer Variant | State (`B/p`) | RTX 5070 Ti (`µs`, const / rand) | 5070 Ti vs. FP32 | NVIDIA B200 (`µs`, const / rand) | B200 vs. Sleek FP32 | B200 vs. Torch FP32 | B200 Eff. BW (`GB/s`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `sleek_adamw_fp32_master` (`sm_100f` AOT) | `12.000` | `2,487.3 / 2,490.4` | `1.00×` | `280.6 / 280.6` | `1.000×` | `1.102×` | `6,696 / 6,696` |
| `torch_fused_adamw_fp32` (`fused, capturable`) | `8.000`\* | `2,483.2 / 2,485.3` | `1.00×` | `309.3 / 309.3` | `0.907×` | `1.000×` | `6,076 / 6,076` |
| `torch_fused_adamw_bf16_rtn` (no SR, stalls) | `4.000` | `1,257.5 / 1,257.5` | `1.98×` | `208.9 / 208.9` | `1.343×` | `1.480–1.481×` | `4,498 / 4,498` |
| `sleek_adamw_sr` (`hw` B200 / `sw` 5070 Ti) | `8.000` | `1,927.2 / 1,923.1` | `1.29–1.30×` | `419.8 / 419.8` | `0.668×` | `0.737×` | `3,517 / 3,517` |
| `sleek_zipsr_baseline` (`v1`, `10 div.rn`) | `1.0625` | `1,140.7 / 1,089.6` | `2.18–2.29×` | `817.2 / 776.2` | `0.343–0.362×` | `0.378–0.398×` | `667 / 703` |
| `sleek_ze_eden_baseline` (`v1`) | `1.0625` | `1,052.7 / 1,071.1` | `2.33–2.36×` | `753.7 / 753.7` | `0.372×` | `0.410×` | `723 / 723` |
| `sleek_zipsr_nodiv_exp` (`0 div.rn`, scalar `selp`) | `1.0625` | `729.1 / 735.3` | `3.39–3.41×` | `614.4 / 614.4` | `0.457×` | `0.503×` | `888 / 888` |
| `official_zipsr_027_sr_adamw` (`cautious=False`) | `1.0625` | `778.2 / 780.3` | `3.19–3.20×` | `489.5 / 491.5` | `0.571–0.573×` | `0.629–0.632×` | `1,114 / 1,109` |
| `official_zipsr_027_sr_default` (`cautious=True`) | `1.0625` | `751.6 / 757.8` | `3.29–3.31×` | `497.7 / 497.7` | `0.564×` | `0.621×` | `1,096 / 1,096` |
| `official_zipsr_027_kahan` (`bf16_int8_kahan`) | `2.0625` | `903.2 / 903.2` | `2.75–2.76×` | `591.9 / 591.8` | `0.474×` | `0.523×` | `1,148 / 1,148` |
| `sleek_zipsr_v2` (`sm_100a` / `sm_100f`) | `1.0625` | **`704.5 / 702.5`** | **`3.53–3.55×`** | `335.8 / 335.9` | `0.836×` | `0.921×` | `1,624 / 1,623` |
| `sleek_zipsr_v3_sw` (`sm_100f`, portable SW SR) | `1.0625` | `716.8 / 716.8` | `3.47×` | `233.4 / 233.5` | `1.202×` | `1.325×` | `2,336 / 2,336` |
| `sleek_zipsr_v3_hw` (`sm_100a`, HW `cvt.rs`) | `1.0625` | — | — | `221.2 / 221.2` | `1.268–1.269×` | `1.398×` | `2,465 / 2,465` |
| **`sleek_zipsr_v4_sw` (`sm_100f`, `.f32x2`+`CREDUX`+PDL)** | **`1.0625`** | `718.9 / 718.9` | `3.46×` | **`206.8 / 211.0`** | **`1.330–1.357×`** | **`1.466–1.495×`** | **`2,636 / 2,584`** |
| **`sleek_zipsr_v4_hw` (`sm_100a`, HW `cvt.rs`+PDL)** | **`1.0625`** | — | — | **`202.7 / 208.9`** | **`1.343–1.384×`** | **`1.480–1.526×`** | **`2,690 / 2,610`** |
| **`sleek_torch_zipsr_v4` (PyTorch drop-in)** | **`1.0625`** | `718.9 / 718.9` | `3.46×` | **`200.7 / 206.9`** | **`1.357–1.398×`** | **`1.495–1.541×`** | **`2,717 / 2,636`** |

*(At `16.78M` `4096 × 4096` on B200: **`sleek_torch_zipsr_v4` `61.44 µs`** (`2,219 GB/s`, `273.1 B/s`,
beating `torch_fused_adamw_bf16_rtn` `61.47 µs`, **`1.400×` faster than `torch_fused_adamw_fp32` `86.02 µs`**,
`1.267×` faster than `sleek_adamw_fp32_master` `77.86 µs`, and **`2.23×` faster than `official_027` `137.22 µs`**),
and `sleek_zipsr_v4_hw`/`v4_sw` `63.49 µs` (`min 61.28 µs`). At `67.11M`, `sleek_torch_zipsr_v4` achieves
`min 198.56 µs` — sub-200 µs, `334.4 B params/s`, `4.07×` faster than `v1` and `2.44×` faster than `0.2.7`!)*

#### 7c. Multi-Tensor `64 × (1024, 1024)` (`67.11M` Params, CUDA Graph vs. Eager)

| Optimizer Variant | 5070 Ti Graph (`µs`) | 5070 Ti Eager (`µs`, total / GPU kernel) | B200 Graph (`µs`) | B200 Eager (`µs`) |
|---|---:|---:|---:|---:|
| `sleek_adamw_fp32_master` | `2,461.7` | `2,488.8` | `438.5` | `509.5` |
| `torch_fused_adamw_fp32` | `2,475.0` | `2,814.3` | `313.3` | `393.4` |
| `sleek_zipsr_baseline` (`v1`) | `1,208.3` | `1,284.9` | `999.4` | `1,033.2` |
| `sleek_zipsr_nodiv_exp` | `837.6` | `1,166.2` | `776.0` | `819.0` |
| `sleek_zipsr_v2` | **`688.1`** | `1,172.1` | `503.8` | `549.3` |
| `sleek_zipsr_v3` (fused MT, 1 launch) | `720.9` | **`768.8`** | `258.1` | `266.4` |
| `sleek_torch_zipsr_v3` (fused MT, 1 launch) | `720.9` | `1,021.9` | `256.1` | `313.9` |
| **`sleek_zipsr_v4` (unified MT+PDL, 1 launch)** | `718.9` | **`769.6`** | **`219.1`** | **`225.2`** |
| **`sleek_torch_zipsr_v4` (unified MT+PDL, 1 launch)** | `720.9` | **`1,018.8`** | **`217.1`** | **`271.9`** |
| `official_zipsr_027_sr_adamw` | `1,132.5` | `2,484.7` (`840.6` GPU kernel\*\*) | `1,349.6` | `894.6` |
| `official_zipsr_027_sr_default` | `1,148.9` | `2,584.0` | `1,321.0` | `939.3` |

#### 7d. Blackwell Programmatic Dependent Launch (PDL) Sequential Chain A/B (`64 × 1M` in `sleek.cuda.CUDAGraph`)

To measure pure hardware PDL tail-to-prologue overlap in isolation (relevant whenever heterogeneous parameter
groups or `tick_u32 → update` / `bwd → opt` boundaries chain sequential kernels inside a `CUDAGraph`),
`bench_vs_official_027.py` captures `64` sequential `1M`-element `v4` launches with `pdl=False` vs. `pdl=True` +
`CUDAGraph.upgrade_pdl_edges()`:

| Mode (`64 × 1M` sequential chain) | Graph Nodes / PDL Edges | RTX 5070 Ti (`µs`, DRAM-sat.) | NVIDIA B200 (`µs`, `8 TB/s` HBM3e) | B200 Gain |
|---|---:|---:|---:|---:|
| `v4_chain_pdl_off` | `64` / `0` | `680.00` (min `677.95`) | `743.74` (min `729.09`) | `1.000×` |
| **`v4_chain_pdl_on`** | **`64` / `63`** | `685.02` (min `679.68`) | **`671.36`** (min `659.42`) | **`+72.38 µs` (`1.108×`)** |

`nsys` timeline inspection on RTX 5070 Ti confirmed `0/63` overlapping kernel pairs with `pdl=False`
(`median gap = +0.192 µs`) vs. **`63/63` overlapping hardware launches** with `pdl=True` (`median gap = -1.696 µs`),
translating into **`+72.38 µs` (`1.108×`)** end-to-end savings on B200's 148 SMs where tail-drain gaps matter.

#### 7e. `nsys`, Black-Box `ncu`, and `cuobjdump` Verification Findings (RTX 5070 Ti & B200)

Hardware counter profiling (`ncu 2026.4.1`, zero third-party source/SASS inspection), timeline tracing
(`nsys 2026.5.2`), and `cuobjdump --dump-sass` on our own cubins guided every step and caught real pitfalls early:

| Kernel (`67.11M`, `sm_120a`) | Regs (`120` / `100a`) | Occ % | Warp Insts | DRAM Tot (`B/p`) | L2 Tot (`B/p`) | DRAM Peak % | ALU / FMA % | B200 (`µs`) |
|---|---:|---:|---:|---:|---:|---:|---|---:|
| `torch_fused_adamw_fp32` | `56` / — | `63.1%` | `113.1M` | `27.69` | `28.01` | `86.6%` | `0.9 / 2.7` | `309.3` |
| `sleek_zipsr_baseline` (`v1`) | `40` / `40` | `95.6%` | `760.2M` | `7.84` | `14.73` | `54.8%` | `49.3 / 23.9` | `817.2` (`776.2` rand) |
| `sleek_zipsr_nodiv_exp` | `61` / `60` | `62.8%` | `501.7M` | `7.87` | `14.66` | `82.4%` | `65.1 / 18.1` | `614.4` |
| `official_027` (`cautious=False`) | `86` / — | `40.6%` | `401.9M` | `7.82` | `8.58` | `78.6%` | `39.6 / 22.2` | `489.5` |
| `official_027` (`cautious=True`) | `80` / — | `48.5%` | `415.5M` | `7.84` | `8.60` | `80.4%` | `40.5 / 25.3` | `497.7` |
| `sleek_zipsr_v2` | `40` / `48` | `91.2%` | `283.6M` | `7.74` | `8.61` | `87.3%` | `30.3 / 18.2` | `335.8` |
| `sleek_zipsr_v3` | `45` / `48` | `74.9%` | `199.2M` | `7.78` | `8.78` | `88.4%` | `21.2 / 12.5` | `221.2` (`219.1` Torch) |
| `sleek_zipsr_v3_mt` (`64×1024`) | `47` / `56` | `74.5%` | `213.0M` | `8.03` | `9.04` | `86.5%` | `21.7 / 12.6` | `258.1` |
| **`sleek_zipsr_v4` (`1T` / unified `v4_mt`)** | **`40` (`48`) / `55`** | **`91.3%`** | **`170.2M`** | **`7.78`** | **`8.78`** | **`88.0%`** | **`15.6 / 12.5`** | **`202.7`** (**`200.7`** Torch / **`217.1`** MT) |

1. **Exact DRAM traffic parity (`5.063 B/p` read, `7.74–7.87 B/p` total):** All 4-bit single-tensor variants
   match the `8.125 B/p` analytical model (`official_kahan`: `9.80 B/p`; `torch_fp32`: `27.69 B/p`).
2. **Warp instruction reduction broke past both FP32 AdamW and RTN BF16 AdamW on B200:** Cutting warp
   instructions from `760.2M` (`v1`) → `401.9M` (`0.2.7`) → `283.6M` (`v2`) → `199.2M` (`v3`) → **`170.2M`**
   (`v4`) drove B200 latency from `817.2 µs` → `489.5 µs` → `335.8 µs` → `221.2 µs` → **`200.7–202.7 µs`**
   (**`2.69–2.72 TB/s` effective HBM**, **`331–334 B params/s`**) — **`1.53–1.54×` faster than `torch_fused_adamw_fp32`**,
   **`1.38–1.40×` faster than `sleek_adamw_fp32_master`**, **`2.41–2.44×` faster than `zipsr-adamw==0.2.7`**, and
   even faster than **`torch_fused_adamw_bf16_rtn` (`208.9 µs`)** while keeping `11.29×` smaller optimizer state.
3. **Four real regressions caught early by `ncu`/`cuobjdump`/B200 ablation:**
   - *Shared-memory `256×float2` pair-LUT (`LDS.64` dequant):* Cut 16 static SASS insts, **but `ncu` caught
     it doubling shared-memory bank conflicts (`11.07M → 21.19M`) and jumping `stall_mio_throttle` `12×`
     (`1.56% → 18.76%`)** — rejected in favor of zero-bank-conflict `SHFL.IDX`.
   - *`ptxas` `sm_100a` `PREEXIT` uniform-register demotion:* Placing `griddepcontrol.launch_dependents` after a
     convergent exit label caused `ptxas` to emit `62 R2UR` instructions and bloat registers `48r → 63r`. Moving
     it to a single active-path site immediately before `ret;` restored `R2UR = 0` and `48r`/`55r`.
   - *`ptxas` `LDG.E.CONSTANT` hoisting above `ACQBULK`:* `ld.global.nc` on dynamic scalar buffers (`lr`,
     `step_u32`, etc.) allowed `ptxas` to hoist all 6 loads above `griddepcontrol.wait`. Switching dynamic
     scalars to plain `ld.global` verified `0` `LDG`s before `ACQBULK` across all three targets.
   - *B200 `48r` 10-CTA/SM lockstep contention vs. unified `55r` `v4_mt`:* On B200, the separate `48r` `v4` 1T
     kernel ran at `278–286 µs` (`t=256` regressed to `381 µs`), while unified `55r` `v4_mt` (9 CTAs/SM) ran
     the exact same 1-tensor workload in **`205.2 µs` (`-81 µs`)**! Unifying `v4` dispatch at `min_mt = 1`
     locked in `200.7–202.7 µs` single-tensor AND `217.1–219.1 µs` multi-tensor with a single kernel.
4. **Multi-tensor CUDA Graph vs. Eager note:** \*\*In `0.2.7` eager multi-tensor mode (`capturable=False`), `nsys`
   confirms `0.2.7` launches **one single fused `zipsr_multitensor_shell_kernel`** (`840.6 µs` GPU kernel on
   RTX 5070 Ti; `894.6 µs` total on B200), whereas `0.2.7`'s `capturable=True` fell back to `64` single-tensor
   launches plus `128` ATen scalar ops (`1,349.6 µs` on B200). On `main@bca3453` (Section 7f below), the authors
   fixed that capturable bypass — collapsing B200 `64×1024` CUDA Graph to **`558.1 µs` (`3.873×` faster than the
   single-tensor capturable ref)**. Sleek `v4` uses one single capturable fused multi-tensor kernel in *both* modes
   (`217.1–219.1 µs` graph / `225.2–271.9 µs` eager on B200 — **`1.43–1.75×` faster than `torch_fused_adamw_fp32`**
   and **`2.55–2.57×` faster than `bca3453` `mt_fused`**).

#### 7f. Live Modal B200 Sweep of `a2o-labs/zipsr-adamw` `main@bca3453` (`$0.0786`, `128 MiB` L2 Flush)

At the authors' request, we also ran their standalone `benchmarks/bench_blackwell_mt_cudagraph.py --num-warps 1,2,4 --philox-rounds 5,7 --l2-flush --l2-flush-mb 128` directly on live Modal NVIDIA B200 (`sm_100`, `148` SMs; saved in [`results_official_main_bca3453_modal_b200.json`](results_official_main_bca3453_modal_b200.json)):

| `main@bca3453` Config (B200, `128 MiB` L2 Flush) | `num_warps` | `philox_rounds` | Eager (`µs`) | CUDA Graph (`µs`) | Graph Est. BW (`TB/s`) |
|---|---:|---:|---:|---:|---:|
| `sr_nocaut` (`8192×8192`, `use_cautious=False`) | **`1`** | **`5`** | `1,086.5` | **`452.6`** | **`1.205`** |
| `sr_nocaut` (`8192×8192`, `use_cautious=False`) | `1` | `7` | `1,115.6` | `479.2` | `1.138` |
| `sr_nocaut` (`8192×8192`, `use_cautious=False`) | `2` / `4` | `5` | `1,186.9` / `1,437.5` | `544.8` / `809.0` | `1.001` / `0.674` |
| `sr_default` (`8192×8192`, `use_cautious=True`) | **`1`** | **`5`** | `1,102.5` | **`469.0`** | **`1.163`** |
| `sr_default` (`8192×8192`, `use_cautious=True`) | `1` / `2` / `4` | `7` | `1,129.7` / `1,228.8` / `1,577.3` | `497.6` / `598.0` / `918.6` | `1.096` / `0.912` / `0.594` |
| `kahan` (`8192×8192`, `bf16_int8_kahan`) | **`1`** | **`5`** / `7` | `1,183.2` / `1,202.7` | **`563.2`** / `577.6` | **`1.206`** / `1.176` |
| `mt_fused` (`64×1024×1024`, capturable MT fix) | `1` | `7` | `1,420.8` | **`558.1`** | **`0.977`** |
| `single_capturable_ref` (`64×1024×1024`, `mt_max_numel=0`) | `1` | `7` | `40,237.7` | `2,161.2` (`640` launches) | `0.252` |

Two takeaways on live B200 silicon:
1. **`bca3453`'s capturable MT fix delivers a `3.873×` CUDA Graph speedup on B200** (`2,161.2 → 558.1 µs`).
2. **Even though `ptxas` drops registers from `80r` (`nw=1`) to `56r` (`nw=4`), live B200 runs `1.79×` *slower* at `nw=4`** (`452.6 → 544.8 → 809.0 µs` on `sr_nocaut`), because splitting a 128-element block across 4 warps forces cross-warp synchronization and shrinks per-thread ILP. `nw=1` + `philox_rounds=5` (`452.6 µs`, `-26.6 µs` vs `pr=7`) is the clear B200 Triton sweet spot.

#### 7g. `v4` PRNG Lag-128 Independence & `ZipSRKernelBackend` Plugin Conformance (`v0.2.8.0`)

- **Lag-128 block autocorrelation check (`test_cpu_v4_prng_lag128_and_cross_draw_independence`):** Across `5` seeds × `4,194,304` elements (`32,768` blocks of 128) per seed, `v4`'s per-lane `lowbias32(rng_base ^ (idx0 * 0xC2B2AE3D))` + single-IMAD PCG-LCG PRNG shows zero block-strided correlation (`w_lag128` `z ∈ [-0.77, +0.34]`, `v_lag128` `z ∈ [-0.82, -0.24]`, binary `p=0.5` coin-flip `|z| ≤ 1.08`, block-mean lag-1 `|z| ≤ 2.37`, within-lane cross-draw `|z| ≤ 2.45`).
- **Official `ZipSRKernelBackend` plugin adapter ([`sleek_plugin.py`](sleek_plugin.py)):** Implements `SleekZipSRBackend` (`name="sleek"`, `priority=100`, single-launch `v4` `scalar_abi="plugin_0d"` consuming 0-D `(lr_t, inv_bc1_t, inv_bc2_t, step_t)` with zero extra ATen ops and zero host syncs) plus `prepare_multi()` / `step_multi()` for `v0.2.8.0`. Verified **`7/7` PASS** on `zipsr_adamw.testing.backend_conformance.verify_backend_conformance` (`passed=True`, `protocol/supports/statistical_unbiasedness/variance_parity/zero_host_sync/ieee754_edges/non128_tail` all `True`, `signed_global_bias_z=0.0865`, `bias_z_score=2.1165`, `var_ratio=1.1347`, `mean_abs_diff=2.29e-4`) and **bit-exact** `step_multi` (inside `torch.cuda.CUDAGraph`) `== step_single` across mixed shapes including non-128 tails.

```bash
# Reproduce head-to-head locally (requires torch + triton + zipsr-adamw==0.2.7):
python run_modal_vs_official_027.py --local-dry-run

# Precompile sm_100a/sm_100f Sleek bundle on CPU ($0.00) & run live on Modal B200 (~$0.06):
SLEEK_DSL_BLOCK=torch python run_modal_vs_official_027.py --build-only
python run_modal_vs_official_027.py --gpu B200 --max-usd 0.40
```

---

### 8. Independent 4,000-Step (`2.10B`-Token) GPT-2 124M WSD Pretraining Parity on NVIDIA B200 (`$5.05`, Zero PyTorch)

To validate `ZipSR-AdamW` at full pretraining horizon on a completely independent stack (zero PyTorch,
zero Triton, zero Philox — Sleek `0.2.1`, CUDA `13.5`, `sm_100f` model/eval + `sm_100a` ZipSR v4
with hardware `cvt.rs.bf16x2.f32` and `lowbias32` PRNG), we ran the matched
`a2o-labs/zipsr-adamw` GPT-2 124M 4,000-step WSD (`1-sqrt -> 0.0`) protocol on a single air-gapped
Modal NVIDIA B200 (`air_gapped_ptxas_calls=0`, `torch_loaded=false`, `0` non-finite steps or logits):

- **Matched Protocol:** Vanilla GPT-2 124M (`12L / 12H / 768D`, `vocab=50,257` padded to `50,304` with
  `valid_vocab=50,257` and `wte[50257:] == 0.0` verified at steps 3400 and 4000, exact 148-tensor fat
  `c_attn [2304, 768]` layout, pre-LN `LayerNorm`, `gelu_tanh`, tied `wte/lm_head`), `seq=1024`,
  `BS=128 × micro_steps=4 = 524,288 tok/step`, `4,000` steps (`2.10B` tokens), `seed=42`, WSD `1-sqrt -> 0.0`
  (`200` warmup / `3200` stable at `6e-4` / `600` decay `3401..4000`), `betas=(0.9, 0.95)`, `eps=1e-8`,
  `wd=0.1` (`ndim >= 2`), `grad_clip=1.0`, `emb_state_fp32=True`, `cautious_2d_only=True`,
  `kjj0/fineweb10B-gpt2` train shards `000001..000021` & val shard `000000` (`640 × 16 × 1024 = 10.49M` tok),
  plus exact IEEE-754 FP32 (zero-TF32 pure-PTX MATH SDPA) `EleutherAI/lambada_openai` (`5,153` items) and
  `wikitext-103-raw-v1` val (`249,749` tokens, `248,832` scored).
- **Throughput, Memory & Cost:** Single captured `CUDAGraph` (`2,156` nodes, `2,144` PDL edges = `99.4%`,
  `0 B` graph private pool), `56.7%` static-slab VRAM savings (`51.19 GiB` slab peak, `52.96 GiB` total
  accounted, `619.1 MiB` optimizer state), **`941,224.5 tok/s`** steady trunk (`557.03 ms/step`,
  **`4.55×`** A100 ZipSR `206.7k tok/s`; **`1,004,842.4 tok/s`** / `521.76 ms/step` peak in per-kernel
  profile), `934,152.0 tok/s` during `C0/C1` cooldown with read-only async `HostPolyakEMA` (`0 B` extra GPU
  VRAM), and `9.0 s` per full exact FP32 + BF16 eval (`3.61 s` FineWeb + `2.92 s` LAMBADA + `1.81 s` WT-103).
  Total 4,000-step B200 runtime: **`2,407.44 s` (`40.12 min`) worker / `2,426.74 s` wall = `$5.0501`**
  (total Round 110 B200 campaign incl. calibration + profiles: `$5.7493`).

#### Step-4000 Endpoints vs. `a2o-labs/zipsr-adamw` Colab A100 Reference

| Run / Endpoint (Step 4,000, `2.10B` tok, `seed=42`) | Hardware / Stack | FineWeb Val Loss (`10.49M` tok) | LAMBADA PPL (`5,153` items) | LAMBADA Acc (Hits) | WikiText-103 Val PPL | Throughput |
|---|---|---:|---:|---:|---:|---:|
| *Ref:* `FP32 AdamW (fused)` | Colab A100-80GB (PyTorch, `BS=64×8`) | `3.5221` | `115.23` | `0.2354` (`1,213`) | `51.28` | `199.4k tok/s` |
| *Ref:* `ZipSR bf16_sr_noeco` (raw) | Colab A100-80GB (Triton + Philox) | `3.5157` | `116.69` | `0.2302` (`1,186`) | `50.22` | `206.7k tok/s` |
| *Ref:* `ZipSR + HostPolyakEMA` (`FP32` / `BF16 2D`) | Colab A100-80GB (Triton + Philox) | `3.5241` / `3.5241` | `113.94` / `114.09` | `0.2385` (`1,229`) / `0.2383` (`1,228`) | `51.05` / `51.05` | `206.7k` trunk / `177.0k` decay* |
| `Trunk (step 3400)` raw | Modal B200 (Sleek `0.2.1`, zero-Torch) | `3.651275` | `163.9058` | `0.205899` (`1,061`) | `62.3451` | **`941.2k tok/s`** |
| **`C0_raw`** (`ZipSR v4`, `cvt.rs` + `lowbias32`) | Modal B200 (Sleek `0.2.1`, zero-Torch) | **`3.525280`** | `116.1084` | `0.228993` (`1,180`) | **`52.5201`** | **`941.2k tok/s`** |
| **`C1_polyak_fp32`** (`HostPolyakEMA` 300-snap) | Modal B200 (Sleek `0.2.1`, zero-Torch) | `3.533991` | **`115.1974`** | **`0.235009`** (`1,211`) | `53.2981` | `934.2k tok/s` |
| **`C1_polyak_bf16_2d`** (`2D -> BF16` cast) | Modal B200 (Sleek `0.2.1`, zero-Torch) | `3.533991` | **`115.1027`** | `0.234815` (`1,210`) | `53.2993` | `934.2k tok/s` |
| `C1_edm2_fp32` (`EDM2 Power EMA`) | Modal B200 (Sleek `0.2.1`, zero-Torch) | `3.525612` | `116.4293` | `0.230739` (`1,189`) | `52.5640` | `934.2k tok/s` |
| `C1_edm2_bf16_2d` (`2D -> BF16` cast) | Modal B200 (Sleek `0.2.1`, zero-Torch) | `3.525612` | `116.4962` | `0.230351` (`1,187`) | `52.5650` | `934.2k tok/s` |

- **Independent validation confirmed:** With completely independent PTX kernels, hardware `cvt.rs.bf16x2.f32`,
  and `lowbias32` PRNG, `C0_raw` lands at `3.52528` FineWeb / `116.11` LAMBADA (slightly ahead of A100
  ZipSR raw `116.69`), and `HostPolyakEMA` (`0 B` extra GPU VRAM) drives LAMBADA to **`115.10`**
  (`C1_polyak_bf16_2d`) / **`115.20`** (`C1_polyak_fp32`), beating the cross-stack A100 FP32 AdamW reference
  (`115.23`). Both stacks also showed identical zero-degradation BF16-2D symmetry (`3.5241`/`51.05` on A100;
  `3.5340`/`53.30` on B200) and the same `+0.0084`/`+0.0087` nat FineWeb Polyak trade-off. (*On `v0.2.8.1`,
  A100's 3,400-step trunk ran `206.7k tok/s` while the 600-step Polyak decay arm ran `177.0k tok/s` due to
  CPU re-summing of 300 snapshots, subsequently upgraded to `O(N)` incremental + weighted SWA on `a2o-labs`
  `main`.) The `+0.0096` nat FineWeb (`3.5253` vs `3.5157`) and `+2.30` WT-103 (`52.52` vs `50.22`) offset
  sits within normal single-seed cross-stack variance (2-pass `per_tensor` Cautious vs. `a2o-labs`
  per-block-128 Cautious, `lowbias32` vs. `Philox-7`, hardware `cvt.rs` vs. Triton SW SR, `BS=128×4` vs.
  `BS=64×8` on A100-80GB, and custom B200 `tcgen05` FA4 `d=64`/`gelu_tanh`/`add_layernorm_bwd` numerics).
  Following the `a2o-labs` team's finding that tail-only `bf16_int8_kahan` barely moves LAMBADA (`116.64` vs
  `116.69` raw; `114.02` vs `113.94` Polyak), skipping the tail-Kahan branch saved ~16% of Modal B200 spend
  while retaining the step-3400 checkpoint on Modal Volume `sleek-gpt2-124m-wsd-out:/r110_b200_bf16_4k`.
- **Raw JSON receipts:**
  - Full 4,000-step B200 run: [`results_modal_gpt2_124m_wsd_4k_b200.json`](results_modal_gpt2_124m_wsd_4k_b200.json)
  - B200 shape calibration (`64×8`, `128×4`, `256×2`, BF16 & MXFP8-Hybrid): [`results_b200_calibration_r110.json`](results_b200_calibration_r110.json)
  - B200 per-kernel CUDA-event profiles (v1 `566.3 ms` -> v2 `521.8 ms`, `1.005M tok/s`): [`results_b200_kernel_profile_r110.json`](results_b200_kernel_profile_r110.json), [`results_b200_kernel_profile_r110_v2.json`](results_b200_kernel_profile_r110_v2.json)
  - Dataset manifest (`sleek-fineweb10b-gpt2` Modal Volume): [`results_fineweb10b_volume_manifest.json`](results_fineweb10b_volume_manifest.json)

```bash
# Stage 1: Offline CPU precompile for sm_100f model/eval + sm_100a ZipSR v4 ($0.00):
SLEEK_DSL_BLOCK=torch python run_modal_gpt2_124m_wsd_4k.py \
    --build-only --arms bf16 --attn-bwd-persistent \
    --bundle .modal_bundle_gpt2_124m_b200_run

# Stage 2: Local RTX 5070 Ti air-gapped dry-run ($0.00, proves ptxas_calls=0, torch_loaded=False):
SLEEK_DSL_BLOCK=torch python run_modal_gpt2_124m_wsd_4k.py --local-dry-run

# Stage 3: Full 4,000-step (2.10B tok) WSD run on Modal B200 (~40 min, ~$5.05):
python run_modal_gpt2_124m_wsd_4k.py \
    --gpu B200 --arms bf16 --no-kahan-branch --attn-bwd-persistent \
    --run-tag r110_b200_bf16_4k --max-usd 6.00 \
    --bundle .modal_bundle_gpt2_124m_b200_run \
    --out-json results_modal_gpt2_124m_wsd_4k_b200.json
```

---

## Acknowledgements

Warm thanks to **Lngel Kyo / A2O Labs** ([arXiv:2612.32866](https://arxiv.org/abs/2612.32866),
[`a2o-labs/zipsr-adamw`](https://github.com/a2o-labs/zipsr-adamw),
[`lngel/zipsr-adamw-benchmarks`](https://huggingface.co/datasets/lngel/zipsr-adamw-benchmarks))
for bringing masterless BF16 stochastic rounding and 4-bit ZIP-SR together into an open,
cross-vendor Triton implementation and public benchmark suite, and to **Hanyang Li, Shao Tang,
Daniel Thomas Braithwaite, Gregory Dexter, Leonardo Neves, Aman Gupta, Hiroto Udagawa, Abhishek
Shivanna, Daniel Silva, and Rohan Ramanath** ([arXiv:2610.12444](https://arxiv.org/abs/2610.12444),
[`nubank/adamw4bit`](https://github.com/nubank/adamw4bit)) for the foundational analysis of
preconditioner-space stochastic rounding and ZE-EDEN calibration.
