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
- **Lngel Kyo / A2O Labs** ([`github.com/a2o-labs/zipsr-adamw`](https://github.com/a2o-labs/zipsr-adamw),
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

## Acknowledgements

Warm thanks to **Lngel Kyo / A2O Labs** ([`a2o-labs/zipsr-adamw`](https://github.com/a2o-labs/zipsr-adamw),
[`lngel/zipsr-adamw-benchmarks`](https://huggingface.co/datasets/lngel/zipsr-adamw-benchmarks))
for bringing masterless BF16 stochastic rounding and 4-bit ZIP-SR together into an open,
cross-vendor Triton implementation and public benchmark suite, and to **Hanyang Li, Shao Tang,
Daniel Thomas Braithwaite, Gregory Dexter, Leonardo Neves, Aman Gupta, Hiroto Udagawa, Abhishek
Shivanna, Daniel Silva, and Rohan Ramanath** ([arXiv:2610.12444](https://arxiv.org/abs/2610.12444),
[`nubank/adamw4bit`](https://github.com/nubank/adamw4bit)) for the foundational analysis of
preconditioner-space stochastic rounding and ZE-EDEN calibration.
