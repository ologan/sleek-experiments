# Flagship Looped / Recurrent-Depth Transformer Showcase (Zero PyTorch)

A standalone, 100% PyTorch-free (`SLEEK_DSL_BLOCK=torch` clean, strictly public `sleek.*` APIs) Blackwell showcase for **Looped / Recurrent-Depth & Latent-Reasoning Transformers** — unifying **Huginn-style `(2, 4, 2)` Prelude / Recurrent Core / Coda**, native **`ByteDance/Ouro-1.4B` & `Ouro-2.6B` (`head_dim=128`)** weight compatibility, **Mixture-of-Recursions (MoR)** ragged per-token early exit, **Looped-MLA (`K × 21.33×` KV collapse)**, **single-launch CUDA 13.5 `WHILE` conditional graphs**, **64-step Cross-Blackwell Lyapunov parity**, **Blackwell L2 weight pinning**, and **static-slab Truncated BPTT**.

## Why Looped Transformers Fit Sleek's Blackwell Stack

Modern latent-reasoning models — **Huginn-3.5B** (Geiping et al., arXiv:2502.05171), **Ouro / LoopLM** (ByteDance Seed, arXiv:2510.25741), **Mixture-of-Recursions** (Bae et al., NeurIPS 2025, arXiv:2507.10524), **MELT** (arXiv:2605.07721), and **Fixed-Point Reasoners** (arXiv:2606.18206) — iterate a compact weight-tied core $K \in [4, 64]$ times per token. That breaks standard PyTorch/vLLM assumptions (per-loop host syncs, `torch.nonzero` compaction stalls, $O(K)$ KV VRAM bloat, fragmented L2 residency, and Lyapunov amplification of 1-ULP nondeterminism), while mapping directly onto Sleek's Blackwell runtime:

- **Single-Launch CUDA 13.5 `WHILE` Graphs (`while_runner.py`):** Eliminates per-iteration GPU $\to$ CPU halting checks (`||h_t - h_{t-1}||_2^2 / (||h_t||_2^2 + \varepsilon) < \text{tol}^2$ or Ouro cumulative exit gate) with `unroll_k=2` zero-copy ping-pong (`h0 -> h1 -> IF cont: h1 -> h0`) to halve ~50 µs conditional dispatch overhead and maintain strictly zero `CU_GRAPH_NODE_TYPE_MEMCPY` nodes. Prefers `sleek.graph.conditional.PredicateWhileRunner` when present and ships a pure-PTX 8.8 standalone controller.
- **3 KV Modes in One Unified Codebase (`core_block.py`):**
  1. `per_step`: $K \times L_{\text{core}}$ dedicated `PagedKVCache` pools ($K\times$ VRAM baseline).
  2. `shared_terminal`: Huginn §6.2 terminal-overwrite shared KV ($1\times$ VRAM; every recurrent step overwrites the token's slot in place).
  3. **`looped_mla`**: combines `sleek.mla.MLACache` + `sleek.mla.mla_paged_decode` with terminal-overwrite latent slot sharing — compounding `21.33×` MLA compression (`H=32, D_latent=512, D_rope=64` vs `D_qk=192` MHA) with $K\times$ depth reuse for **`K × 21.33×`** (`682.67×` at $K=32$) total KV-cache collapse!
- **Native `ByteDance/Ouro-1.4B` & `Ouro-2.6B` Compatibility (`ouro_loader.py`):** Ouro uses `head_dim=128`, `hidden_size=2048`, `intermediate_size=5632`, `num_attention_heads=16`, `total_ut_steps=4`, fitting Sleek's native `head_dim=128` `PagedKVCache` and deterministic `splitk_bf16_gemm` with zero padding. Zero-PyTorch `sleek.io` safetensors loader + offline synthetic checkpoint generator for CI.
- **Mixture-of-Recursions (MoR) Ragged Compaction (`mor_compaction.py`):** Composes CUDAGraph-safe `sleek.algorithms.select_flagged` (`Bounded(indices, count)`) with pure-PTX `gather_rows_bounded` / `scatter_rows_bounded` (2-instruction early exit for inactive CTAs, zero atomics, zero host syncs) with an exact float64 oracle proving bit-exact equivalence to dense masked execution.
- **64-Step Cross-Blackwell Lyapunov Parity (`verify_lyapunov.py`):** Deterministic `splitk_bf16_gemm(..., split_k=1, mode="deterministic")` + deterministic 8-warp reductions deliver 0-bit batch invariance (`B=1 == B=16`) and 3-way `RTX 5070 Ti == B200 == B300` SHA-256 parity across 64 recurrent iterations.
- **Blackwell L2 Persistence Cliff (`bench_l2_persist.py`):** Packs all Recurrent Core weights into one contiguous `sleek.arena.Arena` span pinned via `sleek.cuda.l2_persist_window` across RTX 5070 Ti (`64 MiB` L2), B200 (`126 MiB` L2), and B300 (`192 MiB` L2).
- **Static-Slab Truncated BPTT (`train_tbptt.py`):** Runs $r$ forward loops, detaches via `stop_gradient`, and backpropagates strictly through the last $k$ steps with `ag.checkpoint`, verified via `step.slab_plan.verify_no_overlap()`, `ag.Trainer.plan_memory(...)`, and `float64` central finite-difference `gradcheck`.

## Repository Layout

| File | Responsibility |
|---|---|
| [`ptx_helpers.py`](ptx_helpers.py) | 13 pure-PTX 8.8 `0 B`-spill kernels (`convergence_halt`, `ouro_exit_gate`, `huginn_input_inject`, `gather_rows_bounded`, `scatter_rows_bounded`, `while_flag_step`, `rms_norm`, `swiglu`, `residual_add`, `compute_paged_slots`, `mor_update_flags`, `mla_append_kv`) + float64 oracles |
| [`core_block.py`](core_block.py) | Unified `LoopedModelConfig`, `LoopedTransformerBlock`, `LoopedKVState`, `LoopedModel` (contiguous Arena core, 3 KV modes) + full float64 reference oracles |
| [`while_runner.py`](while_runner.py) | Single-launch CUDA 13.5 `WHILE` runner (`unroll_k=1` & `unroll_k=2` zero-copy ping-pong, zero `MEMCPY` nodes) + CPU simulator |
| [`mor_compaction.py`](mor_compaction.py) | Mixture-of-Recursions `select_flagged` + bounded gather/scatter runner + bit-exact compacted vs dense masked oracles |
| [`ouro_loader.py`](ouro_loader.py) | Zero-PyTorch `sleek.io` safetensors loader, `OuroConfig` (`Ouro-1.4B` / `Ouro-2.6B`), HF weight mapper, synthetic offline generator |
| [`train_tbptt.py`](train_tbptt.py) | Truncated BPTT (`r` steps, last-`k` grad) with `stop_gradient`, `ag.Trainer.plan_memory`, and `float64` finite-difference `gradcheck` |
| [`bench_l2_persist.py`](bench_l2_persist.py) | Blackwell L2 persistence sweep (`16..128 MiB` contiguous Arena footprints) + CPU `--dry-run` planner |
| [`verify_lyapunov.py`](verify_lyapunov.py) | 64-step Lyapunov sensitivity study (`--cpu-demo`) & live `B=1` vs `B=16` / cross-Blackwell SHA-256 verifier |
| [`run_modal.py`](run_modal.py) | Single-container air-gapped portable `sm_100f` Modal B200/B300 runner (`--build-only`, `--local-dry-run`, `--run --max-usd`) |
| [`compare_pytorch.py`](compare_pytorch.py) | Optional side-by-side PyTorch eager comparison (only file with guarded optional `import torch`) |
| [`tests/test_looped_transformer_cpu.py`](tests/test_looped_transformer_cpu.py) | Comprehensive `$0.00` CPU preflight suite (`0 B` spills across `sm_120a`/`sm_100f`/`sm_103f`, `fence_lint`, all oracles, Ouro safetensors, MoR, TBPTT gradcheck) |

## Quickstart

```bash
# 1. Pure-CPU preflight ($0.00, zero PyTorch, zero GPU required):
SLEEK_DSL_BLOCK=torch /data/agent/sleek/venvs/sleek-dev/bin/python -m pytest -q tests/test_looped_transformer_cpu.py

# 2. Pure-CPU L2 Arena plan & 64-step Lyapunov amplification demo ($0.00):
SLEEK_DSL_BLOCK=torch python bench_l2_persist.py --dry-run --device-key b200
SLEEK_DSL_BLOCK=torch python verify_lyapunov.py --cpu-demo --steps 64

# 3. Air-gapped portable sm_100f cubin bundle build on CPU ($0.00):
SLEEK_DSL_BLOCK=torch python run_modal.py --build-only

# 4. Local RTX 5070 Ti offline smoke & paid Modal B200/B300 verification (when authorized):
# SLEEK_DSL_BLOCK=torch python run_modal.py --local-dry-run
# python run_modal.py --run --gpus B200 B300 --max-usd 1.50
```

---

## Verified CPU Static Preflight (`0 B` Spills & `fence_lint` Clean)

Measured directly via `sleek.ptx.compile_ptx_to_cubin(..., allow_spill=False, lint=True)` and `sleek_ptx.lint_text` across all three Blackwell targets (`0 B` stack, `0` spill loads/stores, `0` fence-lint diagnostics). Core async Blackwell `splitk_bf16_gemm_ptx` passes `sleek_ptx.verdict == "pass"` across all three targets.

| Kernel | `sm_120a` regs / stack | `sm_100f` regs / stack | `sm_103f` regs / stack | Static SMEM |
|---|---:|---:|---:|---:|
| `convergence_halt` | `26` / `0 B` | `26` / `0 B` | `26` / `0 B` | `64 B` |
| `ouro_exit_gate` | `22` / `0 B` | `20` / `0 B` | `20` / `0 B` | `32 B` |
| `huginn_input_inject` | `24` / `0 B` | `20` / `0 B` | `20` / `0 B` | `32 B` |
| `gather_rows_bounded` | `18` / `0 B` | `18` / `0 B` | `18` / `0 B` | `0 B` |
| `scatter_rows_bounded` | `18` / `0 B` | `18` / `0 B` | `18` / `0 B` | `0 B` |
| `while_flag_step` | `24` / `0 B` | `24` / `0 B` | `24` / `0 B` | `0 B` |
| `rms_norm_bf16` | `20` / `0 B` | `20` / `0 B` | `20` / `0 B` | `32 B` |
| `swiglu_bf16` | `17` / `0 B` | `16` / `0 B` | `16` / `0 B` | `0 B` |
| `residual_add_bf16` | `14` / `0 B` | `14` / `0 B` | `14` / `0 B` | `0 B` |
| `compute_paged_slots` | `14` / `0 B` | `12` / `0 B` | `12` / `0 B` | `0 B` |
| `mor_update_flags` | `18` / `0 B` | `18` / `0 B` | `18` / `0 B` | `32 B` |
| `mla_append_kv` (`dl128_dr32_bs16`) | `20` / `0 B` | `18` / `0 B` | `18` / `0 B` | `0 B` |
| `mla_append_kv` (`dl512_dr64_bs16`) | `26` / `0 B` | `24` / `0 B` | `24` / `0 B` | `0 B` |

### Exact Analytical KV-Cache Collapse (`looped_mla_showcase`: `L_core=4, H=32, B=32, L=2048, K=32`)

| KV Mode | Physical Core Pools | Core KV VRAM | Reduction vs Per-Step MHA (`D=192`) |
|---|---:|---:|---:|
| `per_step` (MHA `D=192` baseline) | `128` (`4 × 32`) | `196,608.0 MiB` (`192 GiB`) | `1.00×` |
| `per_step` (GQA `D=128`) | `128` (`4 × 32`) | `131,072.0 MiB` (`128 GiB`) | `1.50×` |
| `shared_terminal` (Huginn §6.2 GQA `D=128`) | `4` | `4,096.0 MiB` (`4 GiB`) | `48.00×` (`32×` vs per-step GQA) |
| **`looped_mla`** (`D_latent=512, D_rope=64`) | **`4`** | **`288.0 MiB`** | **`682.67×`** (`32 × 21.33×`) |

---

## Live Blackwell GPU Verification & Benchmarks

> **Status:** All three Blackwell GPUs verified live (`SLEEK_DSL_BLOCK=torch`, `SLEEK_PTX_OFFLINE=1`, zero PyTorch): GeForce RTX 5070 Ti (`sm_120a`, [`results_rtx5070ti.json`](results_rtx5070ti.json)), NVIDIA B200 (`sm_100f` portable, `$0.0703`), and NVIDIA B300 SXM6 AC (`sm_100f` portable on `sm_103`, `$0.0362`) via `/home/agent/src/sleek/scripts/modal_r103_hierarchical_looped.py` (`r103_b200_hierarchical_looped.json` & `r103_b300_hierarchical_looped.json`). **3-way `RTX 5070 Ti == B200 == B300` bit-exact SHA-256 parity passed!**

### 1. 64-Step Cross-Blackwell Lyapunov Parity (`B=1` vs `B=16`)

| Card | Target | `shared_terminal` `B=1 == B=16` | `looped_mla` `B=1 == B=16` | 64-Step Combined SHA-256 |
|---|---|---|---|---|
| GeForce RTX 5070 Ti (`16 GiB`, `64 MiB` L2) | `sm_120a` | **0-bit exact** (`08cc108a536e9072...`) | **0-bit exact** (`df6e92e27f321572...`) | `dfa1c3f0f776a088e6f666719745ab981b74a55d99e813c594817db04539881e` |
| NVIDIA B200 (`178.4 GiB`, `126 MiB` L2) | `sm_100f` | **0-bit exact** (`08cc108a536e9072...`) | **0-bit exact** (`df6e92e27f321572...`) | `dfa1c3f0f776a088e6f666719745ab981b74a55d99e813c594817db04539881e` (**3-way bit-exact!**) |
| NVIDIA B300 SXM6 AC (`267.7 GiB`, `192 MiB` L2) | `sm_100f` (`sm_103`) | **0-bit exact** (`08cc108a536e9072...`) | **0-bit exact** (`df6e92e27f321572...`) | `dfa1c3f0f776a088e6f666719745ab981b74a55d99e813c594817db04539881e` (**3-way bit-exact!**) |

### 2. Single-Launch `WHILE` Graph (`unroll_k=1` vs `unroll_k=2`) & MoR Compaction Throughput

| Benchmark | RTX 5070 Ti (`sm_120a`) | NVIDIA B200 (`sm_100f`) | NVIDIA B300 (`sm_100f` on `sm_103`) |
|---|---|---|---|
| `WHILE` `unroll_k=1` vs Eager (`K=32`, `B=8`, 0 host syncs) | **`1,590.06 µs`** vs `46,693.67 µs` eager (**`29.37×`**, `29.89×` vs per-step sync, 0-bit exact `f808e48e...`, `0` MEMCPY) | **`2,298.39 µs`** vs `18,351.51 µs` eager (**`7.98×`**, `8.11×` vs per-step sync, 0-bit exact `f808e48e...`, `0` MEMCPY) | **`2,160.50 µs`** vs `18,511.98 µs` eager (**`8.57×`**, `8.69×` vs per-step sync, 0-bit exact `f808e48e...`, `0` MEMCPY) |
| `WHILE` `unroll_k=2` Zero-Copy Ping-Pong (`K=32`, `B=8`) | **`1,552.45 µs`** (**`30.08×`** vs eager, `1.024×` vs `k=1`, 0-bit exact `f808e48e...`, `0` MEMCPY) | **`2,312.90 µs`** (**`7.93×`** vs eager, `8.06×` vs per-step sync, 0-bit exact `f808e48e...`, `0` MEMCPY) | **`2,176.47 µs`** (**`8.51×`** vs eager, `8.63×` vs per-step sync, 0-bit exact `f808e48e...`, `0` MEMCPY) |
| MoR Compacted vs Dense Padded (`B=256`, `D=2048`, `I=5632`, `100→65→35→15%`) | **`694.27 µs`** vs `935.94 µs` dense (**`1.348×`**, `0.0` max diff, bit-exact gather/scatter) | Verified locally on RTX 5070 Ti *(skipped in air-gapped `SLEEK_PTX_OFFLINE=1` container; `select_flagged` uses CuTe DSL)* | Verified locally on RTX 5070 Ti *(skipped in air-gapped `SLEEK_PTX_OFFLINE=1` container; `select_flagged` uses CuTe DSL)* |

### 3. Blackwell L2 Persistence Cliff (`16..160 MiB` Contiguous Arena, `K=32`, `flush_l2_mb=64` on 5070 Ti / `256` on B200 & B300)

| Core Footprint | RTX 5070 Ti OFF / ON (`64 MiB` L2) | B200 OFF / ON (`126 MiB` L2) | B300 OFF / ON (`192 MiB` L2) |
|---:|---|---|---|
| `16 MiB` | `884.74 µs` / **`872.45 µs`** (`0.607` / `0.615 TB/s`; `K=1`: `57.34` → `34.82 µs`, **`1.65×`**) | `968.74 µs` / `968.74 µs` (`0.554` / `0.554 TB/s`; `K=1`: `67.58` → `51.25 µs`, **`1.32×`**) | `931.84 µs` / `931.87 µs` (`0.576` / `0.576 TB/s`; `K=1`: `65.57` → `49.17 µs`, **`1.33×`**) |
| `32 MiB` | `917.50 µs` / **`890.88 µs`** (`1.170` / **`1.205 TB/s`**, L2-resident; `K=1`: `77.82` → `45.06 µs`, **`1.73×`**) | `987.14 µs` / **`970.75 µs`** (`1.088` / `1.106 TB/s`, L2-resident; `K=1`: `71.71` → `51.20 µs`, **`1.40×`**) | `950.27 µs` / **`933.90 µs`** (`1.130` / `1.150 TB/s`, L2-resident; `K=1`: `69.66` → `49.20 µs`, **`1.42×`**) |
| `48 MiB` | `1,333.25 µs` / **`1,323.01 µs`** (`1.208` / **`1.217 TB/s`**, L2-resident) | `993.28 µs` / **`968.70 µs`** (`1.622` / `1.663 TB/s`, L2-resident; `K=1`: `75.79` → `49.20 µs`, **`1.54×`**) | `956.43 µs` / **`931.84 µs`** (`1.684` / `1.728 TB/s`, L2-resident; `K=1`: `73.74` → `49.20 µs`, **`1.50×`**) |
| `64 MiB` | `2,635.78 µs` / `2,902.53 µs` (`0.815` / `0.740 TB/s` — `64 MiB` L2 cliff) | `1,005.55 µs` / **`976.86 µs`** (`2.136` / **`2.198 TB/s`**, L2-resident; `K=1`: `79.90` → `51.20 µs`, **`1.56×`**) | `966.66 µs` / **`940.05 µs`** (`2.222` / **`2.284 TB/s`**, L2-resident; `K=1`: `77.86` → `49.18 µs`, **`1.58×`**) |
| `96 MiB` | `3,899.90 µs` / `4,158.46 µs` (`0.826` / `0.775 TB/s`, GDDR7-bound) | `1,978.42 µs` / `2,040.80 µs` (`1.628` / `1.578 TB/s` — dual-die L2 knee) | `1,898.50 µs` / `1,959.92 µs` (`1.697` / `1.644 TB/s` — dual-die L2 knee) |
| `128 MiB` | `5,484.54 µs` / `5,481.47 µs` (`0.783` / `0.784 TB/s`, GDDR7-bound) | `2,143.30 µs` / **`2,140.13 µs`** (`2.004` / `2.007 TB/s`, HBM3e-bound) | `2,046.05 µs` / **`2,043.52 µs`** (`2.099` / `2.102 TB/s`, HBM3e-bound) |
| `160 MiB` | — | — | `2,156.05 µs` / `2,156.54 µs` (`2.490` / `2.489 TB/s`, HBM3e-bound) |

## Licence

BSD 3-Clause — see [`../LICENSE`](../LICENSE).
