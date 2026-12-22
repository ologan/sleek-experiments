# Looped SmolLM3 — Zero-PyTorch Blackwell Sleek Implementation

A clean-room, **100% PyTorch-free** NVIDIA Blackwell implementation of **Looped SmolLM3** combining HuggingFaceTB's *Smol Training Playbook* (`3:1 RoPE:NoPE`, 4:1 GQA, SwiGLU, Pre-RMSNorm, intra-document masking, WSD `1-sqrt` decay, zero weight decay on embeddings & norms) with Huginn / Ouro weight-tied recurrent-depth execution on public `sleek.*` APIs.

> **Hard Invariants:** `SLEEK_DSL_BLOCK=torch` clean, zero `torch` imports, zero private `sleek._*` imports, zero custom AdamW wrapper (uses native `ag.AdamW(..., param_lr_scales=..., param_wd_scales=...)`), native `ag.stop_gradient`, native `sleek.dsl.block_mask.build_document_block_mask_gpu`, native `sleek.graph.PingPongWhileRunner(..., unroll_k=2)`, native `sleek.cuda.l2_persist_window`, and `0 B` spills + clean `fence_lint` across `sm_120a`, `sm_100f`, `sm_103f`, and `sm_107f`.

---

## 1. Architecture & Frozen Round 103/104 `CoreBlockProtocol`

SmolLM3's defining architectural unit is a **4-layer `3:1 RoPE:NoPE` macro-block** (`[R, R, R, N]`). Repeating this 4-layer block inside a weight-tied recurrent core preserves SmolLM3's exact `3:1 RoPE:NoPE` positional rhythm for **every** loop depth `r >= 1`:

```text
Input IDs [B, S]
   │
   ▼  Embedding (tied with fused chunked linear_cross_entropy; 0 WD)
┌──────────────────────────────────────────────────────────────────────┐
│  Prelude: 4 unique layers  [ R, R, R, N ]            -> h_pre [B,S,D]│
└──────────────────────────────────────────────────────────────────────┘
   │
   ▼  CoreBlockProtocol.forward_train(h: [B, S, D]) -> [B, S, D]
┌──────────────────────────────────────────────────────────────────────┐
│  Weight-Tied Core: 4 unique layers [ R, R, R, N ]  x  r iterations   │
│    • Optional Huginn Input Injection: RMSNorm(alpha*h + beta*h_pre)  │
│    • Optional Ouro Exit Gate: survival-weighted Σ p_t · h_t          │
│    • Truncated BPTT: native ag.stop_gradient after step (r - k)      │
│    • Decode: PingPongWhileRunner(unroll_k=2) + shared_terminal / MLA │
└──────────────────────────────────────────────────────────────────────┘
   │
   ▼
┌──────────────────────────────────────────────────────────────────────┐
│  Coda: 4 unique layers     [ R, R, R, N ]            -> RMSNorm      │
└──────────────────────────────────────────────────────────────────────┘
   │
   ▼  ag.linear_cross_entropy(..., z_loss=cfg.z_loss_coeff)

At r = 7 (SmolLM3-3B geometry): 4 + 7*4 + 4 = 36 effective layers,
  exact [R, R, R, N] x 9 (27 RoPE + 9 NoPE), ~1.200B unique params (2.56x smaller than 3.075B dense)!
```

### Shared Round 103/104 Contract ([`protocols.py`](protocols.py))

Both `LoopedSmolCore` and `DenseSmolCore` in [`model.py`](model.py) conform to the frozen `@runtime_checkable` `CoreBlockProtocol` (`CoreSpec`, `CoreStepState`, `CoreBlockProtocol`) with `[B, S, D] -> [B, S, D]` tensor shape contract and isolated `prefix="core_"` parameter namespace, enabling Track 4 (`hnet-smol`) and Round 104 (`LoopedHNetSmol`) to drop `LoopedSmolCore` straight into H-Net's coarse Main Network slot.

---

## 2. File Map

| File | Responsibility |
|---|---|
| [`protocols.py`](protocols.py) | Frozen Round 103/104 `CoreSpec`, `CoreStepState`, `CoreBlockProtocol` |
| [`config.py`](config.py) | `LoopedSmolConfig` + presets (`looped_smol_tiny_ci`, `looped_smol_gpu_smoke`, `looped_smol_proxy_135m`, `looped_smol_3b_equiv`) |
| [`model.py`](model.py) | `LoopedSmolCore`, `DenseSmolCore`, `LoopedSmolModel`, Huginn injection, Ouro exit gate, `ag.stop_gradient` TBPTT, GPU `build_document_block_mask_gpu`, `float64` oracle |
| [`train_looped_smol.py`](train_looped_smol.py) | Controlled Playbook training (`--device cpu\|cuda`), Dense `r=1` vs Looped `r=2,4,7`, Full vs Truncated BPTT, WSD `1-sqrt` mid-training depth-extension annealing (`r=2 -> r=4,6`) |
| [`decode_while.py`](decode_while.py) | Single-launch CUDA 13.5 `sleek.graph.PingPongWhileRunner(..., unroll_k=2)`, 3:1 RoPE:NoPE paged decode, `shared_terminal` & `looped_mla` KV collapse, `sleek.cuda.l2_persist_window` Arena pinning, 64-step cross-Blackwell Lyapunov parity driver |
| [`bench_ablation.py`](bench_ablation.py) | CLI benchmark & ablation suite (`--cpu-only`, `--gpu`, `--json-out`) |
| [`tests/test_looped_smol_cpu.py`](tests/test_looped_smol_cpu.py) | `$0.00` CPU preflight test suite (35 tests: protocol, 3:1 RoPE:NoPE, FD `check_grad` full & TBPTT, native `param_wd_scales`, 3B VRAM plan, WSD annealing, 4-target PTX `0 B` spills) |

---

## 3. `$0.00` CPU Static-Slab VRAM Table (`ag.Trainer.plan_memory`)

Exact static-slab + optimizer + parameter VRAM planned symbolically on CPU (`BS=1, seq_len=4096, BF16`, Blackwell B200 target) comparing **Dense SmolLM3-3B (`3.075B`, `36L`)** against **Looped SmolLM3-3B-equiv (`1.200B`, `4 + 7*4 + 4 = 36L`)**:

| Config (`train_looped_smol.py`) | Optimizer | Unique L | Eff. L | Unique Params | Params GB | Opt GB | Slab Peak (Saved %) | Total Accounted VRAM |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `dense_smollm3_3b_36L` | `adamw` | 36 | 36 | `3.075B` | 6.15 | 36.90 | 14.15 GB (76.6%) | **69.50 GB** |
| `dense_smollm3_3b_36L_sr` | `adamw_sr` | 36 | 36 | `3.075B` | 6.15 | 24.60 | 14.15 GB (76.6%) | **57.20 GB** |
| `dense_param_matched_12L` | `adamw` | 12 | 12 | `1.200B` | 2.40 | 14.40 | 5.04 GB (76.1%) | **26.64 GB** |
| `looped_3b_r7_full_bptt_k7` | `adamw` | 12 | 36 | `1.200B` | 2.40 | 14.40 | 14.27 GB (79.3%) | **35.87 GB** (`-33.63 GB`) |
| `looped_3b_r7_full_bptt_k7_sr` | `adamw_sr` | 12 | 36 | `1.200B` | 2.40 | 9.60 | 14.27 GB (79.3%) | **31.07 GB** (`-38.43 GB`) |
| `looped_3b_r7_tbptt_k2` | `adamw` | 12 | 36 | `1.200B` | 2.40 | 14.40 | 6.59 GB (83.3%) | **28.20 GB** |
| `looped_3b_r7_tbptt_k1` | `adamw` | 12 | 36 | `1.200B` | 2.40 | 14.40 | 5.06 GB (85.0%) | **26.66 GB** |
| `looped_3b_r7_tbptt_k1_sr` | `adamw_sr` | 12 | 36 | `1.200B` | 2.40 | 9.60 | 5.06 GB (85.0%) | **21.86 GB** |
| `looped_3b_r7_tbptt_k1_ckpt_sr` | `adamw_sr` | 12 | 36 | `1.200B` | 2.40 | 9.60 | **3.56 GB (90.0%)** | **20.36 GB** (**3.41x less!**) |

---

## 4. Decode KV-Collapse & Blackwell L2 Cache Residency Analytics

### Compounded KV-Cache Collapse (`BS=16`, BF16)

| Scenario | Eff. Depth | Core `per_step` GQA | Core `shared_terminal` | Core `looped_mla` | Core Collapse vs `per_step` GQA | Core Collapse vs Dense MHA |
|---|---:|---:|---:|---:|---:|---:|
| `looped_smol_3b_equiv` (`r=7, T=4096`) | 36L | 3,584 MiB | **512 MiB** (`7.0x`) | **288 MiB** | `12.44x` | **`49.78x`** |
| `looped_smol_3b_equiv` (`r=16, T=4096`) | 72L | 8,192 MiB | **512 MiB** (`16.0x`) | **288 MiB** | `28.44x` | **`113.78x`** |
| `looped_smol_3b_equiv` (`r=32, T=4096`) | 136L | 16,384 MiB | **512 MiB** (`32.0x`) | **288 MiB** | `56.89x` | **`227.56x`** |
| `looped_smol_proxy_135m` (`r=6, T=2048`) | 32L | 576 MiB | **96 MiB** (`6.0x`) | **40 MiB** | `14.40x` | **`43.20x`** |

### Contiguous 4-Layer Smol Core Arena & L2 Pinning Plan (`sleek.cuda.l2_persist_window`)

| Preset (4-Layer Core BF16 Arena) | Arena Size | RTX 5070 Ti (64 MiB L2) | B200 (126 MiB L2) | B300 (192 MiB L2) |
|---|---:|---|---|---|
| `looped_smol_gpu_smoke` (GQA) | `4.25 MiB` | Fits (`6.65%`) | Fits (`3.38%`) | Fits (`2.22%`) |
| `looped_smol_proxy_135m` (GQA) | `27.01 MiB` | **Fits (`42.20%`)** | **Fits (`21.44%`)** | **Fits (`14.07%`)** |
| `looped_smol_proxy_135m` (MLA) | `32.35 MiB` | **Fits (`50.55%`)** | **Fits (`25.68%`)** | **Fits (`16.85%`)** |
| `looped_smol_3b_equiv` (GQA) | `596.04 MiB` | HBM-streaming | HBM-streaming | HBM-streaming |

---

## 5. Verified `$0.00` CPU Preflight Results

- **Pytest Suite:** `35 passed` under `SLEEK_DSL_BLOCK=torch` (`CoreBlockProtocol`, exact `3:1 RoPE:NoPE` for `r in {1, 2, 4, 7}`, `float64` oracle parity, central FD `check_grad` on full BPTT + Huginn injection + Ouro exit gate + `r=3, k=1` truncated BPTT via `ag.stop_gradient`, `verify_no_overlap()`, native `ag.AdamW` `param_wd_scales`/`param_lr_scales`, 3B VRAM matrix, WSD `r=2 -> r=4` depth-extension annealing, 64-step Lyapunov oracle, zero `torch` / zero `sleek._*` imports).
- **Ruff Lint:** `0` warnings / errors (`All checks passed!`).
- **64-Step Lyapunov CPU Oracle:** `0`-bit `B=1 == B=16` batch invariance (`True` in both `shared_terminal` and `looped_mla`; combined SHA-256 `265177115a512292...`).
- **WSD Mid-Training Depth-Extension CPU Smoke (`looped_smol_tiny_ci`):** Stable `r=2` (`4.2011 -> 3.6752`) -> exact 0-copy weight transfer into `1-sqrt` Decay branches: `r=2->2` (`3.4757 -> 3.3699`), `r=2->4` (`3.4856 -> 3.3762`), `r=2->6` (`3.4915 -> 3.3808`).

### Pure-PTX Decode Helpers (`allow_spill=False, lint=True` Across 4 Targets)

| Kernel (`decode_while.py`) | `sm_120a` Regs | `sm_100f` Regs | `sm_103f` Regs | `sm_107f` Regs | Stack / Spills | Shared Mem | `fence_lint` |
|---|---:|---:|---:|---:|---:|---:|---|
| `smol_rms_mix_bf16` | 24 | 24 | 24 | 24 | **0 B / 0** | 36 B | Clean (`0` diags) |
| `smol_swiglu_bf16` | 16 | 16 | 16 | 14 | **0 B / 0** | 0 B | Clean (`0` diags) |
| `smol_residual_add_bf16` | 14 | 14 | 14 | 14 | **0 B / 0** | 0 B | Clean (`0` diags) |
| `smol_compute_paged_slots` | 18 | 18 | 18 | 18 | **0 B / 0** | 0 B | Clean (`0` diags) |
| `smol_convergence_halt_bf16` | 26 | 26 | 26 | 26 | **0 B / 0** | 64 B | Clean (`0` diags) |
| `smol_ouro_exit_gate_bf16` | 22 | 20 | 20 | 23 | **0 B / 0** | 32 B | Clean (`0` diags) |

---

## 6. Live Blackwell GPU Results (Verified Live: RTX 5070 Ti, Modal B200 & B300)

### Training Throughput, WSD Depth Extension & TBPTT Ablations (RTX 5070 Ti, `looped_smol_gpu_smoke`, `BS=2, S=256`, BF16, [`results_rtx5070ti.json`](results_rtx5070ti.json))

| Target GPU | Config / Ablation | Eff. L | Step ms | Tokens/s | MFU % | Loss (Init -> End) | Slab Peak / Status |
|---|---|---:|---:|---:|---:|---|---|
| RTX 5070 Ti (`sm_120a`) | `dense_r1_param_matched` (`6.82M`, `12L`) | 12L | `5.264` | `97,259` | `2.51%` | `6.2786 -> 5.6600` (`min 5.5894`) | `42.5 MB` (`80.5%` saved) / Verified |
| RTX 5070 Ti (`sm_120a`) | `looped_r1` (`6.82M`, `r=1`) | 12L | `5.286` | `96,863` | `2.50%` | `6.3020 -> 5.6169` (`min 5.4327`) | `42.7 MB` (`80.5%` saved) / Verified |
| RTX 5070 Ti (`sm_120a`) | `looped_r2` (`6.82M`, `r=2, k=2`) | 16L | `6.788` | `75,432` | `2.58%` | `6.3022 -> 5.6998` (`min 5.5714`) | `56.1 MB` (`81.4%` saved) / Verified |
| RTX 5070 Ti (`sm_120a`) | `dense_depth_matched_r2` (`9.05M`, `16L`) | 16L | `6.948` | `73,693` | `2.52%` | `6.2788 -> 5.8281` (`min 5.8211`) | `55.6 MB` (`80.7%` saved) / Verified |
| RTX 5070 Ti (`sm_120a`) | `looped_r4` (`6.82M`, full BPTT `k=4`) | 24L | `9.791` | `52,295` | `2.67%` | `6.3024 -> 5.6713` (`min 5.6652`) | `82.8 MB` (`82.2%` saved) / Verified |
| RTX 5070 Ti (`sm_120a`) | `tbptt_r4_k2` (`6.82M`, TBPTT `k=2`) | 24L | `7.540` | `67,903` | `2.71%` | `6.3024 -> 5.6249` (`min 5.4470`) | **`56.1 MB` (`-32.3%`)** / Verified |
| RTX 5070 Ti (`sm_120a`) | `tbptt_r4_k1` (`6.82M`, TBPTT `k=1`) | 24L | **`6.422`** | **`79,729`** | **`2.73%`** | `6.3024 -> 5.6482` (`min 5.4805`) | **`42.7 MB` (`-48.4%`, `1.52×` faster)** / Verified |
| RTX 5070 Ti (`sm_120a`) | WSD Stable `r=2` -> `1-sqrt` Decay `r=2->2/4/6` | 16–32L | `6.75 / 10.00 / 12.71` | `75.9k / 51.2k / 40.3k` | `2.60–2.74%` | `6.302->5.575` -> `5.405 / 5.471 / 5.504` | `param_transfer_exact=True` / Verified |

### 64-Step Cross-Blackwell Lyapunov Parity & `PingPongWhileRunner(..., unroll_k=2)` Decode (`B=16, K=64`, Zero PyTorch)

> Verified live across all three Blackwell GPUs (RTX 5070 Ti [`results_rtx5070ti.json`](results_rtx5070ti.json) + air-gapped portable `sm_100f` Modal B200 & B300 runs `r103_b200_hierarchical_looped.json` / `r103_b300_hierarchical_looped.json`). **3-way `RTX 5070 Ti == B200 == B300` bit-exact SHA-256 parity passed!**

| Target GPU | KV Mode | `B=1 == B=16` (0-bit) | Eager == `PingPongWhileRunner` | L2 Pinned Decode (`B=16, K=64`) | 64-Step Combined SHA-256 |
|---|---|---|---|---:|---|
| RTX 5070 Ti (`sm_120a`) | `shared_terminal` / `looped_mla` | **0-bit exact** (`7fdcbaf7...` / `6ed875ac...`) | **0-bit exact** (`64` iters) | `5,797.12 µs` (`90.58 µs/step`) / `6,273.13 µs` (`98.02 µs/step`) | `b628d5c232305981823d4b66d0146315124e7cffe583b0b1b6ba72c0827fa6da` |
| Modal B200 (`sm_100f`) | `shared_terminal` / `looped_mla` | **0-bit exact** (`7fdcbaf7...` / `6ed875ac...`) | **0-bit exact** (`64` iters) | `8,488.82 µs` (`132.64 µs/step`) / `9,514.87 µs` (`148.67 µs/step`) | `b628d5c232305981823d4b66d0146315124e7cffe583b0b1b6ba72c0827fa6da` (**3-way bit-exact!**) |
| Modal B300 (`sm_100f` on `sm_103`) | `shared_terminal` / `looped_mla` | **0-bit exact** (`7fdcbaf7...` / `6ed875ac...`) | **0-bit exact** (`64` iters) | `8,024.62 µs` (`125.38 µs/step`) / `8,987.09 µs` (`140.42 µs/step`) | `b628d5c232305981823d4b66d0146315124e7cffe583b0b1b6ba72c0827fa6da` (**3-way bit-exact!**) |

---

## 7. Reproducible Commands

```bash
# 1. $0.00 CPU preflight pytest suite (zero PyTorch)
SLEEK_DSL_BLOCK=torch /data/agent/sleek/venvs/sleek-dev/bin/python -m pytest -q \
  /data/agent/sleek/src/sleek-experiments/looped-smol/tests/test_looped_smol_cpu.py

# 2. Ruff lint check
/data/agent/sleek/venvs/sleek-dev/bin/ruff check \
  /data/agent/sleek/src/sleek-experiments/looped-smol

# 3. $0.00 CPU benchmark, 3B VRAM plan, KV collapse, WSD depth extension & 64-step Lyapunov oracle
SLEEK_DSL_BLOCK=torch /data/agent/sleek/venvs/sleek-dev/bin/python \
  /data/agent/sleek/src/sleek-experiments/looped-smol/bench_ablation.py \
  --cpu-only --json-out /tmp/looped_smol_cpu.json

# 4. Live Blackwell GPU training, WSD depth extension, PingPongWhileRunner decode & 64-step parity
SLEEK_DSL_BLOCK=torch /data/agent/sleek/venvs/sleek-dev/bin/python \
  /data/agent/sleek/src/sleek-experiments/looped-smol/bench_ablation.py \
  --gpu --gpu-name RTX5070TI --json-out /tmp/looped_smol_gpu.json
```
