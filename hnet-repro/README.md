# Blackwell H-Net Reproduction (`hnet-repro`)

Clean-room, **100% zero-PyTorch** NVIDIA Blackwell reproduction of Cartesia / Goomba Lab's **H-Net**
(*Dynamic Chunking for End-to-End Hierarchical Sequence Modeling*, arXiv:2507.07955 & *From Tokens to Bytes* Parts 1–2),
built strictly on public `sleek.*`, `sleek.autograd.*`, `sleek.ssm.*`, `sleek.algorithms.*`,
`sleek.dsl.block_mask.*`, `sleek.graph.*`, and `sleek.ptx.*` APIs (zero `torch`, zero private `sleek._*` imports).

## Architecture Overview

H-Net replaces fixed subword tokenizers (BPE) with end-to-end learned **Dynamic Chunking (DC)** directly over raw UTF-8 byte streams (`vocab_size = 256`):

```
1-Stage (m4 - T - m4):
  UTF-8 Bytes [B, L]
    └─ Embed [B, L, D0]
       └─ Enc0 (4× Mamba-2 SSD) ─┬─ Router0 (W_q=W_k=I, cos-dissim, ratio loss N=6)
                                 │    └─ ChunkLayer (prefix_chunk_indices -> gather_rows -> pad D0->D1)
                                 │         └─ MainNet T [B, M_cap, D1] (dynamic CSR BlockMask GQA + RoPE + SwiGLU)
                                 │    └─ DeChunkLayer (slice D1->D0 -> gated_ema_scan -> segment_broadcast -> STE)
                                 └─ + residual_proj(x_enc) -> RMSNorm
       └─ Dec0 (4× Mamba-2 SSD) -> FinalNorm -> LMHead [B, L, 256]

2-Stage (m4 - [m1 - T - m1] - m4):
  Stage 0 (D0, N=3, lr×3.0) recursively wraps Stage 1 (D1, N=3, lr×1.7) which wraps MainNet T (D2, lr×0.9).
```

### Core Equations

1. **Cosine-Dissimilarity Boundary Router** (`dc.py` — `RoutingModule`, identity-initialized $W_q = W_k = I$):
   $$q_t = \frac{W_q \hat{x}_t}{\|W_q \hat{x}_t\|_2}, \quad k_t = \frac{W_k \hat{x}_t}{\|W_k \hat{x}_t\|_2}, \quad p_t = \frac{1}{2}\big(1 - \langle q_t, k_{t-1}\rangle\big)$$
   with $p_{\text{eff}, t} = 1$ forced at $t = 0$ and every document start, $p_{\text{eff}, t} = 0$ on padded `doc_id < 0` slots,
   hard boundary $b_t = \mathbb{I}(p_{\text{eff}, t} \ge 0.5)$, and selected confidence
   $$c_t = p_{\text{eff}, t} b_t + (1 - p_{\text{eff}, t})(1 - b_t).$$

2. **Exact Gated EMA Smoothing & Deterministic Upsampling** (`dc.py` — `DeChunkLayer`):
   $$\bar{z}_j = P_j z_j + (1 - P_j)\bar{z}_{j-1} \quad (\text{exact at } P_0 = 1 \text{ and } P_j = 0\text{; zero }\log(1 - p)\text{ singularity!})$$
   followed by atomic-free `ag.segment_broadcast`, straight-through confidence modulation
   $\text{ste}(c_t) = c_t + \text{sg}(1 - c_t)$, learned skip $+ W_{\text{res}} x_{\text{enc}}$, and `ag.rms_norm`.

3. **Compression Ratio Loss** (`dc.py` — `hnet_ratio_loss`):
   With $F = \text{mean}_{\text{valid}}(b_t)$ (stop-gradient hard rate), $G = \text{mean}_{\text{valid}}(p_{\text{eff}, t})$ (differentiable soft mean), and target ratio $N > 1$:
   $$\mathcal{L}_{\text{ratio}} = \frac{N}{N - 1}\Big((N - 1) F G + (1 - F)(1 - G)\Big), \qquad \frac{\partial \mathcal{L}_{\text{ratio}}}{\partial G} = \frac{N}{N - 1}(N F - 1).$$
   Unique minimum $\mathcal{L}_{\text{ratio}} = 1.0$ occurs at $F = G = 1/N$; gradient is strictly positive when $F > 1/N$ (pushing $p_t$ down) and strictly negative when $F < 1/N$ (pushing $p_t$ up).

4. **Flat Sibling-IF Zero-Host-Sync Async Decode** (`decode_async.py` — `StagedIfGraphRunner`):
   - **1-Stage (3 flat stages, 1 IF, depth = 1)**:
     `Stage0 (always): Enc0 + Router0` → `Stage1 (IF b1): MainNet + EMA0` → `Stage2 (always): DeChunk0 + Dec0 + LMHead`.
   - **2-Stage (5 flat stages, 3 sibling IFs, depth = 1, zero nested conditionals)**:
     `Stage0 (always): Enc0 + Router0` → `Stage1 (IF b1): Enc1 + Router1` → `Stage2 (IF b1 & b2): MainNet + EMA1` → `Stage3 (IF b1): DeChunk1 + Dec1 + EMA0` → `Stage4 (always): DeChunk0 + Dec0 + LMHead`.

## Module Map

| File | Responsibility |
|---|---|
| `config.py` | `HNetMamba2Config`, `HNetTransformerConfig`, `HNetStageConfig`, `HNetConfig`, and 6 presets (`hnet1_tiny_ci`, `hnet2_tiny_ci`, `hnet1_gpu_smoke`, `hnet2_gpu_smoke`, `hnet1_1b_plan`, `hnet2_3b_plan`). |
| `ptx_helpers.py` | 26 pure-PTX 8.8/9.5 `0 B`-spill, `0`-lint-error Blackwell helpers (Mamba-2 3-way split/concat, dynamic routing masks/threshold/prob/confidence/STE/ratio-loss, and single-CTA async decode helpers) verified across `sm_120a`, `sm_100f`, `sm_103f`, `sm_107f`. |
| `mamba2_block.py` | Complete zero-PyTorch Mamba-2 block: training on `ag.causal_conv1d` + `ag.mamba2_ssd_chunk_scan`, plus $O(1)$ CPU float64 & GPU `CUDAGraph` recurrent decode (`sleek.ssm.causal_conv1d_step` + `mamba2_ssd_step`). |
| `dc.py` | `RoutingModule`, `ChunkLayer`, `DeChunkLayer`, `hnet_ratio_loss`, `ste_modulate`, `build_chunk_block_mask_numpy`, and `dynamic_doc_attention` (`build_document_block_mask_gpu` + `CompiledAttention`). |
| `hnet_model.py` | Recursive 1-stage & 2-stage `HNetModel`, pluggable `CoreBlockProtocol` + default `TransformerMainCore` (ready for Track 4 `hnet-smol` 3:1 RoPE:NoPE drop-in), per-stage LR/WD scales, and `Trainer.plan_memory`. |
| `decode_async.py` | Exact `float64` step-by-step causality oracle (`decode_step_ref_f64`), CPU `StagedIfPlan` validator (`plan_hnet_async_decode`), and GPU `StagedIfGraphRunner` async decoder (`AsyncHNetGpuDecoder`). |
| `train_hnet.py` | Runnable byte-level training & `|`-delimited boundary visualization script over embedded English + Python + DNA FASTA UTF-8 streams (`--cpu-demo` and `--gpu`). |
| `tests/test_hnet_repro_cpu.py` | Comprehensive `$0.00` CPU preflight suite (`SLEEK_DSL_BLOCK=torch`). |

## Pluggable Main Network (`CoreBlockProtocol`)

`HNetModel` accepts any custom `main_core` implementing `CoreBlockProtocol` (`param_specs`, `init_params`, `param_wd_scales`, `__call__(x, *, doc_id, params, rope_cos, rope_sin)`), enabling drop-in replacement of the default Transformer main network (for example, SmolLM3's `3:1 RoPE:NoPE` core in `hnet-smol`) while keeping all dynamic chunking, ratio loss, static-slab packing, and per-stage LR multipliers intact.

## `$0.00` Static-Slab VRAM Plans (`ag.Trainer.plan_memory`)

Verified purely on CPU with `SLEEK_DSL_BLOCK=torch` (`seq_len = 4096` for 1B/3B plans; `seq_len = 128` for GPU smoke presets; `batch_size = 1`, `cuda_graph_private_pool = 0 B`):

| Preset | Layout | Params | Target GPU | Optimizer | Weights | Grads | Static Slab (Savings) | Opt State | Total VRAM | Fits |
|---|---|---:|---|---|---:|---:|---:|---:|---:|:---:|
| `hnet1_gpu_smoke` | `m4 - T4 - m4` | 3,316,672 | RTX 5070 Ti (16 GB) | `adamw` | 0.006 GiB | 0.012 GiB | 5.1 MiB (`85.6%`) | 0.037 GiB | 0.061 GiB | Yes |
| `hnet2_gpu_smoke` | `m4 - [m1 - T4 - m1] - m4` | 7,080,112 | RTX 5070 Ti (16 GB) | `adamw` | 0.013 GiB | 0.026 GiB | 5.6 MiB (`86.2%`) | 0.079 GiB | 0.124 GiB | Yes |
| `hnet1_1b_plan` | `m4 - T22 - m4` | 1,047,455,488 | RTX 5070 Ti (16 GB) | `adamw_sr` | 1.951 GiB | 3.902 GiB | 919.8 MiB (`93.9%`) | 7.804 GiB | **14.556 GiB** | **Yes** |
| `hnet1_1b_plan` | `m4 - T22 - m4` | 1,047,455,488 | B200 (192 GB) | `adamw` | 1.951 GiB | 3.902 GiB | 919.8 MiB (`93.9%`) | 11.706 GiB | 18.458 GiB | Yes |
| `hnet2_3b_plan` | `m4 - [m1 - T28 - m1] - m4` | 2,910,124,832 | B200 (192 GB) | `adamw` | 5.421 GiB | 10.841 GiB | 1114.9 MiB (`94.5%`) | 32.523 GiB | 49.874 GiB | Yes |
| `hnet2_3b_plan` | `m4 - [m1 - T28 - m1] - m4` | 2,910,124,832 | B300 (288 GB) | `adamw` | 5.421 GiB | 10.841 GiB | 1114.9 MiB (`94.5%`) | 32.523 GiB | 49.874 GiB | Yes |

## CPU Preflight Verification Summary (`$0.00`, `SLEEK_DSL_BLOCK=torch`)

- **Ratio Loss Algebra**: Exact minimum `1.0` at $F = G = 1/N$, strict convexity, exact gradient sign on both sides of $1/N$, and `check_grad` verified.
- **Mamba-2 Block**: Prefill vs $O(1)$ recurrent decode matches to `< 1e-13` (float64) and passes full `check_grad`.
- **1-Stage H-Net (`49` params)**: Central-FD `check_grad` passes across all 49 parameters (`worst max_abs_err = 8.29e-11`); STE algebraic identity verified to `< 1e-10`; prefill == byte-by-byte decode causality `max_abs_err = 1.11e-16`.
- **2-Stage H-Net (`69` params)**: Central-FD `check_grad` passes across all 69 parameters (`worst max_abs_err = 1.06e-10`); prefill == byte-by-byte decode causality `max_abs_err = 1.11e-16` (zero future-byte leakage across two recursive DC stages!).
- **Multi-Stage Byte Training Demo (15 steps CPU)**: BPB drops `7.919 -> 6.527` (`-1.392 bpb`), ratio loss converges `0.0458 -> 0.0306`, empirical compression steers `2.46x -> 5.33x` toward `6.0x`.
- **Async Decode Plan & PTX Preflight**: Both 1-stage (3 stages, 1 IF) and 2-stage (5 stages, 3 sibling IFs) validate `max_conditional_depth = 1` (zero nested conditionals); all 26 pure-PTX helpers compile with `0 B` spills and `0` fence-lint errors across `sm_120a`, `sm_100f`, `sm_103f`, `sm_107f`.

## Quick Start

```bash
# 1. Full $0.00 CPU verification suite (zero PyTorch, zero GPU required)
SLEEK_DSL_BLOCK=torch pytest -q tests/test_hnet_repro_cpu.py

# 2. Byte-level CPU training + learned UTF-8 boundary visualization
SLEEK_DSL_BLOCK=torch python train_hnet.py --cpu-demo --stages 1 --steps 20
SLEEK_DSL_BLOCK=torch python train_hnet.py --cpu-demo --stages 2 --steps 20

# 3. Live Blackwell GPU single-CUDAGraph training (RTX 5070 Ti / Modal B200 / B300)
SLEEK_DSL_BLOCK=torch python train_hnet.py --gpu --stages 1 --steps 50 --json-out results_gpu_s1.json
SLEEK_DSL_BLOCK=torch python train_hnet.py --gpu --stages 2 --steps 50 --json-out results_gpu_s2.json
```

## Live RTX 5070 Ti / Modal B200 & B300 Results

> **Verified Live (`SLEEK_DSL_BLOCK=torch`, zero PyTorch):** RTX 5070 Ti (`sm_120a`, [`results_rtx5070ti.json`](results_rtx5070ti.json)) + air-gapped portable `sm_100f` Modal B200 & B300 (`r103_b200_hierarchical_looped.json` & `r103_b300_hierarchical_looped.json`). **3-way `RTX 5070 Ti == B200 == B300` bit-exact 16-step async decode SHA-256 parity passed on both 1-stage and 2-stage H-Net!**

### 1. Live RTX 5070 Ti Single-`CUDAGraph` Byte-Level Training (`ag.Trainer`, `BS=1, seq_len=128`, BF16)

| Preset | Layout | Params | Steps | Elapsed (`ms/step`) | Loss (`Init -> Final`) | `CUDAGraph` Nodes | Static Slab (Savings) | Total VRAM (`0 B` Pool) |
|---|---|---:|---:|---:|---|---:|---:|---:|
| `hnet1_gpu_smoke` | `m4 - T4 - m4` | `3,316,672` | 50 | `0.159 s` (`3.19 ms`) | `5.6066 -> 3.1090` | **`1,405`** | `11.23 MiB` (`87.3%`) | `68.19 MiB` |
| `hnet2_gpu_smoke` | `m4 - [m1 - T4 - m1] - m4` | `7,080,112` | 40 | `0.159 s` (`3.97 ms`) | `5.6120 -> 3.1428` | **`1,703`** | `12.12 MiB` (`88.1%`) | `133.68 MiB` |

### 2. Flat CUDA 13.5 `StagedIfGraphRunner` Async Byte Decode vs Eager Host-Sync (64 Byte Steps, `depth = 1`)

| Target GPU | Hierarchy | Flat Stages (`IF`s) | Async (`µs/B`) | Eager Sync (`µs/B`) | Speedup | Async vs Eager Diff | 16-Step SHA-256 (3-Way Parity) |
|---|---|---|---:|---:|---:|---:|---|
| RTX 5070 Ti (`sm_120a`) | 1-stage (`m4 - T4 - m4`) | 3 (`1` IF) | **`102.10`** (`100.68` offline) | `4,854.95` | **`47.55×`** (`49.76×`) | **`0.0` (0-bit)** | `9ce092b009209ba6...` |
| NVIDIA B200 (`sm_100f`) | 1-stage (`m4 - T4 - m4`) | 3 (`1` IF) | **`149.94`** | `2,365.15` | **`15.77×`** | **`0.0` (0-bit)** | `9ce092b009209ba6...` (**3-way bit-exact!**) |
| NVIDIA B300 (`sm_100f` on `sm_103`) | 1-stage (`m4 - T4 - m4`) | 3 (`1` IF) | **`143.29`** | `2,367.22` | **`16.52×`** | **`0.0` (0-bit)** | `9ce092b009209ba6...` (**3-way bit-exact!**) |
| RTX 5070 Ti (`sm_120a`) | 2-stage (`m4-[m1-T4-m1]-m4`) | 5 (`3` sibling IFs) | **`127.17`** (`117.71` offline) | `5,456.75` | **`42.91×`** (`47.09×`) | **`0.0` (0-bit)** | `c1ed66dbdd64f847...` |
| NVIDIA B200 (`sm_100f`) | 2-stage (`m4-[m1-T4-m1]-m4`) | 5 (`3` sibling IFs) | **`177.19`** | `2,559.26` | **`14.44×`** | **`0.0` (0-bit)** | `c1ed66dbdd64f847...` (**3-way bit-exact!**) |
| NVIDIA B300 (`sm_100f` on `sm_103`) | 2-stage (`m4-[m1-T4-m1]-m4`) | 5 (`3` sibling IFs) | **`167.58`** | `2,551.29` | **`15.22×`** | **`0.0` (0-bit)** | `c1ed66dbdd64f847...` (**3-way bit-exact!**) |

*Full 16-step 3-way SHA-256 digests: 1-stage `9ce092b009209ba620282e8fbea12530d68bd140488eaf55d8954858aba8967f` (`6/16` stage-0 IFs taken), 2-stage `c1ed66dbdd64f847461337fc49521387d605268f380792886bae0f8f3f9e8fbc` (`6/16` stage-0 & `5/16` stage-1 IFs taken).*
