# Zero-PyTorch Single-`CUDAGraph` Blackwell DiT Block (`Wan2.2` / `FLUX.2` Class)

Standalone clean-room Blackwell Video/Image Diffusion Transformer block built strictly on public
`sleek.*` APIs (**zero PyTorch**, **`SLEEK_DSL_BLOCK=torch` clean**, **zero `sleek._*` private
imports**), combining:

- **Fused `AdaLN-Zero` Modulation + LayerNorm / RMSNorm** (`ptx_dit.py`) — broadcasts per-batch
  `[B, D]` `(shift, scale)` across all `N` spatiotemporal tokens in one pass (`0 B` spills),
  eliminating 3 separate elementwise HBM passes per DiT sublayer, plus fused gated residual add
  `x + gate * sub`.
- **Fused `QK-Norm + 3D Interleaved-MRoPE`** (`ptx_dit.py`) — per-head RMSNorm + Qwen3-VL
  (`arXiv:2511.21631`) / Wan2.2 3D interleaved `(t, h, w)` rotary embeddings (`positions: [3, N]`)
  with fused `BNHD -> BHND` transpose, supporting **both** PTX 8.8 exact FP32 `cos/sin` table
  lookup (`trig_mode="table"`) and PTX 9.5 cycle-based hardware `sin/cos.approx.2pi.ftz.f32`
  (`trig_mode="ptx95_2pi"`, zero trig tables in HBM).
- **Radial Attention (`arXiv:2506.19852`, NeurIPS 2025)** (`radial_mask.py`) — $O(n \log n)$
  symmetric spatiotemporal energy-decay `mask_mod` producing Sleek's native CSR `BlockMask` via
  `sleek.create_block_mask` (with `100%` branchless `FULL` interior tiles across `sm_120a` and
  `sm_100f`/`sm_103f`), plus a GPU-friendly pure-PTX 8.8 zero-host-sync **VSA** Top-K block-score
  selector (`VSABlockScoreSelector`).
- **Fused `SVDQuant` Low-Rank BF16 Residual Add** (`ptx_dit.py`, `dit_block.py`) — Nunchaku-style
  (`arXiv:2411.05007`) `NVFP4` weights (`sleek.quant.w4a16_linear(..., fmt="nvfp4")`) paired with a
  single-kernel fused rank-$r \in \{16, 32\}$ residual `Y = Y_quant + (X @ U) @ V` (zero
  intermediate `[M, r]` or `[M, N]` HBM buffers), compressing DiT block weights by **3.20×–3.43×**.
- **Single-`CUDAGraph` Execution** (`dit_block.py`) — static `DiTBlockWorkspace` captures all 22
  block kernels into **one single zero-allocation `sleek.cuda.CUDAGraph`**.

---

## Files

| File | Role |
| :--- | :--- |
| [`ptx_dit.py`](ptx_dit.py) | 14 pure-PTX 8.8 / 9.5 `0 B`-spill DiT kernels (`AdaLN-Zero`, gated residual, `QK-Norm + 3D Interleaved-MRoPE`, single-kernel `SVDQuant` rank-16/32 residual, GELU, 4-D middle transpose, VSA GPU Top-K selector) + CPU preflight auditor. |
| [`radial_mask.py`](radial_mask.py) | Radial Attention (`arXiv:2506.19852`) `mask_mod` & CSR `BlockMask` builder, 16–81 frame Wan2.2 sparsity sweeps, and `VSABlockScoreSelector`. |
| [`oracle.py`](oracle.py) | Independent pure-NumPy `float64` reference oracle verifying every primitive and full end-to-end DiT block forward pass. |
| [`dit_block.py`](dit_block.py) | `DiTBlockConfig` (`mini`, `wan22_layer`, `wan22_14b_layer`, `flux2_layer`), `SVDQuantLinearWeights`, static `DiTBlockWorkspace`, `DiTBlock` with single-`CUDAGraph` capture, and `preflight_all_targets()`. |
| [`run_modal.py`](run_modal.py) | Air-gapped portable `sm_100f` / `sm_103f` Modal B200/B300 preflight, cubin bundler, and verification/benchmark runner (zero `sleek._*` imports). |
| [`tests/test_dit_cpu.py`](tests/test_dit_cpu.py) | Pure-CPU verification suite: zero-PyTorch/private-import audit, 48-cubin `0 B`-spill + `fence_lint` preflight, Radial sparsity & symmetry proofs, VSA Top-K determinism, and `float64` oracle invariants. |

---

## CPU Static Preflight Across Blackwell Targets (`$0.00`)

All **16 kernels** (14 `ptx_dit` variants + 2 `sleek.quant` `NVFP4` W4A16 tiles) compile cleanly
with **`0 B` local-memory stack**, **`0` spill loads/stores**, and **`0` `sleek_ptx` `fence_lint`
diagnostics** across all three Blackwell ISA targets:

| Kernel | PTX | `sm_120a` Regs | `sm_100f` Regs | `sm_103f` Regs | SMEM | Stack / Spills | `fence_lint` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `adaln_zero_layer_w_bf16` | 8.8 | 28 | 28 | 28 | 32 B | `0 B` / `0` | clean |
| `adaln_zero_layer_now_bf16` | 8.8 | 28 | 28 | 28 | 32 B | `0 B` / `0` | clean |
| `adaln_zero_rms_w_bf16` | 8.8 | 30 | 28 | 28 | 32 B | `0 B` / `0` | clean |
| `adaln_zero_rms_now_bf16` | 8.8 | 28 | 26 | 26 | 32 B | `0 B` / `0` | clean |
| `gated_residual_add_bf16` | 8.8 | 15 | 15 | 15 | 0 B | `0 B` / `0` | clean |
| `qk_norm_mrope3d_table_bhnd_bf16` | 8.8 | 32 | 31 | 31 | 0 B | `0 B` / `0` | clean |
| `qk_norm_mrope3d_table_bnhd2bhnd_bf16` | 8.8 | 32 | 31 | 31 | 0 B | `0 B` / `0` | clean |
| `qk_norm_mrope3d_ptx95_2pi_bhnd_bf16` | 9.5 | 32 | 32 | 32 | 0 B | `0 B` / `0` | clean |
| `qk_norm_mrope3d_ptx95_2pi_bnhd2bhnd_bf16` | 9.5 | 32 | 32 | 32 | 0 B | `0 B` / `0` | clean |
| `svdquant_residual_r16_bf16` | 8.8 | 29 | 25 | 25 | 1,088 B | `0 B` / `0` | clean |
| `svdquant_residual_r32_bf16` | 8.8 | 23 | 19 | 19 | 1,152 B | `0 B` / `0` | clean |
| `gelu_tanh_bf16` | 8.8 | 12 | 12 | 12 | 0 B | `0 B` / `0` | clean |
| `transpose_4d_middle_bf16` | 8.8 | 13 | 13 | 13 | 0 B | `0 B` / `0` | clean |
| `vsa_select_topk_blocks` | 8.8 | 39 | 34 | 34 | 1,132 B | `0 B` / `0` | clean |
| `sleek_quant/w4a16_nvfp4_gs32_bt1` | 8.8 | 38 | 32 | 32 | 0 B | `0 B` / `0` | clean |
| `sleek_quant/w4a16_nvfp4_gs32_bt4` | 8.8 | 56 | 56 | 56 | 0 B | `0 B` / `0` | clean |

---

## Radial Attention (`arXiv:2506.19852`) Sparsity Across 16–81 Frames

Exact block-aligned (`block_size=128`, `decay_factor=1.0`, symmetric $M = M^\top$) CSR `BlockMask`
statistics on `Wan2.2`-class spatiotemporal latent grids:

### Wan2.2-480p (`H=30, W=52`, `1,560` tokens/frame)

| Frames `F` | Total Tokens `N` | Tile Grid | Sparsity % | Active % | `FULL` Branchless % | Theoretical FLOP Cut |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 16 | 24,960 | `195 × 195` | **77.17%** | 22.83% | 100.00% | **4.38×** |
| 21 | 32,760 | `256 × 256` | **80.33%** | 19.67% | 99.43% | **5.08×** |
| 33 | 51,480 | `403 × 403` | **84.18%** | 15.82% | 99.73% | **6.32×** |
| 49 | 76,440 | `598 × 598` | **86.48%** | 13.52% | 99.82% | **7.40×** |
| 81 | 126,360 | `988 × 988` | **88.41%** | 11.59% | 99.90% | **8.63×** |

### Wan2.2-720p (`H=45, W=80`, `3,600` tokens/frame)

| Frames `F` | Total Tokens `N` | Tile Grid | Sparsity % | Active % | `FULL` Branchless % | Theoretical FLOP Cut |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 16 | 57,600 | `450 × 450` | **77.70%** | 22.30% | 100.00% | **4.48×** |
| 21 | 75,600 | `591 × 591` | **81.27%** | 18.73% | 99.82% | **5.34×** |
| 33 | 118,800 | `929 × 929` | **86.04%** | 13.96% | 99.89% | **7.16×** |
| 49 | 176,400 | `1379 × 1379` | **89.07%** | 10.93% | 99.93% | **9.15×** |
| 81 | 291,600 | `2279 × 2279` | **91.71%** | 8.29% | 99.96% | **12.06×** |

---

## SVDQuant Weight Compression & Elementwise HBM Traffic Saved

| Model Layer Preset | Dense BF16 Weights | SVDQuant NVFP4 (`r=32, gs=32`) | Compression | Fused HBM Saved @ 75.6k tok |
| :--- | :---: | :---: | :---: | :---: |
| `Wan2.2-1.3B` (`D=1536, FFN=6144`) | 54.0 MiB | **16.88 MiB** | **3.20×** | **8,472 MiB** / block |
| `FLUX.2` (`D=3072, FFN=12288`) | 216.0 MiB | **64.13 MiB** | **3.37×** | **16,888 MiB** / block |
| `Wan2.2-14B` (`D=5120, FFN=13824`) | 470.0 MiB | **137.00 MiB** | **3.43×** | **26,191 MiB** / block |

---

## Live RTX 5070 Ti (`sm_120a`) Verification & Benchmarks

Verified live on **NVIDIA GeForce RTX 5070 Ti** (`sm_120a`, `15.53 GiB`, CUDA driver `13.5`, `SLEEK_PTX_OFFLINE=1` air-gapped 18-cubin bundle, `SLEEK_DSL_BLOCK=torch` zero-PyTorch — full JSON in [`results_rtx5070ti.json`](results_rtx5070ti.json)):

### 1. Live GPU `float64` Oracle Parity & Single-`CUDAGraph` 0-Bit Verification

| Verification Target | Rel L2 vs `float64` Oracle | Single-`CUDAGraph` Parity | Replay Allocs | Graph Nodes | SHA-256 Prefix |
|---|---:|:---:|---:|---:|---|
| `mini` DiTBlock (`trig_mode="table"`, PTX 8.8) | **`0.003932`** | **0-bit exact** | `0 B` | `22` kernels | `6c07cea06d2745e8...` |
| `mini` DiTBlock (`trig_mode="ptx95_2pi"`, PTX 9.5 `.2pi`) | **`0.003928`** | **0-bit exact** | `0 B` | `22` kernels | `7db975e9dc38555f...` |
| `VSABlockScoreSelector` (ties + NaN safety) | **bit-exact (`True`)** | — | — | — | — |

### 2. `Wan2.2`-Class Full DiT Block Single-`CUDAGraph` Timing (`8,192` tokens, `D=1536, FFN=6144`, `flush_l2_mb=64`)

| Attention Mode | Sparsity | Graph Nodes | Median | Min | P95 | Speedup |
|---|---:|---:|---:|---:|---:|---:|
| **Radial Attention** (`block=64`, CSR `BlockMask`) | **60.16%** | `22` | **`85.515 ms`** (`85,515.3 µs`) | `85.488 ms` | `86.848 ms` | **`1.043×`** |
| Dense Bidirectional Attention | 0.00% | `22` | `89.151 ms` (`89,151.0 µs`) | `89.130 ms` | `94.418 ms` | `1.000×` |

---

## Reproduction

```bash
# Pure-CPU verification suite (zero PyTorch, zero GPU required, $0.00)
SLEEK_DSL_BLOCK=torch python -m pytest -q tests/test_dit_cpu.py

# Full CPU preflight report across sm_120a / sm_100f / sm_103f ($0.00)
SLEEK_DSL_BLOCK=torch python run_modal.py --preflight-only

# Stage portable sm_100f cubin bundle on CPU ($0.00)
SLEEK_DSL_BLOCK=torch python run_modal.py --build-only --target sm_100f

# Optional GPU / Modal B200 & B300 verification (owner-invoked)
SLEEK_DSL_BLOCK=torch python run_modal.py --local-dry-run
python run_modal.py --run --gpus B200 B300 --max-usd 0.35
```
