# Blackwell 6-Way Spectral & Riemannian Optimizer Shootout (Zero PyTorch)

A standalone, clean-room, **100% PyTorch-free** (`SLEEK_DSL_BLOCK=torch` clean, zero `sleek._*` private imports) Blackwell PTX 8.8 reproduction and head-to-head shootout of six frontier spectral and Riemannian matrix optimizers built on [Sleek](https://github.com/ologan/sleek)'s public `sleek.autograd.StaticArenaOptimizer`, `sleek.arena`, `sleek.ptx`, `sleek.quant`, and `sleek_ptx` APIs:

1. **`MuonNS`** — Vanilla quintic Newton-Schulz Muon with fixed Keller Jordan coefficients `(3.4445, -4.7750, 2.0315)`.
2. **`PolarExpressMuon`** — *The Polar Express* (Noah Amsel, David Persson, Christopher Musco & Robert M. Gower, **ICLR 2026**, [arXiv:2505.16932](https://arxiv.org/abs/2505.16932)) minimax Remez per-iteration quintic schedules engineered for `bfloat16` stability.
3. **`GramNSMuon`** — *Gram Newton-Schulz* (Jack Zhang, Noah Amsel, Berlin Chen & Tri Dao, **Dao AI Lab**, Mar 2026) iterating in the smaller symmetric $r \times r$ Gram space with **periodic Gram-restarting** to prevent BF16 spurious negative-eigenvalue divergence.
4. **`IMuon`** — *iMuon: Intrinsic Spectral Optimization on Riemannian Matrix Manifolds* (Yibang Li, Bihari Lal Pandey, Ravi Sah, Andi Han, Cyrus Mostajeran, Pratik Jawanpuria & Bamdev Mishra, **NeurIPS 2026**, [arXiv:2605.09238](https://arxiv.org/abs/2605.09238)) closed-form intrinsic Stiefel descent direction $\xi^* = -W\,\mathrm{msign}(\mathrm{skew}(W^\top M)) - \mathrm{msign}((I - W W^\top) M)$ with 5th-order Taylor quintic Polar or Wen-Yin Cayley retraction.
5. **`Skewon`** — *Muon on the Stiefel Manifold Admits an Exact Closed-Form Update* (Mikhail Solonko, Alexander Molozhavenko & Maxim Rakhuba, Aug 2026, [arXiv:2608.06218](https://arxiv.org/abs/2608.06218)) exact skew-symmetric Stiefel LMO $Y_{\text{opt}} = -\mathrm{msign}(\mathrm{skew}(M W^\top))$ ($Y^\top = -Y, Y^3 = -Y$) with an **inversion-free closed-form Cayley retraction** $W_{\text{new}} = W + \frac{\eta}{1+\eta^2/4} Y W + \frac{\eta^2/2}{1+\eta^2/4} Y^2 W$.
6. **`Mano`** — *Mano: Restriking Manifold Optimization for LLM Training* (Yufei Gu & Zeke Xie, Jan 2026, [arXiv:2601.23000](https://arxiv.org/abs/2601.23000)) Oblique-manifold ($\|W_{:,j}\|_2 = 1$) column-wise tangent projection and unit-sphere retraction fused into **one single pure-PTX 8.8 kernel** with **zero GEMMs** and **zero scratch workspace**.

---

## Architecture & Pure-PTX 8.8 Zero-Spill Primitives

Every optimizer subclasses `sleek.autograd.StaticArenaOptimizer` for static 16-byte-aligned arena ownership, zero dynamic allocations during `step()`, device-side `set_lr()` and global L2 `max_grad_norm` clipping, zero-pickle `state_dict()` / `load_state_dict()`, pure-CPU `ag.Trainer.plan_memory()`, and single-`CUDAGraph` step compatibility.

| File | Role |
|---|---|
| [`ptx_spectral.py`](ptx_spectral.py) | 16 pure-PTX 8.8 kernels (31 BF16/FP32 variants × 3 Blackwell targets = 93 cubins): symmetry-exploiting upper-triangle `sym_gram`, fused `sym_poly_quad` (`b*G + c*G^2`), residual `poly_apply_gemm`, deterministic 8-warp Frobenius normalization, fused Stiefel `W^T G -> (sym, skew, wtg)`, fused Skewon `0.5*(M W^T - W M^T)` & graph-safe closed-form Cayley step, and single-launch `mano_oblique_step`. |
| [`oracle.py`](oracle.py) | Exact `float64` SVD polar-factor ground truth, Remez minimax `optimal_quintic` / `polar_express_schedule` solver, exact BF16-emulated & FP64 spectral shootouts, exact Riemannian Stiefel/Oblique tangent & Wen-Yin SMW Cayley oracles, and analytical FLOP accounting. |
| [`optimizers.py`](optimizers.py) | Unified 6-optimizer `StaticArenaOptimizer` suite (`MuonNS`, `PolarExpressMuon`, `GramNSMuon`, `IMuon`, `Skewon`, `Mano`) working seamlessly on CPU (`np.ndarray`) and Blackwell GPU (`sleek.Tensor` / `CUDAGraph`). |
| [`bench.py`](bench.py) | `--compile-only` (`$0.00` CPU static preflight + spectral/manifold shootout) and `--gpu` (live Blackwell single-`CUDAGraph` timing + oracle parity). |
| [`run_modal.py`](run_modal.py) | Air-gapped portable `sm_100f` Modal B200/B300 runner (`--build-only`, `--local-dry-run`, `--run --gpus B200 B300 --max-usd 0.35`). |
| [`tests/test_riemannian_muon_cpu.py`](tests/test_riemannian_muon_cpu.py) | Pure-CPU `SLEEK_DSL_BLOCK=torch` verification suite (`0 B` spills, `fence_lint`, Remez parity, Polar Express & Gram-NS restart proofs, 50-step manifold invariance proofs, and `ag.Trainer` contracts). |

---

## Quickstart

Requires `ologan-sleek >= 0.1.4` (`SLEEK_DSL_BLOCK=torch` clean — zero PyTorch dependency).

```bash
# 1. Pure-CPU 0 B-spill preflight + fence_lint + 6-way accuracy & manifold proofs ($0.00):
SLEEK_DSL_BLOCK=torch pytest -q tests/test_riemannian_muon_cpu.py

# 2. Pure-CPU full benchmark summary report ($0.00):
SLEEK_DSL_BLOCK=torch python bench.py --compile-only

# 3. Air-gapped portable sm_100f cubin bundle build on CPU ($0.00):
SLEEK_DSL_BLOCK=torch python run_modal.py --build-only

# 4. Live local Blackwell GPU single-CUDAGraph shootout (optional, requires GPU):
SLEEK_DSL_BLOCK=torch python bench.py --gpu --flush-l2-mb 64

# 5. Live Modal B200 & B300 air-gapped verification (optional, paid, hard $0.35 cap):
python run_modal.py --run --gpus B200 B300 --max-usd 0.35
```

---

## Verified CPU Preflight & Quantitative Proofs (`$0.00`)

All numbers below are directly reproduced by `SLEEK_DSL_BLOCK=torch python bench.py --compile-only` and enforced in `tests/test_riemannian_muon_cpu.py` (`ptxas 13.5.79`, `ologan-sleek 0.1.4`).

### 1. Cross-Target Pure-PTX 8.8 Compile Audit (`93 / 93` Cubins, `0 B` Spills, `0` Fence-Lint Diagnostics)

Every kernel compiles with `compile_ptx_to_cubin(..., allow_spill=False, lint=True)` and passes `sleek_ptx.lint_text` / `diagnostics == []` across `sm_120a`, `sm_100f`, and `sm_103f`:

| BF16 Pure-PTX 8.8 Kernel | `sm_120a` (regs / stack) | `sm_100f` (regs / stack) | `sm_103f` (regs / stack) | Static SMEM | Launch Geometry |
|---|---:|---:|---:|---:|---|
| `sleek_rm_frob_row_sq_bf16` | `24` / **`0 B`** | `24` / **`0 B`** | `24` / **`0 B`** | `32 B` | 8-warp deterministic CTA/row |
| `sleek_rm_frob_finalize_inv` | `19` / **`0 B`** | `20` / **`0 B`** | `20` / **`0 B`** | `32 B` | 1 CTA deterministic inv-norm |
| `sleek_rm_frob_scale_bf16_bf16` | `14` / **`0 B`** | `14` / **`0 B`** | `14` / **`0 B`** | `0 B` | 256-thread coalesced scale |
| `sleek_rm_sym_gram_bf16_bf16` | `48` / **`0 B`** | `48` / **`0 B`** | `48` / **`0 B`** | `4,096 B` | `T(T+1)/2` upper-tri + mirror |
| `sleek_rm_sym_poly_quad_bf16` | `56` / **`0 B`** | `56` / **`0 B`** | `56` / **`0 B`** | `4,096 B` | `T(T+1)/2` fused `b*G + c*G^2` |
| `sleek_rm_poly_apply_gemm_bf16` | `48` / **`0 B`** | `48` / **`0 B`** | `48` / **`0 B`** | `4,096 B` | `32×32` residual `a*C + beta*BX` |
| `sleek_rm_stiefel_sym_skew_wtg_bf16` | `40` / **`0 B`** | `32` / **`0 B`** | `32` / **`0 B`** | `8,192 B` | `T(T+1)/2` fused `(S, Omega, W^TG)` |
| `sleek_rm_skewon_skew_gwt_bf16` | `40` / **`0 B`** | `32` / **`0 B`** | `32` / **`0 B`** | `8,192 B` | `T(T+1)/2` fused `0.5(MW^T - WM^T)` |
| `sleek_rm_skewon_cayley_step_bf16` | `19` / **`0 B`** | `19` / **`0 B`** | `19` / **`0 B`** | `0 B` | Closed-form Cayley (device `lr`) |
| `sleek_rm_mano_oblique_step_bf16` | `38` / **`0 B`** | `32` / **`0 B`** | `32` / **`0 B`** | `32 B` | Single-launch 8-warp CTA/col |
| `sleek_rm_linear_combine3_bf16` | `16` / **`0 B`** | `16` / **`0 B`** | `16` / **`0 B`** | `0 B` | 256-thread 3-way combiner |
| `sleek_rm_momentum_ema_bf16_nest0/1` | `16` / **`0 B`** | `20` / **`0 B`** | `20` / **`0 B`** | `0 B` | Graph-safe EMA (+ Nesterov) |
| `sleek_rm_param_step_bf16` | `18` / **`0 B`** | `18` / **`0 B`** | `18` / **`0 B`** | `0 B` | Graph-safe decoupled WD step |
| `sleek_rm_identity_init_bf16` | `10` / **`0 B`** | `10` / **`0 B`** | `10` / **`0 B`** | `0 B` | Zero-sync `Q = I_r` restart init |
| `sleek_rm_transpose_2d_bf16` | `14` / **`0 B`** | `14` / **`0 B`** | `14` / **`0 B`** | `1,088 B` | `16×17` padded transpose |

*(All 15 matching `float32` kernel variants also compile with `0 B` stack spills and `0` fence-lint diagnostics across `sm_120a`, `sm_100f`, and `sm_103f`.)*

### 2. BF16 Spectral Convergence & Gram-NS Restart Proof (`64 × 128`, vs Exact Float64 SVD Polar Factor)

Measuring orthogonality error $\|U U^\top - I_r\|_F / \sqrt{r}$ and polar distance $\|U - UV^\top_{\text{true}}\|_F / \sqrt{r}$ across $\kappa \in \{10, 10^2, 10^4\}$ and $K \in \{3, 4, 5\}$ in exact IEEE-rounded `bfloat16`:

| Condition $\kappa$ | Iters $K$ | Vanilla NS (`orth` / `uv`) | Polar Express (`orth` / `uv`) | Gram-NS Restart `(2,)` (`orth`) | Gram-NS **No Restart** (`orth`) |
|---:|---:|---:|---:|---:|---:|
| `10` | `4` | `0.3324` / `0.1874` | **`0.2992` / `0.1497`** | `0.3077` | `0.3000` |
| `10` | `5` | `0.3455` / `0.1960` | **`0.0088` / `0.0084`** (`39.3×` lower) | **`0.0304`** | `0.0358` |
| `100` | `4` | `0.3712` / `0.2132` | **`0.2988` / `0.1491`** | `0.3045` | `1.3606` (diverging) |
| `100` | `5` | `0.3451` / `0.1929` | **`0.0094` / `0.0208`** (`36.7×` lower) | **`0.0414`** | **`1,512.4`** (exploded) |
| `10,000` | `4` | `0.7157` / `0.6298` | **`0.6605` / `0.5672`** | `0.6619` | `2.8447` (diverging) |
| `10,000` | `5` | `0.6239` / `0.5265` | **`0.5634` / `0.4987`** | **`0.5650`** | **`1.40 × 10⁹`** (exploded) |

- **Symmetry + Gram-NS FLOP reduction (`1024 × 4096` Transformer FFN, $K=5$, `restart_steps=(2,)`):**
  Upper-triangle Gram launches **`528 / 1,024` tiles (`48.44%` fewer CTAs)** -> **`1.385×`** FLOP reduction from symmetry alone, and **`1.765×`** combined FLOP reduction (`1.275×` over sym-NS) for Stabilized Gram Newton-Schulz.

### 3. 50-Step Stiefel & Oblique Manifold Preservation Shootout (`48 × 32` Procrustes Problem)

| Manifold / Optimizer | Initial Loss | Step-50 Loss | Max Manifold Violation (50 steps) |
|---|---:|---:|---:|
| Stiefel — `MuonNS` (Euclidean, unconstrained) | `31.857` | `0.1433` | `5.706 × 10⁻¹` (drifts off $\mathrm{St}$) |
| Stiefel — `PolarExpressMuon` (Euclidean) | `31.857` | `0.0189` | `5.829 × 10⁻¹` (drifts off $\mathrm{St}$) |
| Stiefel — `IMuon` (`retraction="polar"`) | `31.857` | **`0.1019`** | **`3.249 × 10⁻¹⁶`** |
| Stiefel — `IMuon` (`retraction="cayley"`) | `31.857` | **`0.0751`** | **`6.635 × 10⁻¹⁶`** |
| Stiefel — `Skewon` (`retraction="cayley"`, closed-form) | `31.857` | **`0.1644`** | **`3.212 × 10⁻¹⁴`** |
| Stiefel — `Skewon` (`retraction="geodesic"`, closed-form) | `31.857` | **`0.1639`** | **`3.216 × 10⁻¹⁴`** |
| Oblique — `PolarExpressMuon` (Euclidean) | `31.520` | `0.0324` | `3.682 × 10⁻¹` (drifts off $\mathcal{OB}$) |
| Oblique — `Mano` (Single-kernel Oblique, 0 GEMMs) | `31.520` | **`0.0584`** | **`4.441 × 10⁻¹⁶`** |

### 4. Static-Arena Optimizer VRAM (`12`-Layer BF16 Transformer, `D=1024`, `D_ff=4096`, `150.99M` Params)

Because all matrix scratch buffers are allocated once in a single static `sleek.arena.Arena` and reused sequentially across layers:

| Optimizer | Static Arena VRAM | Bytes / Param | Compression vs `12 B/p` FP32 AdamW |
|---|---:|---:|---:|
| **`Mano`** (zero scratch workspace) | **`288.016 MiB`** | **`2.000 B/p`** | **`6.00×`** |
| **`MuonNS` / `PolarExpressMuon` / `GramNSMuon`** | **`320.032 MiB`** | **`2.222 B/p`** | **`5.40×`** |
| **`IMuon`** | `342.032 MiB` | `2.375 B/p` | **`5.05×`** |
| **`Skewon`** | `464.032 MiB` | `3.222 B/p` | **`3.72×`** |

*(Live Blackwell GPU `CUDAGraph` step timings on RTX 5070 Ti / B200 / B300 can be reproduced directly via `bench.py --gpu` and `run_modal.py --run`.)*

## Licence

BSD 3-Clause — see [`../LICENSE`](../LICENSE).
