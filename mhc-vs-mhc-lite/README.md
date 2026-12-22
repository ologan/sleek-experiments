# Pure-PTX Blackwell Head-to-Head: DeepSeek mHC vs. mHC-lite

Zero-PyTorch (`SLEEK_DSL_BLOCK=torch` clean), pure-PTX 8.8/9.5 (`0 B` local-memory stack spills,
`sleek_ptx` `fence_lint` clean) head-to-head implementation of:

- **DeepSeek mHC** (*Manifold-Constrained Hyper-Connections*, Xie et al., DeepSeek-AI, [arXiv:2512.24880](https://arxiv.org/abs/2512.24880)) — $n = 4$ residual streams with fused register-resident $t_{\max} = 20$ Sinkhorn-Knopp doubly-stochastic projection and exact reverse-mode 20-step Sinkhorn backward adjoint.
- **mHC-lite** (*mHC-lite: You Don't Need 20 Sinkhorn-Knopp Iterations*, Yang & Gao, [arXiv:2601.05732](https://arxiv.org/abs/2601.05732)) — $n = 4$ residual streams parameterized via the **Birkhoff–von Neumann theorem** as an exact softmax-weighted convex combination over all $4! = 24$ permutation matrices $P_k \in S_4$, guaranteeing machine-precision doubly-stochasticity in 1 step with **zero Sinkhorn iterations** and an exact closed-form backward VJP.

Built strictly on public Sleek APIs (`sleek`, `sleek.ptx`, `sleek.cuda`, `sleek.quant`, `sleek_ptx`) with **zero PyTorch** and **zero `sleek._*` private imports**.

---

## Mathematical Formulation ($n = 4$ Streams)

For each token $m \in \{0, \dots, M-1\}$ ($M = B \cdot T$) and residual tensor $x \in \mathbb{R}^{M \times 4 \times D}$:

$$
H_{\text{pre}} = \sigma(\tilde{h}_{\text{pre}}) \in (0, 1)^4, \qquad
H_{\text{post}} = 2\,\sigma(\tilde{h}_{\text{post}}) \in (0, 2)^4,
$$

$$
x_{\text{in}} = H_{\text{pre}}\, x \in \mathbb{R}^{M \times D}, \qquad
y = f(x_{\text{in}}), \qquad
x_{\text{out}} = H_{\text{res}}\, x + H_{\text{post}}^\top\, y \in \mathbb{R}^{M \times 4 \times D}.
$$

| Method | $H_{\text{res}} \in \mathbb{R}^{4 \times 4}$ Parameterization | Doubly-Stochastic Conservation | Backward VJP |
|---|---|---|---|
| **DeepSeek mHC** (`arXiv:2512.24880`) | $M^{(0)} = \exp(Z - \max Z)$, 20 alternating row/column normalizations $R^{(t)} = \mathcal{T}_r(M^{(t-1)})$, $M^{(t)} = \mathcal{T}_c(R^{(t)})$ | Asymptotic ($O(10^{-10})$ at $\sigma=1$, measurable drift $\sim 10^{-2}$ at sharp $\sigma=4$) | Recompute 20-step trace (`3.2 KB` zero-conflict SMEM) + 20-step reverse-mode Sinkhorn adjoint |
| **mHC-lite** (`arXiv:2601.05732`) | $\alpha = \mathrm{softmax}(a) \in \Delta^{23}$, $H_{\text{res}} = \sum_{k=0}^{23} \alpha_k P_k$ (all $4! = 24$ permutations in $S_4$) | **Exact** to machine epsilon ($\le 10^{-15}$ in FP64, $\le 3 \times 10^{-7}$ in FP32) at **all** logit scales | Closed-form $g_k = \langle dH_{\text{res}}, P_k \rangle_F$, $da_k = \alpha_k (g_k - \sum_j \alpha_j g_j)$ (**0 loops**, `1.2 KB` SMEM) |

---

## Pure-PTX 8.8 / 9.5 Kernel Architecture & CPU Static Preflight

All 8 kernel families (20 compiled variants covering FP32, coalesced 128-byte `vec2` BF16 for even $D$, and scalar BF16 for odd $D$) keep Sinkhorn-Knopp and 24-permutation BvN projections **entirely warp-register resident** using `shfl.sync.bfly` / `shfl.sync.idx` and bit-packed $S_4$ permutation tables (zero `.local` arrays, zero SMEM bank conflicts, zero global atomics, 0-bit deterministic across Blackwell SKUs):

| Kernel | `sm_120a` (PTX 8.8) | `sm_100f` (PTX 8.8) | `sm_103f` (PTX 8.8) | `sm_107f` (PTX 9.5) | SMEM | Stack / Spills | `fence_lint` |
|---|---:|---:|---:|---:|---:|---:|---|
| `mhc_sinkhorn_proj_fwd` (`t=20`) | 17 regs | 17 regs | 17 regs | 17 regs | **0 B** | **0 B** | PASS |
| `mhc_lite_bvn_proj_fwd` (`24-perm`) | 20 regs | 22 regs | 22 regs | 19 regs | **0 B** | **0 B** | PASS |
| `mhc_pre_fwd` (`bf16 vec2`) | 30 regs | 30 regs | 30 regs | 32 regs | 16 B | **0 B** | PASS |
| `mhc_pre_bwd` (`bf16 vec2`) | 40 regs | 40 regs | 40 regs | 48 regs | 144 B | **0 B** | PASS |
| `mhc_post_res_fwd` (`bf16 vec2`, `t=20`) | 40 regs | 40 regs | 40 regs | 57 regs | 80 B | **0 B** | PASS |
| `mhc_lite_post_res_fwd` (`bf16 vec2`) | 40 regs | 40 regs | 40 regs | 57 regs | 80 B | **0 B** | PASS |
| `mhc_post_res_bwd` (`bf16 vec2`, `t=20`) | 72 regs | 72 regs | 72 regs | 72 regs | 4,368 B | **0 B** | PASS |
| `mhc_lite_post_res_bwd` (`bf16 vec2`) | 71 regs | 72 regs | 72 regs | 71 regs | **1,200 B** (`3.64x` less) | **0 B** | PASS |

---

## 64-Layer Residual Signal Amplification Stability (`float64` Oracle)

Measuring composite transfer $\mathcal{M}_{0 \to 64} = \prod_{\ell=0}^{63} H_{\text{res}}^{(\ell)}$ across 64 layers (`seed=2026`):

| Architecture / Regime | Final Composite DS Error $\max(\|\mathcal{M}\mathbf{1}-\mathbf{1}\|_\infty, \|\mathcal{M}^\top\mathbf{1}-\mathbf{1}\|_\infty)$ | Final Forward Amax Gain $\|\mathcal{M}\|_\infty$ | Final Spectral Norm $\|\mathcal{M}\|_2$ |
|---|---:|---:|---:|
| **Unconstrained HC** ($\Delta \sim \mathcal{N}(0, 0.25^2)$) | explodes | **`1.034e+03x`** | **`7.350e+02x`** |
| **DeepSeek mHC** ($t_{\max}=20$, $\sigma = 1.0$) | `3.56e-10` | `1.000000` | `1.000000` |
| **mHC-lite** (24-perm BvN, $\sigma = 1.0$) | **`3.33e-16`** | **`1.000000000000000`** | **`1.000000000000000`** |
| **DeepSeek mHC** ($t_{\max}=20$, sharp $\sigma = 4.0$) | `9.20e-03` | `1.005454` | `1.000016` |
| **mHC-lite** (24-perm BvN, sharp $\sigma = 4.0$) | **`1.55e-15`** | **`1.000000000000000`** | **`1.000000000000000`** |

Under sharp/ill-conditioned logits ($\sigma = 4.0$), finite $t_{\max}=20$ Sinkhorn iterations accumulate nearly $1\%$ Birkhoff conservation drift across 64 layers, while **mHC-lite** preserves exact unit spectral norm and machine-precision doubly-stochasticity ($10^{-15}$) with **zero** iterative loops.

---

## Live RTX 5070 Ti (`sm_120a`) Verification & Head-to-Head Benchmarks

Verified live on **NVIDIA GeForce RTX 5070 Ti** (`sm_120a`, `15.53 GiB`, CUDA driver `13.5`, `SLEEK_DSL_BLOCK=torch` zero-PyTorch — full JSON in [`results_rtx5070ti.json`](results_rtx5070ti.json)):

### 1. Live GPU Oracle Parity, Single-`CUDAGraph` 0-Bit Parity & 64-Layer GPU Conservation

- **Oracle Parity (`float64`):** Projection max abs error `1.0e-7` (`mHC`) / `8.0e-8` (`mHC-lite`); FP32 fwd/bwd rel L2 `≤ 2.5e-7`; BF16 `vec2` (`D=512`) & odd scalar (`D=257`) fwd/bwd rel L2 `≤ 1.69e-3` (and logit gradients `dhpre`/`dz`/`da`/`dhpost` `≤ 2.2e-7`).
- **Single-`CUDAGraph` Full Layer (`M=32, D=1024`, `4` nodes, `0 B` replay allocs):** **0-bit exact** for both `mHC` and `mHC-lite` (`combined_sha256 = c2b11460f70fffb55e1528b244a3e51cf1d513eec375b736bbe05b0941143c1f`).
- **64-Layer GPU FP32 Conservation ($\sigma = 4.0$):** `mHC` ($t=20$) drifts to `2.14e-02` composite DS error (`3.92e-02` max layer), whereas `mHC-lite` (24-perm BvN) holds **`1.56e-07`** (**`137,000×` tighter conservation**, `1.0000001` spectral norm).

### 2. Matrix-Only Projection Microbenchmark (Single `CUDAGraph`, `flush_l2_mb=64`)

| Tokens `M = B·T` | `mHC` Sinkhorn-20 | `mHC-lite` 24-Perm BvN | Speedup (`lite / mHC`) |
|---:|---:|---:|---:|
| `1` | `7.17 µs` | **`2.05 µs`** | **`3.50×`** |
| `16` | `7.17 µs` | **`2.05 µs`** | **`3.50×`** |
| `128` | `7.17 µs` | **`2.56 µs`** | **`2.80×`** |
| `1,024` | `8.19 µs` | **`2.56 µs`** | **`3.20×`** |
| `4,096` | `16.38 µs` | **`3.07 µs`** | **`5.33×`** |

### 3. Fused BF16 Stream-Mix Forward & Analytic Backward Head-to-Head (`flush_l2_mb=64`)

| Shape `(M, D)` | FWD `mHC` | FWD `mHC-lite` (BW) | FWD Speedup | BWD `mHC` | BWD `mHC-lite` | BWD Speedup |
|---|---:|---:|---:|---:|---:|---:|
| `M=1, D=2048` | `8.19 µs` | **`2.56 µs`** (`14.4 GB/s`) | **`3.20×`** | `16.90 µs` | **`5.63 µs`** | **`3.00×`** |
| `M=128, D=2048` | `10.24 µs` | **`5.12 µs`** (`924.4 GB/s`) | **`2.00×`** | `19.97 µs` | **`8.70 µs`** | **`2.30×`** |
| `M=1024, D=2048` | `59.39 µs` | **`55.30 µs`** (`684.7 GB/s`) | **`1.07×`** | `122.88 µs` | **`81.92 µs`** | **`1.50×`** |
| `M=4096, D=2048` | `208.90 µs` | **`204.80 µs`** (`739.5 GB/s`) | **`1.02×`** | `413.70 µs` | **`311.30 µs`** | **`1.33×`** |
| `M=1, D=4096` | `8.19 µs` | **`2.56 µs`** (`28.8 GB/s`) | **`3.20×`** | `18.94 µs` | **`7.68 µs`** | **`2.47×`** |
| `M=128, D=4096` | `13.31 µs` | **`8.19 µs`** (`1,154.0 GB/s`) | **`1.63×`** | `24.58 µs` | **`12.80 µs`** | **`1.92×`** |
| `M=4096, D=4096` | `415.74 µs` | **`411.65 µs`** (`734.7 GB/s`) | **`1.01×`** | `641.02 µs` | **`622.59 µs`** | **`1.03×`** |
| `M=1, D=7168` | `7.68 µs` | **`2.56 µs`** (`50.4 GB/s`) | **`3.00×`** | `21.50 µs` | **`10.24 µs`** | **`2.10×`** |
| `M=4096, D=7168` | `718.85 µs` | **`712.70 µs`** (`742.2 GB/s`) | **`1.01×`** | `1,093.63 µs` | **`1,075.20 µs`** | **`1.02×`** |

---

## Files

- [`ptx_mhc.py`](./ptx_mhc.py) — All 8 pure-PTX 8.8/9.5 `0 B`-spill kernel generators, `compile_all_kernels` static preflight + `fence_lint` verifier, and `CUDAGraph`-safe GPU launch wrappers.
- [`oracle.py`](./oracle.py) — Independent pure-NumPy `float64` reference for mHC ($t_{\max}=20$) and mHC-lite (24-perm BvN), doubly-stochastic error metric, spectral-norm gain bound, central finite-difference `gradcheck`, and 64-layer residual stability study.
- [`bench.py`](./bench.py) — Local Blackwell RTX 5070 Ti GPU verification + single-`CUDAGraph` latency & HBM bandwidth head-to-head across $B \cdot T \in \{1, 16, 128, 1024, 4096\} \times D \in \{2048, 4096, 7168\}$ + 64-layer stability benchmark.
- [`run_modal.py`](./run_modal.py) — Three-stage air-gapped portable `sm_100f` Modal B200/B300 runner (`--build-only` / `--local-dry-run` / `--run --gpus B200 B300 --max-usd 0.35`) with cross-card `B200 == B300` SHA-256 bit-exact parity.
- [`tests/test_mhc_cpu.py`](./tests/test_mhc_cpu.py) — Full CPU static preflight, zero-PyTorch / public-API AST audit, `float64` oracle conservation & finite-difference `gradcheck`, 64-layer stability test, and air-gapped offline bundle cache test.

---

## Reproduction Commands

```bash
# 1. Pure-CPU verification & static preflight ($0.00, zero PyTorch, no GPU required):
SLEEK_DSL_BLOCK=torch /data/agent/sleek/venvs/sleek-dev/bin/python -m pytest -q tests/test_mhc_cpu.py

# 2. Pure-CPU 64-layer stability & preflight JSON report ($0.00):
SLEEK_DSL_BLOCK=torch /data/agent/sleek/venvs/sleek-dev/bin/python bench.py --cpu-stability-only --out results_cpu.json

# 3. Local Blackwell RTX 5070 Ti single-CUDAGraph benchmark (gate via gpu_gate.py):
SLEEK_DSL_BLOCK=torch /data/agent/sleek/venvs/sleek-dev/bin/python bench.py

# 4. Air-gapped Modal B200 & B300 workflow (single container per GPU, hard USD cap):
SLEEK_DSL_BLOCK=torch /data/agent/sleek/venvs/sleek-dev/bin/python run_modal.py --build-only
SLEEK_DSL_BLOCK=torch /data/agent/sleek/venvs/sleek-dev/bin/python run_modal.py --local-dry-run
/data/agent/sleek/venvs/sleek-remote/bin/python run_modal.py --run --gpus B200 B300 --max-usd 0.35
```
