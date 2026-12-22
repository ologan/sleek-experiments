# Clean-Room Blackwell `cuEquivariance` Ops Suite on Sleek

Standalone, clean-room implementations of NVIDIA `cuEquivariance` / AlphaFold3 / Boltz-1 / MACE primitives on NVIDIA Blackwell (`sm_120a`, `sm_100f`, `sm_103f`), built **strictly on Sleek's public Layer-2 & Layer-5 APIs** (`sleek.ptx`, `sleek.compile`, `sleek.dsl`, `sleek.dsl.attention.AttentionVariant`, `sleek.cuda` — **zero** private `sleek._*` imports and **zero** PyTorch dependency in core `sleek_equivariance`).

> Companion to [`../triangle-attention/`](../triangle-attention/) (which implements `cuequivariance_torch.triangle_attention` in ~25 lines on top of `sleek.compile(AttentionVariant(...))`).

## Operations Included (`sleek_equivariance`)

All four operations provide exact analytic backward passes, **`0 B` local-memory stack spills** across `sm_120a`, `sm_100f`, and `sm_103f`, bit-exact determinism, and `CUDAGraph` compatibility:

1. **Real Spherical Harmonics (`spherical_harmonics` / `spherical_harmonics_backward`):** fused register-only $Y_\ell^m$ evaluation for $\ell_{\max} \in \{0, 1, 2, 3, 4\}$ (up to 25 components), `component` & `integral` normalisations, zero-vector safe.
2. **Sparse Clebsch-Gordan Tensor Products (`SegmentedTensorProduct`, `ChannelWiseTensorProduct`, `o3_clebsch_gordan`):** clean-room $SO(3)$ Clebsch-Gordan compiler generating zero-spill forward and backward PTX kernels without materialising dense `[N, C, L1, L2]` outer products, with pure-CPU multi-target preflight (`tp.inspect(...)` / `sleek.explain(tp)`).
3. **Triangle Multiplicative Update (`triangle_multiplicative_update` / `triangle_multiplicative_update_backward`):** outgoing and incoming fused Blackwell Tensor Core (`mma.sync.aligned.m16n8k16`) pair contractions (`BF16`) with analytic backward.
4. **Attention with Pair Bias (`attention_pair_bias` / `attention_pair_bias_backward`):** AlphaFold3 / Boltz-1 zero-copy 5-D $M$-replica diffusion broadcast sharing one unexpanded `[B, 1, H, N, N]` pair bias across all $M$ replicas via core `sleek.compile(AttentionVariant(..., score_bias=True, score_bias_grad=True))`, avoiding $(M - 1)\times$ pair-bias expansion VRAM.

Optional PyTorch drop-in bindings (`torch.library.custom_op` + `register_fake` + `register_autograd` for `loss.backward()` and `torch.compile(fullgraph=True)`) live in `sleek_equivariance.torch_ops` and are loaded only when explicitly imported.

## Requirements

- `ologan-sleek >= 0.1.4` (`sleek.ptx` public Layer-2 runtime + `sleek.compile(AttentionVariant(...))`).
- PyTorch is optional and only required for `sleek_equivariance.torch_ops` and PyTorch A/B parity tests.

## Quick Start & Verification

```bash
# 1. Pure-CPU multi-target zero-spill preflight across sm_120a, sm_100f, sm_103f ($0.00, zero PyTorch)
SLEEK_DSL_BLOCK=torch python run.py --cpu-only

# 2. Local Blackwell GPU CUDAGraph timings (zero PyTorch)
SLEEK_DSL_BLOCK=torch python run.py --json-out results_rtx5070ti.json

# 3. Full torch-free test suite (incl. AST check enforcing zero private sleek._* imports)
SLEEK_DSL_BLOCK=torch pytest -q test_cuequivariance.py

# 4. Full PyTorch autograd + torch.compile(fullgraph=True) parity suite
pytest -q test_cuequivariance.py
```

## Measured Reference Numbers (3-GPU Standalone Verification)

All numbers below were measured on the standalone `sleek_equivariance` suite built strictly on public `sleek.ptx` + `sleek.compile` APIs (`0` private `sleek._*` imports, `0 B` spills):

| Operation | RTX 5070 Ti (`sm_120a`) | NVIDIA B200 (`sm_100f`) | NVIDIA B300 (`sm_103f`) |
|---|---:|---:|---:|
| `spherical_harmonics [65536, 3 → 25]` (`l_max=4`, `CUDAGraph`) | `34.82 µs` | **`14.37 µs`** | **`14.34 µs`** |
| `ChannelWiseTensorProduct [8192, 64, 9 → 9]` (`CUDAGraph`) | `116.74 µs` | **`40.99 µs`** | **`38.91 µs`** |
| `triangle_multiplicative_update [1, 128, 128, 64]` (outgoing) | `954.66 µs` | **`415.74 µs`** | **`417.06 µs`** |

- Full raw JSON receipts: [`results_rtx5070ti.json`](results_rtx5070ti.json), [`results_modal_b200.json`](results_modal_b200.json), [`results_modal_b300.json`](results_modal_b300.json).

## Licence

BSD 3-Clause — see [`../LICENSE`](../LICENSE).
