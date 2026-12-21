# Sleek Experiments

Reproducible GPU kernel and workload experiments built on [Sleek](https://github.com/ologan/sleek)
(`ologan-sleek`), verified end-to-end across desktop Blackwell (`sm_120a`, GeForce RTX 5070 Ti 16 GB)
and data-centre Blackwell (`sm_100f` / `sm_103f`, NVIDIA B200 and B300).

## Experiments

| Directory | Description | Targets verified |
|---|---|---|
| [`triangle-attention/`](triangle-attention/) | Zero-copy 5-D Triangle Attention (`cuequivariance_torch.triangle_attention` semantics) with zero-copy 5-D `score_bias`, zero-copy 5-D `key_mask`, fused FP32 L2 `dBias` backward, 16 GB OOM-boundary proof vs PyTorch SDPA, and live B200/B300 verification for pennies. | `sm_120a`, `sm_100f` (B200 & B300) |
| [`cuequivariance/`](cuequivariance/) | Complete clean-room Blackwell `cuEquivariance` / AlphaFold3 / Boltz-1 / MACE ops suite (`spherical_harmonics`, sparse Clebsch-Gordan `SegmentedTensorProduct` / `ChannelWiseTensorProduct`, fused TC `triangle_multiplicative_update`, and zero-copy 5-D `attention_pair_bias`, fwd + analytic bwd + optional `torch.compile(fullgraph=True)` bindings) built strictly on public `sleek.ptx` + `sleek.compile` APIs. | `sm_120a`, `sm_100f` (B200), `sm_103f` (CPU preflight) |
| [`zipsr-adamw/`](zipsr-adamw/) | 4-bit ZipSR-AdamW & ZE-EDEN (`1.0625 B/param`, `11.3x` less optimizer state) built on public `sleek.quant`, `sleek.ptx`, and `StaticArenaOptimizer` APIs: 6-way causal Transformer convergence sweep, sub-ULP BF16 stagnation elimination, `125M`–`1B` 16 GB VRAM budgets, and live B200/B300 hardware `cvt.rs.bf16x2.f32` vs software SR benchmarks. | `sm_120a`, `sm_100a`/`sm_100f` (B200), `sm_103a`/`sm_103f` (B300) |
| [`atg-lab/`](atg-lab/) | Open holiday learning lab for **Arithmetic Tensor Geometry** & neural networks: 2D wire-cost geometry (MST vs. Fermat-Torricelli Steiner vs. half-perimeter `3/2`), SwiGLU as a local restriction of `<d_ff>` (exact Khatri-Rao spectra + optional `.safetensors` weights), Two-Error (`Euclidean + 2^k`) & dyadic precision grids, attention routing, `OPEN_QUESTIONS.md`, and an offline interactive HTML+Canvas `explorer.html`. | CPU (NumPy only) + optional `sm_120a`/`sm_100f` Sleek GPU |

## Requirements

- Core Sleek (`pip install ologan-sleek`) runs with zero PyTorch dependency.
- PyTorch is only needed if you want to run the side-by-side PyTorch SDPA memory/latency comparison.
- Cloud B200/B300 reproduction uses `modal` with a hard dollar budget cap (`--max-usd 0.50`).

## Licence

BSD 3-Clause — see [`LICENSE`](LICENSE).
