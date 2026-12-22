# Sleek Experiments

Reproducible GPU kernel and workload experiments built on [Sleek](https://github.com/ologan/sleek)
(`ologan-sleek`), verified end-to-end across desktop Blackwell (`sm_120a`, GeForce RTX 5070 Ti 16 GB)
and data-centre Blackwell (`sm_100f` / `sm_103f`, NVIDIA B200 and B300).

## Experiments

| Directory | Description | Targets verified |
|---|---|---|
| [`triangle-attention/`](triangle-attention/) | Zero-copy 5-D Triangle Attention (`cuequivariance_torch.triangle_attention` semantics) with zero-copy 5-D `score_bias`, zero-copy 5-D `key_mask`, fused FP32 L2 `dBias` backward, 16 GB OOM-boundary proof vs PyTorch SDPA, and live B200/B300 verification for pennies. | `sm_120a`, `sm_100f` (B200 & B300) |
| [`cuequivariance/`](cuequivariance/) | Complete clean-room Blackwell `cuEquivariance` / AlphaFold3 / Boltz-1 / MACE ops suite (`spherical_harmonics`, sparse Clebsch-Gordan `SegmentedTensorProduct` / `ChannelWiseTensorProduct`, fused TC `triangle_multiplicative_update`, and zero-copy 5-D `attention_pair_bias`, fwd + analytic bwd + optional `torch.compile(fullgraph=True)` bindings) built strictly on public `sleek.ptx` + `sleek.compile` APIs. | `sm_120a`, `sm_100f` (B200), `sm_103f` (B300 — [`results_modal_b300.json`](cuequivariance/results_modal_b300.json)) |
| [`zipsr-adamw/`](zipsr-adamw/) | 4-bit ZipSR-AdamW & ZE-EDEN (`1.0625 B/param`, `11.3x` less optimizer state) built on public `sleek.quant`, `sleek.ptx`, and `StaticArenaOptimizer` APIs: 6-way causal Transformer convergence sweep, sub-ULP BF16 stagnation elimination, `125M`–`1B` 16 GB VRAM budgets, and live B200/B300 hardware `cvt.rs.bf16x2.f32` vs software SR benchmarks. | `sm_120a`, `sm_100a`/`sm_100f` (B200), `sm_103a`/`sm_103f` (B300) |
| [`atg-lab/`](atg-lab/) | Open holiday learning lab for **Arithmetic Tensor Geometry** & neural networks: 2D wire-cost geometry (MST vs. Fermat-Torricelli Steiner vs. half-perimeter `3/2`), SwiGLU as a local restriction of `<d_ff>` (exact Khatri-Rao spectra + optional `.safetensors` weights), Two-Error (`Euclidean + 2^k`) & dyadic precision grids, attention routing, `OPEN_QUESTIONS.md`, and an offline interactive HTML+Canvas `explorer.html`. | CPU (NumPy only) + optional `sm_120a`/`sm_100f` Sleek GPU |
| [`deepseek-v3-block/`](deepseek-v3-block/) | Zero-PyTorch **DeepSeek-V3/R1 Blackwell Transformer Block** composing `sleek.mla` (`21.33×` / `85.33×` KV compression), `sleek.blockwise_fp8` (dense + ragged MoE grouped GEMM + shared expert), `sleek.attention` FP8 `E4M3` FA4 prefill (`bf16_diagonal_band=True`), and 6 pure-PTX 8.8 `0 B`-spill helpers (RMSNorm, SwiGLU, residual add, paged MLA append, single-CTA GPU sigmoid Top-K CSR router, atomic-free scatter-combine) captured into one single 27-node `CUDAGraph` with 3-way `RTX 5070 Ti == B200 == B300` bit-exact decode parity. | `sm_120a`, `sm_100f` (B200 & B300, 4/4 bit-exact) |
| [`looped-transformer/`](looped-transformer/) | Zero-PyTorch **Blackwell Looped Transformer** suite: native `ByteDance/Ouro-1.4B`/`2.6B` (`head_dim=128`), Huginn-style `WHILE` recursive core (`K=1..64`), Looped-MLA KV collapse, Mixture-of-Recursions (MoR) per-token early-exit compaction inside a single `CUDAGraph`, 64-step cross-card Lyapunov parity, and Blackwell L2 persistence cliff sweep. | CPU preflight & `sm_120a` / `sm_100f` (Round 102) |
| [`mhc-vs-mhc-lite/`](mhc-vs-mhc-lite/) | Pure-PTX `0 B`-spill Blackwell head-to-head of DeepSeek **Manifold-Constrained Hyper-Connections (`mHC`)** (Sinkhorn-Knopp) vs. exact 24-permutation Birkhoff–von Neumann **`mHC-lite`** (latency, numerical conservation, and single-`CUDAGraph` replay). | CPU preflight & `sm_120a` / `sm_100f` (Round 102) |
| [`ptx-verifier-crosscheck/`](ptx-verifier-crosscheck/) | Offline **Multi-Verifier PTX Cross-Check** feeding Sleek's `sm_100f`/`sm_120a` PTX into independent open-source PTX provers (`TensorLean`, `SentryWard`, Meta `lean_kernel_verify`, `Volta`) and auditing external TorchInductor/Helion/KernelBench PTX with `sleek-ptx` Rules 1–25. | CPU (zero GPU, Round 102) |
| [`kl0-rlvr-blackwell/`](kl0-rlvr-blackwell/) | Native single-engine **`KL = 0` RLVR** (GRPO/DAPO) rollout + training benchmark on Blackwell with batch-invariant kernels, chunked `linear_rl_loss` (zero `[B, S, V]` logit OOM), `0 µs` shared-slab weight sync, and CUDA 13.5 `GreenContext` isolation. | CPU preflight & `sm_120a` / `sm_100f` (Round 102) |
| [`quartet2-nvfp4-train/`](quartet2-nvfp4-train/) | End-to-end 4-bit zero-PyTorch **Blackwell NVFP4 Pretraining** step uniting online Hadamard/NVFP4 quantization glue, Quartet II MS-EDEN stochastic rounding, format-aware epilogue fusion, and 4-bit `ZipSR-AdamW`. | CPU preflight & `sm_120a` / `sm_100f` (Round 102) |
| [`dit-blackwell/`](dit-blackwell/) | Zero-PyTorch single-`CUDAGraph` **Blackwell Diffusion Transformer** (`Wan2.2`/`FLUX.2`-class `AdaLN-Zero`, 3-D `Interleaved-MRoPE`, sparse `BlockMask` attention, and NVFP4/SVDQuant projections). | CPU preflight & `sm_120a` / `sm_100f` (Round 102) |
| [`megakernel-blackwell/`](megakernel-blackwell/) | Peled-POR-verified SM-level **Persistent Blackwell Decode Megakernel** benchmarked head-to-head against Sleek `CUDAGraph` + PDL pipelines on single-card and datacentre Blackwell. | CPU preflight & `sm_120a` / `sm_100f` (Round 102) |
| [`riemannian-muon/`](riemannian-muon/) | Multi-method **Blackwell Orthogonalised / Riemannian Muon** shootout (`Polar Express`, `Gram Newton-Schulz`, `iMuon`, closed-form Stiefel `Skewon`, and Oblique `Mano`) built on public `sleek.ptx` & `muon_arena` primitives. | CPU preflight & `sm_120a` / `sm_100f` (Round 102) |
| [`smol-training-playbook/`](smol-training-playbook/) | Zero-PyTorch Blackwell implementation following HuggingFaceTB's **Smol Training Playbook** (`SmolLM3` 3:1 `RoPE:NoPE`, `doc_id` intra-document causal packing, WSD LR schedules, Z-loss, static-slab ablation harness, plus `loop_depth` / TBPTT hooks ready for **Looped SmolLM3**). | CPU preflight & `sm_120a` / `sm_100f` (Round 102) |
| [`tvm-ffi-shim/`](tvm-ffi-shim/) | Standalone BSD-3-Clause Rust outer `apache/tvm-ffi` (`v0.1.x`) C-ABI bridge (`TVMFFIAny` / `TVMFFISafeCallType` / DLPack 1.0+) enforcing Sleek's Schema-3 digest seal, Schema-8 manifest checks, and read-only output guards before dispatching to verified `.so` symbols (zero PTX mutation). | CPU Rust ABI & live mock `.so` tests (Round 102) |

## Requirements

- Core Sleek (`pip install ologan-sleek`) runs with zero PyTorch dependency.
- PyTorch is only needed if you want to run the side-by-side PyTorch SDPA memory/latency comparison.
- Cloud B200/B300 reproduction uses `modal` with a hard dollar budget cap (`--max-usd 0.50`).

## Licence

BSD 3-Clause — see [`LICENSE`](LICENSE).
