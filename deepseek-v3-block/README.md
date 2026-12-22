# DeepSeek-V3/R1 Blackwell Transformer Block (Zero PyTorch)

A standalone, 100% PyTorch-free (`SLEEK_DSL_BLOCK=torch` clean) **DeepSeek-V3/R1 Blackwell Transformer Block** composing [Sleek](https://github.com/ologan/sleek)'s public Round 93–96 APIs (`sleek`, `sleek.mla`, `sleek.blockwise_fp8`, `sleek.attention`, `sleek.ptx`, `sleek.cuda`) with six clean-room pure-PTX 8.8 zero-spill helper kernels.

The entire **27-kernel absorbed decode block** executes with **0 dynamic allocations** and **0 host synchronisations**, capturing into **one single `sleek.cuda.CUDAGraph`** that replays with **0-bit parity** even as `kv_lens` mutates in-place on GPU across page boundaries.

## Architecture

- **Absorbed Multi-Head Latent Attention (MLA)**:
  - FP8 `1×128` activation quantization (`sleek.blockwise_fp8.quantize_fp8_1x128`) + FP8 `128×128` blockwise GEMMs (`fp8_blockwise_gemm`) for `Q_nope`, `Q_pe`, compressed latent `c_kv`, and decoupled `k_pe` (padded to `128` columns; zero-padding preserves exact block scales).
  - Pure-PTX `mla_append_kv_ptx` appends `(c_kv, k_pe)` directly into paged `MLACache` at logical slot `pos = kv_lens[b] - 1` with **zero host sync**.
  - Absorbed `sleek.mla.mla_paged_decode` attends directly in compressed latent space (`D_latent = 512`, `D_rope = 64` -> `576` BF16 elements/token): **`21.33×`** KV-cache compression for `v3_layer` (`H=32, D_qk=192`: `72.0 MiB` vs `1,536.0 MiB` at `B=32, L=2048`), scaling to **`85.33×`** for full DeepSeek-V3 (`H=128, D_qk=192`) or **`56.89×`** vs `D=128` MHA.
- **FP8 Blockwise MoE + Shared Dense Expert**:
  - Single-CTA pure-PTX `moe_topk_route_and_csr_ptx` computes FP32 router logits, selects deterministic strict-`>` Top-K on raw logits (preventing FP32 sigmoid saturation ties, with lowest-expert-index tie-breaking), applies DeepSeek-V3 sigmoid normalisation (`sum = 1.0`), and performs deterministic counting sort into CSR `expert_offsets[E+1]`, `sorted_token_idx[M*top_k]`, `sorted_weights[M*top_k]`, and inverse map `tok_to_sorted[M*top_k]`.
  - Coalesced `gather_rows_bf16_ptx` gathers routed tokens; `fp8_blockwise_grouped_gemm` runs Gate & Up -> pure-PTX `swiglu_bf16_ptx` -> Down across all `E` experts (including empty experts with 0 tokens).
  - Shared dense expert runs `fp8_blockwise_gemm` Gate & Up -> SwiGLU -> Down in parallel structure.
  - Pure-PTX `moe_scatter_combine_bf16_ptx` gathers and accumulates weighted routed expert outputs + shared expert + pre-FFN residual with **zero float atomics** (**0-bit deterministic**).
- **FP8 `E4M3` FlashAttention-4 Prefill**:
  - `DeepSeekV3Block.forward_prefill_fp8_attn` invokes `sleek.attention(..., precision="fp8_e4m3", v_scale_granularity="per_block", bf16_diagonal_band=True)` (automatically using Round 96's `kv_stages=2` 2-CTA/SM default on B200/B300) with verified **0-bit causal isolation**.

## Quickstart

Requires `ologan-sleek >= 0.2.0` (or the Sleek `dev` branch; `SLEEK_DSL_BLOCK=torch` clean — zero PyTorch dependency).

```bash
# 1. Pure-CPU 0 B-spill + fence_lint + float64 oracle tests ($0.00, no GPU):
SLEEK_DSL_BLOCK=torch pytest -q test_deepseek_v3_block.py -m "not gpu"

# 2. Live local Blackwell GPU tests (RTX 5070 Ti / sm_120a):
SLEEK_DSL_BLOCK=torch pytest -q test_deepseek_v3_block.py -m gpu

# 3. Local RTX 5070 Ti full benchmark & accuracy report -> results_rtx5070ti.json:
SLEEK_DSL_BLOCK=torch python bench_deepseek_v3_block.py

# 4. Modal B200 & B300 workflow — Stage 1: CPU precompile 23 portable sm_100f cubins ($0.00):
SLEEK_DSL_BLOCK=torch python run_modal_b200_b300.py --build-only

# 5. Modal B200 & B300 workflow — Stage 2: Local RTX 5070 Ti offline smoke (proves 100% cache hit):
SLEEK_DSL_BLOCK=torch python run_modal_b200_b300.py --local-dry-run

# 6. Modal B200 & B300 workflow — Stage 3: Live B200 & B300 verification (hard $0.35 cap):
python run_modal_b200_b300.py --run --gpus B200 B300 --max-usd 0.35
```

---

## Verified Results

### 1. Pure-PTX 8.8 Helper Preflight (`0 B` Spills & `fence_lint` Clean Across Blackwell Targets)

Every helper kernel compiles with `sleek.ptx.compile_ptx_to_cubin(..., allow_spill=False, lint=True)` across `sm_120a`, `sm_100f`, and `sm_103f` (`0 B` stack, `0` spill loads/stores, `0` fence-lint diagnostics). Core Sleek async kernels (`fp8_blockwise_tcgen05` `ab_stages in {4, 6}`, `fp8_attn_tcgen05` `kv_stages=2`) pass `sleek_ptx.verdict == "pass"` with `0 B` spills.

| Kernel | `sm_120a` regs / stack | `sm_100f` regs / stack | `sm_103f` regs / stack | Static SMEM |
|---|---:|---:|---:|---:|
| `rms_norm_bf16` | `20` / `0 B` | `20` / `0 B` | `20` / `0 B` | `32 B` |
| `swiglu_bf16` | `17` / `0 B` | `16` / `0 B` | `16` / `0 B` | `0 B` |
| `residual_add_bf16` | `14` / `0 B` | `14` / `0 B` | `14` / `0 B` | `0 B` |
| `moe_topk_route_and_csr` | `32` / `0 B` | `32` / `0 B` | `32` / `0 B` | `12,288 B` |
| `gather_rows_bf16` | `16` / `0 B` | `16` / `0 B` | `16` / `0 B` | `0 B` |
| `moe_scatter_combine_bf16` | `20` / `0 B` | `20` / `0 B` | `20` / `0 B` | `0 B` |
| `mla_append_kv` (`dl128_dr32_bs16`) | `20` / `0 B` | `18` / `0 B` | `18` / `0 B` | `0 B` |
| `mla_append_kv` (`dl512_dr64_bs16`) | `24` / `0 B` | `24` / `0 B` | `24` / `0 B` | `0 B` |

Air-gapped portable `sm_100f` bundle (`--build-only` on CPU, `$0.00`): **23 cubins**, **`547.3 KiB`**, all `0 B` spills.

### 2. Cross-GPU Numerical Verification & 0-Bit Parity (RTX 5070 Ti, B200, B300 — CUDA `13.5`, Zero PyTorch)

From [`results_rtx5070ti.json`](results_rtx5070ti.json), [`results_modal_b200.json`](results_modal_b200.json), and [`results_modal_b300.json`](results_modal_b300.json) (`torch_imported: false`, `SLEEK_PTX_OFFLINE=1` on B200 & B300):

| Check | Result | Cross-Card SHA-256 Digest & Details |
|---|---:|---|
| `mini` Decode vs Float64 Oracle (`B=4, L=64`) | **PASS** | `rel_l2 = 0.018371`, `max_abs = 0.06416`, 27-node `CUDAGraph` `0 B` allocs — **3-way bit-exact (`RTX 5070 Ti == B200 == B300`)**: `97cb51c4efe5938d...` |
| `mini` Decode vs Float64 Oracle (`B=16, L=64`) | **PASS** | `rel_l2 = 0.017974`, `max_abs = 0.05957`, 27-node `CUDAGraph` `0 B` allocs — **3-way bit-exact (`RTX 5070 Ti == B200 == B300`)**: `6ce243f6cd17d0e4...` |
| Single-`CUDAGraph` 5× In-Place `kv_lens` Mutation | **PASS** | 5/5 steps 0-bit eager parity crossing page boundary (`32 -> 37`), `0 B` allocs — **3-way bit-exact (`RTX 5070 Ti == B200 == B300`)**: `2f5fcf497a723f82...` |
| FP8 `E4M3` FA4 Prefill (`bf16_diagonal_band=True`) | **PASS** | Exact 0-bit causal isolation (`v_bf16`/`v_scale`/`v_fp8` future perturbation) — **bit-exact `B200 == B300`**: `a28c7c11f3afe899...` (`kv_block=128`; RTX 5070 Ti `kv_block=64`) |
| Combined Portable `sm_100f` Digest (`B200 == B300`) | **PASS** | Zero-recompile portable `sm_100f` cubin bundle **4/4 bit-exact** (`combined_sha256 = d5f713f0b2bb01ef...`) |

### 3. Three-GPU Benchmarks (`v3_layer` Preset, `171.42 MiB` FP8 Weights)

Preset: `hidden_size=2048, num_heads=32, kv_lora_rank=512, qk_rope_head_dim=64, num_experts=16, top_k=4, moe_intermediate=1024, shared_intermediate=1024, block_size=16` (`21.33×` KV-cache compression vs `H=32, D_qk=192` MHA; `85.33×` at full DeepSeek-V3 `H=128`).

#### Local GeForce RTX 5070 Ti (`sm_120a`, `15.5 GiB`, `flush_l2_mb=64`, 27 Captured Graph Nodes)

| Batch (`B`) | Seq Len (`L`) | Eager Wall (`µs`) | Single-`CUDAGraph` Wall (`µs`) | Graph Speedup | L2-Flushed Full GPU (`µs`) | MLA Decode (`µs`) | MoE FP8 FFN (`µs`) | Shared Expert (`µs`) | MLA Cache (`MiB`) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `1` | `512` | `1,102.63` | **`663.45`** | **`1.66×`** | `663.55` | `40.96` | `366.59` | `47.10` | `0.58` |
| `1` | `2048` | `1,095.74` | **`765.96`** | **`1.43×`** | `768.00` | `145.41` | `368.64` | `47.10` | `2.27` |
| `8` | `512` | `1,090.77` | **`765.01`** | **`1.43×`** | `763.90` | `59.39` | `454.66` | `47.10` | `4.64` |
| `8` | `2048` | `1,154.56` | **`908.56`** | **`1.27×`** | `909.31` | `200.70` | `454.66` | `47.10` | `18.14` |
| `32` | `512` | `1,609.11` | **`1,355.86`** | **`1.19×`** | `1,363.97` | `186.37` | `942.08` | `47.10` | `18.56` |
| `32` | `2048` | `2,162.49` | **`1,914.90`** | **`1.13×`** | `1,902.59` | `731.14` | `944.13` | `47.10` | `72.56` |

#### Data-Centre Blackwell: NVIDIA B200 (`sm_100`) & B300 SXM6 AC (`sm_103`) — Portable `sm_100f` Air-Gapped (`flush_l2_mb=128`)

| Batch (`B`) | Seq Len (`L`) | B200 Graph Wall (`µs`) | B300 Graph Wall (`µs`) | B300 Tok/s | B200 MLA (`µs`) | B300 MLA (`µs`) | B200 MoE (`µs`) | B300 MoE (`µs`) | B300 Shared (`µs`) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `1` | `512` | **`567.91`** | `766.15` | `1,305` | `55.30` | `53.25` | `512.00` | `501.79` | `55.33` |
| `1` | `2048` | **`702.82`** | `951.31` | `1,051` | `190.46` | `184.32` | `510.18` | `501.79` | `55.33` |
| `8` | `512` | `895.46` | **`863.45`** | `9,265` | `59.62` | `57.34` | `549.09` | `536.61` | `55.30` |
| `8` | `2048` | `1,047.54` | **`1,010.40`** | `7,918` | `212.99` | `204.83` | `550.78` | `536.61` | `55.33` |
| `32` | `512` | `1,525.07` | **`1,479.51`** | **`21,629`** | `116.61` | **`110.59`** | `1,140.70` | `1,114.14` | `57.38` |
| `32` | `2048` | `1,841.53` | **`1,782.49`** | **`17,952`** | `424.03` | **`411.65`** | `1,140.74` | `1,113.98` | `57.38` |

> **Engineering insight (small-M MoE decode on B200/B300):** At `B=32, L=2048`, absorbed MLA decode accelerates **`1.78×`** from RTX 5070 Ti (`731.1 µs`) to B300 (`411.7 µs`). Meanwhile, `moe_fp8_ffn` takes `~1,114 µs` because `B=32, top_k=4, E=16` gives only ~8 tokens per expert (`K=2048, N=1024`), where 2-CTA `tcgen05` `256×256` tiles under-fill B200/B300's 148–160 SMs (and `ab_stages=4` vs `ab_stages=6` match within `0.2%`: `1,785.7` vs `1,781.9 µs` at `B=32, L=2048`, and `2,199.6` vs `2,199.6 µs` at `B=64, L=512` on B300). Memory-bound low-M decode GEMMs motivate dedicated **Split-K Blackwell GEMMs** (splitting `K` across SMs with hardware TMA reduce-store or deterministic partial reduction).

#### FP8 `E4M3` FA4 Prefill (`4 × 32 × 4096 × 128`, Causal, `per_block` V-Scale, `bf16_diagonal_band=True`)

| Device | Target | Median Latency (`µs`) | Causal Throughput | Speedup vs RTX 5070 Ti |
|---|---|---:|---:|---:|
| GeForce RTX 5070 Ti (`15.5 GiB`) | `sm_120a` | `7,289.86` | `75.41 TFLOPS` | `1.00×` |
| NVIDIA B200 (`178.4 GiB`, `kv_stages=2`) | `sm_100f` | `3,436.58` | **`159.97 TFLOPS`** | **`2.12×`** |
| NVIDIA B300 SXM6 AC (`267.7 GiB`, `kv_stages=2`) | `sm_100f` | **`3,325.95`** | **`165.29 TFLOPS`** | **`2.19×`** |

### 4. Modal Cloud Cost Summary

Both datacenter runs executed strictly air-gapped (`SLEEK_PTX_OFFLINE=1`, `SLEEK_DSL_BLOCK=torch`, zero remote compilation) from the same precompiled `547.3 KiB` `sm_100f` cubin bundle:
- **B200:** `48.27 s` wall (`13.85 s` worker) × `$0.0021/s` = **`$0.1014`**
- **B300:** `16.93 s` wall (`9.39 s` worker) × `$0.0025/s` = **`$0.0423`**
- **Total cloud verification cost (both cards):** **`$0.1437`**

## Licence

BSD 3-Clause — see [`../LICENSE`](../LICENSE).
