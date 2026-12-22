# H-Net Smol (`sleek-experiments/hnet-smol`)

A clean-room, **100% PyTorch-free** NVIDIA Blackwell implementation of **H-Net Smol** (Track 4 of Round 103), directly inspired by Cartesia's *From Tokens to Bytes* Parts 1 & 2 and HuggingFaceTB's *Smol Training Playbook*. Wraps SmolLM3's `3:1 RoPE:NoPE` GQA Transformer inside 1-stage and 2-stage byte-level **Dynamic Chunking** hierarchies, and freezes the executable **Round 104 Contract ([`SHARED_INTERFACE.md`](SHARED_INTERFACE.md))** preparing cleanly for **Looped H-Net Smol** (`2-D Adaptive Byte-Level Compute`).

> **Hard Engineering Invariants:** `SLEEK_DSL_BLOCK=torch` clean, zero `torch` imports, zero private `sleek._*` imports, hermetic sibling module bridge (zero `sys.modules["config"]` / `["model"]` shadowing), native Track 1 `ag.AdamW(..., param_lr_scales=..., param_wd_scales=...)`, and verified Round 104 drop-in interop with Track 2's `LoopedSmolCore(loop_depth=2)`.

---

## 1. Architecture Overview & Pluggable Round 104 Core

H-Net Smol replaces SmolLM3's fixed BPE tokenizer (`128,256 × 2,048 = 262.7M` embedding parameters at 3B scale — **8.54% of the entire model!**) with end-to-end learned byte-level Dynamic Chunking (`vocab_size = 256`), reallocating a fraction of the freed embedding budget into $O(L)$ Mamba-2 byte stages while running SmolLM3's `3:1 RoPE:NoPE` core only on learned semantic chunks:

```text
1-Stage H-Net Smol (hnet1_smol: m4 - Smol(3:1 RoPE:NoPE) - m4, N = 6, LR x [2.0, 1.0]):
  Raw UTF-8 Bytes [B, L_byte]
    └─ ByteEmbed (256 x D0)
       └─ Enc0 (4x Mamba-2 SSD) ─┬─ Router0 (W_q=W_k=I, cos-dissim, ratio loss N=6)
                                 │    └─ ChunkLayer (prefix_chunk_indices -> gather_rows -> pad D0->D_main)
                                 │         └─ CoreBlockProtocol [B, M_cap, D_main]
                                 │              • Round 103: DenseSmolCore / SmolDynamicDocCore (3:1 RoPE:NoPE, 4:1 GQA)
                                 │              • Round 104: LoopedSmolCore(r, Huginn + Ouro MoR) — drop-in verified!
                                 │    └─ DeChunkLayer (slice -> gated_ema_scan -> segment_broadcast -> STE(c_t))
                                 └─ + residual_proj(x_enc) -> RMSNorm
       └─ Dec0 (4x Mamba-2 SSD) -> FinalNorm -> LMHead [B, L_byte, 256]

2-Stage H-Net Smol (hnet2_smol: m4 - [m1 - Smol(3:1 RoPE:NoPE) - m1] - m4, N = [3, 3] -> 9x, LR x [3.0, 1.7, 0.9]):
  Stage 0 (D0, m4/m4, N=3) recursively wraps Stage 1 (D1, m1/m1, N=3) wrapping CoreBlockProtocol (D_main).
```

### 4 Controlled Playbook Baselines Across 5 Scales

| Variant | Input / Vocab | Dynamic Chunking | Main Network | Scales Supported |
|---|---|---|---|---|
| `bpe_smol` | Pure-Python `ByteLevelBPE` (`V=384..128,256`) | None | `3:1 RoPE:NoPE` GQA Smol | `tiny_ci`, `gpu_smoke`, `proxy_135m`, `proxy_360m`, `smollm3_3b` |
| `byte_smol` | Raw UTF-8 (`V=256`) | None (exposes raw $O(L_{\text{byte}}^2)$ bottleneck) | `3:1 RoPE:NoPE` GQA Smol | `tiny_ci`, `gpu_smoke`, `proxy_135m`, `proxy_360m`, `smollm3_3b` |
| `hnet1_smol` | Raw UTF-8 (`V=256`) | 1-stage `m4/m4`, $N=6$, LR `× [2.0, 1.0]` | `3:1 RoPE:NoPE` GQA Smol | `tiny_ci`, `gpu_smoke`, `proxy_135m`, `proxy_360m`, `smollm3_3b` |
| `hnet2_smol` | Raw UTF-8 (`V=256`) | 2-stage `m4/m4 + m1/m1`, $N=[3, 3] \to 9\times$, LR `× [3.0, 1.7, 0.9]` | `3:1 RoPE:NoPE` GQA Smol | `tiny_ci`, `gpu_smoke`, `proxy_135m`, `proxy_360m`, `smollm3_3b` |

---

## 2. File Map

| File | Responsibility |
|---|---|
| [`config.py`](config.py) | `Mamba2StageSpec`, `HNetSmolConfig`, all 20 presets (4 variants × 5 scales), exact parameter & `embedding_reallocation_report()` accounting |
| [`model.py`](model.py) | Hermetic sibling loader (`looped-smol` + `hnet-repro`, zero `sys.modules["config"]` collision), `SmolDynamicDocCore`, `SmolCoreHNetAdapter`, unified `HNetSmolModel`, `build_looped_smol_core`, native `ag.AdamW`, `$0.00` CPU `plan_vram_matrix(...)` |
| [`benchmark_suite.py`](benchmark_suite.py) | Deterministic 4-domain UTF-8 corpus (English + Python + Multilingual UTF-8 + DNA), lossless pure-Python `ByteLevelBPE`, exact Cartesia apples-to-apples BPB normalization, 4-way Playbook benchmark (`--cpu-demo` / `--gpu`) |
| [`eval_perturbations.py`](eval_perturbations.py) | Cartesia Part 2 robustness suite across 5 regimes (`clean`, `typos_10pct`, `casing`, `whitespace_indent`, `multilingual_utf8`), exact BPE token-fragmentation blowup & per-model $\Delta\text{BPB}$ |
| [`SHARED_INTERFACE.md`](SHARED_INTERFACE.md) | Frozen Round 104 architectural contract for `LoopedHNetSmol` (2-D adaptive byte compute, flat CUDA 13.5 `IF` + `WHILE` decode, compounded $N \times r \times \text{GQA/MLA}$ KV collapse, 4-baseline ablation matrix) |
| [`tests/test_hnet_smol_cpu.py`](tests/test_hnet_smol_cpu.py) | Comprehensive `$0.00` CPU preflight & Round 104 interop pytest suite (`SLEEK_DSL_BLOCK=torch`) |

---

## 3. `$0.00` CPU Static-Slab VRAM & Embedding-Reallocation Matrix (`ag.Trainer.plan_memory`)

Verified symbolically on CPU (`SLEEK_DSL_BLOCK=torch`, `BS=1`, `BF16`, B200 192 GB / B300 288 GB, `checkpoint_main_layers=True`, `0 B` CPU allocation).

### SmolLM3-3B Embedding Reallocation Summary

At canonical **SmolLM3-3B** geometry (`D=2048, 36L = 9×[R,R,R,N], 16Q/4KV 4:1 GQA, head_dim=128, I=11008`):
- **`bpe_smol_3b`** spends **`262.67M` parameters (8.54% of 3.075B)** solely on the `128,256 × 2,048` BPE embedding table.
- **`hnet1_smol_3b`** frees **`262.14M`** embedding parameters, reallocating just **`54.89M`** into the `m4` Mamba-2 byte encoder/decoder + DC router/dechunk — still **`207.26M` smaller** than BPE SmolLM3-3B (equivalent to `+2.65` extra 3B SmolLM3 layers!).
- **`hnet2_smol_3b`** reallocates **`90.85M`** into the full 2-stage `m4 - [m1 - · - m1] - m4` hierarchy — still **`171.29M` smaller** than BPE SmolLM3-3B (`+2.19` extra 3B layers of headroom!).

### Full Scale & Optimizer Comparison (B200, `BS=1`, `BF16`)

| Preset / Scenario | Seq (`L_in -> M_main`) | Total Params | Embed Params | H-Net Stages | Optimizer | Static Slab (Saved %) | Opt State | Total VRAM | Fits B200/B300 |
|---|---|---:|---:|---:|---|---:|---:|---:|:---:|
| `bpe_smol_proxy_135m` | `2048 -> 2048` | `141.60M` | `28.31M` | `0.00M` | `adamw` / `adamw_sr` | `0.144 GB (98.1%)` | `1.70 / 1.13 GB` | `2.69 / 2.13 GB` | Yes |
| `byte_smol_proxy_135m` | `2048 -> 2048` | `113.43M` | `0.15M` | `0.00M` | `adamw` / `adamw_sr` | `0.144 GB (98.1%)` | `1.36 / 0.91 GB` | `2.19 / 1.73 GB` | Yes |
| `hnet1_smol_proxy_135m` | `2048 -> 512` | `121.47M` | `0.20M` | `7.99M` | `adamw` / `adamw_sr` | `0.189 GB (94.1%)` | `1.46 / 0.97 GB` | `2.38 / 1.89 GB` | Yes |
| `hnet2_smol_proxy_135m` | `2048 -> 384` | `125.56M` | `0.20M` | `12.08M` | `adamw` / `adamw_sr` | `0.212 GB (92.8%)` | `1.51 / 1.00 GB` | `2.47 / 1.97 GB` | Yes |
| `bpe_smol_proxy_360m` | `2048 -> 2048` | `361.82M` | `47.19M` | `0.00M` | `adamw` / `adamw_sr` | `0.240 GB (98.1%)` | `4.34 / 2.90 GB` | `6.75 / 5.31 GB` | Yes |
| `byte_smol_proxy_360m` | `2048 -> 2048` | `314.88M` | `0.25M` | `0.00M` | `adamw` / `adamw_sr` | `0.240 GB (98.1%)` | `3.78 / 2.52 GB` | `5.91 / 4.65 GB` | Yes |
| `hnet1_smol_proxy_360m` | `2048 -> 512` | `328.91M` | `0.26M` | `14.01M` | `adamw` / `adamw_sr` | `0.255 GB (94.7%)` | `3.95 / 2.63 GB` | `6.17 / 4.86 GB` | Yes |
| `hnet2_smol_proxy_360m` | `2048 -> 384` | `338.01M` | `0.26M` | `23.11M` | `adamw` / `adamw_sr` | `0.288 GB (93.4%)` | `4.06 / 2.70 GB` | `6.37 / 5.02 GB` | Yes |
| **`bpe_smol_3b`** | `4096 -> 4096` | **`3,075.10M`** | **`262.67M`** | `0.00M` | `adamw` / `adamw_sr` | `1.451 GB (98.2%)` | `36.90 / 24.60 GB` | **`56.81 / 44.51 GB`** | Yes |
| `byte_smol_3b` | `4096 -> 4096` | `2,812.95M` | `0.52M` | `0.00M` | `adamw` / `adamw_sr` | `1.451 GB (98.1%)` | `33.76 / 22.50 GB` | `52.09 / 40.84 GB` | Yes |
| **`hnet1_smol_3b`** | **`4096 -> 1024`** | **`2,867.84M`** | `0.52M` | `54.89M` | `adamw` / `adamw_sr` | **`1.023 GB (96.1%)`** | `34.41 / 22.94 GB` | **`52.65 / 41.17 GB`** | Yes |
| **`hnet2_smol_3b`** | **`4096 -> 768`** | **`2,903.81M`** | `0.52M` | `90.85M` | `adamw` / `adamw_sr` | **`1.149 GB (94.9%)`** | `34.85 / 23.23 GB` | **`53.42 / 41.80 GB`** | Yes |
| `byte_smol_3b` *(16kB span)* | `16384 -> 16384` | `2,812.95M` | `0.52M` | `0.00M` | `adamw` / `adamw_sr` | `5.805 GB (98.1%)` | `33.76 / 22.50 GB` | `56.45 / 45.20 GB` | Yes |
| **`hnet1_smol_3b`** *(16kB span)* | **`16384 -> 3072`** | **`2,867.84M`** | `0.52M` | `54.89M` | `adamw` / `adamw_sr` | **`3.933 GB (95.4%)`** | `34.41 / 22.94 GB` | **`55.56 / 44.09 GB`** | Yes |
| **`hnet2_smol_3b`** *(16kB span)* | **`16384 -> 2048`** | **`2,903.81M`** | `0.52M` | `90.85M` | `adamw` / `adamw_sr` | **`4.340 GB (93.8%)`** | `34.85 / 23.23 GB` | **`56.61 / 44.99 GB`** | Yes |

*Highlight:* Even over **16,384 raw UTF-8 bytes** (matching the text span of 4,096 BPE tokens!), `hnet1_smol_3b` consumes **less total VRAM** (`55.56 / 44.09 GB`) than `bpe_smol_3b` (`56.81 / 44.51 GB`) while running the 36-layer SmolLM3-3B Main Network over **fewer sequence steps** (`3,072` vs `4,096`; `2,048` for `hnet2_smol_3b` — a `64×` quadratic attention reduction vs raw `byte_smol_3b`!).

---

## 4. Verified `$0.00` CPU Preflight & Cartesia Part 2 Perturbation Results

### 4-Way Controlled CPU Benchmark (`--cpu-demo --steps 25`, Parameter-Matched `~54K` Params)

| Variant | Params (`vs BPE`) | Exact BPB (`Init -> Final`) | BPB Drop | Effective Compression (`Target`) | CPU Throughput |
|---|---:|---|---:|---|---:|
| `bpe_smol` (`V=384`) | `53,536` (`1.000×`) | `5.305 -> 4.244` | `-1.061` | `1.62×` BPE (`1.74 B/tok` corpus) | `1,710 B/s` |
| `byte_smol` (`V=256`) | `54,048` (`1.010×`) | `7.980 -> 4.687` | `-3.293` | `1.00×` (`1.0×`) | `1,278 B/s` |
| `hnet1_smol` (`V=256`) | `53,456` (`0.999×`) | `8.019 -> 4.817` | `-3.202` | `10.58×` (`6.0×`) | `800 B/s` |
| `hnet2_smol` (`V=256`) | `54,220` (`1.013×`) | `8.022 -> 4.529` | **`-3.494`** | `12.63×` (`9.0×`) | `716 B/s` |

### Cartesia Part 2 Character-Level Robustness Suite (`eval_perturbations.py --cpu-demo --steps 25`)

| Regime | BPE Frag (`tok/B` Blowup) | `bpe_smol` BPB ($\Delta\text{BPB}$) | `byte_smol` BPB ($\Delta\text{BPB}$) | `hnet1_smol` BPB ($\Delta\text{BPB}$) | `hnet2_smol` BPB ($\Delta\text{BPB}$) |
|---|---|---|---|---|---|
| `clean` | `1.00×` (`1.83 B/tok`) | `4.515 (+0.000)` | `5.709 (+0.000)` | `5.727 (+0.000)` | `5.899 (+0.000)` |
| `typos_10pct` | **`1.13×`** (`1.62 B/tok`) | `4.803 (+0.288)` | `5.722 (+0.014)` | **`5.739 (+0.012)`** | `5.925 (+0.025)` |
| `casing` (`sPoNgEbOb`) | **`1.54×`** (`1.18 B/tok`) | `7.208 (+2.694)` | `7.459 (+1.751)` | **`7.292 (+1.565)`** | `8.689 (+2.790)` |
| `whitespace_indent` | **`1.09×`** (`1.68 B/tok`) | `5.117 (+0.602)` | `5.957 (+0.248)` | **`5.958 (+0.232)`** | `6.240 (+0.340)` |
| `multilingual_utf8` | **`1.57×`** (`1.16 B/tok`) | `6.098 (+1.583)` | `5.800 (+0.091)` | **`5.983 (+0.256)`** | `6.246 (+0.346)` |

*Key Takeaway:* Rigid BPE suffers **`1.13×–1.57×` token-fragmentation blowup** under typos, casing, indentation shifts, and multilingual UTF-8, spiking `bpe_smol` by `+0.288` to `+2.694` BPB. Learned dynamic chunking (`hnet1_smol`) reduces $\Delta\text{BPB}$ degradation by **`24×`** on typos, **`2.6×`** on Python indentation shifts, and **`6.2×`** on multilingual UTF-8 (achieving lower absolute BPB than `bpe_smol` on multilingual UTF-8!).

### Verified Round 104 Interop (`LoopedHNetSmol`)

Plugging Track 2's unmodified `LoopedSmolCore(loop_depth=2, use_input_injection=True)` (both with and without Ouro MoR exit gate) directly into `HNetSmolModel` via frozen `CoreBlockProtocol` passes:
- `slab_plan.verify_no_overlap()`
- Exact `float64` oracle parity (`< 1e-7` diff vs FP32 step)
- Central-FD `ag.check_grad` across all Mamba-2 byte-stage + DC router/dechunk + recurrent `LoopedSmolCore` parameters
- Multi-step `ag.AdamW` loss & BPB reduction on both 1-stage and 2-stage hierarchies!

---

## 5. Live Blackwell GPU Results (Verified Live on RTX 5070 Ti + Datacenter `sm_100f` Primitives on B200 & B300)

> **4-Way Controlled Playbook GPU Benchmark (`results_rtx5070ti.json`):** Executed live on GeForce RTX 5070 Ti (`sm_120a`, `30` steps, single-`CUDAGraph`, `0 B` private pool, `SLEEK_DSL_BLOCK=torch`, `nheads=8` TMA-aligned Mamba-2 stages). All underlying Track 1 pure-PTX Dynamic Chunking primitives (`gated_ema_scan/_bwd/_step`, `causal_conv1d/_bwd/_step`, 5 batched segment/chunk ops, `build_document_block_mask_gpu`, `StagedIfGraphRunner`) and H-Net 1-stage/2-stage async decode are verified live with **3-way `RTX 5070 Ti == B200 == B300` bit-exact SHA-256 parity** (`r103_b200_hierarchical_looped.json` & `r103_b300_hierarchical_looped.json`).

| Target GPU | Preset / Variant | Params (`vs BPE`) | Seq (`L -> M`) | Step ms | Throughput (`B/s`) | Total VRAM (`Slab` Saved, Nodes) | BPB (`Init -> Final`) | Compression / Status |
|---|---|---:|---|---:|---:|---|---|---|
| RTX 5070 Ti (`sm_120a`) | `bpe_smol_gpu_smoke` | `4.13M` (`1.000×`) | `128 -> 128` | `1.71` | `171,067` | `77.52 MiB` (`6.53 MiB`, `77.2%`, `441` nodes) | `3.764 -> 3.177` (`-0.587`) | `2.41×` BPE / Verified |
| RTX 5070 Ti (`sm_120a`) | `byte_smol_gpu_smoke` | `4.26M` (`1.031×`) | `256 -> 256` | `2.09` | `122,230` | `86.82 MiB` (`13.59 MiB`, `76.2%`, `441` nodes) | `8.078 -> 4.974` (`-3.105`) | `1.00×` / Verified |
| RTX 5070 Ti (`sm_120a`) | `hnet1_smol_gpu_smoke` | `4.27M` (`1.032×`) | `256 -> 64` | `3.24` | `79,076` | `83.14 MiB` (`9.86 MiB`, `87.5%`, `1,406` nodes) | `7.979 -> 4.892` (**`-3.087`**) | **`5.62×`** (`6.0×` target) / Verified |
| RTX 5070 Ti (`sm_120a`) | `hnet2_smol_gpu_smoke` | `4.23M` (`1.024×`) | `256 -> 64` | `3.86` | `66,314` | `83.36 MiB` (`10.70 MiB`, `87.9%`, `1,700` nodes) | `8.073 -> 5.094` (`-2.979`) | `5.34× × 5.65×` (`30.17×`) / Verified |
| Modal B200 (`sm_100f`) | Track 1 DC Primitives + `hnet1/2` Async + `3B` Plan | `2.87–2.90B` (plan) | `4096 -> 768–1024` | `EMA 1.69 / Conv 0.17 ms` (`4×1024×1024`) | `6,669 / 5,644 B/s` async | `52.65 / 41.17 GB` (`adamw`/`sr`, Section 3) | — | **3-way 0-bit parity verified** |
| Modal B300 (`sm_100f` on `sm_103`) | Track 1 DC Primitives + `hnet1/2` Async + `3B` Plan | `2.87–2.90B` (plan) | `16384 -> 2048–3072` | `EMA 1.64 / Conv 0.16 ms` (`4×1024×1024`) | `6,979 / 5,967 B/s` async | `55.56 / 44.09 GB` (16kB span, Section 3) | — | **3-way 0-bit parity verified** |

---

## 6. Reproducible Commands

```bash
# 1. Full $0.00 CPU preflight & Round 104 interop test suite (zero PyTorch)
SLEEK_DSL_BLOCK=torch /data/agent/sleek/venvs/sleek-dev/bin/python -m pytest -q \
  /data/agent/sleek/src/sleek-experiments/hnet-smol/tests/test_hnet_smol_cpu.py

# 2. Ruff lint check
/data/agent/sleek/venvs/sleek-dev/bin/ruff check \
  /data/agent/sleek/src/sleek-experiments/hnet-smol

# 3. 4-Way Controlled Playbook CPU Benchmark (BPB + compression + boundaries)
SLEEK_DSL_BLOCK=torch /data/agent/sleek/venvs/sleek-dev/bin/python \
  /data/agent/sleek/src/sleek-experiments/hnet-smol/benchmark_suite.py \
  --cpu-demo --steps 25 --json-out /tmp/hnet_smol_bench_cpu.json

# 4. Cartesia Part 2 Character-Level Robustness & Perturbation Suite
SLEEK_DSL_BLOCK=torch /data/agent/sleek/venvs/sleek-dev/bin/python \
  /data/agent/sleek/src/sleek-experiments/hnet-smol/eval_perturbations.py \
  --cpu-demo --steps 25 --json-out /tmp/hnet_smol_perturb_cpu.json

# 5. Live Blackwell GPU 4-Way Benchmark (RTX 5070 Ti / Modal B200 / B300)
SLEEK_DSL_BLOCK=torch /data/agent/sleek/venvs/sleek-dev/bin/python \
  /data/agent/sleek/src/sleek-experiments/hnet-smol/benchmark_suite.py \
  --gpu --steps 40 --json-out /tmp/hnet_smol_bench_gpu.json
```
