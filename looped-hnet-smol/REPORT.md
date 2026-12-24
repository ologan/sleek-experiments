# Looped H-Net Smol: 2-D Adaptive Byte-Level Compute on Blackwell

**Zero-PyTorch Clean-Room Empirical Study on `ologan-sleek` (`RTX 5070 Ti`, `NVIDIA B200`, `NVIDIA B300`)**

> **AUDIT ERRATUM & ROUND 109 v3 HEADLINE (Read First — Section 10 below):** During our Round 109 three-way audit of Rounds 104–108, we discovered a **non-causal future-information leak** in `entropy_coupled` (Round 104) and `entropy_coupled_v2` (Round 107): both depth modes computed chunk length `chunk_ends[j] - chunk_starts[j]` (and per-sequence `μ_b, σ_b` over all future chunks in v2), leaking the exact distance to the *next* byte boundary `chunk_ends[j]` into position `t < chunk_ends[j]`. Because that future-boundary leak inflated all Round 104 `entropy_coupled` and Round 107 v2 BPB wins (`1.8009` B200, `1.8327` `enwik8`, `-0.1917` `r=1→4`), **those specific `entropy_coupled` / `entropy_coupled_v2` numbers in Sections 5, 9, and the R107 banner below are superseded by our strictly causal Round 109 v3 campaign (Section 10)**, where every run passes an automated bit-exact prefix-perturbation causality gate (`max_prefix_diff == 0.000e+00`, `doc_id` cross-doc isolation `== 0.000e+00`) and every table is programmatically rendered from raw JSON receipts via [`render_tables.py`](render_tables.py).
>
> **Round 109 v3 Verified Headline (Strictly Causal, Zero-Leak, LR-Matched `V=16,384` BPE):**
> 1. **Pre-Modal Blackwell Optimization (`sm_120a` & `sm_100f`):** Coalesced Split-T `causal_conv1d` (`7.92×–11.32×`), warp-per-row SM-scaled `rmsnorm` (`3.64×–9.33×`), 2-launch PDL MT grad-clip (`4.40×`), zero-copy `reshape`/`stop_gradient`, `act_grad_dtype="bfloat16"`, vectorized PDL Mamba-2 v3 ops, `m_cap_ratio=1.25`, and `sm_100f` 2-CTA `tcgen05` MXFP8 byte projections cut `looped_hnet1_smol_v3` step latency **`1.65×`** on RTX 5070 Ti (`36.52 ms → 22.13 ms/step`) and **`1.24×`** at `BS=16` on Modal B200 (`34.11 ms → 27.43 ms/step`, `1.194 MB/s`, `14/14` `0`-bit graph parity, CLC GEMMs `6/6` wins up to `1,519.2 TFLOPS`).
> 2. **Small-Horizon `rtx_20m` Multi-Domain & Byte-Matched Algorithmic Win (`28.7M` B, 3 seeds):** Strictly causal **`11.25M` `looped_hnet1_smol_v3`** (`random_depth`) achieves **`1.9510 ± 0.0038 BPB`** — beating `26.22M` `V=16,384` `bpe_smol` (`1.9715 ± 0.0075`, `-0.0205 BPB`, `>5σ`), `bpe_smol_lr2x` (`1.9937`), and `17.31M` `looped_bpe_smol` (`1.9945`), crushing character perturbations (`-0.721 BPB` SpongeBob, `-0.238 BPB` UTF-8), beating BPE on exact `22.9M`-byte matched algorithmic OOD (`9.7%` / `12.5%` vs. `6.4%` EM), and tying `2.38×`-larger `26.73M` dense `hnet1_smol` (`1.9506 ± 0.0033`) while running `1.47×` faster under 2-worker sweeps.
> 3. **200M-Byte 60M-Scale B200 Scaling & Unified Mechanistic Discovery (`$1.1716` air-gapped):** At `200M` bytes (`6,104` steps, `BS=16, L=2048`), `32.29M` `looped_hnet1_smol_v3` (`1.6287 BPB`, `F=0.1672`, **`0.00%` overflow**, `-1.00 GiB` VRAM) still matches `2.78×`-larger `89.72M` dense `hnet1_smol` (`1.6226 BPB`, `0.59%` overflow) within `+0.0061 BPB` (beating dense H-Net at `100 MB`, `Iso-Actual-GPU-FLOP`, and `Iso-Wall-Clock`). **However, BOTH strictly causal H-Nets trail `V=16,384` `bpe_smol` (`1.2837 BPB`, `13.75 ms/step`, `2.14×` faster) by `~0.34 BPB` past vocabulary warmup, trail single-domain full-`5.0 MB` `enwik8` BPE (`1.8410` / `1.8698` vs. `1.9333`), and show flat `r_test = 1..12` (`1.6286 → 1.6293`) — whereas skip-free `looped_bpe_smol_v3` climbs monotonically on algorithmic OOD (`7.6% → 8.9% → 10.3%` EM from `r=1 → 12`).** This isolates H-Net's 4+4 outer Mamba-2 residual skip (`core/total` decaying `13–22% → 1.36–2.08%`) as the unified structural bottleneck limiting BOTH chunk-level capacity and recurrent depth utilisation once future-boundary leakage is removed.
>
> *Historical Note (Superseded Round 107 v2 Summary — kept verbatim below for transparency, affected by the `chunk_ends` leak documented in the Audit Erratum above):*
> Round 107 v2 Update (Paper-Ready Follow-Up — Section 9 below): Closing every Round 104 reviewer objection in one controlled follow-up: (1) unconfounded zero-mean + absolute-step **`entropy_coupled_v2`** + **`residual_proj_lr_scale = 0.25`** + **`ratio_loss_weight = 0.50`** eliminates spatial overflow (`0.0%` overflow, `E[r] = 2.51`, `Spearman = -0.956`) AND eliminates `r_test > r_train` blowup (`-0.1917 BPB` monotonic gain `r=1 → 4`, `+0.0012` flat through `r=12`); (2) at **3 seeds × 3,500 steps** (`28.7M` bytes/run), **`11.25M` `looped_hnet1_smol` v2** beats **every baseline in the 2×2 factorial** (`1.8014` vs. `19.93M` `bpe_smol` `1.8349`, `26.73M` `hnet1_smol` `1.9500`, `35.48M` `hnet2_smol` `1.9430`) and wins canonical **`enwik8`** (`1.7636` val / `1.8327` test vs. BPE `1.8311` / `1.9079` and `hnet1_smol` `1.8870` / `1.9318`); (3) at **60M scale on Modal B200 (`1,800` steps = `14.75M` bytes/model, `$0.3700` air-gapped)**, **`32.29M` `looped_hnet1_smol_v2`** crosses over BPE at step 900 and finishes at **`1.8009` mixed-val BPB**—crushing `56.64M` `bpe_smol` (`2.0468`, **`-0.2459 BPB`**) and `89.72M` dense `hnet1_smol` (`2.0350`, **`-0.2341 BPB`**) across all three domains including clean code (`1.5597` vs. `1.7185`) while running slightly faster than dense `hnet1_smol` (`20.34` vs. `20.97 ms/step`, `-36.5%` VRAM, `0.0%` overflow, `0`-bit parity); (4) `nsys`/`ncu` profiling sped up `step_delta_l2` by **`52.5×`** (`437 µs → 8.32 µs`) and diagnosed the remaining byte-stage wall-clock tax (`sleek_causal_conv1d_bwd_dw_k4` at `85.5%` L2 throughput vs. `4.95%` DRAM).

---

## Abstract

We investigate **Looped H-Net Smol**, a tokenizer-free language model that unifies two orthogonal axes of adaptive computation inside a single static-slab Blackwell `CUDAGraph`: **Axis 1 (Spatial Dynamic Chunking)** from H-Net, which compresses raw UTF-8 byte streams into variable-length chunks via Mamba-2 byte stages and a differentiable boundary router, and **Axis 2 (Recurrent Depth)** from Looped Transformers (Ouro / Huginn / LoopFormer), which iterates a weight-tied SmolLM3 `3:1 RoPE:NoPE` GQA core for $r$ steps over the compressed chunk sequence.

Across **80+ trained models** on **328 MB of leak-free real-world multi-domain bytes** (FineWeb-10B prose, Nemotron Code v2 across 8 languages, canonical `enwik8`, Cartesia Part 2 perturbations, and 4 programmatic ID/OOD algorithmic tasks) on local RTX 5070 Ti (`sm_120a`) plus scaled-up **~60M-parameter** air-gapped verification on Modal B200 (`sm_100`) and B300 (`sm_103`) for **`$0.78` total cloud spend**, we uncover five headline findings—including **three sharp mechanistic failure modes** and **three design reversals** that contradict standard dense-Transformer intuition:

1. **The Iso-FLOP Spatial-to-Depth Subsidy & `10×` Training Stability Gain:** At matched `~46 MFLOP/B`, 1-stage `looped_hnet1_smol` (`11.25M` params, 12 eff. layers) beats `looped_bpe_smol` (`11.02M`, 8 eff. layers) by **`-0.063 BPB`** (`2.0724` vs. `2.1349`), nearly ties `20M` dense `bpe_smol` (`2.0686`) with **43.5% fewer parameters**, beats `20M` BPE outright on FineWeb prose (`2.3860` vs. `2.4525`), `enwik8` (`2.1717` vs. `2.2037`), casing (`-0.419 BPB`), whitespace (`-0.039 BPB`), and multilingual UTF-8 (`-0.097 BPB`), and suffers **`10×` fewer loss spikes `> 0.5`** (`28–34` vs. `281–387`, zero divergences across 16 H-Net runs vs. `looped_bpe_smol` Iso-Param seed-1 divergence to `3.3521` BPB). At **60M scale on B200**, 2-stage `looped_hnet2_smol` (`36.91M`, 16 eff. layers) beats `89.72M` dense `hnet1_smol` by `-0.093 BPB` with **58.9% fewer parameters** and beats `31.47M` `looped_bpe_smol` by `-0.242 BPB`. *Honest wall-clock caveat:* sequential Mamba-2 byte stages carry a `~2.1×` (RTX 5070 Ti) to `~2.6×` (B200) wall-clock tax per step relative to dense BPE GEMMs at matched theoretical FLOPs/byte, so BPE retains an Iso-Wall-Clock advantage in short runs and a slight edge on clean unperturbed code and `enwik8`.
2. **The Residual-Bypass Fixed-Point Trap (Negative Result → Breakthrough Fix):** Inside H-Net, the outer Mamba-2 byte skip carries `~98%` of gradient norm (`core/total = 1.78%`, `s0_enc/total = 45.4%`). Paired with Huginn `h_pre` input injection, standard fixed-depth looped cores collapse into a **1-step trivial fixed point** (`||h_k - h_{k-1}||_2`: `19,583 → 2,538 → 35.4 → 2.84`), making `BPB(r=1) == BPB(r=12)` (`2.2108 → 2.2108`; identical flat behavior for LoopFormer and WSD `r=2→4`). Coupling H-Net's spatial routing signal directly to depth weighting with **0 extra parameters (`entropy_coupled`)** shatters this trap: fixed-weight test-time BPB drops monotonically by **`-0.113 BPB`** from `r=1` (`2.2354`) → `r=2` (`2.2247`) → `r=3` (`2.1887`) → `r=4` (**`2.1223`**), winning every domain. *Honest confounder discovery:* differentiable `P_j` coupling simultaneously induces **Spatial-Depth Feedback Drift**, pulling the spatial router from `F = 0.167` up to `F = 0.299` (`91.9%` `M_cap` overflow)—identifying `stop_gradient(P_j)` coupling as the exact next-generation fix.
3. **The Double-Halting Dilemma (Negative Result):** Jointly training a spatial router and a learned Ouro depth gate exhibits **bidirectional collapse**: naive/weak KL regularization (`mor_w ∈ {0.0, 0.01}`) collapses 100% to `E[r] = 4.00`, while intuitive staged warmup (`r=1` → Ouro `r=4`) collapses 100% in the opposite direction to **`E[r] = 1.00`** (`p_1 = 1.0`). Only strong KL regularization (`mor_w = 0.05`) avoids both collapses (`E[r] = 2.52 / 4`, `-37%` core compute, beating `fixed_r4`), and **spontaneously** discovers negative spatial-depth correlation (`Spearman(chunk_len, E[r]) = -0.210`) with zero explicit cross-router wiring.
4. **Three Architecture & Optimization Reversals (RQ3):** (i) **Natural Prelude/Coda:** Mamba-2 byte stages make explicit Transformer Prelude/Coda layers redundant—`0+4×3+0` (`2.1984`, `809 MiB`) beats `1+4×3+1` (`2.2020`, `864 MiB`); (ii) **TBPTT Reversal:** `tbptt_k1 (detach_prelude=True)` (`2.1939`, `-36.3%` slab VRAM, `1.40×` faster) *beats* full BPTT `k=4` (`2.2108`) without starving the encoder (`s0_enc` grad remains `96.6%` of full BPTT, `s0_router` grad rises `+37%`); (iii) **Core-LR Reversal:** scaling core LR *up* (`core_lr_scale = 2.0`, `2.2014`) beats `1.0` (`2.2108`), `0.5` (`2.2253`), and `0.25` (`2.2570`), while `chunk_index_3_1` beats `byte_offset_3_1` (`2.1984` vs. `2.2158`) because shifting `chunk_starts` introduces RoPE positional jitter.
5. **Blackwell Systems Co-Design & 3-Way Bit-Exact Parity:** Extending `sleek.graph.conditional` to flat depth-1 mixed `child` + `IF` + gated `WHILE` stages captures the entire 2-D adaptive byte decoder into a **single host-free `CUDAGraph`** (`max_conditional_depth = 1`, `0` `MEMCPY` nodes, `0 B` register spills across 153 `sm_100f` cubins). The exact same `sm_100f` cubin bundle executes on B300 (`sm_103`) with **zero recompilation**, achieving **14/14 bit-exact SHA-256 decode parity across RTX 5070 Ti (`sm_120a`), B200 (`sm_100`), and B300 (`sm_103`)** (`summary_sha256 = a97ec73cffb18a0970769ed479dbd5f8082ff9e7d5aae2899d6683740cf1b132`), `17.6×–29.3×` decode speedup on RTX 5070 Ti (`6.2×–10.1×` on B200/B300), and a **`6.8×` 3B-scale training VRAM collapse** (`70.11 GB → 10.33 GB` AdamW / `8.86 GB` AdamW+SR, fitting a 36-effective-layer byte-level 3B model on a single 16 GB RTX 5070 Ti).

---

## 1. Motivation & Research Questions

Tokenization-free byte-level models eliminate vocabulary brittleness (multilingual bloat, typo fragmentation, spacing anomalies, character-level blindness), while weight-tied Looped Transformers decouple effective reasoning depth from unique parameter count and KV-cache footprint. Combining them produces a **2-D adaptive compute plane**:

- **Axis 1 (Spatial Compression, $N_s$):** H-Net's byte-level Mamba-2 encoder and cosine-similarity boundary router compress predictable byte spans (e.g., boilerplate `#include`, multi-byte UTF-8 phrases) into coarse chunks ($N \approx 6\text{–}9\times$ fewer tokens entering attention).
- **Axis 2 (Recurrent Depth, $r$):** A weight-tied SmolLM3 `3:1 RoPE:NoPE` GQA core iterates $r$ times over the compressed chunk stream, trading freed spatial attention FLOPs for deeper latent deliberation—with optional per-chunk depth allocation ($E[r_j]$).

We formalize **five research questions** tested with strict parameter/FLOP/wall-clock controls and zero PyTorch dependencies:

- **RQ1 (2×2 Scaling Factorial & Domains):** Does combining H-Net + Looped Smol outperform either axis alone across **Iso-Parameter**, **Iso-FLOP**, and **Iso-Wall-Clock** budgets on real multi-domain prose/code/Wikipedia, canonical `enwik8`, Cartesia Part 2 perturbations, and ID/OOD byte-level algorithmic reasoning?
- **RQ2 (2-D Router Coupling & The Double-Halting Dilemma):** What happens when H-Net's spatial router and Ouro's recurrent exit gate are co-trained? Do they synergize, collapse, or game each other?
- **RQ3 (Architecture & Optimization Mechanics):** Do dense-Transformer heuristics (Prelude/Coda layers, Full BPTT, `byte_offset` RoPE, damped `core_lr_scale < 1`, Huginn/LoopFormer input injection, `M_cap` headroom) hold inside a hierarchical byte wrapper, or reverse?
- **RQ4 (Test-Time Depth Scaling & Trajectory Dynamics):** Does increasing $r_{\text{test}} \in \{1, 2, 3, 4, 6, 8, 12\}$ improve held-out BPB, repair character perturbations, or generalize OOD on algorithmic tasks—and what governs fixed-point collapse?
- **RQ5 (Blackwell Hardware Co-Design):** Can both dynamic spatial chunk skipping (`IF`) and variable recurrent depth (`WHILE`) execute inside a **single flat depth-1 `CUDAGraph`** with zero host synchronization, bit-exact cross-Blackwell parity (`sm_120a` / `sm_100` / `sm_103`), and single-card 16 GB 3B-scale feasibility?

---

## 2. Architecture, Precision Contract & Iso-FLOP Spatial-to-Depth Subsidy

### 2.1 Architecture

`LoopedHNetSmol` nests a weight-tied SmolLM3 `3:1 RoPE:NoPE` GQA recurrent core inside 1-stage (`m4 - Core(×r) - m4`) or 2-stage (`m4 - [m1 - Core(×r) - m1] - m4`) H-Net byte wrappers built on `sleek.ssm.mamba2_ssd_chunk_scan`, `sleek.ssm.causal_conv1d`, `sleek.algorithms.gated_ema_scan`, `sleek.algorithms.gather_rows` / `segment_broadcast`, and dynamic GPU `doc_id` `BlockMask` attention:

- **Clean Precision Contract:** Strictly **BF16 compute/weights + FP32 master weights, AdamW moments, SSM states, and router/EMA/gate scalars** (low-bit MXFP8/NVFP4 quantization is intentionally left orthogonal for follow-up work).
- **Zero-Allocation Static Packing:** Dynamic chunk counts are bounded by static capacity $M_{\text{cap}} = \lceil \alpha \cdot L / N \rceil$ (default $\alpha = 1.5$, i.e., $M_{\text{cap}} = 256$ at $L = 1024$ and $512$ at $L = 2048$), preserving exact intra-document causal isolation via GPU-constructed dynamic `doc_id` block masks.
- **Core Sleek Upgrades Developed for This Study (100% Generic):**
  1. `sleek.autograd`: forward-only zero-mutation `Trainer.eval_step()`, DCE/fusion-protected `aux_dict` telemetry outputs, `wsd_lr()` (`1-sqrt`/`linear`/`cosine`) + `lr_schedule` hook, and an offline-precompile fix in `_gpu_lower.py` covering `mamba2_ssd_chunk_scan(..., z=...)`'s Stage B0 `has_z=False` backward recompute cubin.
  2. `sleek.graph.conditional`: flat depth-1 mixed `child` + `IF` + gated `WHILE` conditional graph runner (`StagedConditionalGraphRunner`) with `0 B`-spill pure-PTX `sleek_gated_while_init`/`step` device kernels.

### 2.2 The Spatial-to-Depth Compute Subsidy

Because BPE operates at $\sim 2.84\text{–}3.18$ bytes/token while 1-stage H-Net operates at $N_0 = 6$ bytes/chunk (and 2-stage H-Net at $N_0 N_1 = 9$ bytes/chunk), the main Transformer core processes **$2\times\text{–}3\times$ fewer sequence positions per raw byte**. At matched FLOPs/byte, this spatial compression directly **subsidizes 50%–100% deeper effective recurrent reasoning** (`12`–`16` effective layers vs. `8` for BPE) while simultaneously shrinking unique parameters by `43%`–`64%` (`11.25M` vs. `19.93M` at `rtx_20m`; `32.30M` vs. `56.64M`/`89.72M` at `b200_60m`):

| Scale & Budget | Variant | Unique Params | $\Delta$ Params vs. BPE | Eff. Core Layers ($L_{\text{pre}} + L_{\text{core}} \times r + L_{\text{coda}}$) | Seq $L \to M_{\text{cap}}$ | Theoretical MFLOP/B |
|---|---|---:|---:|---:|---:|---:|
| `rtx_20m` Iso-FLOP | `bpe_smol` | `19.93M` | `+0.0%` | `8` ($8\times 1$) | `384` tok | `45.40` |
| `rtx_20m` Iso-FLOP | `looped_bpe_smol` | `11.02M` | `-44.7%` | `8` ($0+4\times 2+0$) | `384` tok | `45.40` |
| `rtx_20m` Iso-FLOP | `hnet1_smol` | `26.73M` | `+34.1%` | `12` ($12\times 1$) | `1024 → 256` | `46.89` |
| `rtx_20m` Iso-FLOP | `hnet2_smol` | `35.48M` | `+78.0%` | `16` ($16\times 1$) | `1024 → 512 → 192` | `46.03` |
| `rtx_20m` Iso-FLOP | `looped_hnet1_smol` | `11.25M` | `-43.5%` | `12` ($0+4\times 3+0$) | `1024 → 256` | `46.89` |
| `rtx_20m` Iso-FLOP | `looped_hnet2_smol` | `12.26M` | `-38.5%` | `16` ($0+4\times 4+0$) | `1024 → 512 → 192` | `46.03` |
| `b200_60m` Iso-FLOP | `bpe_smol` | `56.64M` | `+0.0%` | `8` ($8\times 1$) | `640` tok | `114.25` |
| `b200_60m` Iso-FLOP | `looped_bpe_smol` | `31.47M` | `-44.4%` | `8` ($0+4\times 2+0$) | `640` tok | `114.25` |
| `b200_60m` Iso-FLOP | `hnet1_smol` | `89.72M` | `+58.4%` | `12` ($12\times 1$) | `2048 → 512` | `113.95` |
| `b200_60m` Iso-FLOP | `looped_hnet1_smol` (+`_ec`) | `32.30M` | `-43.0%` | `12` ($0+4\times 3+0$) | `2048 → 512` | `113.95` |
| `b200_60m` Iso-FLOP | `looped_hnet2_smol` | `36.91M` | `-34.8%` | `16` ($0+4\times 4+0$) | `2048 → 1024 → 384` | `113.25` |

---

## 3. Real-World Multi-Domain Data Protocol

All language modeling experiments train and evaluate strictly on **328 MB of real-world, leak-free, document-disjoint UTF-8 corpora** (`0` SHA-256 document overlaps across splits; zero synthetic LM text):

1. **FineWeb-10B Prose (`fineweb`):** `60.0M` train / `6.1M` val raw UTF-8 bytes decoded losslessly from local GPT-2 shard cache.
2. **Nemotron Code v2 (`nemotron_code`):** `60.0M` train / `6.0M` val raw UTF-8 bytes across 8 languages (Python, C++, SQL, Shell, Java, JS, PHP, C#).
3. **Canonical `enwik8`:** Exact Mahoney/Hutter `90,000,000 / 5,000,000 / 5,000,000` byte train/val/test split.
4. **Balanced Multi-Domain Mix (`mixed`):** `100.0M` train / `10.0M` val bytes (`40%` FineWeb, `40%` Nemotron Code, `20%` `enwik8`).
5. **Corpus-Fitted Lossless Byte-Level BPE Tokenizers (`V % 8 == 0`):** `bpe_mixed_v4096.json` (`2.8411 B/tok`, used at `rtx_20m`), `bpe_mixed_v8192.json` (`3.1802 B/tok`, used at `b200_60m`), and `bpe_enwik8_v4096.json` (`3.1265 B/tok`, used in `Exp 1b`). All BPE losses are converted to exact byte-normalized **Bits Per Byte (BPB)** via $\text{BPB} = \frac{\sum \text{NLL}_{\text{nats}}}{N_{\text{raw bytes}} \cdot \ln 2}$.
6. **Cartesia Part 2 Real-Val Perturbations:** Deterministic perturbations on held-out `mixed_val` / `enwik8_val` measuring real BPE fragmentation blowups: `typos_10pct` (`1.187×` tok/B), `casing_spongebob` (`1.865×`), `whitespace_indent` (`1.249×`), and `multilingual_utf8` (`1.687×`, non-ASCII Wikipedia spans).
7. **Programmatic Byte-Level Algorithmic Suite (`Exp 1c`):** Four multi-step tasks with exact ID vs. OOD length/depth shifts—`carry_add` (`2–4` vs. `5–6` digits), `bracket_depth` (`depth 1–4` vs. `5–7`), `var_bind` (`1–2` vs. `3–5` assignment hops), and `char_count` (`4–12` vs. `13–24` chars)—scored strictly on answer-span BPB and teacher-forced exact match.

---

## 4. Main Results (RQ1): Factorial Scaling, Domains, Perturbations & Algorithms

### 4.1 Experiment 1a — 2×2 Factorial Matrix on Real Multi-Domain Corpus (RTX 5070 Ti, `2,000` Steps, 2 Seeds)

Every run executes inside a single captured BF16 `CUDAGraph` with `doc_id` intra-document packing (`16.38M` raw bytes/run for byte/H-Net; `18.27M` raw bytes/run for BPE). Means and standard deviations are over seeds `{0, 1}`:

| Budget | Variant | Params | Eff. L | MFLOP/B | `ms/step` | VRAM (MiB) | Spikes (`>0.5`) s0/s1 | `mixed_val` BPB | `fineweb` | `code` | `enwik8` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Iso-Param** | `bpe_smol` | `19.93M` | 8 | `45.40` | `16.14` | `733.6` | `363 / 340` | `2.0686 ± 0.0212` | `2.4525` | **`1.7870`** | `2.2037` |
| **Iso-Param** | `looped_bpe_smol` | `20.06M` | 24 | `123.18` | `36.93` | `1276.0` | `387 / 39*` | `2.6223 ± 0.7298`* | `2.9112` | `2.5787` | `2.7910` |
| **Iso-Param** | `hnet1_smol` | `19.78M` | 8 | `39.59` | `27.85` | `1039.4` | `32 / 30` | `2.0691 ± 0.0012` | `2.3826` | `1.8338` | `2.1733` |
| **Iso-Param** | `hnet2_smol` | `20.00M` | 8 | `35.41` | `28.78` | `1042.9` | `32 / 34` | **`2.0612 ± 0.0060`** | `2.3805` | `1.8222` | **`2.1690`** |
| **Iso-Param** | `looped_hnet1_smol` | `19.90M` | 24 | `72.84` | `40.12` | `1349.1` | `29 / 32` | `2.0876 ± 0.0056` | `2.3970` | `1.8538` | `2.1928` |
| **Iso-Param** | `looped_hnet2_smol` | `19.73M` | 24 | `65.96` | `41.01` | `1379.5` | `31 / 32` | `2.0649 ± 0.0001` | **`2.3777`** | `1.8318` | `2.1710` |
| **Iso-FLOP** | `bpe_smol` *(ref)* | `19.93M` | 8 | `45.40` | `16.14` | `733.6` | `363 / 340` | `2.0686 ± 0.0212` | `2.4525` | **`1.7870`** | `2.2037` |
| **Iso-FLOP** | `looped_bpe_smol` | `11.02M` | 8 | `45.40` | `18.88` | `586.6` | `325 / 281` | `2.1349 ± 0.0295` | `2.5142` | `1.8782` | `2.2748` |
| **Iso-FLOP** | `hnet1_smol` | `26.73M` | 12 | `46.89` | `33.12` | `1262.2` | `30 / 33` | **`2.0592 ± 0.0065`** | **`2.3714`** | `1.8284` | **`2.1640`** |
| **Iso-FLOP** | `hnet2_smol` | `35.48M` | 16 | `46.03` | `37.45` | `1472.7` | `31 / 31` | `2.0619 ± 0.0028` | `2.3758` | `1.8262` | `2.1660` |
| **Iso-FLOP** | `looped_hnet1_smol` | `11.25M` | 12 | `46.89` | `34.22` | `1002.6` | `29 / 28` | `2.0724 ± 0.0149` | `2.3860` | `1.8425` | `2.1717` |
| **Iso-FLOP** | `looped_hnet2_smol` | `12.26M` | 16 | `46.03` | `37.63` | `1080.2` | `29 / 31` | `2.0817 ± 0.0102` | `2.3946` | `1.8462` | `2.1830` |

*\*`looped_bpe_smol` Iso-Param (24 eff. layers at `r=3`) exhibited extreme seed sensitivity: seed 0 achieved `1.8925` BPB (spending `2.7×` more FLOPs/byte than `bpe_smol`), while seed 1 diverged to `3.3521` BPB. By contrast, all 16 H-Net and Looped H-Net runs converged cleanly with `28–34` spikes (`~10×` fewer than BPE) and `0` divergences—`looped_hnet2_smol` Iso-Param reached `2.0650 / 2.0648` (`std = 0.0001`).*

**Key RQ1 Takeaways:**
- **Spatial-to-Depth Subsidy Works:** At matched `~11M` params and `~46 MFLOP/B`, `looped_hnet1_smol` (`2.0724`) beats `looped_bpe_smol` (`2.1349`) by **`-0.0625 BPB`** and matches `20M` dense `bpe_smol` (`2.0686`) within `0.0038 BPB` using **43.5% fewer parameters**, while outperforming `20M` BPE on FineWeb prose (`-0.0665 BPB`) and `enwik8` (`-0.0320 BPB`).
- **Honest Domain Asymmetry (Clean Code vs. Prose):** On clean unperturbed `nemotron_code_val`, `20M` `bpe_smol` (`1.7870`) retains a `-0.041` to `-0.059 BPB` edge over all H-Net variants (`1.822–1.846`), because deterministic multi-character syntax tokens (`def `, `return `, `    `, `->`) are cheaply memorized in a static merge table.
- **Honest Iso-Wall-Clock Reality Check:** Theoretical FLOP/byte ignores arithmetic intensity. On RTX 5070 Ti (seed 0), `bpe_smol` completes `2,000` steps in **`32.3s`** (`2.0474` BPB), whereas at `~34s` (`1,000` steps) `hnet1_smol` (`33.3s`, `2.4133` BPB) and `looped_hnet1_smol` (`34.1s`, `2.4120` BPB) are only halfway through their byte budget, reaching `2.0528` / `2.0574` at `66–68s`. Optimizing Mamba-2 byte-stage hardware utilization is therefore the #1 systems lever for wall-clock parity.

### 4.2 Cartesia Part 2 Perturbation Robustness (Iso-FLOP, Mean Over 2 Seeds)

| Iso-FLOP Variant | Params | Clean BPB | `typos_10pct` (`1.19×` BPE) | `casing_spongebob` (`1.86×`) | `whitespace_indent` (`1.25×`) | `multilingual_utf8` (`1.69×`) |
|---|---:|---:|---:|---:|---:|---:|
| `bpe_smol` | `19.93M` | `2.0643` | **`3.0949`** (`+1.031`) | `5.8862` (`+3.822`) | `3.5086` (`+1.444`) | `3.7052` (`+1.641`) |
| `looped_bpe_smol` | `11.02M` | `2.1303` | `3.1320` (`+1.002`) | `5.9463` (`+3.816`) | `3.6725` (`+1.542`) | `3.6987` (`+1.568`) |
| `hnet1_smol` | `26.73M` | **`2.0578`** | `3.0954` (`+1.038`) | **`5.3948`** (`+3.337`) | `3.4532` (`+1.395`) | `3.6163` (`+1.559`) |
| `hnet2_smol` | `35.48M` | `2.0591` | **`3.0945`** (`+1.035`) | `5.4064` (`+3.347`) | **`3.4347`** (`+1.376`) | **`3.5672`** (`+1.508`) |
| `looped_hnet1_smol` | `11.25M` | `2.0727` | `3.1096` (`+1.037`) | `5.4671` (`+3.394`) | `3.4695` (`+1.397`) | `3.6080` (`+1.535`) |
| `looped_hnet2_smol` | `12.26M` | `2.0812` | `3.1121` (`+1.031`) | `5.4087` (`+3.327`) | `3.4632` (`+1.382`) | `3.5935` (`+1.512`) |

Every H-Net and Looped H-Net model beats both BPE baselines by **`-0.42` to `-0.49 BPB` on SpongeBob casing**, **`-0.04` to `-0.07 BPB` on whitespace**, and **`-0.09` to `-0.14 BPB` on multilingual UTF-8**—even at half the parameter count (`11.25M`–`12.26M`).

### 4.3 Experiment 1b — Canonical `enwik8` (`2,500` Steps, Iso-FLOP, Exact `90M/5M/5M` Split)

| Variant | Params | MFLOP/B | `ms/step` | VRAM (MiB) | `enwik8_val` BPB | `enwik8_test` BPB |
|---|---:|---:|---:|---:|---:|---:|
| `looped_bpe_smol` | `11.02M` | `42.46` | `18.65` | `586.6` | **`1.9276`** | **`2.0134`** |
| `bpe_smol` | `19.93M` | `42.46` | `16.15` | `733.6` | `1.9436` | `2.0202` |
| `hnet1_smol` | `26.73M` | `46.89` | `32.56` | `1262.2` | `1.9676` | `2.0246` |
| `looped_hnet1_smol` | `11.25M` | `46.89` | `33.91` | `1002.6` | `1.9760` | `2.0338` |
| `looped_hnet2_smol` | `12.26M` | `46.03` | `37.66` | `1080.2` | `1.9804` | `2.0419` |

*Honest negative/nuanced result:* On single-domain Wikipedia XML (`enwik8`) over `20.5M` bytes (`2,500` steps), corpus-fitted BPE (`bpe_enwik8_v4096`) holds a narrow `-0.014` to `-0.028 BPB` edge over byte-level H-Net, and `looped_bpe_smol` (`11.02M`) actually beats dense `bpe_smol` (`19.93M`) by `-0.007 BPB` on `enwik8_test`! Unlike multi-domain prose+code+multilingual text, narrow single-domain XML markup (`<revision>`, `<timestamp>`) is an ideal fit for a domain-specific static BPE table.

### 4.4 Experiment 1c — Byte-Level Algorithmic Reasoning (ID vs. OOD, `rtx_20m`, `1,500` Steps)

| Variant (`~20M` Params) | ID All (BPB / EM) | `carry_add` ID | `bracket_depth` ID | `var_bind` ID | `char_count` ID | OOD All (BPB / EM) | `var_bind` OOD EM | `char_count` OOD EM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `bpe_smol` | `0.330 / 85.0%` | `0.088 / 94.6%` | `0.006 / 99.2%` | `0.154 / 96.1%` | `1.207 / 51.9%` | **`5.202`** / `4.9%` | `3.1%` | `16.9%` |
| `looped_bpe_smol` | `0.394 / 85.8%` | `0.081 / 96.9%` | `0.006 / 99.2%` | `0.150 / 96.1%` | `1.482 / 52.7%` | `5.294 / 5.6%` | `6.2%` | `16.9%` |
| `hnet1_smol` | `0.099 / 91.5%` | `0.029 / 96.9%` | `0.005 / 99.2%` | `0.028 / 98.4%` | `0.335 / 73.4%` | `6.550` / **`10.7%`** | **`25.0%`** | **`18.6%`** |
| `looped_hnet1_smol` (Huginn) | `0.101` / **`92.6%`** | `0.029 / 97.7%` | **`0.001 / 100.0%`** | `0.029 / 98.4%` | `0.273` / **`76.6%`** | `6.474 / 7.2%` | `14.8%` | `16.3%` |
| `looped_hnet1_smol` (LoopFormer) | **`0.097`** / `91.3%` | **`0.018 / 98.4%`** | `0.004 / 99.2%` | **`0.023 / 98.4%`** | **`0.265`** / `71.9%` | `7.112 / 6.2%` | `10.9%` | `15.5%` |

- **Sharp ID Synergy:** Looping BPE alone barely moves `char_count` (`51.9% → 52.7%`) because multi-character BPE merges destroy character boundaries. Adding H-Net leaps to `73.4%`, and **Looped H-Net Smol** hits **`76.6%` EM (`+24.7 pp` over BPE)**, **`100.0%` EM on `bracket_depth`**, and **`98.4%` EM / `0.018 BPB` (`4.9×` lower than BPE) on `carry_add`** (LoopFormer).
- **Honest OOD Negative Result:** On unseen lengths (`5–6` digit carries, `5–7` bracket depth), **all 5 architectures hit `0.0%` exact match**. On OOD `var_bind` (`3–5` hops), all H-Net models crush BPE (`10.9%–25.0%` vs. `3.1%–6.2%`), but **dense `hnet1_smol` (`25.0%`) beats fixed-$r$ `looped_hnet1_smol` (`14.8%`)** due to Huginn's 1-step fixed-point collapse (Section 5.1) causing over-confident OOD predictions (`6.47–7.11` OOD BPB vs. `5.20` for BPE).

### 4.5 Scaled-Up `b200_60m` Iso-FLOP Verification on Modal B200 & B300 (`sm_100f`, `250` Steps, `BS=4`, `L=2048`)

All 6 `b200_60m` Iso-FLOP variants (`113.25–114.25 MFLOP/B`, `0.88%` spread, canonical SmolLM3 `head_dim=128` GQA `6Q/2KV`) executed inside a **single air-gapped B200 container** (`$0.1964`, `78.4s` worker time, `torch_imported = False`, `ptxas_invocations = 0`):

| B200 `b200_60m` Variant | Unique Params | Eff. L | MFLOP/B | `ms/step` | `eval_step` ms | VRAM (MiB) | Slab Savings | Graph Nodes | Parity | `mixed_val` BPB | `fineweb` | `code` | `enwik8` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `bpe_smol` | `56.64M` | 8 | `114.25` | `9.47` | `2.06` | `1541.0` | `81.2%` | `1,086` | `0-bit` | `2.6859` | `2.7774` | `2.4675` | `2.9412` |
| `looped_bpe_smol` | `31.47M` | 8 | `114.25` | `13.76` | `6.78` | `1116.5` | `82.0%` | `1,001` | `0-bit` | `3.1424` | `3.0658` | `3.1263` | `3.3495` |
| `hnet1_smol` | `89.72M` | 12 | `113.95` | `21.13` | `4.95` | `2695.3` | `85.4%` | `2,531` | `0-bit` | `2.9937` | `3.0455` | `2.7948` | `3.1846` |
| `looped_hnet1_smol` | `32.30M` | 12 | `113.95` | `24.66` | `9.64` | `1718.6` | `85.9%` | `2,346` | `0-bit` | `3.0061` | `3.0733` | `2.7984` | `3.1935` |
| `looped_hnet1_smol_ec` | `32.30M` | 12 | `113.95` | `24.77` | `10.41` | `1727.7` | `85.9%` | `2,367` | `0-bit` | `3.0269` | `3.0798` | `2.8343` | `3.2037` |
| `looped_hnet2_smol` | `36.91M` | 16 | `113.25` | `28.22` | `9.44` | `1925.5` | `86.5%` | `3,072` | `0-bit` | **`2.9009`** | **`2.9740`** | **`2.6857`** | **`3.1030`** |

- **60M Scale Confirms Byte-Looping Dominance Over BPE-Looping:** At `~32–37M` unique parameters, `looped_hnet2_smol` (`2.9009`) beats `looped_bpe_smol` (`3.1424`) by **`-0.242 BPB`** and beats `89.72M` dense `hnet1_smol` (`2.9937`) by **`-0.093 BPB`** with **58.9% fewer parameters** and **28.6% less VRAM**. `looped_hnet1_smol` matches `89.72M` `hnet1_smol` within `0.012 BPB` using **64.0% fewer parameters** and **36.2% less VRAM**.
- **Early-Phase Router Warmup Nuance:** At `250` steps (`2.05M` raw bytes), dense `bpe_smol` still leads (`2.6859`) because its static `V=8,192` merge table is pre-built while H-Net routers are still emerging from early under-selection (`F = 0.022–0.041`, `0.0%` overflow)—consistent with `Exp 1a` where H-Net overtakes BPE past `1,500–2,000` steps. Crucially, `looped_hnet1_smol_ec` already exhibits non-degenerate depth allocation at step 250 (`E[r] = 2.02 ± 0.49`, `exit_probs = [0.241, 0.499, 0.261]`, `overflow = 0.0%`, `step_deltas = [9818, 7212, 59.1]` vs. fixed `[4686, 645, 10.1]`), confirming that its non-degenerate trajectory does *not* require router overflow.
- **B300 (`sm_103`, `267.7 GiB`) Zero-Recompilation Portability:** Loading the exact same `sm_100f` cubin tarball (`sha256 = 35cc6d4f02d6...`) on B300 (`$0.0826`) ran `b200_60m` `looped_hnet1_smol` (`2,346` graph nodes) at `25.46 ms/step` with **`0`-bit `verify_graph_parity(strict=True)`**, `zero_recompilation_on_sm103 = True`, and `ptxas_invocations = 0`.

---

## 5. Deep Mechanistic Discoveries & Negative Results (RQ2, RQ3, RQ4)

### 5.1 Experiment 2 — The Double-Halting Dilemma & Zero-Param `entropy_coupled` (`r=4`, `1,500` Steps)

All 7 arms share the identical `11.25M`-param `looped_hnet1_smol` backbone (`r=4`, `54.97 MFLOP/B`, `L=1024`, `M_cap=256`):

| Arm | `mixed_val` BPB | `fineweb` | `code` | `enwik8` | $E[r]$ ($\pm$ std) | Mean Exit Probs `[p1, p2, p3, p4]` | `F` (Boundary Rate) | `M_cap` Overflow | `Spearman(len, E[r])` | Step Deltas `||h_k - h_{k-1}||_2` |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---|
| `fixed_r4` | `2.1478` | `2.4257` | `1.9402` | `2.2543` | `4.00 ± 0.00` | `[0.00, 0.00, 0.00, 1.00]` | `0.1518` | `0.0%` | `0.000` | `19583 → 2538 → 35.4 → 2.84` |
| `ouro_naive_m01` (`mor=0.01`) | `2.1424` | `2.4283` | `1.9082` | `2.2489` | `4.00 ± 0.00` | `[0.00, 0.00, 0.00, 1.00]` *(collapse ↑)* | `0.1520` | `0.0%` | `0.000` | `11962 → 1147 → 34.6 → 5.07` |
| `ouro_zero_reg` (`mor=0.0`) | `2.1441` | `2.4279` | `1.9070` | `2.2485` | `4.00 ± 0.00` | `[0.00, 0.00, 0.00, 1.00]` *(collapse ↑)* | `0.1508` | `0.0%` | `0.000` | `13697 → 174 → 38.0 → 15.5` |
| `ouro_staged` (`500` @ `r=1` → Ouro) | `2.1425` | `2.4381` | `1.9080` | `2.2775` | **`1.00 ± 0.00`** | `[1.00, 0.00, 0.00, 0.00]` *(collapse ↓)* | `0.1483` | `0.0%` | `0.000` | `2522 → 1518 → 651 → 415` |
| `ouro_strong_m05` (`mor=0.05`) | `2.1450` | `2.4307` | `1.9042` | `2.2454` | **`2.52 ± 0.06`** | `[0.250, 0.241, 0.249, 0.259]` *(active!)* | `0.1575` | `0.0%` | **`-0.210`** | `185.7 → 74.0 → 53.8 → 52.4` |
| `fixed_prior` (Popescu et al.) | `2.1654` | `2.4453` | `1.9490` | `2.2661` | `2.50 ± 0.00` | `[0.25, 0.25, 0.25, 0.25]` | `0.1598` | `0.0%` | `0.000` | `10106 → 8557 → 35.5 → 6.39` |
| **`entropy_coupled` (0 extra params)** | **`2.1223`** | **`2.4001`** | **`1.8986`** | **`2.2322`** | **`3.00 ± 0.56`** | `[0.064, 0.209, 0.393, 0.335]` *(active!)* | **`0.2989`**† | **`91.9%`**† | **`-0.950`** | `61658 → 62409 → 4188 → 3816` |

**Three Interlocking Mechanistic Findings:**
1. **The Double-Halting Dilemma (Bidirectional Collapse):** Naive/unregularized Ouro (`mor ∈ {0, 0.01}`) collapses 100% to maximum depth `E[r] = 4.00`. Surprisingly, the intuitive mitigation—pre-training at `r=1` for 500 steps to stabilize the H-Net spatial router before enabling Ouro (`ouro_staged`)—triggers the **exact mirror collapse to `E[r] = 1.00`** (`p_1 = 1.0, p_2 = 2.2\times 10^{-21}`): because the dechunker/decoder are already calibrated to step-1 outputs, deeper step outputs initially increase loss and get permanently starved. Only strong KL regularization (`mor = 0.05`) breaks both attractors (`E[r] = 2.52`, saving `37%` core compute while beating `fixed_r4`), and **spontaneously learns negative spatial-depth coupling (`Spearman(chunk_len, E[r]) = -0.210`, `Pearson = -0.132`)**—allocating more recurrent loops to short, high-entropy chunks without any cross-router wiring!
2. **Breaking the Fixed-Point Trap with `entropy_coupled`:** By mapping H-Net's own normalized spatial difficulty score directly onto a Gaussian-kernel depth weighting over $k \in \{1..r\}$ with **zero extra parameters**, `entropy_coupled` forces different chunks to read out at different loop depths. Its step-4 latent update norm stays **`427×` larger** relative to step 1 (`final/first = 0.0619` vs. `0.000145` for `fixed_r4`), and its fixed-weights test-time sweep (`Exp 4`, Section 5.3) proves a clean, monotonic **`-0.113 BPB` gain from `r=1 → 4`** (`2.2354 → 2.1223`) at **identical spatial chunks**.
3. **† Honest Confounder Discovery (*Spatial-Depth Feedback Drift*):** Inspecting `s0_router` telemetry exposes a subtle second coupling pathology: because `entropy_coupled` differentiates through $P_j$ into the depth readout weights, LM loss gradients pull the spatial router upward from `target_ratio = 6.0` (`F = 0.167`) to `F = 0.2989` (`242.6` vs. `155.5` chunks/seq, `91.9%` `M_cap` overflow)—buying extra main-core tokens on top of deeper recurrence. Thus part of the `-0.025 BPB` gap vs. `fixed_r4` (`2.1223` vs. `2.1478`) is confounded by higher chunk density, whereas the `-0.113 BPB` `r=1→4` improvement inside `Exp 4` is strictly unconfounded (fixed weights, fixed chunks). Detaching the spatial signal (`stop_gradient(P_j)`) before computing depth weights is therefore the clean surgical prescription.

### 5.2 Experiment 3 — All Six Architectural & Optimization Ablations (`1,200` Steps, `11.25M` `looped_hnet1_smol`)

| Sub-Ablation | Variant | Params | `ms/step` | Slab (MiB) | `mixed_val` BPB | `fineweb` | `code` | `enwik8` | Key Mechanistic Diagnostic |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| **3a. Natural Prelude** | **`0+4×3+0` (Mamba-2 only)** | `11.25M` | **`33.82`** | **`809.1`** | **`2.1984`** | **`2.4789`** | `1.9911` | **`2.3150`** | Mamba-2 makes Transformer Prelude/Coda redundant |
| | `1+4×3+1` (explicit) | `15.12M` | `36.37` | `863.8` | `2.2020` | `2.4874` | **`1.9834`** | `2.3203` | `+34.4%` params, `+55 MiB`, worse overall BPB |
| **3b. TBPTT** | `full_bptt_k4` | `11.25M` | `39.11` | `920.5` | `2.2108` | `2.4866` | `2.0151` | `2.3237` | `s0_enc=0.1370`, `s0_rtr=0.00068`, `core=0.00537 (1.78%)` |
| | **`tbptt_k1 (detach_pre=True)`** | `11.25M` | **`28.00`** | **`586.3`** | **`2.1939`** | `2.4835` | **`1.9716`** | `2.3162` | **`-36.3%` slab, `1.40×` faster**; `s0_enc=0.1324 (96.6%)`, `s0_rtr=+37%`! |
| | `tbptt_k1 (detach_pre=False)` | `11.25M` | `28.07` | `586.3` | `2.2000` | **`2.4681`** | `1.9904` | **`2.3082`** | `s0_enc=0.1318`, `s0_rtr=0.00078`, `core=0.00626 (2.08%)` |
| | `tbptt_k2 (detach_pre=False)` | `11.25M` | `31.65` | `697.7` | `2.2015` | `2.4798` | `1.9944` | `2.3162` | `s0_enc=0.1308`, `s0_rtr=0.00093`, `core=0.00548 (1.80%)` |
| **3c. Pos Encoding** | **`chunk_index_3_1`** | `11.25M` | `33.80` | `809.1` | **`2.1984`** | **`2.4789`** | **`1.9911`** | **`2.3150`** | Best on all 4 splits — stable RoPE indices |
| | `byte_offset_3_1` | `11.25M` | `33.80` | `809.6` | `2.2158` | `2.4935` | `2.0218` | `2.3256` | Moving `chunk_starts` injects RoPE jitter (`+0.017 BPB`) |
| | `all_rope` | `11.25M` | `33.86` | `809.1` | `2.2186` | `2.4968` | `2.0236` | `2.3327` | Worse than `3:1 RoPE:NoPE` (`+0.020 BPB`) |
| | `pure_nope` | `11.25M` | `33.56` | `809.1` | `2.2227` | `2.5003` | `2.0310` | `2.3339` | Worst pos scheme (`+0.024 BPB`) |
| **3d. Core LR** | **`core_lr_scale = 2.0`** | `11.25M` | `39.12` | `920.5` | **`2.2014`** | **`2.4780`** | `2.0253` | **`2.3236`** | Boosts gradient-starved core (`s0_rtr=0.00101`, `+48%`) |
| | `core_lr_scale = 1.0` | `11.25M` | `39.12` | `920.5` | `2.2108` | `2.4866` | `2.0151` | `2.3237` | Baseline (`core/total = 1.78%`) |
| | `core_lr_scale = 0.5` | `11.25M` | `38.98` | `920.5` | `2.2253` | `2.4965` | **`2.0148`** | `2.3423` | Starves core & router (`s0_rtr` drops `-32%`) |
| | `core_lr_scale = 0.25` | `11.25M` | `38.78` | `920.5` | `2.2570` | `2.5314` | `2.0578` | `2.3698` | Severe degradation (`+0.056 BPB` vs. `2.0×`) |
| **3e. Injection** | **`none`** | `11.25M` | `39.02` | `912.5` | **`2.1885`** | **`2.4730`** | **`1.9789`** | **`2.3205`** | Avoids 1-step Huginn fixed-point collapse |
| | `huginn` (`h_pre` concat) | `11.25M` | `39.10` | `920.5` | `2.2108` | `2.4866` | `2.0151` | `2.3237` | Pulls trajectory to 1-step fixed point |
| | `loopformer` (`norm+gate`) | `11.25M` | `40.50` | `928.5` | `2.2181` | `2.4885` | `2.0187` | `2.3249` | Strongest LM collapse (`r=1..12` flat), but best `carry_add` ID |
| **3f. `M_cap`** | `mcap = 0.50` (`512`) | `11.25M` | `45.53` | `1147.4` | `2.2112` | `2.4845` | `2.0030` | `2.3187` | `ovf = 0.0%`, wasted `+338 MiB` slab & `+32%` time |
| | **`mcap = 0.25` (`256`)** | `11.25M` | `34.45` | `809.1` | **`2.1984`** | `2.4789` | **`1.9911`** | **`2.3150`** | **Sweet spot:** `F = 0.154`, `ovf = 0.0%` |
| | `mcap = 0.16` (`160`) | `11.25M` | `30.20` | `682.2` | `2.2454` | `2.5168` | `2.0597` | `2.3618` | **Overflow cliff:** `ovf = 70.6%` truncates late chunks |
| | `mcap = 0.10` (`104`) | `11.25M` | `26.76` | `597.7` | `2.2025` | **`2.4750`** | `2.0064` | `2.3232` | `ovf = 94.9%` — bypasses core onto Mamba-2 byte skip! |

**Why Both `3b` (TBPTT) and `3d` (Core LR) Reverse Classical Intuitions:**
Inspecting the exact step-1199 component gradient norms explains *both* reversals simultaneously: in H-Net, the byte embedding (`77.8%`), Mamba-2 encoder (`45.4%`), and decoder (`41.0%`) receive direct supervision via the outer byte residual skip `W_res x_enc`, leaving the main looped core with only **`1.78%`** of total gradient norm (`0.00537 / 0.3018`). Consequently:
- Cutting core BPTT (`tbptt_k1, detach_prelude=True`) does **not** starve the byte encoder (`s0_enc` remains `96.6%` of full BPTT!)—instead it eliminates noisy multi-step recurrence gradients, *increasing* `s0_router` gradient norm by `+37%` (`0.00068 → 0.00093`) and core gradient norm by `+17%` (`0.00537 → 0.00630`) while slashing slab VRAM by **`-36.3%`** and running **`1.40×` faster**!
- Damping `core_lr_scale` to `0.5`/`0.25` (standard for standalone looped Transformers where `r` copies of the core accumulate `r×` gradient) **starves an already under-driven core**, monotonically degrading BPB (`2.2014 → 2.2108 → 2.2253 → 2.2570`); boosting `core_lr_scale = 2.0` counteracts the residual bypass!
- Even the eerie non-monotonicity in `3f` (`mcap=0.10` beating `mcap=0.16`, `2.2025` vs. `2.2454`) has a crisp mechanistic cause: at `70.6%` overflow (`mcap=0.16`), sequences suffer stochastic mid-document truncation noise, whereas at `94.9%` overflow (`mcap=0.10`), the model quickly gives up on the truncated core and learns to route predictively through the clean Mamba-2 byte skip!

### 5.3 Experiment 4 — Test-Time Depth Scaling ($r_{\text{test}} \in \{1, 2, 3, 4, 6, 8, 12\}$)

Evaluating 7 trained checkpoints (all $r_{\text{train}} = 4$, including a fresh WSD `r=2→4` elastic run) across 49 fixed-weight `r_test` sweeps exposes **The Residual-Bypass Fixed-Point Trap** and its boundary conditions:

| Trained Checkpoint ($r_{\text{train}}=4$) | `r=1` | `r=2` | `r=3` | **`r=4` (train)** | `r=6` | `r=8` | `r=12` | $\Delta(r=1\to 4)$ | Behavior |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `exp3e_huginn` (fixed) | `2.2108` | `2.2109` | `2.2108` | `2.2108` | `2.2108` | `2.2108` | `2.2108` | `0.0000` | **1-step fixed-point collapse** |
| `exp3e_loopformer` (fixed) | `2.2180` | `2.2180` | `2.2180` | `2.2181` | `2.2180` | `2.2180` | `2.2180` | `+0.0001` | **1-step fixed-point collapse** |
| `exp4_wsd_elastic_r2_to_r4` | `2.1736` | `2.1736` | `2.1737` | `2.1737` | `2.1737` | `2.1737` | `2.1737` | `+0.0001` | Better overall BPB via WSD, still flat |
| `exp3e_none` (no injection) | `2.1894` | `2.1887` | `2.1885` | **`2.1885`** | `2.1887` | `2.1888` | `2.1891` | `-0.0009` | Mild real trajectory (`-0.019 BPB` on casing `r=1→4`) |
| `exp2_fixed_prior` (uniform) | `2.1670` | `2.1658` | `2.1655` | **`2.1654`** | `2.1655` | `2.1656` | `2.1659` | `-0.0016` | Shallow trajectory (`-0.015 BPB` on casing `r=1→4`) |
| **`exp2_entropy_coupled`** | `2.2354` | `2.2247` | `2.1887` | **`2.1223`** | `2.2165` | `2.2175` | `2.2188` | **`-0.1131`** | **Shatters trap (`r=1..4`!), miscalibrates at `r>4`** |
| `exp1c_looped_hnet1_smol` *(ID EM / OOD EM)* | `91.9% / 7.2%` | `92.6% / 7.2%` | `92.6% / 7.2%` | `92.6% / 7.2%` | `92.6% / 7.2%` | `92.6% / 7.2%` | `92.6% / 7.2%` | `+0.7 pp` ID | Flat beyond `r=2`; extra loops don't fix OOD |

**Honest Boundary Condition on `entropy_coupled` Extrapolation:** While `entropy_coupled` delivers a massive **`-0.1131 BPB`** progressive gain from `r=1 → 4` (`-0.137 BPB` on `casing_spongebob`, `-0.075 BPB` on `multilingual_utf8`), extending to `r_test > r_train` (`r=6, 8, 12`) causes a jump back to `2.2165–2.2188` because its kernel positions $k/(r_{\text{test}}-1)$ rescale step-4 weights onto unseen step indices (`k=5..12`)! Anchoring the coupling kernel to absolute step index `k` (clamped at $r_{\text{train}}$) rather than normalized $k/(r-1)$ is an immediate, clean remedy.

### 5.4 Experiment 5 — Verbatim 2-D Byte-Level Compute Maps (`exp2_entropy_coupled`)

Below are **verbatim** 2-D spatial $\times$ depth allocations emitted by `diagnostics.extract_2d_compute_map()` on unseen validation snippets (pipe `|` = learned H-Net byte chunk boundary; `[r=x.x]` = expected recurrent core depth $E[r_j]$):

- **C++ (`nemotron_cpp`, `mean_len = 3.56 B`, `E[r] = 2.94 ± 0.62`, `Spearman = -0.952`):**
  ```text
  #|[r=3.6]include|[r=1.6] |[r=3.6]<io|[r=3.1]st|[r=3.0]re|[r=3.4]a|[r=3.2]m>\n#include|[r=1.8] |[r=3.6]<vec|[r=2.8]to|[r=3.4]r>\n#include|[r=1.8] |[r=3.6]<ope|[r=2.8]ncv2/opencv.hp|[r=1.8]p|[r=3.3]>
  ```
  Boilerplate `#include` and predictable path suffix `ncv2/opencv.hp` compress into long shallow chunks (`[r=1.6–1.8]`), while unpredictable header stems (`<io`, `<vec`, `<ope`) split finely and trigger maximum depth (`[r=3.1–3.6]`).
- **Carry Addition (`algo_carry_add`, `mean_len = 3.92 B`, `E[r] = 2.83 ± 0.78`, `Spearman = -0.947`):**
  ```text
  955969+949798|[r=1.8]=|[r=3.6]1|[r=3.5]905767|[r=2.0]\n8|[r=3.4]1|[r=3.6]26+6060|[r=1.6]=|[r=3.6]1|[r=3.6]4186|[r=2.2]
  ```
  Input addends `955969+949798` compress into a single shallow chunk (`[r=1.8]`), followed by a sharp **depth spike right at `=` (`[r=3.6]`) and the leading carry digit `1` (`[r=3.5–3.6]`)**!
- **Multilingual Japanese UTF-8 (`enwik8_multilingual`, `mean_len = 65.0 B`, `E[r] = 1.85`):**
  ```text
  [[ja:ヘンリー・マウントバッテン＝ウィンザー]]\n|[r=1.8]
  ```
  Unlike BPE—which fragments non-ASCII UTF-8 bytes by `1.69×`—H-Net preserves the entire 65-byte Japanese interwiki link intact with zero mid-codepoint slicing.

---

## 6. Blackwell Systems Co-Design & 3-Way Cross-Card Parity (RQ5)

### 6.1 Flat Depth-1 `IF` + Gated `WHILE` 2-D Decode Across RTX 5070 Ti, B200 & B300

Using our new `sleek.graph.conditional.StagedConditionalGraphRunner`, the entire autoregressive byte-level decoder—Mamba-2 byte encoder + router (`child`), conditional spatial chunk execution (`IF`), recurrent core loop with optional convergence/Ouro early exit (`WHILE`, gated via pure-PTX `sleek_gated_while_step`), and byte decoder (`child`)—executes inside **one flat depth-1 `CUDAGraph`** (`max_conditional_depth == 1`, `0` host syncs, `0` `MEMCPY` nodes, `0 B` spills across all 15 `decode_2d` PTX kernels).

Every single one of the **14 decode configurations** (`seq_len = 64`, `seed = 2026`, `shared_terminal` KV) produced **0-bit exact parity** between eager host-sync execution and flat async `CUDAGraph` execution—and **identical bit-exact SHA-256 digests across all three Blackwell generations (`RTX 5070 Ti sm_120a` == `B200 sm_100` == `B300 sm_103`)**:
`summary_sha256 = a97ec73cffb18a0970769ed479dbd5f8082ff9e7d5aae2899d6683740cf1b132`.

| Decode Config (`seq=64`, `4.46 MiB` Core Arena) | Chunks (Skip %) | Iters/Chunk | RTX 5070 Ti `µs/B` (vs. Eager) | B200 `µs/B` (vs. Eager) | B300 `µs/B` (vs. Eager) | 3-Way Bit-Exact |
|---|---:|---:|---:|---:|---:|:---:|
| `s1_r1_fixed_l2on` | `31 (51.6%)` | `1.00` | `147.8` (`29.2×`) | `218.5` (`9.3×`) | `214.7` (`9.6×`) | **PASS** |
| `s1_r2_fixed_l2on` | `31 (51.6%)` | `2.00` | `201.9` (`25.0×`) | `297.2` (`8.0×`) | `288.2` (`8.5×`) | **PASS** |
| `s1_r4_fixed_l2on` | `31 (51.6%)` | `4.00` | `310.4` (`21.1×`) | `454.9` (`6.9×`) | `435.2` (`7.2×`) | **PASS** |
| `s1_r7_fixed_l2on` / `l2off` | `31 (51.6%)` | `7.00` | `499.1 / 475.7` (`17.6×`) | `691.3 / 691.3` (`6.3×`) | `655.6 / 655.5` (`6.3×`) | **PASS** |
| `s1_r7_convergence_l2on` | `31 (51.6%)` | `2.00` | `203.8` (`24.3×`) | `290.2` (`8.6×`) | `294.3` (`8.2×`) | **PASS** |
| `s1_r7_ouro_l2on` | `31 (51.6%)` | `3.65` | `290.2` (`21.5×`) | `424.0` (`7.3×`) | `407.7` (`7.2×`) | **PASS** |
| `s2_r1_fixed_l2on` | `15 (76.6%)` | `1.00` | `150.0` (`29.3×`) | `219.8` (`10.1×`) | `222.3` (`9.6×`) | **PASS** |
| `s2_r4_fixed_l2on` | `15 (76.6%)` | `4.00` | `233.0` (`23.4×`) | `335.7` (`8.2×`) | `337.7` (`7.9×`) | **PASS** |
| `s2_r7_fixed_l2on` / `l2off` | `15 (76.6%)` | `7.00` | `316.0 / 316.1` (`20.6×`) | `451.5 / 451.5` (`7.2×`) | `452.8 / 452.7` (`7.0×`) | **PASS** |
| `s2_r7_convergence_l2on` | `15 (76.6%)` | `2.00` | `177.9` (`26.7×`) | `256.4` (`9.4×`) | `262.7` (`8.8×`) | **PASS** |
| `s2_r7_ouro_l2on` | `15 (76.6%)` | `4.13` | `235.8` (`23.4×`) | `337.5` (`8.2×`) | `349.6` (`7.6×`) | **PASS** |

- **2-D Latency Synergy:** At `r=7`, 2-stage H-Net (`76.6%` main-core skip rate) cuts latency by **`-36.7%`** on RTX 5070 Ti (`499.1 → 316.0 µs/B`) and **`-34.7%`** on B200 (`691.3 → 451.5 µs/B`), and Ouro dynamic early exit (`4.13` iters/chunk) trims another **`-25.4%`** (`316.0 → 235.8 µs/B` on 5070 Ti; `451.5 → 337.5 µs/B` on B200).
- **Honest Hardware Nuance:** (1) At `BS=1`, tiny launch-latency-bound kernels run `~1.4×` faster in absolute `µs/B` on high-clock desktop RTX 5070 Ti (~2.8 GHz) than datacenter SXM B200/B300, whereas B200/B300 dominate batched training (`24.66 ms` at `32M / L=2048` vs. `34.22 ms` at `11M / L=1024` on 5070 Ti). (2) At `4.46 MiB` core arena size, `l2on ≈ l2off` because the weights already reside naturally in L2 (`48 / 126 / 192 MiB`); persistence pinning matters only once looped core arenas reach `32–160 MiB` (at `3B` scale).

### 6.2 `SmolLM3-3B` Static-Slab Training VRAM & KV Collapse (`$0.00` Exact Planner)

Using Sleek's exact static-slab planner (`smollm3_3b_plan`, 36 effective SmolLM3 layers, `BS=1`, `L=4,096` tokens vs. `L=16,384` raw bytes):

| `SmolLM3-3B` Architecture Plan | Unique Params | Emb Params | Seq (`L → M_cap`) | `r` | Params + Grads + Opt (GB) | Slab Peak (Savings) | Total VRAM (AdamW / AdamW+SR) | Fits 16 GB RTX 5070 Ti? |
|---|---:|---:|---:|---:|---:|---:|---:|:---:|
| `bpe_smol` (dense 36L) | `3.075B` | `262.7M` | `4096 → 4096` | 1 | `55.35 GB` | `14.75 GB (81.3%)` | `70.11 GB` / `57.81 GB` | No |
| `looped_bpe_smol` (`r=7`) | `1.200B` | `262.7M` | `4096 → 4096` | 7 | `21.60 GB` | `2.35 GB (97.3%)` | `23.96 GB` / `19.16 GB` | No |
| `hnet1_smol` (dense 36L) | `2.868B` | `0.3M` | `16384 → 3072` | 1 | `51.62 GB` | `12.68 GB (85.1%)` | `64.30 GB` / `52.83 GB` | No |
| `hnet2_smol` (dense 36L) | `2.904B` | `0.3M` | `16384 → 2048` | 1 | `52.26 GB` | `9.32 GB (86.8%)` | `61.59 GB` / `49.97 GB` | No |
| **`looped_hnet1_smol` (`r=9`)** | **`0.368B`** | **`0.3M`** | `16384 → 3072` | 9 | **`6.61 GB`** | **`3.71 GB (96.1%)`** | **`10.33 GB` / `8.86 GB`** | **YES (`6.8×` collapse!)** |
| **`looped_hnet2_smol` (`r=9`)** | **`0.404B`** | **`0.3M`** | `16384 → 2048` | 9 | **`7.26 GB`** | **`4.19 GB (94.8%)`** | **`11.46 GB` / `9.84 GB`** | **YES (`6.1×` collapse!)** |

At inference, multiplying **H-Net's `6×`–`9×` spatial sequence compression** × **SmolLM3's `4×` GQA** × **`shared_terminal` `r=9` KV collapse** yields **`324×`–`576×` total KV-cache reduction per raw byte** relative to a dense byte-level Transformer.

---

## 7. Practical Recipe, Limitations & Future Work

**Distilled Looped H-Net Smol Recipe (From Our Empirical Reversals):**
1. **Drop Transformer Prelude/Coda** (`0 + L_core × r + 0`) — Mamba-2 byte stages already serve as natural local feature extractors (`Exp 3a`).
2. **Use `tbptt_k1 (detach_prelude=True)`** (`-36.3%` slab VRAM, `1.40×` faster, better BPB, zero encoder starvation; `Exp 3b`).
3. **Keep `chunk_index_3_1` `3:1 RoPE:NoPE`** and avoid `byte_offset` jitter (`Exp 3c`).
4. **Boost `core_lr_scale = 2.0`** to counter the outer Mamba-2 residual-skip gradient imbalance (`Exp 3d`).
5. **Prevent the 1-Step Fixed-Point Trap:** Avoid plain Huginn/LoopFormer injection (`Exp 3e`, `Exp 4`); use either `injection_mode="none"` + strong-KL Ouro (`mor_w = 0.05`) or **`entropy_coupled` with `stop_gradient(P_j)`** and absolute step-index clamping.
6. **Size `M_cap` at `1.5×` expected chunks (`mcap = 0.25`)** to avoid the `M_cap` overflow cliff (`Exp 3f`).

**Honest Limitations & Immediate Next Steps:**
- **Training Horizon & Scale:** Local runs trained for `16–20M` bytes (`11M–35M` params) and B200 verification ran `250` steps (`2.05M` bytes at `32M–90M` params) under our `$1.50` budget cap (`$0.78` spent). Testing whether the `looped_hnet` Iso-FLOP advantage widens across `100M+` bytes and `300M–1B` parameters is an open scaling question.
- **Detached `entropy_coupled` (`stop_gradient(P_j)`):** Isolating our discovered *Spatial-Depth Feedback Drift* (`F = 0.299`, `91.9%` overflow) by detaching $P_j$ and anchoring absolute step indices for `r_test > r_train` extrapolation is the highest-leverage immediate ablation.
- **Wall-Clock Intensity Tax:** Fusing Mamba-2 byte-stage projections into Blackwell Tensor Core MXFP8/NVFP4 GEMMs (deferred cleanly from Round 104's BF16 baseline) directly targets the `2.1×–2.6×` step-time gap versus BPE.

---

## 8. Reproducibility & Saved Receipts

All JSON receipts, configurations, tests, and Modal cost logs are persisted verbatim:
- **RTX 5070 Ti Campaign (`$0.00`):** `results/exp1a_factorial.json`, `results/exp1b_enwik8.json`, `results/exp1c_algorithmic.json`, `results/exp2_router_coupling.json`, `results/exp3_ablations.json`, `results/exp4_test_time_scaling.json`, `results/exp5_mechanistic.json`, `results/exp6_decode_2d.json`, and merged `results/results_rtx5070ti.json`.
- **Modal B200 & B300 Air-Gapped Receipts (`$0.78` total R104 spend; `$0.279` clean B200+B300 run; `$0.370` R107 1,800-step B200 crossover):** `results/modal_b200_r104.json`, `results/modal_b300_r104.json`, `results/modal_b200_r107_v2.json`.
- **Round 107 v2 Local RTX 5070 Ti Receipts (`$0.00`):** `results/exp5_hw_profile_rtx5070ti.json`, `results/exp2_v2_coupling_and_bypass.json`, `results/exp4_v2_extrapolation.json`, `results/exp1a_v2_factorial.json`, `results/exp1b_v2_enwik8.json`, `results/exp1c_v2_algorithmic_ood.json`.
- **Re-run Commands:**
  ```bash
  # 1. Materialize 328 MB real multi-domain corpora (outside git)
  python prepare_corpora.py --out-dir ./r104_corpora

  # 2. Run CPU test suites (zero PyTorch)
  SLEEK_DSL_BLOCK=torch pytest -q tests/

  # 3. Run full 6-experiment local Blackwell campaign (Round 104) or v2 sweeps (Round 107)
  SLEEK_DSL_BLOCK=torch python run_experiments.py --exp all --scale rtx_20m
  SLEEK_DSL_BLOCK=torch python run_experiments.py --exp 2v2,4v2,1av2,1bv2,1cv2,hw_prof --scale rtx_20m --workers 2

  # 4. Precompile sm_100f bundle locally ($0) & dispatch air-gapped Modal B200 v2 crossover
  SLEEK_DSL_BLOCK=torch python run_modal.py --precompile-only --target sm_100f --v2-crossover --steps 1800 --train-slice-bytes 16777216 --v2-reslr-scale 0.25 --v2-ratio-weight 0.50
  SLEEK_DSL_BLOCK=torch python run_modal.py --run --gpus b200 --target sm_100f --v2-crossover --steps 1800 --train-slice-bytes 16777216 --v2-reslr-scale 0.25 --v2-ratio-weight 0.50 --max-usd 1.00
  ```

---

## 9. Round 107 v2 Study: Unconfounded 2-D Depth, Residual-Bypass Cure, `nsys`/`ncu` Roofline & 60M B200 Crossover

Round 107 directly closed the four reviewer gaps identified in Round 104 while overhauling host/GPU utilization (sustaining **100% GPU utilization** on RTX 5070 Ti via global kernel caching, `Trainer.reset_weights` at `47 ms`, `ForwardEvalRunner.load_params` reuse, `BatchPrefetcher`, and `--workers 2`).

### 9.1 Hardware Track #5 — `nsys` / `ncu` Profiling & Utilization Overhaul (`exp5_hw_profile_rtx5070ti.json`)

- **Telemetry Bug Caught by `nsys`:** Round 104's single-CTA `r104_step_delta_l2` looped sequentially over `M=1024` rows with 2 `bar.sync 0` calls/row, burning `437 µs × 3 = 1.31 ms/step` (`6.1%` of total step!). Replacing it with a deterministic 2-stage multi-CTA **1-warp-per-row** PTX kernel (`r107_step_delta_l2_s1/s2`, `31` regs, `0 B` spills) cut execution to **`8.32 µs`** (**`52.5×` speedup**), while our new `r107_entropy_coupled_v2_weights` takes just **`3.33 µs`** (`36` regs, `0 B` spills).
- **Root Cause of the Byte-Stage Wall-Clock Tax (`ncu` Roofline):** `sleek_causal_conv1d_bwd_dw_k4` (`409.3 µs × 8 calls = 3.27 ms/step`, `9.0%` of the entire training step — ~25% of the gap vs. BPE!) is **L2-bound (`85.50%` L2 throughput vs. `4.95%` DRAM and `5.85%` SM, `40` regs)** due to cross-sequence `dw` reduction contention.
- **PDL A/B (`CUDAGraph.upgrade_pdl_edges()`):** Upgraded `1,884` edges on `looped_hnet1_r107_ec_v2` cleanly (`36.363 ms` vs. `36.388 ms`, `+0.07%` — neutral because the graph is GEMM/Conv1d-bound rather than launch-latency-bound).
- **Exclusive RTX 5070 Ti Step Latencies (`rtx_20m`, `BS=8`, `micro_steps=1`):** `bpe_smol` `16.07 ms` (`391.2 MiB` slab), `hnet1_smol` `32.47 ms` (`803.1 MiB`), `looped_hnet1_r107_ec_v2` `36.52 ms` (`914.5 MiB`, warm `make_trainer` **`2.12 s`** vs. `89.9 s` cold = `42×` faster, `reset_weights` **`47.0 ms`**), `looped_hnet1_r107_tbptt_k1` **`25.38 ms`** (`584.3 MiB`, narrowing the BPE step gap to `1.58×`).

### 9.2 Fix #1 — Unconfounded `entropy_coupled_v2`, Residual-Bypass Cure & `r_test = 1..12` Extrapolation (`exp2_v2` & `exp4_v2`)

Inspecting `model.py` revealed a deeper mechanism behind Round 104's *Spatial-Depth Feedback Drift*: `chunk_starts/ends/p_chunk` were *already* `stop_gradient`-wrapped, so the drift was **zero-order depth-incentive gaming** (raising `F` boosted `E[r]` for every chunk) *plus* **LM gradient overpowering Cartesia's weak `ratio_loss_weight = 0.03`** once the looped core actually woke up.

`entropy_coupled_v2` adds: (i) **per-sequence zero-mean standardization** (`z_j = (s_j - μ_b)/√(σ_b² + 10⁻⁴)`, `u_target = σ(z_j)`) so uniformly inflating `F` yields **zero** depth gain (`E[r]` locked to `~2.51–2.55`); and (ii) an **absolute step-index kernel** (`u_k = k / max(1, r_train - 1)`) so `r_test > r_train` keeps steps `0..r_train-1` calibrated. Paired with **`residual_proj_lr_scale = 0.25`** (slowing the outer Mamba-2 bypass `W_res` by `4×` to raise `core/total` gradient norm `2.8×`) and **`ratio_loss_weight = 0.50`** (`1,500` steps, `r=4`, `injection=none`, `core_lr=2.0`):

| Arm (`1,500` steps, `r_train = 4`) | `mixed_val` BPB | `F_s0` | Overflow | $E[r]$ | `Spearman` | `core/tot` | `r=1` | `r=2` | `r=3` | **`r=4`** | `r=12` | $\Delta(1\to 4)$ | $\Delta(4\to 12)$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `fixed_r4_bptt` | `2.1321` | `0.1625` | `0.7%` | `4.00` | `0.000` | `0.014` | `2.1328` | `2.1321` | `2.1320` | `2.1321` | `2.1329` | `-0.0007` | `+0.0008` |
| `fixed_r4_reslr025_r35` | `2.1283` | `0.1629` | `0.0%` | `4.00` | `0.000` | `0.038` | `2.1299` | `2.1283` | `2.1283` | `2.1283` | `2.1283` | `-0.0016` | `+0.0000` |
| `ouro_strong_m05` | `2.1440` | `0.1488` | `0.0%` | `1.00` | `0.000` | `0.017` | `2.1440` | `2.1440` | `2.1440` | `2.1440` | `2.1440` | `0.0000` | `0.0000` |
| `ec_v1_confounded` | `2.0620` | `0.3748` | `94.9%` | `3.18` | `-0.935` | `0.024` | `2.2303` | `2.2217` | `2.2397` | `2.0620` | `2.2081` | `-0.1683` | **`+0.1461`** *(blowup)* |
| `ec_v2_tbptt_k1` *(negative)* | `2.1522` | `0.1568` | `0.0%` | `2.50` | `-0.939` | `0.003` | `2.1522` | `2.1522` | `2.1522` | `2.1522` | `2.1522` | `0.0000` | `0.0000` |
| `ec_v2_base` (`ratio_w=0.03`) | `2.0864` | `0.3179` | `94.1%` | `2.54` | `-0.939` | `0.016` | `2.1909` | `2.1708` | `2.1461` | `2.0864` | `2.0873` | `-0.1045` | `+0.0009` |
| `ec_v2_r10` (`ratio_w=0.10`) | `2.0511` | `0.2655` | `86.8%` | `2.53` | `-0.953` | `0.041` | `2.2333` | `2.2169` | `2.1549` | `2.0511` | `2.0520` | `-0.1822` | `+0.0009` |
| `ec_v2_reslr025` (`ratio_w=0.03`) | `2.0239` | `0.3631` | `94.9%` | `2.54` | `-0.932` | `0.039` | `2.1973` | `2.1857` | `2.1805` | `2.0239` | `2.0239` | `-0.1733` | `-0.0001` |
| `ec_v2_reslr025_r25` (`ratio_w=0.25`) | **`2.0108`** | `0.2346` | `51.5%` | `2.53` | `-0.965` | `0.035` | `2.3924` | `2.2477` | `2.1858` | **`2.0108`** | `2.0110` | **`-0.3816`** | `+0.0002` |
| **`ec_v2_reslr025_r50` (`ratio_w=0.50`, clean winner)** | **`2.0954`** | **`0.1941`** | **`0.0%`** | **`2.51`** | **`-0.956`** | `0.023` | `2.2871` | `2.2100` | `2.1355` | **`2.0954`** | **`2.0966`** | **`-0.1917`** | **`+0.0012`** |

*Key scientific takeaways:* (1) `ec_v2_tbptt_k1` proves a crucial interaction: detaching `accum_h` before the final step starves multi-depth mixtures (`core/tot = 0.003`, flat `2.1522`), so `tbptt_k1` helps `fixed`-depth readout only, whereas multi-depth `ec_v2` requires full BPTT (`checkpoint_core=True`). (2) `ec_v2_reslr025_r50` achieves **zero overflow (`0.0%`)**, **zero depth inflation (`E[r] = 2.51`)**, **`-0.1917 BPB` monotonic depth scaling `r=1 → 4`**, and **zero `r_test=12` degradation (`+0.0012` vs. `+0.1461` in v1)** while beating `fixed_r4_reslr025_r35` by `-0.0329 BPB` at identical zero overflow.

### 9.3 Fix #2 — Main 3-Seed Iso-FLOP Factorial & Canonical `enwik8` with Winning v2 Recipe (`3,500` Steps, `28.7M` Bytes/Run)

Applying the zero-overflow v2 recipe (`entropy_coupled_v2` + `injection=none` + `core_lr=2.0` + `residual_proj_lr_scale=0.25` + `ratio_loss_weight=0.50`, full BPTT) across **3 seeds × 3,500 steps** (`exp1a_v2_factorial.json`) and canonical **`enwik8`** (`exp1b_v2_enwik8.json`, exclusive `--class perf`):

| Iso-FLOP Variant (`rtx_20m`, `3,500` steps) | Params | `exp1a_v2` Mixed BPB (3 seeds) | FineWeb | Code | `enwik8` (mixed) | `F_s0` / Ovf | `typos` / `casing` $\Delta$ | `exp1b_v2` `enwik8` Val / **Test** | `exp1b_v2` `ms/step` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `bpe_smol` | `19.93M` | `1.8349 ± 0.0393` | `2.2028` | **`1.4950`** | `1.9721` | `—` | `+1.191 / +3.739` | `1.8311` / `1.9079` | `17.54` |
| `looped_bpe_smol` *(full BPTT)* | `11.02M` | `1.9393 ± 0.0096` | `2.3137` | `1.6152` | `2.0785` | `—` | `+1.119 / +3.671` | `1.8430` / `1.8998` | `16.82` |
| `hnet1_smol` | `26.73M` | `1.9500 ± 0.0177` | `2.2671` | `1.6845` | `2.0729` | `0.159 / 0.0%` | `+1.113 / +3.295` | `1.8870` / `1.9318` | `32.55` |
| `hnet2_smol` | `35.48M` | `1.9430 ± 0.0079` | `2.2592` | `1.6730` | `2.0664` | `0.329 / 0.0%` | `+1.108 / +3.342` | `—` | `—` |
| **`looped_hnet1_smol` (v2)** | **`11.25M`** | **`1.8014 ± 0.0758`** | **`2.0772`** | `1.5914` | **`1.9191`** | **`0.195 / 1.5%`** | **`+1.084 / +3.234`** | **`1.7636` / `1.8327`** | **`32.18`** |
| `looped_hnet2_smol` (v2) | `12.26M` | `1.9302 ± 0.0047` | `2.2475` | `1.6581` | `2.0555` | `0.322 / 0.0%` | `+1.110 / +3.228` | `1.8717` / `1.9156` | `35.85` |

- **`looped_hnet1_smol` (v2, `11.25M`) wins outright on BOTH multi-domain (`1.8014` vs. BPE `1.8349`, dense `hnet1_smol` `1.9500`, `looped_bpe_smol` `1.9393`) AND canonical `enwik8` (`1.8327` test BPB vs. BPE `1.9079` `-0.0752` and dense `hnet1_smol` `1.9318` `-0.0991`)** while using `43.5%` fewer params than BPE and `57.9%` fewer params than `hnet1_smol` (and running slightly faster than `hnet1_smol`, `32.18` vs. `32.55 ms/step`, `0.0%` overflow on `enwik8`!).
- *Honest architectural negative caught & fixed:* Applying `tbptt_k1 (detach_prelude=True, injection=none)` to `looped_bpe_smol` severed 100% of gradient flow to `embed_weight` (collapsing BPB to `3.2211`) because standalone BPE lacks H-Net's outer byte residual skip. Restoring full BPTT brought `looped_bpe_smol` cleanly to `1.9393 ± 0.0096`.

### 9.4 Fix #4 — Algorithmic OOD Generalisation & RoPE Position Jitter (`exp1c_v2_algorithmic_ood.json`, `3,000` Steps)

| Arm (`3,000` steps) | ID BPB / EM | `carry` / `brack` / `var_b` / `char` ID | OOD BPB / EM | `var_bind` OOD EM | `char_count` OOD EM | `r_test` ID EM (`r=1 → 2 → 4 → 12`) |
|---|---:|---|---:|---:|---:|---|
| `bpe_smol` | `0.3197 / 87.8%` | `94.6 / 99.2 / 96.1 / 62.8%` | `5.905 / 6.2%` | `3.9%` | `21.5%` | `—` |
| `hnet1_smol` | **`0.0886 / 94.0%`** | `98.4 / 99.2 / 98.4 / 76.6%` | `7.139` / **`8.8%`** | **`21.9%`** | `13.2%` | `—` |
| `looped_hnet1_v2` | `0.0933 / 92.1%` | `97.7 / 99.2 / 98.4 / 75.8%` | `7.163 / 6.6%` | `7.0%` | `20.2%` | `91.3 → 92.1 → 92.1 → 92.2%` |
| `looped_hnet1_v2_jitter` (`jitter=128`) | `0.0904 / 92.4%` | **`99.2 / 100.0 / 98.4`** `/ 73.4%` | `7.898 / 7.6%` | `12.5%` | `18.6%` | **`67.2 → 93.0 → 92.4 → 91.9%`** |
| `looped_bpe_v2_jitter` (`jitter=64`) | `0.4201 / 84.9%` | `91.5 / 99.2 / 96.1 / 53.5%` | **`5.495`** `/ 5.6%` | `4.7%` | `17.7%` | `74.0 → 82.1 → 84.9 → 78.6%` *(degrades)* |

Adding `rope_pos_jitter=128` lifted `looped_hnet1_v2` OOD `var_bind` EM from `7.0% → 12.5%` (`3.2×` BPE's `3.9%`) and delivered a `+25.2 pp` real recurrent depth jump on ID (`67.2%` at `r=1` → `93.0%` at `r=2`, remaining stable through `r=12` where `looped_bpe_v2_jitter` drops `-6.3 pp`). *Honest negative:* unseen-length `carry_add` (`5–6` digits) and `bracket_depth` (`5–7` depth) remain `0.0%` EM across all 5 architectures at 3,000 steps.

### 9.5 Fix #3 — True Crossover-Scale Modal B200 Run (`b200_60m`, `1,800` Steps = `14.75M` Bytes/Model, `$0.3700`)

Running 4 `b200_60m` Iso-FLOP arms (`113.25–114.25 MFLOP/B`, `0.88%` spread, `BS=4`, `L=2048` byte / `640` BPE, `1,800` steps) in **one air-gapped `sm_100f` Modal B200 container** (`$0.3700`, `155.84 s` worker time, `ptxas_invocations = 0`, `torch_imported = False`, `155` cubins + `44` AOT `.so` with `0 B` spills):

| B200 `b200_60m` Variant (`1,800` steps) | Unique Params | Eff. L | `ms/step` | VRAM (MiB) | `mixed_val` BPB | `fineweb` | `code` | `enwik8` | Overflow / Parity | Trajectory (`300 → 600 → 900 → 1200 → 1500 → 1800`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|:---:|---|
| `bpe_smol` | `56.64M` | 8 | **`9.38`** | `1541.0` | `2.0468` | `2.2945` | `1.7185` | `2.2530` | `— / 0-bit` | `2.610 → 2.413 → 2.284 → 2.258 → 2.141 → 2.047` |
| `hnet1_smol` | `89.72M` | 12 | `20.97` | `2695.3` | `2.0350` | `2.2546` | `1.7385` | `2.1911` | `0.0% / 0-bit` | `2.849 → 2.496 → 2.353 → 2.274 → 2.210 → 2.035` |
| **`looped_hnet1_smol_v2`** | **`32.29M`** | 12 | `20.34` | `1712.6` | **`1.8009`** | **`1.9688`** | **`1.5597`** | **`1.9553`** | **`0.0% / 0-bit`** | `2.895 → 2.416 →` **`2.266 → 2.104 → 1.995 → 1.801`** |
| `looped_hnet2_smol_v2` | `36.91M` | 16 | `24.64` | `1918.8` | `2.0216` | `2.2499` | `1.7130` | `2.1928` | `0.0% / 0-bit` | `2.810 → 2.487 → 2.342 → 2.251 → 2.207 → 2.022` |

- **Decisive 60M-Scale Crossover Past Step 900:** With `43.0%` fewer params than `bpe_smol` and `64.0%` fewer params than `hnet1_smol` (`-36.5%` VRAM, `3%` faster than `hnet1_smol`), **`looped_hnet1_smol_v2`** overtakes `bpe_smol` by step 900 (`2.266` vs. `2.284`) and widens the lead to **`-0.2459 BPB` vs. BPE** (`1.8009` vs. `2.0468`) and **`-0.2341 BPB` vs. dense `hnet1_smol`** (`2.0350`)—winning **every single domain including clean code (`1.5597` vs. `1.7185`, `-0.1588 BPB`)**, with active non-degenerate 2-D depth (`E[r] = 2.00 ± 0.42`, `step_deltas = [51950, 29835, 36140]`), exact target ratio loss (`ratio_loss / 0.50 = 1.000`), and `0.0%` overflow. *(Retracted in Round 109 — see Audit Erratum above and strictly causal Section 10 below: the `-0.246 BPB` jump was driven by `entropy_coupled_v2`'s non-causal `chunk_ends[j]` future-boundary leak.)*

---

## 10. Round 109 v3 Study: Audit Remediation, Strictly Causal 2-D Depth, Blackwell Optimization & 200M-Byte B200 Scaling

Every table in Section 10 is programmatically generated directly from saved JSON receipts via [`render_tables.py`](render_tables.py) (`python render_tables.py --check`), verifying `max_prefix_diff == 0.000e+00`, cross-document isolation `== 0.000e+00`, `verify_graph_parity(strict=True)` `0`-bit exactness, `ptxas_invocations == 0`, and `torch_imported == False`.

### 10.1 Audit Erratum: What Leaked in Round 104 / 107 and How v3 Eliminated It

A rigorous pre-publication audit caught five defects across Rounds 104–108, led by one critical causal leak:

1. **Future-`chunk_ends` Causality Leak (`entropy_coupled` v1 & `entropy_coupled_v2`):** Computing per-chunk difficulty from `chunk_len[j] = chunk_ends[j] - chunk_starts[j]` (plus sequence-wide `μ_b, σ_b` standardization across future chunks in v2) passed the exact distance to the *next* chunk boundary `chunk_ends[j]` into every byte `t < chunk_ends[j]` inside chunk `j`. Because H-Net's router places boundaries at high-surprise transitions (whitespace, punctuation, syntax boundaries), knowing `chunk_ends[j]` leaked future byte structure directly into the current chunk's depth readout — explaining why `entropy_coupled_v2` suddenly jumped `-0.246 BPB` ahead of both BPE and dense H-Net on B200 and `-0.075 BPB` on `enwik8`.
   - **Fix:** All legacy non-causal modes are quarantined behind `allow_noncausal_legacy=True` and replaced by three **strictly causal** depth mechanisms (`random_depth`, `ouro_deep_sup` in `two_step`/`full` modes, and `causal_pchunk_depth` using only `p_chunk[j]` at `chunk_starts[j]` with EMA-only standardization) plus an automated prefix-perturbation causality gate (`tests/test_causality_guard.py`) asserting `max_prefix_diff == 0.000e+00` and `doc0 <-> doc1 == 0.000e+00` on every run.
2. **Mamba-2 Byte-Stage & Router Fixes (`hnet-repro/mamba2_block.py` & `dc.py`):** Split `dt` projection from `conv1d` (`split_dt_proj=True`), enforced exact intra-document SSD state reset at `doc_id` boundaries (`reset_ssd_on_doc=True`), fixed `keep_residual_2d=True`, added `RouterHealthAccumulator` aggregating strictly masked `doc_id >= 0` positions across *all* eval batches (eliminating the Round 107 `last_aux` 88%-padding reporting bug), and fixed `sm_10x` attention backward scratch padding to `t_pad = ceil(T/128)*128` across `sleek/_compile.py`, `autograd/_gpu.py`, `remote/attn_bwd.py`, and `hnet-repro/dc.py` (`tests/autograd/test_attn_bwd_tpad.py`: `11/11` passed).
3. **Fair Baselines & Full Evaluation Splits:** Expanded the multi-domain corpus to **`300M` train bytes** (`r109_corpora_300m`), upgraded BPE to **`V = 16,384`** (`bpe_mixed_v16384.json`, `3.60 B/tok`), added explicit **`bpe_smol_lr2x`** LR-matched controls, scored **`enwik8`** across the **entire canonical `5,000,000`-byte `val` and `test` splits** (`4,999,425` / `4,999,372` scored bytes), and matched `Exp 1c` on exact raw training bytes (`22.90M` vs. `23.03M`).

### 10.2 Pre-Modal Blackwell Optimization Ladder (`RTX 5070 Ti` & `Modal B200` Gate 1)

Guided by `nsys` and `ncu` profiling before launching any long Modal runs, we landed seven generic Blackwell improvements in `sleek` (`dev`) plus vectorized PDL Mamba-2 v3 ops in `hnet-repro/`:
- Coalesced Split-T fused `causal_conv1d` (`7.92×–11.32×`, `700.9–750.7 GB/s`, eliminating the Round 107 `85.5%` L2-bound `dw` bottleneck)
- Warp-per-row SM-scaled `rmsnorm` + PDL (`3.64×–9.33×`, `822.5 GB/s`)
- 2-launch fused PDL multi-tensor grad-clip (`4.40×`, `751.3 GB/s`, replacing `~285` launches)
- Zero-copy `reshape` and `stop_gradient` views (`-200` to `-242` graph nodes)
- `act_grad_dtype="bfloat16"` + `custom_vjp(supports_bf16_act_grads=True)`
- Safe native-PDL graph wiring (`547–591` PDL edges; never calling `upgrade_pdl_edges()` blindly on mixed non-PDL graphs on 148-SM B200)
- `m_cap_ratio = 1.25` static chunk capacity and `sm_100f` 2-CTA `tcgen05` MXFP8 byte projections (`use_mxfp8_byte_proj=True`, `0`-bit graph parity).

### Table V3-1: Exclusive RTX 5070 Ti Hardware Optimization Ladder (`exp5_v3_hw_profile_rtx5070ti.json`)

| Arm (`rtx_20m`, `BS=8`, exclusive `--class perf`) | `act_grad` | `m_cap` | MXFP8 Byte | `ms/step` | Speedup vs Base | `MB/s` | Slab (MiB) | Total VRAM (MiB) | Graph Nodes | PDL Edges |
|---|---|---:|:---:|---:|---:|---:|---:|---:|---:|---:|
| `bpe_smol_v4096_base` | `float32` | `1.50` | No | `13.49` | — | `0.714` | `391.1` | `733.5` | `704` | `192` |
| `bpe_smol_v4096_opt` | `bfloat16` | `1.50` | No | `12.59` | — | `0.765` | `388.1` | `730.5` | `616` | `192` |
| `bpe_smol_v16384_base` | `float32` | `1.50` | No | `13.75` | — | `0.610` | `339.4` | `789.7` | `710` | `192` |
| `bpe_smol_v16384_opt` | `bfloat16` | `1.50` | No | `12.82` | — | `0.655` | `337.1` | `787.5` | `622` | `192` |
| `looped_hnet1_v3_base` | `float32` | `1.50` | No | `30.12` | `1.00×` | `0.272` | `1016.2` | `1209.7` | `2039` | `591` |
| `looped_hnet1_v3_pdl` | `float32` | `1.50` | No | `29.26` | `1.03×` | `0.280` | `1016.2` | `1209.7` | `2039` | `591` |
| `looped_hnet1_v3_bf16_actgrad` | `bfloat16` | `1.50` | No | `25.47` | `1.18×` | `0.321` | `963.2` | `1156.7` | `1797` | `579` |
| `looped_hnet1_v3_l2_persist` | `bfloat16` | `1.50` | No | `25.39` | `1.19×` | `0.322` | `963.2` | `1156.7` | `1797` | `579` |
| `looped_hnet1_v3_mcap125` | `bfloat16` | `1.25` | No | `24.50` | `1.23×` | `0.334` | `907.8` | `1101.3` | `1797` | `579` |
| `looped_hnet1_v3_mxfp8` | `bfloat16` | `1.25` | Yes | `22.13` | `1.36×` | `0.370` | `907.8` | `1101.3` | `1877` | `579` |
| `hnet1_smol_v3_opt` | `bfloat16` | `1.25` | No | `21.58` | — | `0.379` | `810.3` | `1269.4` | `1445` | `631` |

*Relative to Round 107's `36.52 ms/step`, `looped_hnet1_v3_mxfp8` reaches **`22.13 ms/step` (`1.65×` faster)**, narrowing the RTX 5070 Ti step-time ratio against `bpe_smol_v16384_opt` (`12.82 ms`) to `1.73×`.*

### Table V3-2: Air-Gapped Modal B200 Gate 1 Optimization Ladder (`modal_b200_r109_gate1_opt.json`, `$0.0824`, `ptxas=0`, `torch=False`)

| Batch | Arm (`b200_60m`, `sm_100f`) | `act_grad` | `m_cap` | MXFP8 Byte | `ms/step` | `eval` ms | `MB/s` | Slab (MiB) | Total VRAM (MiB) | Nodes (PDL) | Parity |
|---:|---|---|---:|:---:|---:|---:|---:|---:|---:|---:|:---:|
| `4` | `base` | `float32` | `1.50` | No | `14.13` | `3.86` | `0.580` | `1259.5` | `1814.4` | `1687 (555)` | **0-bit** |
| `4` | `+pdl` | `float32` | `1.50` | No | `14.13` | `3.85` | `0.580` | `1259.5` | `1814.4` | `1687 (555)` | **0-bit** |
| `4` | `+bf16_actgrad` | `bfloat16` | `1.50` | No | `12.96` | `3.86` | `0.632` | `1205.6` | `1760.5` | `1486 (547)` | **0-bit** |
| `4` | `+l2_persist` | `bfloat16` | `1.50` | No | `13.08` | `3.89` | `0.626` | `1205.6` | `1760.5` | `1486 (547)` | **0-bit** |
| `4` | `+mcap125` | `bfloat16` | `1.25` | No | `12.55` | `3.72` | `0.652` | `1100.2` | `1655.0` | `1486 (547)` | **0-bit** |
| `4` | `+mxfp8_byte_proj` | `bfloat16` | `1.25` | Yes | `12.42` | `3.78` | `0.660` | `1100.2` | `1655.0` | `1566 (547)` | **0-bit** |
| `4` | `bpe_smol_v16384` | `bfloat16` | `1.50` | No | `5.68` | `1.61` | `1.321` | `533.9` | `1614.5` | `622 (200)` | **0-bit** |
| `16` | `base` | `float32` | `1.50` | No | `34.11` | `7.84` | `0.961` | `5038.2` | `5593.7` | `1687 (555)` | **0-bit** |
| `16` | `+pdl` | `float32` | `1.50` | No | `34.16` | `7.77` | `0.959` | `5038.2` | `5593.7` | `1687 (555)` | **0-bit** |
| `16` | `+bf16_actgrad` | `bfloat16` | `1.50` | No | `29.29` | `7.68` | `1.118` | `4822.2` | `5377.7` | `1486 (547)` | **0-bit** |
| `16` | `+l2_persist` | `bfloat16` | `1.50` | No | `29.54` | `7.67` | `1.109` | `4822.2` | `5377.7` | `1486 (547)` | **0-bit** |
| `16` | `+mcap125` | `bfloat16` | `1.25` | No | `28.33` | `7.36` | `1.156` | `4400.3` | `4955.8` | `1486 (547)` | **0-bit** |
| `16` | `+mxfp8_byte_proj` | `bfloat16` | `1.25` | Yes | `27.43` | `7.52` | `1.194` | `4400.3` | `4955.8` | `1566 (547)` | **0-bit** |
| `16` | `bpe_smol_v16384` | `bfloat16` | `1.50` | No | `11.36` | `2.93` | `2.755` | `1952.3` | `3033.1` | `640 (200)` | **0-bit** |

**B200 `BS=16` CLC GEMM Microbenchmark (`6/6` wins, aggregate `1.0199×`, `-1.95%`):**

| GEMM Shape (`M × N × K`) | Static (`µs`) | CLC (`µs`) | Speedup | Static TFLOPS | CLC TFLOPS |
|---|---:|---:|---:|---:|---:|
| `byte_in_proj_zxbc` (`32768×1088×256`) | `27.50` | `26.94` | `1.021×` (`-2.05%`) | `663.7` | `677.5` |
| `byte_out_proj` (`32768×256×512`) | `10.10` | `9.84` | `1.026×` (`-2.57%`) | `850.3` | `872.8` |
| `core_qkv` (`6912×768×768`) | `12.19` | `11.87` | `1.027×` (`-2.67%`) | `668.8` | `687.1` |
| `core_mlp_up` (`6912×2432×768`) | `19.42` | `19.09` | `1.018×` (`-1.72%`) | `1329.4` | `1352.6` |
| `core_mlp_down` (`6912×768×2432`) | `26.71` | `26.43` | `1.011×` (`-1.06%`) | `966.6` | `977.0` |
| `bpe_mlp_up` (`9216×2048×768`) | `19.57` | `19.08` | `1.025×` (`-2.47%`) | `1481.6` | `1519.2` |

*Honest B200 systems findings:* (1) `BS=16` doubles B200 byte throughput over `BS=4` (`0.632 → 1.118 MB/s` in BF16, `1.194 MB/s` with MXFP8 byte projections); (2) `l2_persist_window(..., miss_prop="streaming")` **slightly regressed** (`+0.12 ms` at `BS=4`, `+0.25 ms` at `BS=16`) because `"streaming"` evicts reused byte-stage activations on hybrid models, so we disabled `pin_core_l2` for production runs; (3) CLC GEMMs beat static scheduling on `6/6` shapes (`+2.0%` aggregate, up to `1,519.2 TFLOPS`).

### 10.3 Strictly Causal Depth Shootout (`exp2_v3`, `2,500` Steps, `r_train = 4`)

### Table V3-3: Strictly Causal Depth Shootout (`exp2_v3_causal_depth_shootout.json`, `2500` steps, `r_train=4`)

| Arm (`11.25M`, strictly causal) | Mode | `mixed_val` BPB | FineWeb | Code | `enwik8` | `F_s0` | Ovf (Full) | `core/tot` (s50 → end) | Contraction `d_4/d_1` | `r=1` / `r=4` / `r=12` | Prefix Diff |
|---|---|---:|---:|---:|---:|---:|---:|---|---:|---|---:|
| `exp2v3_fixed_r4_base` | `fixed` | `2.0161` | `2.1774` | `1.5637` | `2.1759` | `0.1688` | `0.00%` | `13.9% → 2.03%` | `0.648` | `2.0168` / `2.0161` / `2.0163` | `0.0e+00` |
| `exp2v3_random_depth_reslr025` | `random_depth` | `2.0121` | `2.1755` | `1.5573` | `2.1755` | `0.1659` | `0.88%` | `13.3% → 1.36%` | `0.141` | `2.0122` / `2.0121` / `2.0126` | `0.0e+00` |
| `exp2v3_random_depth_skipdrop15` | `random_depth` | `2.0227` | `2.1856` | `1.5696` | `2.1826` | `0.1653` | `0.10%` | `13.0% → 3.51%` | `0.048` | `2.0233` / `2.0227` / `2.0245` | `0.0e+00` |
| `exp2v3_ouro_ds_twostep_reslr025` | `ouro_ds (two_step)` | `2.0148` | `2.1840` | `1.5550` | `2.1756` | `0.1670` | `0.00%` | `22.4% → 1.90%` | `0.266` | `2.0148` / `2.0148` / `2.0148` | `0.0e+00` |
| `exp2v3_ouro_ds_twostep_skipdrop15` | `ouro_ds (two_step)` | `2.0289` | `2.1922` | `1.5725` | `2.1890` | `0.1689` | `0.58%` | `15.8% → 2.85%` | `0.047` | `2.0301` / `2.0289` / `2.0295` | `0.0e+00` |
| `exp2v3_ouro_ds_full_reslr025` | `ouro_ds (full)` | `2.0174` | `2.1796` | `1.5659` | `2.1803` | `0.1685` | `0.10%` | `15.5% → 2.08%` | `0.484` | `2.0174` / `2.0174` / `2.0174` | `0.0e+00` |
| `exp2v3_causal_pchunk_reslr025` | `causal_pchunk_depth` | `2.0174` | `2.1764` | `1.5670` | `2.1786` | `0.1679` | `0.10%` | `13.4% → 1.52%` | `0.213` | `2.0180` / `2.0174` / `2.0174` | `0.0e+00` |
| `exp2v3_causal_pchunk_skip050` | `causal_pchunk_depth` | `2.0355` | `2.1898` | `1.5873` | `2.1954` | `0.1650` | `0.00%` | `12.3% → 2.49%` | `0.391` | `2.0362` / `2.0355` / `2.0355` | `0.0e+00` |

**Sharp Mechanistic Finding:** Once the future-`chunk_ends` leak is removed (`Prefix Diff == 0.0e+00` across all 8 arms), **`exp2v3_random_depth_reslr025`** wins cleanly at **`2.0121 BPB`** (zero extra FLOPs, strongest clean contraction `0.141` vs. `0.648`), followed by `ouro_ds_twostep` (`2.0148`) and `fixed_r4_base` (`2.0161`). Crucially, **every strictly causal depth mechanism exhibits flat `r_test = 1..12` (`|BPB(r=4) - BPB(r=1)| <= 0.0014`)** because `core/total` gradient share decays from `13.0%–22.4%` at step 50 down to `1.36%–3.51%` by step 2,499 — and even byte-skip dropout (`15%`) or static `0.5×` byte-skip attenuation raises `core/total` slightly (`3.51%` / `2.49%`) at the cost of hurting overall BPB (`+0.011` to `+0.018`).

### 10.4 Strictly Causal 3-Seed Factorial (`exp1a_v3`), Full `5.0 MB` `enwik8` (`exp1b_v3`) & Byte-Matched OOD (`exp1c_v3`)

### Table V3-4: 3-Seed Strictly Causal Iso-FLOP Factorial (`exp1a_v3_factorial.json`, `3500` steps = `28.7M` B/run, `ddof=1`)

| Variant (`rtx_20m`, `V=16,384` BPE) | Params | Act. MFLOP/B | `ms/step` | VRAM (MiB) | `mixed_val` BPB (3 seeds) | FineWeb | Code | `enwik8` | Ovf (Full) | SpongeBob `Δ` | UTF-8 `Δ` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `bpe_smol` | `26.22M` | `46.06` | `26.32` | `787.5` | `1.9715 ± 0.0075` | `2.1472` | `1.4878` | `2.1618` | — | `+3.977` | `+1.836` |
| `bpe_smol_lr2x` | `26.22M` | `46.06` | `26.30` | `787.5` | `1.9937 ± 0.0024` | `2.1665` | `1.5101` | `2.1859` | — | `+3.931` | `+1.851` |
| `looped_bpe_smol` | `17.31M` | `46.06` | `27.44` | `634.4` | `1.9945 ± 0.0046` | `2.1629` | `1.5179` | `2.1839` | — | `+3.976` | `+1.841` |
| `hnet1_smol` | `26.73M` | `59.80` | `42.02` | `1310.9` | `1.9506 ± 0.0033` | `2.1237` | `1.5003` | `2.1133` | 0.29% | `+3.305` | `+1.639` |
| `looped_hnet1_smol_v3` | `11.25M` | `59.80` | `28.65` | `1045.3` | `1.9510 ± 0.0038` | `2.1236` | `1.4974` | `2.1126` | 0.26% | `+3.256` | `+1.598` |

### Table V3-5: Canonical Full `5.0 MB` `enwik8` Val & Test (`exp1b_v3_enwik8.json`, `3500` steps, exclusive RTX 5070 Ti)

| Variant (`enwik8`) | Params | `ms/step` | VRAM (MiB) | `enwik8_val` BPB (`N` bytes) | `enwik8_test` BPB (`N` bytes) | `F_s0` / Ovf (Full) | Prefix Diff |
|---|---:|---:|---:|---:|---:|---|---:|
| `exp1bv3_enwik8_bpe_smol_s0` | `19.93M` | `14.97` | `730.5` | `1.8739` (`4,999,423`) | `1.8698` (`4,999,371`) | — | `0.0e+00` |
| `exp1bv3_enwik8_bpe_smol_lr2x_s0` | `19.93M` | `14.91` | `730.5` | `1.8946` (`4,999,423`) | `1.8867` (`4,999,371`) | — | `0.0e+00` |
| `exp1bv3_enwik8_looped_bpe_smol_s0` | `11.02M` | `14.82` | `577.4` | `1.8559` (`4,999,423`) | `1.8410` (`4,999,371`) | — | `0.0e+00` |
| `exp1bv3_enwik8_hnet1_smol_s0` | `26.73M` | `22.66` | `1310.9` | `1.9346` (`4,999,425`) | `1.9328` (`4,999,372`) | `0.1620` / `0.12%` | `0.0e+00` |
| `exp1bv3_enwik8_looped_hnet1_smol_v3_s0` | `11.25M` | `22.39` | `1045.3` | `1.9341` (`4,999,425`) | `1.9333` (`4,999,372`) | `0.1681` / `0.08%` | `0.0e+00` |

### Table V3-6: Byte-Matched Algorithmic ID vs. OOD (`exp1c_v3_algorithmic_ood.json`, target `22.9M` B, RoPE Jitter)

| Variant | Params | Steps (`MB` seen) | ID All BPB / EM | `carry`/`brack`/`var`/`char` ID EM | OOD All BPB / EM | `var_bind` / `char_count` OOD EM | `r_test` OOD EM (`r=1 → 4 → 12`) |
|---|---:|---:|---:|---|---:|---:|---|
| `exp1cv3_hnet1_smol` | `19.78M` | `2996` (`22.90M`) | `0.0654` / `96.7%` | `98.4` / `100.0` / `98.4` / `92.2%` | `7.036` / `12.5%` | `12.5%` / `38.0%` | — |
| `exp1cv3_bpe_smol` | `26.22M` | `9011` (`23.03M`) | `0.4385` / `89.5%` | `97.7` / `97.7` / `95.3` / `64.1%` | `6.076` / `6.4%` | `7.8%` / `18.6%` | — |
| `exp1cv3_looped_hnet1_smol_v3` | `19.90M` | `2996` (`22.90M`) | `0.0890` / `95.0%` | `99.2` / `100.0` / `98.4` / `84.4%` | `6.581` / `9.7%` | `9.4%` / `28.7%` | `9.7% → 9.7% → 9.5%` |
| `exp1cv3_looped_bpe_smol_v3` | `26.35M` | `9011` (`23.03M`) | `0.5094` / `86.9%` | `96.9` / `98.4` / `96.1` / `56.2%` | `5.900` / `8.9%` | `11.7%` / `23.3%` | `7.6% → 8.9% → 10.3%` |

**Sharp Algorithmic OOD Contrast:** On exact byte-matched `22.9M`-byte training with RoPE jitter, byte-level H-Net and Looped H-Net v3 clearly beat BPE on both ID (`96.7%` / `95.0%` vs. `89.5%` EM) and OOD (`12.5%` / `9.7%` vs. `6.4%` EM, led by `char_count` `38.0%` / `28.7%` vs. `18.6%`). Yet look at the `r_test` sweep: **skip-free `looped_bpe_smol_v3` scales OOD EM monotonically from `7.6%` (`r=1`) → `8.9%` (`r=4`) → `10.3%` (`r=12`)** (dropping OOD BPB `5.862 → 5.581`), whereas **`looped_hnet1_smol_v3` stays flat (`9.7% → 9.7% → 9.5%`)** — directly confirming that H-Net's outer Mamba-2 byte skip absorbs recurrent supervision!

### 10.5 Air-Gapped Modal B200 200M-Byte LR-Matched Crossover (`$1.1716`, `BS=16, L=2048`)

### Table V3-7: Air-Gapped Modal B200 200M-Byte LR-Matched Crossover (`modal_b200_r109_v3_crossover.json`, `$1.1716`, `BS=16`, `ptxas=0`)

| B200 `b200_60m` Variant | Params | Steps (`MB` seen) | `ms/step` | Wall (`s`) | VRAM (MiB) | `mixed_val` BPB | FineWeb | Code | `enwik8` | `F_s0` / Ovf (Full) | Parity |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|:---:|
| `bpe_smol` | `62.93M` | `6085` (`202.03M`) | `13.75` | `83.7` | `3033.1` | `1.2837` | `1.5645` | `0.7208` | `1.4438` | — | **0-bit** |
| `hnet1_smol` | `89.72M` | `6104` (`199.96M`) | `29.42` | `179.6` | `6351.3` | `1.6226` | `1.8791` | `1.1027` | `1.7840` | `0.1730` / `0.59%` | **0-bit** |
| `looped_hnet1_smol_v3` | `32.29M` | `6104` (`199.96M`) | `29.44` | `179.7` | `5365.6` | `1.6287` | `1.8837` | `1.1237` | `1.7854` | `0.1672` / `0.00%` | **0-bit** |

**Matched Iso-Checkpoints (`modal_b200_r109_v3_crossover.json`):**

| Matched Axis | Checkpoint | `bpe_smol` (`62.93M`) | `hnet1_smol` (`89.72M`) | `looped_hnet1_smol_v3` (`32.29M`) |
|---|---|---:|---:|---:|
| Iso-Byte | `49.99 MB` | `1.6634` | `1.9693` | `1.9752` |
| Iso-Byte | `99.98 MB` | `1.4849` | `1.8512` | `1.8486` |
| Iso-Byte | `149.97 MB` | `1.4172` | `1.7594` | `1.7600` |
| Iso-Byte | `199.96 MB` | `1.2888` | `1.6226` | `1.6287` |
| Iso-Actual-GPU-FLOP | `5.65 PF` | `1.6599` | `2.0626` | `2.0834` |
| Iso-Actual-GPU-FLOP | `11.29 PF` | `1.4824` | `1.8941` | `1.8951` |
| Iso-Actual-GPU-FLOP | `16.94 PF` | `1.4158` | `1.8382` | `1.8353` |
| Iso-Actual-GPU-FLOP | `22.59 PF` | `1.2837` | `1.7653` | `1.7647` |
| Iso-Wall-Clock | `20.92 s` | `1.6707` | `2.1677` | `2.2091` |
| Iso-Wall-Clock | `41.84 s` | `1.4859` | `1.9880` | `1.9947` |
| Iso-Wall-Clock | `62.77 s` | `1.4167` | `1.8954` | `1.8959` |
| Iso-Wall-Clock | `83.69 s` | `1.2837` | `1.8580` | `1.8567` |

**B200 `looped_hnet1_smol_v3` `r_test` sweep (`200M`-byte checkpoint):** `r=1`: `1.6286`, `r=2`: `1.6287`, `r=3`: `1.6287`, `r=4`: `1.6287`, `r=6`: `1.6288`, `r=8`: `1.6289`, `r=12`: `1.6293`.

### 10.6 Unified Mechanistic Takeaway & Concrete Architectural Next Step

Putting `rtx_20m` (`28.7M` B), full `5.0 MB` `enwik8`, byte-matched OOD (`22.9M` B), and `b200_60m` (`200M` B) together yields a crisp, unified picture:

1. **Weight-tied looping inside H-Net is essentially free (`2.4×–2.8×` parameter compression, `-1.0 GiB` VRAM, `0.00%` overflow):** At both `rtx_20m` (`11.25M` vs. `26.73M`: `1.9510` vs. `1.9506`) and `b200_60m` `200M` bytes (`32.29M` vs. `89.72M`: `1.6287` vs. `1.6226`), `looped_hnet1_smol_v3` matches a `2.4×–2.8×` larger dense H-Net at identical step latency and zero overflow, and wins `rtx_20m` multi-domain (`-0.0205 BPB` vs. `V=16,384` BPE), character perturbations (`-0.721 BPB` SpongeBob), and algorithmic OOD (`9.7%` vs. `6.4%`).
2. **Why BOTH H-Nets lose to `V=16,384` BPE at `200M` bytes (`1.62` vs. `1.28 BPB`):** Once `V=16,384` BPE finishes vocabulary warmup (`>40 MB`), `100%` of its gradient updates its `d=768` Transformer backbone. By contrast, H-Net's 4+4 `d=256` Mamba-2 byte skip absorbs `>97%` of gradient flow (`core/total = 1.4–2.5%`), starving the `d=768` chunk-level Transformer core — dense *or* looped — of capacity and causing flat `r_test = 1..12`.
3. **Actionable architectural hypothesis for H-Net v4:** Directly break the Residual-Bypass Trap by shrinking the byte-stage capacity (e.g., `m1 - Core(×r) - m1` instead of `m4 - Core(×r) - m4`) and/or adding an auxiliary chunk-level next-chunk prediction loss directly on the Transformer core output so `>50%` of gradient flows through the looped chunk core instead of bypassing it.

**Round 109 v3 Receipts & Table Verifier:**
```bash
# Programmatically render & verify every Round 109 v3 table (causality == 0.0, ptxas == 0, torch == False):
python render_tables.py --check
```
Saved receipts: `results/exp5_v3_hw_profile_rtx5070ti.json`, `results/modal_b200_r109_gate1_opt.json`, `results/exp2_v3_causal_depth_shootout.json`, `results/exp1a_v3_factorial.json`, `results/exp1b_v3_enwik8.json`, `results/exp1c_v3_algorithmic_ood.json`, `results/modal_b200_r109_v3_crossover.json`.


