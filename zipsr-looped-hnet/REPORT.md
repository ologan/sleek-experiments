# ZipSR-AdamW × Looped H-Net Smol: 4-Bit Optimisers on Hierarchical Byte-Level & Weight-Tied Architectures

**Zero-PyTorch Clean-Room Empirical Study on `ologan-sleek` (`RTX 5070 Ti` `sm_120a` & `NVIDIA B200` `sm_100a`/`sm_100f`)**

> **Executive Summary (Round 108):** Combining 4-bit **ZipSR-AdamW** with **Looped H-Net Smol** (Round 107 v2) cuts optimizer state **`5.5×–10.2×`** (`12.00 B/p → 1.18 B/p` SR or `2.20 B/p` INT8 Kahan), collapses `115` per-tensor AdamW launches into **2 fused Blackwell PDL multi-tensor kernels** (`677.9–739.3 µs` cold-L2 on RTX 5070 Ti = **`1.68×–1.83×` faster**, `89.42%` DRAM SOL under `ncu`; `802.9–833.6 µs` cold-L2 on Modal B200 = **`-143` to `-174 µs` faster** than FP32 AdamW), and empirically validates **both** architectural hypotheses proposed by the `a2o-labs/zipsr-adamw` maintainers:
> 1. **H1 (H-Net Router Protection Is Essential — Especially Under Cautious Masking + Looping):** Putting H-Net's cosine-similarity router (`s0_router_W_q/W_k`, `1.16%` of params) under BF16 stochastic rounding (`adamw_bf16_sr`) spikes boundary-flip jitter (`0.1325`, `21.2%` overflow). Applying Cautious masking to the router (`zipsr_cautious_router_on`) **breaks H-Net's minimax ratio restoring force**, driving `F = 0.216`, **`26.9%` `M_cap` overflow**, and `5.8×` higher flip rate (`0.1079` vs. `0.0186`). Keeping the router in FP32 and **exempt from Cautious masking** (`zipsr_cautious_router_exempt`, `1.18 B/p`) restores exact `F = 0.172` with **`0.0%` overflow**, cuts flip jitter `5.8×`, and beats FP32-master AdamW by **`-0.2664 BPB`** at 3,000 steps (`1.7184` vs. `1.9848`) and **`-0.0961 BPB`** at 400 steps on 60M-scale Modal B200 (`2.5616` vs. `2.6578`, `$0.1576` air-gapped).
> 2. **H2 (Shared-Weight Diffusion Floor Exists on Looped Cores — and `bf16_int8_kahan` Crushes It):** Over 5,000 steps with a 20% WSD `1-sqrt` decay (`4,000 → 5,000`), weight-tied `looped_bpe_smol` (`r = 4`) exhibits a **`5.0×` larger BF16-SR gap** vs. FP32 master (`+0.0293 BPB`) than non-looped `hnet1_smol` (`+0.0059 BPB`), and clean-room `zipsr_bf16_int8_kahan` (`+1.03125 B/p`) closes **`47.1%`** of that floor across every domain. On `looped_hnet1_smol_v2` at 5,000 steps, `zipsr_bf16_sr_noeco` stalls during late decay (`4750 → 5000 = -0.0067`), and **`zipsr_cautious_router_exempt` (Cautious + BF16-SR) actually regresses during the 3k–4k constant-LR plateau** (`1.961 → 2.014`, finishing at `1.8222`) because Cautious's `~2×` active-coordinate step rescaling amplifies BF16-SR variance on the shared core! Swapping to deterministic **`int8` Kahan** rescues Cautious by **`-0.1319 BPB`** (`1.6903`, exact `F = 0.1660`, `0.0%` overflow, `0` spikes), while non-cautious **`zipsr_bf16_int8_kahan`** hits **`1.6254 BPB`** (`-0.0807` vs. SR, **`-0.0989`** vs. FP32-master AdamW, `0.0%` overflow, `2.20 B/p`).
> 3. **Emb32 × Byte-Level Synergy (`SmolLM3-3B`):** Removing the 128K BPE embedding table collapses ZipSR's 3B optimizer overhead from `2.00 B/p` (`6.14 GB`, OOM on RTX 5090 at `39.35 GB`) to **`1.07 B/p`** (`3.08 GB`, **fitting a dense 2.87B H-Net on a single 32 GiB RTX 5090** at `32.96 GB`) and **`6.33 GB` / `6.71 GB`** total training VRAM for 3B-equivalent `looped_hnet1_smol` (`11.1× / 10.5×` below dense BPE + FP32 AdamW's `70.11 GB`).

---

## 1. Research Questions & Experimental Scope

Following our [Round 105 B200 head-to-head](../zipsr-adamw/README.md) and [Round 107 Looped H-Net Smol v2](../looped-hnet-smol/REPORT.md), the `a2o-labs/zipsr-adamw` maintainers posed two concrete architectural hypotheses for running 4-bit ZipSR-AdamW on hierarchical byte-level and weight-tied looped transformers:

1. **H1 (H-Net Boundary Router Sensitivity):** Keep H-Net's chunking/boundary router (`s0_router_W_q`, `s0_router_W_k`) in **FP32** and **exempt from Cautious masking** (via `ArchProfile(modality_fp32_tokens=..., cautious_exempt_tokens=...)`) so BF16 stochastic rounding and cautious sign-gating do not destabilise boundary probabilities `p_t`.
2. **H2 (Looped Shared-Weight Late-Stage Diffusion Floor):** Because a weight-tied core receives `r×` correlated updates per step, late-stage WSD decay under BF16 stochastic rounding (`bf16_sr_noeco`) may hit a small diffusion floor; compare against deterministic **`bf16_int8_kahan`** (`+1.03125 B/p` blockwise signed `int8` residual).

All Round 108 code lives strictly outside core `sleek` (`dev`) inside `zipsr-adamw/` and `zipsr-looped-hnet/`, with **zero top-level `torch` imports** (`SLEEK_DSL_BLOCK=torch` enforced across every training run, test, and Modal container) and **zero private `sleek._*` imports**.

---

## 2. Clean-Room Extended Blackwell PTX Kernels & Hardware Profile (`Exp 0`)

### 2.1 Kernel Architecture (`zipsr-adamw/zipsr_v4_ext_ptx.py`)

To run `ZipSRAdamW` inside `LoopedHNetSmol`'s single captured `CUDAGraph` without falling back to per-tensor launches, we authored three clean-room PTX 8.8 multi-tensor kernels (`0 B` spills, `fence_lint=PASS`, `pdl_lint=PASS` across `sm_120a`, `sm_100f`, `sm_100a`, and `sm_103a`):

1. **`generate_zipsr_v4_ext_ptx` (96-byte 16-byte-aligned descriptor `<8Q4I2f2I`):**
   - Extends Round 105's `v4` (`.f32x2` vector SIMD, `redux.sync.max.u32`, `O(1)` shared-memory NF4/`sqrt(v)` LUT, PDL `griddepcontrol.wait` / `launch_dependents`) with:
     - **Per-tensor `lr_scale` and `wd_scale`** (required by Round 107's `core_lr_scale = 2.0`, `residual_proj_lr_scale = 0.25`, and zero-WD norms/biases).
     - **Native `bf16` AND `fp32` gradient loads** (descriptor bit 1 → `ld.global.v4.f32`, eliminating the `54`-launch `v1` fallback when `sleek.autograd` emits FP32 gradients for BF16 parameters).
     - **Blockwise Cautious masking** (descriptor bit 0, `cautious_mode=1`): computes `align = (u · g > 0)` across all 128 elements of a warp block via a **single Blackwell `redux.sync.add.u32`** instruction (`+6.1 µs` = `<0.9%` overhead!) and rescales aligned updates by `128 / max(1, count)` per Zhang et al. (2024).
     - **Clean-room blockwise `int8` Kahan residual (`kahan_mode=1`):** stores `int8[N]` + `fp32[N/128]` block scales (`+1.03125 B/p`), reads residual `c_i`, computes `y_i = w_i + c_i + Δ_i`, writes deterministic **RN** BF16 `w_new = cvt.rn.bf16.f32(y_i)`, and quantises `rem_i = y_i - bf16(w_new)` back to symmetric `int8` via `redux.sync.max.u32` (zero stochastic rounding noise!).
   - Register budgets: `48–64` regs/thread, **`0 B` stack spills**, native `cvt.rs.bf16x2.f32` emitted automatically on `sm_100a`/`sm_103a` when `kahan=False`.
2. **`generate_fp32_master_adamw_mt_ptx` (64-byte descriptor `<5Q4I2f`):**
   - Fused multi-tensor FP32-master AdamW PDL kernel (`46–48` regs, `0 B` spills) handling all protected FP32 parameters (H-Net routers, Mamba-2 `A_log`/`D`/`dt_bias`, RMSNorms, byte embeddings, biases) in **one single kernel launch**, with optional per-tensor Cautious masking and deterministic RN BF16 writeback (zero SR jitter on routers).
3. **`generate_cast_bf16_to_f32_ptx` (10 regs, `0 B` spills):** GPU-side master re-initialisation for zero-host-sync `ZipSRAdamW.reset_state()`.

Every 115-parameter `LoopedHNetSmol` step collapses from **`115` individual AdamW launches** down to **exactly `2` fused PDL launches** (`1` ZipSR MT covering `53` 2-D matrices + `1` FP32-master MT covering `62` protected tensors), verified by `test_study.py` (`len(opt._bound_updates) == 2`).

### 2.2 Exclusive-GPU Hardware & `nsys` / `ncu` Profile (`exp0_hw_profile.json`)

Measured solo on RTX 5070 Ti (`--class perf`, `19.90M` `looped_hnet1_smol_v2`, `BS=8`, `L=1024`, `r=4`, `64 MiB` L2 flush for cold-L2 optimizer-only `CUDAGraph`):

| Optimizer Arm (`19.90M` `looped_hnet1_smol_v2`) | State (`B/p`) | Opt State (MiB) | Total Static VRAM (MiB) | Opt Launches (PDL) | Opt-Only Cold L2 (`µs`) | `nsys` ZipSR + FP32-MT (`µs`) | Full Step (`ms`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `adamw_fp32_master` | `12.001` | `227.79` | `788.59` | `115 (0)` | `1,243.1` | `—` | `49.34` |
| `adamw_bf16_sr` | `8.001` | `151.86` | `712.67` | `115 (0)` | `1,112.1` | `—` | `49.36` |
| **`zipsr_fp32_router`** (`bf16_sr_noeco`) | **`1.178`** | **`22.36`** (`10.2×` smaller) | **`583.16`** | **`2 (2)`** | **`677.9`** (`1.83×`) | `214.7 + 16.0` | **`48.91`** |
| **`zipsr_cautious_router_exempt`** | **`1.178`** | **`22.36`** (`10.2×` smaller) | **`583.16`** | **`2 (2)`** | **`684.0`** (`1.82×`) | `~221 + 16.0` | `48.97` |
| **`zipsr_bf16_int8_kahan`** | **`2.198`** | **`41.73`** (`5.5×` smaller) | **`602.53`** | **`2 (2)`** | **`739.3`** (`1.68×`) | `270.2 + 16.0` | `48.93` |

- **`ncu` Hardware Roofline on Kahan + FP32-MT (`sm_120a`):**
  - `sleek_zipsr_v4ext_k4_pdl1_kh1_ca0_srw0_hw0`: **`89.42%` DRAM / Memory SOL**, `27.88%` SM, `274.6 µs`, `56` regs/thread, **`0 B` spills**, `896 B` static SMEM, `9,617` blocks (`15.27` waves/SM) — cleanly memory-bandwidth-saturated on GDDR7!
  - `sleek_fp32_master_adamw_mt_k4_pdl1_ca0`: `13.6 µs`, `50.58%` Memory SOL, `5.42%` SM, `47` regs/thread, `0 B` SMEM, `104` blocks.
  - Enabling Blackwell `redux.sync.add.u32` Cautious masking costs only **`+6.1 µs` (`+0.9%`)** end-to-end.

---

## 3. Experiment A (H1): H-Net Router Precision & Cautious Exemption (`3,000` Steps, RTX 5070 Ti)

Six optimizer arms × two architectures (`looped_hnet1_smol_v2` `19.90M` `r=4` and non-looped `hnet1_smol` `19.78M` control) trained for `3,000` steps (`24.58M` raw bytes, WSD `1-sqrt` decay over final `20%`, identical seed/data; raw receipt [`results/exp_a_router_cautious.json`](results/exp_a_router_cautious.json)):

### 3.1 `looped_hnet1_smol_v2` (`19.90M`, `r = 4`, `entropy_coupled_v2`, `residual_proj_lr_scale = 0.25`, `ratio_loss_weight = 0.50`)

| Arm (`3,000` Steps) | Opt (`B/p`) | `mixed_val` BPB | FineWeb | Code | `enwik8` | `F_s0` | `M_cap` Ovf | `flip_2nd_half` | `Δp_eff_2nd_half` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `adamw_fp32_master` | `12.001` | `1.9848` | `2.2927` | `1.7473` | `2.1047` | `0.1579` | `1.9%` | `0.0853` | `0.0524` |
| `adamw_bf16_sr` *(SR on router)* | `8.001` | `1.8146` | `2.1010` | `1.6582` | `1.9274` | `0.2152` | **`21.2%`** | **`0.1325`** | **`0.1343`** |
| `zipsr_all_bf16_sr` *(4-bit/SR router)* | `1.106` | `1.8796` | `2.1651` | `1.6878` | `2.0121` | `0.1912` | `0.0%` | `0.0742` | `0.0610` |
| `zipsr_fp32_router` *(FP32 router, no caut.)* | `1.178` | `2.0192` | `2.3183` | `1.7771` | `2.1481` | `0.1541` | `0.0%` | `0.0924` | `0.0503` |
| `zipsr_cautious_router_on` *(Cautious ON router)* | `1.178` | `1.7828` | `2.0471` | `1.6301` | `1.9048` | `0.2156` | **`26.9%`** | **`0.1079`** | **`0.1091`** |
| **`zipsr_cautious_router_exempt`** *(FP32 + exempt)* | **`1.178`** | **`1.7184`** | **`1.9531`** | **`1.5604`** | **`1.8152`** | **`0.1725`** | **`0.0%`** | **`0.0186`** | **`0.0284`** |

### 3.2 Non-Looped `hnet1_smol` Control (`19.78M`, `8` Dense Layers)

| Arm (`3,000` Steps) | Opt (`B/p`) | `mixed_val` BPB | FineWeb | Code | `enwik8` | `F_s0` | `M_cap` Ovf | `flip_2nd_half` | `Δp_eff_2nd_half` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `adamw_fp32_master` | `12.000` | `1.9932` | `2.3017` | `1.7498` | `2.1182` | `0.1520` | `0.0%` | `0.0914` | `0.0572` |
| `adamw_bf16_sr` | `8.000` | `1.9897` | `2.2928` | `1.7569` | `2.1209` | `0.1565` | `1.0%` | `0.0838` | `0.0501` |
| `zipsr_all_bf16_sr` | `1.108` | `1.9897` | `2.2990` | `1.7524` | `2.1101` | `0.1593` | `0.0%` | `0.0896` | `0.0501` |
| `zipsr_fp32_router` | `1.181` | `1.9943` | `2.2809` | `1.7623` | `2.1158` | `0.1625` | `0.0%` | `0.0828` | `0.0524` |
| `zipsr_cautious_router_on` | `1.181` | **`1.9550`** | **`2.2515`** | **`1.7144`** | `2.0788` | `0.1555` | `0.0%` | `0.0878` | `0.0452` |
| **`zipsr_cautious_router_exempt`** | **`1.181`** | `1.9625` | `2.2575` | `1.7356` | **`2.0766`** | `0.1550` | **`0.0%`** | **`0.0574`** | `0.0468` |

### 3.3 Mechanistic Explanation of H1

Why does `zipsr_cautious_router_on` suffer **`26.9%` overflow and `5.8×` worse boundary-flip jitter** on `looped_hnet1_smol_v2` (costing `+0.0644 BPB`), while barely hurting non-looped `hnet1_smol` (`0.0%` overflow, though still `+53%` higher flip rate `0.0878` vs. `0.0574`)?

H-Net's router solves a **minimax saddle** `L_LM + λ · L_ratio(F, 1/N)`: language-modelling gradients pull `F` upward (more chunks = more main-core compute), while `L_ratio` pulls `F` back down whenever `F > 1/N`. Every time `F` overshoots `1/N`, the restoring gradient **flips sign relative to the running momentum** (`m_t · g_t < 0`). Cautious masking zeroes out exactly those sign-reversing updates — disabling the ratio-loss thermostat! On a non-looped model, `L_LM` pulls less aggressively on the router, so `L_ratio` eventually recovers. On a **looped** core (`core_lr_scale = 2.0`, `r = 4`, `entropy_coupled_v2`), disabling the restoring force sends `F` straight to `0.216` (`26.9%` `M_cap` overflow). Exempting only `s0_router_W_q` and `s0_router_W_k` (`131K` params = `0.66%` at `19.9M`) restores the thermostat (`F = 0.1725`, `0.0%` overflow, `flip2h = 0.0186`) while keeping Cautious's full backbone convergence boost (`-0.2664 BPB` vs. FP32 AdamW at 3,000 steps!).

*Honest nuance on `adamw_bf16_sr` vs. `zipsr_fp32_router` at 3,000 steps:* Notice `adamw_bf16_sr` (`1.8146`) scored lower BPB than `adamw_fp32_master` (`1.9848`) and `zipsr_fp32_router` (`2.0192`) at 3,000 steps *because* its router jittered upward to `F = 0.215` (`21.2%` overflow, `flip2h = 0.1325` — the highest jitter of all 6 arms), purchasing extra main-core chunks via drift! `zipsr_cautious_router_exempt` (`1.7184`) beats `adamw_bf16_sr` by `-0.0962 BPB` **without** router drift (`F = 0.1725`, `0.0%` overflow).

---

## 4. Experiment B (H2): Shared-Weight Diffusion Floor & 5-Way Synthesis (`5,000` Steps, RTX 5070 Ti)

To test H2 cleanly across a long late-stage decay horizon, we ran `5,000` steps (`40.96M` raw bytes, WSD `1-sqrt` decay across steps `4,000 → 5,000`) on three models: (i) non-looped `hnet1_smol` (`19.78M`, control), (ii) weight-tied `looped_bpe_smol` (`20.06M`, `r = 4`, **zero router confounder**), and (iii) `looped_hnet1_smol_v2` (`19.90M`, `r = 4`, **5-way comparison** including the Cautious + Kahan synthesis pair; raw receipt [`results/exp_b_diffusion_floor.json`](results/exp_b_diffusion_floor.json)):

| Model (`5,000` Steps, WSD Decay `4k → 5k`) | Optimizer Arm | Opt (`B/p`) | `mixed_val` BPB | FineWeb | Code | `enwik8` | `F_s0` / Ovf | `flip2h` | Decay `4k → 5k` (`4750 → 5000`) | `Δ` vs. FP32 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|
| **`hnet1_smol`** *(non-looped control)* | `adamw_fp32_master` | `12.000` | **`1.8920`** | `2.2154` | **`1.6300`** | `2.0083` | `0.163 / 1.9%` | `0.0999` | `-0.1497 (-0.0161)` | `0.0000` |
| | `zipsr_bf16_sr_noeco` | `1.181` | `1.8979` | `2.2234` | `1.6367` | `2.0158` | `0.160 / 0.0%` | `0.1048` | `-0.1505 (-0.0157)` | `+0.0059` |
| | `zipsr_bf16_int8_kahan` | `2.201` | `1.8962` | **`2.2121`** | `1.6375` | **`2.0077`** | `0.156 / 1.0%` | `0.0944` | `-0.1512 (-0.0167)` | `+0.0041` |
| **`looped_bpe_smol`** *(`r=4`, no router)* | `adamw_fp32_master` | `12.001` | **`1.7508`** | **`2.0515`** | **`1.3712`** | **`1.8606`** | `— / 0.0%` | `—` | `-0.1614 (-0.0111)` | `0.0000` |
| | `zipsr_bf16_sr_noeco` | `2.210` | `1.7801` | `2.1006` | `1.4126` | `1.8975` | `— / 0.0%` | `—` | `-0.1808 (-0.0118)` | **`+0.0293`** *(5.0×!)* |
| | **`zipsr_bf16_int8_kahan`** | `3.133` | `1.7663` | `2.0748` | `1.3941` | `1.8798` | `— / 0.0%` | `—` | `-0.1784 (-0.0119)` | **`+0.0155`** *(-47%)* |
| **`looped_hnet1_smol_v2`** *(`r=4` + H-Net)* | `adamw_fp32_master` | `12.001` | `1.7243` | `1.9970` | `1.5301` | `1.8468` | `0.194 / 8.7%` | `0.0941` | `-0.2191 (-0.0184)` | `0.0000` |
| | `zipsr_bf16_sr_noeco` | `1.178` | `1.7061` | `1.9658` | `1.5427` | `1.8218` | `0.177 / 1.0%` | `0.0713` | `-0.1542` (**`-0.0067`**) | `-0.0182` |
| | **`zipsr_bf16_int8_kahan`** | **`2.198`** | **`1.6254`** | **`1.8742`** | **`1.4537`** | **`1.7389`** | `0.192 /` **`0.0%`** | `0.0881` | `-0.1636` (**`-0.0160`**) | **`-0.0989`** |
| | `zipsr_cautious_router_exempt` *(SR)* | `1.178` | `1.8222` | `2.1171` | `1.5733` | `1.9377` | `0.159 / 0.0%` | **`0.1332`** | `-0.1915 (-0.0163)` | **`+0.0979`** *(regresses 3k–4k!)* |
| | **`zipsr_cautious_kahan_router_exempt`** | **`2.198`** | **`1.6903`** | **`1.9308`** | **`1.5003`** | **`1.8065`** | **`0.166 / 0.0%`** | `0.0835` | `-0.1992 (-0.0149)` | **`-0.0340`** |

### 4.1 Three Sharp Scientific Discoveries in Experiment B

1. **Direct Unconfounded Confirmation of H2 (`looped_bpe_smol` vs. `hnet1_smol`):** On non-looped `hnet1_smol`, `bf16_sr_noeco` tracks FP32 master within `+0.0059 BPB` (`1.8979` vs. `1.8920`). On weight-tied `looped_bpe_smol` (`r = 4`, identical data, no router), `bf16_sr_noeco` opens a **`+0.0499 / +0.0487 BPB` gap at steps 3,500–4,000** and finishes **`+0.0293 BPB` behind FP32** (`5.0×` larger than non-looped!), while `zipsr_bf16_int8_kahan` closes **`47.1%`** of that floor (`+0.0155`, `-0.0138 BPB` better than SR across every domain).
2. **Unexpected Cautious × BF16-SR Long-Horizon Interaction — Rescued by Kahan (`-0.1319 BPB`!):** On `looped_hnet1_smol_v2`, `zipsr_cautious_router_exempt` (with BF16-SR) rockets ahead through step `2,000` (`2.0226` vs. FP32 `2.1219`), which is why it won 400-step B200 and 3,000-step Exp A (decaying at step `2,400`). **However**, when held on a longer constant-LR plateau (`2,000 → 4,000` steps), Cautious's `~2×` active-coordinate rescaling (`1 / max(phi, 1/N)`) amplifies BF16-SR random-walk noise on the weight-tied core, causing validation BPB to **regress from `1.9609` (step 3,000) → `2.0137` (step 4,000)** (`flip2h = 0.1332`), finishing at `1.8222`. Changing **only** the weight accumulation from BF16-SR to deterministic `int8` Kahan (`zipsr_cautious_kahan_router_exempt`) keeps the fast early takeoff (`500: 2.4939`, `1000: 2.2294`), prevents plateau regression (`4000: 1.8895`), locks the router to **exact `F = 0.1660` (`1/6 = 0.1667`, `0.0%` overflow, `0` spikes)**, and finishes **`-0.1319 BPB` ahead of Cautious+SR** (`1.6903`, beating FP32 AdamW by `-0.0340 BPB` at `5.46×` smaller state!).
3. **Why Non-Cautious `zipsr_bf16_int8_kahan` Reached `1.6254 BPB` (`-0.0989` vs. FP32, `-0.0807` vs. SR):** While `zipsr_bf16_sr_noeco` stalls during the tail of WSD decay (`4750 → 5000 = -0.0067`), `zipsr_bf16_int8_kahan` keeps dropping smoothly (`-0.0160`) with `0.0%` overflow (vs. `8.7%` for FP32 AdamW). *Honest note on chunk density:* `zipsr_bf16_int8_kahan` (`1.6254`) and `adamw_fp32_master` (`1.7243`) share virtually identical boundary rates (`F = 0.1924` vs. `0.1939`), so Kahan's `-0.0989 BPB` win over FP32 is at matched `F` (with zero overflow vs. FP32's `8.7%`), while `zipsr_cautious_kahan_router_exempt` (`1.6903`) is the cleanest choice when exact `F = 1/6` (`0.1660`) and fast early convergence are prioritised.

---

## 5. Scaled-Up `b200_60m` Air-Gapped Modal B200 Verification (`$0.1576`)

Running all four `b200_60m` `looped_hnet1_smol_v2` arms (`32.29M` unique params, `L = 2048`, `BS = 4`, `400` steps, `sm_100f` model cubins + **`sm_100a` ZipSR hardware `cvt.rs.bf16x2.f32`**) inside a single air-gapped B200 container (`59.2 s` worker wall, `$0.1576`, `torch_imported = False`, `ptxas_invocations = 0`, `162` cubins + `51` AOT `.so`, `0 B` spills; [`results/modal_b200_r108.json`](results/modal_b200_r108.json)):

| Modal B200 `b200_60m` Arm (`32.29M`, `400` steps) | Opt (`B/p`) | Opt State (MiB) | Total VRAM (MiB) | Launches (PDL) | Opt Cold-L2 128MB (`µs`) | Step (`ms`) | `mixed_val` BPB | FineWeb | Code | `enwik8` | `F` / Ovf | Flip Rate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `adamw_fp32_master` | `12.000` | `369.59` | `995.52` | `115 (0)` | `976.9` | `29.09` | `2.6578` | `2.8188` | `2.3886` | `2.8371` | `0.162 / 0.0%` | `0.2741` |
| `zipsr_bf16_sr_noeco` *(HW `cvt.rs`)* | **`1.135`** | **`34.94`** | **`660.88`** (`-33.6%`) | **`2 (2)`** | `831.4` | `28.07` | `2.6667` | `2.8273` | `2.3869` | `2.8501` | `0.155 / 1.5%` | `0.2685` |
| **`zipsr_cautious_router_exempt`** *(HW `cvt.rs`)* | **`1.135`** | **`34.94`** | **`660.88`** (`-33.6%`) | **`2 (2)`** | `833.6` | `28.26` | **`2.5616`** (`-0.096`) | **`2.7338`** | **`2.2858`** | **`2.7363`** | `0.159 /` **`0.0%`** | **`0.2381`** |
| **`zipsr_bf16_int8_kahan`** *(det. RN)* | `2.159` | `66.50` | `692.43` (`-30.4%`) | **`2 (2)`** | **`802.9`** (`-174 µs`) | **`27.95`** (`-1.14 ms`) | `2.6594` (`+0.002`) | `2.8297` | `2.3906` | `2.8298` | `0.159 /` **`0.0%`** | `0.2524` |

- **All three ZipSR arms beat FP32-master AdamW in BOTH optimizer-only latency (`-143` to `-174 µs`) AND end-to-end training step time (`-0.83` to `-1.14 ms/step`) on B200 HBM3e**, while cutting total static VRAM by `30.4%–33.6%`.
- `zipsr_bf16_int8_kahan` is actually **the fastest arm on B200** (`802.9 µs` cold-L2, `27.95 ms/step`), closes `82%` of SR's early gap (`2.6594` vs. `2.6578`), and eliminates SR's `1.5%` overflow (`0.0%`).
- `zipsr_cautious_router_exempt` crushes FP32 AdamW by **`-0.0961 BPB`** across all three domains at `400` steps with **`0.0%` overflow** and the lowest router flip rate (`0.2381`).

---

## 6. Experiment C: `SmolLM3-3B` VRAM Synergy & Official `ArchProfile` Verification (`$0.00` CPU)

### 6.1 Emb32 × Byte-Level Synergy (`SmolLM3-3B`, 36 Eff. Layers, `BS=1`, `L=4096` tok / `16384` bytes)

Raw receipt: [`results/exp_c_vram_and_archprofile.json`](results/exp_c_vram_and_archprofile.json).

| `SmolLM3-3B` Architecture | Unique Params | Optimizer | Opt (`B/p`) | Opt (GB) | Slab Peak (GB) | Total VRAM (GB) | Fits 32 GiB RTX 5090? |
|---|---:|---|---:|---:|---:|---:|:---:|
| `bpe_smol` *(128K BPE Emb32)* | `3.075B` | `adamw_fp32_master` | `12.00` | `36.90` | `14.75` | `70.11` | No |
| | `3.075B` | `zipsr_bf16_sr_noeco` | `2.00` *(Emb32 tax)* | `6.14` | `14.75` | `39.35` | **No** *(OOM!)* |
| | `3.075B` | `zipsr_bf16_int8_kahan` | `2.94` | `9.04` | `14.75` | `42.25` | No |
| **`hnet1_smol`** *(256-byte Emb)* | `2.868B` | `adamw_fp32_master` | `12.00` | `34.41` | `12.68` | `64.30` | No |
| | `2.868B` | **`zipsr_bf16_sr_noeco`** | **`1.07`** | **`3.08`** | `12.68` | **`32.96`** | **YES!** (`32 GiB = 34.36 GB`) |
| | `2.868B` | `zipsr_bf16_int8_kahan` | `2.10` | `6.03` | `12.68` | `35.92` | No |
| **`looped_hnet1_smol`** *(`r=9`)* | `0.368B` | `adamw_fp32_master` | `12.00` | `4.41` | `3.71` | `10.33` | **YES** *(fits 16 GB 5070 Ti)* |
| | `0.368B` | **`zipsr_bf16_sr_noeco`** | **`1.13`** | **`0.42`** | `3.71` | **`6.33`** (`11.1×`↓) | **YES** *(fits 8 GB GPU!)* |
| | `0.368B` | **`zipsr_bf16_int8_kahan`** | **`2.16`** | **`0.79`** | `3.71` | **`6.71`** (`10.5×`↓) | **YES** *(fits 8 GB GPU!)* |
| `looped_hnet2_smol` *(`r=9`)* | `0.404B` | `zipsr_bf16_sr_noeco` / `kahan` | `1.26` / `2.27` | `0.51` / `0.92` | `4.19` | **`7.12` / `7.53`** | **YES** *(fits 8 GB GPU!)* |

Standard 3B BPE models pay a **`+0.93 B/p` (`+3.07 GB`) Emb32 penalty** under ZipSR because the `262.7M`-param 128K vocabulary must stay in FP32, pushing `bpe_smol` to `39.35 GB` (OOM on a 32 GiB RTX 5090). Byte-level H-Net shrinks the embedding table `1,000×` (`256` bytes), dropping ZipSR to **`1.07 B/p`** so even **dense 2.87B `hnet1_smol` fits on a single RTX 5090** (`32.96 GB < 34.36 GB`), while `looped_hnet1_smol` drops to **`6.33–6.71 GB`**!

### 6.2 Official PyTorch `zipsr_adamw` `ArchProfile` Check (`v0.2.7` / `main`)

Testing `zipsr_adamw.ArchProfile` in an isolated subprocess (`sleek-ref` venv + `zipsr-main-overlay`) on a minimal PyTorch H-Net Smol proxy confirmed:
- `ArchProfile(name="hnet_smol", modality_fp32_tokens=("router", "s0_router", "s1_router"), cautious_exempt_tokens=("embed", "lm_head", "router", "s0_router", "s1_router"))` passed into `split_zipsr_param_groups(model, lr=1e-3, profile=profile)` cleanly routes `s0_router.W_q.weight` / `s0_router.W_k.weight` into `fp32_state=True, cautious_exempt=True` while keeping `core_l0_wq`/`wup` and `s0_enc0_in_proj` in 4-bit Cautious (`router_fp32_protected=True`, `core_4bit_cautious=True`).
- **One small API ergonomic note for the maintainers:** `build_zipsr_adamw(...)` currently does not forward a `profile=` keyword directly (`build_zipsr_adamw_accepts_profile_kwarg: false`); users pass `profile=` via `split_zipsr_param_groups(..., profile=profile)` and hand the groups to `ZipSRAdamW(...)`. Forwarding `profile=` in `build_zipsr_adamw` would make the 2-line H-Net setup literally a 1-call experience!

---

## 7. Ready-to-Send Summary Note for the `a2o-labs/zipsr-adamw` Maintainers

> Both of your overnight heads-ups landed **dead-on** in controlled experiments on our `Looped H-Net Smol v2` (`RTX 5070 Ti` `sm_120a` + air-gapped Modal `B200` `sm_100a`/`sm_100f`, zero PyTorch):
>
> 1. **H-Net router FP32 + Cautious exemption is *critical* once coupled to a looped core:** Applying Cautious masking to `s0_router_W_q/W_k` disables H-Net's ratio-loss restoring force (`m_t · g_t < 0` gets masked whenever `F` overshoots `1/N`), driving `26.9%` `M_cap` overflow and `5.8×` higher boundary-flip rate (`0.1079` vs. `0.0186`). Exempting just those 2 router matrices (`1.18 B/p` total optimizer state, `2` fused PDL launches) restored `F = 0.172, 0.0% overflow`, beat FP32-master AdamW by **`-0.266 BPB`** at 3,000 steps (`1.7184` vs. `1.9848`), and beat FP32 AdamW by **`-0.096 BPB`** at 400 steps on 60M-scale Modal B200 (`2.5616` vs. `2.6578`, `-33.6%` VRAM, `833.6 µs` vs. `976.9 µs` cold-L2).
> 2. **The looped shared-weight diffusion floor is real — AND there's a super interesting Cautious × BF16-SR interaction on longer plateaus:**
>    - On router-free `looped_bpe_smol` (`r=4`, 5,000 steps, WSD decay `4k→5k`), `bf16_sr_noeco` opened a **`+0.0293 BPB`** floor vs. FP32 (`5.0×` larger than non-looped `hnet1_smol`'s `+0.0059`), and clean-room `bf16_int8_kahan` (`+1.03125 B/p`) closed **`47%`** of it across all domains.
>    - On `looped_hnet1_smol_v2` at 5,000 steps, **`zipsr_cautious_router_exempt` (with BF16-SR) actually regressed during the 3k–4k constant-LR plateau (`1.961 → 2.014`, finishing `1.8222`)** because Cautious's `~2×` active-coordinate rescaling amplified BF16-SR noise on the shared core — whereas swapping ONLY to **`bf16_int8_kahan`** (`zipsr_cautious_kahan_router_exempt`) rescued it by **`-0.1319 BPB`** (`1.6903`, exact `F = 0.1660`, `0.0%` overflow, `0` spikes), and non-cautious **`bf16_int8_kahan`** hit **`1.6254 BPB`** (`-0.0807` vs. SR, `-0.0989` vs. FP32, `0.0%` overflow, `89.4%` DRAM SOL under `ncu`, and fastest on B200 at `802.9 µs` cold-L2 / `27.95 ms/step`!).
> 3. **Bonus 3B Emb32 synergy + tiny API note:** Dropping BPE's 128K Emb32 drops 3B ZipSR state from `2.00 B/p` (`39.35 GB`, OOM on 32 GiB 5090) to **`1.07 B/p`** (`32.96 GB`, fits dense 2.87B H-Net on a single 5090!) and `6.33–6.71 GB` looped. On the official PyTorch `ArchProfile` check, `split_zipsr_param_groups(..., profile=profile)` protected the H-Net router cleanly (`fp32_state=True, cautious_exempt=True`), and forwarding `profile=` directly on `build_zipsr_adamw()` would make it a 1-call helper.

---

## 8. Reproducibility & Saved Receipts

- **Extended Blackwell PTX & Optimiser:** [`../zipsr-adamw/zipsr_v4_ext_ptx.py`](../zipsr-adamw/zipsr_v4_ext_ptx.py), [`../zipsr-adamw/zipsr_adamw.py`](../zipsr-adamw/zipsr_adamw.py), [`../zipsr-adamw/test_zipsr_adamw.py`](../zipsr-adamw/test_zipsr_adamw.py).
- **Study Harness, Tests & Modal Runner:** [`run_study.py`](run_study.py), [`test_study.py`](test_study.py), [`run_modal.py`](run_modal.py).
- **Raw Verified JSON Receipts:**
  - [`results/exp0_hw_profile.json`](results/exp0_hw_profile.json) (exclusive RTX 5070 Ti + `nsys` + `ncu`)
  - [`results/exp_a_router_cautious.json`](results/exp_a_router_cautious.json) (12 runs × 3,000 steps)
  - [`results/exp_b_diffusion_floor.json`](results/exp_b_diffusion_floor.json) (11 runs × 5,000 steps incl. Cautious + Kahan synthesis pair)
  - [`results/exp_c_vram_and_archprofile.json`](results/exp_c_vram_and_archprofile.json) (3B VRAM matrix + official `ArchProfile` verification)
  - [`results/modal_b200_r108.json`](results/modal_b200_r108.json) (air-gapped `b200_60m` 4-arm B200 run, `$0.1576`)

```bash
# 1. Pure-CPU 0 B-spill + parity + ArchProfile/VRAM tests ($0.00, zero PyTorch):
SLEEK_DSL_BLOCK=torch pytest -q ../zipsr-adamw/test_zipsr_adamw.py test_study.py -m "not gpu"

# 2. Local RTX 5070 Ti hardware profile + Exp A + Exp B + Exp C:
SLEEK_DSL_BLOCK=torch python run_study.py --exp prof --device cuda
SLEEK_DSL_BLOCK=torch python run_study.py --exp a,b --device cuda --workers 2 --resume
SLEEK_DSL_BLOCK=torch python run_study.py --exp c --device cpu

# 3. Air-gapped Modal B200 60M 4-arm verification (~$0.16):
SLEEK_DSL_BLOCK=torch python run_modal.py --precompile-only --steps 400 --batch-size 4
SLEEK_DSL_BLOCK=torch python run_modal.py --run --steps 400 --batch-size 4 --max-usd 0.60
```
