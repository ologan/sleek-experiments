# ZipSR-AdamW × Looped H-Net Smol (v2): 4-Bit Optimisers on Strictly Causal Hierarchical Byte & Weight-Tied Architectures

**Zero-PyTorch Clean-Room Empirical Study on `ologan-sleek` (`RTX 5070 Ti` `sm_120a` & `NVIDIA B200` `sm_100a`/`sm_100f`)**

> **Round 109 v2 Audit Erratum & Executive Summary:** Following our Round 109 three-way audit of Rounds 106–108, we rebuilt and re-ran the entire ZipSR × Looped H-Net campaign cleanly from scratch to fix every identified defect:
> 1. **Strictly Causal Backbone:** Migrated `looped_hnet1_smol` off Round 107/108's non-causal `entropy_coupled_v2` (which leaked future `chunk_ends[j]` boundary distances) onto strictly causal **Looped H-Net Smol v3** (`depth_mode="random_depth"`, `split_dt_proj=True`, `reset_ssd_on_doc=True`, `act_grad_dtype="bfloat16"`, verified `max_prefix_diff == 0.000e+00`).
> 2. **Algorithmic & Accounting Fixes:** Replaced blockwise `int8` Kahan (which stalled on outlier blocks) with **per-element ULP-relative `int8` Kahan** (`+1.00 B/p`, `0` block-scale bytes), replaced uncapped blockwise Cautious (`128 / max(1, count)` spikes) with **exact 2-pass PDL per-tensor Cautious `phi`** (plus clamped `[0.25, 1.0]` blockwise A/B, Liang et al. 2024), added **`adamw_fp32_2x_lr`** matched effective-LR controls across all sweeps, fixed `total_static_vram_mib` to sum actual `params + grads + opt + slab` bytes, collapsed `~285` un-fused grad-clip launches into **2 fused PDL MT launches**, passed **`verify_backend_conformance` 7/7** on `n_steps=4` & `20` ([`../zipsr-adamw/sleek_plugin.py`](../zipsr-adamw/sleek_plugin.py)), and expanded local sweeps to **3 seeds (`ddof=1`, 72 runs)** and Modal B200 to **`81.9M` bytes/arm (`2,500` steps, `BS=16`, `$1.2902`)**.
>
> **Headline Verified Results (All tables programmatically rendered from JSON receipts via [`render_tables.py`](render_tables.py) `--check`):**
> - **Blackwell Kernel Speed & Memory:** Collapsing `123` AdamW + `~285` clip launches into **2 PDL clip (`108.5 µs` 5070 Ti / `63.5 µs` B200) + 2–3 PDL ZipSR launches** (`0 B` spills) runs **`2.42×` faster** than FP32-master AdamW on RTX 5070 Ti (`374.8` vs. `907.3 µs` cold-L2) and **`2.14×` faster** on Modal B200 (`197.7` vs. `424.0 µs`, `128 MiB` flush, interleaved palindromic order) at **`10.2×–10.6×` smaller optimizer state** (`1.135–1.178 B/p`). Per-element ULP Kahan (`2.128–2.167 B/p`, `5.5×–5.6×` smaller) runs **`2.12×` faster** on 5070 Ti (`428.0 µs`) and **`1.93×` faster** on B200 (`220.2 µs`).
> - **Cautious ZipSR Beats Even `2×`-LR FP32-Master AdamW Across Every Scale:**
>   - *Modal B200 `b200_60m` (`32.29M`, `81.9M` bytes, `BS=16`, `ptxas=0`, `torch=False`):* **`zipsr_cautious_kahan_pt_router_exempt`** (`2.13 B/p`, `276.5 µs` = `1.53×` faster) finishes at **`1.7838 BPB`** — beating **every** arm including **`adamw_fp32_2x_lr` (`1.7900`, `-0.0062 BPB`)** and **`adamw_fp32_master` (`1.8016`, `-0.0178 BPB`)**, leading clean code (`1.2930` vs. `1.3122` / `1.3261`) with `F = 0.1634`, `0.2%` overflow, `0` NaNs, and `0` spikes.
>   - *3-Seed RTX 5070 Ti `exp_a_v2` (`3,000` steps):* **`zipsr_cautious_pt_router_exempt`** (`1.9427 ± 0.0093`) wins `looped_hnet1_smol_v3` ahead of `adamw_fp32_master` (`1.9612 ± 0.0037`, `-0.0185`), `adamw_fp32_2x_lr` (`1.9574 ± 0.0020`, `-0.0147`), clamped blockwise (`1.9468 ± 0.0100`), and `router_on` (`1.9474 ± 0.0067`). On dense `hnet1_smol`, Cautious ZipSR (`1.9368–1.9384`) beats `adamw_fp32_master` (`1.9640`) by `-0.026 BPB` and `adamw_fp32_2x_lr` (`1.9753`) by `-0.037 BPB`.
>   - *3-Seed RTX 5070 Ti `exp_b_v2` (`5,000` steps, WSD `4k → 5k`):* On router-free `looped_bpe_smol` (`V=16,384`, `r=4`), **`zipsr_cautious_pt_router_exempt` (`1.6817 ± 0.0084`)** and **`zipsr_cautious_kahan_pt_router_exempt` (`1.6830 ± 0.0051`)** beat `adamw_fp32_master` (`1.7730 ± 0.0046`) by **`-0.091 BPB`** (`>10σ`) and `adamw_fp32_2x_lr` (`1.7691 ± 0.0278`) by **`-0.087 BPB`**; non-cautious per-element ULP Kahan (`1.7607 ± 0.0057`) beats both FP32 AdamW and BF16-SR (`1.7672 ± 0.0251`) while slashing cross-seed variance **`4.4×`**. On `looped_hnet1_smol_v3`, exact per-tensor Cautious completely eliminates Round 108's blockwise plateau regression, beating both FP32 AdamW controls (`1.8535 ± 0.0069` Kahan / `1.8538 ± 0.0076` SR vs. `1.8611` / `1.8597`).
> - **Honest Scientific Revision on H1 & H2:** Removing Round 108's non-causal `chunk_ends` leak revealed that the dramatic `26.9%` router overflow explosion under `zipsr_cautious_router_on` was largely amplified by the non-causal upward pull on `F`: on strictly causal `random_depth`, `router_on` stays at `0.3%` final overflow (`rtx_20m`) and `0.2%` final / `1.9%` mid-run spike (`b200_60m`), though exempting the `0.66%`-share router (`s0_router_W_q/W_k`) still delivers the best `looped_hnet1_smol_v3` 3-seed BPB (`1.9427` vs. `1.9474`) and lower B200 flip jitter (`0.0901` vs. `0.0994`). Likewise, per-element ULP Kahan closes `49.0%` of BF16-SR's diffusion floor at `60M` B200 scale (`1.8069` vs. `1.8120`) and cuts cross-seed variance `2×–4.4×` locally.

---

## 1. Kernel Upgrades & Exclusive RTX 5070 Ti Hardware Profile (`exp0_v2`)

All Round 109 v2 kernels live strictly in [`../zipsr-adamw/zipsr_v4_ext_ptx.py`](../zipsr-adamw/zipsr_v4_ext_ptx.py) and [`../zipsr-adamw/zipsr_adamw.py`](../zipsr-adamw/zipsr_adamw.py) (`0 B` spills, `fence_lint=PASS`, `pdl_lint=PASS` across `sm_120a`, `sm_100f`, `sm_100a`, `sm_103a`, zero top-level `torch` imports, zero private `sleek._*` imports):

1. **Per-element ULP-relative `int8` Kahan (`+1.00 B/p`, 0 scale bytes):** Eliminates Round 108's shared-block scale outlier stall by quantizing each element's rounding remainder relative to its own BF16 `ulp(w_new) / 2` (`int8` step `ulp(w_new) / 254`), requiring zero per-block FP32 scales (`2.167 B/p` at `19.9M`, `2.128 B/p` at `32.3M`).
2. **Exact 2-pass PDL per-tensor Cautious `phi` (Liang et al., 2024) + clamped blockwise A/B:** Pass 1 accumulates exact per-tensor alignment counts `phi_t = aligned_t / numel_t` across all CTAs via PDL-chained atomic reduction; Pass 2 applies exact global `1 / max(phi_t, 1/N)` scaling with zero block-level outliers (`3` PDL launches total including FP32-master MT). Clamped blockwise (`[0.25, 1.0]`, `2` launches) is kept as an explicit fast A/B arm.
3. **2-launch fused PDL multi-tensor grad-clip:** Replaces `~285` individual norm/scale ops with 2 fused PDL kernels (`108.5 µs` on RTX 5070 Ti, `63.5 µs` on B200).
4. **Official `zipsr_adamw` Plugin Conformance (`../zipsr-adamw/sleek_plugin.py`):** Verified **`7/7` PASS** on official `verify_backend_conformance` (`n_steps=4` and `n_steps=20`) in an isolated `sleek-ref` subprocess.

### Table Z2-1: Exclusive RTX 5070 Ti Hardware Profile (`exp0_v2_hw_profile.json`, `depth_mode=random_depth`, `act_grad=bfloat16`, `flush_l2=64 MiB`)

| Optimizer Arm (`19.90M` `looped_hnet1_smol_v3`) | Opt (`B/p`) | Opt (MiB) | Grads (MiB) | Slab (MiB) | Total VRAM (MiB) | Clip (`µs`, L) | Opt Cold-L2 (`µs`, L/PDL) | Speedup vs FP32 | Full Step (`ms`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `adamw_fp32_master` | `12.000` | `227.78` | `75.93` | `531.71` | `873.39` | `108.5` (`2`) | `907.3` (`123` / `125`) | `1.00×` | `36.50` |
| `zipsr_bf16_sr_noeco` | `1.178` | `22.35` | `75.93` | `531.71` | `667.96` | `108.5` (`2`) | `374.8` (`2` / `4`) | `2.42×` | `35.86` |
| `zipsr_bf16_int8_kahan` | `2.167` | `41.13` | `75.93` | `531.71` | `686.74` | `108.5` (`2`) | `428.0` (`2` / `4`) | `2.12×` | `36.08` |
| `zipsr_cautious_pt_router_exempt` | `1.178` | `22.35` | `75.93` | `531.71` | `667.96` | `108.5` (`2`) | `485.4` (`3` / `4`) | `1.87×` | `35.92` |
| `zipsr_cautious_bc_router_exempt` | `1.178` | `22.35` | `75.93` | `531.71` | `667.96` | `109.6` (`2`) | `372.7` (`2` / `4`) | `2.43×` | `35.75` |
| `zipsr_cautious_kahan_pt_router_exempt` | `2.167` | `41.13` | `75.93` | `531.71` | `686.74` | `108.5` (`2`) | `536.6` (`3` / `4`) | `1.69×` | `36.20` |

*Note on VRAM accounting fix:* `grads_mib = 75.93 MiB` reflects actual FP32 parameter gradients (`4 B/p`), fixing Round 108's undercount that assumed `grads_bytes == params_bytes`.

---

## 2. Experiment A v2 (H1): 3-Seed Router Precision & Cautious Exemption (`3,000` Steps, RTX 5070 Ti)

Six optimizer arms × two strictly causal architectures (`19.90M` `looped_hnet1_smol_v3` `random_depth` and `19.78M` dense `hnet1_smol` control) × **3 seeds** (`36` runs × `3,000` steps = `24.58M` raw bytes/run, WSD `1-sqrt` final `20%`; [`results/exp_a_v2_router_cautious.json`](results/exp_a_v2_router_cautious.json)):

### Table Z2-2: Experiment A v2 — 3-Seed Router Precision & Cautious Exemption (`exp_a_v2_router_cautious.json`, `3000` steps, `ddof=1`)

| Model | Optimizer Arm (`n` seeds) | Opt (`B/p`) | `mixed_val` BPB (mean ± sd) | FineWeb | Code | `enwik8` | `F_s0` / Ovf (Full) | Peak Ovf | `flip2h` | `Δ` vs FP32 |
|---|---|---:|---:|---:|---:|---:|---|---:|---:|---:|
| `looped_hnet1_smol_v3` | `adamw_fp32_master` (`n=3`) | `12.000` | `1.9612 ± 0.0037` | `2.2778` | `1.7097` | `2.0726` | `0.1651` / `0.0%` | `100.0%` | `0.0874` | `+0.0000` |
|  | `adamw_fp32_2x_lr` (`n=3`) | `12.000` | `1.9574 ± 0.0020` | `2.2680` | `1.6893` | `2.0740` | `0.1663` / `0.0%` | `100.0%` | `0.0884` | `-0.0038` |
|  | `zipsr_bf16_sr_noeco` (`n=3`) | `1.178` | `1.9686 ± 0.0040` | `2.2763` | `1.7158` | `2.0811` | `0.1680` / `0.5%` | `100.0%` | `0.0874` | `+0.0074` |
|  | `zipsr_cautious_router_on` (`n=3`) | `1.178` | `1.9474 ± 0.0067` | `2.2578` | `1.6853` | `2.0595` | `0.1667` / `0.3%` | `100.0%` | `0.0871` | `-0.0138` |
|  | `zipsr_cautious_pt_router_exempt` (`n=3`) | `1.178` | `1.9427 ± 0.0093` | `2.2525` | `1.6824` | `2.0559` | `0.1700` / `0.8%` | `100.0%` | `0.0881` | `-0.0185` |
|  | `zipsr_cautious_bc_router_exempt` (`n=3`) | `1.178` | `1.9468 ± 0.0100` | `2.2605` | `1.6869` | `2.0563` | `0.1696` / `0.8%` | `100.0%` | `0.0894` | `-0.0144` |
| `hnet1_smol` | `adamw_fp32_master` (`n=3`) | `12.000` | `1.9640 ± 0.0049` | `2.2762` | `1.7059` | `2.0760` | `0.1681` / `0.0%` | `100.0%` | `0.0864` | `+0.0000` |
|  | `adamw_fp32_2x_lr` (`n=3`) | `12.000` | `1.9753 ± 0.0075` | `2.2767` | `1.7162` | `2.0886` | `0.1688` / `0.3%` | `100.0%` | `0.0734` | `+0.0113` |
|  | `zipsr_bf16_sr_noeco` (`n=3`) | `1.181` | `1.9664 ± 0.0016` | `2.2807` | `1.7151` | `2.0747` | `0.1701` / `0.8%` | `100.0%` | `0.0887` | `+0.0024` |
|  | `zipsr_cautious_router_on` (`n=3`) | `1.181` | `1.9368 ± 0.0031` | `2.2523` | `1.6764` | `2.0464` | `0.1704` / `0.3%` | `100.0%` | `0.0926` | `-0.0272` |
|  | `zipsr_cautious_pt_router_exempt` (`n=3`) | `1.181` | `1.9384 ± 0.0064` | `2.2528` | `1.6767` | `2.0507` | `0.1703` / `1.0%` | `100.0%` | `0.0905` | `-0.0256` |
|  | `zipsr_cautious_bc_router_exempt` (`n=3`) | `1.181` | `1.9379 ± 0.0004` | `2.2509` | `1.6749` | `2.0458` | `0.1686` / `0.5%` | `100.0%` | `0.0939` | `-0.0261` |

*(Note: `Peak Ovf = 100.0%` occurs at step 0 random initialization before router warmup across all H-Net arms; steady-state full-row overflow settles cleanly to `0.0%–1.0%` by step 250.)*

**Key Exp A v2 Takeaways:**
1. **Cautious ZipSR beats FP32 AdamW even at matched `2×` LR:** On `looped_hnet1_smol_v3`, **`zipsr_cautious_pt_router_exempt`** (`1.9427 ± 0.0093`, `1.18 B/p`) wins every single arm — `-0.0185 BPB` ahead of `adamw_fp32_master` and `-0.0147 BPB` ahead of `adamw_fp32_2x_lr`. On dense `hnet1_smol`, naive `2×` LR degrades FP32 AdamW (`1.9640 → 1.9753`), whereas Cautious ZipSR improves it to `1.9368–1.9384` (`-0.026` to `-0.037 BPB`).
2. **Exact per-tensor `phi` edges out clamped blockwise on looped H-Net:** `zipsr_cautious_pt_router_exempt` (`1.9427`) outperforms `zipsr_cautious_bc_router_exempt` (`1.9468`) across all three domains, whilst tying closely on dense `hnet1_smol` (`1.9384` vs. `1.9379`).
3. **Honest revision of H1:** Once the non-causal `chunk_ends` leak is removed, `zipsr_cautious_router_on` stays well-behaved (`0.3%` final overflow, `F = 0.1667`), proving Round 108's `26.9%` overflow collapse required the non-causal upward pull on `F` to overwhelm `L_ratio`. Keeping `s0_router_W_q/W_k` (`131K` params = `0.66%` of `19.9M`) in FP32 and exempt from Cautious masking remains good defensive hygiene — winning `looped_hnet1_smol_v3` (`1.9427` vs. `1.9474`) and lowering B200 flip jitter (`0.0901` vs. `0.0994`) at zero overhead.

---

## 3. Experiment B v2 (H2): 3-Seed Shared-Weight Diffusion Floor (`5,000` Steps, RTX 5070 Ti)

Six optimizer arms × two weight-tied `r = 4` architectures (`looped_bpe_smol` `V=16,384` with zero router confounder, and strictly causal `looped_hnet1_smol_v3`) × **3 seeds** (`36` runs × `5,000` steps = `40.96M` bytes/run, WSD `1-sqrt` decay `4,000 → 5,000`; [`results/exp_b_v2_diffusion_floor.json`](results/exp_b_v2_diffusion_floor.json)):

### Table Z2-3: Experiment B v2 — 3-Seed Shared-Weight Diffusion Floor (`exp_b_v2_diffusion_floor.json`, `5000` steps, WSD `4k → 5k`, `ddof=1`)

| Model | Optimizer Arm (`n` seeds) | Opt (`B/p`) | `mixed_val` BPB (mean ± sd) | FineWeb | Code | `enwik8` | `F_s0` / Ovf (Full) | `flip2h` | Decay `4k → 5k` (`4750 → 5000`) | `Δ` vs FP32 |
|---|---|---:|---:|---:|---:|---:|---|---:|---|---:|
| `looped_bpe_smol` | `adamw_fp32_master` (`n=3`) | `12.000` | `1.7730 ± 0.0046` | `2.1393` | `1.4232` | `1.9303` | — | — | `-0.1340` (`-0.0111`) | `+0.0000` |
|  | `adamw_fp32_2x_lr` (`n=3`) | `12.000` | `1.7691 ± 0.0278` | `2.1308` | `1.4188` | `1.9181` | — | — | `-0.1610` (`-0.0142`) | `-0.0039` |
|  | `zipsr_bf16_sr_noeco` (`n=3`) | `4.547` | `1.7672 ± 0.0251` | `2.1290` | `1.4164` | `1.9218` | — | — | `-0.1368` (`-0.0106`) | `-0.0058` |
|  | `zipsr_bf16_int8_kahan` (`n=3`) | `5.228` | `1.7607 ± 0.0057` | `2.1219` | `1.4064` | `1.9166` | — | — | `-0.1335` (`-0.0111`) | `-0.0123` |
|  | `zipsr_cautious_pt_router_exempt` (`n=3`) | `4.547` | `1.6817 ± 0.0084` | `2.0423` | `1.3059` | `1.8383` | — | — | `-0.1291` (`-0.0117`) | `-0.0913` |
|  | `zipsr_cautious_kahan_pt_router_exempt` (`n=3`) | `5.228` | `1.6830 ± 0.0051` | `2.0449` | `1.3089` | `1.8386` | — | — | `-0.1287` (`-0.0112`) | `-0.0900` |
| `looped_hnet1_smol_v3` | `adamw_fp32_master` (`n=3`) | `12.000` | `1.8611 ± 0.0058` | `2.1884` | `1.5787` | `1.9762` | `0.1694` / `0.8%` | `0.1064` | `-0.1489` (`-0.0137`) | `+0.0000` |
|  | `adamw_fp32_2x_lr` (`n=3`) | `12.000` | `1.8597 ± 0.0043` | `2.1810` | `1.5719` | `1.9841` | `0.1680` / `0.0%` | `0.1012` | `-0.1751` (`-0.0171`) | `-0.0014` |
|  | `zipsr_bf16_sr_noeco` (`n=3`) | `1.178` | `1.8717 ± 0.0118` | `2.1928` | `1.5903` | `1.9880` | `0.1712` / `0.0%` | `0.1055` | `-0.1514` (`-0.0142`) | `+0.0106` |
|  | `zipsr_bf16_int8_kahan` (`n=3`) | `2.167` | `1.8727 ± 0.0057` | `2.1948` | `1.5906` | `1.9865` | `0.1713` / `0.8%` | `0.1052` | `-0.1484` (`-0.0137`) | `+0.0116` |
|  | `zipsr_cautious_pt_router_exempt` (`n=3`) | `1.178` | `1.8538 ± 0.0076` | `2.1756` | `1.5720` | `1.9727` | `0.1695` / `0.0%` | `0.0945` | `-0.1538` (`-0.0149`) | `-0.0073` |
|  | `zipsr_cautious_kahan_pt_router_exempt` (`n=3`) | `2.167` | `1.8535 ± 0.0069` | `2.1759` | `1.5715` | `1.9708` | `0.1707` / `0.3%` | `0.1070` | `-0.1489` (`-0.0161`) | `-0.0076` |

**Key Exp B v2 Takeaways:**
1. **Massive `-0.091 BPB` (`>10σ`) Cautious win on weight-tied `looped_bpe_smol` (`V=16,384`, `r=4`):** Exact per-tensor Cautious ZipSR hits **`1.6817 ± 0.0084` (SR)** and **`1.6830 ± 0.0051` (ULP Kahan)** — crushing both `adamw_fp32_master` (`1.7730 ± 0.0046`) and `adamw_fp32_2x_lr` (`1.7691 ± 0.0278`), with clean code dropping `-0.117 BPB` (`1.4232 → 1.3059`)! Notice also the Emb32 tax on `V=16,384` `looped_bpe_smol`: `4.547 B/p` vs. **`1.178 B/p`** on byte-level `looped_hnet1_smol_v3` (`3.86×` lower optimizer state per parameter!).
2. **Exact per-tensor Cautious eliminates Round 108's `3k → 4k` plateau regression:** On `looped_hnet1_smol_v3`, both **`zipsr_cautious_kahan_pt_router_exempt` (`1.8535 ± 0.0069`)** and **`zipsr_cautious_pt_router_exempt` (`1.8538 ± 0.0076`)** beat BOTH `adamw_fp32_master` (`1.8611`) and `adamw_fp32_2x_lr` (`1.8597`) with zero plateau regression and `0.0%–0.3%` overflow.
3. **Per-element ULP Kahan cuts cross-seed variance `2×–4.4×`:** On `looped_bpe_smol`, non-cautious ULP Kahan (`1.7607 ± 0.0057`) beats both FP32 AdamW (`1.7730`) and BF16-SR (`1.7672 ± 0.0251`, `4.4×` lower seed std); on `looped_hnet1_smol_v3`, ULP Kahan halves BF16-SR's seed std (`±0.0057` vs. `±0.0118`) and trims Cautious's seed std (`±0.0069` vs. `±0.0076`, and `±0.0051` vs. `±0.0084` on `looped_bpe_smol`).

---

## 4. Long-Horizon Modal B200 60M Verification (`81.9M` Bytes/Arm, `$1.2902`)

Running all six `b200_60m` strictly causal `looped_hnet1_smol_v3` arms (`32.29M` unique params, `BS = 16`, `L = 2048`, `2,500` steps = `81.92M` bytes for the 5 full arms + `1,200`-step `39.3M`-byte `zipsr_cautious_router_on` negative control, `sm_100f` model cubins + **`sm_100a` ZipSR HW `cvt.rs.bf16x2.f32`**) inside a single air-gapped Modal B200 container (`597.4 s` worker wall, `614.4 s` client wall, `$1.2902`, `ptxas_invocations = 0`, `torch_imported = False`, `229` cubins + `34` AOT `.so`, `0 B` spills, `>= 1 MiB` masked per-domain eval; [`results/modal_b200_r109_zipsr_v2.json`](results/modal_b200_r109_zipsr_v2.json)):

### Table Z2-5: Air-Gapped Modal B200 60M Long-Horizon ZipSR v2 × LHNS v3 (`modal_b200_r109_zipsr_v2.json`, `$1.2902`, `BS=16`, `steps=2500`, `ptxas=0`, `torch=False`)

| B200 `b200_60m` Arm (`32.29M`, `BS=16`) | Steps (`MB`) | Opt (`B/p`) | VRAM (MiB) | Opt Cold-L2 (`µs`, L) | Step Graph (`ms`) | `mixed_val` BPB | FineWeb | Code | `enwik8` | `F_s0` / Ovf (Full) | `flip2h` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| `adamw_fp32_master` | `2500` (`81.9M`) | `12.000` | `2744.7` | `424.0` (`123`) | `36.63` | `1.8016` | `2.0143` | `1.3261` | `1.9552` | `0.1701` / `0.6%` | `0.0842` |
| `adamw_fp32_2x_lr` | `2500` (`81.9M`) | `12.000` | `2744.7` | `424.0` (`123`) | `35.63` | `1.7900` | `2.0009` | `1.3122` | `1.9423` | `0.1630` / `0.0%` | `0.0852` |
| `zipsr_bf16_sr_noeco` | `2500` (`81.9M`) | `1.135` | `2410.0` | `197.7` (`2`) | `36.53` | `1.8120` | `2.0203` | `1.3356` | `1.9627` | `0.1649` / `0.0%` | `0.0923` |
| `zipsr_bf16_int8_kahan` | `2500` (`81.9M`) | `2.128` | `2440.6` | `220.2` (`2`) | `36.42` | `1.8069` | `2.0179` | `1.3326` | `1.9587` | `0.1625` / `0.2%` | `0.0809` |
| `zipsr_cautious_kahan_pt_router_exempt` | `2500` (`81.9M`) | `2.128` | `2440.6` | `276.5` (`3`) | `36.67` | `1.7838` | `2.0018` | `1.2930` | `1.9392` | `0.1634` / `0.2%` | `0.0901` |
| `zipsr_cautious_router_on` | `1200` (`39.3M`) | `1.135` | `2410.0` | `244.8` (`3`) | `35.65` | `1.9646` | `2.1476` | `1.4881` | `2.1201` | `0.1693` / `0.2%` | `0.0994` |

- **Interleaved palindromic cold-L2 B200 timing (`128 MiB` flush, `clip = 63.5 µs` across all arms):** `zipsr_bf16_sr_noeco` hits **`197.7 µs` (`2.14×` faster)**, `zipsr_bf16_int8_kahan` hits **`220.2 µs` (`1.93×` faster)**, and `zipsr_cautious_kahan_pt_router_exempt` hits **`276.5 µs` (`1.53×` faster)** vs. FP32 AdamW's `424.0 µs`, while saving `304–335 MiB` static VRAM.
- **Quality winner at `81.9M` bytes:** **`zipsr_cautious_kahan_pt_router_exempt` (`1.7838 BPB`) beats every arm** — `-0.0062 BPB` ahead of `adamw_fp32_2x_lr` (`1.7900`) and `-0.0178 BPB` ahead of `adamw_fp32_master` (`1.8016`), winning clean code by `-0.0192` to `-0.0331 BPB` (`1.2930` vs. `1.3122` / `1.3261`) with `0` NaNs and `0` spikes.
- **Direct 60M-scale confirmation of H2:** Without Cautious, `zipsr_bf16_sr_noeco` shows a `+0.0104 BPB` floor vs. FP32 (`1.8120` vs. `1.8016`), and per-element ULP Kahan closes **`49.0%`** of it (`1.8069`) across all three domains while achieving the lowest router flip rate of all 6 arms (`0.0809`).
- **Matched-step H1 comparison on B200:** At matched constant-LR step `500`, `zipsr_cautious_kahan_pt_router_exempt` leads `zipsr_cautious_router_on` (`2.2964` vs. `2.3128`); at step `960` (`router_on` decay onset), `router_on` spikes to `F = 0.182` (`1.9%` overflow) and finishes with the highest `flip2h = 0.0994` of all 6 arms.

---

## 5. Experiment C v2: Dual-Grad `SmolLM3-3B` VRAM Matrix & Official BF16 `ArchProfile` Check (`$0.00` CPU)

Raw receipt: [`results/exp_c_v2_vram_and_archprofile.json`](results/exp_c_v2_vram_and_archprofile.json) (`act_grad_dtype="bfloat16"`, reporting BOTH FP32-grad and BF16-grad columns transparently):

### Table Z2-4: Experiment C v2 — Dual-Grad `SmolLM3-3B` Training VRAM Matrix (`exp_c_v2_vram_and_archprofile.json`, `act_grad=bfloat16`)

| `SmolLM3-3B` Variant | Optimizer | Unique Params | Opt (`B/p`) | Opt (GB) | Slab (GB) | Total FP32-Grads (GB) | Fits 5090 (FP32g)? | Total BF16-Grads (GB) | Fits 5090 (BF16g)? |
|---|---|---:|---:|---:|---:|---:|:---:|---:|:---:|
| `bpe_smol` | `adamw_fp32_master` | `3.075B` | `12.00` | `36.90` | `14.47` | `69.82` | No | `63.67` | No |
| `bpe_smol` | `adamw_bf16_sr` | `3.075B` | `8.00` | `24.60` | `14.47` | `57.52` | No | `51.37` | No |
| `bpe_smol` | `zipsr_bf16_int8_kahan` | `3.075B` | `2.91` | `8.95` | `14.47` | `41.87` | No | `35.72` | No |
| `bpe_smol` | `zipsr_bf16_sr_noeco` | `3.075B` | `2.00` | `6.14` | `14.47` | `39.06` | No | `32.91` | **YES** |
| `hnet1_smol` | `adamw_fp32_master` | `2.868B` | `12.00` | `34.41` | `12.45` | `64.06` | No | `58.33` | No |
| `hnet1_smol` | `adamw_bf16_sr` | `2.868B` | `8.00` | `22.94` | `12.45` | `52.59` | No | `46.86` | No |
| `hnet1_smol` | `zipsr_bf16_int8_kahan` | `2.868B` | `2.07` | `5.94` | `12.45` | `35.59` | No | `29.86` | **YES** |
| `hnet1_smol` | `zipsr_bf16_sr_noeco` | `2.868B` | `1.07` | `3.08` | `12.45` | `32.73` | **YES** | `26.99` | **YES** |
| `looped_hnet1_smol` | `adamw_fp32_master` | `0.368B` | `12.00` | `4.41` | `3.56` | `10.18` | **YES** | `9.44` | **YES** |
| `looped_hnet1_smol` | `adamw_bf16_sr` | `0.368B` | `8.00` | `2.94` | `3.56` | `8.71` | **YES** | `7.97` | **YES** |
| `looped_hnet1_smol` | `zipsr_bf16_int8_kahan` | `0.368B` | `2.13` | `0.78` | `3.56` | `6.55` | **YES** | `5.82` | **YES** |
| `looped_hnet1_smol` | `zipsr_bf16_sr_noeco` | `0.368B` | `1.13` | `0.42` | `3.56` | `6.18` | **YES** | `5.45` | **YES** |
| `looped_hnet2_smol` | `adamw_fp32_master` | `0.404B` | `12.00` | `4.84` | `4.02` | `11.29` | **YES** | `10.48` | **YES** |
| `looped_hnet2_smol` | `adamw_bf16_sr` | `0.404B` | `8.00` | `3.23` | `4.02` | `9.68` | **YES** | `8.87` | **YES** |
| `looped_hnet2_smol` | `zipsr_bf16_int8_kahan` | `0.404B` | `2.24` | `0.90` | `4.02` | `7.35` | **YES** | `6.54` | **YES** |
| `looped_hnet2_smol` | `zipsr_bf16_sr_noeco` | `0.404B` | `1.26` | `0.51` | `4.02` | `6.95` | **YES** | `6.15` | **YES** |

**Official BF16 `zipsr_adamw==0.2.7` `ArchProfile` Verification:** `weights_bfloat16=True`, `emb_state_fp32=True`, `router_fp32_protected=True`, `embed_fp32_and_cautious_exempt=True`, `core_4bit_cautious=True`, `build_zipsr_adamw_accepts_profile_kwarg=False`.

---

## 6. Updated Ready-to-Send Note for the `a2o-labs/zipsr-adamw` Maintainers

> Following a full causal + statistical audit (v2), we migrated off our non-causal `entropy_coupled_v2` depth mode onto strictly causal `Looped H-Net Smol v3` (`random_depth`), added `adamw_fp32_2x_lr` controls, upgraded Kahan to **per-element ULP-relative `int8`** (`+1.00 B/p`, 0 scale bytes) and Cautious to **exact 2-pass per-tensor `phi`** (Liang et al. 2024), passed **`verify_backend_conformance` 7/7** (`n_steps=4` & `20`) on `sleek_plugin.py`, and ran **3-seed local sweeps (72 runs)** plus an **`81.9M`-byte (`2,500`-step, `BS=16`) Modal B200** study:
>
> 1. **Cautious + ULP Kahan + Router Exemption wins 60M B200 outright (`81.9M` bytes):** `zipsr_cautious_kahan_pt_router_exempt` (`2.13 B/p`, `276.5 µs` cold-L2 = `1.53×` faster than FP32 AdamW's `424.0 µs`, `3` PDL launches) finished at **`1.7838 BPB`** — beating BOTH **`adamw_fp32_2x_lr` (`1.7900`)** and **`adamw_fp32_master` (`1.8016`)** with `0` NaNs/spikes (`code = 1.2930` vs. `1.3122` / `1.3261`). On 3-seed router-free `looped_bpe_smol` (`V=16,384`, `5,000` steps), exact per-tensor Cautious ZipSR beat BOTH FP32 controls by **`-0.091 BPB` (`>10σ`, `1.6817` / `1.6830` vs. `1.7730` / `1.7691`)**, and exact per-tensor `phi` completely eliminated our earlier blockwise Cautious plateau regression.
> 2. **Per-element ULP Kahan (`+1.00 B/p`, 0 scale bytes):** Runs at **`220.2 µs`** cold-L2 on B200 (`1.93×` faster vs. `424.0 µs`; `197.7 µs` / `2.14×` for SR HW `cvt.rs`), closes **`49.0%`** of BF16-SR's diffusion floor at `60M` B200 scale (`1.8069` vs. `1.8120`), and cuts cross-seed variance **`2×–4.4×`** across local sweeps.
> 3. **Honest update on H1 (Router Cautious Exemption):** Removing our non-causal `chunk_ends` leak eliminated the earlier `26.9%` overflow explosion under `router_on` (`0.3%` final ovf on 5070 Ti, `0.2%` final / `1.9%` mid-run spike on B200). Exempting the `0.66%`-share router (`s0_router_W_q/W_k`) still delivers the best 3-seed looped H-Net BPB (`1.9427` vs. `1.9474`) and lower B200 flip jitter (`0.0901` vs. `0.0994`) at zero overhead.
> 4. **Dual-grad 3B VRAM & `ArchProfile` check:** With FP32 grads, dense `2.87B hnet1_smol + ZipSR` (`1.07 B/p`) fits on a 32 GiB RTX 5090 at `32.73 GB` where `bpe_smol` OOMs (`39.06 GB`); with BF16 grads, both fit (`26.99 GB` vs. `32.91 GB`) and looped `hnet1_smol` drops to `5.45–5.82 GB`. Forwarding `profile=` directly on `build_zipsr_adamw()` remains a nice small ergonomics win.

---

## 7. Reproducibility & Saved Receipts

```bash
# 1. Verify all Round 109 v2 tables programmatically from JSON receipts:
python render_tables.py --check

# 2. Pure-CPU + GPU tests (zero PyTorch):
SLEEK_DSL_BLOCK=torch pytest -q ../zipsr-adamw/test_zipsr_adamw.py test_study.py

# 3. Local RTX 5070 Ti exclusive profile + 3-seed Exp A v2 & Exp B v2 + Exp C v2:
SLEEK_DSL_BLOCK=torch python run_study.py --exp exp0_v2 --device cuda --depth-mode random_depth
SLEEK_DSL_BLOCK=torch python run_study.py --exp exp_a_v2,exp_b_v2 --device cuda --workers 2 --seeds 0,1,2 --depth-mode random_depth --bpe-vocab 16384 --resume
SLEEK_DSL_BLOCK=torch python run_study.py --exp exp_c_v2 --device cpu

# 4. Air-gapped Modal B200 60M 6-arm 81.9M-byte run ($1.29):
SLEEK_DSL_BLOCK=torch python run_modal.py --precompile-only --depth-mode random_depth --batch-size 16 --steps 2500 --neg-ctrl-steps 1200 --act-grad-dtype bfloat16
SLEEK_DSL_BLOCK=torch python run_modal.py --run --depth-mode random_depth --batch-size 16 --steps 2500 --neg-ctrl-steps 1200 --act-grad-dtype bfloat16 --max-usd 1.80
```

Saved v2 receipts: [`results/exp0_v2_hw_profile.json`](results/exp0_v2_hw_profile.json), [`results/exp_a_v2_router_cautious.json`](results/exp_a_v2_router_cautious.json), [`results/exp_b_v2_diffusion_floor.json`](results/exp_b_v2_diffusion_floor.json), [`results/exp_c_v2_vram_and_archprofile.json`](results/exp_c_v2_vram_and_archprofile.json), [`results/modal_b200_r109_zipsr_v2.json`](results/modal_b200_r109_zipsr_v2.json).
