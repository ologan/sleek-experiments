# `zipsr-looped-hnet`: ZipSR-AdamW × Looped H-Net Smol on NVIDIA Blackwell

Zero-PyTorch clean-room empirical study testing **4-bit ZipSR-AdamW** (with Blackwell `.f32x2` SIMD, `CREDUX`, PDL, per-tensor `lr_scale`/`wd_scale`, FP32 router protection, blockwise `redux.sync.add.u32` Cautious masking, and blockwise `int8` Kahan residual) inside **Looped H-Net Smol v2** on RTX 5070 Ti (`sm_120a`) and air-gapped Modal NVIDIA B200 (`sm_100a`/`sm_100f`).

See **[`REPORT.md`](REPORT.md)** for the full paper-style analysis, profiler counters (`nsys` + `ncu`), learning curves, and direct summary for the `a2o-labs/zipsr-adamw` maintainers.

## Headline Results

- **2 Fused PDL Kernels (`115 → 2` launches):** Collapses all 115 parameters of `LoopedHNetSmol` into `1` ZipSR MT kernel + `1` FP32-master MT kernel (`0 B` spills, `89.42%` DRAM SOL under `ncu`, `1.68×–1.83×` faster cold-L2 on RTX 5070 Ti, `-143` to `-174 µs` faster on B200 HBM3e).
- **H1 Validated (H-Net Router FP32 + Cautious Exemption):** Cautious masking on `s0_router_W_q/W_k` breaks H-Net's minimax ratio thermostat (`26.9%` overflow, `5.8×` higher boundary-flip rate). Exempting only the 2 router matrices restores `F = 0.172`, `0.0%` overflow, `-0.266 BPB` vs. FP32 AdamW at 3,000 steps (`1.7184` vs. `1.9848`), and **`-0.096 BPB` at 400 steps on 60M-scale Modal B200** (`2.5616` vs. `2.6578`, `-33.6%` VRAM, `$0.1576`).
- **H2 Validated + Cautious × SR Interaction Caught (5,000-Step WSD Decay):** Weight-tied `looped_bpe_smol` (`r=4`) exhibits a `5.0×` larger BF16-SR floor (`+0.0293`) than non-looped `hnet1_smol` (`+0.0059`), and `bf16_int8_kahan` closes `47%` of it. On `looped_hnet1_smol_v2`, Cautious + BF16-SR regresses during the 3k–4k plateau (`1.8222`), while swapping to `int8` Kahan rescues it by **`-0.1319 BPB`** (`1.6903`, exact `F = 0.1660`, `0.0%` ovf), and non-cautious `zipsr_bf16_int8_kahan` reaches **`1.6254 BPB`** (`-0.0807` vs. SR, `-0.0989` vs. FP32 AdamW, `2.20 B/p`, `0.0%` ovf).
- **3B Emb32 × Byte-Level Synergy:** Removing BPE's 128K embedding table cuts 3B ZipSR state from `2.00 B/p` (`39.35 GB`, OOM on RTX 5090) to **`1.07 B/p`** (`32.96 GB`, fitting dense 2.87B H-Net on a single 32 GiB RTX 5090!) and **`6.33–6.71 GB`** looped (`11.1× / 10.5×` smaller than dense BPE + FP32).

## Files

| File | Purpose |
|---|---|
| [`../zipsr-adamw/zipsr_v4_ext_ptx.py`](../zipsr-adamw/zipsr_v4_ext_ptx.py) | Clean-room PTX 8.8 multi-tensor ZipSR (`f32`/`bf16` grads, per-tensor `lr_scale`/`wd_scale`, `CREDUX` Cautious, `int8` Kahan) + FP32-master MT PDL kernels |
| [`../zipsr-adamw/zipsr_adamw.py`](../zipsr-adamw/zipsr_adamw.py) | Extended `ZipSRAdamW` (`weight_mode`, `use_cautious`, `fp32_param_tokens`, `cautious_exempt_tokens`, `reset_state()`) |
| [`run_study.py`](run_study.py) | Local study harness (`--exp prof,a,b,c`, `--workers 2`, `--resume`, `--only-runs`) |
| [`run_modal.py`](run_modal.py) | Zero-PyTorch air-gapped Modal B200 bundle builder & 4-arm runner (`sm_100f` model + `sm_100a` ZipSR) |
| [`test_study.py`](test_study.py) | CPU + GPU parity, `len(_bound_updates) == 2` graph capture, and smoke tests |
| [`REPORT.md`](REPORT.md) | Full technical report & maintainer summary |
| `results/*.json` | 5 verified raw JSON receipts (`exp0_hw_profile`, `exp_a_router_cautious`, `exp_b_diffusion_floor`, `exp_c_vram_and_archprofile`, `modal_b200_r108`) |
