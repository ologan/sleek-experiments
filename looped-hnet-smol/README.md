# Looped H-Net Smol — 2-D Adaptive Byte-Level Compute on Blackwell

Clean-room, zero-PyTorch research suite built on `ologan-sleek` (`sleek.autograd`, `sleek.ssm`, `sleek.algorithms`, `sleek.dsl.attention`, `sleek.graph.conditional`) combining **H-Net Dynamic Chunking** (Axis 1: spatial byte compression) with **Looped SmolLM3 `3:1 RoPE:NoPE` GQA** (Axis 2: recurrent core depth) inside single static-slab Blackwell `CUDAGraph`s.

> **Full Paper-Grade Research Report:** See [`REPORT.md`](REPORT.md) for all 6 experiments (`80+` runs on `328 MB` real FineWeb + Nemotron Code + `enwik8` + Cartesia Part 2 perturbations + 4 ID/OOD algorithmic tasks), mechanistic discoveries (*The Residual-Bypass Fixed-Point Trap*, *The Double-Halting Dilemma*, *Spatial-Depth Feedback Drift*, 3 optimization reversals), verbatim 2-D byte compute maps, and live Modal B200/B300 verification.

## Headline Numbers

| Benchmark / Metric | Result | Verified Hardware |
|---|---|---|
| **Iso-FLOP Spatial-to-Depth Subsidy** (`~46 MFLOP/B`, `mixed_val`) | `11.25M` `looped_hnet1_smol` (`2.0724` BPB) beats `11.02M` `looped_bpe_smol` (`2.1349`) by `-0.063 BPB`, ties `20M` `bpe_smol` (`2.0686`) w/ `43.5%` fewer params | RTX 5070 Ti (`sm_120a`) |
| **Perturbation Robustness & Stability** | `-0.42` BPB vs. BPE on SpongeBob casing, `-0.10` BPB on multilingual UTF-8; `10×` fewer loss spikes `>0.5` (`28–34` vs. `281–387`), `0` divergences across 16 H-Net runs | RTX 5070 Ti (`sm_120a`) |
| **60M Scale Iso-FLOP** (`b200_60m`, `113.25–114.25 MFLOP/B`, `0`-bit graph parity) | `36.91M` `looped_hnet2_smol` (`2.9009`) beats `89.72M` `hnet1_smol` (`2.9937`) w/ `58.9%` fewer params & `31.47M` `looped_bpe_smol` (`3.1424`) by `-0.242 BPB` | Modal B200 (`sm_100`) & B300 (`sm_103`) |
| **Zero-Param `entropy_coupled` Depth Routing** | Shatters Huginn 1-step fixed-point trap: `-0.113 BPB` monotonic drop `r=1 → 4` (`2.2354 → 2.1223`), `Spearman(chunk_len, E[r]) = -0.950` | RTX 5070 Ti & B200 |
| **Flat Depth-1 `IF` + `WHILE` 2-D Byte Decode** | `17.6×–29.3×` speedup (5070 Ti) / `6.2×–10.1×` (B200/B300), `max_conditional_depth=1`, **14/14 3-way bit-exact SHA-256 parity** (`a97ec73cffb18a09...`) | RTX 5070 Ti == B200 == B300 |
| **`SmolLM3-3B` Static-Slab Training VRAM** | `70.11 GB` (dense BPE) → **`10.33 GB`** AdamW / **`8.86 GB`** AdamW+SR (`6.8×` collapse, fits single 16 GB RTX 5070 Ti) | Exact Sleek Planner (`$0.00`) |

## Layout

- `config.py` — 4 scales (`tiny_ci`, `rtx_20m`, `b200_60m`, `smollm3_3b_plan`), 6 architecture variants, Iso-Param / Iso-FLOP presets & FLOP/byte calculator.
- `model.py` — Zero-PyTorch `LoopedHNetSmolModel` (1-stage & 2-stage H-Net + Looped SmolLM3 core, 5 depth modes incl. `entropy_coupled`, TBPTT, per-stage LR/WD, single-`CUDAGraph` `Trainer`).
- `prepare_corpora.py` / `data_pipeline.py` / `eval_algorithmic.py` — Leak-free 328 MB real-world multi-domain corpora builder (`FineWeb` + `Nemotron Code` + `enwik8`), lossless Byte-Level BPE, Cartesia Part 2 perturbations, and 4 ID/OOD algorithmic tasks.
- `diagnostics.py` — 2-D spatial $\times$ depth compute map extractor (`Pearson`/`Spearman`), per-stage gradient norm diagnostics, trajectory contraction, and router health telemetry.
- `decode_2d.py` — 15 pure-PTX `0 B`-spill decode kernels + flat depth-1 `StagedConditionalGraphRunner` (`child` + `IF` + gated `WHILE`).
- `run_experiments.py` — Complete 6-experiment (`1a/1b/1c/2/3/4/5/6`) reproducible harness with atomic JSON receipts.
- `run_modal.py` — Offline `sm_100f` bundle precompiler (`$0.00`) + single-container air-gapped Modal B200/B300 dispatcher (`SLEEK_PTX_OFFLINE=1`, `SLEEK_AOT_OFFLINE=1`, zero PyTorch, hard `--max-usd` guard).
- `results/` — Saved JSON receipts from RTX 5070 Ti (`results_rtx5070ti.json` + `exp1a..exp6`) and Modal (`modal_b200_r104.json`, `modal_b300_r104.json`).
- `tests/` — CPU & GPU unit tests (`test_data_and_algo.py`, `test_model_and_diag_cpu.py`, `test_decode_2d_cpu.py`, `test_run_experiments_cpu.py`).

## Quick Start

```bash
# Run all CPU tests (zero PyTorch)
SLEEK_DSL_BLOCK=torch pytest -q tests/

# Dry-run Modal B200/B300 plan ($0.00)
SLEEK_DSL_BLOCK=torch python run_modal.py --dry-run --gpus b200 b300

# Run a fast CPU smoke of the experiment harness
SLEEK_DSL_BLOCK=torch python run_experiments.py --cpu-smoke
```
