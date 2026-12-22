# Smol Training Playbook — Zero-PyTorch Blackwell Sleek Implementation

A clean-room, **100% PyTorch-free** NVIDIA Blackwell implementation of HuggingFaceTB's [**Smol Training Playbook**](https://huggingface.co/spaces/HuggingFaceTB/smol-training-playbook) (cloned locally for reference at `/data/agent/sleek/src/smol-training-playbook`) built strictly on public `sleek.*`, `sleek.autograd.*`, `sleek.ptx.*`, and `sleek_ptx` APIs — plus a built-in architectural hook for **Looped SmolLM3**.

> **Hard Invariants:** Runs cleanly under `SLEEK_DSL_BLOCK=torch` with zero `torch` imports, zero private `sleek._*` imports, `0 B` local-memory spills (`allow_spill=False`) across `sm_120a`, `sm_100f`, and `sm_103f`, and clean strict `sleek_ptx` `fence_lint`.

---

## 1. Playbook-to-Sleek Design Map

Every architectural, stability, optimization, and systems choice below is traced directly to `/data/agent/sleek/src/smol-training-playbook/app/src/content/article.mdx`:

| Playbook Topic & Section | SmolLM3-3B Playbook Recipe | Sleek Zero-PyTorch Implementation |
|---|---|---|
| **Base Architecture** (§"Designing the Model Architecture -> Architecture Choices", Table `llms-landscape-pretrain`, L725–735) | Dense 3.075B Transformer: 36 layers, `hidden=2048`, `intermediate=11008` (SwiGLU), `vocab=128256`, Pre-RMSNorm (`eps=1e-6`), truncated normal `std=0.02` | [`config.py`](config.py) (`smollm3_3b()`) + [`model.py`](model.py) (`ag.rms_norm`, `ag.swiglu`, `ag.linear`, automatic e-graph fusion to `add_rms_norm` / `swiglu`) |
| **Grouped-Query Attention** (§"Ablation—GQA Beats MHA", L813–873) | 4:1 GQA (`16` Q heads / `4` KV heads, `head_dim=128` in SmolLM3-3B; `32` Q / `8` KV in 1B baseline) | [`model.py`](model.py) (`ag.attention` 4-D GQA with deterministic Blackwell fwd + 3-kernel bwd) |
| **Hybrid 3:1 RoPE:NoPE** (§"Hybrid Positional Encoding Approaches", L1170–1223) | Removes RoPE on every 4th layer (`no_rope_layer_interval=4`: 27 RoPE + 9 NoPE across 36 layers) for long-context retrieval without short-context loss | [`config.py`](config.py) (`layer_uses_rope`) + [`model.py`](model.py) (applies `ag.rope` on layers `(i+1)%4 != 0`, skips on NoPE layers) |
| **Intra-Document Masking** (§"Document Masking", L876–986) | Packs variable-length documents with EOS separators; blocks cross-document attention and resets positions at EOS boundaries (4k -> 64k extension) | [`schedules.py`](schedules.py) (`pack_documents`, `IntraDocPacker`, `sleek.create_block_mask(..., doc_id=doc_ids)`) + [`ptx_helpers.py`](ptx_helpers.py) (`smol_intra_doc_ids`, `smol_rope_tables_from_pos`) |
| **Embedding Sharing** (§"Embedding Sharing", L989–1047) | Tied input & LM-head embeddings (`tie_word_embeddings=True`) save ~263M params at 1B/3B scale with equal or better depth-matched quality | [`model.py`](model.py) (shares `embed_weight` directly with fused chunked `ag.linear_cross_entropy`, toggling cleanly to `lm_head_weight` for untied ablation) |
| **Stability: Z-Loss, No-WD Embeddings, QK-Norm** (§"Improving Stability", L1286–1389) | Adopted **no weight decay on embeddings**; omitted Z-loss only due to unoptimized Nanotron overhead; omitted QK-norm due to RNoPE long-context degradation | Fused `ag.linear_cross_entropy(..., z_loss=...)`, standalone pure-PTX 8.8 `smol_z_loss_logit_monitor` / `smol_z_loss_bwd_logits` (`custom_vjp`), `PlaybookAdamW` (0 WD on embeddings & norms), and optional `qk_norm=True` toggle |
| **WSD LR Schedule & AdamW** (§"Optimizer and Training Hyperparameters", L2055–2435) | AdamW (`beta1=0.9, beta2=0.95, eps=1e-8, wd=0.1, clip=1.0`), peak LR `2e-4`, **WSD** (`warmup=2000`, stable, `10%` decay) enabling mid-training annealing branches | [`schedules.py`](schedules.py) (`WSDSchedule` with `1-sqrt`/`cosine`/`linear` decay + `.branch_decay(...)`, `CosineSchedule`) + `ag.AdamW` / `PlaybookAdamW` |
| **1-Variable-at-a-Time Ablations** (§"Ablation Setup" & §"Rules of Engagement", L441–693) | Controlled single-variable diffs over fixed data/seeds (`135M`/`360M`/`1B` proxies + `3B` 100B-tok runs), tracking loss + throughput/MFU | [`ablation_runner.py`](ablation_runner.py) (`ABLATION_OVERRIDES`, `diff_from_baseline` enforcement, JSON ledger, `ThroughputTracker`) |
| **Memory Planning & Single-GPU Fit** (§"Optimizing Training Throughput", L5642–5718) | Playbook Nanotron `predict_memory` peaked at **74 GB** on 80 GB H100, forcing `TP=2` (which caused Mystery #4's TP-seeding bug at 1T tokens!) | `$0.00` CPU `ag.Trainer.plan_memory` + static-slab liveness packing + masterless BF16 stochastic rounding (`adamw_sr`) |

---

## 2. Offline `$0.00` CPU Verification Highlights

### Pure-PTX 8.8 Helper Kernels (`0 B` Spills + Strict `fence_lint`)

Compiled via `sleek.ptx.compile_ptx_to_cubin(..., allow_spill=False, lint=True)` across `sm_120a`, `sm_100f`, and `sm_103f`:

| Kernel (`ptx_helpers.py`) | Role | `sm_120a` Regs | `sm_100f` Regs | `sm_103f` Regs | Stack Spills | Shared Mem | `sleek_ptx` Lint |
|---|---|---:|---:|---:|---:|---:|---|
| `smol_intra_doc_ids` | Packed `input_ids -> (doc_ids, pos_ids)` EOS reset scan | 32 | 32 | 32 | **0 B** | 0 B | Clean (`0` diags) |
| `smol_rope_tables_from_pos` | Per-token range-reduced RoPE `(cos, sin)` from reset `pos_ids` | 18 | 18 | 18 | **0 B** | 0 B | Clean (`0` diags) |
| `smol_z_loss_logit_monitor` | Fused 256-thread/row `max_logit`, `lse`, and `lambda * lse^2` | 27 | 26 | 28 | **0 B** | 64 B | Clean (`0` diags) |
| `smol_z_loss_bwd_logits` | Fused analytical Z-loss backward `d_logits` | 18 | 18 | 18 | **0 B** | 0 B | Clean (`0` diags) |

### Static-Slab VRAM Planning on Blackwell B200 (`$0.00` CPU via `Trainer.plan_memory`)

| Preset (`config.py`) | Params | Layout (`BS x T`) | Optimizer | Params VRAM | Opt State | Slab Peak (Saved %) | Total Accounted VRAM |
|---|---:|---|---|---:|---:|---:|---:|
| `smollm3_3b` | 3.075B | `1 x 4096` BF16 | `adamw` (FP32 master) | 6.15 GB | 36.90 GB | 14.15 GB (**76.5%**) | **69.50 GB** |
| `smollm3_3b` | 3.075B | `1 x 4096` BF16 | `adamw_sr` (masterless BF16-SR) | 6.15 GB | **24.60 GB** | 14.15 GB (**76.5%**) | **57.20 GB** (-12.30 GB) |
| `smol_proxy_360m` | 361.8M | `2 x 2048` BF16 | `adamw` | 0.72 GB | 4.34 GB | 3.81 GB (**80.1%**) | **10.33 GB** |
| `smol_proxy_135m` | 134.5M | `2 x 2048` BF16 | `adamw` | 0.27 GB | 1.61 GB | 2.15 GB (**80.0%**) | **4.57 GB** |
| `smol_gpu_smoke` | 2.36M | `4 x 256` BF16 | `adamw` | 0.01 GB | 0.03 GB | 0.03 GB (**77.6%**) | **0.07 GB** |

> **Key Playbook Insight:** Static-slab liveness packing (`76.5%` transient reduction) + masterless BF16 stochastic rounding (`adamw_sr`) drops full unsharded SmolLM3-3B (`seq_len=4096`) to **57.20 GB** — comfortably fitting on a single 80 GB H100 (or leaving >130 GB headroom on a single 192 GB B200 / 288 GB B300) without needing `TP=2`.

---

## Live RTX 5070 Ti (`sm_120a`) Verification & Ablation Benchmarks

Verified live on **NVIDIA GeForce RTX 5070 Ti** (`sm_120a`, `15.53 GiB`, CUDA driver `13.5`, `SLEEK_DSL_BLOCK=torch` zero-PyTorch — full JSON in [`results_rtx5070ti.json`](results_rtx5070ti.json)):

### Pure-PTX 8.8 Helper Kernels — Live GPU Oracle Parity & Latency (`flush_l2_mb=64`)

| Kernel (`ptx_helpers.py`) | Tensor Shape | Live RTX 5070 Ti Parity vs Float64/Int32 Oracle | `CUDAGraph` Median |
|---|---|---|---:|
| `smol_intra_doc_ids` | `8 × 512` | `doc_ids`: **bit-exact**, `pos_ids`: **bit-exact** | **`32.77 µs`** |
| `smol_rope_tables_from_pos` | `4096 × 64` | `cos` max abs `6.74e-6`, `sin` max abs `5.65e-6` | **`6.14 µs`** |
| `smol_z_loss_logit_monitor` | `256 × 2048` | `lse` max abs `6.50e-7`, `max_logit` `0.0`, `z_tok` `0.0` | **`8.19 µs`** |
| `smol_z_loss_bwd_logits` | `256 × 2048` | `d_logits` rel L2 `2.60e-7` | **`10.24 µs`** |

### `smol_gpu_smoke` BF16 Eager vs Single-`CUDAGraph` 0-Bit Parity (`BS=4, T=256`, 12 steps)

| Optimizer | `verify_graph_parity(strict=True)` | Graph Nodes | Loss (`step 1 → 12`) | Median Step | Throughput |
|---|---|---:|---|---:|---:|
| `adamw` (FP32 master) | **PASS (`0`-bit diff across loss + all grads, `max_abs=0.0`)** | `285` | `6.2980 → 4.9539` (`-1.3442`) | `2.356 ms` | `434.7k tok/s` |
| `adamw_sr` (masterless BF16-SR) | **PASS (`0`-bit diff across loss + all grads, `max_abs=0.0`)** | `285` | `6.2980 → 4.9601` (`-1.3379`) | **`2.222 ms`** | **`460.8k tok/s`** |

### Controlled 1-Variable-at-a-Time GPU Ablation Suite (`smol_gpu_smoke`, `BS=4 × T=256`, 15 steps)

| Variant | Params | Eff. Depth | Loss (`step 1 → 15`) | Delta | Median Step | Throughput | Slab Saved |
|---|---:|---:|---|---:|---:|---:|---:|
| `baseline_smollm3` | `2,361,600` | `4` | `6.2980 → 4.4391` | `-1.8590` | `2.321 ms` | `441.1k tok/s` | `77.6%` |
| `full_rope` | `2,361,600` | `4` | `6.2981 → 4.4325` | `-1.8656` | `2.327 ms` | `440.1k tok/s` | `77.9%` |
| `naive_pack` (no `doc_id` mask) | `2,361,600` | `4` | `6.2944 → 4.6929` | `-1.6015` | `2.470 ms` | `414.5k tok/s` | `77.6%` |
| `cosine_lr` | `2,361,600` | `4` | `6.2980 → 4.7933` | `-1.5048` | `2.226 ms` | `459.9k tok/s` | `77.6%` |
| `untied_embeddings` | `2,492,672` | `4` | `6.2896 → 4.1459` | `-2.1437` | `2.315 ms` | `442.3k tok/s` | `77.5%` |
| `z_loss_1e4` | `2,361,600` | `4` | `6.3020 → 4.4364` | `-1.8656` | `2.228 ms` | `459.6k tok/s` | `77.6%` |
| `adamw_sr_masterless` | `2,361,600` | `4` | `6.2980 → 4.4423` | `-1.8557` | **`2.224 ms`** | **`460.5k tok/s`** | `77.6%` |
| `looped_depth2` (`2×` 4-layer core) | `2,361,600` | `8` | `6.2941 → 4.8040` | `-1.4901` | `4.039 ms` | `253.5k tok/s` | **`80.1%`** |

---

## 3. Next Experiment: Looped SmolLM3

SmolLM3's defining architectural unit is a **4-layer `3:1 RoPE:NoPE` macro-block** (`[RoPE, RoPE, RoPE, NoPE]`, repeated 9 times across 36 layers). This maps **1:1** onto the recurrent-depth architecture in [`../looped-transformer/`](../looped-transformer/):

```text
Standard SmolLM3-3B (36 unique layers, 3.075B params):
  [ R R R N ] x 9  (distinct weights per block)

Looped SmolLM3 (Prelude + Weight-Tied 3:1 RoPE:NoPE Core + Coda):
  Prelude:  4 unique layers  [ R R R N ]
  Core:     4 unique layers  [ R R R N ]  x  r recurrent iterations (shared weights!)
  Coda:     4 unique layers  [ R R R N ]
  ---------------------------------------------------------------------------
  At r = 7:  4 + 7*4 + 4 = 36 effective layers with ~1.20B unique params (2.6x smaller)!
  At r = 16: 4 + 16*4 + 4 = 72 effective layers for test-time compute scaling!
```

### Why the Two Experiments Compose Cleanly on Blackwell

1. **Exact Positional Rhythm Preservation:** Repeating a 4-layer `[RoPE, RoPE, RoPE, NoPE]` core guarantees that **every** recurrent depth `r in {1, 2, 4, 8, ...}` preserves SmolLM3's exact 3:1 RoPE:NoPE ratio — local recency bias in the 3 RoPE sub-layers and global long-context retrieval in every 4th NoPE sub-layer.
2. **Training via Static-Slab Truncated BPTT (`train_tbptt.py`):** This repo already exposes `loop_depth`, `loop_core_layers=4`, and `loop_bptt_steps` directly on `SmolPlaybookConfig`. Setting `loop_bptt_steps = k < loop_depth` inserts `ag.stop_gradient(h)` after loop `r - k`, bounding activation VRAM to `O(k)` while forward depth scales as `O(r)` — directly compatible with WSD mid-training depth extension (train at `r=2` in Stage 1, anneal/extend to `r=4..8` during WSD cooldown!).
3. **Inference via Zero-`nvcc` `WHILE` Conditional CUDA Graphs (`while_runner.py`):** At decode time, the 4-layer `[RoPE, RoPE, RoPE, NoPE]` core runs inside a single GPU-driven `sleek.graph.build_while_graph` loop with convergence or Ouro-style early-exit halting (`ptx_helpers.py` in `looped-transformer`), requiring **zero host round-trips** per recurrent step.
4. **Compounded KV Compression:** Combining SmolLM3's 4:1 GQA with `looped-transformer`'s `shared_terminal` KV mode (`1x` KV VRAM across all `r` loops instead of `r x`) yields `4 * r`-fold KV reduction over unshared MHA — and swapping the core's GQA attention for `looped_mla` compounds `r x` recurrent sharing with `14-21x` MLA latent compression!

Try the Looped SmolLM3 preview right now via `config.py` / `ablation_runner.py`:
```python
cfg = smol_tiny_ci().with_overrides(loop_depth=2, loop_core_layers=4, loop_bptt_steps=1)
```

---

## 4. Reproducible Commands

```bash
# 1. Run full zero-PyTorch CPU verification suite (pytest)
SLEEK_DSL_BLOCK=torch /data/agent/sleek/venvs/sleek-dev/bin/python -m pytest -q \
  /data/agent/sleek/src/sleek-experiments/smol-training-playbook/tests/test_smol_playbook_cpu.py

# 2. Run controlled 1-variable-at-a-time playbook ablations on CPU with JSON ledger
SLEEK_DSL_BLOCK=torch /data/agent/sleek/venvs/sleek-dev/bin/python \
  /data/agent/sleek/src/sleek-experiments/smol-training-playbook/ablation_runner.py \
  --preset smol_tiny_ci --steps 15 --ledger-out /tmp/smol_ablation_ledger.json

# 3. $0.00 CPU Blackwell preflight (PTX 8.8 0 B spills + fence_lint + B200 VRAM plans)
SLEEK_DSL_BLOCK=torch /data/agent/sleek/venvs/sleek-dev/bin/python \
  /data/agent/sleek/src/sleek-experiments/smol-training-playbook/run_modal.py --build-only

# 4. $0.00 Modal B200/B300 cost & matrix dry-run (does not spend credits)
SLEEK_DSL_BLOCK=torch /data/agent/sleek/venvs/sleek-dev/bin/python \
  /data/agent/sleek/src/sleek-experiments/smol-training-playbook/run_modal.py \
  --dry-run --gpus B200 B300 --max-usd 0.50

# 5. Single-container Modal B200 run (requires explicit user budget authorization)
python /data/agent/sleek/src/sleek-experiments/smol-training-playbook/run_modal.py \
  --run --gpus B200 --max-usd 0.50
```
