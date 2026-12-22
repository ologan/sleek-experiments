# Native Single-Engine KL=0 GRPO / DAPO / GSPO / CISPO RLVR on Blackwell

**Zero-PyTorch, bit-exact (`KL(pi_rollout || pi_train) == 0.000000`), zero-refit (`0 us`) RLVR harness on NVIDIA Blackwell (`sm_120a` / `sm_100f` / `sm_103f`).**

Directly addresses the rollout-vs-trainer divergence highlighted by Thinking Machines Lab's Dec 14, 2026 **KL0** milestone — natively by construction rather than patching two disjoint frameworks (vLLM/SGLang + PyTorch/FSDP2 + NCCL M2N weight refit + R3/TIS band-aids).

---

## Architecture

```mermaid
flowchart LR
    Slab["Shared Contiguous Policy Slab<br/>(sleek.arena.Arena, 0 B / 0 us refit)"]
    Fwd["Batch-Invariant Pure-PTX 8.8 Forward<br/>(split_k=1 tile_m=16 GEMM + 8-warp RMSNorm + Causal Attn)"]
    LSE["Chunked Online-LSE + Entropy PTX<br/>(ONE [B_c, V] BF16 scratch slice, 0 B spills)"]
    GC["CUDA 13.5 GreenContext Scheduler<br/>(split_sms / locality domains, workqueue_balanced=True)"]
    Loss["GRPO / DAPO / GSPO / CISPO<br/>+ Schulman k3 Ref KL + TIS + In-Place AdamW"]

    Slab --> Fwd
    Fwd --> LSE
    LSE -->|Rollout TITO + exact logp| GC
    GC -->|Exact bitwise KL = 0.000000| Loss
    Loss -->|In-place update on shared slab| Slab
```

### Core Deliverables

| File | Role |
| :--- | :--- |
| `rl_loss_ptx.py` | Self-contained pure-PTX 8.8 `0 B`-spill chunked online-LSE RL loss & in-place backward over a single static `[B_c, V]` BF16 scratch slice (`CUDAGraph`-safe, 0-bit deterministic). Computes selected-token log-probs, shift-invariant single-pass entropy $H_t$, Schulman `k3` ref KL, and **GRPO / DAPO (Clip-Higher) / GSPO / CISPO + TIS**. Automatically delegates to `sleek.autograd.linear_rl_loss` when available. |
| `kl0_engine.py` | Unified single-engine zero-PyTorch RLVR runner sharing **one contiguous `sleek.arena.Arena` weight slab** (`0 us` colocated weight refit) and **exact batch-invariant forward kernels** between rollout and training, plus optional **CUDA 13.5 `GreenContext`** SM partitioning (`split_sms(..., workqueue_balanced=True)` / `partition_by_locality` + `fork_join`). |
| `kl0_audit.py` | `KL0ParityAudit` harness verifying exact bitwise `KL(pi_rollout || pi_train) == 0.000000` across `B = 1, 3, 7, 16`, running controlled BF16/FP8 mismatch-injection ablations, and auditing peak VRAM across `V = 128,256`, `S = 4096..16384`. |
| `oracle.py` | Exact `float64` NumPy reference oracle + closed-form analytic gradients for all four RLVR objectives, shift-invariant online entropy, Schulman `k3` KL, TIS, exact-BF16 batch-invariant CPU emulation, and closed-form VRAM math. |
| `run_modal.py` | Air-gapped single-container `1x` & `2x` `B200` / `B300` Modal runner (`--dry-run`, `--build-only`, `--run --max-usd`) with zero remote `ptxas`, zero PyTorch, `.modal_budget.jsonl` cost ledger, and `2x` multi-GPU KL=0 parity checks. |
| `tests/test_kl0_rlvr_cpu.py` | `$0.00` CPU preflight suite enforcing zero-PyTorch / zero-`sleek._*`, `0 B` spills + `fence_lint` across `sm_120a`/`sm_100f`/`sm_103f`, exact `float64` central finite-difference `gradcheck` on GRPO/DAPO/GSPO/CISPO + `k3` KL + TIS, exact `KL == 0.0` parity, mismatch ablation, VRAM math, and Modal dry-run guards. |

---

## Mathematical Specification

All four objectives share the exact same single-pass online-LSE + shift-invariant entropy kernel (`sleek_chunk_rl_logp_ent_fwd`):

- **Shift-invariant single-pass entropy:** Maintains $(m, S, \tilde{E})$ where $S = \sum_v e^{z_v - m}$ and $\tilde{E} = \sum_v (z_v - m) e^{z_v - m}$, giving $H_t = \log S - \tilde{E}/S$ with zero catastrophic cancellation and exact logit gradient $\frac{\partial H_t}{\partial z_{t,v}} = -p_{t,v}((z_{t,v} - \text{lse}_t) + H_t)$.
- **Schulman `k3` ref KL:** $\text{KL}_{k3}(\ell^{\text{ref}}, \ell) = e^{\Delta} - \Delta - 1$ ($\Delta = \ell^{\text{ref}} - \ell$), exact derivative $\frac{\partial \text{KL}_{k3}}{\partial \ell} = 1 - e^\Delta$.
- **TIS (Truncated Importance Sampling):** Stop-gradient weight $w_t^{\text{TIS}} = \min(\exp(\ell_t^{\text{old}} - \ell_t^{\text{rollout}}), C_{\text{TIS}})$, reducing identically to $1.000000$ under Sleek's native `KL = 0.0`.
- **GRPO / DAPO (Clip-Higher):** Token-level ratio $r_t = \exp(\ell_t - \ell_t^{\text{old}})$ with asymmetric bounds $[1 - \epsilon_{\text{low}}, 1 + \epsilon_{\text{high}}]$ (DAPO default: `0.2` / `0.28`, `token_mean` normalization).
- **GSPO:** Sequence-level geometric-mean ratio $s_q = \exp\!\left(\frac{1}{L_q}\sum_{t \in q} (\ell_t - \ell_t^{\text{old}})\right)$ with exact chain-rule derivative $-W_t w_q^{\text{TIS}} s_q \bar{A}_q$ (valid for both `seq_mean` and `token_mean`).
- **CISPO:** Exact $C^1$-smooth antiderivative $\Phi(\delta; a, b)$ whose gradient $\frac{\partial}{\partial \ell_t}(-w_t^{\text{TIS}} A_t \Phi) = -w_t^{\text{TIS}} \operatorname{clip}(r_t, a, b) A_t$ matches MiniMax-M1's clipped-IS policy gradient identically while passing exact `float64` finite-difference `gradcheck` across all three clipping regimes.

---

## Peak Logit VRAM Savings (`V = 128,256`)

| Batch `B` | Seq `S` | Tokens `M` | Naive BF16 (`logits + d_logits`) | Naive FP32 | Sleek Chunked (`B_c = 64`) | Reduction vs BF16 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 4,096 | 4,096 | 1.96 GiB | 3.91 GiB | 15.78 MiB | **127x** |
| 4 | 16,384 | 65,536 | 31.31 GiB | 62.62 GiB | 17.66 MiB | **1,816x** |
| 8 | 16,384 | 131,072 | 62.62 GiB | 125.25 GiB | 19.66 MiB | **3,262x** |
| 16 | 16,384 | 262,144 | 125.25 GiB (OOM on 80G) | 250.50 GiB | 23.66 MiB | **5,422x** |

---

## Commands

### 1. Free CPU Static Preflight, Gradcheck & Audit (`$0.00`, Zero PyTorch)
```bash
SLEEK_DSL_BLOCK=torch /data/agent/sleek/venvs/sleek-dev/bin/python -m pytest -q \
  /data/agent/sleek/src/sleek-experiments/kl0-rlvr-blackwell/tests/test_kl0_rlvr_cpu.py

ruff check /data/agent/sleek/src/sleek-experiments/kl0-rlvr-blackwell
```

### 2. Free CPU Modal Cost Preview & Air-Gapped `sm_100f` Cubin Bundle (`$0.00`)
```bash
SLEEK_DSL_BLOCK=torch /data/agent/sleek/venvs/sleek-dev/bin/python \
  /data/agent/sleek/src/sleek-experiments/kl0-rlvr-blackwell/run_modal.py \
  --dry-run --gpus B200 B200:2 --max-usd 0.50

SLEEK_DSL_BLOCK=torch /data/agent/sleek/venvs/sleek-dev/bin/python \
  /data/agent/sleek/src/sleek-experiments/kl0-rlvr-blackwell/run_modal.py \
  --build-only --target sm_100f
```

### 3. Single-Container `1x` & `2x` B200 / B300 Modal Execution (Paid, Hard `--max-usd` Cap)
```bash
python /data/agent/sleek/src/sleek-experiments/kl0-rlvr-blackwell/run_modal.py \
  --run --gpus B200 B200:2 --max-usd 0.50
```
