# Frozen Round 104 Architectural Contract: `LoopedHNetSmol`

**Status:** FROZEN (Verified executable on CPU in `hnet-smol/tests/test_hnet_smol_cpu.py`)  
**Upstream Tracks Composed:**
- **Track 2 (`sleek-experiments/looped-smol/`)** — `CoreSpec`, `CoreStepState`, `CoreBlockProtocol`, `DenseSmolCore`, `LoopedSmolCore`, `PingPongWhileRunner(..., unroll_k=2)`, `shared_terminal` / `looped_mla` KV collapse, `sleek.cuda.l2_persist_window`
- **Track 3 (`sleek-experiments/hnet-repro/`)** — `RoutingModule`, `ChunkLayer`, `DeChunkLayer`, `HNetModel`, `mamba2_block_forward`, `dynamic_doc_attention`, `StagedIfGraphRunner`
- **Track 4 (`sleek-experiments/hnet-smol/`)** — `HNetSmolConfig`, `SmolCoreHNetAdapter`, `SmolDynamicDocCore`, `HNetSmolModel`

---

## 1. Executive Vision: 2-D Adaptive Byte-Level Compute

Combining **H-Net Dynamic Chunking** (Track 3/4) with **Looped SmolLM3** (Track 2) creates **2-D Adaptive Byte-Level Compute** with zero subword tokenizer and zero PyTorch:

```text
                       Axis 1: Spatial Dynamic Chunking (H-Net DC, N in [3, 9])
                     ┌──────────────────────────────────────────────────────────┐
Raw UTF-8 Bytes      │  Low-entropy prose / boilerplate -> long chunks (6-9 B)  │
   [B, L_byte]  ───► │  High-entropy code / math / UTF-8 -> short chunks (1-3 B)│
                     └────────────────────────┬─────────────────────────────────┘
                                              │  Compacted coarse chunks
                                              ▼  x_next: [B, M_cap, D_main]
                       Axis 2: Recurrent Reasoning Depth (LoopedSmolCore, r >= 1)
                     ┌──────────────────────────────────────────────────────────┐
                     │  4-layer [R, R, R, N] SmolLM3 Core x r iterations        │
                     │    • Huginn Prelude Injection: RMSNorm(α·h + β·h_pre)    │
                     │    • Ouro MoR Early Exit: per-chunk halting prob p_t     │
                     │    • Easy chunks halt at r=1..2; hard chunks loop r=4..7 │
                     └────────────────────────┬─────────────────────────────────┘
                                              │  z_main: [B, M_cap, D_main]
                                              ▼
                       DeChunkLayer (slice -> gated_ema_scan -> segment_broadcast
                                     -> STE(c_t) + residual_proj(x_enc) -> RMSNorm)
                                              │
                                              ▼
                       Byte Mamba-2 Decoder (m4) -> FinalNorm -> LMHead [B, L_byte, 256]
```

Every byte pays only $O(1)$ Mamba-2 SSD work on the outer byte stage; the coarse `3:1 RoPE:NoPE` SmolLM3 Transformer runs ONLY at learned semantic boundaries (`M_cap ≈ L_byte / N`), AND allocates variable recurrent depth `r` per chunk via `LoopedSmolCore` + Ouro MoR early exit!

---

## 2. Frozen `CoreBlockProtocol` Signature & Namespace Contract

Source of truth: [`../looped-smol/protocols.py`](../looped-smol/protocols.py) (re-exported hermetically by [`model.py`](model.py) with zero `sys.modules["config"]` collision).

```python
@runtime_checkable
class CoreBlockProtocol(Protocol):
    @property
    def spec(self) -> CoreSpec: ...

    def param_specs(
        self,
        *,
        dtype: str = "float32",
        prefix: str = "core_",
    ) -> dict[str, tuple[tuple[int, ...], str]]: ...

    def param_wd_scales(self, *, prefix: str = "core_") -> dict[str, float]: ...

    def init_params(self, *, seed: int = 0, prefix: str = "core_") -> dict[str, np.ndarray]: ...

    def forward_train(
        self,
        h: ag.Var,  # [B, M_cap, D_main] -> returns [B, M_cap, D_main]
        params: dict[str, ag.Var],
        *,
        rope_cos: ag.Var | None = None,
        rope_sin: ag.Var | None = None,
        block_mask: Any | None = None,
        prefix: str = "core_",
    ) -> ag.Var: ...
```

### Parameter Namespace Isolation

All keys across the full hierarchical + looped graph are strictly disjoint:

| Component | Key Prefix | LR Multiplier (1-stage / 2-stage) | Weight Decay (`param_wd_scales`) |
|---|---|---|---|
| Byte Embedding / LM Head / Final Norm | `byte_embed`, `lm_head`, `final_norm` | `2.0` / `3.0` | `0.0` (Playbook invariant) |
| Stage 0 Mamba-2 Enc/Dec + Router + DeChunk | `s0_enc{i}_*`, `s0_router_*`, `s0_dechunk_*`, `s0_dec{i}_*` | `2.0` / `3.0` | `1.0` projections; `0.0` norms, `conv_b`, `A_log`, `D`, `dt_bias` |
| Stage 1 Mamba-2 Enc/Dec + Router + DeChunk | `s1_enc{i}_*`, `s1_router_*`, `s1_dechunk_*`, `s1_dec{i}_*` | — / `1.7` | `1.0` projections; `0.0` norms, `conv_b`, `A_log`, `D`, `dt_bias` |
| Pluggable Smol Core (`DenseSmolCore` / `LoopedSmolCore`) | `core_l{i}_*`, `core_adapt_norm`, `core_exit_gate_{w,b}` | `1.0` / `0.9` | `1.0` QKV/O/MLP/`exit_gate_w`; `0.0` norms & `exit_gate_b` |
| Adapter Final Norm (optional) | `core_final_norm` | `1.0` / `0.9` | `0.0` |

Native Track 1 `ag.AdamW(..., param_lr_scales=model.param_lr_scales(), param_wd_scales=model.param_wd_scales())` consumes this flat dictionary directly with **zero custom optimizer wrapper**.

---

## 3. Exact Tensor Shapes, Dynamic Routing Metadata & CSR `BlockMask`

Every tensor crossing the boundary between H-Net's innermost `ChunkLayer` and the `CoreBlockProtocol` Main Network follows this frozen static-slab contract:

| Tensor | Shape | Dtype | Semantics & Tail Invariant |
|---|---|---|---|
| `x_next` (Core input) | `[B, M_cap, D_main]` | `bfloat16` / `float32` | Compacted coarse chunk hidden states from `ag.gather_rows` + `ag.pad_channels`. Slots `j >= chunk_counts[b]` are zero-padded. |
| `z_main` (Core output) | `[B, M_cap, D_main]` | `bfloat16` / `float32` | Refined coarse chunk hidden states returned to `DeChunkLayer` (`ag.slice_channels` -> `ag.gated_ema_scan` -> `ag.segment_broadcast`). |
| `chunk_doc_id` | `[B, M_cap]` | `int32` | Document ID per compacted chunk slot; strictly **`-1`** on every inactive tail slot `j >= chunk_counts[b]`. Detached via `ag.stop_gradient`. |
| `chunk_counts` | `[B]` | `int32` | Number of active chunks `M_b <= M_cap` per batch row (device-resident, zero host sync!). |
| `chunk_pos_ids` (R104 ext) | `[B, M_cap]` | `int32` | Per-document 0-indexed chunk positions resetting to `0` at every `chunk_doc_id[b, j] != chunk_doc_id[b, j-1]`, `0` on `-1` tails. Used for dynamic intra-document RoPE reset when packing multi-doc byte streams. |
| `rope_cos`, `rope_sin` | `[M_cap, head_dim // 2]` or `[B * M_cap, head_dim // 2]` | `float32` | Interleaved-pair RoPE tables applied ONLY on layers where `core.spec.layer_uses_rope(i) == True` (exact `3:1 RoPE:NoPE`: layers `0, 1, 2` use RoPE, layer `3` is NoPE!). |
| GPU CSR `BlockMask` | `allocate_document_block_mask_gpu(B, M_cap, ...)` | `int32` CSR | Rebuilt in-graph on GPU with zero host sync via `sleek.dsl.block_mask.build_document_block_mask_gpu(chunk_doc_id, workspace=..., causal=True)`. Unconditionally skips all `-1` padded tail tiles AND blocks cross-document attention! |

### Tail-Slot Causality & Zero-Gradient Invariant

Even when invoking unmodified Round 103 `LoopedSmolCore.forward_train(..., block_mask=None)` (`causal=True`) on single-document sequences:
1. Active chunk `i < M_b` attends strictly to `k <= i < M_b` (never reads `-1` tail slots `j >= M_b`).
2. `DeChunkLayer`'s `ag.gated_ema_scan(..., count=chunk_counts)` and `ag.segment_broadcast(..., chunk_counts=chunk_counts)` write zero backward gradients (`dz_main[b, j, :] == 0`) for all tail slots `j >= M_b`.
3. By induction across all transformer layers and all recurrent iterations `step_idx = 0..r-1`, zero tail gradients propagate into active slots or parameters!

For **packed multi-document byte streams** (`chunk_doc_id` containing multiple doc IDs per row), Round 104 adds an optional keyword argument `doc_id: ag.Var | None = None` to `LoopedSmolCore.forward_train` (mirroring `SmolDynamicDocCore` in [`model.py`](model.py)), routing attention through `dc.dynamic_doc_attention(q4, k4, v4, doc_id, causal=True)` (GPU `build_document_block_mask_gpu` + `CompiledAttention`).

---

## 4. Verified Out-of-the-Box Round 104 Drop-In Usage

Already verified on CPU in [`tests/test_hnet_smol_cpu.py`](tests/test_hnet_smol_cpu.py) (`test_round104_looped_hnet_smol_interop`):

```python
from config import hnet1_smol_tiny_ci
from model import CoreBlockProtocol, HNetSmolModel, build_looped_smol_core

# 1. Start from any 1-stage or 2-stage H-Net Smol configuration
cfg = hnet1_smol_tiny_ci(seq_len=24, max_chunks=12)

# 2. Instantiate Track 2's real LoopedSmolCore (4-layer [R,R,R,N], r=2, Huginn injection)
looped_core = build_looped_smol_core(
    cfg,
    loop_depth=2,
    use_input_injection=True,
    use_ouro_exit_gate=False,  # True enables Ouro MoR differentiable per-chunk exit!
)
assert isinstance(looped_core, CoreBlockProtocol)

# 3. Drop straight into HNetSmolModel — zero edits to H-Net or LoopedSmolCore!
model = HNetSmolModel(cfg, core=looped_core)
step = model.build_step(batch_size=1, dtype="float32")
step.slab_plan.verify_no_overlap()

params = model.init_params(seed=0)
opt = model.make_optimizer(params)  # Native ag.AdamW with stage LR & Playbook WD scales!
```

---

## 5. Flat CUDA 13.5 `IF` + `WHILE` Decode & Blackwell L2 Residency

CUDA 13.5 device-side graph conditionals enforce strict flatness rules (avoiding arbitrary nested conditional chains where unsupported) and reward keeping recurrent working sets L2-resident:

### Flat Composition Strategy for `LoopedHNetSmol` Decode

1. **1-Stage `LoopedHNetSmol` (`m4 - [LoopedSmol(4L x r)] - m4`)**:
   - **Stage 0 (Always):** Byte Embed + `m4` Mamba-2 `step` + `Router0` -> device flag `b1 in {0, 1}`.
   - **Stage 1 (`IF b1`, `StagedIfGraphRunner`):**
     - `Pad D0 -> D_main` -> `h_pre`
     - **Recurrent Core Loop (`PingPongWhileRunner(..., unroll_k=2)`):** Executes `4L [R, R, R, N]` `LoopedSmolCore` for `1..r` iterations with Ouro early-exit convergence check (`smol_ouro_exit_gate_bf16`) -> writes `shared_terminal` / `looped_mla` paged KV cache ONLY on the terminal iteration!
     - `Slice D_main -> D0` + `gated_ema_step` (`EMA0`).
   - **Stage 2 (Always):** `DeChunk0` + `m4` Mamba-2 `step` + `FinalNorm` + `LMHead` -> next UTF-8 byte!
   - *Flat Alternative (Depth-1 Pure Sibling Conditionals):* Emit `b1` into a single fused `WHILE` guard condition `cond = b1 && (iter < r) && !halted` (so `iter == 0` skips immediately when `b1 == 0` -> **conditional depth = 1**, zero nested `IF`-containing-`WHILE`!).

2. **2-Stage `LoopedHNetSmol` (`m4 - [m1 - LoopedSmol(4L x r) - m1] - m4`)**:
   - **Stage 0 (Always):** `Enc0 (m4)` + `Router0` -> `b1`
   - **Stage 1 (`IF b1`):** `Enc1 (m1)` + `Router1` -> `b2_eff = b1 & b2`
   - **Stage 2 (`WHILE b2_eff && !halted && iter < r`):** `PingPongWhileRunner(unroll_k=2)` over the L2-pinned 4L BF16 Smol core + terminal KV write + `EMA1`!
   - **Stage 3 (`IF b1`):** `DeChunk1` + `Dec1 (m1)` + `EMA0`
   - **Stage 4 (Always):** `DeChunk0` + `Dec0 (m4)` + `LMHead`
   - **Maximum conditional nesting depth = 1** across the entire 2-stage recurrent byte decoder!

3. **Blackwell L2 Cache Pinning (`sleek.cuda.l2_persist_window`)**:
   - Because `LoopedSmolCore` reuses a compact 4-layer BF16 weight arena (`27.0 MiB` at `proxy_135m` — `42%` of RTX 5070 Ti 64 MiB L2, `21%` of B200 126 MiB L2, `14%` of B300 192 MiB L2!), pinning the recurrent core arena in L2 turns all `r` chunk iterations into near-L2-bandwidth execution while outer Mamba-2 byte stages remain strictly $O(1)$ per byte!

---

## 6. Compounded KV-Cache Collapse Math

`LoopedHNetSmol` multiplies **three orthogonal KV-cache compression factors**:

$$\text{Total KV Collapse} = \underbrace{N_{\text{byte}}}_{\text{H-Net DC } (6\times\text{--}9\times)} \times \underbrace{r}_{\text{Looped Shared-Terminal } (6\times\text{--}7\times)} \times \underbrace{G_{\text{attn}}}_{\text{4:1 GQA } (4\times)\text{ or Looped-MLA } (7.11\times)}$$

| Architecture (`SmolLM3-3B` 36L Equiv, `BS=16`, `16,384` UTF-8 Bytes) | Active Main Seq | Stored KV Layers | Core KV Cache (BF16) | Collapse vs Byte MHA | Collapse vs BPE-SmolLM3 (4:1 GQA) |
|---|---:|---:|---:|---:|---:|
| Dense Byte MHA (`36L`, `16 KV heads`) | `16,384` | 36 | `147,456 MiB` (`144 GiB`) | `1.0x` | `0.25x` |
| `BPE-SmolLM3-3B` (`36L`, 4:1 GQA, `4,096` tok) | `4,096` | 36 | `9,216 MiB` (`9.0 GiB`) | `16.0x` | `1.0x` |
| `HNet2-SmolLM3-3B` (`36L`, 4:1 GQA, `N=9`) | `1,820` | 36 | `4,096 MiB` (`4.0 GiB`) | `36.0x` | `2.25x` |
| `Looped-BPE-Smol-3B` (`4+7x4+4L`, `shared_terminal`) | `4,096` | 12 (4 pre + 4 core + 4 coda) | `3,072 MiB` (`3.0 GiB`) | `48.0x` | `3.0x` |
| **`Looped-HNet2-Smol-3B` (`4L x r=9`, GQA, `N=9`)** | **`1,820`** | **4 (core only, `shared_terminal`)** | **`455 MiB`** | **`324.0x`** | **`20.3x`** |
| **`Looped-HNet2-Smol-3B` (`4L x r=9`, MLA, `N=9`)** | **`1,820`** | **4 (core only, `looped_mla`)** | **`256 MiB`** | **`576.0x`** | **`36.0x`** |

*(Outer `m4` / `m1` Mamba-2 byte stages require only constant $O(1)$ conv + SSM state — independent of context length!)*

---

## 7. Frozen Round 104 4-Baseline Ablation Matrix

All 4 baselines in Round 104 are evaluated under strict Playbook control (identical UTF-8 corpus, exact Cartesia apples-to-apples BPB, matched unique parameter budget, native `ag.AdamW`, WSD `1-sqrt` schedule):

| # | Baseline | Tokenizer / Input | Main Network (`CoreBlockProtocol`) | Effective Depth | Adaptive Compute Axes |
|---|---|---|---|---|---|
| 1 | **`BPE-Smol`** | BPE subwords | `DenseSmolCore` (`3:1 RoPE:NoPE`, 4:1 GQA) | $L$ | 0-D (uniform per token) |
| 2 | **`Looped-BPE-Smol`** | BPE subwords | `LoopedSmolCore` (`4L [R,R,R,N] x r`, Huginn + Ouro) | $L_{\text{eff}} = r \cdot 4$ | 1-D (depth only) |
| 3 | **`HNet-Smol`** | Raw UTF-8 bytes | `m4 - [m1] - DenseSmolCore - [m1] - m4` (`N=6` or `N=9`) | $L$ | 1-D (spatial chunking only) |
| 4 | **`Looped-HNet-Smol`** | Raw UTF-8 bytes | `m4 - [m1] - LoopedSmolCore(r, MoR) - [m1] - m4` | $L_{\text{eff}} = r \cdot 4$ | **2-D (spatial × recurrent depth!)** |
