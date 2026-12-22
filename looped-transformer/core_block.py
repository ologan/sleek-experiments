# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Zero-PyTorch Unified Looped / Recurrent-Depth Transformer Block & Model (3 KV Modes).

Implements Huginn-style ``(Prelude, Recurrent Core, Coda)`` and ByteDance Ouro-style
Universal Transformer architectures strictly on public ``sleek.*`` APIs (zero PyTorch,
zero private ``sleek._*`` imports) with **all 3 KV-cache regimes in one unified codebase**:

  1. ``"per_step"``: dedicated physical ``PagedKVCache`` pool per ``(core_layer, step)``
     (``K x`` KV VRAM baseline).
  2. ``"shared_terminal"``: Huginn §6.2 / MELT terminal-overwrite shared KV (``1 x`` KV VRAM;
     every recurrent step overwrites the token's slot in the single physical pool per core layer).
  3. ``"looped_mla"``: **Looped-MLA** combining ``sleek.mla.MLACache`` + ``sleek.mla.mla_paged_decode``
     with terminal-overwrite latent slot sharing — compounding latent compression (``14.2x``–``21.3x``+)
     with recurrent-depth sharing (``K x``) for **``K x 21x``** total KV VRAM collapse!

All GPU linear projections default to ``sleek.splitk.splitk_bf16_gemm(..., split_k=1, mode="deterministic")``,
which uses fixed ``tile_m=16`` for ``B <= 16`` (ensuring 0-bit batch invariance between ``B=1`` and ``B=16``
and 3-way ``RTX 5070 Ti == B200 == B300`` determinism). Every single operation and the full ``K``-step
Prelude -> Core -> Coda pipeline has an exact ``float64`` NumPy reference oracle for offline CPU verification.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from ptx_helpers import (
    compute_paged_slots,
    compute_paged_slots_ref,
    convergence_halt_ref_f64,
    huginn_input_inject,
    huginn_input_inject_ref_f64,
    mla_append_kv,
    ouro_exit_gate_ref_f64,
    residual_add_bf16,
    rms_norm_bf16,
    round_bf16_np,
    swiglu_bf16,
    to_cuda_bf16,
)

__all__ = [
    "KV_MODES",
    "BlockWeightsNP",
    "LoopedBlockWorkspace",
    "LoopedKVState",
    "LoopedModel",
    "LoopedModelConfig",
    "LoopedModelWeightsNP",
    "LoopedTransformerBlock",
    "build_core_arena_layout",
    "build_rope_table_f32",
    "looped_block_forward_ref_f64",
    "looped_model_forward_ref_f64",
    "make_random_model_weights",
    "paged_gqa_decode_ref_f64",
    "paged_mla_decode_ref_f64",
    "rms_norm_ref_f64",
    "rope_neox_ref_f64",
    "swiglu_ref_f64",
]

KV_MODES: tuple[str, ...] = ("per_step", "shared_terminal", "looped_mla")
_VALID_BLOCK_SIZES = (16, 32, 64)
_VALID_GQA_HEAD_DIMS = (64, 128)
_VALID_MLA_LATENT = (128, 256, 512)
_VALID_MLA_ROPE = (32, 64)


# ---------------------------------------------------------------------------
# Configuration & Exact KV-Cache Compression Analytics
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LoopedModelConfig:
    """Unified configuration for Huginn-style, Ouro-style, and Looped-MLA models."""

    hidden_size: int
    num_heads: int
    num_kv_heads: int
    head_dim: int
    intermediate_size: int
    num_prelude_layers: int = 2
    num_core_layers: int = 4
    num_coda_layers: int = 2
    default_steps: int = 8
    kv_mode: str = "shared_terminal"
    kv_lora_rank: int = 128
    qk_rope_head_dim: int = 32
    block_size: int = 16
    rms_norm_eps: float = 1e-6
    rope_theta: float = 10000.0
    residual_scale: float = 1.0
    use_input_injection: bool = True
    inject_alpha: float = 1.0
    inject_beta: float = 1.0
    vocab_size: int = 0
    early_exit_threshold: float = 1.0

    def __post_init__(self) -> None:
        if self.hidden_size <= 0 or (self.hidden_size % 64) != 0:
            raise ValueError(f"hidden_size must be positive and divisible by 64, got {self.hidden_size}")
        if self.num_heads <= 0 or self.num_kv_heads <= 0 or (self.num_heads % self.num_kv_heads) != 0:
            raise ValueError(f"num_heads ({self.num_heads}) must be divisible by num_kv_heads ({self.num_kv_heads})")
        if self.kv_mode not in KV_MODES:
            raise ValueError(f"kv_mode must be in {KV_MODES}, got {self.kv_mode!r}")
        if self.kv_mode in ("per_step", "shared_terminal") and self.head_dim not in _VALID_GQA_HEAD_DIMS:
            raise ValueError(f"GQA head_dim must be in {_VALID_GQA_HEAD_DIMS}, got {self.head_dim}")
        if self.kv_mode == "looped_mla":
            if self.kv_lora_rank not in _VALID_MLA_LATENT:
                raise ValueError(f"kv_lora_rank must be in {_VALID_MLA_LATENT}, got {self.kv_lora_rank}")
            if self.qk_rope_head_dim not in _VALID_MLA_ROPE:
                raise ValueError(f"qk_rope_head_dim must be in {_VALID_MLA_ROPE}, got {self.qk_rope_head_dim}")
        if self.intermediate_size <= 0 or (self.intermediate_size % 64) != 0:
            raise ValueError(f"intermediate_size must be positive and divisible by 64, got {self.intermediate_size}")
        if self.num_prelude_layers < 0 or self.num_core_layers < 1 or self.num_coda_layers < 0:
            raise ValueError(
                f"invalid layer counts: prelude={self.num_prelude_layers}, "
                f"core={self.num_core_layers}, coda={self.num_coda_layers}"
            )
        if self.default_steps < 1:
            raise ValueError(f"default_steps must be >= 1, got {self.default_steps}")
        if self.block_size not in _VALID_BLOCK_SIZES:
            raise ValueError(f"block_size must be in {_VALID_BLOCK_SIZES}, got {self.block_size}")
        if not math.isfinite(self.rms_norm_eps) or self.rms_norm_eps <= 0.0:
            raise ValueError(f"rms_norm_eps must be finite and > 0, got {self.rms_norm_eps}")
        if not math.isfinite(self.residual_scale) or self.residual_scale <= 0.0:
            raise ValueError(f"residual_scale must be finite and > 0, got {self.residual_scale}")

    @property
    def total_physical_layers(self) -> int:
        return self.num_prelude_layers + self.num_core_layers + self.num_coda_layers

    def effective_depth(self, steps: int | None = None) -> int:
        k = self.default_steps if steps is None else int(steps)
        return self.num_prelude_layers + k * self.num_core_layers + self.num_coda_layers

    @property
    def attn_scale(self) -> float:
        if self.kv_mode == "looped_mla":
            return 1.0 / math.sqrt(float(self.kv_lora_rank + self.qk_rope_head_dim))
        return 1.0 / math.sqrt(float(self.head_dim))

    def core_weight_bytes_bf16(self) -> int:
        """Exact BF16 parameter bytes of the Recurrent Core (the L2-resident hot working set)."""
        D = self.hidden_size
        inter = self.intermediate_size
        if self.kv_mode == "looped_mla":
            H, Dl, Dr = self.num_heads, self.kv_lora_rank, self.qk_rope_head_dim
            attn_elems = (H * Dl) * D + (H * Dr) * D + Dl * D + Dr * D + D * (H * Dl)
        else:
            Hq, Hkv, Dh = self.num_heads, self.num_kv_heads, self.head_dim
            attn_elems = (Hq * Dh) * D + 2 * (Hkv * Dh) * D + D * (Hq * Dh)
        mlp_elems = 3 * inter * D
        norm_elems = 2 * D
        per_layer = attn_elems + mlp_elems + norm_elems
        adapt_elems = D if self.use_input_injection else 0
        return (self.num_core_layers * per_layer + adapt_elems) * 2

    def kv_memory_comparison(
        self,
        *,
        batch_size: int,
        seq_len: int,
        num_steps: int | None = None,
        reference_mha_head_dim: int = 192,
    ) -> dict[str, Any]:
        """Compare exact BF16 KV-cache VRAM across per-step, shared-terminal, and Looped-MLA."""
        K = self.default_steps if num_steps is None else int(num_steps)
        tokens = int(batch_size) * int(seq_len)
        L_core = self.num_core_layers

        gqa_elems_per_tok = 2 * self.num_kv_heads * self.head_dim
        mha_ref_elems_per_tok = 2 * self.num_heads * int(reference_mha_head_dim)
        mla_elems_per_tok = self.kv_lora_rank + self.qk_rope_head_dim

        per_step_gqa_bytes = K * L_core * tokens * gqa_elems_per_tok * 2
        per_step_mha_ref_bytes = K * L_core * tokens * mha_ref_elems_per_tok * 2
        shared_terminal_bytes = L_core * tokens * gqa_elems_per_tok * 2
        looped_mla_bytes = L_core * tokens * mla_elems_per_tok * 2

        return {
            "batch_size": int(batch_size),
            "seq_len": int(seq_len),
            "num_steps": K,
            "num_core_layers": L_core,
            "per_step_gqa_bytes": per_step_gqa_bytes,
            "per_step_gqa_mib": round(per_step_gqa_bytes / float(1 << 20), 4),
            "shared_terminal_bytes": shared_terminal_bytes,
            "shared_terminal_mib": round(shared_terminal_bytes / float(1 << 20), 4),
            "looped_mla_bytes": looped_mla_bytes,
            "looped_mla_mib": round(looped_mla_bytes / float(1 << 20), 4),
            "per_step_mha_ref_bytes": per_step_mha_ref_bytes,
            "per_step_mha_ref_mib": round(per_step_mha_ref_bytes / float(1 << 20), 4),
            "shared_vs_per_step_ratio": round(float(per_step_gqa_bytes) / max(1.0, float(shared_terminal_bytes)), 4),
            "looped_mla_vs_per_step_gqa_ratio": round(
                float(per_step_gqa_bytes) / max(1.0, float(looped_mla_bytes)), 4
            ),
            "looped_mla_vs_per_step_mha_ref_ratio": round(
                float(per_step_mha_ref_bytes) / max(1.0, float(looped_mla_bytes)), 4
            ),
            "mla_per_layer_ratio_vs_mha_ref": round(float(mha_ref_elems_per_tok) / float(mla_elems_per_tok), 4),
        }

    @classmethod
    def mini(cls, kv_mode: str = "shared_terminal", *, default_steps: int = 4) -> LoopedModelConfig:
        """Compact preset for fast CPU float64 oracle verification and unit testing."""
        return cls(
            hidden_size=256,
            num_heads=4,
            num_kv_heads=4,
            head_dim=64,
            intermediate_size=512,
            num_prelude_layers=1,
            num_core_layers=2,
            num_coda_layers=1,
            default_steps=default_steps,
            kv_mode=kv_mode,
            kv_lora_rank=128,
            qk_rope_head_dim=32,
            block_size=16,
            residual_scale=0.5,
        )

    @classmethod
    def huginn_242(cls, kv_mode: str = "shared_terminal", *, default_steps: int = 32) -> LoopedModelConfig:
        """Huginn-style ``(2, 4, 2)`` Prelude/Core/Coda preset aligned to native ``head_dim=128``."""
        return cls(
            hidden_size=2048,
            num_heads=16,
            num_kv_heads=16,
            head_dim=128,
            intermediate_size=5632,
            num_prelude_layers=2,
            num_core_layers=4,
            num_coda_layers=2,
            default_steps=default_steps,
            kv_mode=kv_mode,
            kv_lora_rank=512,
            qk_rope_head_dim=64,
            block_size=16,
            residual_scale=0.25,
            use_input_injection=True,
        )

    @classmethod
    def looped_mla_showcase(cls, *, default_steps: int = 32) -> LoopedModelConfig:
        """Flagship Looped-MLA showcase preset (``H=32, D_latent=512, D_rope=64`` -> ``K x 21.33x`` vs D=192 MHA)."""
        return cls(
            hidden_size=2048,
            num_heads=32,
            num_kv_heads=32,
            head_dim=128,
            intermediate_size=5632,
            num_prelude_layers=2,
            num_core_layers=4,
            num_coda_layers=2,
            default_steps=default_steps,
            kv_mode="looped_mla",
            kv_lora_rank=512,
            qk_rope_head_dim=64,
            block_size=16,
            residual_scale=0.25,
            use_input_injection=True,
        )

    @classmethod
    def ouro_1_4b(cls, kv_mode: str = "shared_terminal") -> LoopedModelConfig:
        """Native ``ByteDance/Ouro-1.4B`` geometry (``D=2048, H=16, head_dim=128, I=5632, K=4``)."""
        return cls(
            hidden_size=2048,
            num_heads=16,
            num_kv_heads=16,
            head_dim=128,
            intermediate_size=5632,
            num_prelude_layers=0,
            num_core_layers=24,
            num_coda_layers=0,
            default_steps=4,
            kv_mode=kv_mode,
            kv_lora_rank=512,
            qk_rope_head_dim=64,
            block_size=16,
            rms_norm_eps=1e-6,
            rope_theta=1000000.0,
            use_input_injection=False,
            vocab_size=49152,
            early_exit_threshold=1.0,
        )


# ---------------------------------------------------------------------------
# Pure-NumPy Exact Float64 Reference Oracles
# ---------------------------------------------------------------------------


def build_rope_table_f32(max_seq: int, head_dim: int, *, theta: float = 10000.0) -> np.ndarray:
    """Build exact ``[max_seq, head_dim]`` FP32 packed ``[cos(0..D/2), sin(0..D/2)]`` RoPE table."""
    half = head_dim // 2
    inv_freq = 1.0 / (float(theta) ** (np.arange(0, half, dtype=np.float64) * 2.0 / float(head_dim)))
    angles = np.arange(max_seq, dtype=np.float64)[:, None] * inv_freq[None, :]
    return np.ascontiguousarray(np.concatenate([np.cos(angles), np.sin(angles)], axis=-1).astype(np.float32))


def rms_norm_ref_f64(x: np.ndarray, weight: np.ndarray, *, eps: float = 1e-6) -> np.ndarray:
    """Exact float64 RMSNorm ``x * rsqrt(mean(x^2) + eps) * weight``."""
    x64 = np.asarray(x, dtype=np.float64)
    w64 = np.asarray(weight, dtype=np.float64)
    inv = 1.0 / np.sqrt(np.mean(x64 * x64, axis=-1, keepdims=True) + float(eps))
    return x64 * inv * w64


def swiglu_ref_f64(gate: np.ndarray, up: np.ndarray) -> np.ndarray:
    """Exact float64 SwiGLU ``silu(gate) * up``."""
    g = np.asarray(gate, dtype=np.float64)
    u = np.asarray(up, dtype=np.float64)
    sig = 1.0 / (1.0 + np.exp(np.clip(-g, -88.0, 88.0)))
    return (g * sig) * u


def rope_neox_ref_f64(x: np.ndarray, cos_sin: np.ndarray, positions: np.ndarray) -> np.ndarray:
    """Exact float64 NeoX half-split RoPE matching ``sleek.paged_kv.rope_and_write_paged_kv(..., interleaved=False)``."""
    x64 = np.asarray(x, dtype=np.float64)
    cs = np.asarray(cos_sin, dtype=np.float64)
    pos = np.asarray(positions, dtype=np.int64)
    D = x64.shape[-1]
    half = D // 2
    out = x64.copy()
    valid = (pos >= 0) & (pos < cs.shape[0])
    for b in range(x64.shape[0]):
        if not valid[b]:
            continue
        c = cs[pos[b], :half]
        s = cs[pos[b], half:]
        x0 = x64[b, :, :half]
        x1 = x64[b, :, half:]
        out[b, :, :half] = x0 * c - x1 * s
        out[b, :, half:] = x0 * s + x1 * c
    return out


def paged_gqa_decode_ref_f64(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    k_cache: np.ndarray,
    v_cache: np.ndarray,
    page_table: np.ndarray,
    kv_lens: np.ndarray,
    cos_sin: np.ndarray,
    *,
    scale: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact float64 paged GQA decode: NeoX RoPE -> slot write/overwrite -> online-softmax decode."""
    B, Hq, Dh = q.shape
    Hkv = k.shape[1]
    block_size = k_cache.shape[1]
    group = Hq // Hkv

    positions, slots = compute_paged_slots_ref(page_table, kv_lens, block_size)
    q_rot = rope_neox_ref_f64(q, cos_sin, positions)
    k_rot = rope_neox_ref_f64(k, cos_sin, positions)

    kc = np.asarray(k_cache, dtype=np.float64).copy()
    vc = np.asarray(v_cache, dtype=np.float64).copy()
    v64 = np.asarray(v, dtype=np.float64)
    for b in range(B):
        sl = int(slots[b])
        if sl >= 0:
            pblk = sl // block_size
            off = sl % block_size
            kc[pblk, off] = k_rot[b]
            vc[pblk, off] = v64[b]

    out = np.zeros((B, Hq, Dh), dtype=np.float64)
    pt = np.asarray(page_table, dtype=np.int32)
    lens = np.asarray(kv_lens, dtype=np.int32)
    for b in range(B):
        L = int(lens[b])
        if L <= 0:
            continue
        k_seq = np.empty((L, Hkv, Dh), dtype=np.float64)
        v_seq = np.empty((L, Hkv, Dh), dtype=np.float64)
        for t in range(L):
            pblk = int(pt[b, t // block_size])
            off = t % block_size
            k_seq[t] = kc[pblk, off]
            v_seq[t] = vc[pblk, off]
        for h in range(Hq):
            hk = h // group
            scores = (k_seq[:, hk, :] @ q_rot[b, h, :]) * float(scale)
            m = float(np.max(scores))
            w = np.exp(scores - m)
            w = w / float(np.sum(w))
            out[b, h] = w @ v_seq[:, hk, :]
    return out, kc, vc


def paged_mla_decode_ref_f64(
    q_nope: np.ndarray,
    q_pe: np.ndarray,
    ckv: np.ndarray,
    kpe: np.ndarray,
    ckv_cache: np.ndarray,
    kpe_cache: np.ndarray,
    page_table: np.ndarray,
    kv_lens: np.ndarray,
    *,
    scale: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact float64 absorbed paged MLA decode matching ``sleek.mla.mla_paged_decode``."""
    B, H, Dl = q_nope.shape
    block_size = ckv_cache.shape[1]
    _, slots = compute_paged_slots_ref(page_table, kv_lens, block_size)

    cc = np.asarray(ckv_cache, dtype=np.float64).copy()
    kc = np.asarray(kpe_cache, dtype=np.float64).copy()
    ckv64 = np.asarray(ckv, dtype=np.float64)
    kpe64 = np.asarray(kpe, dtype=np.float64)
    for b in range(B):
        sl = int(slots[b])
        if sl >= 0:
            pblk = sl // block_size
            off = sl % block_size
            cc[pblk, off] = ckv64[b]
            kc[pblk, off] = kpe64[b]

    qn64 = np.asarray(q_nope, dtype=np.float64)
    qp64 = np.asarray(q_pe, dtype=np.float64)
    out = np.zeros((B, H, Dl), dtype=np.float64)
    pt = np.asarray(page_table, dtype=np.int32)
    lens = np.asarray(kv_lens, dtype=np.int32)
    for b in range(B):
        L = int(lens[b])
        if L <= 0:
            continue
        c_seq = np.empty((L, Dl), dtype=np.float64)
        k_seq = np.empty((L, kpe64.shape[-1]), dtype=np.float64)
        for t in range(L):
            pblk = int(pt[b, t // block_size])
            off = t % block_size
            c_seq[t] = cc[pblk, off]
            k_seq[t] = kc[pblk, off]
        for h in range(H):
            scores = (c_seq @ qn64[b, h] + k_seq @ qp64[b, h]) * float(scale)
            m = float(np.max(scores))
            w = np.exp(scores - m)
            w = w / float(np.sum(w))
            out[b, h] = w @ c_seq
    return out, cc, kc


# ---------------------------------------------------------------------------
# Weight Containers & Deterministic Synthetic Generator
# ---------------------------------------------------------------------------


@dataclass
class BlockWeightsNP:
    """Host NumPy weight bundle for one Transformer layer (supports GQA and MLA)."""

    w_norm1: np.ndarray
    w_norm2: np.ndarray
    w_o: np.ndarray
    w_gate: np.ndarray
    w_up: np.ndarray
    w_down: np.ndarray
    # GQA projections (None in MLA mode)
    w_q: np.ndarray | None = None
    w_k: np.ndarray | None = None
    w_v: np.ndarray | None = None
    # MLA projections (None in GQA mode)
    w_q_nope: np.ndarray | None = None
    w_q_pe: np.ndarray | None = None
    w_kv_lat: np.ndarray | None = None
    w_k_pe: np.ndarray | None = None


@dataclass
class LoopedModelWeightsNP:
    """Complete host weight container for Prelude + Recurrent Core + Coda + Gate."""

    config: LoopedModelConfig
    prelude: list[BlockWeightsNP]
    core: list[BlockWeightsNP]
    coda: list[BlockWeightsNP]
    w_adapt: np.ndarray | None = None
    w_exit_gate: np.ndarray | None = None
    b_exit_gate: float = 0.0
    w_final_norm: np.ndarray | None = None
    w_lm_head: np.ndarray | None = None


def _make_block_weights(cfg: LoopedModelConfig, rng: np.random.Generator, *, scale_mult: float = 0.25) -> BlockWeightsNP:
    D, inter = cfg.hidden_size, cfg.intermediate_size
    inv_d = scale_mult / math.sqrt(float(D))
    inv_i = scale_mult / math.sqrt(float(inter))

    w_norm1 = np.ones((D,), dtype=np.float32)
    w_norm2 = np.ones((D,), dtype=np.float32)
    w_gate = rng.normal(0.0, inv_d, size=(inter, D)).astype(np.float32)
    w_up = rng.normal(0.0, inv_d, size=(inter, D)).astype(np.float32)
    w_down = rng.normal(0.0, inv_i, size=(D, inter)).astype(np.float32)

    if cfg.kv_mode == "looped_mla":
        H, Dl, Dr = cfg.num_heads, cfg.kv_lora_rank, cfg.qk_rope_head_dim
        inv_hd = scale_mult / math.sqrt(float(H * Dl))
        return BlockWeightsNP(
            w_norm1=w_norm1,
            w_norm2=w_norm2,
            w_o=rng.normal(0.0, inv_hd, size=(D, H * Dl)).astype(np.float32),
            w_gate=w_gate,
            w_up=w_up,
            w_down=w_down,
            w_q_nope=rng.normal(0.0, inv_d, size=(H * Dl, D)).astype(np.float32),
            w_q_pe=rng.normal(0.0, inv_d, size=(H * Dr, D)).astype(np.float32),
            w_kv_lat=rng.normal(0.0, inv_d, size=(Dl, D)).astype(np.float32),
            w_k_pe=rng.normal(0.0, inv_d, size=(Dr, D)).astype(np.float32),
        )

    Hq, Hkv, Dh = cfg.num_heads, cfg.num_kv_heads, cfg.head_dim
    inv_hq = scale_mult / math.sqrt(float(Hq * Dh))
    return BlockWeightsNP(
        w_norm1=w_norm1,
        w_norm2=w_norm2,
        w_o=rng.normal(0.0, inv_hq, size=(D, Hq * Dh)).astype(np.float32),
        w_gate=w_gate,
        w_up=w_up,
        w_down=w_down,
        w_q=rng.normal(0.0, inv_d, size=(Hq * Dh, D)).astype(np.float32),
        w_k=rng.normal(0.0, inv_d, size=(Hkv * Dh, D)).astype(np.float32),
        w_v=rng.normal(0.0, inv_d, size=(Hkv * Dh, D)).astype(np.float32),
    )


def make_random_model_weights(
    cfg: LoopedModelConfig,
    *,
    seed: int = 2026,
    scale_mult: float = 0.25,
    include_exit_gate: bool = True,
    b_exit_gate: float = -1.0,
) -> LoopedModelWeightsNP:
    """Create deterministic, contraction-safe synthetic weights for CPU/GPU testing."""
    rng = np.random.default_rng(seed)
    D = cfg.hidden_size
    prelude = [_make_block_weights(cfg, rng, scale_mult=scale_mult) for _ in range(cfg.num_prelude_layers)]
    core = [_make_block_weights(cfg, rng, scale_mult=scale_mult) for _ in range(cfg.num_core_layers)]
    coda = [_make_block_weights(cfg, rng, scale_mult=scale_mult) for _ in range(cfg.num_coda_layers)]
    w_adapt = np.ones((D,), dtype=np.float32) if cfg.use_input_injection else None
    w_exit_gate = rng.normal(0.0, 1.0 / math.sqrt(float(D)), size=(D,)).astype(np.float32) if include_exit_gate else None
    w_final_norm = np.ones((D,), dtype=np.float32)
    w_lm_head = (
        rng.normal(0.0, 1.0 / math.sqrt(float(D)), size=(cfg.vocab_size, D)).astype(np.float32)
        if cfg.vocab_size > 0
        else None
    )
    return LoopedModelWeightsNP(
        config=cfg,
        prelude=prelude,
        core=core,
        coda=coda,
        w_adapt=w_adapt,
        w_exit_gate=w_exit_gate,
        b_exit_gate=float(b_exit_gate),
        w_final_norm=w_final_norm,
        w_lm_head=w_lm_head,
    )


# ---------------------------------------------------------------------------
# Full Block & Model Float64 Reference Oracles (All 3 KV Modes)
# ---------------------------------------------------------------------------


def looped_block_forward_ref_f64(
    x: np.ndarray,
    weights: BlockWeightsNP,
    cfg: LoopedModelConfig,
    *,
    kv_pair: tuple[np.ndarray, np.ndarray],
    page_table: np.ndarray,
    kv_lens: np.ndarray,
    cos_sin: np.ndarray | None = None,
    bf16_round: bool = False,
) -> tuple[np.ndarray, tuple[np.ndarray, np.ndarray]]:
    """Exact float64 reference for one Transformer block (GQA or MLA)."""
    rnd = round_bf16_np if bf16_round else (lambda a: np.asarray(a, dtype=np.float64))
    B, D = x.shape
    h = rnd(x)
    h_norm = rnd(rms_norm_ref_f64(h, weights.w_norm1, eps=cfg.rms_norm_eps))

    if cfg.kv_mode == "looped_mla":
        assert weights.w_q_nope is not None and weights.w_q_pe is not None
        assert weights.w_kv_lat is not None and weights.w_k_pe is not None
        H, Dl, Dr = cfg.num_heads, cfg.kv_lora_rank, cfg.qk_rope_head_dim
        q_nope = rnd(h_norm @ weights.w_q_nope.astype(np.float64).T).reshape(B, H, Dl)
        q_pe = rnd(h_norm @ weights.w_q_pe.astype(np.float64).T).reshape(B, H, Dr)
        ckv = rnd(h_norm @ weights.w_kv_lat.astype(np.float64).T)
        kpe = rnd(h_norm @ weights.w_k_pe.astype(np.float64).T)
        attn_out, cc_new, kc_new = paged_mla_decode_ref_f64(
            q_nope,
            q_pe,
            ckv,
            kpe,
            kv_pair[0],
            kv_pair[1],
            page_table,
            kv_lens,
            scale=cfg.attn_scale,
        )
        attn_flat = rnd(attn_out).reshape(B, H * Dl)
        new_kv = (cc_new, kc_new)
    else:
        assert weights.w_q is not None and weights.w_k is not None and weights.w_v is not None
        assert cos_sin is not None
        Hq, Hkv, Dh = cfg.num_heads, cfg.num_kv_heads, cfg.head_dim
        q = rnd(h_norm @ weights.w_q.astype(np.float64).T).reshape(B, Hq, Dh)
        k = rnd(h_norm @ weights.w_k.astype(np.float64).T).reshape(B, Hkv, Dh)
        v = rnd(h_norm @ weights.w_v.astype(np.float64).T).reshape(B, Hkv, Dh)
        attn_out, kc_new, vc_new = paged_gqa_decode_ref_f64(
            q,
            k,
            v,
            kv_pair[0],
            kv_pair[1],
            page_table,
            kv_lens,
            cos_sin,
            scale=cfg.attn_scale,
        )
        attn_flat = rnd(attn_out).reshape(B, Hq * Dh)
        new_kv = (kc_new, vc_new)

    proj = rnd(attn_flat @ weights.w_o.astype(np.float64).T)
    h1 = rnd(h + cfg.residual_scale * proj)

    h1_norm = rnd(rms_norm_ref_f64(h1, weights.w_norm2, eps=cfg.rms_norm_eps))
    gate = rnd(h1_norm @ weights.w_gate.astype(np.float64).T)
    up = rnd(h1_norm @ weights.w_up.astype(np.float64).T)
    act = rnd(swiglu_ref_f64(gate, up))
    down = rnd(act @ weights.w_down.astype(np.float64).T)
    out = rnd(h1 + cfg.residual_scale * down)
    return out, new_kv


def looped_model_forward_ref_f64(
    x: np.ndarray,
    model_weights: LoopedModelWeightsNP,
    *,
    kv_caches: dict[str, list[tuple[np.ndarray, np.ndarray]]],
    page_table: np.ndarray,
    kv_lens: np.ndarray,
    cos_sin: np.ndarray | None = None,
    max_steps: int | None = None,
    halt_mode: str = "fixed",
    tol_sq: float = 1e-6,
    exit_threshold: float | None = None,
    bf16_round: bool = False,
) -> dict[str, Any]:
    """Exact float64 reference for the complete Prelude -> K-step Core -> Coda forward pass.

    Supports all 3 KV modes (``"per_step"``, ``"shared_terminal"``, ``"looped_mla"``) and
    all 3 halting rules (``"fixed"``, ``"convergence"``, ``"ouro_gate"``).
    """
    cfg = model_weights.config
    K = cfg.default_steps if max_steps is None else int(max_steps)
    if halt_mode not in ("fixed", "convergence", "ouro_gate"):
        raise ValueError(f"halt_mode must be 'fixed', 'convergence', or 'ouro_gate', got {halt_mode!r}")

    caches = {
        section: [(a.copy(), b.copy()) for (a, b) in pairs]
        for section, pairs in kv_caches.items()
    }

    # 1. Prelude
    h = np.asarray(x, dtype=np.float64)
    for i, blk_w in enumerate(model_weights.prelude):
        h, caches["prelude"][i] = looped_block_forward_ref_f64(
            h, blk_w, cfg, kv_pair=caches["prelude"][i], page_table=page_table, kv_lens=kv_lens, cos_sin=cos_sin,
            bf16_round=bf16_round,
        )
    x_prelude = h.copy()

    # 2. Recurrent Core (up to K iterations)
    B = h.shape[0]
    cum_prob = np.zeros((B,), dtype=np.float64)
    eff_thr = cfg.early_exit_threshold if exit_threshold is None else float(exit_threshold)
    ratios: list[float] = []
    trajectory: list[np.ndarray] = []
    steps_executed = 0

    for step in range(K):
        h_prev = h.copy()
        if cfg.use_input_injection:
            assert model_weights.w_adapt is not None
            h_in = huginn_input_inject_ref_f64(
                h_prev,
                x_prelude,
                model_weights.w_adapt,
                alpha=cfg.inject_alpha,
                beta=cfg.inject_beta,
                eps=cfg.rms_norm_eps,
            )
            if bf16_round:
                h_in = round_bf16_np(h_in)
        else:
            h_in = h_prev

        h_cur = h_in
        for layer_idx, blk_w in enumerate(model_weights.core):
            pool_idx = step * cfg.num_core_layers + layer_idx if cfg.kv_mode == "per_step" else layer_idx
            h_cur, caches["core"][pool_idx] = looped_block_forward_ref_f64(
                h_cur,
                blk_w,
                cfg,
                kv_pair=caches["core"][pool_idx],
                page_table=page_table,
                kv_lens=kv_lens,
                cos_sin=cos_sin,
                bf16_round=bf16_round,
            )

        h = h_cur
        steps_executed += 1
        trajectory.append(h.copy())

        cont_conv, ratio = convergence_halt_ref_f64(h, h_prev, tol_sq=tol_sq)
        ratios.append(ratio)

        if halt_mode == "convergence" and cont_conv == 0:
            break
        if halt_mode == "ouro_gate":
            assert model_weights.w_exit_gate is not None
            cum_prob, _active, cont_gate = ouro_exit_gate_ref_f64(
                h, model_weights.w_exit_gate, cum_prob, b_gate=model_weights.b_exit_gate, threshold=eff_thr
            )
            if cont_gate == 0:
                break

    # 3. Coda
    for i, blk_w in enumerate(model_weights.coda):
        h, caches["coda"][i] = looped_block_forward_ref_f64(
            h, blk_w, cfg, kv_pair=caches["coda"][i], page_table=page_table, kv_lens=kv_lens, cos_sin=cos_sin,
            bf16_round=bf16_round,
        )

    if model_weights.w_final_norm is not None:
        h = rms_norm_ref_f64(h, model_weights.w_final_norm, eps=cfg.rms_norm_eps)
        if bf16_round:
            h = round_bf16_np(h)

    logits = None
    if model_weights.w_lm_head is not None:
        logits = h @ model_weights.w_lm_head.astype(np.float64).T

    return {
        "out": h,
        "logits": logits,
        "steps_executed": steps_executed,
        "convergence_ratios": ratios,
        "cum_prob": cum_prob,
        "trajectory": trajectory,
        "kv_caches": caches,
    }


# ---------------------------------------------------------------------------
# GPU Zero-PyTorch Runtime (LoopedKVState, LoopedTransformerBlock, LoopedModel)
# ---------------------------------------------------------------------------


@dataclass
class LoopedBlockWorkspace:
    """Pre-allocated static BF16/int32 scratch workspace for zero-allocation CUDAGraph / WHILE capture."""

    batch_size: int
    h_norm: Any
    attn_proj: Any
    h_mid: Any
    gate: Any
    up: Any
    act: Any
    down: Any
    # GQA buffers
    q: Any = None
    k: Any = None
    v: Any = None
    attn_out: Any = None
    positions: Any = None
    slots: Any = None
    # MLA buffers
    q_nope: Any = None
    q_pe: Any = None
    ckv: Any = None
    kpe: Any = None
    mla_out: Any = None

    @classmethod
    def allocate(cls, cfg: LoopedModelConfig, batch_size: int) -> LoopedBlockWorkspace:
        import sleek

        B, D, inter = int(batch_size), cfg.hidden_size, cfg.intermediate_size
        ws = cls(
            batch_size=B,
            h_norm=sleek.empty((B, D), dtype=sleek.bfloat16, device="cuda"),
            attn_proj=sleek.empty((B, D), dtype=sleek.bfloat16, device="cuda"),
            h_mid=sleek.empty((B, D), dtype=sleek.bfloat16, device="cuda"),
            gate=sleek.empty((B, inter), dtype=sleek.bfloat16, device="cuda"),
            up=sleek.empty((B, inter), dtype=sleek.bfloat16, device="cuda"),
            act=sleek.empty((B, inter), dtype=sleek.bfloat16, device="cuda"),
            down=sleek.empty((B, D), dtype=sleek.bfloat16, device="cuda"),
        )
        if cfg.kv_mode == "looped_mla":
            H, Dl, Dr = cfg.num_heads, cfg.kv_lora_rank, cfg.qk_rope_head_dim
            ws.q_nope = sleek.empty((B, H * Dl), dtype=sleek.bfloat16, device="cuda")
            ws.q_pe = sleek.empty((B, H * Dr), dtype=sleek.bfloat16, device="cuda")
            ws.ckv = sleek.empty((B, Dl), dtype=sleek.bfloat16, device="cuda")
            ws.kpe = sleek.empty((B, Dr), dtype=sleek.bfloat16, device="cuda")
            ws.mla_out = sleek.empty((B, H, Dl), dtype=sleek.bfloat16, device="cuda")
        else:
            Hq, Hkv, Dh = cfg.num_heads, cfg.num_kv_heads, cfg.head_dim
            ws.q = sleek.empty((B, Hq * Dh), dtype=sleek.bfloat16, device="cuda")
            ws.k = sleek.empty((B, Hkv * Dh), dtype=sleek.bfloat16, device="cuda")
            ws.v = sleek.empty((B, Hkv * Dh), dtype=sleek.bfloat16, device="cuda")
            ws.attn_out = sleek.empty((B, Hq, Dh), dtype=sleek.bfloat16, device="cuda")
            ws.positions = sleek.empty((B,), dtype=sleek.int32, device="cuda")
            ws.slots = sleek.empty((B,), dtype=sleek.int32, device="cuda")
        return ws


@dataclass
class LoopedKVState:
    """Unified GPU KV pool container supporting per-step, shared-terminal, and Looped-MLA."""

    config: LoopedModelConfig
    prelude_pools: list[Any]
    core_pools: list[Any]
    coda_pools: list[Any]
    max_steps: int
    kv_layer_map: dict[tuple[int, int], int] = field(default_factory=dict)

    @classmethod
    def allocate(
        cls,
        cfg: LoopedModelConfig,
        *,
        num_blocks: int,
        max_steps: int | None = None,
        target: str | None = None,
    ) -> LoopedKVState:
        from sleek.mla import MLACache
        from sleek.paged_kv import PagedKVCache

        K = cfg.default_steps if max_steps is None else int(max_steps)

        def _alloc_pool():
            if cfg.kv_mode == "looped_mla":
                return MLACache.allocate(
                    num_blocks=num_blocks,
                    block_size=cfg.block_size,
                    d_latent=cfg.kv_lora_rank,
                    d_rope=cfg.qk_rope_head_dim,
                    target=target,
                )
            return PagedKVCache.allocate(
                num_blocks=num_blocks,
                block_size=cfg.block_size,
                num_kv_heads=cfg.num_kv_heads,
                head_dim=cfg.head_dim,
                target=target,
            )

        n_core_pools = (K * cfg.num_core_layers) if cfg.kv_mode == "per_step" else cfg.num_core_layers
        kv_map: dict[tuple[int, int], int] = {}
        for s in range(K):
            for li in range(cfg.num_core_layers):
                kv_map[(li, s)] = (s * cfg.num_core_layers + li) if cfg.kv_mode == "per_step" else li

        return cls(
            config=cfg,
            prelude_pools=[_alloc_pool() for _ in range(cfg.num_prelude_layers)],
            core_pools=[_alloc_pool() for _ in range(n_core_pools)],
            coda_pools=[_alloc_pool() for _ in range(cfg.num_coda_layers)],
            max_steps=K,
            kv_layer_map=kv_map,
        )

    def core_pool(self, layer_idx: int, step_idx: int = 0) -> Any:
        if self.config.kv_mode == "per_step":
            return self.core_pools[self.kv_layer_map[(layer_idx, step_idx)]]
        return self.core_pools[layer_idx]

    @property
    def core_kv_bytes(self) -> int:
        return sum(int(p.nbytes) for p in self.core_pools)


class LoopedTransformerBlock:
    """Single zero-PyTorch Blackwell Transformer block (unified GQA Paged-KV & Absorbed MLA)."""

    def __init__(
        self,
        cfg: LoopedModelConfig,
        *,
        w_norm1: Any,
        w_norm2: Any,
        w_o: Any,
        w_gate: Any,
        w_up: Any,
        w_down: Any,
        w_q: Any = None,
        w_k: Any = None,
        w_v: Any = None,
        w_q_nope: Any = None,
        w_q_pe: Any = None,
        w_kv_lat: Any = None,
        w_k_pe: Any = None,
        target: str | None = None,
    ) -> None:
        self.cfg = cfg
        self.w_norm1 = w_norm1
        self.w_norm2 = w_norm2
        self.w_o = w_o
        self.w_gate = w_gate
        self.w_up = w_up
        self.w_down = w_down
        self.w_q = w_q
        self.w_k = w_k
        self.w_v = w_v
        self.w_q_nope = w_q_nope
        self.w_q_pe = w_q_pe
        self.w_kv_lat = w_kv_lat
        self.w_k_pe = w_k_pe
        self.target = target

    @classmethod
    def from_numpy(
        cls,
        cfg: LoopedModelConfig,
        w_np: BlockWeightsNP,
        *,
        target: str | None = None,
    ) -> LoopedTransformerBlock:
        return cls(
            cfg,
            w_norm1=to_cuda_bf16(w_np.w_norm1),
            w_norm2=to_cuda_bf16(w_np.w_norm2),
            w_o=to_cuda_bf16(w_np.w_o),
            w_gate=to_cuda_bf16(w_np.w_gate),
            w_up=to_cuda_bf16(w_np.w_up),
            w_down=to_cuda_bf16(w_np.w_down),
            w_q=None if w_np.w_q is None else to_cuda_bf16(w_np.w_q),
            w_k=None if w_np.w_k is None else to_cuda_bf16(w_np.w_k),
            w_v=None if w_np.w_v is None else to_cuda_bf16(w_np.w_v),
            w_q_nope=None if w_np.w_q_nope is None else to_cuda_bf16(w_np.w_q_nope),
            w_q_pe=None if w_np.w_q_pe is None else to_cuda_bf16(w_np.w_q_pe),
            w_kv_lat=None if w_np.w_kv_lat is None else to_cuda_bf16(w_np.w_kv_lat),
            w_k_pe=None if w_np.w_k_pe is None else to_cuda_bf16(w_np.w_k_pe),
            target=target,
        )

    def forward_decode(
        self,
        x: Any,
        kv_pool: Any,
        page_table: Any,
        kv_lens: Any,
        *,
        cos_sin: Any = None,
        out: Any = None,
        ws: LoopedBlockWorkspace | None = None,
        split_k: int = 1,
        target: str | None = None,
        stream: Any = None,
    ) -> Any:
        """Execute one deterministic decode layer (0 dynamic allocations when ``ws`` and ``out`` are provided)."""
        from sleek.mla import mla_paged_decode
        from sleek.splitk import splitk_bf16_gemm

        cfg = self.cfg
        B, D = int(x.shape[0]), int(x.shape[1])
        eff_t = self.target if target is None else target
        w = LoopedBlockWorkspace.allocate(cfg, B) if ws is None else ws
        if out is None:
            import sleek

            out = sleek.empty((B, D), dtype=sleek.bfloat16, device="cuda")

        # 1. Pre-attention RMSNorm
        rms_norm_bf16(x, self.w_norm1, eps=cfg.rms_norm_eps, out=w.h_norm, target=eff_t, stream=stream)

        # 2. Attention (Absorbed MLA or GQA Paged-KV)
        if cfg.kv_mode == "looped_mla":
            H, Dl, Dr = cfg.num_heads, cfg.kv_lora_rank, cfg.qk_rope_head_dim
            splitk_bf16_gemm(w.h_norm, self.w_q_nope, split_k=split_k, mode="deterministic", out=w.q_nope, target=eff_t, stream=stream)
            splitk_bf16_gemm(w.h_norm, self.w_q_pe, split_k=split_k, mode="deterministic", out=w.q_pe, target=eff_t, stream=stream)
            splitk_bf16_gemm(w.h_norm, self.w_kv_lat, split_k=split_k, mode="deterministic", out=w.ckv, target=eff_t, stream=stream)
            splitk_bf16_gemm(w.h_norm, self.w_k_pe, split_k=split_k, mode="deterministic", out=w.kpe, target=eff_t, stream=stream)
            mla_append_kv(w.ckv, w.kpe, kv_pool, page_table, kv_lens, target=eff_t, stream=stream)
            mla_paged_decode(
                w.q_nope.reshape((B, H, Dl)),
                w.q_pe.reshape((B, H, Dr)),
                kv_pool.ckv_cache,
                kv_pool.kpe_cache,
                page_table=page_table,
                kv_lens=kv_lens,
                scale=cfg.attn_scale,
                out=w.mla_out,
                target=eff_t,
                stream=stream,
            )
            attn_flat = w.mla_out.reshape((B, H * Dl))
        else:
            Hq, Hkv, Dh = cfg.num_heads, cfg.num_kv_heads, cfg.head_dim
            splitk_bf16_gemm(w.h_norm, self.w_q, split_k=split_k, mode="deterministic", out=w.q, target=eff_t, stream=stream)
            splitk_bf16_gemm(w.h_norm, self.w_k, split_k=split_k, mode="deterministic", out=w.k, target=eff_t, stream=stream)
            splitk_bf16_gemm(w.h_norm, self.w_v, split_k=split_k, mode="deterministic", out=w.v, target=eff_t, stream=stream)
            compute_paged_slots(
                page_table,
                kv_lens,
                block_size=cfg.block_size,
                positions_out=w.positions,
                slots_out=w.slots,
                target=eff_t,
                stream=stream,
            )
            kv_pool.rope_and_write(
                w.q.reshape((B, Hq, Dh)),
                w.k.reshape((B, Hkv, Dh)),
                w.v.reshape((B, Hkv, Dh)),
                cos_sin,
                w.positions,
                w.slots,
                interleaved=False,
                stream=stream,
            )
            kv_pool.decode_attention(
                w.q.reshape((B, Hq, Dh)),
                page_table,
                kv_lens,
                scale=cfg.attn_scale,
                out=w.attn_out,
                stream=stream,
            )
            attn_flat = w.attn_out.reshape((B, Hq * Dh))

        splitk_bf16_gemm(attn_flat, self.w_o, split_k=split_k, mode="deterministic", out=w.attn_proj, target=eff_t, stream=stream)
        residual_add_bf16(x, w.attn_proj, scale=cfg.residual_scale, out=w.h_mid, target=eff_t, stream=stream)

        # 3. Pre-MLP RMSNorm + SwiGLU MLP + Residual
        rms_norm_bf16(w.h_mid, self.w_norm2, eps=cfg.rms_norm_eps, out=w.h_norm, target=eff_t, stream=stream)
        splitk_bf16_gemm(w.h_norm, self.w_gate, split_k=split_k, mode="deterministic", out=w.gate, target=eff_t, stream=stream)
        splitk_bf16_gemm(w.h_norm, self.w_up, split_k=split_k, mode="deterministic", out=w.up, target=eff_t, stream=stream)
        swiglu_bf16(w.gate, w.up, out=w.act, target=eff_t, stream=stream)
        splitk_bf16_gemm(w.act, self.w_down, split_k=split_k, mode="deterministic", out=w.down, target=eff_t, stream=stream)
        residual_add_bf16(w.h_mid, w.down, scale=cfg.residual_scale, out=out, target=eff_t, stream=stream)
        return out


def build_core_arena_layout(cfg: LoopedModelConfig) -> Any:
    """Build a contiguous 64-element-aligned ``sleek.arena.Layout`` for all Recurrent Core weights."""
    from sleek.arena import Layout

    D, inter = cfg.hidden_size, cfg.intermediate_size
    entries: list[tuple[str, tuple[int, ...]]] = []
    for li in range(cfg.num_core_layers):
        entries.extend(
            [
                (f"core_{li}_w_norm1", (D,)),
                (f"core_{li}_w_norm2", (D,)),
                (f"core_{li}_w_gate", (inter, D)),
                (f"core_{li}_w_up", (inter, D)),
                (f"core_{li}_w_down", (D, inter)),
            ]
        )
        if cfg.kv_mode == "looped_mla":
            H, Dl, Dr = cfg.num_heads, cfg.kv_lora_rank, cfg.qk_rope_head_dim
            entries.extend(
                [
                    (f"core_{li}_w_q_nope", (H * Dl, D)),
                    (f"core_{li}_w_q_pe", (H * Dr, D)),
                    (f"core_{li}_w_kv_lat", (Dl, D)),
                    (f"core_{li}_w_k_pe", (Dr, D)),
                    (f"core_{li}_w_o", (D, H * Dl)),
                ]
            )
        else:
            Hq, Hkv, Dh = cfg.num_heads, cfg.num_kv_heads, cfg.head_dim
            entries.extend(
                [
                    (f"core_{li}_w_q", (Hq * Dh, D)),
                    (f"core_{li}_w_k", (Hkv * Dh, D)),
                    (f"core_{li}_w_v", (Hkv * Dh, D)),
                    (f"core_{li}_w_o", (D, Hq * Dh)),
                ]
            )
    if cfg.use_input_injection:
        entries.append(("w_adapt", (D,)))
    return Layout([("core", entries)], align=64)


class LoopedModel:
    """Zero-PyTorch Prelude -> Recurrent Core -> Coda model with contiguous Arena core weights for L2 pinning."""

    def __init__(
        self,
        cfg: LoopedModelConfig,
        *,
        prelude: list[LoopedTransformerBlock],
        core: list[LoopedTransformerBlock],
        coda: list[LoopedTransformerBlock],
        w_adapt: Any = None,
        w_exit_gate: Any = None,
        b_exit_gate: float = 0.0,
        w_final_norm: Any = None,
        core_arena: Any = None,
        cos_sin: Any = None,
        target: str | None = None,
    ) -> None:
        self.cfg = cfg
        self.prelude = prelude
        self.core = core
        self.coda = coda
        self.w_adapt = w_adapt
        self.w_exit_gate = w_exit_gate
        self.b_exit_gate = float(b_exit_gate)
        self.w_final_norm = w_final_norm
        self.core_arena = core_arena
        self.cos_sin = cos_sin
        self.target = target

    @classmethod
    def from_numpy(
        cls,
        w_np: LoopedModelWeightsNP,
        *,
        max_seq_len: int = 2048,
        pack_core_arena: bool = True,
        target: str | None = None,
    ) -> LoopedModel:
        import sleek
        from sleek.arena import Arena

        cfg = w_np.config
        prelude = [LoopedTransformerBlock.from_numpy(cfg, bw, target=target) for bw in w_np.prelude]
        coda = [LoopedTransformerBlock.from_numpy(cfg, bw, target=target) for bw in w_np.coda]

        core_arena = None
        if pack_core_arena:
            # Pack ALL Recurrent Core weights into ONE contiguous Arena so a single
            # sleek.cuda.l2_persist_window(ptr, nbytes) call pins the entire looped core in Blackwell L2!
            layout = build_core_arena_layout(cfg)
            core_arena = Arena(layout, {"bf16": sleek.bfloat16}, device="cuda")
            specs: list[tuple[str, np.ndarray]] = []
            for li, bw in enumerate(w_np.core):
                for fld in (
                    "w_norm1", "w_norm2", "w_o", "w_gate", "w_up", "w_down",
                    "w_q", "w_k", "w_v", "w_q_nope", "w_q_pe", "w_kv_lat", "w_k_pe",
                ):
                    arr = getattr(bw, fld)
                    if arr is not None:
                        specs.append((f"core_{li}_{fld}", arr))
            if w_np.w_adapt is not None:
                specs.append(("w_adapt", w_np.w_adapt))
            views: dict[str, Any] = {}
            for nm, arr in specs:
                v = core_arena.view("bf16", nm)
                v.copy_(to_cuda_bf16(arr))
                views[nm] = v
            core = []
            for li in range(cfg.num_core_layers):
                core.append(
                    LoopedTransformerBlock(
                        cfg,
                        w_norm1=views[f"core_{li}_w_norm1"],
                        w_norm2=views[f"core_{li}_w_norm2"],
                        w_o=views[f"core_{li}_w_o"],
                        w_gate=views[f"core_{li}_w_gate"],
                        w_up=views[f"core_{li}_w_up"],
                        w_down=views[f"core_{li}_w_down"],
                        w_q=views.get(f"core_{li}_w_q"),
                        w_k=views.get(f"core_{li}_w_k"),
                        w_v=views.get(f"core_{li}_w_v"),
                        w_q_nope=views.get(f"core_{li}_w_q_nope"),
                        w_q_pe=views.get(f"core_{li}_w_q_pe"),
                        w_kv_lat=views.get(f"core_{li}_w_kv_lat"),
                        w_k_pe=views.get(f"core_{li}_w_k_pe"),
                        target=target,
                    )
                )
            w_adapt = views.get("w_adapt")
        else:
            core = [LoopedTransformerBlock.from_numpy(cfg, bw, target=target) for bw in w_np.core]
            w_adapt = None if w_np.w_adapt is None else to_cuda_bf16(w_np.w_adapt)

        w_exit_gate = (
            None if w_np.w_exit_gate is None else sleek.from_numpy(np.ascontiguousarray(w_np.w_exit_gate, dtype=np.float32)).to("cuda")
        )
        w_final_norm = None if w_np.w_final_norm is None else to_cuda_bf16(w_np.w_final_norm)
        cos_sin = (
            None
            if cfg.kv_mode == "looped_mla"
            else sleek.from_numpy(build_rope_table_f32(max_seq_len, cfg.head_dim, theta=cfg.rope_theta)).to("cuda")
        )
        return cls(
            cfg,
            prelude=prelude,
            core=core,
            coda=coda,
            w_adapt=w_adapt,
            w_exit_gate=w_exit_gate,
            b_exit_gate=w_np.b_exit_gate,
            w_final_norm=w_final_norm,
            core_arena=core_arena,
            cos_sin=cos_sin,
            target=target,
        )

    def core_arena_span(self) -> tuple[int, int]:
        """Return contiguous ``(device_ptr, nbytes)`` of the Recurrent Core arena for L2 pinning."""
        if self.core_arena is None:
            return 0, 0
        st = self.core_arena.storage("bf16")
        return int(st.data_ptr()), int(st.numel()) * int(st.element_size())

    def forward_core_step(
        self,
        h_in: Any,
        x_prelude: Any,
        h_out: Any,
        kv_state: LoopedKVState,
        page_table: Any,
        kv_lens: Any,
        *,
        ws: LoopedBlockWorkspace,
        h_scratch: Any,
        step_idx: int = 0,
        split_k: int = 1,
        target: str | None = None,
        stream: Any = None,
    ) -> Any:
        """Execute ONE full Recurrent Core iteration ``h_out = Core(h_in, x_prelude)`` (0 allocs, CUDAGraph-safe)."""
        eff_t = self.target if target is None else target
        if self.cfg.use_input_injection:
            cur_in = h_scratch
            huginn_input_inject(
                h_in,
                x_prelude,
                self.w_adapt,
                alpha=self.cfg.inject_alpha,
                beta=self.cfg.inject_beta,
                eps=self.cfg.rms_norm_eps,
                out=cur_in,
                target=eff_t,
                stream=stream,
            )
        else:
            cur_in = h_in

        n_core = len(self.core)
        for li, blk in enumerate(self.core):
            is_last = li == (n_core - 1)
            dst = h_out if is_last else (h_out if cur_in is h_scratch else h_scratch)
            blk.forward_decode(
                cur_in,
                kv_state.core_pool(li, step_idx),
                page_table,
                kv_lens,
                cos_sin=self.cos_sin,
                out=dst,
                ws=ws,
                split_k=split_k,
                target=eff_t,
                stream=stream,
            )
            cur_in = dst
        return h_out

    def forward_decode_eager(
        self,
        x: Any,
        kv_state: LoopedKVState,
        page_table: Any,
        kv_lens: Any,
        *,
        num_steps: int | None = None,
        ws: LoopedBlockWorkspace | None = None,
        split_k: int = 1,
        target: str | None = None,
        stream: Any = None,
    ) -> Any:
        """Execute Prelude -> ``num_steps`` Core iterations -> Coda eagerly on GPU (0-bit reference for WHILE)."""
        import sleek

        K = self.cfg.default_steps if num_steps is None else int(num_steps)
        B, D = int(x.shape[0]), int(x.shape[1])
        eff_t = self.target if target is None else target
        w = LoopedBlockWorkspace.allocate(self.cfg, B) if ws is None else ws
        buf_a = sleek.empty((B, D), dtype=sleek.bfloat16, device="cuda")
        buf_b = sleek.empty((B, D), dtype=sleek.bfloat16, device="cuda")
        h_scratch = sleek.empty((B, D), dtype=sleek.bfloat16, device="cuda")

        # 1. Prelude
        cur = x
        for pi, blk in enumerate(self.prelude):
            dst = buf_b if cur is buf_a else buf_a
            blk.forward_decode(
                cur,
                kv_state.prelude_pools[pi],
                page_table,
                kv_lens,
                cos_sin=self.cos_sin,
                out=dst,
                ws=w,
                split_k=split_k,
                target=eff_t,
                stream=stream,
            )
            cur = dst
        x_prelude = sleek.empty((B, D), dtype=sleek.bfloat16, device="cuda")
        x_prelude.copy_(cur)

        # 2. Core (ping-pong buf_a <-> buf_b)
        buf_a.copy_(x_prelude)
        src_buf, dst_buf = buf_a, buf_b
        for step in range(K):
            self.forward_core_step(
                src_buf,
                x_prelude,
                dst_buf,
                kv_state,
                page_table,
                kv_lens,
                ws=w,
                h_scratch=h_scratch,
                step_idx=step,
                split_k=split_k,
                target=eff_t,
                stream=stream,
            )
            src_buf, dst_buf = dst_buf, src_buf

        # 3. Coda
        cur = src_buf
        for ci, blk in enumerate(self.coda):
            dst = dst_buf if cur is src_buf else src_buf
            blk.forward_decode(
                cur,
                kv_state.coda_pools[ci],
                page_table,
                kv_lens,
                cos_sin=self.cos_sin,
                out=dst,
                ws=w,
                split_k=split_k,
                target=eff_t,
                stream=stream,
            )
            cur = dst

        out = sleek.empty((B, D), dtype=sleek.bfloat16, device="cuda")
        if self.w_final_norm is not None:
            rms_norm_bf16(cur, self.w_final_norm, eps=self.cfg.rms_norm_eps, out=out, target=eff_t, stream=stream)
        else:
            out.copy_(cur)
        return out
