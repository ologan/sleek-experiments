# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Zero-PyTorch Flat Depth-1 ``IF`` + Gated ``WHILE`` 2-D Adaptive Byte Decoder.

Implements 1-stage (``m4 - [LoopedSmol 4L x r] - m4``) and 2-stage
(``m4 - [m1 - LoopedSmol(4L x r) - m1] - m4``) Looped H-Net Smol decoding strictly on
public Sleek APIs (zero PyTorch, zero private ``sleek._*`` imports):

  1. **Flat Depth-1 CUDA 13.5 Staged Conditional Graph (``plan_decode_2d_graph``, ``Decoder2DGpu``)**:
     - **1-stage (4 flat stages, ``max_conditional_depth = 1``)**:
       ``[0] child: Embed + Enc0(m4) + Router0 + CorePrep``
       ``-> [1] gated WHILE (flag=b0): LoopedSmolCore 4L [R,R,R,N] + HaltCheck``
       ``-> [2] IF (flag=b0): Terminal KV Commit + main_pos++ + MainNorm + Slice + EMA0``
       ``-> [3] child: DeChunk0 + Dec0(m4) + FinalNorm + LMHead + TraceLog``
     - **2-stage (6 flat stages, ``max_conditional_depth = 1``)**:
       ``[0] child: Embed + Enc0(m4) + Router0``
       ``-> [1] IF (flag=b0): Pad + Enc1(m1) + Router1 + CorePrep``
       ``-> [2] gated WHILE (flag=b0, flag_b=b1): LoopedSmolCore 4L [R,R,R,N] + HaltCheck``
       ``-> [3] IF (flag=b0, flag_b=b1): Terminal KV Commit + main_pos++ + MainNorm + Slice + EMA1``
       ``-> [4] IF (flag=b0): DeChunk1 + Dec1(m1) + Slice + EMA0``
       ``-> [5] child: DeChunk0 + Dec0(m4) + FinalNorm + LMHead + TraceLog``
     Zero nested conditionals, zero ``MEMCPY`` nodes, zero per-byte host syncs, exact terminal-only
     KV commit (``shared_terminal`` 4:1 GQA or ``looped_mla`` compressed latent) after adaptive-depth
     halting, and Blackwell L2 persistence pinning of the contiguous 4-layer BF16 core weight ``Arena``.
  2. **Pure-PTX Zero-Spill Deterministic Kernels** (``0 B`` stack/spills, ``0`` fence-lint errors
     across ``sm_120a``, ``sm_100f``, ``sm_103f``, and ``sm_107f``; zero float ``atomicAdd`` for
     3-way ``RTX 5070 Ti == B200 == B300`` 0-bit SHA-256 parity).
  3. **Exact ``float64`` Reference Oracle, Causality Proof & ``r_max=1`` Non-Looped Equivalence**.
  4. **Exact 2-D KV-Cache Collapse Analytics & Blackwell L2 Residency Planner**.
"""

from __future__ import annotations

import contextlib
import hashlib
import math
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np
from sleek.algorithms import gated_ema_step, gated_ema_step_reference_f64
from sleek.arena import Arena, Layout
from sleek.cuda import l2_persist_window
from sleek.graph import (
    StagedConditionalGraphRunner,
    StagedConditionalPlan,
    StageSpec,
    build_staged_conditional_graph,
    plan_staged_conditional_graph,
)
from sleek.ptx import (
    NativeKernel,
    compile_ptx_to_cubin,
    dtype_name,
    emit_cta_reduce_sum_256,
    emit_ld_elem,
    emit_st_elem,
    emit_warp_reduce_sum,
    f32_hex,
    get_native_kernel,
    resolve_stream,
    resolve_target,
)
from sleek.quant import bf16_u16_to_f32, f32_to_bf16_u16
from sleek.ssm import (
    causal_conv1d_step,
    causal_conv1d_step_reference_f64,
    mamba2_ssd_reference_f64,
    mamba2_ssd_step,
)

__all__ = [
    "BLACKWELL_L2_CAPACITY_MIB",
    "DEPTH_MODE_TO_HALT_MODE",
    "HALT_MODES",
    "KV_MODES",
    "PTX_TARGETS",
    "Decode2DConfig",
    "Decode2DGpu",
    "Decode2DState",
    "LoopedCoreConfig",
    "Mamba2StageConfig",
    "Mamba2State",
    "StageDecodeState",
    "build_decode2d_core_arena_layout",
    "build_rope_cos_sin_f32",
    "build_training_core_arena_layout",
    "compile_all_decode_2d_ptx",
    "compile_all_decode_2d_v3_ptx",
    "decode2d_1stage_gpu",
    "decode2d_2stage_gpu",
    "decode2d_proxy_135m",
    "decode2d_smol3_3b_plan",
    "decode_2d_sequence_ref_f64",
    "decode_2d_step_ref_f64",
    "init_decode_2d_params_np",
    "kv_collapse_table_2d",
    "pack_training_core_weights_arena",
    "pin_core_arena_l2",
    "pin_training_core_l2",
    "plan_decode2d_l2_residency",
    "plan_decode2d_l2_residency_table",
    "plan_decode_2d_graph",
    "plan_training_core_l2_residency",
    "run_decode_2d_benchmark",
    "verify_decode_2d_causality_f64",
    "verify_r1_matches_nonlooped_hnet_f64",
]

PTX_TARGETS: tuple[str, ...] = ("sm_120a", "sm_100f", "sm_103f", "sm_107f")
BLACKWELL_L2_CAPACITY_MIB: dict[str, int] = {
    "rtx5070ti": 64,
    "b200": 126,
    "b300": 192,
}
KV_MODES: tuple[str, ...] = ("shared_terminal", "looped_mla")
HALT_MODES: tuple[str, ...] = (
    "none",
    "convergence",
    "ouro",
    "ouro_deep_sup",
    "causal_pchunk_depth",
    "random_depth",
)
DEPTH_MODE_TO_HALT_MODE: dict[str, str] = {
    "fixed": "none",
    "fixed_prior": "none",
    "ouro": "ouro",
    "ouro_deep_sup": "ouro_deep_sup",
    "causal_pchunk_depth": "causal_pchunk_depth",
    "random_depth": "random_depth",
}
_HALT_MODE_TO_ID: dict[str, int] = {
    "none": 0,
    "convergence": 1,
    "ouro": 2,
    "ouro_deep_sup": 3,
    "causal_pchunk_depth": 4,
    "random_depth": 5,
}
_LN2_HEX = f32_hex(math.log(2.0))

_LOG2E_HEX = f32_hex(1.0 / math.log(2.0))
_CLAMP_EXP_LO_HEX = f32_hex(-88.0)
_CLAMP_EXP_HI_HEX = f32_hex(88.0)


def _ptx_version(target: str) -> str:
    tgt = str(target).strip()
    if not tgt:
        raise ValueError("target must be a non-empty SM architecture string")
    return "9.5" if tgt.startswith(("sm_107", "sm_110")) else "8.8"


def _round_bf16_np(arr: np.ndarray) -> np.ndarray:
    u16 = f32_to_bf16_u16(np.ascontiguousarray(arr, dtype=np.float32))
    return bf16_u16_to_f32(u16).astype(np.float64)


def _to_cuda_bf16(arr: np.ndarray, *, device: str = "cuda") -> Any:
    import sleek

    u16 = f32_to_bf16_u16(np.ascontiguousarray(arr, dtype=np.float32))
    return sleek.from_numpy(u16).to(device).view(sleek.bfloat16).reshape(tuple(int(d) for d in arr.shape))


def _sha256_f32(arr: np.ndarray) -> str:
    a = np.ascontiguousarray(arr, dtype=np.float32)
    return hashlib.sha256(a.tobytes()).hexdigest()


def _sha256_i32_tuple(*arrs: np.ndarray) -> str:
    h = hashlib.sha256()
    for a in arrs:
        h.update(np.ascontiguousarray(a, dtype=np.int32).tobytes())
    return h.hexdigest()


def _cached_ptx(target: str, key: tuple[Any, ...], entry: str, ptx_fn: Callable[[], str]) -> NativeKernel:
    def _compile() -> bytes:
        cubin, _stats = compile_ptx_to_cubin(ptx_fn(), target=target, allow_spill=False, lint=True)
        return cubin

    return get_native_kernel("looped_hnet_decode_2d", (*key, target), entry, _compile)


# ---------------------------------------------------------------------------
# 1. Self-Contained Configuration & Presets
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Mamba2StageConfig:
    """Configuration for one H-Net Mamba-2 encoder/decoder + cosine boundary router stage."""

    stage_idx: int
    d_model: int
    d_next: int
    num_encoder_layers: int
    num_decoder_layers: int
    expand: int = 2
    headdim: int = 32
    d_state: int = 16
    ngroups: int = 1
    d_conv: int = 4
    rms_norm_eps: float = 1e-5
    dt_min: float = 0.001
    dt_max: float = 0.1
    dt_init_floor: float = 1e-4
    a_init_range: tuple[float, float] = (1.0, 16.0)
    init_std: float = 0.02
    max_chunks: int = 256
    target_ratio: float = 6.0
    split_dt_proj: bool = False

    def __post_init__(self) -> None:
        if self.d_model <= 0 or self.d_next <= 0:
            raise ValueError(f"Mamba2StageConfig: d_model/d_next must be > 0, got {self.d_model}/{self.d_next}")
        if self.num_encoder_layers <= 0 or self.num_decoder_layers <= 0:
            raise ValueError("Mamba2StageConfig: encoder and decoder layer counts must be >= 1")
        if self.d_inner % self.headdim != 0:
            raise ValueError(f"d_inner={self.d_inner} must be divisible by headdim={self.headdim}")
        if self.nheads % self.ngroups != 0:
            raise ValueError(f"nheads={self.nheads} must be divisible by ngroups={self.ngroups}")
        if self.d_conv not in (2, 3, 4):
            raise ValueError(f"d_conv must be in (2, 3, 4), got {self.d_conv}")
        if self.max_chunks <= 0:
            raise ValueError(f"max_chunks must be > 0, got {self.max_chunks}")
        if self.target_ratio <= 1.0:
            raise ValueError(f"target_ratio must be > 1.0, got {self.target_ratio}")

    @property
    def d_inner(self) -> int:
        return int(self.d_model) * int(self.expand)

    @property
    def nheads(self) -> int:
        return self.d_inner // int(self.headdim)

    @property
    def d_conv_ch(self) -> int:
        return self.d_inner + 2 * int(self.ngroups) * int(self.d_state)

    @property
    def d_in_proj_zxbc(self) -> int:
        return self.d_inner + self.d_conv_ch

    @property
    def d_in_proj(self) -> int:
        return self.d_inner + self.d_conv_ch + self.nheads


@dataclass(frozen=True)
class LoopedCoreConfig:
    """Configuration for the 4-layer ``[R, R, R, N]`` weight-tied SmolLM3 recurrent core."""

    d_model: int = 256
    num_layers: int = 4
    num_heads: int = 8
    num_kv_heads: int = 2
    head_dim: int = 32
    intermediate_size: int = 512
    no_rope_layer_interval: int = 4
    rope_theta: float = 50_000.0
    rms_norm_eps: float = 1e-6
    r_max: int = 4
    use_input_injection: bool = True
    inject_alpha: float = 1.0
    inject_beta: float = 1.0
    residual_scale: float = 1.0
    kv_mode: str = "shared_terminal"
    kv_lora_rank: int = 64
    qk_rope_head_dim: int = 32
    halt_mode: str = "none"
    convergence_tol: float = 0.25
    convergence_eps: float = 1e-8
    ouro_threshold: float = 0.85
    ouro_gate_bias_init: float = -0.2
    ouro_gate_use_causal_router_feats: bool = True
    ouro_gate_wp_init: float = 0.0
    ouro_gate_wl_init: float = 0.0
    causal_depth_p_weight: float = 0.65
    causal_depth_len_weight: float = 0.35
    random_depth_active: int | None = None
    init_scale: float = 0.25

    def __post_init__(self) -> None:
        if self.d_model <= 0 or self.num_layers <= 0:
            raise ValueError("LoopedCoreConfig: d_model and num_layers must be > 0")
        if self.num_heads <= 0 or self.num_kv_heads <= 0 or (self.num_heads % self.num_kv_heads) != 0:
            raise ValueError("LoopedCoreConfig: num_heads must be a positive multiple of num_kv_heads")
        if self.head_dim <= 0 or (self.head_dim % 2) != 0 or self.head_dim > 128:
            raise ValueError(f"LoopedCoreConfig: head_dim must be even in [2, 128], got {self.head_dim}")
        if self.num_heads * self.head_dim != self.d_model:
            raise ValueError(
                f"LoopedCoreConfig: num_heads * head_dim ({self.num_heads * self.head_dim}) != d_model ({self.d_model})"
            )
        if self.intermediate_size <= 0:
            raise ValueError("LoopedCoreConfig: intermediate_size must be > 0")
        if self.r_max < 1:
            raise ValueError(f"LoopedCoreConfig: r_max must be >= 1, got {self.r_max}")
        if self.kv_mode not in KV_MODES:
            raise ValueError(f"LoopedCoreConfig: kv_mode must be in {KV_MODES}, got {self.kv_mode!r}")
        if self.halt_mode not in HALT_MODES:
            raise ValueError(f"LoopedCoreConfig: halt_mode must be in {HALT_MODES}, got {self.halt_mode!r}")
        if self.kv_lora_rank <= 0 or self.kv_lora_rank > 512:
            raise ValueError(f"LoopedCoreConfig: kv_lora_rank must be in [1, 512], got {self.kv_lora_rank}")
        if self.qk_rope_head_dim <= 0 or (self.qk_rope_head_dim % 2) != 0 or self.qk_rope_head_dim > 128:
            raise ValueError(
                f"LoopedCoreConfig: qk_rope_head_dim must be even in [2, 128], got {self.qk_rope_head_dim}"
            )
        if self.causal_depth_p_weight < 0.0 or self.causal_depth_len_weight < 0.0:
            raise ValueError("LoopedCoreConfig: causal_depth weights must be >= 0")
        if (self.causal_depth_p_weight + self.causal_depth_len_weight) <= 0.0:
            raise ValueError("LoopedCoreConfig: causal_depth_p_weight + causal_depth_len_weight must be > 0")
        if self.random_depth_active is not None and not (1 <= int(self.random_depth_active) <= int(self.r_max)):
            raise ValueError(
                f"LoopedCoreConfig: random_depth_active ({self.random_depth_active}) must be in [1, r_max={self.r_max}]"
            )

    @property
    def gqa_group_size(self) -> int:
        return int(self.num_heads) // int(self.num_kv_heads)

    def layer_uses_rope(self, layer_idx: int) -> bool:
        if self.no_rope_layer_interval <= 0:
            return True
        return ((int(layer_idx) + 1) % int(self.no_rope_layer_interval)) != 0

    def rope_schedule(self) -> tuple[bool, ...]:
        return tuple(self.layer_uses_rope(li) for li in range(self.num_layers))


@dataclass(frozen=True)
class Decode2DConfig:
    """Complete 2-D Adaptive Byte Decoder configuration (1-stage or 2-stage H-Net + Looped Smol core)."""

    name: str
    stages: tuple[Mamba2StageConfig, ...]
    core: LoopedCoreConfig
    vocab_size: int = 256
    max_seq_len: int = 256
    rms_norm_eps: float = 1e-5
    tie_embeddings: bool = True

    def __post_init__(self) -> None:
        if len(self.stages) not in (1, 2):
            raise ValueError(f"Decode2DConfig supports 1 or 2 stages, got {len(self.stages)}")
        if self.vocab_size <= 1 or self.max_seq_len <= 0:
            raise ValueError("Decode2DConfig: vocab_size > 1 and max_seq_len > 0 required")
        for idx, st in enumerate(self.stages):
            if st.stage_idx != idx:
                raise ValueError(f"Decode2DConfig: stages[{idx}].stage_idx={st.stage_idx} != {idx}")
            expected_next = self.stages[idx + 1].d_model if idx + 1 < len(self.stages) else self.core.d_model
            if st.d_next != expected_next:
                raise ValueError(
                    f"Decode2DConfig: stages[{idx}].d_next={st.d_next} != expected {expected_next}"
                )

    @property
    def num_stages(self) -> int:
        return len(self.stages)

    @property
    def max_chunks_main(self) -> int:
        return int(self.stages[-1].max_chunks)


def decode2d_1stage_gpu(
    *,
    r_max: int = 4,
    max_seq_len: int = 256,
    kv_mode: str = "shared_terminal",
    halt_mode: str = "none",
    use_input_injection: bool = True,
    convergence_tol: float = 0.25,
    ouro_threshold: float = 0.85,
    split_dt_proj: bool = False,
    random_depth_active: int | None = None,
) -> Decode2DConfig:
    """1-Stage Blackwell GPU preset: ``m4 - [LoopedSmol 4L x r] - m4`` (``D=[128, 256]``, 4:1 GQA)."""
    st0 = Mamba2StageConfig(
        stage_idx=0,
        d_model=128,
        d_next=256,
        num_encoder_layers=4,
        num_decoder_layers=4,
        expand=2,
        headdim=32,
        d_state=16,
        ngroups=1,
        d_conv=4,
        max_chunks=max(64, int(max_seq_len)),
        target_ratio=6.0,
        split_dt_proj=bool(split_dt_proj),
    )
    core = LoopedCoreConfig(
        d_model=256,
        num_layers=4,
        num_heads=8,
        num_kv_heads=2,
        head_dim=32,
        intermediate_size=512,
        no_rope_layer_interval=4,
        r_max=int(r_max),
        use_input_injection=bool(use_input_injection),
        kv_mode=kv_mode,
        kv_lora_rank=64,
        qk_rope_head_dim=32,
        halt_mode=halt_mode,
        convergence_tol=float(convergence_tol),
        ouro_threshold=float(ouro_threshold),
        random_depth_active=random_depth_active,
    )
    return Decode2DConfig(
        name="decode2d_1stage_gpu",
        stages=(st0,),
        core=core,
        vocab_size=256,
        max_seq_len=int(max_seq_len),
    )


def decode2d_2stage_gpu(
    *,
    r_max: int = 4,
    max_seq_len: int = 256,
    kv_mode: str = "shared_terminal",
    halt_mode: str = "none",
    use_input_injection: bool = True,
    convergence_tol: float = 0.25,
    ouro_threshold: float = 0.85,
    split_dt_proj: bool = False,
    random_depth_active: int | None = None,
) -> Decode2DConfig:
    """2-Stage Blackwell GPU preset: ``m4 - [m1 - LoopedSmol 4L x r - m1] - m4`` (``D=[128, 256, 384]``)."""
    cap = max(64, int(max_seq_len))
    st0 = Mamba2StageConfig(
        stage_idx=0,
        d_model=128,
        d_next=256,
        num_encoder_layers=4,
        num_decoder_layers=4,
        expand=2,
        headdim=32,
        d_state=16,
        ngroups=1,
        d_conv=4,
        max_chunks=cap,
        target_ratio=3.0,
        split_dt_proj=bool(split_dt_proj),
    )
    st1 = Mamba2StageConfig(
        stage_idx=1,
        d_model=256,
        d_next=384,
        num_encoder_layers=1,
        num_decoder_layers=1,
        expand=2,
        headdim=64,
        d_state=16,
        ngroups=1,
        d_conv=4,
        max_chunks=cap,
        target_ratio=3.0,
        split_dt_proj=bool(split_dt_proj),
    )
    core = LoopedCoreConfig(
        d_model=384,
        num_layers=4,
        num_heads=12,
        num_kv_heads=3,
        head_dim=32,
        intermediate_size=768,
        no_rope_layer_interval=4,
        r_max=int(r_max),
        use_input_injection=bool(use_input_injection),
        kv_mode=kv_mode,
        kv_lora_rank=64,
        qk_rope_head_dim=32,
        halt_mode=halt_mode,
        convergence_tol=float(convergence_tol),
        ouro_threshold=float(ouro_threshold),
        random_depth_active=random_depth_active,
    )
    return Decode2DConfig(
        name="decode2d_2stage_gpu",
        stages=(st0, st1),
        core=core,
        vocab_size=256,
        max_seq_len=int(max_seq_len),
    )


def decode2d_proxy_135m(*, kv_mode: str = "shared_terminal", r_max: int = 7) -> Decode2DConfig:
    """135M-proxy 2-stage planning preset (``D_main=576, 9Q/3KV, I=1536``; ``~27 MiB`` BF16 core fits RTX 5070 Ti L2)."""
    st0 = Mamba2StageConfig(stage_idx=0, d_model=256, d_next=384, num_encoder_layers=4, num_decoder_layers=4, headdim=64, max_chunks=2048)
    st1 = Mamba2StageConfig(stage_idx=1, d_model=384, d_next=576, num_encoder_layers=1, num_decoder_layers=1, headdim=64, max_chunks=1024)
    core = LoopedCoreConfig(
        d_model=576,
        num_layers=4,
        num_heads=9,
        num_kv_heads=3,
        head_dim=64,
        intermediate_size=1536,
        no_rope_layer_interval=4,
        r_max=int(r_max),
        kv_mode=kv_mode,
        kv_lora_rank=128,
        qk_rope_head_dim=32,
    )
    return Decode2DConfig(name="decode2d_proxy_135m", stages=(st0, st1), core=core, max_seq_len=4096)


def decode2d_smol3_3b_plan(*, kv_mode: str = "shared_terminal", r_max: int = 9) -> Decode2DConfig:
    """3B-equiv 2-stage Looped H-Net SmolLM3 planning preset (``D_main=2048, 16Q/4KV, Dh=128, I=11008``)."""
    st0 = Mamba2StageConfig(stage_idx=0, d_model=1024, d_next=1536, num_encoder_layers=4, num_decoder_layers=4, headdim=64, d_state=64, max_chunks=2048)
    st1 = Mamba2StageConfig(stage_idx=1, d_model=1536, d_next=2048, num_encoder_layers=1, num_decoder_layers=1, headdim=64, d_state=64, max_chunks=1024)
    core = LoopedCoreConfig(
        d_model=2048,
        num_layers=4,
        num_heads=16,
        num_kv_heads=4,
        head_dim=128,
        intermediate_size=11008,
        no_rope_layer_interval=4,
        r_max=int(r_max),
        kv_mode=kv_mode,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
    )
    return Decode2DConfig(name="decode2d_smol3_3b_plan", stages=(st0, st1), core=core, max_seq_len=8192)


# ---------------------------------------------------------------------------
# 2. Pure-PTX Zero-Spill Deterministic Decode Kernels (0 B stack, 0 lint)
# ---------------------------------------------------------------------------


def d2_embed_lookup_ptx(target: str) -> tuple[str, str]:
    """Emit zero-spill BF16 byte embedding lookup indexed by device ``*step_idx``."""
    tgt = str(target).strip()
    ver = _ptx_version(tgt)
    kname = "d2_embed_lookup"
    ptx = f"""
.version {ver}
.target {tgt}
.address_size 64

.visible .entry {kname}(
    .param .u64 p_toks,
    .param .u64 p_step,
    .param .u64 p_table,
    .param .u64 p_out,
    .param .u32 p_D,
    .param .u32 p_V,
    .param .u32 p_max_seq
)
.maxntid 256, 1, 1
{{
    .reg .pred %p_oob, %p_has_st, %p_wrap, %p_vlo, %p_vhi;
    .reg .b16 %h_v;
    .reg .s32 %s_tok, %s_V, %s_Vm1;
    .reg .u32 %r_bx, %r_tid, %r_col, %r_D, %r_maxs, %r_pos, %r_tok;
    .reg .u64 %rd_toks, %rd_step, %rd_tab, %rd_out, %rd_off, %rd_ptr;

    mov.u32 %r_bx, %ctaid.x;
    mov.u32 %r_tid, %tid.x;
    mad.lo.u32 %r_col, %r_bx, 256, %r_tid;
    ld.param.u32 %r_D, [p_D];
    setp.ge.u32 %p_oob, %r_col, %r_D;
    @%p_oob bra DONE;

    ld.param.u64 %rd_step, [p_step];
    ld.param.u32 %r_maxs, [p_max_seq];
    mov.u32 %r_pos, 0;
    setp.ne.u64 %p_has_st, %rd_step, 0;
    @!%p_has_st bra LOAD_TOK;
    ld.global.u32 %r_pos, [%rd_step];
    setp.ge.u32 %p_wrap, %r_pos, %r_maxs;
    @%p_wrap rem.u32 %r_pos, %r_pos, %r_maxs;

LOAD_TOK:
    ld.param.u64 %rd_toks, [p_toks];
    mul.wide.u32 %rd_off, %r_pos, 4;
    add.u64 %rd_ptr, %rd_toks, %rd_off;
    ld.global.s32 %s_tok, [%rd_ptr];
    ld.param.u32 %s_V, [p_V];
    sub.s32 %s_Vm1, %s_V, 1;
    setp.lt.s32 %p_vlo, %s_tok, 0;
    @%p_vlo mov.s32 %s_tok, 0;
    setp.ge.s32 %p_vhi, %s_tok, %s_V;
    @%p_vhi mov.s32 %s_tok, %s_Vm1;
    mov.b32 %r_tok, %s_tok;

    mul.wide.u32 %rd_off, %r_tok, %r_D;
    cvt.u64.u32 %rd_ptr, %r_col;
    add.u64 %rd_off, %rd_off, %rd_ptr;
    shl.b64 %rd_off, %rd_off, 1;
    ld.param.u64 %rd_tab, [p_table];
    add.u64 %rd_ptr, %rd_tab, %rd_off;
    ld.global.u16 %h_v, [%rd_ptr];

    mul.wide.u32 %rd_off, %r_col, 2;
    ld.param.u64 %rd_out, [p_out];
    add.u64 %rd_ptr, %rd_out, %rd_off;
    st.global.u16 [%rd_ptr], %h_v;
DONE:
    ret;
}}
"""
    return kname, ptx


def d2_rms_mix_bf16_ptx(target: str) -> tuple[str, str]:
    """Emit zero-spill BF16 RMSNorm + optional Huginn injection + optional ``h_prev`` snapshot."""
    tgt = str(target).strip()
    ver = _ptx_version(tgt)
    kname = "d2_rms_mix_bf16"
    red = "\n".join(
        emit_cta_reduce_sum_256(
            "%f_ss",
            "sm_ss",
            lane_reg="%r_lane",
            warp_reg="%r_warp",
            tmp_f32="%f_sh",
            tmp_u64="%rd_tmp",
            ptr_u64="%rd_sm",
            pred_reg="%p_l0",
            label="AFTER_D2_RMS",
        )
    )
    ptx = f"""
.version {ver}
.target {tgt}
.address_size 64

.visible .entry {kname}(
    .param .u64 p_h,
    .param .u64 p_hpre,
    .param .u64 p_w,
    .param .u64 p_out,
    .param .u64 p_hprev,
    .param .u32 p_D,
    .param .f32 p_alpha,
    .param .f32 p_beta,
    .param .f32 p_eps
)
.maxntid 256, 1, 1
{{
    .shared .align 4 .f32 sm_ss[8];
    .reg .pred %p_c1, %p_c2, %p_l0, %p_has_pre, %p_has_prev;
    .reg .b16 %h_a, %h_b, %h_w, %h_o;
    .reg .u32 %r_tid, %r_lane, %r_warp, %r_D, %r_c;
    .reg .u64 %rd_h, %rd_hp, %rd_w, %rd_o, %rd_prev, %rd_off, %rd_p, %rd_tmp, %rd_sm;
    .reg .f32 %f_a, %f_b, %f_w, %f_x, %f_ss, %f_sh, %f_alpha, %f_beta, %f_eps, %f_D, %f_inv, %f_y;

    mov.u32 %r_tid, %tid.x;
    and.b32 %r_lane, %r_tid, 31;
    shr.u32 %r_warp, %r_tid, 5;

    ld.param.u64 %rd_h, [p_h];
    ld.param.u64 %rd_hp, [p_hpre];
    ld.param.u64 %rd_w, [p_w];
    ld.param.u64 %rd_o, [p_out];
    ld.param.u64 %rd_prev, [p_hprev];
    ld.param.u32 %r_D, [p_D];
    ld.param.f32 %f_alpha, [p_alpha];
    ld.param.f32 %f_beta, [p_beta];
    ld.param.f32 %f_eps, [p_eps];
    setp.ne.u64 %p_has_pre, %rd_hp, 0;
    setp.ne.u64 %p_has_prev, %rd_prev, 0;

    mov.f32 %f_ss, 0f00000000;
    mov.u32 %r_c, %r_tid;
L_SS:
    setp.lt.u32 %p_c1, %r_c, %r_D;
    @!%p_c1 bra L_SS_DONE;
    mul.wide.u32 %rd_off, %r_c, 2;
    add.u64 %rd_p, %rd_h, %rd_off;
    ld.global.u16 %h_a, [%rd_p];
    @!%p_has_prev bra L_NO_PREV;
    add.u64 %rd_p, %rd_prev, %rd_off;
    st.global.u16 [%rd_p], %h_a;
L_NO_PREV:
    cvt.f32.bf16 %f_a, %h_a;
    mul.rn.f32 %f_x, %f_a, %f_alpha;
    @!%p_has_pre bra L_NO_PRE1;
    add.u64 %rd_p, %rd_hp, %rd_off;
    ld.global.u16 %h_b, [%rd_p];
    cvt.f32.bf16 %f_b, %h_b;
    fma.rn.f32 %f_x, %f_b, %f_beta, %f_x;
L_NO_PRE1:
    fma.rn.f32 %f_ss, %f_x, %f_x, %f_ss;
    add.u32 %r_c, %r_c, 256;
    bra L_SS;
L_SS_DONE:

{red}

    cvt.rn.f32.u32 %f_D, %r_D;
    div.rn.f32 %f_ss, %f_ss, %f_D;
    add.f32 %f_ss, %f_ss, %f_eps;
    sqrt.rn.f32 %f_ss, %f_ss;
    div.rn.f32 %f_inv, 0f3F800000, %f_ss;

    mov.u32 %r_c, %r_tid;
L_OUT:
    setp.lt.u32 %p_c2, %r_c, %r_D;
    @!%p_c2 bra DONE;
    mul.wide.u32 %rd_off, %r_c, 2;
    add.u64 %rd_p, %rd_h, %rd_off;
    ld.global.u16 %h_a, [%rd_p];
    cvt.f32.bf16 %f_a, %h_a;
    mul.rn.f32 %f_x, %f_a, %f_alpha;
    @!%p_has_pre bra L_NO_PRE2;
    add.u64 %rd_p, %rd_hp, %rd_off;
    ld.global.u16 %h_b, [%rd_p];
    cvt.f32.bf16 %f_b, %h_b;
    fma.rn.f32 %f_x, %f_b, %f_beta, %f_x;
L_NO_PRE2:
    add.u64 %rd_p, %rd_w, %rd_off;
    ld.global.u16 %h_w, [%rd_p];
    cvt.f32.bf16 %f_w, %h_w;
    mul.rn.f32 %f_y, %f_x, %f_inv;
    mul.rn.f32 %f_y, %f_y, %f_w;
    cvt.rn.bf16.f32 %h_o, %f_y;
    add.u64 %rd_p, %rd_o, %rd_off;
    st.global.u16 [%rd_p], %h_o;
    add.u32 %r_c, %r_c, 256;
    bra L_OUT;
DONE:
    ret;
}}
"""
    return kname, ptx


def d2_linear_bf16_ptx(target: str, *, out_dtype: str = "bfloat16") -> tuple[str, str]:
    """Emit zero-spill 1-warp-per-row deterministic ``M=1`` GEMV (FP32 accum -> BF16 or FP32)."""
    tgt = str(target).strip()
    ver = _ptx_version(tgt)
    odt = str(out_dtype)
    if odt not in ("bfloat16", "float32"):
        raise ValueError(f"d2_linear_bf16_ptx: unsupported out_dtype {odt!r}")
    osh = 1 if odt == "bfloat16" else 2
    kname = f"d2_linear_bf16_{odt}"
    wred = "\n".join(emit_warp_reduce_sum("%f_acc", "%f_sh"))
    st_lines = "\n".join(emit_st_elem(odt, "%f_acc", "%rd_ptr", "%h_o"))
    ptx = f"""
.version {ver}
.target {tgt}
.address_size 64

.visible .entry {kname}(
    .param .u64 p_x,
    .param .u64 p_w,
    .param .u64 p_y,
    .param .u32 p_K,
    .param .u32 p_N
)
.maxntid 256, 1, 1
{{
    .reg .pred %p_oob, %p_k, %p_l0;
    .reg .b16 %h_x, %h_w, %h_o;
    .reg .u32 %r_bx, %r_tid, %r_warp, %r_lane, %r_n, %r_K, %r_N, %r_k;
    .reg .u64 %rd_x, %rd_w, %rd_y, %rd_wrow, %rd_off, %rd_ptr;
    .reg .f32 %f_acc, %f_x, %f_w, %f_sh;

    mov.u32 %r_bx, %ctaid.x;
    mov.u32 %r_tid, %tid.x;
    shr.u32 %r_warp, %r_tid, 5;
    and.b32 %r_lane, %r_tid, 31;
    mad.lo.u32 %r_n, %r_bx, 8, %r_warp;
    ld.param.u32 %r_N, [p_N];
    setp.ge.u32 %p_oob, %r_n, %r_N;
    @%p_oob bra DONE;

    ld.param.u32 %r_K, [p_K];
    ld.param.u64 %rd_x, [p_x];
    ld.param.u64 %rd_w, [p_w];
    mul.wide.u32 %rd_off, %r_n, %r_K;
    shl.b64 %rd_off, %rd_off, 1;
    add.u64 %rd_wrow, %rd_w, %rd_off;

    mov.f32 %f_acc, 0f00000000;
    mov.u32 %r_k, %r_lane;
LOOP_K:
    setp.lt.u32 %p_k, %r_k, %r_K;
    @!%p_k bra END_K;
    mul.wide.u32 %rd_off, %r_k, 2;
    add.u64 %rd_ptr, %rd_x, %rd_off;
    ld.global.u16 %h_x, [%rd_ptr];
    cvt.f32.bf16 %f_x, %h_x;
    add.u64 %rd_ptr, %rd_wrow, %rd_off;
    ld.global.u16 %h_w, [%rd_ptr];
    cvt.f32.bf16 %f_w, %h_w;
    fma.rn.f32 %f_acc, %f_x, %f_w, %f_acc;
    add.u32 %r_k, %r_k, 32;
    bra LOOP_K;
END_K:
{wred}
    setp.eq.u32 %p_l0, %r_lane, 0;
    @!%p_l0 bra DONE;
    cvt.u64.u32 %rd_off, %r_n;
    shl.b64 %rd_off, %rd_off, {osh};
    ld.param.u64 %rd_y, [p_y];
    add.u64 %rd_ptr, %rd_y, %rd_off;
{st_lines}
DONE:
    ret;
}}
"""
    return kname, ptx


def d2_split3_bf16_ptx(target: str) -> tuple[str, str]:
    """Emit zero-spill BF16 3-way last-axis channel split for single-token Mamba-2 decode."""
    tgt = str(target).strip()
    ver = _ptx_version(tgt)
    kname = "d2_split3_bf16"
    ptx = f"""
.version {ver}
.target {tgt}
.address_size 64

.visible .entry {kname}(
    .param .u64 p_src,
    .param .u64 p_o0,
    .param .u64 p_o1,
    .param .u64 p_o2,
    .param .u32 p_d0,
    .param .u32 p_d1,
    .param .u32 p_d2
)
.maxntid 256, 1, 1
{{
    .reg .pred %p_oob, %p_s0, %p_s1;
    .reg .b16 %h_v;
    .reg .u32 %r_bx, %r_tid, %r_col, %r_d0, %r_d1, %r_d2, %r_d01, %r_dtot, %r_loc;
    .reg .u64 %rd_base, %rd_off, %rd_ptr;

    mov.u32 %r_bx, %ctaid.x;
    mov.u32 %r_tid, %tid.x;
    mad.lo.u32 %r_col, %r_bx, 256, %r_tid;
    ld.param.u32 %r_d0, [p_d0];
    ld.param.u32 %r_d1, [p_d1];
    ld.param.u32 %r_d2, [p_d2];
    add.u32 %r_d01, %r_d0, %r_d1;
    add.u32 %r_dtot, %r_d01, %r_d2;
    setp.ge.u32 %p_oob, %r_col, %r_dtot;
    @%p_oob bra DONE;

    mul.wide.u32 %rd_off, %r_col, 2;
    ld.param.u64 %rd_base, [p_src];
    add.u64 %rd_ptr, %rd_base, %rd_off;
    ld.global.u16 %h_v, [%rd_ptr];

    setp.lt.u32 %p_s0, %r_col, %r_d0;
    @%p_s0 bra W0;
    setp.lt.u32 %p_s1, %r_col, %r_d01;
    @%p_s1 bra W1;

    sub.u32 %r_loc, %r_col, %r_d01;
    mul.wide.u32 %rd_off, %r_loc, 2;
    ld.param.u64 %rd_base, [p_o2];
    add.u64 %rd_ptr, %rd_base, %rd_off;
    st.global.u16 [%rd_ptr], %h_v;
    bra DONE;
W0:
    mul.wide.u32 %rd_off, %r_col, 2;
    ld.param.u64 %rd_base, [p_o0];
    add.u64 %rd_ptr, %rd_base, %rd_off;
    st.global.u16 [%rd_ptr], %h_v;
    bra DONE;
W1:
    sub.u32 %r_loc, %r_col, %r_d0;
    mul.wide.u32 %rd_off, %r_loc, 2;
    ld.param.u64 %rd_base, [p_o1];
    add.u64 %rd_ptr, %rd_base, %rd_off;
    st.global.u16 [%rd_ptr], %h_v;
DONE:
    ret;
}}
"""
    return kname, ptx


def d2_swiglu_bf16_ptx(target: str) -> tuple[str, str]:
    """Emit zero-spill BF16 elementwise ``silu(gate) * up``."""
    tgt = str(target).strip()
    ver = _ptx_version(tgt)
    kname = "d2_swiglu_bf16"
    ptx = f"""
.version {ver}
.target {tgt}
.address_size 64

.visible .entry {kname}(
    .param .u64 p_gate,
    .param .u64 p_up,
    .param .u64 p_out,
    .param .u32 p_N
)
.maxntid 256, 1, 1
{{
    .reg .pred %p_ok;
    .reg .b16 %h_g, %h_u, %h_o;
    .reg .u32 %r_bx, %r_tid, %r_i, %r_N;
    .reg .u64 %rd_g, %rd_u, %rd_o, %rd_off, %rd_p;
    .reg .f32 %f_g, %f_u, %f_z, %f_e, %f_sig, %f_y;

    mov.u32 %r_bx, %ctaid.x;
    mov.u32 %r_tid, %tid.x;
    mad.lo.u32 %r_i, %r_bx, 256, %r_tid;
    ld.param.u32 %r_N, [p_N];
    setp.lt.u32 %p_ok, %r_i, %r_N;
    @!%p_ok bra DONE;

    ld.param.u64 %rd_g, [p_gate];
    ld.param.u64 %rd_u, [p_up];
    ld.param.u64 %rd_o, [p_out];
    mul.wide.u32 %rd_off, %r_i, 2;

    add.u64 %rd_p, %rd_g, %rd_off;
    ld.global.u16 %h_g, [%rd_p];
    cvt.f32.bf16 %f_g, %h_g;

    add.u64 %rd_p, %rd_u, %rd_off;
    ld.global.u16 %h_u, [%rd_p];
    cvt.f32.bf16 %f_u, %h_u;

    neg.f32 %f_z, %f_g;
    max.f32 %f_z, %f_z, {_CLAMP_EXP_LO_HEX};
    min.f32 %f_z, %f_z, {_CLAMP_EXP_HI_HEX};
    mul.rn.f32 %f_z, %f_z, {_LOG2E_HEX};
    ex2.approx.f32 %f_e, %f_z;
    add.f32 %f_e, %f_e, 0f3F800000;
    div.rn.f32 %f_sig, 0f3F800000, %f_e;
    mul.rn.f32 %f_y, %f_g, %f_sig;
    mul.rn.f32 %f_y, %f_y, %f_u;

    cvt.rn.bf16.f32 %h_o, %f_y;
    add.u64 %rd_p, %rd_o, %rd_off;
    st.global.u16 [%rd_p], %h_o;
DONE:
    ret;
}}
"""
    return kname, ptx


def d2_res_add_bf16_ptx(target: str, *, b_dtype: str = "bfloat16") -> tuple[str, str]:
    """Emit zero-spill elementwise ``out = bf16(a + scale * b)`` (``b`` in BF16 or FP32)."""
    tgt = str(target).strip()
    ver = _ptx_version(tgt)
    bdt = str(b_dtype)
    if bdt not in ("bfloat16", "float32"):
        raise ValueError(f"d2_res_add_bf16_ptx: unsupported b_dtype {bdt!r}")
    bsh = 1 if bdt == "bfloat16" else 2
    kname = f"d2_res_add_bf16_{bdt}"
    ld_b = "\n".join(emit_ld_elem(bdt, "%f_b", "%rd_p", "%h_b"))
    ptx = f"""
.version {ver}
.target {tgt}
.address_size 64

.visible .entry {kname}(
    .param .u64 p_a,
    .param .u64 p_b,
    .param .u64 p_out,
    .param .u32 p_N,
    .param .f32 p_scale
)
.maxntid 256, 1, 1
{{
    .reg .pred %p_ok;
    .reg .b16 %h_a, %h_b, %h_o;
    .reg .u32 %r_bx, %r_tid, %r_i, %r_N;
    .reg .u64 %rd_a, %rd_b, %rd_o, %rd_i, %rd_off, %rd_p;
    .reg .f32 %f_a, %f_b, %f_s, %f_y;

    mov.u32 %r_bx, %ctaid.x;
    mov.u32 %r_tid, %tid.x;
    mad.lo.u32 %r_i, %r_bx, 256, %r_tid;
    ld.param.u32 %r_N, [p_N];
    setp.lt.u32 %p_ok, %r_i, %r_N;
    @!%p_ok bra DONE;

    ld.param.u64 %rd_a, [p_a];
    ld.param.u64 %rd_b, [p_b];
    ld.param.u64 %rd_o, [p_out];
    ld.param.f32 %f_s, [p_scale];
    cvt.u64.u32 %rd_i, %r_i;

    shl.b64 %rd_off, %rd_i, 1;
    add.u64 %rd_p, %rd_a, %rd_off;
    ld.global.u16 %h_a, [%rd_p];
    cvt.f32.bf16 %f_a, %h_a;

    shl.b64 %rd_off, %rd_i, {bsh};
    add.u64 %rd_p, %rd_b, %rd_off;
{ld_b}

    fma.rn.f32 %f_y, %f_b, %f_s, %f_a;
    cvt.rn.bf16.f32 %h_o, %f_y;
    shl.b64 %rd_off, %rd_i, 1;
    add.u64 %rd_p, %rd_o, %rd_off;
    st.global.u16 [%rd_p], %h_o;
DONE:
    ret;
}}
"""
    return kname, ptx


def d2_router_step_ptx(target: str) -> tuple[str, str]:
    """Emit zero-spill 1-CTA deterministic cosine-dissimilarity boundary router with capacity clamp."""
    tgt = str(target).strip()
    ver = _ptx_version(tgt)
    kname = "d2_router_step"
    r_q2 = "\n".join(emit_cta_reduce_sum_256("%f_q2", "sm_q2", label="AFTER_D2R_Q2"))
    r_k2 = "\n".join(emit_cta_reduce_sum_256("%f_k2", "sm_k2", label="AFTER_D2R_K2"))
    r_dot = "\n".join(emit_cta_reduce_sum_256("%f_dot", "sm_dot", label="AFTER_D2R_DOT"))
    ptx = f"""
.version {ver}
.target {tgt}
.address_size 64

.visible .entry {kname}(
    .param .u64 p_q,
    .param .u64 p_k,
    .param .u64 p_prev_k,
    .param .u64 p_step,
    .param .u64 p_chunk_cnt,
    .param .u64 p_p_out,
    .param .u64 p_b_out,
    .param .u32 p_D,
    .param .u32 p_max_chunks,
    .param .f32 p_eps
)
.maxntid 256, 1, 1
{{
    .shared .align 4 .f32 sm_q2[8];
    .shared .align 4 .f32 sm_k2[8];
    .shared .align 4 .f32 sm_dot[8];
    .reg .pred %p_done, %p_l0, %p_t0, %p_first, %p_ge, %p_cap, %p_emit;
    .reg .b16 %h0;
    .reg .u32 %r_tid, %r_d, %r_D, %lane, %warp, %r_maxc;
    .reg .s32 %r_step, %r_cnt, %r_b;
    .reg .u64 %rd_q, %rd_k, %rd_pk, %rd_st, %rd_cnt, %rd_pout, %rd_bout;
    .reg .u64 %rd_d64, %rd_off, %rd_ptr, %tmp_rd0, %p_off;
    .reg .f32 %f_eps, %f_q2, %f_k2, %f_dot, %f_q, %f_k, %f_pk, %f_invq, %f_invk, %f_kn, %f_p, %sh;

    mov.u32 %r_tid, %tid.x;
    and.b32 %lane, %r_tid, 31;
    shr.u32 %warp, %r_tid, 5;
    ld.param.u32 %r_D, [p_D];
    ld.param.f32 %f_eps, [p_eps];
    ld.param.u64 %rd_q, [p_q];
    ld.param.u64 %rd_k, [p_k];
    ld.param.u64 %rd_pk, [p_prev_k];

    mov.f32 %f_q2, 0f00000000;
    mov.f32 %f_k2, 0f00000000;
    mov.f32 %f_dot, 0f00000000;
    mov.u32 %r_d, %r_tid;
LOOP_1:
    setp.ge.u32 %p_done, %r_d, %r_D;
    @%p_done bra END_1;
    cvt.u64.u32 %rd_d64, %r_d;
    shl.b64 %rd_off, %rd_d64, 1;
    add.u64 %rd_ptr, %rd_q, %rd_off;
    ld.global.u16 %h0, [%rd_ptr];
    cvt.f32.bf16 %f_q, %h0;
    add.u64 %rd_ptr, %rd_k, %rd_off;
    ld.global.u16 %h0, [%rd_ptr];
    cvt.f32.bf16 %f_k, %h0;
    shl.b64 %rd_off, %rd_d64, 2;
    add.u64 %rd_ptr, %rd_pk, %rd_off;
    ld.global.f32 %f_pk, [%rd_ptr];
    fma.rn.f32 %f_q2, %f_q, %f_q, %f_q2;
    fma.rn.f32 %f_k2, %f_k, %f_k, %f_k2;
    fma.rn.f32 %f_dot, %f_q, %f_pk, %f_dot;
    add.u32 %r_d, %r_d, 256;
    bra LOOP_1;
END_1:
{r_q2}
{r_k2}
{r_dot}
    add.f32 %f_q2, %f_q2, %f_eps;
    sqrt.rn.f32 %f_q2, %f_q2;
    div.rn.f32 %f_invq, 0f3F800000, %f_q2;
    add.f32 %f_k2, %f_k2, %f_eps;
    sqrt.rn.f32 %f_k2, %f_k2;
    div.rn.f32 %f_invk, 0f3F800000, %f_k2;

    mov.u32 %r_d, %r_tid;
LOOP_2:
    setp.ge.u32 %p_done, %r_d, %r_D;
    @%p_done bra END_2;
    cvt.u64.u32 %rd_d64, %r_d;
    shl.b64 %rd_off, %rd_d64, 1;
    add.u64 %rd_ptr, %rd_k, %rd_off;
    ld.global.u16 %h0, [%rd_ptr];
    cvt.f32.bf16 %f_k, %h0;
    mul.rn.f32 %f_kn, %f_k, %f_invk;
    shl.b64 %rd_off, %rd_d64, 2;
    add.u64 %rd_ptr, %rd_pk, %rd_off;
    st.global.f32 [%rd_ptr], %f_kn;
    add.u32 %r_d, %r_d, 256;
    bra LOOP_2;
END_2:
    setp.eq.u32 %p_t0, %r_tid, 0;
    @!%p_t0 bra DONE;
    ld.param.u64 %rd_st, [p_step];
    ld.global.s32 %r_step, [%rd_st];
    setp.eq.s32 %p_first, %r_step, 0;
    mul.rn.f32 %f_dot, %f_dot, %f_invq;
    sub.f32 %f_p, 0f3F800000, %f_dot;
    mul.rn.f32 %f_p, %f_p, 0f3F000000;
    selp.f32 %f_p, 0f3F800000, %f_p, %p_first;
    setp.ge.f32 %p_ge, %f_p, 0f3F000000;

    ld.param.u64 %rd_cnt, [p_chunk_cnt];
    ld.param.u32 %r_maxc, [p_max_chunks];
    ld.global.s32 %r_cnt, [%rd_cnt];
    setp.lt.s32 %p_cap, %r_cnt, %r_maxc;
    and.pred %p_emit, %p_ge, %p_cap;
    selp.s32 %r_b, 1, 0, %p_emit;
    add.s32 %r_cnt, %r_cnt, %r_b;
    st.global.s32 [%rd_cnt], %r_cnt;

    add.s32 %r_step, %r_step, 1;
    st.global.s32 [%rd_st], %r_step;
    ld.param.u64 %rd_pout, [p_p_out];
    st.global.f32 [%rd_pout], %f_p;
    ld.param.u64 %rd_bout, [p_b_out];
    st.global.s32 [%rd_bout], %r_b;
DONE:
    ret;
}}
"""
    return kname, ptx


def d2_pad_slice_bf16_ptx(target: str) -> tuple[str, str]:
    """Emit zero-spill BF16 pad/slice with optional mirror write (``h_cur = h_pre``) & f32 reset."""
    tgt = str(target).strip()
    ver = _ptx_version(tgt)
    kname = "d2_pad_slice_bf16"
    ptx = f"""
.version {ver}
.target {tgt}
.address_size 64

.visible .entry {kname}(
    .param .u64 p_in,
    .param .u64 p_out,
    .param .u64 p_out2,
    .param .u64 p_reset_f32,
    .param .u32 p_din,
    .param .u32 p_dout
)
.maxntid 256, 1, 1
{{
    .reg .pred %p_oob, %p_zero, %p_o2, %p_rst, %p_c0;
    .reg .b16 %h_v;
    .reg .u32 %r_bx, %r_tid, %r_col, %r_din, %r_dout;
    .reg .u64 %rd_in, %rd_out, %rd_out2, %rd_rst, %rd_off, %rd_ptr;

    mov.u32 %r_bx, %ctaid.x;
    mov.u32 %r_tid, %tid.x;
    mad.lo.u32 %r_col, %r_bx, 256, %r_tid;
    ld.param.u32 %r_dout, [p_dout];
    setp.ge.u32 %p_oob, %r_col, %r_dout;
    @%p_oob bra DONE;

    ld.param.u32 %r_din, [p_din];
    mov.b16 %h_v, 0;
    setp.ge.u32 %p_zero, %r_col, %r_din;
    @%p_zero bra STORE_V;
    mul.wide.u32 %rd_off, %r_col, 2;
    ld.param.u64 %rd_in, [p_in];
    add.u64 %rd_ptr, %rd_in, %rd_off;
    ld.global.u16 %h_v, [%rd_ptr];

STORE_V:
    mul.wide.u32 %rd_off, %r_col, 2;
    ld.param.u64 %rd_out, [p_out];
    add.u64 %rd_ptr, %rd_out, %rd_off;
    st.global.u16 [%rd_ptr], %h_v;

    ld.param.u64 %rd_out2, [p_out2];
    setp.ne.u64 %p_o2, %rd_out2, 0;
    @!%p_o2 bra CHECK_RST;
    add.u64 %rd_ptr, %rd_out2, %rd_off;
    st.global.u16 [%rd_ptr], %h_v;

CHECK_RST:
    setp.eq.u32 %p_c0, %r_col, 0;
    @!%p_c0 bra DONE;
    ld.param.u64 %rd_rst, [p_reset_f32];
    setp.ne.u64 %p_rst, %rd_rst, 0;
    @%p_rst st.global.f32 [%rd_rst], 0f00000000;
DONE:
    ret;
}}
"""
    return kname, ptx


def d2_rope_and_kv_attn_bf16_ptx(target: str) -> tuple[str, str]:
    """Emit zero-spill single-token 3:1 RoPE:NoPE causal GQA decode attention over ``[0..main_pos]``.

    Reads past KV from ``k_cache[layer, 0..pos-1]`` / ``v_cache[layer, 0..pos-1]`` and attends
    simultaneously to current ``(k_rot, v)`` at ``t = pos`` without mutating ``k_cache/v_cache``
    (writes terminal scratch ``cur_k[layer], cur_v[layer]`` for later commit in Stage 1b/3).
    Deterministic FP32 online softmax + CTA tree reductions -> 0-bit cross-Blackwell parity.
    """
    tgt = str(target).strip()
    ver = _ptx_version(tgt)
    kname = "d2_rope_and_kv_attn_bf16"
    red_dot = "\n".join(
        emit_cta_reduce_sum_256(
            "%f_dot",
            "sm_dot",
            lane_reg="%r_lane",
            warp_reg="%r_warp",
            tmp_f32="%f_sh",
            tmp_u64="%rd_tmp",
            ptr_u64="%rd_sm",
            pred_reg="%p_l0",
            label="AFTER_D2_ATTN_DOT",
        )
    )
    ptx = f"""
.version {ver}
.target {tgt}
.address_size 64

.visible .entry {kname}(
    .param .u64 p_q,
    .param .u64 p_k,
    .param .u64 p_v,
    .param .u64 p_k_cache,
    .param .u64 p_v_cache,
    .param .u64 p_cur_k,
    .param .u64 p_cur_v,
    .param .u64 p_rope,
    .param .u64 p_pos,
    .param .u64 p_out,
    .param .u32 p_layer,
    .param .u32 p_H_kv,
    .param .u32 p_group,
    .param .u32 p_Dh,
    .param .u32 p_max_pos,
    .param .u32 p_use_rope,
    .param .f32 p_scale
)
.maxntid 256, 1, 1
{{
    .shared .align 4 .f32 sm_q[128];
    .shared .align 4 .f32 sm_kcur[128];
    .shared .align 4 .f32 sm_vcur[128];
    .shared .align 4 .f32 sm_acc[128];
    .shared .align 4 .f32 sm_dot[8];
    .shared .align 4 .f32 sm_sc[2];

    .reg .pred %p_half, %p_dh, %p_rope, %p_wr, %p_tloop, %p_is_cur, %p_t0, %p_first, %p_l0, %p_clamp;
    .reg .b16 %h0, %h1;
    .reg .u32 %r_h, %r_tid, %r_lane, %r_warp, %r_grp, %r_kvh, %r_rem, %r_Hkv, %r_Dh, %r_half;
    .reg .u32 %r_pos, %r_maxp, %r_m1, %r_use_r, %r_t, %r_layer, %r_kv_w, %r_idx;
    .reg .u64 %rd_q, %rd_k, %rd_v, %rd_kc, %rd_vc, %rd_ck, %rd_cv, %rd_rp, %rd_pos, %rd_out;
    .reg .u64 %rd_off, %rd_ptr, %rd_tmp, %rd_sm, %rd_kbase, %rd_vbase, %rd_layer_off;
    .reg .f32 %f_x0, %f_x1, %f_c, %f_s, %f_y0, %f_y1, %f_t0, %f_q, %f_k, %f_v, %f_dot, %f_sh;
    .reg .f32 %f_scale, %f_sc, %f_m, %f_mnew, %f_l, %f_al, %f_p, %f_z, %f_acc, %f_inv;

    mov.u32 %r_h, %ctaid.x;
    mov.u32 %r_tid, %tid.x;
    and.b32 %r_lane, %r_tid, 31;
    shr.u32 %r_warp, %r_tid, 5;

    ld.param.u32 %r_layer, [p_layer];
    ld.param.u32 %r_Hkv, [p_H_kv];
    ld.param.u32 %r_grp, [p_group];
    ld.param.u32 %r_Dh, [p_Dh];
    ld.param.u32 %r_maxp, [p_max_pos];
    ld.param.u32 %r_use_r, [p_use_rope];
    ld.param.f32 %f_scale, [p_scale];
    shr.u32 %r_half, %r_Dh, 1;
    div.u32 %r_kvh, %r_h, %r_grp;
    rem.u32 %r_rem, %r_h, %r_grp;
    setp.eq.u32 %p_wr, %r_rem, 0;
    setp.ne.u32 %p_rope, %r_use_r, 0;

    ld.param.u64 %rd_pos, [p_pos];
    ld.global.u32 %r_pos, [%rd_pos];
    sub.u32 %r_m1, %r_maxp, 1;
    setp.ge.u32 %p_clamp, %r_pos, %r_maxp;
    @%p_clamp mov.u32 %r_pos, %r_m1;

    ld.param.u64 %rd_q, [p_q];
    ld.param.u64 %rd_k, [p_k];
    ld.param.u64 %rd_v, [p_v];
    ld.param.u64 %rd_rp, [p_rope];
    ld.param.u64 %rd_ck, [p_cur_k];
    ld.param.u64 %rd_cv, [p_cur_v];

    // Step 1: Rotate Q[h] & K[kv_h] into sm_q / sm_kcur (NeoX half-split) and write cur_k[layer, kv_h]
    setp.lt.u32 %p_half, %r_tid, %r_half;
    @!%p_half bra LOAD_V;

    // Load cos/sin at pos if use_rope != 0
    mov.f32 %f_c, 0f3F800000;
    mov.f32 %f_s, 0f00000000;
    @!%p_rope bra ROT_Q;
    mul.wide.u32 %rd_off, %r_pos, %r_Dh;
    cvt.u64.u32 %rd_tmp, %r_tid;
    add.u64 %rd_off, %rd_off, %rd_tmp;
    shl.b64 %rd_off, %rd_off, 2;
    add.u64 %rd_ptr, %rd_rp, %rd_off;
    ld.global.f32 %f_c, [%rd_ptr];
    mul.wide.u32 %rd_tmp, %r_half, 4;
    add.u64 %rd_ptr, %rd_ptr, %rd_tmp;
    ld.global.f32 %f_s, [%rd_ptr];

ROT_Q:
    mul.wide.u32 %rd_off, %r_h, %r_Dh;
    cvt.u64.u32 %rd_tmp, %r_tid;
    add.u64 %rd_off, %rd_off, %rd_tmp;
    shl.b64 %rd_off, %rd_off, 1;
    add.u64 %rd_ptr, %rd_q, %rd_off;
    ld.global.u16 %h0, [%rd_ptr];
    cvt.f32.bf16 %f_x0, %h0;
    mul.wide.u32 %rd_tmp, %r_half, 2;
    add.u64 %rd_ptr, %rd_ptr, %rd_tmp;
    ld.global.u16 %h1, [%rd_ptr];
    cvt.f32.bf16 %f_x1, %h1;

    mul.rn.f32 %f_t0, %f_x1, %f_s;
    neg.f32 %f_t0, %f_t0;
    fma.rn.f32 %f_y0, %f_x0, %f_c, %f_t0;
    mul.rn.f32 %f_t0, %f_x1, %f_c;
    fma.rn.f32 %f_y1, %f_x0, %f_s, %f_t0;

    mov.u64 %rd_sm, sm_q;
    mul.wide.u32 %rd_off, %r_tid, 4;
    add.u64 %rd_ptr, %rd_sm, %rd_off;
    st.shared.f32 [%rd_ptr], %f_y0;
    mul.wide.u32 %rd_tmp, %r_half, 4;
    add.u64 %rd_ptr, %rd_ptr, %rd_tmp;
    st.shared.f32 [%rd_ptr], %f_y1;

    // Rotate K[kv_h] and BF16-round to match committed cache precision
    mul.wide.u32 %rd_off, %r_kvh, %r_Dh;
    cvt.u64.u32 %rd_tmp, %r_tid;
    add.u64 %rd_off, %rd_off, %rd_tmp;
    shl.b64 %rd_off, %rd_off, 1;
    add.u64 %rd_ptr, %rd_k, %rd_off;
    ld.global.u16 %h0, [%rd_ptr];
    cvt.f32.bf16 %f_x0, %h0;
    mul.wide.u32 %rd_tmp, %r_half, 2;
    add.u64 %rd_ptr, %rd_ptr, %rd_tmp;
    ld.global.u16 %h1, [%rd_ptr];
    cvt.f32.bf16 %f_x1, %h1;

    mul.rn.f32 %f_t0, %f_x1, %f_s;
    neg.f32 %f_t0, %f_t0;
    fma.rn.f32 %f_y0, %f_x0, %f_c, %f_t0;
    mul.rn.f32 %f_t0, %f_x1, %f_c;
    fma.rn.f32 %f_y1, %f_x0, %f_s, %f_t0;
    cvt.rn.bf16.f32 %h0, %f_y0;
    cvt.rn.bf16.f32 %h1, %f_y1;
    cvt.f32.bf16 %f_y0, %h0;
    cvt.f32.bf16 %f_y1, %h1;

    mov.u64 %rd_sm, sm_kcur;
    mul.wide.u32 %rd_off, %r_tid, 4;
    add.u64 %rd_ptr, %rd_sm, %rd_off;
    st.shared.f32 [%rd_ptr], %f_y0;
    mul.wide.u32 %rd_tmp, %r_half, 4;
    add.u64 %rd_ptr, %rd_ptr, %rd_tmp;
    st.shared.f32 [%rd_ptr], %f_y1;

    @!%p_wr bra LOAD_V;
    mul.lo.u32 %r_kv_w, %r_Hkv, %r_Dh;
    mul.wide.u32 %rd_off, %r_layer, %r_kv_w;
    mul.wide.u32 %rd_tmp, %r_kvh, %r_Dh;
    add.u64 %rd_off, %rd_off, %rd_tmp;
    cvt.u64.u32 %rd_tmp, %r_tid;
    add.u64 %rd_off, %rd_off, %rd_tmp;
    shl.b64 %rd_off, %rd_off, 1;
    add.u64 %rd_ptr, %rd_ck, %rd_off;
    st.global.u16 [%rd_ptr], %h0;
    mul.wide.u32 %rd_tmp, %r_half, 2;
    add.u64 %rd_ptr, %rd_ptr, %rd_tmp;
    st.global.u16 [%rd_ptr], %h1;

LOAD_V:
    setp.lt.u32 %p_dh, %r_tid, %r_Dh;
    @!%p_dh bra PREP_LOOP;
    mul.wide.u32 %rd_off, %r_kvh, %r_Dh;
    cvt.u64.u32 %rd_tmp, %r_tid;
    add.u64 %rd_off, %rd_off, %rd_tmp;
    shl.b64 %rd_off, %rd_off, 1;
    add.u64 %rd_ptr, %rd_v, %rd_off;
    ld.global.u16 %h0, [%rd_ptr];
    cvt.f32.bf16 %f_v, %h0;

    mov.u64 %rd_sm, sm_vcur;
    mul.wide.u32 %rd_off, %r_tid, 4;
    add.u64 %rd_ptr, %rd_sm, %rd_off;
    st.shared.f32 [%rd_ptr], %f_v;

    mov.u64 %rd_sm, sm_acc;
    add.u64 %rd_ptr, %rd_sm, %rd_off;
    st.shared.f32 [%rd_ptr], 0f00000000;

    @!%p_wr bra PREP_LOOP;
    mul.lo.u32 %r_kv_w, %r_Hkv, %r_Dh;
    mul.wide.u32 %rd_off, %r_layer, %r_kv_w;
    mul.wide.u32 %rd_tmp, %r_kvh, %r_Dh;
    add.u64 %rd_off, %rd_off, %rd_tmp;
    cvt.u64.u32 %rd_tmp, %r_tid;
    add.u64 %rd_off, %rd_off, %rd_tmp;
    shl.b64 %rd_off, %rd_off, 1;
    add.u64 %rd_ptr, %rd_cv, %rd_off;
    st.global.u16 [%rd_ptr], %h0;

PREP_LOOP:
    bar.sync 0;
    ld.param.u64 %rd_kc, [p_k_cache];
    ld.param.u64 %rd_vc, [p_v_cache];
    mul.lo.u32 %r_kv_w, %r_Hkv, %r_Dh;
    mul.wide.u32 %rd_layer_off, %r_layer, %r_maxp;
    mul.wide.u32 %rd_tmp, %r_kv_w, 2;
    mul.lo.u64 %rd_layer_off, %rd_layer_off, %rd_tmp;
    add.u64 %rd_kbase, %rd_kc, %rd_layer_off;
    add.u64 %rd_vbase, %rd_vc, %rd_layer_off;

    mov.f32 %f_m, 0f00000000;
    mov.f32 %f_l, 0f00000000;
    mov.u32 %r_t, 0;
LOOP_T:
    setp.le.u32 %p_tloop, %r_t, %r_pos;
    @!%p_tloop bra END_T;

    mov.f32 %f_dot, 0f00000000;
    @!%p_dh bra DO_RED;
    mov.u64 %rd_sm, sm_q;
    mul.wide.u32 %rd_off, %r_tid, 4;
    add.u64 %rd_ptr, %rd_sm, %rd_off;
    ld.shared.f32 %f_q, [%rd_ptr];

    setp.eq.u32 %p_is_cur, %r_t, %r_pos;
    @%p_is_cur bra LOAD_K_CUR;
    mul.wide.u32 %rd_off, %r_t, %r_kv_w;
    mul.wide.u32 %rd_tmp, %r_kvh, %r_Dh;
    add.u64 %rd_off, %rd_off, %rd_tmp;
    cvt.u64.u32 %rd_tmp, %r_tid;
    add.u64 %rd_off, %rd_off, %rd_tmp;
    shl.b64 %rd_off, %rd_off, 1;
    add.u64 %rd_ptr, %rd_kbase, %rd_off;
    ld.global.u16 %h0, [%rd_ptr];
    cvt.f32.bf16 %f_k, %h0;
    bra MUL_QK;
LOAD_K_CUR:
    mov.u64 %rd_sm, sm_kcur;
    add.u64 %rd_ptr, %rd_sm, %rd_off;
    ld.shared.f32 %f_k, [%rd_ptr];
MUL_QK:
    mul.rn.f32 %f_dot, %f_q, %f_k;

DO_RED:
{red_dot}

    setp.eq.u32 %p_t0, %r_tid, 0;
    @!%p_t0 bra WAIT_SC;
    mul.rn.f32 %f_sc, %f_dot, %f_scale;
    setp.eq.u32 %p_first, %r_t, 0;
    @%p_first bra FIRST_T;
    max.f32 %f_mnew, %f_m, %f_sc;
    sub.f32 %f_z, %f_m, %f_mnew;
    max.f32 %f_z, %f_z, {_CLAMP_EXP_LO_HEX};
    min.f32 %f_z, %f_z, {_CLAMP_EXP_HI_HEX};
    mul.rn.f32 %f_z, %f_z, {_LOG2E_HEX};
    ex2.approx.f32 %f_al, %f_z;
    sub.f32 %f_z, %f_sc, %f_mnew;
    max.f32 %f_z, %f_z, {_CLAMP_EXP_LO_HEX};
    min.f32 %f_z, %f_z, {_CLAMP_EXP_HI_HEX};
    mul.rn.f32 %f_z, %f_z, {_LOG2E_HEX};
    ex2.approx.f32 %f_p, %f_z;
    fma.rn.f32 %f_l, %f_l, %f_al, %f_p;
    mov.f32 %f_m, %f_mnew;
    bra ST_SC;
FIRST_T:
    mov.f32 %f_m, %f_sc;
    mov.f32 %f_al, 0f00000000;
    mov.f32 %f_p, 0f3F800000;
    mov.f32 %f_l, 0f3F800000;
ST_SC:
    st.shared.f32 [sm_sc+0], %f_al;
    st.shared.f32 [sm_sc+4], %f_p;

WAIT_SC:
    bar.sync 0;
    @!%p_dh bra NEXT_T;
    ld.shared.f32 %f_al, [sm_sc+0];
    ld.shared.f32 %f_p, [sm_sc+4];
    mul.wide.u32 %rd_off, %r_tid, 4;
    setp.eq.u32 %p_is_cur, %r_t, %r_pos;
    @%p_is_cur bra LOAD_V_CUR;
    mul.wide.u32 %rd_tmp, %r_t, %r_kv_w;
    mul.wide.u32 %rd_sm, %r_kvh, %r_Dh;
    add.u64 %rd_tmp, %rd_tmp, %rd_sm;
    cvt.u64.u32 %rd_sm, %r_tid;
    add.u64 %rd_tmp, %rd_tmp, %rd_sm;
    shl.b64 %rd_tmp, %rd_tmp, 1;
    add.u64 %rd_ptr, %rd_vbase, %rd_tmp;
    ld.global.u16 %h0, [%rd_ptr];
    cvt.f32.bf16 %f_v, %h0;
    bra UPD_ACC;
LOAD_V_CUR:
    mov.u64 %rd_sm, sm_vcur;
    add.u64 %rd_ptr, %rd_sm, %rd_off;
    ld.shared.f32 %f_v, [%rd_ptr];
UPD_ACC:
    mov.u64 %rd_sm, sm_acc;
    add.u64 %rd_ptr, %rd_sm, %rd_off;
    ld.shared.f32 %f_acc, [%rd_ptr];
    mul.rn.f32 %f_acc, %f_acc, %f_al;
    fma.rn.f32 %f_acc, %f_p, %f_v, %f_acc;
    st.shared.f32 [%rd_ptr], %f_acc;

NEXT_T:
    bar.sync 0;
    add.u32 %r_t, %r_t, 1;
    bra LOOP_T;
END_T:
    setp.eq.u32 %p_t0, %r_tid, 0;
    @!%p_t0 bra WAIT_INV;
    div.rn.f32 %f_inv, 0f3F800000, %f_l;
    st.shared.f32 [sm_sc+0], %f_inv;
WAIT_INV:
    bar.sync 0;
    @!%p_dh bra DONE;
    ld.shared.f32 %f_inv, [sm_sc+0];
    mov.u64 %rd_sm, sm_acc;
    mul.wide.u32 %rd_off, %r_tid, 4;
    add.u64 %rd_ptr, %rd_sm, %rd_off;
    ld.shared.f32 %f_acc, [%rd_ptr];
    mul.rn.f32 %f_acc, %f_acc, %f_inv;
    cvt.rn.bf16.f32 %h0, %f_acc;

    mul.lo.u32 %r_idx, %r_h, %r_Dh;
    add.u32 %r_idx, %r_idx, %r_tid;
    mul.wide.u32 %rd_off, %r_idx, 2;
    ld.param.u64 %rd_out, [p_out];
    add.u64 %rd_ptr, %rd_out, %rd_off;
    st.global.u16 [%rd_ptr], %h0;
DONE:
    ret;
}}
"""
    return kname, ptx


def d2_mla_kv_attn_bf16_ptx(target: str) -> tuple[str, str]:
    """Emit zero-spill single-token 3:1 RoPE:NoPE causal ``looped_mla`` latent decode attention."""
    tgt = str(target).strip()
    ver = _ptx_version(tgt)
    kname = "d2_mla_kv_attn_bf16"
    red_dot = "\n".join(
        emit_cta_reduce_sum_256(
            "%f_dot",
            "sm_dot",
            lane_reg="%r_lane",
            warp_reg="%r_warp",
            tmp_f32="%f_sh",
            tmp_u64="%rd_tmp",
            ptr_u64="%rd_sm",
            pred_reg="%p_l0",
            label="AFTER_D2_MLA_DOT",
        )
    )
    ptx = f"""
.version {ver}
.target {tgt}
.address_size 64

.visible .entry {kname}(
    .param .u64 p_qn,
    .param .u64 p_qp,
    .param .u64 p_ckv,
    .param .u64 p_kpe,
    .param .u64 p_ckv_cache,
    .param .u64 p_kpe_cache,
    .param .u64 p_cur_ckv,
    .param .u64 p_cur_kpe,
    .param .u64 p_rope,
    .param .u64 p_pos,
    .param .u64 p_out,
    .param .u32 p_layer,
    .param .u32 p_Dl,
    .param .u32 p_Dr,
    .param .u32 p_max_pos,
    .param .u32 p_use_rope,
    .param .f32 p_scale
)
.maxntid 256, 1, 1
{{
    .shared .align 4 .f32 sm_acc[512];
    .shared .align 4 .f32 sm_qpe[128];
    .shared .align 4 .f32 sm_kpe[128];
    .shared .align 4 .f32 sm_dot[8];
    .shared .align 4 .f32 sm_sc[2];

    .reg .pred %p_dl, %p_dr, %p_half, %p_rope, %p_h0, %p_tloop, %p_is_cur, %p_t0, %p_first, %p_l0, %p_clamp;
    .reg .b16 %h0, %h1;
    .reg .u32 %r_h, %r_tid, %r_lane, %r_warp, %r_layer, %r_Dl, %r_Dr, %r_half, %r_d;
    .reg .u32 %r_pos, %r_maxp, %r_m1, %r_use_r, %r_t;
    .reg .u64 %rd_qn, %rd_qp, %rd_ckv, %rd_kpe, %rd_cc, %rd_kc, %rd_curc, %rd_curk, %rd_rp, %rd_pos, %rd_out;
    .reg .u64 %rd_qn_row, %rd_cbase, %rd_kbase, %rd_off, %rd_ptr, %rd_tmp, %rd_sm;
    .reg .f32 %f_x0, %f_x1, %f_c, %f_s, %f_y0, %f_y1, %f_t0, %f_q, %f_k, %f_v, %f_dot, %f_sh;
    .reg .f32 %f_scale, %f_sc, %f_m, %f_mnew, %f_l, %f_al, %f_p, %f_z, %f_acc, %f_inv;

    mov.u32 %r_h, %ctaid.x;
    mov.u32 %r_tid, %tid.x;
    and.b32 %r_lane, %r_tid, 31;
    shr.u32 %r_warp, %r_tid, 5;

    ld.param.u32 %r_layer, [p_layer];
    ld.param.u32 %r_Dl, [p_Dl];
    ld.param.u32 %r_Dr, [p_Dr];
    ld.param.u32 %r_maxp, [p_max_pos];
    ld.param.u32 %r_use_r, [p_use_rope];
    ld.param.f32 %f_scale, [p_scale];
    shr.u32 %r_half, %r_Dr, 1;
    setp.eq.u32 %p_h0, %r_h, 0;
    setp.ne.u32 %p_rope, %r_use_r, 0;

    ld.param.u64 %rd_pos, [p_pos];
    ld.global.u32 %r_pos, [%rd_pos];
    sub.u32 %r_m1, %r_maxp, 1;
    setp.ge.u32 %p_clamp, %r_pos, %r_maxp;
    @%p_clamp mov.u32 %r_pos, %r_m1;

    ld.param.u64 %rd_qn, [p_qn];
    ld.param.u64 %rd_qp, [p_qp];
    ld.param.u64 %rd_ckv, [p_ckv];
    ld.param.u64 %rd_kpe, [p_kpe];
    ld.param.u64 %rd_curc, [p_cur_ckv];
    ld.param.u64 %rd_curk, [p_cur_kpe];
    ld.param.u64 %rd_rp, [p_rope];

    // Zero sm_acc[0..Dl-1] and save cur_ckv[layer, 0..Dl-1] from head 0
    mov.u32 %r_d, %r_tid;
L_INIT_DL:
    setp.lt.u32 %p_dl, %r_d, %r_Dl;
    @!%p_dl bra INIT_PE;
    mov.u64 %rd_sm, sm_acc;
    mul.wide.u32 %rd_off, %r_d, 4;
    add.u64 %rd_ptr, %rd_sm, %rd_off;
    st.shared.f32 [%rd_ptr], 0f00000000;
    @!%p_h0 bra NEXT_IDL;
    mul.wide.u32 %rd_off, %r_d, 2;
    add.u64 %rd_ptr, %rd_ckv, %rd_off;
    ld.global.u16 %h0, [%rd_ptr];
    mul.wide.u32 %rd_off, %r_layer, %r_Dl;
    cvt.u64.u32 %rd_tmp, %r_d;
    add.u64 %rd_off, %rd_off, %rd_tmp;
    shl.b64 %rd_off, %rd_off, 1;
    add.u64 %rd_ptr, %rd_curc, %rd_off;
    st.global.u16 [%rd_ptr], %h0;
NEXT_IDL:
    add.u32 %r_d, %r_d, 256;
    bra L_INIT_DL;

INIT_PE:
    setp.lt.u32 %p_half, %r_tid, %r_half;
    @!%p_half bra PREP_LOOP;
    mov.f32 %f_c, 0f3F800000;
    mov.f32 %f_s, 0f00000000;
    @!%p_rope bra ROT_PE;
    mul.wide.u32 %rd_off, %r_pos, %r_Dr;
    cvt.u64.u32 %rd_tmp, %r_tid;
    add.u64 %rd_off, %rd_off, %rd_tmp;
    shl.b64 %rd_off, %rd_off, 2;
    add.u64 %rd_ptr, %rd_rp, %rd_off;
    ld.global.f32 %f_c, [%rd_ptr];
    mul.wide.u32 %rd_tmp, %r_half, 4;
    add.u64 %rd_ptr, %rd_ptr, %rd_tmp;
    ld.global.f32 %f_s, [%rd_ptr];

ROT_PE:
    mul.wide.u32 %rd_off, %r_h, %r_Dr;
    cvt.u64.u32 %rd_tmp, %r_tid;
    add.u64 %rd_off, %rd_off, %rd_tmp;
    shl.b64 %rd_off, %rd_off, 1;
    add.u64 %rd_ptr, %rd_qp, %rd_off;
    ld.global.u16 %h0, [%rd_ptr];
    cvt.f32.bf16 %f_x0, %h0;
    mul.wide.u32 %rd_tmp, %r_half, 2;
    add.u64 %rd_ptr, %rd_ptr, %rd_tmp;
    ld.global.u16 %h1, [%rd_ptr];
    cvt.f32.bf16 %f_x1, %h1;

    mul.rn.f32 %f_t0, %f_x1, %f_s;
    neg.f32 %f_t0, %f_t0;
    fma.rn.f32 %f_y0, %f_x0, %f_c, %f_t0;
    mul.rn.f32 %f_t0, %f_x1, %f_c;
    fma.rn.f32 %f_y1, %f_x0, %f_s, %f_t0;

    mov.u64 %rd_sm, sm_qpe;
    mul.wide.u32 %rd_off, %r_tid, 4;
    add.u64 %rd_ptr, %rd_sm, %rd_off;
    st.shared.f32 [%rd_ptr], %f_y0;
    mul.wide.u32 %rd_tmp, %r_half, 4;
    add.u64 %rd_ptr, %rd_ptr, %rd_tmp;
    st.shared.f32 [%rd_ptr], %f_y1;

    mul.wide.u32 %rd_off, %r_tid, 2;
    add.u64 %rd_ptr, %rd_kpe, %rd_off;
    ld.global.u16 %h0, [%rd_ptr];
    cvt.f32.bf16 %f_x0, %h0;
    mul.wide.u32 %rd_tmp, %r_half, 2;
    add.u64 %rd_ptr, %rd_ptr, %rd_tmp;
    ld.global.u16 %h1, [%rd_ptr];
    cvt.f32.bf16 %f_x1, %h1;

    mul.rn.f32 %f_t0, %f_x1, %f_s;
    neg.f32 %f_t0, %f_t0;
    fma.rn.f32 %f_y0, %f_x0, %f_c, %f_t0;
    mul.rn.f32 %f_t0, %f_x1, %f_c;
    fma.rn.f32 %f_y1, %f_x0, %f_s, %f_t0;
    cvt.rn.bf16.f32 %h0, %f_y0;
    cvt.rn.bf16.f32 %h1, %f_y1;
    cvt.f32.bf16 %f_y0, %h0;
    cvt.f32.bf16 %f_y1, %h1;

    mov.u64 %rd_sm, sm_kpe;
    mul.wide.u32 %rd_off, %r_tid, 4;
    add.u64 %rd_ptr, %rd_sm, %rd_off;
    st.shared.f32 [%rd_ptr], %f_y0;
    mul.wide.u32 %rd_tmp, %r_half, 4;
    add.u64 %rd_ptr, %rd_ptr, %rd_tmp;
    st.shared.f32 [%rd_ptr], %f_y1;

    @!%p_h0 bra PREP_LOOP;
    mul.wide.u32 %rd_off, %r_layer, %r_Dr;
    cvt.u64.u32 %rd_tmp, %r_tid;
    add.u64 %rd_off, %rd_off, %rd_tmp;
    shl.b64 %rd_off, %rd_off, 1;
    add.u64 %rd_ptr, %rd_curk, %rd_off;
    st.global.u16 [%rd_ptr], %h0;
    mul.wide.u32 %rd_tmp, %r_half, 2;
    add.u64 %rd_ptr, %rd_ptr, %rd_tmp;
    st.global.u16 [%rd_ptr], %h1;

PREP_LOOP:
    bar.sync 0;
    mul.wide.u32 %rd_off, %r_h, %r_Dl;
    shl.b64 %rd_off, %rd_off, 1;
    add.u64 %rd_qn_row, %rd_qn, %rd_off;

    ld.param.u64 %rd_cc, [p_ckv_cache];
    ld.param.u64 %rd_kc, [p_kpe_cache];
    mul.wide.u32 %rd_off, %r_layer, %r_maxp;
    mul.wide.u32 %rd_tmp, %r_Dl, 2;
    mul.lo.u64 %rd_tmp, %rd_off, %rd_tmp;
    add.u64 %rd_cbase, %rd_cc, %rd_tmp;
    mul.wide.u32 %rd_tmp, %r_Dr, 2;
    mul.lo.u64 %rd_tmp, %rd_off, %rd_tmp;
    add.u64 %rd_kbase, %rd_kc, %rd_tmp;

    mov.f32 %f_m, 0f00000000;
    mov.f32 %f_l, 0f00000000;
    mov.u32 %r_t, 0;
LOOP_T:
    setp.le.u32 %p_tloop, %r_t, %r_pos;
    @!%p_tloop bra END_T;
    setp.eq.u32 %p_is_cur, %r_t, %r_pos;

    mov.f32 %f_dot, 0f00000000;
    mov.u32 %r_d, %r_tid;
L_DOT_DL:
    setp.lt.u32 %p_dl, %r_d, %r_Dl;
    @!%p_dl bra L_DOT_DR;
    mul.wide.u32 %rd_off, %r_d, 2;
    add.u64 %rd_ptr, %rd_qn_row, %rd_off;
    ld.global.u16 %h0, [%rd_ptr];
    cvt.f32.bf16 %f_q, %h0;
    @%p_is_cur bra LD_CKV_CUR;
    mul.wide.u32 %rd_tmp, %r_t, %r_Dl;
    cvt.u64.u32 %rd_sm, %r_d;
    add.u64 %rd_tmp, %rd_tmp, %rd_sm;
    shl.b64 %rd_tmp, %rd_tmp, 1;
    add.u64 %rd_ptr, %rd_cbase, %rd_tmp;
    ld.global.u16 %h0, [%rd_ptr];
    bra GOT_CKV;
LD_CKV_CUR:
    add.u64 %rd_ptr, %rd_ckv, %rd_off;
    ld.global.u16 %h0, [%rd_ptr];
GOT_CKV:
    cvt.f32.bf16 %f_k, %h0;
    fma.rn.f32 %f_dot, %f_q, %f_k, %f_dot;
    add.u32 %r_d, %r_d, 256;
    bra L_DOT_DL;

L_DOT_DR:
    setp.lt.u32 %p_dr, %r_tid, %r_Dr;
    @!%p_dr bra DO_RED;
    mov.u64 %rd_sm, sm_qpe;
    mul.wide.u32 %rd_off, %r_tid, 4;
    add.u64 %rd_ptr, %rd_sm, %rd_off;
    ld.shared.f32 %f_q, [%rd_ptr];
    @%p_is_cur bra LD_KPE_CUR;
    mul.wide.u32 %rd_tmp, %r_t, %r_Dr;
    cvt.u64.u32 %rd_sm, %r_tid;
    add.u64 %rd_tmp, %rd_tmp, %rd_sm;
    shl.b64 %rd_tmp, %rd_tmp, 1;
    add.u64 %rd_ptr, %rd_kbase, %rd_tmp;
    ld.global.u16 %h0, [%rd_ptr];
    cvt.f32.bf16 %f_k, %h0;
    bra FMA_PE;
LD_KPE_CUR:
    mov.u64 %rd_sm, sm_kpe;
    add.u64 %rd_ptr, %rd_sm, %rd_off;
    ld.shared.f32 %f_k, [%rd_ptr];
FMA_PE:
    fma.rn.f32 %f_dot, %f_q, %f_k, %f_dot;

DO_RED:
{red_dot}

    setp.eq.u32 %p_t0, %r_tid, 0;
    @!%p_t0 bra WAIT_SC;
    mul.rn.f32 %f_sc, %f_dot, %f_scale;
    setp.eq.u32 %p_first, %r_t, 0;
    @%p_first bra FIRST_T;
    max.f32 %f_mnew, %f_m, %f_sc;
    sub.f32 %f_z, %f_m, %f_mnew;
    max.f32 %f_z, %f_z, {_CLAMP_EXP_LO_HEX};
    min.f32 %f_z, %f_z, {_CLAMP_EXP_HI_HEX};
    mul.rn.f32 %f_z, %f_z, {_LOG2E_HEX};
    ex2.approx.f32 %f_al, %f_z;
    sub.f32 %f_z, %f_sc, %f_mnew;
    max.f32 %f_z, %f_z, {_CLAMP_EXP_LO_HEX};
    min.f32 %f_z, %f_z, {_CLAMP_EXP_HI_HEX};
    mul.rn.f32 %f_z, %f_z, {_LOG2E_HEX};
    ex2.approx.f32 %f_p, %f_z;
    fma.rn.f32 %f_l, %f_l, %f_al, %f_p;
    mov.f32 %f_m, %f_mnew;
    bra ST_SC;
FIRST_T:
    mov.f32 %f_m, %f_sc;
    mov.f32 %f_al, 0f00000000;
    mov.f32 %f_p, 0f3F800000;
    mov.f32 %f_l, 0f3F800000;
ST_SC:
    st.shared.f32 [sm_sc+0], %f_al;
    st.shared.f32 [sm_sc+4], %f_p;

WAIT_SC:
    bar.sync 0;
    ld.shared.f32 %f_al, [sm_sc+0];
    ld.shared.f32 %f_p, [sm_sc+4];
    mov.u32 %r_d, %r_tid;
L_ACC_DL:
    setp.lt.u32 %p_dl, %r_d, %r_Dl;
    @!%p_dl bra NEXT_T;
    @%p_is_cur bra LD_VC_CUR;
    mul.wide.u32 %rd_tmp, %r_t, %r_Dl;
    cvt.u64.u32 %rd_sm, %r_d;
    add.u64 %rd_tmp, %rd_tmp, %rd_sm;
    shl.b64 %rd_tmp, %rd_tmp, 1;
    add.u64 %rd_ptr, %rd_cbase, %rd_tmp;
    ld.global.u16 %h0, [%rd_ptr];
    bra UPD_MLA;
LD_VC_CUR:
    mul.wide.u32 %rd_off, %r_d, 2;
    add.u64 %rd_ptr, %rd_ckv, %rd_off;
    ld.global.u16 %h0, [%rd_ptr];
UPD_MLA:
    cvt.f32.bf16 %f_v, %h0;
    mov.u64 %rd_sm, sm_acc;
    mul.wide.u32 %rd_off, %r_d, 4;
    add.u64 %rd_ptr, %rd_sm, %rd_off;
    ld.shared.f32 %f_acc, [%rd_ptr];
    mul.rn.f32 %f_acc, %f_acc, %f_al;
    fma.rn.f32 %f_acc, %f_p, %f_v, %f_acc;
    st.shared.f32 [%rd_ptr], %f_acc;
    add.u32 %r_d, %r_d, 256;
    bra L_ACC_DL;

NEXT_T:
    bar.sync 0;
    add.u32 %r_t, %r_t, 1;
    bra LOOP_T;
END_T:
    setp.eq.u32 %p_t0, %r_tid, 0;
    @!%p_t0 bra WAIT_INV;
    div.rn.f32 %f_inv, 0f3F800000, %f_l;
    st.shared.f32 [sm_sc+0], %f_inv;
WAIT_INV:
    bar.sync 0;
    ld.shared.f32 %f_inv, [sm_sc+0];
    ld.param.u64 %rd_out, [p_out];
    mov.u32 %r_d, %r_tid;
L_OUT_DL:
    setp.lt.u32 %p_dl, %r_d, %r_Dl;
    @!%p_dl bra DONE;
    mov.u64 %rd_sm, sm_acc;
    mul.wide.u32 %rd_off, %r_d, 4;
    add.u64 %rd_ptr, %rd_sm, %rd_off;
    ld.shared.f32 %f_acc, [%rd_ptr];
    mul.rn.f32 %f_acc, %f_acc, %f_inv;
    cvt.rn.bf16.f32 %h0, %f_acc;
    mul.wide.u32 %rd_off, %r_h, %r_Dl;
    cvt.u64.u32 %rd_tmp, %r_d;
    add.u64 %rd_off, %rd_off, %rd_tmp;
    shl.b64 %rd_off, %rd_off, 1;
    add.u64 %rd_ptr, %rd_out, %rd_off;
    st.global.u16 [%rd_ptr], %h0;
    add.u32 %r_d, %r_d, 256;
    bra L_OUT_DL;
DONE:
    ret;
}}
"""
    return kname, ptx


def d2_commit_kv_bf16_ptx(target: str) -> tuple[str, str]:
    """Emit zero-spill 1-CTA terminal KV commit (shared_terminal OR looped_mla) + ``main_pos++``."""
    tgt = str(target).strip()
    ver = _ptx_version(tgt)
    kname = "d2_commit_kv_bf16"
    ptx = f"""
.version {ver}
.target {tgt}
.address_size 64

.visible .entry {kname}(
    .param .u64 p_cur_a,
    .param .u64 p_cur_b,
    .param .u64 p_cache_a,
    .param .u64 p_cache_b,
    .param .u64 p_main_pos,
    .param .u64 p_loop_step,
    .param .u64 p_chunk_depth,
    .param .u32 p_L,
    .param .u32 p_wa,
    .param .u32 p_wb,
    .param .u32 p_max_pos
)
.maxntid 256, 1, 1
{{
    .reg .pred %p_oob, %p_la, %p_lb, %p_t0, %p_has_tr;
    .reg .b16 %h_v;
    .reg .u32 %r_tid, %r_pos, %r_maxp, %r_L, %r_wa, %r_wb, %r_ta, %r_tb, %r_i, %r_li, %r_c, %r_st;
    .reg .u64 %rd_ca, %rd_cb, %rd_ka, %rd_kb, %rd_pos, %rd_step, %rd_tr, %rd_off, %rd_dst, %rd_ptr;

    mov.u32 %r_tid, %tid.x;
    ld.param.u64 %rd_pos, [p_main_pos];
    ld.global.u32 %r_pos, [%rd_pos];
    ld.param.u32 %r_maxp, [p_max_pos];
    setp.ge.u32 %p_oob, %r_pos, %r_maxp;
    @%p_oob bra DONE;

    ld.param.u32 %r_L, [p_L];
    ld.param.u32 %r_wa, [p_wa];
    ld.param.u32 %r_wb, [p_wb];
    ld.param.u64 %rd_ca, [p_cur_a];
    ld.param.u64 %rd_cb, [p_cur_b];
    ld.param.u64 %rd_ka, [p_cache_a];
    ld.param.u64 %rd_kb, [p_cache_b];

    mul.lo.u32 %r_ta, %r_L, %r_wa;
    mov.u32 %r_i, %r_tid;
LOOP_A:
    setp.lt.u32 %p_la, %r_i, %r_ta;
    @!%p_la bra START_B;
    div.u32 %r_li, %r_i, %r_wa;
    rem.u32 %r_c, %r_i, %r_wa;
    mul.wide.u32 %rd_off, %r_i, 2;
    add.u64 %rd_ptr, %rd_ca, %rd_off;
    ld.global.u16 %h_v, [%rd_ptr];
    mul.lo.u32 %r_st, %r_li, %r_maxp;
    add.u32 %r_st, %r_st, %r_pos;
    mul.wide.u32 %rd_dst, %r_st, %r_wa;
    cvt.u64.u32 %rd_off, %r_c;
    add.u64 %rd_dst, %rd_dst, %rd_off;
    shl.b64 %rd_dst, %rd_dst, 1;
    add.u64 %rd_ptr, %rd_ka, %rd_dst;
    st.global.u16 [%rd_ptr], %h_v;
    add.u32 %r_i, %r_i, 256;
    bra LOOP_A;

START_B:
    mul.lo.u32 %r_tb, %r_L, %r_wb;
    mov.u32 %r_i, %r_tid;
LOOP_B:
    setp.lt.u32 %p_lb, %r_i, %r_tb;
    @!%p_lb bra FINISH;
    div.u32 %r_li, %r_i, %r_wb;
    rem.u32 %r_c, %r_i, %r_wb;
    mul.wide.u32 %rd_off, %r_i, 2;
    add.u64 %rd_ptr, %rd_cb, %rd_off;
    ld.global.u16 %h_v, [%rd_ptr];
    mul.lo.u32 %r_st, %r_li, %r_maxp;
    add.u32 %r_st, %r_st, %r_pos;
    mul.wide.u32 %rd_dst, %r_st, %r_wb;
    cvt.u64.u32 %rd_off, %r_c;
    add.u64 %rd_dst, %rd_dst, %rd_off;
    shl.b64 %rd_dst, %rd_dst, 1;
    add.u64 %rd_ptr, %rd_kb, %rd_dst;
    st.global.u16 [%rd_ptr], %h_v;
    add.u32 %r_i, %r_i, 256;
    bra LOOP_B;

FINISH:
    bar.sync 0;
    setp.eq.u32 %p_t0, %r_tid, 0;
    @!%p_t0 bra DONE;
    ld.param.u64 %rd_tr, [p_chunk_depth];
    setp.ne.u64 %p_has_tr, %rd_tr, 0;
    @!%p_has_tr bra INC_POS;
    ld.param.u64 %rd_step, [p_loop_step];
    ld.global.u32 %r_st, [%rd_step];
    mul.wide.u32 %rd_off, %r_pos, 4;
    add.u64 %rd_ptr, %rd_tr, %rd_off;
    st.global.u32 [%rd_ptr], %r_st;
INC_POS:
    add.u32 %r_pos, %r_pos, 1;
    st.global.u32 [%rd_pos], %r_pos;
DONE:
    ret;
}}
"""
    return kname, ptx


def d2_halt_check_bf16_ptx(target: str) -> tuple[str, str]:
    """Emit zero-spill unified 1-CTA deterministic halting kernel (``0=fixed, 1=convergence, 2=ouro``)."""
    tgt = str(target).strip()
    ver = _ptx_version(tgt)
    kname = "d2_halt_check_bf16"
    r_a = "\n".join(emit_cta_reduce_sum_256("%f_acc1", "sm_a", label="AFTER_D2H_A"))
    r_b = "\n".join(emit_cta_reduce_sum_256("%f_acc2", "sm_b", label="AFTER_D2H_B"))
    ptx = f"""
.version {ver}
.target {tgt}
.address_size 64

.visible .entry {kname}(
    .param .u64 p_hcur,
    .param .u64 p_hprev,
    .param .u64 p_wgate,
    .param .u64 p_cum,
    .param .u64 p_flag,
    .param .u64 p_metric,
    .param .u32 p_D,
    .param .u32 p_mode,
    .param .f32 p_p1,
    .param .f32 p_p2
)
.maxntid 256, 1, 1
{{
    .shared .align 4 .f32 sm_a[8];
    .shared .align 4 .f32 sm_b[8];
    .reg .pred %p_m0, %p_m1, %p_loop, %p_l0, %p_t0, %p_cont, %p_has_m;
    .reg .b16 %h_c, %h_p;
    .reg .u32 %r_tid, %lane, %warp, %r_D, %r_mode, %r_i, %r_flag;
    .reg .u64 %rd_c, %rd_p, %rd_wg, %rd_cum, %rd_flag, %rd_m, %rd_off, %rd_ptr, %tmp_rd0, %p_off;
    .reg .f32 %f_c, %f_p, %f_d, %f_w, %f_acc1, %f_acc2, %sh, %f_p1, %f_p2;
    .reg .f32 %f_den, %f_val, %f_z, %f_e, %f_prob, %f_cdf, %f_rem;

    mov.u32 %r_tid, %tid.x;
    and.b32 %lane, %r_tid, 31;
    shr.u32 %warp, %r_tid, 5;
    ld.param.u32 %r_mode, [p_mode];
    ld.param.u64 %rd_flag, [p_flag];

    setp.eq.u32 %p_m0, %r_mode, 0;
    @!%p_m0 bra CHECK_M1;
    setp.eq.u32 %p_t0, %r_tid, 0;
    @%p_t0 st.global.s32 [%rd_flag], 1;
    ret;

CHECK_M1:
    ld.param.u64 %rd_c, [p_hcur];
    ld.param.u32 %r_D, [p_D];
    ld.param.f32 %f_p1, [p_p1];
    ld.param.f32 %f_p2, [p_p2];
    mov.f32 %f_acc1, 0f00000000;
    mov.f32 %f_acc2, 0f00000000;

    setp.eq.u32 %p_m1, %r_mode, 1;
    @!%p_m1 bra MODE_OURO;

    // Mode 1: Fixed-point relative delta convergence
    ld.param.u64 %rd_p, [p_hprev];
    mov.u32 %r_i, %r_tid;
L_CONV:
    setp.lt.u32 %p_loop, %r_i, %r_D;
    @!%p_loop bra CONV_RED;
    mul.wide.u32 %rd_off, %r_i, 2;
    add.u64 %rd_ptr, %rd_c, %rd_off;
    ld.global.u16 %h_c, [%rd_ptr];
    cvt.f32.bf16 %f_c, %h_c;
    add.u64 %rd_ptr, %rd_p, %rd_off;
    ld.global.u16 %h_p, [%rd_ptr];
    cvt.f32.bf16 %f_p, %h_p;
    sub.f32 %f_d, %f_c, %f_p;
    fma.rn.f32 %f_acc1, %f_d, %f_d, %f_acc1;
    fma.rn.f32 %f_acc2, %f_c, %f_c, %f_acc2;
    add.u32 %r_i, %r_i, 256;
    bra L_CONV;

MODE_OURO:
    // Mode 2: Ouro cumulative survival halting gate
    ld.param.u64 %rd_wg, [p_wgate];
    mov.u32 %r_i, %r_tid;
L_OURO:
    setp.lt.u32 %p_loop, %r_i, %r_D;
    @!%p_loop bra CONV_RED;
    mul.wide.u32 %rd_off, %r_i, 2;
    add.u64 %rd_ptr, %rd_c, %rd_off;
    ld.global.u16 %h_c, [%rd_ptr];
    cvt.f32.bf16 %f_c, %h_c;
    mul.wide.u32 %rd_off, %r_i, 4;
    add.u64 %rd_ptr, %rd_wg, %rd_off;
    ld.global.f32 %f_w, [%rd_ptr];
    fma.rn.f32 %f_acc1, %f_c, %f_w, %f_acc1;
    add.u32 %r_i, %r_i, 256;
    bra L_OURO;

CONV_RED:
{r_a}
{r_b}
    setp.eq.u32 %p_t0, %r_tid, 0;
    @!%p_t0 bra DONE;
    ld.param.u64 %rd_m, [p_metric];
    setp.ne.u64 %p_has_m, %rd_m, 0;

    @!%p_m1 bra EVAL_OURO;
    add.f32 %f_den, %f_acc2, %f_p2;
    div.rn.f32 %f_val, %f_acc1, %f_den;
    @%p_has_m st.global.f32 [%rd_m], %f_val;
    setp.gt.f32 %p_cont, %f_val, %f_p1;
    selp.u32 %r_flag, 1, 0, %p_cont;
    st.global.s32 [%rd_flag], %r_flag;
    bra DONE;

EVAL_OURO:
    add.f32 %f_z, %f_acc1, %f_p1;
    neg.f32 %f_z, %f_z;
    max.f32 %f_z, %f_z, {_CLAMP_EXP_LO_HEX};
    min.f32 %f_z, %f_z, {_CLAMP_EXP_HI_HEX};
    mul.rn.f32 %f_z, %f_z, {_LOG2E_HEX};
    ex2.approx.f32 %f_e, %f_z;
    add.f32 %f_e, %f_e, 0f3F800000;
    div.rn.f32 %f_prob, 0f3F800000, %f_e;

    ld.param.u64 %rd_cum, [p_cum];
    ld.global.f32 %f_cdf, [%rd_cum];
    sub.f32 %f_rem, 0f3F800000, %f_cdf;
    fma.rn.f32 %f_cdf, %f_rem, %f_prob, %f_cdf;
    st.global.f32 [%rd_cum], %f_cdf;
    @%p_has_m st.global.f32 [%rd_m], %f_cdf;
    setp.lt.f32 %p_cont, %f_cdf, %f_p2;
    selp.u32 %r_flag, 1, 0, %p_cont;
    st.global.s32 [%rd_flag], %r_flag;
DONE:
    ret;
}}
"""
    return kname, ptx


def d2_record_step_out_ptx(target: str) -> tuple[str, str]:
    """Emit zero-spill 1-CTA zero-sync per-byte trace & logits logger at end of final stage."""
    tgt = str(target).strip()
    ver = _ptx_version(tgt)
    kname = "d2_record_step_out"
    ptx = f"""
.version {ver}
.target {tgt}
.address_size 64

.visible .entry {kname}(
    .param .u64 p_logits,
    .param .u64 p_logits_tr,
    .param .u64 p_step0,
    .param .u64 p_b0,
    .param .u64 p_b1,
    .param .u64 p_loop_step,
    .param .u64 p_b0_tr,
    .param .u64 p_b1_tr,
    .param .u64 p_it_tr,
    .param .u32 p_V,
    .param .u32 p_max_seq
)
.maxntid 256, 1, 1
{{
    .reg .pred %p_lo, %p_hi, %p_has_lt, %p_vl, %p_t0, %p_has_b1, %p_b0nz, %p_b1eff;
    .reg .s32 %s_pos, %s_maxs, %s_b0, %s_b1, %s_it;
    .reg .u32 %r_tid, %r_V, %r_c, %r_pos;
    .reg .u64 %rd_lg, %rd_lt, %rd_p, %rd_off, %rd_ptr, %rd_row;
    .reg .f32 %f_v;

    mov.u32 %r_tid, %tid.x;
    ld.param.u64 %rd_p, [p_step0];
    ld.global.s32 %s_pos, [%rd_p];
    sub.s32 %s_pos, %s_pos, 1;
    ld.param.u32 %s_maxs, [p_max_seq];
    setp.lt.s32 %p_lo, %s_pos, 0;
    setp.ge.s32 %p_hi, %s_pos, %s_maxs;
    @%p_lo bra DONE;
    @%p_hi bra DONE;
    mov.b32 %r_pos, %s_pos;

    ld.param.u64 %rd_lt, [p_logits_tr];
    setp.ne.u64 %p_has_lt, %rd_lt, 0;
    @!%p_has_lt bra LOG_META;
    ld.param.u64 %rd_lg, [p_logits];
    ld.param.u32 %r_V, [p_V];
    mul.wide.u32 %rd_row, %r_pos, %r_V;
    shl.b64 %rd_row, %rd_row, 2;
    add.u64 %rd_lt, %rd_lt, %rd_row;

    mov.u32 %r_c, %r_tid;
L_CP:
    setp.lt.u32 %p_vl, %r_c, %r_V;
    @!%p_vl bra LOG_META;
    mul.wide.u32 %rd_off, %r_c, 4;
    add.u64 %rd_ptr, %rd_lg, %rd_off;
    ld.global.f32 %f_v, [%rd_ptr];
    add.u64 %rd_ptr, %rd_lt, %rd_off;
    st.global.f32 [%rd_ptr], %f_v;
    add.u32 %r_c, %r_c, 256;
    bra L_CP;

LOG_META:
    setp.eq.u32 %p_t0, %r_tid, 0;
    @!%p_t0 bra DONE;
    mul.wide.u32 %rd_off, %r_pos, 4;

    ld.param.u64 %rd_p, [p_b0];
    ld.global.s32 %s_b0, [%rd_p];
    ld.param.u64 %rd_p, [p_b0_tr];
    add.u64 %rd_ptr, %rd_p, %rd_off;
    st.global.s32 [%rd_ptr], %s_b0;

    mov.s32 %s_b1, 0;
    ld.param.u64 %rd_p, [p_b1];
    setp.ne.u64 %p_has_b1, %rd_p, 0;
    setp.ne.s32 %p_b0nz, %s_b0, 0;
    and.pred %p_b1eff, %p_has_b1, %p_b0nz;
    @%p_b1eff ld.global.s32 %s_b1, [%rd_p];
    ld.param.u64 %rd_p, [p_b1_tr];
    add.u64 %rd_ptr, %rd_p, %rd_off;
    st.global.s32 [%rd_ptr], %s_b1;

    ld.param.u64 %rd_p, [p_loop_step];
    ld.global.s32 %s_it, [%rd_p];
    ld.param.u64 %rd_p, [p_it_tr];
    add.u64 %rd_ptr, %rd_p, %rd_off;
    st.global.s32 [%rd_ptr], %s_it;
DONE:
    ret;
}}
"""
    return kname, ptx


def d2_split2_bf16_ptx(target: str) -> tuple[str, str]:
    """Emit zero-spill BF16 2-way split ``[1, d0+d1] -> ([1, d0], [1, d1])`` for ``split_dt_proj``."""
    tgt = str(target).strip()
    ver = _ptx_version(tgt)
    kname = "d2_split2_bf16"
    ptx = f"""
.version {ver}
.target {tgt}
.address_size 64

.visible .entry {kname}(
    .param .u64 p_src,
    .param .u64 p_o0,
    .param .u64 p_o1,
    .param .u32 p_d0,
    .param .u32 p_d1
)
.maxntid 256, 1, 1
{{
    .reg .pred %p_oob, %p_s0;
    .reg .b16 %h_v;
    .reg .u32 %r_bx, %r_tid, %r_c, %r_d0, %r_d1, %r_tot, %r_loc;
    .reg .u64 %rd_src, %rd_dst, %rd_off, %rd_ptr;

    mov.u32 %r_bx, %ctaid.x;
    mov.u32 %r_tid, %tid.x;
    mad.lo.u32 %r_c, %r_bx, 256, %r_tid;
    ld.param.u32 %r_d0, [p_d0];
    ld.param.u32 %r_d1, [p_d1];
    add.u32 %r_tot, %r_d0, %r_d1;
    setp.ge.u32 %p_oob, %r_c, %r_tot;
    @%p_oob bra DONE;

    mul.wide.u32 %rd_off, %r_c, 2;
    ld.param.u64 %rd_src, [p_src];
    add.u64 %rd_ptr, %rd_src, %rd_off;
    ld.global.u16 %h_v, [%rd_ptr];

    setp.lt.u32 %p_s0, %r_c, %r_d0;
    @%p_s0 bra WR0;
    sub.u32 %r_loc, %r_c, %r_d0;
    mul.wide.u32 %rd_off, %r_loc, 2;
    ld.param.u64 %rd_dst, [p_o1];
    add.u64 %rd_ptr, %rd_dst, %rd_off;
    st.global.u16 [%rd_ptr], %h_v;
    bra DONE;
WR0:
    mul.wide.u32 %rd_off, %r_c, 2;
    ld.param.u64 %rd_dst, [p_o0];
    add.u64 %rd_ptr, %rd_dst, %rd_off;
    st.global.u16 [%rd_ptr], %h_v;
DONE:
    ret;
}}
"""
    return kname, ptx


def d2_update_prev_chunk_len_ptx(target: str) -> tuple[str, str]:
    """Emit zero-spill 1-thread strictly causal ``prev_chunk_len`` tracker on chunk boundary."""
    tgt = str(target).strip()
    ver = _ptx_version(tgt)
    kname = "d2_update_prev_chunk_len"
    ptx = f"""
.version {ver}
.target {tgt}
.address_size 64

.visible .entry {kname}(
    .param .u64 p_bflag,
    .param .u64 p_step_after,
    .param .u64 p_last_start,
    .param .u64 p_prev_len,
    .param .f32 p_target_ratio
)
.maxntid 32, 1, 1
{{
    .reg .pred %p_t0, %p_emit, %p_has_prev;
    .reg .u32 %r_tid;
    .reg .s32 %s_b, %s_st, %s_cur, %s_last, %s_diff;
    .reg .u64 %rd_p;
    .reg .f32 %f_len, %f_nt;

    mov.u32 %r_tid, %tid.x;
    setp.eq.u32 %p_t0, %r_tid, 0;
    @!%p_t0 bra DONE;

    ld.param.u64 %rd_p, [p_bflag];
    ld.global.s32 %s_b, [%rd_p];
    setp.ne.s32 %p_emit, %s_b, 0;
    @!%p_emit bra DONE;

    ld.param.u64 %rd_p, [p_step_after];
    ld.global.s32 %s_st, [%rd_p];
    sub.s32 %s_cur, %s_st, 1;

    ld.param.u64 %rd_p, [p_last_start];
    ld.global.s32 %s_last, [%rd_p];
    setp.ge.s32 %p_has_prev, %s_last, 0;
    @%p_has_prev bra HAS_PREV;
    ld.param.f32 %f_len, [p_target_ratio];
    bra STORE_OUT;
HAS_PREV:
    sub.s32 %s_diff, %s_cur, %s_last;
    max.s32 %s_diff, %s_diff, 1;
    cvt.rn.f32.s32 %f_len, %s_diff;
STORE_OUT:
    st.global.s32 [%rd_p], %s_cur;
    ld.param.u64 %rd_p, [p_prev_len];
    st.global.f32 [%rd_p], %f_len;
DONE:
    ret;
}}
"""
    return kname, ptx


def d2_v3_halt_check_bf16_ptx(target: str) -> tuple[str, str]:
    """Emit zero-spill 1-CTA strictly causal v3 halting kernel (``3=ouro_deep_sup, 4=causal_pchunk_depth, 5=random_depth``)."""
    tgt = str(target).strip()
    ver = _ptx_version(tgt)
    kname = "d2_v3_halt_check_bf16"
    r_dot = "\n".join(emit_cta_reduce_sum_256("%f_acc", "sm_a", label="AFTER_D2V3_H"))
    ptx = f"""
.version {ver}
.target {tgt}
.address_size 64

.visible .entry {kname}(
    .param .u64 p_hcur,
    .param .u64 p_wgate,
    .param .u64 p_pchunk,
    .param .u64 p_prevlen,
    .param .u64 p_cum,
    .param .u64 p_flag,
    .param .u64 p_metric,
    .param .u32 p_D,
    .param .u32 p_mode,
    .param .u32 p_rmax,
    .param .u32 p_ractive,
    .param .f32 p_b_gate,
    .param .f32 p_w_p,
    .param .f32 p_w_l,
    .param .f32 p_thresh,
    .param .f32 p_ntgt,
    .param .f32 p_log1p_n,
    .param .f32 p_inv_denom,
    .param .f32 p_cp_w,
    .param .f32 p_cl_w
)
.maxntid 256, 1, 1
{{
    .shared .align 4 .f32 sm_a[8];
    .reg .pred %p_m3, %p_m4, %p_loop, %p_l0, %p_t0, %p_cont, %p_has_m, %p_has_rf;
    .reg .b16 %h_c;
    .reg .u32 %r_tid, %lane, %warp, %r_D, %r_mode, %r_i, %r_flag, %r_rmax, %r_ract;
    .reg .s32 %s_it, %s_tgt;
    .reg .u64 %rd_c, %rd_wg, %rd_pc, %rd_pl, %rd_cum, %rd_flag, %rd_m, %rd_off, %rd_ptr, %tmp_rd0, %p_off;
    .reg .f32 %f_c, %f_w, %f_acc, %sh, %f_z, %f_e, %f_prob, %f_cdf, %f_rem;
    .reg .f32 %f_bg, %f_wp, %f_wl, %f_thr, %f_nt, %f_logn, %f_invd, %f_cpw, %f_clw;
    .reg .f32 %f_pc, %f_pl, %f_lp, %f_pf, %f_lf, %f_sprob, %f_slen, %f_s, %f_rtgt, %f_it;

    mov.u32 %r_tid, %tid.x;
    and.b32 %lane, %r_tid, 31;
    shr.u32 %warp, %r_tid, 5;
    ld.param.u32 %r_mode, [p_mode];
    ld.param.u64 %rd_flag, [p_flag];
    ld.param.u64 %rd_cum, [p_cum];
    ld.param.u64 %rd_m, [p_metric];
    setp.ne.u64 %p_has_m, %rd_m, 0;

    setp.eq.u32 %p_m3, %r_mode, 3;
    @%p_m3 bra MODE_OURO_DS;

    // Modes 4 (causal_pchunk_depth) and 5 (random_depth): thread 0 evaluates iteration counter in p_cum
    setp.eq.u32 %p_t0, %r_tid, 0;
    @!%p_t0 bra DONE;
    ld.global.f32 %f_it, [%rd_cum];
    add.f32 %f_it, %f_it, 0f3F800000;
    st.global.f32 [%rd_cum], %f_it;
    cvt.rni.s32.f32 %s_it, %f_it;

    setp.eq.u32 %p_m4, %r_mode, 4;
    @!%p_m4 bra MODE_RAND;

    // Mode 4: causal_pchunk_depth (strictly causal p_chunk + prev_chunk_len)
    ld.param.u64 %rd_pc, [p_pchunk];
    ld.global.f32 %f_pc, [%rd_pc];
    sub.f32 %f_sprob, %f_pc, 0f3F000000;
    mul.f32 %f_sprob, %f_sprob, 0f40000000;
    max.f32 %f_sprob, %f_sprob, 0f00000000;
    min.f32 %f_sprob, %f_sprob, 0f3F800000;

    ld.param.u64 %rd_pl, [p_prevlen];
    ld.global.f32 %f_pl, [%rd_pl];
    max.f32 %f_pl, %f_pl, 0f3F800000;
    add.f32 %f_lp, %f_pl, 0f3F800000;
    lg2.approx.f32 %f_lp, %f_lp;
    mul.f32 %f_lp, %f_lp, {_LN2_HEX};
    ld.param.f32 %f_logn, [p_log1p_n];
    ld.param.f32 %f_invd, [p_inv_denom];
    sub.f32 %f_slen, %f_logn, %f_lp;
    mul.f32 %f_slen, %f_slen, %f_invd;
    fma.rn.f32 %f_slen, %f_slen, 0f3F000000, 0f3F000000;
    max.f32 %f_slen, %f_slen, 0f00000000;
    min.f32 %f_slen, %f_slen, 0f3F800000;

    ld.param.f32 %f_cpw, [p_cp_w];
    ld.param.f32 %f_clw, [p_cl_w];
    mul.f32 %f_s, %f_cpw, %f_sprob;
    fma.rn.f32 %f_s, %f_clw, %f_slen, %f_s;
    max.f32 %f_s, %f_s, 0f00000000;
    min.f32 %f_s, %f_s, 0f3F800000;

    ld.param.u32 %r_rmax, [p_rmax];
    sub.u32 %r_rmax, %r_rmax, 1;
    cvt.rn.f32.u32 %f_rtgt, %r_rmax;
    fma.rn.f32 %f_rtgt, %f_s, %f_rtgt, 0f3F800000;
    cvt.rni.s32.f32 %s_tgt, %f_rtgt;
    max.s32 %s_tgt, %s_tgt, 1;
    @%p_has_m st.global.f32 [%rd_m], %f_s;
    setp.lt.s32 %p_cont, %s_it, %s_tgt;
    selp.u32 %r_flag, 1, 0, %p_cont;
    st.global.s32 [%rd_flag], %r_flag;
    bra DONE;

MODE_RAND:
    // Mode 5: random_depth (halt once cur_iter >= r_active)
    ld.param.u32 %r_ract, [p_ractive];
    mov.b32 %s_tgt, %r_ract;
    max.s32 %s_tgt, %s_tgt, 1;
    @%p_has_m st.global.f32 [%rd_m], %f_it;
    setp.lt.s32 %p_cont, %s_it, %s_tgt;
    selp.u32 %r_flag, 1, 0, %p_cont;
    st.global.s32 [%rd_flag], %r_flag;
    bra DONE;

MODE_OURO_DS:
    // Mode 3: ouro_deep_sup (dot(h_cur, w_gate) + b_gate + w_p * p_feat + w_l * len_feat)
    ld.param.u64 %rd_c, [p_hcur];
    ld.param.u64 %rd_wg, [p_wgate];
    ld.param.u32 %r_D, [p_D];
    mov.f32 %f_acc, 0f00000000;
    mov.u32 %r_i, %r_tid;
L_ODS:
    setp.lt.u32 %p_loop, %r_i, %r_D;
    @!%p_loop bra ODS_RED;
    mul.wide.u32 %rd_off, %r_i, 2;
    add.u64 %rd_ptr, %rd_c, %rd_off;
    ld.global.u16 %h_c, [%rd_ptr];
    cvt.f32.bf16 %f_c, %h_c;
    mul.wide.u32 %rd_off, %r_i, 4;
    add.u64 %rd_ptr, %rd_wg, %rd_off;
    ld.global.f32 %f_w, [%rd_ptr];
    fma.rn.f32 %f_acc, %f_c, %f_w, %f_acc;
    add.u32 %r_i, %r_i, 256;
    bra L_ODS;
ODS_RED:
{r_dot}
    setp.eq.u32 %p_t0, %r_tid, 0;
    @!%p_t0 bra DONE;
    ld.param.f32 %f_bg, [p_b_gate];
    add.f32 %f_z, %f_acc, %f_bg;

    ld.param.u64 %rd_pc, [p_pchunk];
    setp.ne.u64 %p_has_rf, %rd_pc, 0;
    @!%p_has_rf bra ODS_SIG;
    ld.global.f32 %f_pc, [%rd_pc];
    ld.param.f32 %f_nt, [p_ntgt];
    rcp.rn.f32 %f_pf, %f_nt;
    sub.f32 %f_pf, %f_pc, %f_pf;
    ld.param.u64 %rd_pl, [p_prevlen];
    ld.global.f32 %f_pl, [%rd_pl];
    max.f32 %f_pl, %f_pl, 0f3F800000;
    add.f32 %f_lp, %f_pl, 0f3F800000;
    lg2.approx.f32 %f_lp, %f_lp;
    mul.f32 %f_lp, %f_lp, {_LN2_HEX};
    ld.param.f32 %f_logn, [p_log1p_n];
    div.rn.f32 %f_lf, %f_lp, %f_logn;
    ld.param.f32 %f_wp, [p_w_p];
    ld.param.f32 %f_wl, [p_w_l];
    fma.rn.f32 %f_z, %f_wp, %f_pf, %f_z;
    fma.rn.f32 %f_z, %f_wl, %f_lf, %f_z;

ODS_SIG:
    neg.f32 %f_z, %f_z;
    max.f32 %f_z, %f_z, {_CLAMP_EXP_LO_HEX};
    min.f32 %f_z, %f_z, {_CLAMP_EXP_HI_HEX};
    mul.rn.f32 %f_z, %f_z, {_LOG2E_HEX};
    ex2.approx.f32 %f_e, %f_z;
    add.f32 %f_e, %f_e, 0f3F800000;
    div.rn.f32 %f_prob, 0f3F800000, %f_e;

    ld.global.f32 %f_cdf, [%rd_cum];
    sub.f32 %f_rem, 0f3F800000, %f_cdf;
    fma.rn.f32 %f_cdf, %f_rem, %f_prob, %f_cdf;
    st.global.f32 [%rd_cum], %f_cdf;
    @%p_has_m st.global.f32 [%rd_m], %f_cdf;
    ld.param.f32 %f_thr, [p_thresh];
    setp.lt.f32 %p_cont, %f_cdf, %f_thr;
    selp.u32 %r_flag, 1, 0, %p_cont;
    st.global.s32 [%rd_flag], %r_flag;
DONE:
    ret;
}}
"""
    return kname, ptx


def compile_all_decode_2d_ptx(
    targets: tuple[str, ...] = PTX_TARGETS,
    *,
    include_v3: bool = False,
) -> dict[str, dict[str, dict[str, int]]]:
    """Offline ``$0.00`` CPU compile + strict ``allow_spill=False, lint=True`` audit across all targets.

    Defaults to ``include_v3=False`` (exact 15 Phase-2B kernels) for backward compatibility with
    ``tests/test_decode_2d_cpu.py``; pass ``include_v3=True`` or call ``compile_all_decode_2d_v3_ptx``
    to audit all 18 kernels including the R109-v3 ``split2``, ``update_prev_chunk_len``, and
    ``v3_halt_check`` emitters.
    """
    report: dict[str, dict[str, dict[str, int]]] = {}
    for tgt in targets:
        emitters: list[tuple[str, str]] = [
            d2_embed_lookup_ptx(tgt),
            d2_rms_mix_bf16_ptx(tgt),
            d2_linear_bf16_ptx(tgt, out_dtype="bfloat16"),
            d2_linear_bf16_ptx(tgt, out_dtype="float32"),
            d2_split3_bf16_ptx(tgt),
            d2_swiglu_bf16_ptx(tgt),
            d2_res_add_bf16_ptx(tgt, b_dtype="bfloat16"),
            d2_res_add_bf16_ptx(tgt, b_dtype="float32"),
            d2_router_step_ptx(tgt),
            d2_pad_slice_bf16_ptx(tgt),
            d2_rope_and_kv_attn_bf16_ptx(tgt),
            d2_mla_kv_attn_bf16_ptx(tgt),
            d2_commit_kv_bf16_ptx(tgt),
            d2_halt_check_bf16_ptx(tgt),
            d2_record_step_out_ptx(tgt),
        ]
        if include_v3:
            emitters.extend(
                [
                    d2_split2_bf16_ptx(tgt),
                    d2_update_prev_chunk_len_ptx(tgt),
                    d2_v3_halt_check_bf16_ptx(tgt),
                ]
            )
        for kname, ptx_src in emitters:
            cubin, stats = compile_ptx_to_cubin(ptx_src, target=tgt, allow_spill=False, lint=True)
            entry = report.setdefault(kname, {})
            entry[tgt] = {
                "cubin_bytes": len(cubin),
                "regs": int(stats["regs"]),
                "stack_bytes": int(stats["stack_bytes"]),
                "spill_stores": int(stats["spill_stores"]),
                "spill_loads": int(stats["spill_loads"]),
                "smem_bytes": int(stats["smem_bytes"]),
            }
    return report


def compile_all_decode_2d_v3_ptx(
    targets: tuple[str, ...] = PTX_TARGETS,
) -> dict[str, dict[str, dict[str, int]]]:
    """Offline ``$0.00`` CPU compile audit for all 18 Phase-2B + R109-v3 decode_2d PTX kernels."""
    return compile_all_decode_2d_ptx(targets, include_v3=True)


# ---------------------------------------------------------------------------
# 3. GPU Launchers for Pure-PTX Decode Helpers
# ---------------------------------------------------------------------------


def _launch_embed_lookup(
    token_ids: Any,
    step_idx: Any,
    embed_table: Any,
    out: Any,
    *,
    vocab_size: int,
    max_seq: int,
    target: str | None = None,
    stream: Any = None,
) -> None:
    tgt = str(resolve_target(target))
    kname, _ = d2_embed_lookup_ptx(tgt)
    nk = _cached_ptx(tgt, ("embed_lookup",), kname, lambda: d2_embed_lookup_ptx(tgt)[1])
    d_dim = int(out.shape[-1])
    step_arg: Any = ("u64", 0) if step_idx is None else step_idx
    nk.launch(
        grid=((d_dim + 255) // 256, 1, 1),
        block=(256, 1, 1),
        args=[token_ids, step_arg, embed_table, out, ("u32", d_dim), ("u32", int(vocab_size)), ("u32", int(max_seq))],
        stream=resolve_stream(ref=out, stream=stream),
    )


def _launch_rms_mix(
    h: Any,
    w: Any,
    out: Any,
    *,
    h_pre: Any = None,
    h_prev_out: Any = None,
    alpha: float = 1.0,
    beta: float = 0.0,
    eps: float = 1e-6,
    target: str | None = None,
    stream: Any = None,
) -> None:
    tgt = str(resolve_target(target))
    kname, _ = d2_rms_mix_bf16_ptx(tgt)
    nk = _cached_ptx(tgt, ("rms_mix",), kname, lambda: d2_rms_mix_bf16_ptx(tgt)[1])
    d_dim = int(h.shape[-1])
    hp_arg: Any = ("u64", 0) if h_pre is None else h_pre
    prev_arg: Any = ("u64", 0) if h_prev_out is None else h_prev_out
    nk.launch(
        grid=(1, 1, 1),
        block=(256, 1, 1),
        args=[
            h,
            hp_arg,
            w,
            out,
            prev_arg,
            ("u32", d_dim),
            ("f32", float(alpha)),
            ("f32", float(beta)),
            ("f32", float(eps)),
        ],
        stream=resolve_stream(ref=h, stream=stream),
    )


def _launch_linear(
    x: Any,
    w: Any,
    y: Any,
    *,
    target: str | None = None,
    stream: Any = None,
) -> None:
    tgt = str(resolve_target(target))
    odt = dtype_name(y)
    kname, _ = d2_linear_bf16_ptx(tgt, out_dtype=odt)
    nk = _cached_ptx(tgt, ("linear", odt), kname, lambda: d2_linear_bf16_ptx(tgt, out_dtype=odt)[1])
    k_dim = int(x.shape[-1])
    n_dim = int(w.shape[0])
    nk.launch(
        grid=((n_dim + 7) // 8, 1, 1),
        block=(256, 1, 1),
        args=[x, w, y, ("u32", k_dim), ("u32", n_dim)],
        stream=resolve_stream(ref=x, stream=stream),
    )


def _launch_split2(
    src: Any,
    o0: Any,
    o1: Any,
    d0: int,
    d1: int,
    *,
    target: str | None = None,
    stream: Any = None,
) -> None:
    tgt = str(resolve_target(target))
    kname, _ = d2_split2_bf16_ptx(tgt)
    nk = _cached_ptx(tgt, ("split2",), kname, lambda: d2_split2_bf16_ptx(tgt)[1])
    tot = int(d0) + int(d1)
    nk.launch(
        grid=((tot + 255) // 256, 1, 1),
        block=(256, 1, 1),
        args=[src, o0, o1, ("u32", int(d0)), ("u32", int(d1))],
        stream=resolve_stream(ref=src, stream=stream),
    )


def _launch_update_prev_chunk_len(
    b_flag: Any,
    step_after: Any,
    last_start: Any,
    prev_len: Any,
    *,
    target_ratio: float,
    target: str | None = None,
    stream: Any = None,
) -> None:
    tgt = str(resolve_target(target))
    kname, _ = d2_update_prev_chunk_len_ptx(tgt)
    nk = _cached_ptx(tgt, ("upd_prev_len",), kname, lambda: d2_update_prev_chunk_len_ptx(tgt)[1])
    nk.launch(
        grid=(1, 1, 1),
        block=(32, 1, 1),
        args=[b_flag, step_after, last_start, prev_len, ("f32", float(target_ratio))],
        stream=resolve_stream(ref=b_flag, stream=stream),
    )


def _launch_v3_halt_check(
    h_cur: Any,
    w_gate: Any,
    p_chunk: Any | None,
    prev_len: Any | None,
    cum_buf: Any,
    cont_flag: Any,
    *,
    halt_mode: str,
    r_max: int,
    r_active: int,
    b_gate: float,
    w_p: float,
    w_l: float,
    ouro_threshold: float,
    target_ratio: float,
    causal_p_weight: float,
    causal_len_weight: float,
    metric_out: Any = None,
    target: str | None = None,
    stream: Any = None,
) -> None:
    tgt = str(resolve_target(target))
    kname, _ = d2_v3_halt_check_bf16_ptx(tgt)
    nk = _cached_ptx(tgt, ("v3_halt_check",), kname, lambda: d2_v3_halt_check_bf16_ptx(tgt)[1])
    d_dim = int(h_cur.shape[-1])
    mode_id = _HALT_MODE_TO_ID[halt_mode]
    null = ("u64", 0)
    nt = float(target_ratio)
    log1p_n = math.log1p(nt)
    inv_denom = 1.0 / max(log1p_n - math.log(2.0), 1e-6)
    w_tot = max(float(causal_p_weight) + float(causal_len_weight), 1e-12)
    nk.launch(
        grid=(1, 1, 1),
        block=(256, 1, 1),
        args=[
            h_cur,
            w_gate,
            p_chunk if p_chunk is not None else null,
            prev_len if prev_len is not None else null,
            cum_buf,
            cont_flag,
            metric_out if metric_out is not None else null,
            ("u32", d_dim),
            ("u32", mode_id),
            ("u32", int(r_max)),
            ("u32", int(r_active)),
            ("f32", float(b_gate)),
            ("f32", float(w_p)),
            ("f32", float(w_l)),
            ("f32", float(ouro_threshold)),
            ("f32", nt),
            ("f32", log1p_n),
            ("f32", inv_denom),
            ("f32", float(causal_p_weight) / w_tot),
            ("f32", float(causal_len_weight) / w_tot),
        ],
        stream=resolve_stream(ref=h_cur, stream=stream),
    )


def _launch_split3(
    src: Any,
    o0: Any,
    o1: Any,
    o2: Any,
    d0: int,
    d1: int,
    d2: int,
    *,
    target: str | None = None,
    stream: Any = None,
) -> None:
    tgt = str(resolve_target(target))
    kname, _ = d2_split3_bf16_ptx(tgt)
    nk = _cached_ptx(tgt, ("split3",), kname, lambda: d2_split3_bf16_ptx(tgt)[1])
    tot = int(d0) + int(d1) + int(d2)
    nk.launch(
        grid=((tot + 255) // 256, 1, 1),
        block=(256, 1, 1),
        args=[src, o0, o1, o2, ("u32", int(d0)), ("u32", int(d1)), ("u32", int(d2))],
        stream=resolve_stream(ref=src, stream=stream),
    )


def _launch_swiglu(
    gate: Any,
    up: Any,
    out: Any,
    *,
    target: str | None = None,
    stream: Any = None,
) -> None:
    tgt = str(resolve_target(target))
    kname, _ = d2_swiglu_bf16_ptx(tgt)
    nk = _cached_ptx(tgt, ("swiglu",), kname, lambda: d2_swiglu_bf16_ptx(tgt)[1])
    n = int(gate.numel())
    nk.launch(
        grid=((n + 255) // 256, 1, 1),
        block=(256, 1, 1),
        args=[gate, up, out, ("u32", n)],
        stream=resolve_stream(ref=gate, stream=stream),
    )


def _launch_res_add(
    a: Any,
    b: Any,
    out: Any,
    *,
    scale: float = 1.0,
    target: str | None = None,
    stream: Any = None,
) -> None:
    tgt = str(resolve_target(target))
    bdt = dtype_name(b)
    kname, _ = d2_res_add_bf16_ptx(tgt, b_dtype=bdt)
    nk = _cached_ptx(tgt, ("res_add", bdt), kname, lambda: d2_res_add_bf16_ptx(tgt, b_dtype=bdt)[1])
    n = int(out.numel())
    nk.launch(
        grid=((n + 255) // 256, 1, 1),
        block=(256, 1, 1),
        args=[a, b, out, ("u32", n), ("f32", float(scale))],
        stream=resolve_stream(ref=out, stream=stream),
    )


def _launch_router_step(
    q: Any,
    k: Any,
    prev_k: Any,
    step_idx: Any,
    chunk_cnt: Any,
    p_out: Any,
    b_out: Any,
    *,
    max_chunks: int,
    eps: float = 1e-6,
    target: str | None = None,
    stream: Any = None,
) -> None:
    tgt = str(resolve_target(target))
    kname, _ = d2_router_step_ptx(tgt)
    nk = _cached_ptx(tgt, ("router_step",), kname, lambda: d2_router_step_ptx(tgt)[1])
    d_dim = int(q.shape[-1])
    nk.launch(
        grid=(1, 1, 1),
        block=(256, 1, 1),
        args=[
            q,
            k,
            prev_k,
            step_idx,
            chunk_cnt,
            p_out,
            b_out,
            ("u32", d_dim),
            ("u32", int(max_chunks)),
            ("f32", float(eps)),
        ],
        stream=resolve_stream(ref=q, stream=stream),
    )


def _launch_pad_slice(
    src: Any,
    dst: Any,
    *,
    dst2: Any = None,
    reset_f32: Any = None,
    target: str | None = None,
    stream: Any = None,
) -> None:
    tgt = str(resolve_target(target))
    kname, _ = d2_pad_slice_bf16_ptx(tgt)
    nk = _cached_ptx(tgt, ("pad_slice",), kname, lambda: d2_pad_slice_bf16_ptx(tgt)[1])
    d_in = int(src.shape[-1])
    d_out = int(dst.shape[-1])
    dst2_arg: Any = ("u64", 0) if dst2 is None else dst2
    rst_arg: Any = ("u64", 0) if reset_f32 is None else reset_f32
    nk.launch(
        grid=((d_out + 255) // 256, 1, 1),
        block=(256, 1, 1),
        args=[src, dst, dst2_arg, rst_arg, ("u32", d_in), ("u32", d_out)],
        stream=resolve_stream(ref=src, stream=stream),
    )


def _launch_rope_kv_attn(
    q: Any,
    k: Any,
    v: Any,
    k_cache: Any,
    v_cache: Any,
    cur_k: Any,
    cur_v: Any,
    rope_cs: Any,
    main_pos: Any,
    out: Any,
    *,
    layer_idx: int,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    max_pos: int,
    use_rope: bool,
    target: str | None = None,
    stream: Any = None,
) -> None:
    tgt = str(resolve_target(target))
    kname, _ = d2_rope_and_kv_attn_bf16_ptx(tgt)
    nk = _cached_ptx(tgt, ("rope_kv_attn",), kname, lambda: d2_rope_and_kv_attn_bf16_ptx(tgt)[1])
    grp = int(num_heads) // int(num_kv_heads)
    scale = 1.0 / math.sqrt(float(head_dim))
    nk.launch(
        grid=(int(num_heads), 1, 1),
        block=(256, 1, 1),
        args=[
            q,
            k,
            v,
            k_cache,
            v_cache,
            cur_k,
            cur_v,
            rope_cs,
            main_pos,
            out,
            ("u32", int(layer_idx)),
            ("u32", int(num_kv_heads)),
            ("u32", grp),
            ("u32", int(head_dim)),
            ("u32", int(max_pos)),
            ("u32", 1 if use_rope else 0),
            ("f32", float(scale)),
        ],
        stream=resolve_stream(ref=q, stream=stream),
    )


def _launch_mla_kv_attn(
    q_nope: Any,
    q_pe: Any,
    ckv: Any,
    kpe: Any,
    ckv_cache: Any,
    kpe_cache: Any,
    cur_ckv: Any,
    cur_kpe: Any,
    rope_cs_pe: Any,
    main_pos: Any,
    out: Any,
    *,
    layer_idx: int,
    num_heads: int,
    kv_lora_rank: int,
    qk_rope_head_dim: int,
    max_pos: int,
    use_rope: bool,
    target: str | None = None,
    stream: Any = None,
) -> None:
    tgt = str(resolve_target(target))
    kname, _ = d2_mla_kv_attn_bf16_ptx(tgt)
    nk = _cached_ptx(tgt, ("mla_kv_attn",), kname, lambda: d2_mla_kv_attn_bf16_ptx(tgt)[1])
    scale = 1.0 / math.sqrt(float(int(kv_lora_rank) + int(qk_rope_head_dim)))
    nk.launch(
        grid=(int(num_heads), 1, 1),
        block=(256, 1, 1),
        args=[
            q_nope,
            q_pe,
            ckv,
            kpe,
            ckv_cache,
            kpe_cache,
            cur_ckv,
            cur_kpe,
            rope_cs_pe,
            main_pos,
            out,
            ("u32", int(layer_idx)),
            ("u32", int(kv_lora_rank)),
            ("u32", int(qk_rope_head_dim)),
            ("u32", int(max_pos)),
            ("u32", 1 if use_rope else 0),
            ("f32", float(scale)),
        ],
        stream=resolve_stream(ref=q_nope, stream=stream),
    )


def _launch_commit_kv(
    cur_a: Any,
    cur_b: Any,
    cache_a: Any,
    cache_b: Any,
    main_pos: Any,
    loop_step: Any,
    chunk_depth: Any,
    *,
    num_layers: int,
    width_a: int,
    width_b: int,
    max_pos: int,
    target: str | None = None,
    stream: Any = None,
) -> None:
    tgt = str(resolve_target(target))
    kname, _ = d2_commit_kv_bf16_ptx(tgt)
    nk = _cached_ptx(tgt, ("commit_kv",), kname, lambda: d2_commit_kv_bf16_ptx(tgt)[1])
    tr_arg: Any = ("u64", 0) if chunk_depth is None else chunk_depth
    nk.launch(
        grid=(1, 1, 1),
        block=(256, 1, 1),
        args=[
            cur_a,
            cur_b,
            cache_a,
            cache_b,
            main_pos,
            loop_step,
            tr_arg,
            ("u32", int(num_layers)),
            ("u32", int(width_a)),
            ("u32", int(width_b)),
            ("u32", int(max_pos)),
        ],
        stream=resolve_stream(ref=cur_a, stream=stream),
    )


def _launch_halt_check(
    h_cur: Any,
    h_prev: Any,
    w_gate: Any,
    cum_prob: Any,
    cont_flag: Any,
    *,
    halt_mode: str,
    p1: float,
    p2: float,
    metric_out: Any = None,
    target: str | None = None,
    stream: Any = None,
) -> None:
    tgt = str(resolve_target(target))
    kname, _ = d2_halt_check_bf16_ptx(tgt)
    nk = _cached_ptx(tgt, ("halt_check",), kname, lambda: d2_halt_check_bf16_ptx(tgt)[1])
    d_dim = int(h_cur.shape[-1])
    mode_id = _HALT_MODE_TO_ID[halt_mode]
    m_arg: Any = ("u64", 0) if metric_out is None else metric_out
    nk.launch(
        grid=(1, 1, 1),
        block=(256, 1, 1),
        args=[
            h_cur,
            h_prev,
            w_gate,
            cum_prob,
            cont_flag,
            m_arg,
            ("u32", d_dim),
            ("u32", mode_id),
            ("f32", float(p1)),
            ("f32", float(p2)),
        ],
        stream=resolve_stream(ref=h_cur, stream=stream),
    )


def _launch_record_step_out(
    logits: Any,
    logits_trace: Any,
    step0: Any,
    b0: Any,
    b1: Any,
    loop_step: Any,
    b0_trace: Any,
    b1_trace: Any,
    iters_trace: Any,
    *,
    vocab_size: int,
    max_seq: int,
    target: str | None = None,
    stream: Any = None,
) -> None:
    tgt = str(resolve_target(target))
    kname, _ = d2_record_step_out_ptx(tgt)
    nk = _cached_ptx(tgt, ("record_step_out",), kname, lambda: d2_record_step_out_ptx(tgt)[1])
    lt_arg: Any = ("u64", 0) if logits_trace is None else logits_trace
    b1_arg: Any = ("u64", 0) if b1 is None else b1
    nk.launch(
        grid=(1, 1, 1),
        block=(256, 1, 1),
        args=[
            logits,
            lt_arg,
            step0,
            b0,
            b1_arg,
            loop_step,
            b0_trace,
            b1_trace,
            iters_trace,
            ("u32", int(vocab_size)),
            ("u32", int(max_seq)),
        ],
        stream=resolve_stream(ref=logits, stream=stream),
    )


# ---------------------------------------------------------------------------
# 4. Contiguous BF16 Core Weight Arena, Blackwell L2 Pinning & KV Analytics
# ---------------------------------------------------------------------------


def build_decode2d_core_arena_layout(cfg: Decode2DConfig) -> Layout:
    """Build ONE contiguous 64-element-aligned ``sleek.arena.Layout`` for the 4-layer Smol core."""
    mc = cfg.core
    D, inter = int(mc.d_model), int(mc.intermediate_size)
    entries: list[tuple[str, tuple[int, ...]]] = []
    for li in range(mc.num_layers):
        entries.extend(
            [
                (f"core_l{li}_norm1", (D,)),
                (f"core_l{li}_norm2", (D,)),
                (f"core_l{li}_wgate", (inter, D)),
                (f"core_l{li}_wup", (inter, D)),
                (f"core_l{li}_wdown", (D, inter)),
            ]
        )
        if mc.kv_mode == "looped_mla":
            H, Dl, Dr = int(mc.num_heads), int(mc.kv_lora_rank), int(mc.qk_rope_head_dim)
            entries.extend(
                [
                    (f"core_l{li}_wq_nope", (H * Dl, D)),
                    (f"core_l{li}_wq_pe", (H * Dr, D)),
                    (f"core_l{li}_wkv_lat", (Dl, D)),
                    (f"core_l{li}_wk_pe", (Dr, D)),
                    (f"core_l{li}_wo", (D, H * Dl)),
                ]
            )
        else:
            Hq, Hkv, Dh = int(mc.num_heads), int(mc.num_kv_heads), int(mc.head_dim)
            entries.extend(
                [
                    (f"core_l{li}_wq", (Hq * Dh, D)),
                    (f"core_l{li}_wk", (Hkv * Dh, D)),
                    (f"core_l{li}_wv", (Hkv * Dh, D)),
                    (f"core_l{li}_wo", (D, Hq * Dh)),
                ]
            )
    if mc.use_input_injection:
        entries.append(("core_w_adapt", (D,)))
    entries.append(("main_final_norm", (D,)))
    return Layout([("looped_smol_core", entries)], align=64)


def plan_decode2d_l2_residency(
    cfg: Decode2DConfig,
    *,
    device_keys: tuple[str, ...] = ("rtx5070ti", "b200", "b300"),
) -> dict[str, Any]:
    """Pure-CPU ``$0.00`` contiguous BF16 core ``Arena`` size & Blackwell L2 residency prediction."""
    import sleek

    layout = build_decode2d_core_arena_layout(cfg)
    meta_arena = Arena(layout, {"bf16": sleek.bfloat16}, device="meta")
    st = meta_arena.storage("bf16")
    arena_bytes = int(st.numel()) * int(st.element_size())
    arena_mib = arena_bytes / float(1 << 20)
    per_device: dict[str, dict[str, Any]] = {}
    for key in device_keys:
        cap = int(BLACKWELL_L2_CAPACITY_MIB.get(key.lower(), 64))
        per_device[key] = {
            "l2_capacity_mib": cap,
            "fits_entire_core_in_l2": arena_mib <= (0.85 * float(cap)),
            "l2_utilization_pct": round(100.0 * arena_mib / float(cap), 2),
        }
    return {
        "preset": cfg.name,
        "num_stages": cfg.num_stages,
        "kv_mode": cfg.core.kv_mode,
        "num_core_layers": cfg.core.num_layers,
        "d_main": cfg.core.d_model,
        "arena_bytes": arena_bytes,
        "arena_mib": round(arena_mib, 3),
        "per_device": per_device,
    }


def plan_decode2d_l2_residency_table() -> list[dict[str, Any]]:
    """Blackwell L2 residency table across GPU smoke, 135M proxy, and 3B-equiv presets."""
    presets = (
        decode2d_1stage_gpu(),
        decode2d_2stage_gpu(),
        decode2d_proxy_135m(kv_mode="shared_terminal"),
        decode2d_proxy_135m(kv_mode="looped_mla"),
        decode2d_smol3_3b_plan(kv_mode="shared_terminal"),
        decode2d_smol3_3b_plan(kv_mode="looped_mla"),
    )
    return [plan_decode2d_l2_residency(p) for p in presets]


def kv_collapse_table_2d(
    *,
    num_dense_layers: int = 36,
    num_core_layers: int = 4,
    num_bpe_loop_edge_layers: int = 8,
    num_heads: int = 16,
    num_kv_heads: int = 4,
    head_dim: int = 128,
    kv_lora_rank: int = 512,
    qk_rope_head_dim: int = 64,
    bpe_bytes_per_token: float = 4.0,
    hnet2_bytes_per_chunk: float = 9.0,
    seq_bytes: int = 16_384,
    batch_size: int = 16,
) -> dict[str, Any]:
    """Exact 2-D KV-cache collapse analytics comparing Byte MHA, BPE, HNet2, Looped-BPE, and Looped-HNet2.

    For SmolLM3-3B geometry (``L_eff=36``, ``L_core=4`` looped ``9x``, 4:1 GQA ``16Q/4KV``,
    ``head_dim=128``, ``bpe=4 B/tok``, ``HNet2=9 B/chunk``, MLA ``512+64=576``):
      - **Looped-HNet2-Smol-3B (``shared_terminal``)**: **324.0x** vs Byte MHA / **20.25x** (``20.3x``) vs BPE
      - **Looped-HNet2-Smol-3B (``looped_mla``)**: **576.0x** vs Byte MHA / **36.0x** vs BPE
    """
    mha_elems = 2 * int(num_heads) * int(head_dim)
    gqa_elems = 2 * int(num_kv_heads) * int(head_dim)
    mla_elems = int(kv_lora_rank) + int(qk_rope_head_dim)
    bytes_per_elem = 2  # BF16

    def _row(name: str, kv_layers: int, elems_per_tok: int, bytes_per_tok: float, notes: str) -> dict[str, Any]:
        b_per_byte = (float(kv_layers) * float(elems_per_tok) * float(bytes_per_elem)) / float(bytes_per_tok)
        total_mib = (b_per_byte * float(seq_bytes) * float(batch_size)) / float(1 << 20)
        return {
            "architecture": name,
            "kv_layers": int(kv_layers),
            "kv_elems_per_token": int(elems_per_tok),
            "bytes_per_kv_token": float(bytes_per_tok),
            "kv_bytes_per_raw_byte": round(b_per_byte, 4),
            "kv_mib_at_b16_16kb": round(total_mib, 3),
            "notes": notes,
        }

    rows = [
        _row(
            "Dense-Byte-MHA-3B",
            num_dense_layers,
            mha_elems,
            1.0,
            "36L dense MHA on raw UTF-8 bytes (no GQA, no chunking, no looping)",
        ),
        _row(
            "BPE-SmolLM3-3B",
            num_dense_layers,
            gqa_elems,
            bpe_bytes_per_token,
            "36L 4:1 GQA on BPE tokens (~4 bytes/token)",
        ),
        _row(
            "HNet2-SmolLM3-3B",
            num_dense_layers,
            gqa_elems,
            hnet2_bytes_per_chunk,
            "36L 4:1 GQA + 2-stage Mamba-2 Dynamic Chunking (~9 bytes/chunk, O(1) enc/dec state)",
        ),
        _row(
            "Looped-BPE-Smol-3B",
            num_core_layers + num_bpe_loop_edge_layers,
            gqa_elems,
            bpe_bytes_per_token,
            "Prelude(4L) + Core(4L x 7 shared_terminal) + Coda(4L) = 12 KV layers on BPE",
        ),
        _row(
            "Looped-HNet2-Smol-3B (shared_terminal)",
            num_core_layers,
            gqa_elems,
            hnet2_bytes_per_chunk,
            "m4-[m1-Core(4L x 9 shared_terminal)-m1]-m4: only 4 KV layers at 9x chunk rate",
        ),
        _row(
            "Looped-HNet2-Smol-3B (looped_mla)",
            num_core_layers,
            mla_elems,
            hnet2_bytes_per_chunk,
            "m4-[m1-Core(4L x 9 looped_mla 512+64)-m1]-m4: 9x spatial x 9x depth x MLA compression",
        ),
    ]

    byte_mha_bpb = rows[0]["kv_bytes_per_raw_byte"]
    bpe_bpb = rows[1]["kv_bytes_per_raw_byte"]
    for row in rows:
        bpb = float(row["kv_bytes_per_raw_byte"])
        row["vs_byte_mha_x"] = round(byte_mha_bpb / bpb, 3)
        row["vs_bpe_smol3_x"] = round(bpe_bpb / bpb, 3)

    return {
        "geometry": {
            "num_dense_layers": int(num_dense_layers),
            "num_core_layers": int(num_core_layers),
            "num_heads": int(num_heads),
            "num_kv_heads": int(num_kv_heads),
            "head_dim": int(head_dim),
            "kv_lora_rank": int(kv_lora_rank),
            "qk_rope_head_dim": int(qk_rope_head_dim),
            "bpe_bytes_per_token": float(bpe_bytes_per_token),
            "hnet2_bytes_per_chunk": float(hnet2_bytes_per_chunk),
            "seq_bytes": int(seq_bytes),
            "batch_size": int(batch_size),
        },
        "rows": rows,
        "shared_terminal_vs_byte_mha_x": rows[4]["vs_byte_mha_x"],
        "shared_terminal_vs_bpe_x": rows[4]["vs_bpe_smol3_x"],
        "looped_mla_vs_byte_mha_x": rows[5]["vs_byte_mha_x"],
        "looped_mla_vs_bpe_x": rows[5]["vs_bpe_smol3_x"],
    }


@contextlib.contextmanager
def pin_core_arena_l2(
    decoder: Decode2DGpu,
    *,
    enabled: bool = True,
    hit_ratio: float = 1.0,
    stream: Any = None,
):
    """Pin the contiguous 4-layer BF16 core ``Arena`` in Blackwell L2 via ``sleek.cuda.l2_persist_window``."""
    ptr, nbytes = decoder.core_arena_span()
    if not enabled or ptr == 0 or nbytes <= 0:
        yield {"pinned": False, "arena_bytes": nbytes}
        return
    with l2_persist_window(
        ptr,
        nbytes,
        hit_ratio=float(hit_ratio),
        miss_prop="streaming",
        auto_limit=True,
        stream=stream,
    ):
        yield {"pinned": True, "arena_ptr": ptr, "arena_bytes": nbytes}


def _is_training_core_weight_key(name: str) -> bool:
    return name.startswith("core_l") or name in ("core_adapt_norm", "core_final_norm")


def build_training_core_arena_layout(
    cfg_or_specs: Any,
    *,
    dtype: str = "bfloat16",
    align: int = 64,
) -> tuple[Layout, list[str]]:
    """Build ONE contiguous ``sleek.arena.Layout`` for looped-core training weights (Blackwell L2-pinnable).

    Accepts a ``LoopedHNetSmolModel``, a ``LoopedHNetConfig``, or a ``param_specs`` dict mapping
    ``name -> (shape, dtype)``. Packs all recurrent ``core_l*`` + ``core_adapt_norm`` +
    ``core_final_norm`` weights matching ``dtype`` into one contiguous cacheline-aligned slab.
    """
    eff_dt = str(dtype)
    if isinstance(cfg_or_specs, dict):
        specs: dict[str, tuple[tuple[int, ...], str]] = cfg_or_specs
    elif hasattr(cfg_or_specs, "param_specs") and callable(cfg_or_specs.param_specs):
        specs = cfg_or_specs.param_specs(dtype=eff_dt)
    elif hasattr(cfg_or_specs, "hidden_size") and hasattr(cfg_or_specs, "num_core_layers"):
        # Direct LoopedHNetConfig without importing model.py
        c = cfg_or_specs
        d = int(c.hidden_size)
        hq_d = int(c.num_attention_heads) * int(c.head_dim)
        hkv_d = int(c.num_key_value_heads) * int(c.head_dim)
        inter = int(c.intermediate_size)
        specs = {}
        for i in range(int(c.num_core_layers)):
            lp = f"core_l{i}_"
            specs[f"{lp}norm1"] = ((d,), eff_dt)
            specs[f"{lp}wq"] = ((hq_d, d), eff_dt)
            specs[f"{lp}wk"] = ((hkv_d, d), eff_dt)
            specs[f"{lp}wv"] = ((hkv_d, d), eff_dt)
            specs[f"{lp}wo"] = ((d, hq_d), eff_dt)
            if bool(getattr(c, "qk_norm", False)):
                specs[f"{lp}q_norm"] = ((int(c.head_dim),), eff_dt)
                specs[f"{lp}k_norm"] = ((int(c.head_dim),), eff_dt)
            specs[f"{lp}norm2"] = ((d,), eff_dt)
            specs[f"{lp}wgate"] = ((inter, d), eff_dt)
            specs[f"{lp}wup"] = ((inter, d), eff_dt)
            specs[f"{lp}wdown"] = ((d, inter), eff_dt)
        if bool(getattr(c, "has_input_injection", False)):
            specs["core_adapt_norm"] = ((d,), eff_dt)
        if bool(getattr(c, "is_hierarchical", False)) and bool(getattr(c, "add_main_final_norm", True)):
            specs["core_final_norm"] = ((d,), eff_dt)
    else:
        raise TypeError(
            "build_training_core_arena_layout expects a param_specs dict, LoopedHNetSmolModel, or LoopedHNetConfig"
        )

    entries: list[tuple[str, tuple[int, ...]]] = []
    names: list[str] = []
    for k, (sh, dt) in specs.items():
        if _is_training_core_weight_key(k) and str(dt) == eff_dt:
            entries.append((k, tuple(int(v) for v in sh)))
            names.append(k)
    if not entries:
        raise ValueError(f"No training core weights matching dtype={eff_dt!r} found")
    return Layout([("training_looped_core", entries)], align=int(align)), names


def plan_training_core_l2_residency(
    cfg_or_specs: Any,
    *,
    dtype: str = "bfloat16",
    device_keys: tuple[str, ...] = ("rtx5070ti", "b200", "b300"),
) -> dict[str, Any]:
    """Pure-CPU ``$0.00`` training looped-core contiguous ``Arena`` size & Blackwell L2 residency planner."""
    import sleek

    eff_dt = str(dtype)
    sleek_dt = sleek.bfloat16 if eff_dt == "bfloat16" else sleek.float32
    layout, names = build_training_core_arena_layout(cfg_or_specs, dtype=eff_dt)
    meta_arena = Arena(layout, {"w": sleek_dt}, device="meta")
    st = meta_arena.storage("w")
    arena_bytes = int(st.numel()) * int(st.element_size())
    arena_mib = arena_bytes / float(1 << 20)
    per_device: dict[str, dict[str, Any]] = {}
    for key in device_keys:
        cap = int(BLACKWELL_L2_CAPACITY_MIB.get(key.lower(), 64))
        per_device[key] = {
            "l2_capacity_mib": cap,
            "fits_entire_core_in_l2": arena_mib <= (0.85 * float(cap)),
            "l2_utilization_pct": round(100.0 * arena_mib / float(cap), 2),
        }
    return {
        "name": str(getattr(cfg_or_specs, "name", "custom_specs")),
        "dtype": eff_dt,
        "num_tensors": len(names),
        "tensor_names": names,
        "arena_bytes": arena_bytes,
        "arena_mib": round(arena_mib, 3),
        "per_device": per_device,
    }


def pack_training_core_weights_arena(
    params_cuda: dict[str, Any],
    *,
    dtype: str = "bfloat16",
    device: str = "cuda",
    align: int = 64,
) -> tuple[Arena, dict[str, Any], tuple[int, int]]:
    """Pack CUDA training looped-core weight tensors into ONE contiguous ``Arena`` for ``l2_persist_window``.

    Returns ``(arena, packed_params, (device_ptr, num_bytes))``. The returned ``packed_params`` dict
    replaces every packed core parameter with its zero-copy view inside ``arena`` so optimizer steps
    update weights directly in-place while keeping the entire recurrent core contiguous in L2!
    """
    import sleek

    eff_dt = str(dtype)
    sleek_dt = sleek.bfloat16 if eff_dt == "bfloat16" else sleek.float32
    specs: dict[str, tuple[tuple[int, ...], str]] = {
        k: (tuple(int(d) for d in v.shape), dtype_name(v)) for k, v in params_cuda.items()
    }
    layout, names = build_training_core_arena_layout(specs, dtype=eff_dt, align=align)
    arena = Arena(layout, {"w": sleek_dt}, device=device)
    views = arena.views("w")
    packed = dict(params_cuda)
    for k in names:
        views[k].copy_(params_cuda[k])
        packed[k] = views[k]
    st = arena.storage("w")
    span = (int(st.data_ptr()), int(st.numel()) * int(st.element_size()))
    return arena, packed, span


@contextlib.contextmanager
def pin_training_core_l2(
    arena_or_span: Any,
    *,
    enabled: bool = True,
    hit_ratio: float = 1.0,
    stream: Any = None,
):
    """Pin contiguous training looped-core weights in Blackwell L2 via ``sleek.cuda.l2_persist_window``."""
    if isinstance(arena_or_span, tuple) and len(arena_or_span) == 2:
        ptr, nbytes = int(arena_or_span[0]), int(arena_or_span[1])
    elif hasattr(arena_or_span, "storage"):
        st = arena_or_span.storage("w")
        ptr, nbytes = int(st.data_ptr()), int(st.numel()) * int(st.element_size())
    else:
        raise TypeError("pin_training_core_l2 expects a (ptr, nbytes) span tuple or a packed Arena")
    if not enabled or ptr == 0 or nbytes <= 0:
        yield {"pinned": False, "arena_bytes": nbytes}
        return
    with l2_persist_window(
        ptr,
        nbytes,
        hit_ratio=float(hit_ratio),
        miss_prop="streaming",
        auto_limit=True,
        stream=stream,
    ):
        yield {"pinned": True, "arena_ptr": ptr, "arena_bytes": nbytes}


# ---------------------------------------------------------------------------
# 5. Deterministic Weight Initialization & Exact Float64 Reference Oracle
# ---------------------------------------------------------------------------


def build_rope_cos_sin_f32(max_pos: int, dim: int, *, theta: float = 50_000.0) -> np.ndarray:
    """Build packed ``[max_pos, dim]`` FP32 ``[cos(0..dim/2), sin(0..dim/2)]`` NeoX RoPE table."""
    half = int(dim) // 2
    inv_freq = 1.0 / (float(theta) ** (np.arange(0, half, dtype=np.float64) * 2.0 / float(dim)))
    angles = np.arange(int(max_pos), dtype=np.float64)[:, None] * inv_freq[None, :]
    return np.ascontiguousarray(np.concatenate([np.cos(angles), np.sin(angles)], axis=-1).astype(np.float32))


def _trunc_norm(rng: np.random.Generator, shape: tuple[int, ...], std: float) -> np.ndarray:
    arr = rng.normal(0.0, float(std), size=shape)
    b = 2.0 * float(std)
    return np.clip(arr, -b, b).astype(np.float32)


def _init_mamba2_block_np(rng: np.random.Generator, st: Mamba2StageConfig, prefix: str) -> dict[str, np.ndarray]:
    d = int(st.d_model)
    d_in = st.d_in_proj
    d_c = st.d_conv_ch
    d_inner = st.d_inner
    h = st.nheads
    k = int(st.d_conv)

    log_dt = rng.uniform(math.log(st.dt_min), math.log(st.dt_max), size=(h,))
    dt_init = np.maximum(np.exp(log_dt), float(st.dt_init_floor))
    dt_bias = (dt_init + np.log(-np.expm1(-dt_init))).astype(np.float32)
    a_vals = rng.uniform(float(st.a_init_range[0]), float(st.a_init_range[1]), size=(h,))
    a_log = np.log(a_vals).astype(np.float32)
    conv_b = 1.0 / math.sqrt(float(k))
    full_in = _trunc_norm(rng, (d_in, d), st.init_std)
    out: dict[str, np.ndarray] = {f"{prefix}norm_w": np.ones((d,), dtype=np.float32)}
    if st.split_dt_proj:
        d_zxbc = d_inner + d_c
        out[f"{prefix}in_proj_zxbc"] = np.ascontiguousarray(full_in[:d_zxbc], dtype=np.float32)
        out[f"{prefix}dt_proj"] = np.ascontiguousarray(full_in[d_zxbc:], dtype=np.float32)
    else:
        out[f"{prefix}in_proj"] = full_in
    out.update(
        {
            f"{prefix}conv_w": rng.uniform(-conv_b, conv_b, size=(d_c, k)).astype(np.float32),
            f"{prefix}conv_b": np.zeros((d_c,), dtype=np.float32),
            f"{prefix}A_log": a_log,
            f"{prefix}D": np.ones((h,), dtype=np.float32),
            f"{prefix}dt_bias": dt_bias,
            f"{prefix}out_proj": _trunc_norm(rng, (d, d_inner), st.init_std),
        }
    )
    return out


def init_decode_2d_params_np(cfg: Decode2DConfig, *, seed: int = 2026) -> dict[str, np.ndarray]:
    """Deterministically initialize FP32 NumPy parameters for 1-stage or 2-stage Looped H-Net Smol."""
    rng = np.random.default_rng(int(seed))
    params: dict[str, np.ndarray] = {}
    d0 = int(cfg.stages[0].d_model)
    params["byte_embed"] = _trunc_norm(rng, (int(cfg.vocab_size), d0), 0.25)
    params["final_norm"] = np.ones((d0,), dtype=np.float32)
    if not cfg.tie_embeddings:
        params["lm_head"] = _trunc_norm(rng, (int(cfg.vocab_size), d0), 0.1)

    for st in cfg.stages:
        si = st.stage_idx
        d = int(st.d_model)
        for li in range(st.num_encoder_layers):
            params.update(_init_mamba2_block_np(rng, st, f"s{si}_enc{li}_"))
        for li in range(st.num_decoder_layers):
            params.update(_init_mamba2_block_np(rng, st, f"s{si}_dec{li}_"))
        r_std = 1.0 / math.sqrt(float(d))
        params[f"s{si}_router_W_q"] = rng.normal(0.0, r_std, size=(d, d)).astype(np.float32)
        params[f"s{si}_router_W_k"] = rng.normal(0.0, r_std, size=(d, d)).astype(np.float32)
        params[f"s{si}_dechunk_res_proj"] = _trunc_norm(rng, (d, d), 0.15)
        params[f"s{si}_dechunk_norm_w"] = np.ones((d,), dtype=np.float32)

    mc = cfg.core
    D, inter = int(mc.d_model), int(mc.intermediate_size)
    inv_d = float(mc.init_scale) / math.sqrt(float(D))
    inv_i = float(mc.init_scale) / math.sqrt(float(inter))
    for li in range(mc.num_layers):
        params[f"core_l{li}_norm1"] = np.ones((D,), dtype=np.float32)
        params[f"core_l{li}_norm2"] = np.ones((D,), dtype=np.float32)
        params[f"core_l{li}_wgate"] = rng.normal(0.0, inv_d, size=(inter, D)).astype(np.float32)
        params[f"core_l{li}_wup"] = rng.normal(0.0, inv_d, size=(inter, D)).astype(np.float32)
        params[f"core_l{li}_wdown"] = rng.normal(0.0, inv_i, size=(D, inter)).astype(np.float32)
        if mc.kv_mode == "looped_mla":
            H, Dl, Dr = int(mc.num_heads), int(mc.kv_lora_rank), int(mc.qk_rope_head_dim)
            inv_hd = float(mc.init_scale) / math.sqrt(float(H * Dl))
            params[f"core_l{li}_wq_nope"] = rng.normal(0.0, inv_d, size=(H * Dl, D)).astype(np.float32)
            params[f"core_l{li}_wq_pe"] = rng.normal(0.0, inv_d, size=(H * Dr, D)).astype(np.float32)
            params[f"core_l{li}_wkv_lat"] = rng.normal(0.0, inv_d, size=(Dl, D)).astype(np.float32)
            params[f"core_l{li}_wk_pe"] = rng.normal(0.0, inv_d, size=(Dr, D)).astype(np.float32)
            params[f"core_l{li}_wo"] = rng.normal(0.0, inv_hd, size=(D, H * Dl)).astype(np.float32)
        else:
            Hq, Hkv, Dh = int(mc.num_heads), int(mc.num_kv_heads), int(mc.head_dim)
            inv_hq = float(mc.init_scale) / math.sqrt(float(Hq * Dh))
            params[f"core_l{li}_wq"] = rng.normal(0.0, inv_d, size=(Hq * Dh, D)).astype(np.float32)
            params[f"core_l{li}_wk"] = rng.normal(0.0, inv_d, size=(Hkv * Dh, D)).astype(np.float32)
            params[f"core_l{li}_wv"] = rng.normal(0.0, inv_d, size=(Hkv * Dh, D)).astype(np.float32)
            params[f"core_l{li}_wo"] = rng.normal(0.0, inv_hq, size=(D, Hq * Dh)).astype(np.float32)

    if mc.use_input_injection:
        params["core_w_adapt"] = np.ones((D,), dtype=np.float32)
    params["main_final_norm"] = np.ones((D,), dtype=np.float32)
    params["core_w_exit_gate"] = rng.normal(0.0, 1.0 / math.sqrt(float(D)), size=(D,)).astype(np.float32)
    if mc.halt_mode == "ouro_deep_sup":
        params["core_exit_gate_b"] = np.array([float(mc.ouro_gate_bias_init)], dtype=np.float32)
        if mc.ouro_gate_use_causal_router_feats:
            params["core_exit_gate_wp"] = np.array([float(mc.ouro_gate_wp_init)], dtype=np.float32)
            params["core_exit_gate_wl"] = np.array([float(mc.ouro_gate_wl_init)], dtype=np.float32)
    return params


@dataclass
class Mamba2State:
    """Recurrent state for one Mamba-2 block (rolling conv history + FP32 SSM state)."""

    conv_state: Any
    ssm_state: Any

    @classmethod
    def zeros_numpy(cls, st: Mamba2StageConfig) -> Mamba2State:
        return cls(
            conv_state=np.zeros((1, int(st.d_conv) - 1, st.d_conv_ch), dtype=np.float64),
            ssm_state=np.zeros((1, st.nheads, int(st.headdim), int(st.d_state)), dtype=np.float64),
        )

    @classmethod
    def zeros_cuda(cls, st: Mamba2StageConfig, *, device: str = "cuda") -> Mamba2State:
        import sleek

        return cls(
            conv_state=sleek.zeros(1, int(st.d_conv) - 1, st.d_conv_ch, dtype=sleek.bfloat16, device=device),
            ssm_state=sleek.zeros(1, st.nheads, int(st.headdim), int(st.d_state), dtype=sleek.float32, device=device),
        )


@dataclass
class StageDecodeState:
    """Recurrent state for one H-Net Mamba-2 + Router + EMA stage (with strictly causal prev_chunk_len)."""

    enc_states: list[Mamba2State]
    dec_states: list[Mamba2State]
    prev_k_norm: Any
    ema_state: Any
    step_idx: Any
    chunk_count: Any
    last_chunk_start: Any = -1
    prev_chunk_len: Any = 6.0

    @classmethod
    def zeros_numpy(cls, st: Mamba2StageConfig) -> StageDecodeState:
        d = int(st.d_model)
        return cls(
            enc_states=[Mamba2State.zeros_numpy(st) for _ in range(st.num_encoder_layers)],
            dec_states=[Mamba2State.zeros_numpy(st) for _ in range(st.num_decoder_layers)],
            prev_k_norm=np.zeros((1, d), dtype=np.float64),
            ema_state=np.zeros((1, d), dtype=np.float64),
            step_idx=0,
            chunk_count=0,
            last_chunk_start=-1,
            prev_chunk_len=float(st.target_ratio),
        )

    @classmethod
    def zeros_cuda(cls, st: Mamba2StageConfig, *, device: str = "cuda") -> StageDecodeState:
        import sleek

        d = int(st.d_model)
        last_st = sleek.zeros(1, dtype=sleek.int32, device=device)
        last_st.fill_(-1)
        prev_l = sleek.zeros(1, dtype=sleek.float32, device=device)
        prev_l.fill_(float(st.target_ratio))
        return cls(
            enc_states=[Mamba2State.zeros_cuda(st, device=device) for _ in range(st.num_encoder_layers)],
            dec_states=[Mamba2State.zeros_cuda(st, device=device) for _ in range(st.num_decoder_layers)],
            prev_k_norm=sleek.zeros(1, d, dtype=sleek.float32, device=device),
            ema_state=sleek.zeros(1, d, dtype=sleek.float32, device=device),
            step_idx=sleek.zeros(1, dtype=sleek.int32, device=device),
            chunk_count=sleek.zeros(1, dtype=sleek.int32, device=device),
            last_chunk_start=last_st,
            prev_chunk_len=prev_l,
        )


@dataclass
class Decode2DState:
    """Complete recurrent state for 1-stage or 2-stage Looped H-Net Smol decoding."""

    stages: list[StageDecodeState]
    cache_a: Any  # [L, max_chunks_main, H_kv, Dh] or [L, max_chunks_main, D_l]
    cache_b: Any  # [L, max_chunks_main, H_kv, Dh] or [L, max_chunks_main, D_r]
    main_pos: Any
    chunk_depths: list[int] = field(default_factory=list)

    @classmethod
    def zeros_numpy(cls, cfg: Decode2DConfig) -> Decode2DState:
        mc = cfg.core
        m_cap = cfg.max_chunks_main
        if mc.kv_mode == "looped_mla":
            ca = np.zeros((mc.num_layers, m_cap, mc.kv_lora_rank), dtype=np.float64)
            cb = np.zeros((mc.num_layers, m_cap, mc.qk_rope_head_dim), dtype=np.float64)
        else:
            ca = np.zeros((mc.num_layers, m_cap, mc.num_kv_heads, mc.head_dim), dtype=np.float64)
            cb = np.zeros((mc.num_layers, m_cap, mc.num_kv_heads, mc.head_dim), dtype=np.float64)
        return cls(
            stages=[StageDecodeState.zeros_numpy(st) for st in cfg.stages],
            cache_a=ca,
            cache_b=cb,
            main_pos=0,
            chunk_depths=[],
        )

    @classmethod
    def zeros_cuda(cls, cfg: Decode2DConfig, *, device: str = "cuda") -> Decode2DState:
        import sleek

        mc = cfg.core
        m_cap = cfg.max_chunks_main
        if mc.kv_mode == "looped_mla":
            ca = sleek.zeros(mc.num_layers, m_cap, mc.kv_lora_rank, dtype=sleek.bfloat16, device=device)
            cb = sleek.zeros(mc.num_layers, m_cap, mc.qk_rope_head_dim, dtype=sleek.bfloat16, device=device)
        else:
            ca = sleek.zeros(mc.num_layers, m_cap, mc.num_kv_heads, mc.head_dim, dtype=sleek.bfloat16, device=device)
            cb = sleek.zeros(mc.num_layers, m_cap, mc.num_kv_heads, mc.head_dim, dtype=sleek.bfloat16, device=device)
        return cls(
            stages=[StageDecodeState.zeros_cuda(st, device=device) for st in cfg.stages],
            cache_a=ca,
            cache_b=cb,
            main_pos=sleek.zeros(1, dtype=sleek.int32, device=device),
            chunk_depths=[],
        )


def _rms_norm_f64(x: np.ndarray, w: np.ndarray, eps: float) -> np.ndarray:
    ms = np.mean(x * x, axis=-1, keepdims=True)
    return (x / np.sqrt(ms + float(eps))) * w


def _rope_neox_vec_f64(x: np.ndarray, cs_row: np.ndarray) -> np.ndarray:
    half = x.shape[-1] // 2
    c = cs_row[:half]
    s = cs_row[half:]
    x0 = x[..., :half]
    x1 = x[..., half:]
    return np.concatenate([x0 * c - x1 * s, x0 * s + x1 * c], axis=-1)


def _swiglu_f64(g: np.ndarray, u: np.ndarray) -> np.ndarray:
    sig = 1.0 / (1.0 + np.exp(np.clip(-g, -88.0, 88.0)))
    return (g * sig) * u


def _mamba2_step_f64(
    u_t: np.ndarray,
    params: dict[str, np.ndarray],
    mstate: Mamba2State,
    st: Mamba2StageConfig,
    prefix: str,
    *,
    bf16_round: bool = False,
) -> np.ndarray:
    rnd = _round_bf16_np if bf16_round else (lambda a: np.asarray(a, dtype=np.float64))
    d_inner = st.d_inner
    d_conv_ch = st.d_conv_ch
    h = st.nheads
    p_dim = int(st.headdim)
    g_dim = int(st.ngroups)
    n_dim = int(st.d_state)
    gn = g_dim * n_dim

    norm_w = rnd(params[f"{prefix}norm_w"])
    conv_w = rnd(params[f"{prefix}conv_w"])
    conv_b = rnd(params[f"{prefix}conv_b"])
    a_neg = -np.exp(np.asarray(params[f"{prefix}A_log"], dtype=np.float64))
    d_skip = np.asarray(params[f"{prefix}D"], dtype=np.float64)
    dt_bias = np.asarray(params[f"{prefix}dt_bias"], dtype=np.float64)
    out_proj = rnd(params[f"{prefix}out_proj"])

    h_norm = rnd(_rms_norm_f64(rnd(u_t), norm_w, st.rms_norm_eps))
    if st.split_dt_proj or f"{prefix}in_proj_zxbc" in params:
        in_zxbc = rnd(params[f"{prefix}in_proj_zxbc"])
        dt_w = rnd(params[f"{prefix}dt_proj"])
        proj_zxbc = rnd(h_norm @ in_zxbc.T)
        z_t = proj_zxbc[:, :d_inner].reshape(1, 1, h, p_dim)
        xbc_t = proj_zxbc[:, d_inner:]
        dt_t = rnd(h_norm @ dt_w.T).reshape(1, 1, h)
    else:
        in_proj = rnd(params[f"{prefix}in_proj"])
        proj = rnd(h_norm @ in_proj.T)
        z_t = proj[:, :d_inner].reshape(1, 1, h, p_dim)
        xbc_t = proj[:, d_inner : d_inner + d_conv_ch]
        dt_t = proj[:, d_inner + d_conv_ch :].reshape(1, 1, h)

    xbc_conv_t, next_conv = causal_conv1d_step_reference_f64(
        xbc_t, conv_w, mstate.conv_state, conv_b, silu=True
    )
    xbc_conv_t = rnd(xbc_conv_t)
    x_t = xbc_conv_t[:, :d_inner].reshape(1, 1, h, p_dim)
    b_t = xbc_conv_t[:, d_inner : d_inner + gn].reshape(1, 1, g_dim, n_dim)
    c_t = xbc_conv_t[:, d_inner + gn :].reshape(1, 1, g_dim, n_dim)

    y_ssd, next_ssm = mamba2_ssd_reference_f64(
        x_t,
        dt_t,
        a_neg,
        b_t,
        c_t,
        D=d_skip,
        z=z_t,
        dt_bias=dt_bias,
        dt_softplus=True,
        initial_states=mstate.ssm_state,
        return_final_states=True,
    )
    y_proj = rnd(rnd(y_ssd[:, 0].reshape(1, d_inner)) @ out_proj.T)
    y_out = rnd(rnd(u_t) + y_proj)
    mstate.conv_state[...] = rnd(next_conv) if bf16_round else next_conv
    mstate.ssm_state[...] = next_ssm
    return y_out


def _router_step_f64(
    x_enc: np.ndarray,
    params: dict[str, np.ndarray],
    st_state: StageDecodeState,
    st: Mamba2StageConfig,
    *,
    eps: float = 1e-6,
    bf16_round: bool = False,
) -> tuple[float, int]:
    rnd = _round_bf16_np if bf16_round else (lambda a: np.asarray(a, dtype=np.float64))
    si = st.stage_idx
    wq = rnd(params[f"s{si}_router_W_q"])
    wk = rnd(params[f"s{si}_router_W_k"])
    q = rnd(x_enc @ wq.T)
    k = rnd(x_enc @ wk.T)
    q_n = q / np.sqrt(np.sum(q * q, axis=-1, keepdims=True) + float(eps))
    k_n = k / np.sqrt(np.sum(k * k, axis=-1, keepdims=True) + float(eps))
    if int(st_state.step_idx) == 0:
        p_t = 1.0
    else:
        cos_v = float(np.sum(q_n * st_state.prev_k_norm))
        p_t = 0.5 * (1.0 - cos_v)
    cur_pos = int(st_state.step_idx)
    b_raw = 1 if (cur_pos == 0 or p_t >= 0.5) else 0
    b_eff = 1 if (b_raw == 1 and int(st_state.chunk_count) < int(st.max_chunks)) else 0
    if b_eff == 1:
        if int(st_state.last_chunk_start) >= 0:
            st_state.prev_chunk_len = float(max(1, cur_pos - int(st_state.last_chunk_start)))
        else:
            st_state.prev_chunk_len = float(st.target_ratio)
        st_state.last_chunk_start = cur_pos
    st_state.prev_k_norm[...] = k_n
    st_state.step_idx = cur_pos + 1
    st_state.chunk_count = int(st_state.chunk_count) + b_eff
    return float(p_t), int(b_eff)


def _core_single_iter_f64(
    h_cur: np.ndarray,
    h_pre: np.ndarray,
    params: dict[str, np.ndarray],
    state: Decode2DState,
    cfg: Decode2DConfig,
    rope_cs: np.ndarray,
    *,
    bf16_round: bool = False,
) -> tuple[np.ndarray, list[np.ndarray], list[np.ndarray]]:
    """Run ONE 4-layer ``[R,R,R,N]`` Smol core iteration without mutating committed KV cache."""
    rnd = _round_bf16_np if bf16_round else (lambda a: np.asarray(a, dtype=np.float64))
    mc = cfg.core
    pos = min(int(state.main_pos), cfg.max_chunks_main - 1)
    cs_row = np.asarray(rope_cs[pos], dtype=np.float64)

    if mc.use_input_injection:
        w_adapt = rnd(params["core_w_adapt"])
        h_mix = float(mc.inject_alpha) * h_cur + float(mc.inject_beta) * h_pre
        h = rnd(_rms_norm_f64(h_mix, w_adapt, mc.rms_norm_eps))
    else:
        h = h_cur.copy()

    cur_a_list: list[np.ndarray] = []
    cur_b_list: list[np.ndarray] = []

    for li in range(mc.num_layers):
        use_rope = mc.layer_uses_rope(li)
        h_n1 = rnd(_rms_norm_f64(h, rnd(params[f"core_l{li}_norm1"]), mc.rms_norm_eps))

        if mc.kv_mode == "looped_mla":
            Hq, Dl, Dr = int(mc.num_heads), int(mc.kv_lora_rank), int(mc.qk_rope_head_dim)
            scale = 1.0 / math.sqrt(float(Dl + Dr))
            qn = rnd(h_n1 @ rnd(params[f"core_l{li}_wq_nope"]).T).reshape(Hq, Dl)
            qp = rnd(h_n1 @ rnd(params[f"core_l{li}_wq_pe"]).T).reshape(Hq, Dr)
            ckv = rnd(h_n1 @ rnd(params[f"core_l{li}_wkv_lat"]).T).reshape(Dl)
            kpe = rnd(h_n1 @ rnd(params[f"core_l{li}_wk_pe"]).T).reshape(Dr)
            if use_rope:
                qp = _rope_neox_vec_f64(qp, cs_row)
                kpe = rnd(_rope_neox_vec_f64(kpe, cs_row))
            cur_a_list.append(ckv)
            cur_b_list.append(kpe)

            if pos > 0:
                c_seq = np.concatenate([state.cache_a[li, :pos], ckv[None, :]], axis=0)
                k_seq = np.concatenate([state.cache_b[li, :pos], kpe[None, :]], axis=0)
            else:
                c_seq = ckv[None, :]
                k_seq = kpe[None, :]
            attn_out = np.zeros((Hq, Dl), dtype=np.float64)
            for hd in range(Hq):
                sc = (c_seq @ qn[hd] + k_seq @ qp[hd]) * scale
                mx = float(np.max(sc))
                ex = np.exp(np.clip(sc - mx, -88.0, 88.0))
                probs = ex / np.sum(ex)
                attn_out[hd] = probs @ c_seq
            attn_flat = rnd(attn_out.reshape(1, Hq * Dl))
        else:
            Hq, Hkv, Dh = int(mc.num_heads), int(mc.num_kv_heads), int(mc.head_dim)
            grp = Hq // Hkv
            scale = 1.0 / math.sqrt(float(Dh))
            q = rnd(h_n1 @ rnd(params[f"core_l{li}_wq"]).T).reshape(Hq, Dh)
            k = rnd(h_n1 @ rnd(params[f"core_l{li}_wk"]).T).reshape(Hkv, Dh)
            v = rnd(h_n1 @ rnd(params[f"core_l{li}_wv"]).T).reshape(Hkv, Dh)
            if use_rope:
                q = _rope_neox_vec_f64(q, cs_row)
                k = rnd(_rope_neox_vec_f64(k, cs_row))
            cur_a_list.append(k)
            cur_b_list.append(v)

            attn_out = np.zeros((Hq, Dh), dtype=np.float64)
            for hd in range(Hq):
                kvh = hd // grp
                if pos > 0:
                    k_seq = np.concatenate([state.cache_a[li, :pos, kvh], k[kvh : kvh + 1]], axis=0)
                    v_seq = np.concatenate([state.cache_b[li, :pos, kvh], v[kvh : kvh + 1]], axis=0)
                else:
                    k_seq = k[kvh : kvh + 1]
                    v_seq = v[kvh : kvh + 1]
                sc = (k_seq @ q[hd]) * scale
                mx = float(np.max(sc))
                ex = np.exp(np.clip(sc - mx, -88.0, 88.0))
                probs = ex / np.sum(ex)
                attn_out[hd] = probs @ v_seq
            attn_flat = rnd(attn_out.reshape(1, Hq * Dh))

        o_proj = rnd(attn_flat @ rnd(params[f"core_l{li}_wo"]).T)
        h = rnd(h + float(mc.residual_scale) * o_proj)

        h_n2 = rnd(_rms_norm_f64(h, rnd(params[f"core_l{li}_norm2"]), mc.rms_norm_eps))
        gate = rnd(h_n2 @ rnd(params[f"core_l{li}_wgate"]).T)
        up = rnd(h_n2 @ rnd(params[f"core_l{li}_wup"]).T)
        ffn_mid = rnd(_swiglu_f64(gate, up))
        ffn_out = rnd(ffn_mid @ rnd(params[f"core_l{li}_wdown"]).T)
        h = rnd(h + float(mc.residual_scale) * ffn_out)

    return h, cur_a_list, cur_b_list


def _causal_pchunk_target_depth_f64(
    p_chunk: float,
    prev_chunk_len: float,
    *,
    target_ratio: float,
    r_max: int,
    p_weight: float = 0.65,
    len_weight: float = 0.35,
) -> tuple[int, float]:
    """Strictly causal spatial-surprise -> discrete decode depth ``r_target in [1, r_max]``."""
    nt = float(target_ratio)
    log1p_n = math.log1p(nt)
    denom = max(log1p_n - math.log(2.0), 1e-6)
    s_len = min(max(0.5 + 0.5 * (log1p_n - math.log1p(max(1.0, float(prev_chunk_len)))) / denom, 0.0), 1.0)
    s_prob = min(max(2.0 * (float(p_chunk) - 0.5), 0.0), 1.0)
    w_tot = max(float(p_weight) + float(len_weight), 1e-12)
    surprise = min(max((float(p_weight) * s_prob + float(len_weight) * s_len) / w_tot, 0.0), 1.0)
    r_tgt = 1 + round(surprise * float(max(0, int(r_max) - 1)))
    r_tgt = max(1, min(int(r_max), r_tgt))
    return r_tgt, surprise


def _run_looped_core_f64(
    h_pre: np.ndarray,
    params: dict[str, np.ndarray],
    state: Decode2DState,
    cfg: Decode2DConfig,
    rope_cs: np.ndarray,
    *,
    p_chunk: float = 1.0,
    prev_chunk_len: float | None = None,
    active_depth: int | None = None,
    bf16_round: bool = False,
) -> tuple[np.ndarray, int]:
    """Run ``Stage 1a/2 (WHILE)`` + ``Stage 1b/3 (IF terminal KV commit)`` in exact ``float64``."""
    rnd = _round_bf16_np if bf16_round else (lambda a: np.asarray(a, dtype=np.float64))
    mc = cfg.core
    h_cur = h_pre.copy()
    ouro_cum = 0.0
    iters_done = 0
    cur_a_last: list[np.ndarray] = []
    cur_b_last: list[np.ndarray] = []
    w_gate = np.asarray(params["core_w_exit_gate"], dtype=np.float64)
    target_ratio = float(cfg.stages[-1].target_ratio)
    eff_prev_len = target_ratio if prev_chunk_len is None else float(prev_chunk_len)

    # Precompute target depth for deterministic strictly causal depth policies
    if mc.halt_mode == "causal_pchunk_depth":
        r_causal_target, _ = _causal_pchunk_target_depth_f64(
            p_chunk,
            eff_prev_len,
            target_ratio=target_ratio,
            r_max=int(mc.r_max),
            p_weight=float(mc.causal_depth_p_weight),
            len_weight=float(mc.causal_depth_len_weight),
        )
    else:
        r_causal_target = int(mc.r_max)

    if mc.halt_mode == "random_depth":
        r_rand_target = int(
            active_depth
            if active_depth is not None
            else (mc.random_depth_active if mc.random_depth_active is not None else mc.r_max)
        )
        r_rand_target = max(1, min(int(mc.r_max), r_rand_target))
    else:
        r_rand_target = int(mc.r_max)

    b_gate_val = (
        float(np.asarray(params["core_exit_gate_b"], dtype=np.float64).reshape(-1)[0])
        if "core_exit_gate_b" in params
        else float(mc.ouro_gate_bias_init)
    )
    wp_val = (
        float(np.asarray(params["core_exit_gate_wp"], dtype=np.float64).reshape(-1)[0])
        if "core_exit_gate_wp" in params
        else float(mc.ouro_gate_wp_init)
    )
    wl_val = (
        float(np.asarray(params["core_exit_gate_wl"], dtype=np.float64).reshape(-1)[0])
        if "core_exit_gate_wl" in params
        else float(mc.ouro_gate_wl_init)
    )

    for _k in range(int(mc.r_max)):
        h_prev = h_cur
        h_cur, cur_a_last, cur_b_last = _core_single_iter_f64(
            h_cur, h_pre, params, state, cfg, rope_cs, bf16_round=bf16_round
        )
        iters_done += 1

        if mc.halt_mode == "convergence":
            diff_sq = float(np.sum((h_cur - h_prev) ** 2))
            norm_sq = float(np.sum(h_cur**2))
            ratio = diff_sq / (norm_sq + float(mc.convergence_eps))
            if ratio <= float(mc.convergence_tol) ** 2:
                break
        elif mc.halt_mode == "ouro":
            z = float(np.dot(h_cur.reshape(-1), w_gate)) + float(mc.ouro_gate_bias_init)
            p_exit = 1.0 / (1.0 + math.exp(max(-88.0, min(88.0, -z))))
            ouro_cum = ouro_cum + (1.0 - ouro_cum) * p_exit
            if ouro_cum >= float(mc.ouro_threshold):
                break
        elif mc.halt_mode == "ouro_deep_sup":
            z = float(np.dot(h_cur.reshape(-1), w_gate)) + b_gate_val
            if mc.ouro_gate_use_causal_router_feats:
                p_feat = float(p_chunk) - (1.0 / max(target_ratio, 1e-6))
                len_feat = math.log1p(max(1.0, eff_prev_len)) / max(math.log1p(target_ratio), 1e-6)
                z += wp_val * p_feat + wl_val * len_feat
            p_exit = 1.0 / (1.0 + math.exp(max(-88.0, min(88.0, -z))))
            ouro_cum = ouro_cum + (1.0 - ouro_cum) * p_exit
            if ouro_cum >= float(mc.ouro_threshold):
                break
        elif (mc.halt_mode == "causal_pchunk_depth" and iters_done >= r_causal_target) or (
            mc.halt_mode == "random_depth" and iters_done >= r_rand_target
        ):
            break

    # Stage 1b/3: Terminal-only KV commit + main_pos++ + main_final_norm
    pos = int(state.main_pos)
    if pos < cfg.max_chunks_main and cur_a_last:
        for li in range(mc.num_layers):
            state.cache_a[li, pos] = cur_a_last[li]
            state.cache_b[li, pos] = cur_b_last[li]
        state.main_pos = pos + 1
        state.chunk_depths.append(iters_done)

    h_out = rnd(_rms_norm_f64(h_cur, rnd(params["main_final_norm"]), mc.rms_norm_eps))
    return h_out, iters_done


def _pad_or_slice_f64(x: np.ndarray, d_out: int) -> np.ndarray:
    d_in = int(x.shape[-1])
    if d_out == d_in:
        return x.copy()
    if d_out < d_in:
        return x[:, :d_out].copy()
    out = np.zeros((x.shape[0], d_out), dtype=np.float64)
    out[:, :d_in] = x
    return out


def decode_2d_step_ref_f64(
    cfg: Decode2DConfig,
    params: dict[str, np.ndarray],
    state: Decode2DState,
    byte_id: int,
    rope_cs: np.ndarray,
    *,
    active_depth: int | None = None,
    bf16_round: bool = False,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Run one exact ``float64`` 2-D adaptive byte decode step -> ``(logits[V], step_info)``."""
    rnd = _round_bf16_np if bf16_round else (lambda a: np.asarray(a, dtype=np.float64))
    emb_w = rnd(params["byte_embed"])
    tok = max(0, min(int(byte_id), int(cfg.vocab_size) - 1))
    x0 = emb_w[tok : tok + 1]

    # Stage 0: Enc0 + Router0
    st0 = cfg.stages[0]
    h0 = x0
    for li in range(st0.num_encoder_layers):
        h0 = _mamba2_step_f64(h0, params, state.stages[0].enc_states[li], st0, f"s0_enc{li}_", bf16_round=bf16_round)
    p0, b0 = _router_step_f64(h0, params, state.stages[0], st0, bf16_round=bf16_round)

    b1 = 0
    p1 = 0.0
    iters_exec = 0

    if cfg.num_stages == 1:
        if b0 == 1:
            h_pre = _pad_or_slice_f64(h0, cfg.core.d_model)
            z_main, iters_exec = _run_looped_core_f64(
                h_pre,
                params,
                state,
                cfg,
                rope_cs,
                p_chunk=p0,
                prev_chunk_len=float(state.stages[0].prev_chunk_len),
                active_depth=active_depth,
                bf16_round=bf16_round,
            )
            z_chunk = _pad_or_slice_f64(z_main, st0.d_model)
            state.stages[0].ema_state[...] = gated_ema_step_reference_f64(
                state.stages[0].ema_state, z_chunk, np.array([p0], dtype=np.float64)
            )
    else:
        st1 = cfg.stages[1]
        if b0 == 1:
            # Stage 1: Pad + Enc1 + Router1
            h1 = _pad_or_slice_f64(h0, st1.d_model)
            for li in range(st1.num_encoder_layers):
                h1 = _mamba2_step_f64(
                    h1, params, state.stages[1].enc_states[li], st1, f"s1_enc{li}_", bf16_round=bf16_round
                )
            p1, b1 = _router_step_f64(h1, params, state.stages[1], st1, bf16_round=bf16_round)

            if b1 == 1:
                # Stages 2 & 3: Looped core WHILE + terminal KV commit + EMA1
                h_pre = _pad_or_slice_f64(h1, cfg.core.d_model)
                z_main, iters_exec = _run_looped_core_f64(
                    h_pre,
                    params,
                    state,
                    cfg,
                    rope_cs,
                    p_chunk=p1,
                    prev_chunk_len=float(state.stages[1].prev_chunk_len),
                    active_depth=active_depth,
                    bf16_round=bf16_round,
                )
                z_chunk1 = _pad_or_slice_f64(z_main, st1.d_model)
                state.stages[1].ema_state[...] = gated_ema_step_reference_f64(
                    state.stages[1].ema_state, z_chunk1, np.array([p1], dtype=np.float64)
                )

            # Stage 4: DeChunk1 + Dec1 + Slice + EMA0
            res1 = rnd(h1 @ rnd(params["s1_dechunk_res_proj"]).T)
            h_dec1 = rnd(_rms_norm_f64(rnd(res1 + state.stages[1].ema_state), rnd(params["s1_dechunk_norm_w"]), st1.rms_norm_eps))
            for li in range(st1.num_decoder_layers):
                h_dec1 = _mamba2_step_f64(
                    h_dec1, params, state.stages[1].dec_states[li], st1, f"s1_dec{li}_", bf16_round=bf16_round
                )
            z_chunk0 = _pad_or_slice_f64(h_dec1, st0.d_model)
            state.stages[0].ema_state[...] = gated_ema_step_reference_f64(
                state.stages[0].ema_state, z_chunk0, np.array([p0], dtype=np.float64)
            )

    # Final unconditional stage: DeChunk0 + Dec0 + FinalNorm + LMHead
    res0 = rnd(h0 @ rnd(params["s0_dechunk_res_proj"]).T)
    h_dec0 = rnd(_rms_norm_f64(rnd(res0 + state.stages[0].ema_state), rnd(params["s0_dechunk_norm_w"]), st0.rms_norm_eps))
    for li in range(st0.num_decoder_layers):
        h_dec0 = _mamba2_step_f64(
            h_dec0, params, state.stages[0].dec_states[li], st0, f"s0_dec{li}_", bf16_round=bf16_round
        )
    h_final = rnd(_rms_norm_f64(h_dec0, rnd(params["final_norm"]), cfg.rms_norm_eps))
    lm_w = emb_w if cfg.tie_embeddings else rnd(params["lm_head"])
    logits = (h_final @ lm_w.T).reshape(int(cfg.vocab_size))
    bounds = (b0,) if cfg.num_stages == 1 else (b0, b1)
    probs = (p0,) if cfg.num_stages == 1 else (p0, p1)
    return logits, {
        "boundaries": bounds,
        "probs": probs,
        "iters_executed": iters_exec,
        "main_executed": bool(b0 == 1 if cfg.num_stages == 1 else (b0 == 1 and b1 == 1)),
    }


def decode_2d_sequence_ref_f64(
    cfg: Decode2DConfig,
    params: dict[str, np.ndarray],
    byte_ids: Sequence[int] | np.ndarray,
    rope_cs: np.ndarray | None = None,
    *,
    active_depth: int | None = None,
    bf16_round: bool = False,
) -> tuple[np.ndarray, list[dict[str, Any]], Decode2DState]:
    """Decode a full byte sequence step-by-step in exact ``float64``."""
    ids = [int(v) for v in np.asarray(byte_ids).reshape(-1)]
    rope_dim = cfg.core.qk_rope_head_dim if cfg.core.kv_mode == "looped_mla" else cfg.core.head_dim
    eff_rope = build_rope_cos_sin_f32(cfg.max_chunks_main, rope_dim, theta=cfg.core.rope_theta) if rope_cs is None else rope_cs
    state = Decode2DState.zeros_numpy(cfg)
    logits_list: list[np.ndarray] = []
    infos: list[dict[str, Any]] = []
    for tok in ids:
        lg, info = decode_2d_step_ref_f64(
            cfg, params, state, tok, eff_rope, active_depth=active_depth, bf16_round=bf16_round
        )
        logits_list.append(lg)
        infos.append(info)
    return np.stack(logits_list, axis=0), infos, state


def verify_decode_2d_causality_f64(
    cfg: Decode2DConfig,
    params: dict[str, np.ndarray],
    byte_ids: Sequence[int] | np.ndarray,
    *,
    cut_pos: int | None = None,
) -> dict[str, Any]:
    """Prove exact mathematical causality: mutating bytes ``[cut_pos+1..]`` yields ``0.0`` diff on ``[0..cut_pos]``."""
    ids_a = np.asarray(byte_ids, dtype=np.int32).reshape(-1).copy()
    seq_len = int(ids_a.shape[0])
    cut = (seq_len // 2) if cut_pos is None else int(cut_pos)
    ids_b = ids_a.copy()
    ids_b[cut + 1 :] = (ids_b[cut + 1 :] + 73) % int(cfg.vocab_size)

    logits_a, infos_a, _ = decode_2d_sequence_ref_f64(cfg, params, ids_a)
    logits_b, infos_b, _ = decode_2d_sequence_ref_f64(cfg, params, ids_b)

    prefix_diff = float(np.max(np.abs(logits_a[: cut + 1] - logits_b[: cut + 1])))
    bounds_match = [inf["boundaries"] for inf in infos_a[: cut + 1]] == [
        inf["boundaries"] for inf in infos_b[: cut + 1]
    ]
    iters_match = [inf["iters_executed"] for inf in infos_a[: cut + 1]] == [
        inf["iters_executed"] for inf in infos_b[: cut + 1]
    ]
    return {
        "cut_pos": cut,
        "seq_len": seq_len,
        "max_prefix_diff": prefix_diff,
        "boundaries_match": bounds_match,
        "iters_match": iters_match,
        "strictly_causal": (prefix_diff == 0.0 and bounds_match and iters_match),
    }


def verify_r1_matches_nonlooped_hnet_f64(
    cfg: Decode2DConfig,
    params: dict[str, np.ndarray],
    byte_ids: Sequence[int] | np.ndarray,
) -> dict[str, Any]:
    """Prove ``r_max=1`` (without Huginn injection) matches standalone non-looped H-Net decode to ``0.0``."""
    cfg_r1 = replace(
        cfg,
        core=replace(cfg.core, r_max=1, use_input_injection=False, halt_mode="none"),
    )
    rope_dim = cfg_r1.core.qk_rope_head_dim if cfg_r1.core.kv_mode == "looped_mla" else cfg_r1.core.head_dim
    rope_cs = build_rope_cos_sin_f32(cfg_r1.max_chunks_main, rope_dim, theta=cfg_r1.core.rope_theta)
    logits_loop, infos_loop, _ = decode_2d_sequence_ref_f64(cfg_r1, params, byte_ids, rope_cs)

    # Standalone non-looped single-pass H-Net decode (no WHILE recurrence)
    state_ref = Decode2DState.zeros_numpy(cfg_r1)
    emb_w = np.asarray(params["byte_embed"], dtype=np.float64)
    lm_w = emb_w if cfg_r1.tie_embeddings else np.asarray(params["lm_head"], dtype=np.float64)
    logits_ref_list: list[np.ndarray] = []
    for tok in [int(v) for v in np.asarray(byte_ids).reshape(-1)]:
        h0 = emb_w[tok : tok + 1]
        st0 = cfg_r1.stages[0]
        for li in range(st0.num_encoder_layers):
            h0 = _mamba2_step_f64(h0, params, state_ref.stages[0].enc_states[li], st0, f"s0_enc{li}_")
        p0, b0 = _router_step_f64(h0, params, state_ref.stages[0], st0)

        def _nonlooped_main(h_in: np.ndarray) -> np.ndarray:
            h_out_cur, ca, cb = _core_single_iter_f64(h_in, h_in, params, state_ref, cfg_r1, rope_cs)
            pos = int(state_ref.main_pos)
            if pos < cfg_r1.max_chunks_main:
                for li in range(cfg_r1.core.num_layers):
                    state_ref.cache_a[li, pos] = ca[li]
                    state_ref.cache_b[li, pos] = cb[li]
                state_ref.main_pos = pos + 1
            return _rms_norm_f64(h_out_cur, np.asarray(params["main_final_norm"], dtype=np.float64), cfg_r1.core.rms_norm_eps)

        if cfg_r1.num_stages == 1:
            if b0 == 1:
                z_main = _nonlooped_main(_pad_or_slice_f64(h0, cfg_r1.core.d_model))
                state_ref.stages[0].ema_state[...] = gated_ema_step_reference_f64(
                    state_ref.stages[0].ema_state, _pad_or_slice_f64(z_main, st0.d_model), np.array([p0], dtype=np.float64)
                )
        else:
            st1 = cfg_r1.stages[1]
            if b0 == 1:
                h1 = _pad_or_slice_f64(h0, st1.d_model)
                for li in range(st1.num_encoder_layers):
                    h1 = _mamba2_step_f64(h1, params, state_ref.stages[1].enc_states[li], st1, f"s1_enc{li}_")
                p1, b1 = _router_step_f64(h1, params, state_ref.stages[1], st1)
                if b1 == 1:
                    z_main = _nonlooped_main(_pad_or_slice_f64(h1, cfg_r1.core.d_model))
                    state_ref.stages[1].ema_state[...] = gated_ema_step_reference_f64(
                        state_ref.stages[1].ema_state, _pad_or_slice_f64(z_main, st1.d_model), np.array([p1], dtype=np.float64)
                    )
                res1 = h1 @ np.asarray(params["s1_dechunk_res_proj"], dtype=np.float64).T
                h_dec1 = _rms_norm_f64(res1 + state_ref.stages[1].ema_state, np.asarray(params["s1_dechunk_norm_w"], dtype=np.float64), st1.rms_norm_eps)
                for li in range(st1.num_decoder_layers):
                    h_dec1 = _mamba2_step_f64(h_dec1, params, state_ref.stages[1].dec_states[li], st1, f"s1_dec{li}_")
                state_ref.stages[0].ema_state[...] = gated_ema_step_reference_f64(
                    state_ref.stages[0].ema_state, _pad_or_slice_f64(h_dec1, st0.d_model), np.array([p0], dtype=np.float64)
                )

        res0 = h0 @ np.asarray(params["s0_dechunk_res_proj"], dtype=np.float64).T
        h_dec0 = _rms_norm_f64(res0 + state_ref.stages[0].ema_state, np.asarray(params["s0_dechunk_norm_w"], dtype=np.float64), st0.rms_norm_eps)
        for li in range(st0.num_decoder_layers):
            h_dec0 = _mamba2_step_f64(h_dec0, params, state_ref.stages[0].dec_states[li], st0, f"s0_dec{li}_")
        h_final = _rms_norm_f64(h_dec0, np.asarray(params["final_norm"], dtype=np.float64), cfg_r1.rms_norm_eps)
        logits_ref_list.append((h_final @ lm_w.T).reshape(int(cfg_r1.vocab_size)))

    logits_ref = np.stack(logits_ref_list, axis=0)
    max_diff = float(np.max(np.abs(logits_loop - logits_ref)))
    all_r1 = all((inf["iters_executed"] == (1 if inf["main_executed"] else 0)) for inf in infos_loop)
    return {"max_diff": max_diff, "all_r1_iters": all_r1, "exact_match": (max_diff == 0.0 and all_r1)}


# ---------------------------------------------------------------------------
# 6. Flat Depth-1 Staged Conditional Plan (Pure CPU, CUDA 13.5 Legal)
# ---------------------------------------------------------------------------


class _DryRunStageGraph:
    """CPU-only placeholder graph summary for dry-run ``plan_decode_2d_graph`` validation."""

    def __init__(self, kernel_nodes: int) -> None:
        self._summary = {"kernel": int(kernel_nodes)}

    def node_summary(self) -> dict[str, int]:
        return dict(self._summary)


class _DryRunTensorFlag:
    """CPU-only placeholder int32[1] flag for dry-run ``StageSpec`` validation."""

    def __init__(self, name: str) -> None:
        self.name = name
        self.shape = (1,)
        self.dtype = "int32"
        self.is_cuda = True

    def numel(self) -> int:
        return 1

    def data_ptr(self) -> int:
        return 0

    def __repr__(self) -> str:
        return f"DryRunFlag({self.name!r})"


def plan_decode_2d_graph(
    cfg: Decode2DConfig,
    *,
    stage_graphs: Sequence[Any] | None = None,
    flags: tuple[Any, ...] | None = None,
    continue_flag: Any = None,
    step_idx: Any = None,
    max_iters: int | Any | None = None,
    expected_body_us: float | None = None,
    warn: bool = False,
) -> StagedConditionalPlan:
    """Build and validate the flat depth-1 ``StagedConditionalPlan`` for 1-stage (4 stages) or 2-stage (6 stages).

    - **1-stage (4 flat stages, ``max_conditional_depth == 1``)**:
      ``[0] child (enc0+router0+prep) -> [1] gated WHILE (flag=b0) -> [2] IF (flag=b0, commit+ema0) -> [3] child (dechunk0+dec0+lm)``
    - **2-stage (6 flat stages, ``max_conditional_depth == 1``)**:
      ``[0] child (enc0+router0) -> [1] IF (flag=b0, enc1+router1+prep) -> [2] gated WHILE (flag=b0, flag_b=b1) ->``
      ``[3] IF (flag=b0, flag_b=b1, commit+ema1) -> [4] IF (flag=b0, dechunk1+dec1+ema0) -> [5] child (dechunk0+dec0+lm)``
    """
    eff_max_iters = int(cfg.core.r_max) if max_iters is None else max_iters
    cont = _DryRunTensorFlag("continue_flag") if continue_flag is None else continue_flag
    step = _DryRunTensorFlag("loop_step") if step_idx is None else step_idx
    core_k = 2 + cfg.core.num_layers * 11 + 1

    if cfg.num_stages == 1:
        st0 = cfg.stages[0]
        graphs = (
            tuple(stage_graphs)
            if stage_graphs is not None
            else (
                _DryRunStageGraph(1 + st0.num_encoder_layers * 8 + 4),
                _DryRunStageGraph(core_k),
                _DryRunStageGraph(4),
                _DryRunStageGraph(4 + st0.num_decoder_layers * 8 + 3),
            )
        )
        if len(graphs) != 4:
            raise ValueError(f"1-stage 2-D decode expects 4 stage graphs, got {len(graphs)}")
        b0 = flags[0] if flags is not None else _DryRunTensorFlag("b0_flag")
        specs = (
            StageSpec(name="stage0_enc0_router0_prep", graph=graphs[0], kind="child"),
            StageSpec(
                name="stage1a_looped_core_while",
                graph=graphs[1],
                flag=b0,
                kind="while",
                max_iters=eff_max_iters,
                continue_flag=cont,
                step_idx=step,
            ),
            StageSpec(name="stage1b_commit_kv_ema0", graph=graphs[2], flag=b0, kind="if"),
            StageSpec(name="stage2_dechunk0_dec0_lm", graph=graphs[3], kind="child"),
        )
    else:
        st0, st1 = cfg.stages[0], cfg.stages[1]
        graphs = (
            tuple(stage_graphs)
            if stage_graphs is not None
            else (
                _DryRunStageGraph(1 + st0.num_encoder_layers * 8 + 3),
                _DryRunStageGraph(2 + st1.num_encoder_layers * 8 + 3),
                _DryRunStageGraph(core_k),
                _DryRunStageGraph(4),
                _DryRunStageGraph(4 + st1.num_decoder_layers * 8 + 2),
                _DryRunStageGraph(4 + st0.num_decoder_layers * 8 + 3),
            )
        )
        if len(graphs) != 6:
            raise ValueError(f"2-stage 2-D decode expects 6 stage graphs, got {len(graphs)}")
        b0 = flags[0] if flags is not None else _DryRunTensorFlag("b0_flag")
        b1 = flags[1] if (flags is not None and len(flags) > 1) else _DryRunTensorFlag("b1_flag")
        specs = (
            StageSpec(name="stage0_enc0_router0", graph=graphs[0], kind="child"),
            StageSpec(name="stage1_enc1_router1_prep", graph=graphs[1], flag=b0, kind="if"),
            StageSpec(
                name="stage2_looped_core_while",
                graph=graphs[2],
                flag=b0,
                flag_b=b1,
                kind="while",
                max_iters=eff_max_iters,
                continue_flag=cont,
                step_idx=step,
            ),
            StageSpec(name="stage3_commit_kv_ema1", graph=graphs[3], flag=b0, flag_b=b1, kind="if"),
            StageSpec(name="stage4_dechunk1_dec1_ema0", graph=graphs[4], flag=b0, kind="if"),
            StageSpec(name="stage5_dechunk0_dec0_lm", graph=graphs[5], kind="child"),
        )

    return plan_staged_conditional_graph(
        specs,
        expected_body_us=expected_body_us,
        allow_nested_conditional=False,
        context=f"Decode2DGpu({cfg.name})",
        warn=warn,
    )


# ---------------------------------------------------------------------------
# 7. GPU Static-Slab Zero-Host-Sync 2-D Adaptive Byte Decoder
# ---------------------------------------------------------------------------


@dataclass
class _Mamba2StepWorkspace:
    h_norm: Any
    proj: Any
    z: Any
    xbc: Any
    dt: Any
    xbc_conv: Any
    x: Any
    B_ssm: Any
    C_ssm: Any
    y_ssd: Any
    y_proj: Any

    @classmethod
    def allocate(cls, st: Mamba2StageConfig, *, device: str = "cuda") -> _Mamba2StepWorkspace:
        import sleek

        d = int(st.d_model)
        gn = int(st.ngroups) * int(st.d_state)
        proj_w = st.d_in_proj_zxbc if st.split_dt_proj else st.d_in_proj
        return cls(
            h_norm=sleek.zeros(1, d, dtype=sleek.bfloat16, device=device),
            proj=sleek.zeros(1, proj_w, dtype=sleek.bfloat16, device=device),
            z=sleek.zeros(1, st.d_inner, dtype=sleek.bfloat16, device=device),
            xbc=sleek.zeros(1, st.d_conv_ch, dtype=sleek.bfloat16, device=device),
            dt=sleek.zeros(1, st.nheads, dtype=sleek.bfloat16, device=device),
            xbc_conv=sleek.zeros(1, st.d_conv_ch, dtype=sleek.bfloat16, device=device),
            x=sleek.zeros(1, st.d_inner, dtype=sleek.bfloat16, device=device),
            B_ssm=sleek.zeros(1, gn, dtype=sleek.bfloat16, device=device),
            C_ssm=sleek.zeros(1, gn, dtype=sleek.bfloat16, device=device),
            y_ssd=sleek.zeros(1, st.nheads, int(st.headdim), dtype=sleek.bfloat16, device=device),
            y_proj=sleek.zeros(1, d, dtype=sleek.bfloat16, device=device),
        )


class Decode2DGpu:
    """Zero-host-sync GPU 2-D Adaptive Byte Decoder built on ``StagedConditionalGraphRunner``.

    Packs all 4-layer ``LoopedSmolCore`` BF16 weights into ONE contiguous ``sleek.arena.Arena``
    pinnable via ``sleek.cuda.l2_persist_window``, and provides BOTH:
      - ``run_async_sequence(...)``: single-launch flat depth-1 ``IF`` + gated ``WHILE`` pipeline
      - ``run_eager_sequence(...)``: host-sync eager baseline for exact 0-bit parity & speedup A/B
    """

    def __init__(
        self,
        cfg: Decode2DConfig,
        params_np: dict[str, np.ndarray],
        *,
        target: str | None = None,
        device: str = "cuda",
    ) -> None:
        import sleek

        self.cfg = cfg
        self.target = str(resolve_target(target))
        self.device = device
        self.while_stage_name = "stage1a_looped_core_while" if cfg.num_stages == 1 else "stage2_looped_core_while"

        # 1. Pack 4-layer LoopedSmolCore BF16 weights into ONE contiguous Arena (Blackwell L2-pinnable!)
        self.core_layout = build_decode2d_core_arena_layout(cfg)
        self.core_arena = Arena(self.core_layout, {"bf16": sleek.bfloat16}, device=device)
        self.core_views = self.core_arena.views("bf16")
        self.params: dict[str, Any] = {}
        for name, view in self.core_views.items():
            view.copy_(_to_cuda_bf16(params_np[name], device=device))
            self.params[name] = view

        # 2. Upload remaining parameters (Mamba-2 stages, routers, embeddings, Ouro FP32 exit gate)
        self._a_neg: dict[str, Any] = {}
        self._ouro_gate_b_val = float(cfg.core.ouro_gate_bias_init)
        self._ouro_gate_wp_val = float(cfg.core.ouro_gate_wp_init)
        self._ouro_gate_wl_val = float(cfg.core.ouro_gate_wl_init)
        if "core_exit_gate_b" in params_np:
            self._ouro_gate_b_val = float(np.asarray(params_np["core_exit_gate_b"], dtype=np.float64).reshape(-1)[0])
        if "core_exit_gate_wp" in params_np:
            self._ouro_gate_wp_val = float(np.asarray(params_np["core_exit_gate_wp"], dtype=np.float64).reshape(-1)[0])
        if "core_exit_gate_wl" in params_np:
            self._ouro_gate_wl_val = float(np.asarray(params_np["core_exit_gate_wl"], dtype=np.float64).reshape(-1)[0])
        for k, arr in params_np.items():
            if k in self.params:
                continue
            if k.endswith(("A_log", "D", "dt_bias")) or k in (
                "core_w_exit_gate",
                "core_exit_gate_b",
                "core_exit_gate_wp",
                "core_exit_gate_wl",
            ):
                self.params[k] = sleek.from_numpy(np.ascontiguousarray(arr, dtype=np.float32)).to(device)
            else:
                self.params[k] = _to_cuda_bf16(arr, device=device)
            if k.endswith("A_log"):
                a_np = -np.exp(np.asarray(arr, dtype=np.float64)).astype(np.float32)
                self._a_neg[k] = sleek.from_numpy(a_np).to(device)

        # 3. Precompute NeoX RoPE table on device
        rope_dim = cfg.core.qk_rope_head_dim if cfg.core.kv_mode == "looped_mla" else cfg.core.head_dim
        rope_np = build_rope_cos_sin_f32(cfg.max_chunks_main, rope_dim, theta=cfg.core.rope_theta)
        self._rope_cs = sleek.from_numpy(rope_np).to(device)

        # 4. Allocate recurrent state & static zero-alloc workspaces
        self.state = Decode2DState.zeros_cuda(cfg, device=device)
        self._enc_ws: list[list[_Mamba2StepWorkspace]] = []
        self._dec_ws: list[list[_Mamba2StepWorkspace]] = []
        self._x_in: list[Any] = []
        self._x_enc: list[Any] = []
        self._q_buf: list[Any] = []
        self._k_buf: list[Any] = []
        self._p_buf: list[Any] = []
        self._b_flag: list[Any] = []
        self._z_raw: list[Any] = []
        self._res_buf: list[Any] = []
        self._dechunk_in: list[Any] = []
        self._x_dec: list[Any] = []

        for st in cfg.stages:
            d = int(st.d_model)
            self._enc_ws.append([_Mamba2StepWorkspace.allocate(st, device=device) for _ in range(st.num_encoder_layers)])
            self._dec_ws.append([_Mamba2StepWorkspace.allocate(st, device=device) for _ in range(st.num_decoder_layers)])
            self._x_in.append(sleek.zeros(1, d, dtype=sleek.bfloat16, device=device))
            self._x_enc.append(sleek.zeros(1, d, dtype=sleek.bfloat16, device=device))
            self._q_buf.append(sleek.zeros(1, d, dtype=sleek.bfloat16, device=device))
            self._k_buf.append(sleek.zeros(1, d, dtype=sleek.bfloat16, device=device))
            self._p_buf.append(sleek.zeros(1, dtype=sleek.float32, device=device))
            self._b_flag.append(sleek.zeros(1, dtype=sleek.int32, device=device))
            self._z_raw.append(sleek.zeros(1, d, dtype=sleek.bfloat16, device=device))
            self._res_buf.append(sleek.zeros(1, d, dtype=sleek.bfloat16, device=device))
            self._dechunk_in.append(sleek.zeros(1, d, dtype=sleek.bfloat16, device=device))
            self._x_dec.append(sleek.zeros(1, d, dtype=sleek.bfloat16, device=device))

        mc = cfg.core
        D_main, I_main = int(mc.d_model), int(mc.intermediate_size)
        self._h_pre = sleek.zeros(1, D_main, dtype=sleek.bfloat16, device=device)
        self._h_cur = sleek.zeros(1, D_main, dtype=sleek.bfloat16, device=device)
        self._h_prev = sleek.zeros(1, D_main, dtype=sleek.bfloat16, device=device)
        self._h_work = sleek.zeros(1, D_main, dtype=sleek.bfloat16, device=device)
        self._h_norm = sleek.zeros(1, D_main, dtype=sleek.bfloat16, device=device)
        self._o_proj = sleek.zeros(1, D_main, dtype=sleek.bfloat16, device=device)
        self._ffn_gate = sleek.zeros(1, I_main, dtype=sleek.bfloat16, device=device)
        self._ffn_up = sleek.zeros(1, I_main, dtype=sleek.bfloat16, device=device)
        self._ffn_mid = sleek.zeros(1, I_main, dtype=sleek.bfloat16, device=device)
        self._main_out = sleek.zeros(1, D_main, dtype=sleek.bfloat16, device=device)

        if mc.kv_mode == "looped_mla":
            Hq, Dl, Dr = int(mc.num_heads), int(mc.kv_lora_rank), int(mc.qk_rope_head_dim)
            self._qn = sleek.zeros(1, Hq * Dl, dtype=sleek.bfloat16, device=device)
            self._qp = sleek.zeros(1, Hq * Dr, dtype=sleek.bfloat16, device=device)
            self._ckv = sleek.zeros(1, Dl, dtype=sleek.bfloat16, device=device)
            self._kpe = sleek.zeros(1, Dr, dtype=sleek.bfloat16, device=device)
            self._attn_out = sleek.zeros(1, Hq * Dl, dtype=sleek.bfloat16, device=device)
            self._cur_a = sleek.zeros(mc.num_layers, Dl, dtype=sleek.bfloat16, device=device)
            self._cur_b = sleek.zeros(mc.num_layers, Dr, dtype=sleek.bfloat16, device=device)
            self._commit_wa, self._commit_wb = Dl, Dr
        else:
            Hq, Hkv, Dh = int(mc.num_heads), int(mc.num_kv_heads), int(mc.head_dim)
            self._q_main = sleek.zeros(1, Hq * Dh, dtype=sleek.bfloat16, device=device)
            self._k_main = sleek.zeros(1, Hkv * Dh, dtype=sleek.bfloat16, device=device)
            self._v_main = sleek.zeros(1, Hkv * Dh, dtype=sleek.bfloat16, device=device)
            self._attn_out = sleek.zeros(1, Hq * Dh, dtype=sleek.bfloat16, device=device)
            self._cur_a = sleek.zeros(mc.num_layers, Hkv * Dh, dtype=sleek.bfloat16, device=device)
            self._cur_b = sleek.zeros(mc.num_layers, Hkv * Dh, dtype=sleek.bfloat16, device=device)
            self._commit_wa, self._commit_wb = Hkv * Dh, Hkv * Dh

        d0 = int(cfg.stages[0].d_model)
        self._final_h = sleek.zeros(1, d0, dtype=sleek.bfloat16, device=device)
        self._logits_out = sleek.zeros(1, int(cfg.vocab_size), dtype=sleek.float32, device=device)

        # Control & zero-sync sequence telemetry buffers
        self._continue_flag = sleek.zeros(1, dtype=sleek.int32, device=device)
        self._loop_step = sleek.zeros(1, dtype=sleek.int32, device=device)
        self._ouro_cum = sleek.zeros(1, dtype=sleek.float32, device=device)
        self._halt_metric = sleek.zeros(1, dtype=sleek.float32, device=device)
        self._seq_tokens = sleek.zeros(int(cfg.max_seq_len), dtype=sleek.int32, device=device)
        self._logits_trace = sleek.zeros(int(cfg.max_seq_len), int(cfg.vocab_size), dtype=sleek.float32, device=device)
        self._b0_trace = sleek.zeros(int(cfg.max_seq_len), dtype=sleek.int32, device=device)
        self._b1_trace = sleek.zeros(int(cfg.max_seq_len), dtype=sleek.int32, device=device)
        self._iters_trace = sleek.zeros(int(cfg.max_seq_len), dtype=sleek.int32, device=device)
        self._chunk_depth_trace = sleek.zeros(cfg.max_chunks_main, dtype=sleek.int32, device=device)

        self._r_max_active = int(mc.r_max)
        self._runner: StagedConditionalGraphRunner | None = None
        self._plan: StagedConditionalPlan | None = None
        self._stage_graphs: tuple[Any, ...] = ()

    def core_arena_span(self) -> tuple[int, int]:
        """Return ``(device_ptr, num_bytes)`` of the contiguous 4-layer BF16 core ``Arena``."""
        st = self.core_arena.storage("bf16")
        return int(st.data_ptr()), int(st.numel()) * int(st.element_size())

    def _run_mamba2_step(
        self,
        u_t: Any,
        st: Mamba2StageConfig,
        mstate: Mamba2State,
        ws: _Mamba2StepWorkspace,
        prefix: str,
        out: Any,
        stream: Any,
    ) -> None:
        gn = int(st.ngroups) * int(st.d_state)
        _launch_rms_mix(u_t, self.params[f"{prefix}norm_w"], ws.h_norm, eps=st.rms_norm_eps, target=self.target, stream=stream)
        if st.split_dt_proj or f"{prefix}in_proj_zxbc" in self.params:
            _launch_linear(ws.h_norm, self.params[f"{prefix}in_proj_zxbc"], ws.proj, target=self.target, stream=stream)
            _launch_split2(ws.proj, ws.z, ws.xbc, st.d_inner, st.d_conv_ch, target=self.target, stream=stream)
            _launch_linear(ws.h_norm, self.params[f"{prefix}dt_proj"], ws.dt, target=self.target, stream=stream)
        else:
            _launch_linear(ws.h_norm, self.params[f"{prefix}in_proj"], ws.proj, target=self.target, stream=stream)
            _launch_split3(
                ws.proj, ws.z, ws.xbc, ws.dt, st.d_inner, st.d_conv_ch, st.nheads, target=self.target, stream=stream
            )
        causal_conv1d_step(
            ws.xbc,
            self.params[f"{prefix}conv_w"],
            mstate.conv_state,
            self.params[f"{prefix}conv_b"],
            silu=True,
            out=ws.xbc_conv,
            target=self.target,
            stream=stream,
        )
        _launch_split3(
            ws.xbc_conv, ws.x, ws.B_ssm, ws.C_ssm, st.d_inner, gn, gn, target=self.target, stream=stream
        )
        mamba2_ssd_step(
            ws.x.view(1, st.nheads, int(st.headdim)),
            ws.dt.view(1, st.nheads),
            self._a_neg[f"{prefix}A_log"],
            ws.B_ssm.view(1, int(st.ngroups), int(st.d_state)),
            ws.C_ssm.view(1, int(st.ngroups), int(st.d_state)),
            mstate.ssm_state,
            D=self.params[f"{prefix}D"],
            z=ws.z.view(1, st.nheads, int(st.headdim)),
            dt_bias=self.params[f"{prefix}dt_bias"],
            dt_softplus=True,
            out=ws.y_ssd,
            target=self.target,
            stream=stream,
        )
        _launch_linear(ws.y_ssd.view(1, st.d_inner), self.params[f"{prefix}out_proj"], ws.y_proj, target=self.target, stream=stream)
        _launch_res_add(u_t, ws.y_proj, out, scale=1.0, target=self.target, stream=stream)

    def _run_stage_enc_router(self, stage_idx: int, *, include_embed: bool, prep_core: bool, stream: Any) -> None:
        st = self.cfg.stages[stage_idx]
        si = st.stage_idx
        if include_embed:
            _launch_embed_lookup(
                self._seq_tokens,
                self.state.stages[0].step_idx,
                self.params["byte_embed"],
                self._x_in[0],
                vocab_size=self.cfg.vocab_size,
                max_seq=self.cfg.max_seq_len,
                target=self.target,
                stream=stream,
            )
        cur = self._x_in[stage_idx]
        for li in range(st.num_encoder_layers):
            dst = self._x_enc[stage_idx] if li == st.num_encoder_layers - 1 else self._x_in[stage_idx]
            self._run_mamba2_step(
                cur, st, self.state.stages[stage_idx].enc_states[li], self._enc_ws[stage_idx][li], f"s{si}_enc{li}_", dst, stream
            )
            cur = dst
        _launch_linear(self._x_enc[stage_idx], self.params[f"s{si}_router_W_q"], self._q_buf[stage_idx], target=self.target, stream=stream)
        _launch_linear(self._x_enc[stage_idx], self.params[f"s{si}_router_W_k"], self._k_buf[stage_idx], target=self.target, stream=stream)
        _launch_router_step(
            self._q_buf[stage_idx],
            self._k_buf[stage_idx],
            self.state.stages[stage_idx].prev_k_norm,
            self.state.stages[stage_idx].step_idx,
            self.state.stages[stage_idx].chunk_count,
            self._p_buf[stage_idx],
            self._b_flag[stage_idx],
            max_chunks=st.max_chunks,
            target=self.target,
            stream=stream,
        )
        _launch_update_prev_chunk_len(
            self._b_flag[stage_idx],
            self.state.stages[stage_idx].step_idx,
            self.state.stages[stage_idx].last_chunk_start,
            self.state.stages[stage_idx].prev_chunk_len,
            target_ratio=st.target_ratio,
            target=self.target,
            stream=stream,
        )
        if prep_core:
            _launch_pad_slice(
                self._x_enc[stage_idx],
                self._h_pre,
                dst2=self._h_cur,
                reset_f32=self._ouro_cum,
                target=self.target,
                stream=stream,
            )

    def _run_looped_core_iter(self, stream: Any) -> None:
        mc = self.cfg.core
        if mc.use_input_injection:
            _launch_rms_mix(
                self._h_cur,
                self.params["core_w_adapt"],
                self._h_work,
                h_pre=self._h_pre,
                h_prev_out=self._h_prev,
                alpha=mc.inject_alpha,
                beta=mc.inject_beta,
                eps=mc.rms_norm_eps,
                target=self.target,
                stream=stream,
            )
        else:
            _launch_pad_slice(
                self._h_cur,
                self._h_prev,
                dst2=self._h_work,
                target=self.target,
                stream=stream,
            )

        for li in range(mc.num_layers):
            use_rope = mc.layer_uses_rope(li)
            _launch_rms_mix(
                self._h_work, self.params[f"core_l{li}_norm1"], self._h_norm, eps=mc.rms_norm_eps, target=self.target, stream=stream
            )
            if mc.kv_mode == "looped_mla":
                _launch_linear(self._h_norm, self.params[f"core_l{li}_wq_nope"], self._qn, target=self.target, stream=stream)
                _launch_linear(self._h_norm, self.params[f"core_l{li}_wq_pe"], self._qp, target=self.target, stream=stream)
                _launch_linear(self._h_norm, self.params[f"core_l{li}_wkv_lat"], self._ckv, target=self.target, stream=stream)
                _launch_linear(self._h_norm, self.params[f"core_l{li}_wk_pe"], self._kpe, target=self.target, stream=stream)
                _launch_mla_kv_attn(
                    self._qn,
                    self._qp,
                    self._ckv,
                    self._kpe,
                    self.state.cache_a,
                    self.state.cache_b,
                    self._cur_a,
                    self._cur_b,
                    self._rope_cs,
                    self.state.main_pos,
                    self._attn_out,
                    layer_idx=li,
                    num_heads=mc.num_heads,
                    kv_lora_rank=mc.kv_lora_rank,
                    qk_rope_head_dim=mc.qk_rope_head_dim,
                    max_pos=self.cfg.max_chunks_main,
                    use_rope=use_rope,
                    target=self.target,
                    stream=stream,
                )
            else:
                _launch_linear(self._h_norm, self.params[f"core_l{li}_wq"], self._q_main, target=self.target, stream=stream)
                _launch_linear(self._h_norm, self.params[f"core_l{li}_wk"], self._k_main, target=self.target, stream=stream)
                _launch_linear(self._h_norm, self.params[f"core_l{li}_wv"], self._v_main, target=self.target, stream=stream)
                _launch_rope_kv_attn(
                    self._q_main,
                    self._k_main,
                    self._v_main,
                    self.state.cache_a,
                    self.state.cache_b,
                    self._cur_a,
                    self._cur_b,
                    self._rope_cs,
                    self.state.main_pos,
                    self._attn_out,
                    layer_idx=li,
                    num_heads=mc.num_heads,
                    num_kv_heads=mc.num_kv_heads,
                    head_dim=mc.head_dim,
                    max_pos=self.cfg.max_chunks_main,
                    use_rope=use_rope,
                    target=self.target,
                    stream=stream,
                )

            _launch_linear(self._attn_out, self.params[f"core_l{li}_wo"], self._o_proj, target=self.target, stream=stream)
            _launch_res_add(self._h_work, self._o_proj, self._h_work, scale=mc.residual_scale, target=self.target, stream=stream)

            _launch_rms_mix(
                self._h_work, self.params[f"core_l{li}_norm2"], self._h_norm, eps=mc.rms_norm_eps, target=self.target, stream=stream
            )
            _launch_linear(self._h_norm, self.params[f"core_l{li}_wgate"], self._ffn_gate, target=self.target, stream=stream)
            _launch_linear(self._h_norm, self.params[f"core_l{li}_wup"], self._ffn_up, target=self.target, stream=stream)
            _launch_swiglu(self._ffn_gate, self._ffn_up, self._ffn_mid, target=self.target, stream=stream)
            _launch_linear(self._ffn_mid, self.params[f"core_l{li}_wdown"], self._o_proj, target=self.target, stream=stream)
            dst_h = self._h_cur if li == mc.num_layers - 1 else self._h_work
            _launch_res_add(self._h_work, self._o_proj, dst_h, scale=mc.residual_scale, target=self.target, stream=stream)

        if mc.halt_mode in ("ouro_deep_sup", "causal_pchunk_depth", "random_depth"):
            last_st = self.cfg.stages[-1]
            last_idx = self.cfg.num_stages - 1
            use_rf = bool(mc.ouro_gate_use_causal_router_feats) or (mc.halt_mode == "causal_pchunk_depth")
            r_act = int(mc.random_depth_active if mc.random_depth_active is not None else self._r_max_active)
            _launch_v3_halt_check(
                self._h_cur,
                self.params["core_w_exit_gate"],
                self._p_buf[last_idx] if use_rf else None,
                self.state.stages[last_idx].prev_chunk_len if use_rf else None,
                self._ouro_cum,
                self._continue_flag,
                halt_mode=mc.halt_mode,
                r_max=int(self._r_max_active),
                r_active=r_act,
                b_gate=self._ouro_gate_b_val,
                w_p=self._ouro_gate_wp_val,
                w_l=self._ouro_gate_wl_val,
                ouro_threshold=float(mc.ouro_threshold),
                target_ratio=float(last_st.target_ratio),
                causal_p_weight=float(mc.causal_depth_p_weight),
                causal_len_weight=float(mc.causal_depth_len_weight),
                metric_out=self._halt_metric,
                target=self.target,
                stream=stream,
            )
        else:
            if mc.halt_mode == "convergence":
                p1, p2 = float(mc.convergence_tol) ** 2, float(mc.convergence_eps)
            elif mc.halt_mode == "ouro":
                p1, p2 = float(mc.ouro_gate_bias_init), float(mc.ouro_threshold)
            else:
                p1, p2 = 0.0, 0.0
            _launch_halt_check(
                self._h_cur,
                self._h_prev,
                self.params["core_w_exit_gate"],
                self._ouro_cum,
                self._continue_flag,
                halt_mode=mc.halt_mode,
                p1=p1,
                p2=p2,
                metric_out=self._halt_metric,
                target=self.target,
                stream=stream,
            )

    def _run_commit_kv_and_ema(self, parent_stage_idx: int, stream: Any) -> None:
        mc = self.cfg.core
        _launch_commit_kv(
            self._cur_a,
            self._cur_b,
            self.state.cache_a,
            self.state.cache_b,
            self.state.main_pos,
            self._loop_step,
            self._chunk_depth_trace,
            num_layers=mc.num_layers,
            width_a=self._commit_wa,
            width_b=self._commit_wb,
            max_pos=self.cfg.max_chunks_main,
            target=self.target,
            stream=stream,
        )
        _launch_rms_mix(
            self._h_cur, self.params["main_final_norm"], self._main_out, eps=mc.rms_norm_eps, target=self.target, stream=stream
        )
        _launch_pad_slice(self._main_out, self._z_raw[parent_stage_idx], target=self.target, stream=stream)
        gated_ema_step(
            self.state.stages[parent_stage_idx].ema_state,
            self._z_raw[parent_stage_idx],
            self._p_buf[parent_stage_idx],
            target=self.target,
            stream=stream,
        )

    def _run_stage_dechunk_dec(self, stage_idx: int, *, emit_to_parent: bool, stream: Any) -> None:
        st = self.cfg.stages[stage_idx]
        si = st.stage_idx
        _launch_linear(
            self._x_enc[stage_idx], self.params[f"s{si}_dechunk_res_proj"], self._res_buf[stage_idx], target=self.target, stream=stream
        )
        _launch_res_add(
            self._res_buf[stage_idx],
            self.state.stages[stage_idx].ema_state,
            self._dechunk_in[stage_idx],
            scale=1.0,
            target=self.target,
            stream=stream,
        )
        _launch_rms_mix(
            self._dechunk_in[stage_idx],
            self.params[f"s{si}_dechunk_norm_w"],
            self._dechunk_in[stage_idx],
            eps=st.rms_norm_eps,
            target=self.target,
            stream=stream,
        )
        cur = self._dechunk_in[stage_idx]
        for li in range(st.num_decoder_layers):
            dst = self._x_dec[stage_idx] if li == st.num_decoder_layers - 1 else self._dechunk_in[stage_idx]
            self._run_mamba2_step(
                cur, st, self.state.stages[stage_idx].dec_states[li], self._dec_ws[stage_idx][li], f"s{si}_dec{li}_", dst, stream
            )
            cur = dst
        if emit_to_parent:
            parent_idx = stage_idx - 1
            _launch_pad_slice(self._x_dec[stage_idx], self._z_raw[parent_idx], target=self.target, stream=stream)
            gated_ema_step(
                self.state.stages[parent_idx].ema_state,
                self._z_raw[parent_idx],
                self._p_buf[parent_idx],
                target=self.target,
                stream=stream,
            )
        else:
            _launch_rms_mix(
                self._x_dec[0], self.params["final_norm"], self._final_h, eps=self.cfg.rms_norm_eps, target=self.target, stream=stream
            )
            lm_w = self.params["byte_embed"] if self.cfg.tie_embeddings else self.params["lm_head"]
            _launch_linear(self._final_h, lm_w, self._logits_out, target=self.target, stream=stream)
            b1_buf = self._b_flag[1] if self.cfg.num_stages == 2 else None
            _launch_record_step_out(
                self._logits_out,
                self._logits_trace,
                self.state.stages[0].step_idx,
                self._b_flag[0],
                b1_buf,
                self._loop_step,
                self._b0_trace,
                self._b1_trace,
                self._iters_trace,
                vocab_size=self.cfg.vocab_size,
                max_seq=self.cfg.max_seq_len,
                target=self.target,
                stream=stream,
            )

    def build_async_graph(self, *, stream: Any = None) -> StagedConditionalPlan:
        """Capture every stage into a static ``CUDAGraph`` and compose ONE flat depth-1 runner."""
        import sleek

        cap_stream = sleek.cuda.Stream() if stream is None else stream

        def _capture_stage(fn: Callable[[Any], None]) -> Any:
            g = sleek.cuda.CUDAGraph()
            with sleek.cuda.stream(cap_stream):
                fn(cap_stream)
            cap_stream.synchronize()
            with sleek.cuda.graph(g, stream=cap_stream):
                fn(cap_stream)
            return g

        if self.cfg.num_stages == 1:
            g0 = _capture_stage(lambda s: self._run_stage_enc_router(0, include_embed=True, prep_core=True, stream=s))
            g1a = _capture_stage(lambda s: self._run_looped_core_iter(s))
            g1b = _capture_stage(lambda s: self._run_commit_kv_and_ema(0, s))
            g2 = _capture_stage(lambda s: self._run_stage_dechunk_dec(0, emit_to_parent=False, stream=s))
            self._stage_graphs = (g0, g1a, g1b, g2)
            plan = plan_decode_2d_graph(
                self.cfg,
                stage_graphs=self._stage_graphs,
                flags=(self._b_flag[0],),
                continue_flag=self._continue_flag,
                step_idx=self._loop_step,
                max_iters=self._r_max_active,
            )
        else:
            g0 = _capture_stage(lambda s: self._run_stage_enc_router(0, include_embed=True, prep_core=False, stream=s))

            def _st1(s: Any) -> None:
                _launch_pad_slice(self._x_enc[0], self._x_in[1], target=self.target, stream=s)
                self._run_stage_enc_router(1, include_embed=False, prep_core=True, stream=s)

            g1 = _capture_stage(_st1)
            g2 = _capture_stage(lambda s: self._run_looped_core_iter(s))
            g3 = _capture_stage(lambda s: self._run_commit_kv_and_ema(1, s))
            g4 = _capture_stage(lambda s: self._run_stage_dechunk_dec(1, emit_to_parent=True, stream=s))
            g5 = _capture_stage(lambda s: self._run_stage_dechunk_dec(0, emit_to_parent=False, stream=s))
            self._stage_graphs = (g0, g1, g2, g3, g4, g5)
            plan = plan_decode_2d_graph(
                self.cfg,
                stage_graphs=self._stage_graphs,
                flags=(self._b_flag[0], self._b_flag[1]),
                continue_flag=self._continue_flag,
                step_idx=self._loop_step,
                max_iters=self._r_max_active,
            )

        self._plan = plan
        self._runner = build_staged_conditional_graph(plan.stages, stream=cap_stream)
        self.reset_state(stream=cap_stream)
        cap_stream.synchronize()
        return plan

    def set_while_max_iters(self, max_iters: int, *, stream: Any = None) -> None:
        """Dynamically update ``r_max`` on the device WITHOUT rebuilding the CUDA graph!"""
        if self._runner is None:
            raise RuntimeError("Call build_async_graph() before set_while_max_iters()")
        self._r_max_active = int(max_iters)
        self._runner.set_while_max_iters(self.while_stage_name, int(max_iters), stream=stream)

    def reset_state(self, *, stream: Any = None) -> None:
        """Zero all recurrent buffers, KV caches, and trace buffers in-place (preserves graphs)."""
        import sleek

        eff_s = resolve_stream(stream=stream)
        with sleek.cuda.stream(eff_s):
            for si_idx, st_s in enumerate(self.state.stages):
                for ms in (*st_s.enc_states, *st_s.dec_states):
                    ms.conv_state.fill_(0.0)
                    ms.ssm_state.fill_(0.0)
                st_s.prev_k_norm.fill_(0.0)
                st_s.ema_state.fill_(0.0)
                st_s.step_idx.fill_(0)
                st_s.chunk_count.fill_(0)
                st_s.last_chunk_start.fill_(-1)
                st_s.prev_chunk_len.fill_(float(self.cfg.stages[si_idx].target_ratio))
            self.state.cache_a.fill_(0.0)
            self.state.cache_b.fill_(0.0)
            self.state.main_pos.fill_(0)
            self._cur_a.fill_(0.0)
            self._cur_b.fill_(0.0)
            for t in (*self._b_flag, self._continue_flag, self._loop_step):
                t.fill_(0)
            for t in (*self._p_buf, self._ouro_cum, self._halt_metric):
                t.fill_(0.0)
            for t in (*self._z_raw, *self._dechunk_in, self._h_pre, self._h_cur, self._h_prev, self._h_work):
                t.fill_(0.0)
            self._b0_trace.fill_(0)
            self._b1_trace.fill_(0)
            self._iters_trace.fill_(0)
            self._chunk_depth_trace.fill_(0)

    def _upload_sequence(self, byte_ids: Sequence[int] | np.ndarray, *, stream: Any = None) -> int:
        import sleek

        ids = np.asarray(byte_ids, dtype=np.int32).reshape(-1)
        seq_len = int(ids.shape[0])
        if seq_len <= 0 or seq_len > int(self.cfg.max_seq_len):
            raise ValueError(f"byte_ids length ({seq_len}) must be in [1, max_seq_len={self.cfg.max_seq_len}]")
        padded = np.zeros((int(self.cfg.max_seq_len),), dtype=np.int32)
        padded[:seq_len] = ids
        eff_s = resolve_stream(stream=stream)
        with sleek.cuda.stream(eff_s):
            self._seq_tokens.copy_(sleek.from_numpy(padded).to(self.device))
        return seq_len

    def run_async_sequence(
        self,
        byte_ids: Sequence[int] | np.ndarray,
        *,
        l2_pin: bool = True,
        stream: Any = None,
        return_outputs: bool = True,
    ) -> dict[str, Any]:
        """Run a full byte sequence via ONE flat depth-1 ``StagedConditionalGraphRunner`` (zero host syncs!)."""
        import sleek

        if self._runner is None:
            self.build_async_graph(stream=stream)
        assert self._runner is not None
        eff_s = sleek.cuda.Stream() if stream is None else stream
        seq_len = self._upload_sequence(byte_ids, stream=eff_s)
        self.reset_state(stream=eff_s)
        eff_s.synchronize()

        with pin_core_arena_l2(self, enabled=l2_pin, stream=eff_s):
            t0 = time.perf_counter()
            for _ in range(seq_len):
                self._runner.launch(stream=eff_s)
            eff_s.synchronize()
            elapsed_ms = (time.perf_counter() - t0) * 1000.0

        res: dict[str, Any] = {
            "seq_len": seq_len,
            "elapsed_ms": elapsed_ms,
            "us_per_byte": (elapsed_ms * 1000.0) / float(seq_len),
        }
        if return_outputs:
            logits = self._logits_trace.cpu().numpy()[:seq_len].copy()
            b0 = self._b0_trace.cpu().numpy()[:seq_len].copy()
            b1 = self._b1_trace.cpu().numpy()[:seq_len].copy()
            iters = self._iters_trace.cpu().numpy()[:seq_len].copy()
            main_pos = int(self.state.main_pos.cpu().numpy()[0])
            chunk_depths = self._chunk_depth_trace.cpu().numpy()[:main_pos].copy()
            res.update(
                {
                    "logits": logits,
                    "b0": b0,
                    "b1": b1,
                    "iters": iters,
                    "main_pos": main_pos,
                    "chunk_depths": chunk_depths,
                    "logits_sha256": _sha256_f32(logits),
                    "trace_sha256": _sha256_i32_tuple(b0, b1, iters),
                }
            )
        return res

    def run_eager_sequence(
        self,
        byte_ids: Sequence[int] | np.ndarray,
        *,
        l2_pin: bool = False,
        stream: Any = None,
        return_outputs: bool = True,
    ) -> dict[str, Any]:
        """Host-sync eager baseline executing identical kernels for 0-bit parity & speedup A/B."""
        import sleek

        eff_s = sleek.cuda.Stream() if stream is None else stream
        seq_len = self._upload_sequence(byte_ids, stream=eff_s)
        self.reset_state(stream=eff_s)
        eff_s.synchronize()
        r_max = int(self._r_max_active)

        with pin_core_arena_l2(self, enabled=l2_pin, stream=eff_s):
            t0 = time.perf_counter()
            for _ in range(seq_len):
                if self.cfg.num_stages == 1:
                    self._run_stage_enc_router(0, include_embed=True, prep_core=True, stream=eff_s)
                    eff_s.synchronize()
                    b0 = int(self._b_flag[0].cpu().numpy()[0])
                    if b0 != 0:
                        done = 0
                        for _k in range(r_max):
                            self._run_looped_core_iter(eff_s)
                            done += 1
                            eff_s.synchronize()
                            if int(self._continue_flag.cpu().numpy()[0]) == 0:
                                break
                        with sleek.cuda.stream(eff_s):
                            self._loop_step.fill_(done)
                        self._run_commit_kv_and_ema(0, eff_s)
                    else:
                        with sleek.cuda.stream(eff_s):
                            self._loop_step.fill_(0)
                    self._run_stage_dechunk_dec(0, emit_to_parent=False, stream=eff_s)
                else:
                    self._run_stage_enc_router(0, include_embed=True, prep_core=False, stream=eff_s)
                    eff_s.synchronize()
                    b0 = int(self._b_flag[0].cpu().numpy()[0])
                    if b0 != 0:
                        _launch_pad_slice(self._x_enc[0], self._x_in[1], target=self.target, stream=eff_s)
                        self._run_stage_enc_router(1, include_embed=False, prep_core=True, stream=eff_s)
                        eff_s.synchronize()
                        b1 = int(self._b_flag[1].cpu().numpy()[0])
                        if b1 != 0:
                            done = 0
                            for _k in range(r_max):
                                self._run_looped_core_iter(eff_s)
                                done += 1
                                eff_s.synchronize()
                                if int(self._continue_flag.cpu().numpy()[0]) == 0:
                                    break
                            with sleek.cuda.stream(eff_s):
                                self._loop_step.fill_(done)
                            self._run_commit_kv_and_ema(1, eff_s)
                        else:
                            with sleek.cuda.stream(eff_s):
                                self._loop_step.fill_(0)
                        self._run_stage_dechunk_dec(1, emit_to_parent=True, stream=eff_s)
                    else:
                        with sleek.cuda.stream(eff_s):
                            self._loop_step.fill_(0)
                    self._run_stage_dechunk_dec(0, emit_to_parent=False, stream=eff_s)
            eff_s.synchronize()
            elapsed_ms = (time.perf_counter() - t0) * 1000.0

        res: dict[str, Any] = {
            "seq_len": seq_len,
            "elapsed_ms": elapsed_ms,
            "us_per_byte": (elapsed_ms * 1000.0) / float(seq_len),
        }
        if return_outputs:
            logits = self._logits_trace.cpu().numpy()[:seq_len].copy()
            b0_arr = self._b0_trace.cpu().numpy()[:seq_len].copy()
            b1_arr = self._b1_trace.cpu().numpy()[:seq_len].copy()
            iters = self._iters_trace.cpu().numpy()[:seq_len].copy()
            main_pos = int(self.state.main_pos.cpu().numpy()[0])
            chunk_depths = self._chunk_depth_trace.cpu().numpy()[:main_pos].copy()
            res.update(
                {
                    "logits": logits,
                    "b0": b0_arr,
                    "b1": b1_arr,
                    "iters": iters,
                    "main_pos": main_pos,
                    "chunk_depths": chunk_depths,
                    "logits_sha256": _sha256_f32(logits),
                    "trace_sha256": _sha256_i32_tuple(b0_arr, b1_arr, iters),
                }
            )
        return res

    @property
    def plan(self) -> StagedConditionalPlan | None:
        return self._plan

    def parent_node_summary(self) -> dict[str, int]:
        if self._runner is None:
            return {}
        return self._runner.node_summary()

    def close(self) -> None:
        if self._runner is not None:
            self._runner.reset()
            self._runner = None


# ---------------------------------------------------------------------------
# 8. Shared Cross-Blackwell Benchmark Entry Point (RTX 5070 Ti / B200 / B300)
# ---------------------------------------------------------------------------


def _deterministic_byte_sequence(seq_len: int, *, seed: int = 2026) -> np.ndarray:
    rng = np.random.default_rng(int(seed) + 17)
    return rng.integers(32, 127, size=(int(seq_len),), dtype=np.int32)


def run_decode_2d_benchmark(
    *,
    target_name: str | None = None,
    stages: Sequence[int] = (1, 2),
    r_values: Sequence[int] = (1, 2, 4, 7),
    seq_len: int = 64,
    l2_pin: bool = True,
    kv_mode: str = "shared_terminal",
    halt_modes: Sequence[str] = ("none", "convergence", "ouro"),
    convergence_tol: float = 0.25,
    ouro_threshold: float = 0.85,
    warmup: int = 2,
    repeats: int = 5,
    seed: int = 2026,
    device: str = "cuda",
) -> dict[str, Any]:
    """Reusable cross-Blackwell benchmark entry point returning a JSON-serializable report.

    Called identically by RTX 5070 Ti local runs and Modal B200 / B300 runs to measure:
      - 0-bit ``eager == StagedConditionalGraphRunner`` parity & cross-card SHA-256 digests
      - Latency Pareto frontier across ``stages``, ``r_values`` (via dynamic ``set_while_max_iters``),
        early-exit ``halt_modes``, and L2 persistence pinning ON vs OFF.
    """
    eff_target = str(resolve_target(None))
    eff_name = eff_target if target_name is None else str(target_name)
    byte_ids = _deterministic_byte_sequence(int(seq_len), seed=int(seed))
    r_tuple = tuple(int(r) for r in r_values)
    max_r = max(r_tuple)

    runs: list[dict[str, Any]] = []
    fixed_digests: list[str] = []

    def _measure(dec: Decode2DGpu, *, label: str, r_max: int, halt_mode: str, pin: bool) -> dict[str, Any]:
        dec.set_while_max_iters(r_max)
        # Warmup async + capture correctness run
        for _ in range(max(1, int(warmup))):
            dec.run_async_sequence(byte_ids, l2_pin=pin, return_outputs=False)
        async_out = dec.run_async_sequence(byte_ids, l2_pin=pin, return_outputs=True)
        eager_out = dec.run_eager_sequence(byte_ids, l2_pin=pin, return_outputs=True)

        async_times: list[float] = []
        eager_times: list[float] = []
        for _ in range(max(1, int(repeats))):
            async_times.append(float(dec.run_async_sequence(byte_ids, l2_pin=pin, return_outputs=False)["us_per_byte"]))
            eager_times.append(float(dec.run_eager_sequence(byte_ids, l2_pin=pin, return_outputs=False)["us_per_byte"]))

        async_us = float(np.median(async_times))
        eager_us = float(np.median(eager_times))
        max_diff = float(np.max(np.abs(async_out["logits"] - eager_out["logits"])))
        chunks_emitted = int(async_out["main_pos"])
        chunk_depths = async_out["chunk_depths"]
        total_iters = int(np.sum(chunk_depths)) if chunks_emitted > 0 else 0
        iters_per_chunk = float(total_iters) / float(max(1, chunks_emitted))
        main_skip_rate = 1.0 - float(chunks_emitted) / float(max(1, int(seq_len)))
        plan = dec.plan
        assert plan is not None
        _ptr, arena_bytes = dec.core_arena_span()

        rec = {
            "label": label,
            "num_stages": int(dec.cfg.num_stages),
            "r_max": int(r_max),
            "halt_mode": str(halt_mode),
            "l2_pin": bool(pin),
            "kv_mode": str(dec.cfg.core.kv_mode),
            "max_conditional_depth": int(plan.max_conditional_depth),
            "num_graph_stages": len(plan.stages),
            "parent_node_summary": dec.parent_node_summary(),
            "core_arena_bytes": int(arena_bytes),
            "chunks_emitted": chunks_emitted,
            "main_skip_rate": round(main_skip_rate, 4),
            "iters_per_chunk": round(iters_per_chunk, 4),
            "total_core_iters": total_iters,
            "eager_vs_async_max_diff": max_diff,
            "logits_sha256_async": str(async_out["logits_sha256"]),
            "logits_sha256_eager": str(eager_out["logits_sha256"]),
            "trace_sha256": str(async_out["trace_sha256"]),
            "us_per_byte": round(async_us, 3),
            "eager_us_per_byte": round(eager_us, 3),
            "bytes_per_sec": round(1e6 / max(async_us, 1e-9), 2),
            "eager_bytes_per_sec": round(1e6 / max(eager_us, 1e-9), 2),
            "speedup_vs_eager": round(eager_us / max(async_us, 1e-9), 3),
        }
        return rec

    for n_st in stages:
        st_int = int(n_st)
        base_fn = decode2d_1stage_gpu if st_int == 1 else decode2d_2stage_gpu
        for h_mode in halt_modes:
            cfg = base_fn(
                r_max=max_r,
                max_seq_len=max(64, int(seq_len)),
                kv_mode=kv_mode,
                halt_mode=str(h_mode),
                convergence_tol=float(convergence_tol),
                ouro_threshold=float(ouro_threshold),
            )
            params_np = init_decode_2d_params_np(cfg, seed=int(seed) + st_int * 100)
            dec = Decode2DGpu(cfg, params_np, target=eff_target, device=device)
            dec.build_async_graph()
            try:
                if h_mode == "none":
                    for r_val in r_tuple:
                        lbl = f"s{st_int}_r{r_val}_fixed_l2{'on' if l2_pin else 'off'}"
                        rec = _measure(dec, label=lbl, r_max=r_val, halt_mode="none", pin=bool(l2_pin))
                        runs.append(rec)
                        fixed_digests.append(f"{lbl}:{rec['logits_sha256_async']}")
                    if l2_pin:
                        lbl_off = f"s{st_int}_r{max_r}_fixed_l2off"
                        runs.append(_measure(dec, label=lbl_off, r_max=max_r, halt_mode="none", pin=False))
                else:
                    lbl = f"s{st_int}_r{max_r}_{h_mode}_l2{'on' if l2_pin else 'off'}"
                    runs.append(_measure(dec, label=lbl, r_max=max_r, halt_mode=str(h_mode), pin=bool(l2_pin)))
            finally:
                dec.close()

    all_zero_bit = all(
        r["eager_vs_async_max_diff"] == 0.0 and r["logits_sha256_async"] == r["logits_sha256_eager"] for r in runs
    )
    summary_hash = hashlib.sha256("\n".join(fixed_digests).encode("utf-8")).hexdigest()
    return {
        "target": eff_target,
        "target_name": eff_name,
        "kv_mode": str(kv_mode),
        "seq_len": int(seq_len),
        "seed": int(seed),
        "max_conditional_depth": max((r["max_conditional_depth"] for r in runs), default=1),
        "all_zero_bit_parity": bool(all_zero_bit),
        "summary_sha256": summary_hash,
        "runs": runs,
        "kv_collapse_table": kv_collapse_table_2d(),
        "l2_residency_table": plan_decode2d_l2_residency_table(),
    }
