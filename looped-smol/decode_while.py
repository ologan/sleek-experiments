# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Single-Launch CUDA 13.5 ``WHILE`` Decode Runner for Looped SmolLM3.

Built strictly on public Track 1 / Round 102 ``sleek.*`` APIs (zero PyTorch, zero ``sleek._*``):
  1. **Native ``sleek.graph.PingPongWhileRunner(..., unroll_k=2)``**: zero-copy 2-step ping-pong
     CUDA 13.5 ``WHILE`` + inline ``IF`` conditional graph (zero legacy ``MEMCPY`` nodes, zero
     per-step host round-trips).
  2. **Exact 3:1 RoPE:NoPE Decode**: RoPE layers call ``PagedKVCache.rope_and_write(...)``, while
     every 4th NoPE layer calls ``PagedKVCache.write_tokens(...)`` (omitting RoPE!), and both call
     ``PagedKVCache.decode_attention(...)``.
  3. **3 KV-Cache Regimes + Exact KV Collapse Analytics**:
       - ``per_step``: ``r x`` dedicated pools baseline
       - ``shared_terminal``: Huginn/MELT terminal-overwrite ``1 x`` pool per core layer (``r x`` KV reduction,
         ``4 * r`` vs dense MHA with SmolLM3's 4:1 GQA!)
       - ``looped_mla``: ``sleek.mla.MLACache.write_latent`` + ``sleek.mla.mla_paged_decode`` with
         terminal-overwrite latent sharing (compounding ``r x`` loop sharing with MLA compression!)
  4. **Blackwell L2 Cache Pinning**: packs the 4-layer Smol core weights into ONE contiguous
     ``sleek.arena.Arena`` and pins it with ``sleek.cuda.l2_persist_window(..., miss_prop="streaming",
     auto_limit=True)``.
  5. **64-Step Cross-Blackwell Lyapunov Parity Driver** (CPU ``float64`` oracle + GPU ``B=1 == B=16``
     0-bit SHA-256 verification + eager-vs-``PingPongWhileRunner`` 0-bit parity).
  6. **Minimal Pure-PTX Helpers**: 6 tiny ``0 B``-spill, ``0``-lint kernels compiled cleanly across
     ``sm_120a``, ``sm_100f``, ``sm_103f`` (PTX 8.8) and Vera Rubin ``sm_107f`` (PTX 9.4).
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from config import LoopedSmolConfig, get_preset
from sleek.ptx import (
    NativeKernel,
    compile_ptx_to_cubin,
    dtype_name,
    emit_cta_reduce_sum_256,
    f32_hex,
    get_native_kernel,
    resolve_stream,
    resolve_target,
)
from sleek.quant import bf16_u16_to_f32, f32_to_bf16_u16

__all__ = [
    "BLACKWELL_L2_CAPACITY_MIB",
    "CHECKPOINT_STEPS",
    "PTX_TARGETS",
    "DecodeBlockWeightsNP",
    "DecodeKVState",
    "DecodeModelWeightsNP",
    "DecodeWorkspace",
    "LoopedSmolDecodeBlock",
    "LoopedSmolDecodeModel",
    "PingPongSimulationResult",
    "bf16_sha256_np",
    "build_decode_rope_table_f32",
    "build_smol_core_arena_layout",
    "compare_cross_card_digests",
    "compile_all_decode_ptx_helpers",
    "compute_paged_slots",
    "compute_paged_slots_ptx",
    "compute_paged_slots_ref",
    "convergence_halt_bf16",
    "convergence_halt_bf16_ptx",
    "convergence_halt_ref_f64",
    "decode_model_forward_ref_f64",
    "kv_collapse_analytics",
    "make_decode_weights_np",
    "ouro_exit_gate_bf16",
    "ouro_exit_gate_bf16_ptx",
    "ouro_exit_gate_ref_f64",
    "pin_core_arena_l2",
    "plan_smol_core_l2_residency",
    "residual_add_bf16",
    "residual_add_bf16_ptx",
    "rms_mix_bf16",
    "rms_mix_bf16_ptx",
    "rms_mix_ref_f64",
    "round_bf16_np",
    "run_lyapunov_parity_cpu",
    "run_lyapunov_parity_gpu",
    "simulate_pingpong_while_f64",
    "swiglu_bf16",
    "swiglu_bf16_ptx",
    "to_cuda_bf16",
]

PTX_TARGETS: tuple[str, ...] = ("sm_120a", "sm_100f", "sm_103f", "sm_107f")
BLACKWELL_L2_CAPACITY_MIB: dict[str, int] = {
    "rtx5070ti": 64,
    "b200": 126,
    "b300": 192,
}
CHECKPOINT_STEPS: tuple[int, ...] = (1, 8, 16, 32, 64)

_LOG2E_HEX = f32_hex(1.0 / math.log(2.0))
_CLAMP_EXP_LO_HEX = f32_hex(-88.0)
_CLAMP_EXP_HI_HEX = f32_hex(88.0)
_BLOCK_SHIFT: dict[int, int] = {16: 4, 32: 5, 64: 6}


def _ptx_version_for_target(target: str) -> str:
    """Emit PTX 8.8 on Blackwell (``sm_120a/100f/103f``) and PTX 9.4 on Vera Rubin (``sm_107f``)."""
    return "9.4" if str(target).startswith("sm_107") else "8.8"


def round_bf16_np(arr: np.ndarray) -> np.ndarray:
    u16 = f32_to_bf16_u16(np.ascontiguousarray(arr, dtype=np.float32))
    return bf16_u16_to_f32(u16).astype(np.float64)


def bf16_sha256_np(arr: np.ndarray) -> str:
    u16 = f32_to_bf16_u16(np.ascontiguousarray(arr, dtype=np.float32))
    return hashlib.sha256(np.ascontiguousarray(u16, dtype="<u2").tobytes()).hexdigest()


def to_cuda_bf16(arr: np.ndarray) -> Any:
    import sleek

    u16 = f32_to_bf16_u16(np.ascontiguousarray(arr, dtype=np.float32))
    return sleek.from_numpy(u16).to("cuda").view(sleek.bfloat16).reshape(tuple(int(d) for d in arr.shape))


def _check_cuda(name: str, t: Any, want_dts: tuple[str, ...], fn_name: str) -> str:
    if not getattr(t, "is_cuda", False):
        raise TypeError(f"{fn_name}: {name} must reside on CUDA")
    dt = dtype_name(t)
    if dt not in want_dts:
        raise TypeError(f"{fn_name}: {name} must have dtype in {want_dts}, got {dt}")
    return dt


def _cached_ptx(target: str, tag: str, entry: str, ptx_fn: Callable[[], str]) -> NativeKernel:
    def _compile() -> bytes:
        cubin, _st = compile_ptx_to_cubin(ptx_fn(), target=target, allow_spill=False, lint=True)
        return cubin

    return get_native_kernel("looped_smol_decode", (tag, target), entry, _compile)


# ---------------------------------------------------------------------------
# Minimal Pure-PTX Helpers (0 B Spills + Clean Lint on sm_120a/100f/103f/107f)
# ---------------------------------------------------------------------------


def rms_mix_bf16_ptx(target: str) -> str:
    """Unified zero-spill BF16 RMSNorm & Huginn Injection: ``RMSNorm(alpha*h + beta*h_pre, w, eps)``.

    Setting ``alpha=1.0, beta=0.0`` computes exact pre-layer ``RMSNorm(h, w, eps)``.
    Setting ``alpha, beta != 0`` computes exact Huginn Prelude input injection in one pass.
    """
    ver = _ptx_version_for_target(target)
    red = "\n".join(
        emit_cta_reduce_sum_256(
            "%f_ss",
            "smem_ss",
            lane_reg="%r_lane",
            warp_reg="%r_warp",
            tmp_f32="%f_sh",
            tmp_u64="%rd_tmp",
            ptr_u64="%rd_sm",
            pred_reg="%p_l0",
            label="AFTER_RMS_MIX",
        )
    )
    return f"""
.version {ver}
.target {target}
.address_size 64

.visible .entry smol_rms_mix_bf16(
    .param .u64 p_h,
    .param .u64 p_hpre,
    .param .u64 p_w,
    .param .u64 p_out,
    .param .u32 p_d,
    .param .f32 p_alpha,
    .param .f32 p_beta,
    .param .f32 p_eps
)
.maxntid 256, 1, 1
{{
    .shared .align 4 .f32 smem_ss[8];
    .shared .align 4 .f32 smem_inv[1];
    .reg .pred %p_c1, %p_c2, %p_l0, %p_t0, %p_has_pre;
    .reg .b16 %h_a, %h_b, %h_w, %h_o;
    .reg .u32 %r_tid, %r_lane, %r_warp, %r_b, %r_d, %r_c;
    .reg .u64 %rd_h, %rd_hp, %rd_w, %rd_o, %rd_row_h, %rd_row_hp, %rd_row_o, %rd_off, %rd_p, %rd_tmp, %rd_sm;
    .reg .f32 %f_a, %f_b, %f_w, %f_x, %f_ss, %f_sh, %f_alpha, %f_beta, %f_eps, %f_d, %f_inv, %f_y;

    mov.u32 %r_tid, %tid.x;
    mov.u32 %r_b, %ctaid.x;
    and.b32 %r_lane, %r_tid, 31;
    shr.u32 %r_warp, %r_tid, 5;

    ld.param.u64 %rd_h, [p_h];
    ld.param.u64 %rd_hp, [p_hpre];
    ld.param.u64 %rd_w, [p_w];
    ld.param.u64 %rd_o, [p_out];
    ld.param.u32 %r_d, [p_d];
    ld.param.f32 %f_alpha, [p_alpha];
    ld.param.f32 %f_beta, [p_beta];
    ld.param.f32 %f_eps, [p_eps];
    setp.ne.u64 %p_has_pre, %rd_hp, 0;

    mul.wide.u32 %rd_tmp, %r_b, %r_d;
    shl.b64 %rd_tmp, %rd_tmp, 1;
    add.u64 %rd_row_h, %rd_h, %rd_tmp;
    add.u64 %rd_row_hp, %rd_hp, %rd_tmp;
    add.u64 %rd_row_o, %rd_o, %rd_tmp;

    mov.f32 %f_ss, 0f00000000;
    mov.u32 %r_c, %r_tid;
L_SS:
    setp.lt.u32 %p_c1, %r_c, %r_d;
    @!%p_c1 bra L_SS_DONE;
    mul.wide.u32 %rd_off, %r_c, 2;
    add.u64 %rd_p, %rd_row_h, %rd_off;
    ld.global.u16 %h_a, [%rd_p];
    cvt.f32.bf16 %f_a, %h_a;
    mul.rn.f32 %f_x, %f_a, %f_alpha;
    @!%p_has_pre bra L_NO_PRE1;
    add.u64 %rd_p, %rd_row_hp, %rd_off;
    ld.global.u16 %h_b, [%rd_p];
    cvt.f32.bf16 %f_b, %h_b;
    fma.rn.f32 %f_x, %f_b, %f_beta, %f_x;
L_NO_PRE1:
    fma.rn.f32 %f_ss, %f_x, %f_x, %f_ss;
    add.u32 %r_c, %r_c, 256;
    bra L_SS;
L_SS_DONE:

{red}

    setp.eq.u32 %p_t0, %r_tid, 0;
    @!%p_t0 bra L_WAIT_INV;
    cvt.rn.f32.u32 %f_d, %r_d;
    div.rn.f32 %f_ss, %f_ss, %f_d;
    add.f32 %f_ss, %f_ss, %f_eps;
    sqrt.rn.f32 %f_ss, %f_ss;
    rcp.rn.f32 %f_inv, %f_ss;
    st.shared.f32 [smem_inv], %f_inv;
L_WAIT_INV:
    bar.sync 0;
    ld.shared.f32 %f_inv, [smem_inv];

    mov.u32 %r_c, %r_tid;
L_OUT:
    setp.lt.u32 %p_c2, %r_c, %r_d;
    @!%p_c2 bra L_DONE;
    mul.wide.u32 %rd_off, %r_c, 2;
    add.u64 %rd_p, %rd_row_h, %rd_off;
    ld.global.u16 %h_a, [%rd_p];
    cvt.f32.bf16 %f_a, %h_a;
    mul.rn.f32 %f_x, %f_a, %f_alpha;
    @!%p_has_pre bra L_NO_PRE2;
    add.u64 %rd_p, %rd_row_hp, %rd_off;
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
    add.u64 %rd_p, %rd_row_o, %rd_off;
    st.global.u16 [%rd_p], %h_o;
    add.u32 %r_c, %r_c, 256;
    bra L_OUT;
L_DONE:
    ret;
}}
"""


def swiglu_bf16_ptx(target: str) -> str:
    """Zero-spill BF16 elementwise ``silu(gate) * up``."""
    ver = _ptx_version_for_target(target)
    return f"""
.version {ver}
.target {target}
.address_size 64

.visible .entry smol_swiglu_bf16(
    .param .u64 p_gate,
    .param .u64 p_up,
    .param .u64 p_out,
    .param .u32 p_n
)
.maxntid 256, 1, 1
{{
    .reg .pred %p_ok;
    .reg .b16 %h_g, %h_u, %h_o;
    .reg .u32 %r_cta, %r_tid, %r_i, %r_n;
    .reg .u64 %rd_g, %rd_u, %rd_o, %rd_off, %rd_p;
    .reg .f32 %f_g, %f_u, %f_z, %f_e, %f_sig, %f_y;

    mov.u32 %r_cta, %ctaid.x;
    mov.u32 %r_tid, %tid.x;
    mad.lo.u32 %r_i, %r_cta, 256, %r_tid;
    ld.param.u32 %r_n, [p_n];
    setp.lt.u32 %p_ok, %r_i, %r_n;
    @!%p_ok bra L_EXIT;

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
    add.f32 %f_e, %f_e, 0f3f800000;
    rcp.rn.f32 %f_sig, %f_e;
    mul.rn.f32 %f_y, %f_g, %f_sig;
    mul.rn.f32 %f_y, %f_y, %f_u;

    cvt.rn.bf16.f32 %h_o, %f_y;
    add.u64 %rd_p, %rd_o, %rd_off;
    st.global.u16 [%rd_p], %h_o;
L_EXIT:
    ret;
}}
"""


def residual_add_bf16_ptx(target: str) -> str:
    """Zero-spill BF16 elementwise ``out = a + scale * b``."""
    ver = _ptx_version_for_target(target)
    return f"""
.version {ver}
.target {target}
.address_size 64

.visible .entry smol_residual_add_bf16(
    .param .u64 p_a,
    .param .u64 p_b,
    .param .u64 p_out,
    .param .u32 p_n,
    .param .f32 p_scale
)
.maxntid 256, 1, 1
{{
    .reg .pred %p_ok;
    .reg .b16 %h_a, %h_b, %h_o;
    .reg .u32 %r_cta, %r_tid, %r_i, %r_n;
    .reg .u64 %rd_a, %rd_b, %rd_o, %rd_off, %rd_p;
    .reg .f32 %f_a, %f_b, %f_s, %f_y;

    mov.u32 %r_cta, %ctaid.x;
    mov.u32 %r_tid, %tid.x;
    mad.lo.u32 %r_i, %r_cta, 256, %r_tid;
    ld.param.u32 %r_n, [p_n];
    setp.lt.u32 %p_ok, %r_i, %r_n;
    @!%p_ok bra L_EXIT;

    ld.param.u64 %rd_a, [p_a];
    ld.param.u64 %rd_b, [p_b];
    ld.param.u64 %rd_o, [p_out];
    ld.param.f32 %f_s, [p_scale];
    mul.wide.u32 %rd_off, %r_i, 2;

    add.u64 %rd_p, %rd_a, %rd_off;
    ld.global.u16 %h_a, [%rd_p];
    cvt.f32.bf16 %f_a, %h_a;

    add.u64 %rd_p, %rd_b, %rd_off;
    ld.global.u16 %h_b, [%rd_p];
    cvt.f32.bf16 %f_b, %h_b;

    fma.rn.f32 %f_y, %f_b, %f_s, %f_a;
    cvt.rn.bf16.f32 %h_o, %f_y;
    add.u64 %rd_p, %rd_o, %rd_off;
    st.global.u16 [%rd_p], %h_o;
L_EXIT:
    ret;
}}
"""


def compute_paged_slots_ptx(target: str) -> str:
    """Zero-spill GPU slot computation ``(page_table, kv_lens, block_shift) -> (positions, slots)``."""
    ver = _ptx_version_for_target(target)
    return f"""
.version {ver}
.target {target}
.address_size 64

.visible .entry smol_compute_paged_slots(
    .param .u64 p_pt,
    .param .u64 p_lens,
    .param .u64 p_pos,
    .param .u64 p_slots,
    .param .u32 p_batch,
    .param .u32 p_max_blks,
    .param .u32 p_bshift
)
.maxntid 256, 1, 1
{{
    .reg .pred %p_ok, %p_pos;
    .reg .s32 %s_len, %s_pos, %s_pblk, %s_slot;
    .reg .u32 %r_cta, %r_tid, %r_b, %r_batch, %r_mblk, %r_sh, %r_mask, %r_lblk, %r_off, %r_idx;
    .reg .u64 %rd_pt, %rd_lens, %rd_pos, %rd_slots, %rd_off, %rd_p;

    mov.u32 %r_cta, %ctaid.x;
    mov.u32 %r_tid, %tid.x;
    mad.lo.u32 %r_b, %r_cta, 256, %r_tid;
    ld.param.u32 %r_batch, [p_batch];
    setp.lt.u32 %p_ok, %r_b, %r_batch;
    @!%p_ok bra L_EXIT;

    ld.param.u64 %rd_pt, [p_pt];
    ld.param.u64 %rd_lens, [p_lens];
    ld.param.u64 %rd_pos, [p_pos];
    ld.param.u64 %rd_slots, [p_slots];
    ld.param.u32 %r_mblk, [p_max_blks];
    ld.param.u32 %r_sh, [p_bshift];

    mul.wide.u32 %rd_off, %r_b, 4;
    add.u64 %rd_p, %rd_lens, %rd_off;
    ld.global.s32 %s_len, [%rd_p];
    sub.s32 %s_pos, %s_len, 1;
    setp.ge.s32 %p_pos, %s_pos, 0;
    @!%p_pos bra L_INVALID;

    shr.u32 %r_lblk, %s_pos, %r_sh;
    mov.u32 %r_mask, 1;
    shl.b32 %r_mask, %r_mask, %r_sh;
    sub.u32 %r_mask, %r_mask, 1;
    and.b32 %r_off, %s_pos, %r_mask;

    mad.lo.u32 %r_idx, %r_b, %r_mblk, %r_lblk;
    mul.wide.u32 %rd_off, %r_idx, 4;
    add.u64 %rd_p, %rd_pt, %rd_off;
    ld.global.s32 %s_pblk, [%rd_p];
    shl.b32 %s_slot, %s_pblk, %r_sh;
    or.b32 %s_slot, %s_slot, %r_off;
    bra L_STORE;

L_INVALID:
    mov.s32 %s_pos, -1;
    mov.s32 %s_slot, -1;

L_STORE:
    mul.wide.u32 %rd_off, %r_b, 4;
    add.u64 %rd_p, %rd_pos, %rd_off;
    st.global.s32 [%rd_p], %s_pos;
    add.u64 %rd_p, %rd_slots, %rd_off;
    st.global.s32 [%rd_p], %s_slot;
L_EXIT:
    ret;
}}
"""


def convergence_halt_bf16_ptx(target: str) -> str:
    """Zero-spill single-CTA deterministic FP32 convergence halting kernel for ``PingPongWhileRunner``."""
    ver = _ptx_version_for_target(target)
    red_diff = "\n".join(
        emit_cta_reduce_sum_256(
            "%f_diff_sq",
            "smem_diff",
            lane_reg="%r_lane",
            warp_reg="%r_warp",
            tmp_f32="%f_sh",
            tmp_u64="%rd_tmp",
            ptr_u64="%rd_sm",
            pred_reg="%p_l0",
            label="AFTER_CONV_DIFF",
        )
    )
    red_norm = "\n".join(
        emit_cta_reduce_sum_256(
            "%f_norm_sq",
            "smem_norm",
            lane_reg="%r_lane",
            warp_reg="%r_warp",
            tmp_f32="%f_sh",
            tmp_u64="%rd_tmp",
            ptr_u64="%rd_sm",
            pred_reg="%p_l0",
            label="AFTER_CONV_NORM",
        )
    )
    return f"""
.version {ver}
.target {target}
.address_size 64

.visible .entry smol_convergence_halt_bf16(
    .param .u64 p_curr,
    .param .u64 p_prev,
    .param .u64 p_flag,
    .param .u64 p_metric,
    .param .u32 p_n,
    .param .f32 p_tol_sq,
    .param .f32 p_eps
)
.maxntid 256, 1, 1
{{
    .shared .align 4 .f32 smem_diff[8];
    .shared .align 4 .f32 smem_norm[8];
    .reg .pred %p_loop, %p_l0, %p_t0, %p_cont, %p_has_m;
    .reg .b16 %h_c, %h_p;
    .reg .u32 %r_tid, %r_lane, %r_warp, %r_n, %r_i, %r_flag;
    .reg .u64 %rd_c, %rd_p, %rd_flag, %rd_m, %rd_off, %rd_tmp, %rd_sm, %rd_addr;
    .reg .f32 %f_c, %f_p, %f_d, %f_diff_sq, %f_norm_sq, %f_sh, %f_eps, %f_tol_sq, %f_den, %f_ratio;

    mov.u32 %r_tid, %tid.x;
    and.b32 %r_lane, %r_tid, 31;
    shr.u32 %r_warp, %r_tid, 5;

    ld.param.u64 %rd_c, [p_curr];
    ld.param.u64 %rd_p, [p_prev];
    ld.param.u64 %rd_flag, [p_flag];
    ld.param.u64 %rd_m, [p_metric];
    ld.param.u32 %r_n, [p_n];
    ld.param.f32 %f_tol_sq, [p_tol_sq];
    ld.param.f32 %f_eps, [p_eps];

    mov.f32 %f_diff_sq, 0f00000000;
    mov.f32 %f_norm_sq, 0f00000000;
    mov.u32 %r_i, %r_tid;
L_LOOP:
    setp.lt.u32 %p_loop, %r_i, %r_n;
    @!%p_loop bra L_LOOP_DONE;
    mul.wide.u32 %rd_off, %r_i, 2;
    add.u64 %rd_addr, %rd_c, %rd_off;
    ld.global.u16 %h_c, [%rd_addr];
    cvt.f32.bf16 %f_c, %h_c;
    add.u64 %rd_addr, %rd_p, %rd_off;
    ld.global.u16 %h_p, [%rd_addr];
    cvt.f32.bf16 %f_p, %h_p;
    sub.f32 %f_d, %f_c, %f_p;
    fma.rn.f32 %f_diff_sq, %f_d, %f_d, %f_diff_sq;
    fma.rn.f32 %f_norm_sq, %f_c, %f_c, %f_norm_sq;
    add.u32 %r_i, %r_i, 256;
    bra L_LOOP;
L_LOOP_DONE:

{red_diff}
{red_norm}

    setp.eq.u32 %p_t0, %r_tid, 0;
    @!%p_t0 bra L_EXIT;
    add.f32 %f_den, %f_norm_sq, %f_eps;
    div.rn.f32 %f_ratio, %f_diff_sq, %f_den;
    setp.ne.u64 %p_has_m, %rd_m, 0;
    @%p_has_m st.global.f32 [%rd_m], %f_ratio;
    setp.gt.f32 %p_cont, %f_ratio, %f_tol_sq;
    selp.u32 %r_flag, 1, 0, %p_cont;
    st.global.s32 [%rd_flag], %r_flag;
L_EXIT:
    ret;
}}
"""


def ouro_exit_gate_bf16_ptx(target: str) -> str:
    """Zero-spill Ouro cumulative survival halting gate kernel writing ``continue_flag[0]``."""
    ver = _ptx_version_for_target(target)
    red = "\n".join(
        emit_cta_reduce_sum_256(
            "%f_dot",
            "smem_gate",
            lane_reg="%r_lane",
            warp_reg="%r_warp",
            tmp_f32="%f_sh",
            tmp_u64="%rd_tmp",
            ptr_u64="%rd_sm",
            pred_reg="%p_l0",
            label="AFTER_OURO_DOT",
        )
    )
    return f"""
.version {ver}
.target {target}
.address_size 64

.visible .entry smol_ouro_exit_gate_bf16(
    .param .u64 p_h,
    .param .u64 p_wg,
    .param .u64 p_cum,
    .param .u64 p_mask,
    .param .u64 p_flag,
    .param .u32 p_batch,
    .param .u32 p_d,
    .param .f32 p_bg,
    .param .f32 p_thr
)
.maxntid 256, 1, 1
{{
    .shared .align 4 .f32 smem_gate[8];
    .reg .pred %p_b, %p_c, %p_l0, %p_t0, %p_act;
    .reg .b16 %h_x;
    .reg .u32 %r_tid, %r_lane, %r_warp, %r_b, %r_batch, %r_d, %r_c, %r_any, %r_act;
    .reg .u64 %rd_h, %rd_wg, %rd_cum, %rd_mask, %rd_flag, %rd_row, %rd_off, %rd_tmp, %rd_sm, %rd_p;
    .reg .f32 %f_dot, %f_x, %f_w, %f_sh, %f_bg, %f_thr, %f_z, %f_e, %f_prob, %f_cdf, %f_rem;

    mov.u32 %r_tid, %tid.x;
    and.b32 %r_lane, %r_tid, 31;
    shr.u32 %r_warp, %r_tid, 5;

    ld.param.u64 %rd_h, [p_h];
    ld.param.u64 %rd_wg, [p_wg];
    ld.param.u64 %rd_cum, [p_cum];
    ld.param.u64 %rd_mask, [p_mask];
    ld.param.u64 %rd_flag, [p_flag];
    ld.param.u32 %r_batch, [p_batch];
    ld.param.u32 %r_d, [p_d];
    ld.param.f32 %f_bg, [p_bg];
    ld.param.f32 %f_thr, [p_thr];

    mov.u32 %r_any, 0;
    mov.u32 %r_b, 0;
L_BATCH:
    setp.lt.u32 %p_b, %r_b, %r_batch;
    @!%p_b bra L_BATCH_DONE;

    mul.wide.u32 %rd_tmp, %r_b, %r_d;
    shl.b64 %rd_tmp, %rd_tmp, 1;
    add.u64 %rd_row, %rd_h, %rd_tmp;

    mov.f32 %f_dot, 0f00000000;
    mov.u32 %r_c, %r_tid;
L_DOT:
    setp.lt.u32 %p_c, %r_c, %r_d;
    @!%p_c bra L_DOT_DONE;
    mul.wide.u32 %rd_off, %r_c, 2;
    add.u64 %rd_p, %rd_row, %rd_off;
    ld.global.u16 %h_x, [%rd_p];
    cvt.f32.bf16 %f_x, %h_x;
    mul.wide.u32 %rd_off, %r_c, 4;
    add.u64 %rd_p, %rd_wg, %rd_off;
    ld.global.f32 %f_w, [%rd_p];
    fma.rn.f32 %f_dot, %f_x, %f_w, %f_dot;
    add.u32 %r_c, %r_c, 256;
    bra L_DOT;
L_DOT_DONE:

{red}

    setp.eq.u32 %p_t0, %r_tid, 0;
    @!%p_t0 bra L_NEXT_B;

    add.f32 %f_z, %f_dot, %f_bg;
    neg.f32 %f_z, %f_z;
    max.f32 %f_z, %f_z, {_CLAMP_EXP_LO_HEX};
    min.f32 %f_z, %f_z, {_CLAMP_EXP_HI_HEX};
    mul.rn.f32 %f_z, %f_z, {_LOG2E_HEX};
    ex2.approx.f32 %f_e, %f_z;
    add.f32 %f_e, %f_e, 0f3f800000;
    rcp.rn.f32 %f_prob, %f_e;

    mul.wide.u32 %rd_off, %r_b, 4;
    add.u64 %rd_p, %rd_cum, %rd_off;
    ld.global.f32 %f_cdf, [%rd_p];
    sub.f32 %f_rem, 0f3f800000, %f_cdf;
    fma.rn.f32 %f_cdf, %f_rem, %f_prob, %f_cdf;
    st.global.f32 [%rd_p], %f_cdf;

    setp.lt.f32 %p_act, %f_cdf, %f_thr;
    selp.u32 %r_act, 1, 0, %p_act;
    add.u64 %rd_p, %rd_mask, %rd_off;
    st.global.s32 [%rd_p], %r_act;
    or.b32 %r_any, %r_any, %r_act;

L_NEXT_B:
    bar.sync 0;
    add.u32 %r_b, %r_b, 1;
    bra L_BATCH;
L_BATCH_DONE:

    setp.eq.u32 %p_t0, %r_tid, 0;
    @%p_t0 st.global.s32 [%rd_flag], %r_any;
    ret;
}}
"""


def compile_all_decode_ptx_helpers(
    targets: tuple[str, ...] = PTX_TARGETS,
) -> dict[str, dict[str, dict[str, int]]]:
    """Offline ``$0.00`` CPU compile + strict ``allow_spill=False, lint=True`` audit across all targets."""
    generators: dict[str, Callable[[str], str]] = {
        "smol_rms_mix_bf16": rms_mix_bf16_ptx,
        "smol_swiglu_bf16": swiglu_bf16_ptx,
        "smol_residual_add_bf16": residual_add_bf16_ptx,
        "smol_compute_paged_slots": compute_paged_slots_ptx,
        "smol_convergence_halt_bf16": convergence_halt_bf16_ptx,
        "smol_ouro_exit_gate_bf16": ouro_exit_gate_bf16_ptx,
    }
    report: dict[str, dict[str, dict[str, int]]] = {}
    for kname, fn in generators.items():
        report[kname] = {}
        for tgt in targets:
            cubin, stats = compile_ptx_to_cubin(fn(tgt), target=tgt, allow_spill=False, lint=True)
            report[kname][tgt] = {
                "cubin_bytes": len(cubin),
                "regs": int(stats["regs"]),
                "stack_bytes": int(stats["stack_bytes"]),
                "spill_stores": int(stats["spill_stores"]),
                "spill_loads": int(stats["spill_loads"]),
                "smem_bytes": int(stats["smem_bytes"]),
            }
    return report


# ---------------------------------------------------------------------------
# GPU Launchers & Exact Float64 CPU Oracles for Decode Helpers
# ---------------------------------------------------------------------------


def rms_mix_ref_f64(
    h: np.ndarray,
    weight: np.ndarray,
    *,
    h_pre: np.ndarray | None = None,
    alpha: float = 1.0,
    beta: float = 0.0,
    eps: float = 1e-6,
) -> np.ndarray:
    h64 = np.asarray(h, dtype=np.float64) * float(alpha)
    if h_pre is not None and beta != 0.0:
        h64 = h64 + np.asarray(h_pre, dtype=np.float64) * float(beta)
    w64 = np.asarray(weight, dtype=np.float64)
    inv = 1.0 / np.sqrt(np.mean(h64 * h64, axis=-1, keepdims=True) + float(eps))
    return h64 * inv * w64


def rms_mix_bf16(
    h: Any,
    weight: Any,
    *,
    h_pre: Any = None,
    alpha: float = 1.0,
    beta: float = 0.0,
    eps: float = 1e-6,
    out: Any = None,
    target: str | None = None,
    stream: Any = None,
) -> Any:
    import sleek

    _check_cuda("h", h, ("bfloat16",), "rms_mix_bf16")
    _check_cuda("weight", weight, ("bfloat16",), "rms_mix_bf16")
    hpre_ptr = 0
    if h_pre is not None:
        _check_cuda("h_pre", h_pre, ("bfloat16",), "rms_mix_bf16")
        hpre_ptr = int(h_pre.data_ptr())
    B, D = int(h.shape[0]), int(h.shape[1])
    if out is None:
        out = sleek.empty((B, D), dtype=sleek.bfloat16, device="cuda")
    eff_t = str(resolve_target(target))
    eff_s = resolve_stream(ref=h, stream=stream)
    nk = _cached_ptx(eff_t, "rms_mix", "smol_rms_mix_bf16", lambda: rms_mix_bf16_ptx(eff_t))
    nk.launch(
        grid=(B, 1, 1),
        block=(256, 1, 1),
        args=[h, ("u64", hpre_ptr), weight, out, ("u32", D), ("f32", float(alpha)), ("f32", float(beta)), ("f32", float(eps))],
        stream=eff_s,
    )
    return out


def swiglu_bf16(gate: Any, up: Any, *, out: Any = None, target: str | None = None, stream: Any = None) -> Any:
    import sleek

    _check_cuda("gate", gate, ("bfloat16",), "swiglu_bf16")
    _check_cuda("up", up, ("bfloat16",), "swiglu_bf16")
    if out is None:
        out = sleek.empty(tuple(gate.shape), dtype=sleek.bfloat16, device="cuda")
    n = int(gate.numel())
    eff_t = str(resolve_target(target))
    eff_s = resolve_stream(ref=gate, stream=stream)
    nk = _cached_ptx(eff_t, "swiglu", "smol_swiglu_bf16", lambda: swiglu_bf16_ptx(eff_t))
    nk.launch(grid=((n + 255) // 256, 1, 1), block=(256, 1, 1), args=[gate, up, out, ("u32", n)], stream=eff_s)
    return out


def residual_add_bf16(
    a: Any, b: Any, *, scale: float = 1.0, out: Any = None, target: str | None = None, stream: Any = None
) -> Any:
    import sleek

    _check_cuda("a", a, ("bfloat16",), "residual_add_bf16")
    _check_cuda("b", b, ("bfloat16",), "residual_add_bf16")
    if out is None:
        out = sleek.empty(tuple(a.shape), dtype=sleek.bfloat16, device="cuda")
    n = int(a.numel())
    eff_t = str(resolve_target(target))
    eff_s = resolve_stream(ref=a, stream=stream)
    nk = _cached_ptx(eff_t, "res_add", "smol_residual_add_bf16", lambda: residual_add_bf16_ptx(eff_t))
    nk.launch(
        grid=((n + 255) // 256, 1, 1),
        block=(256, 1, 1),
        args=[a, b, out, ("u32", n), ("f32", float(scale))],
        stream=eff_s,
    )
    return out


def compute_paged_slots_ref(
    page_table: np.ndarray, kv_lens: np.ndarray, block_size: int
) -> tuple[np.ndarray, np.ndarray]:
    pt = np.asarray(page_table, dtype=np.int32)
    lens = np.asarray(kv_lens, dtype=np.int32)
    B = int(pt.shape[0])
    positions = np.full((B,), -1, dtype=np.int32)
    slots = np.full((B,), -1, dtype=np.int32)
    for b in range(B):
        pos = int(lens[b]) - 1
        if pos >= 0:
            positions[b] = pos
            pblk = int(pt[b, pos // block_size])
            slots[b] = pblk * block_size + (pos % block_size)
    return positions, slots


def compute_paged_slots(
    page_table: Any,
    kv_lens: Any,
    *,
    block_size: int,
    positions_out: Any = None,
    slots_out: Any = None,
    target: str | None = None,
    stream: Any = None,
) -> tuple[Any, Any]:
    import sleek

    B, max_blks = int(page_table.shape[0]), int(page_table.shape[1])
    if positions_out is None:
        positions_out = sleek.empty((B,), dtype=sleek.int32, device="cuda")
    if slots_out is None:
        slots_out = sleek.empty((B,), dtype=sleek.int32, device="cuda")
    bshift = _BLOCK_SHIFT[int(block_size)]
    eff_t = str(resolve_target(target))
    eff_s = resolve_stream(ref=page_table, stream=stream)
    nk = _cached_ptx(eff_t, "slots", "smol_compute_paged_slots", lambda: compute_paged_slots_ptx(eff_t))
    nk.launch(
        grid=((B + 255) // 256, 1, 1),
        block=(256, 1, 1),
        args=[page_table, kv_lens, positions_out, slots_out, ("u32", B), ("u32", max_blks), ("u32", bshift)],
        stream=eff_s,
    )
    return positions_out, slots_out


def convergence_halt_ref_f64(
    h_curr: np.ndarray, h_prev: np.ndarray, *, tol_sq: float, eps: float = 1e-8
) -> tuple[int, float]:
    hc = np.asarray(h_curr, dtype=np.float64).reshape(-1)
    hp = np.asarray(h_prev, dtype=np.float64).reshape(-1)
    diff_sq = float(np.sum((hc - hp) ** 2))
    norm_sq = float(np.sum(hc**2))
    ratio = diff_sq / (norm_sq + float(eps))
    cont = 1 if (math.isfinite(ratio) and ratio > float(tol_sq)) else 0
    return cont, ratio


def convergence_halt_bf16(
    h_curr: Any,
    h_prev: Any,
    continue_flag: Any,
    *,
    tol_sq: float,
    eps: float = 1e-8,
    metric_out: Any = None,
    target: str | None = None,
    stream: Any = None,
) -> Any:
    metric_ptr = 0 if metric_out is None else int(metric_out.data_ptr())
    n = int(h_curr.numel())
    eff_t = str(resolve_target(target))
    eff_s = resolve_stream(ref=h_curr, stream=stream)
    nk = _cached_ptx(eff_t, "conv_halt", "smol_convergence_halt_bf16", lambda: convergence_halt_bf16_ptx(eff_t))
    nk.launch(
        grid=(1, 1, 1),
        block=(256, 1, 1),
        args=[h_curr, h_prev, continue_flag, ("u64", metric_ptr), ("u32", n), ("f32", float(tol_sq)), ("f32", float(eps))],
        stream=eff_s,
    )
    return continue_flag


def ouro_exit_gate_ref_f64(
    h: np.ndarray,
    w_gate: np.ndarray,
    cum_prob: np.ndarray,
    *,
    b_gate: float = 0.0,
    threshold: float = 0.9,
) -> tuple[np.ndarray, np.ndarray, int]:
    h64 = np.asarray(h, dtype=np.float64)
    wg = np.asarray(w_gate, dtype=np.float64).reshape(-1)
    cdf = np.asarray(cum_prob, dtype=np.float64).copy()
    logits = h64 @ wg + float(b_gate)
    probs = 1.0 / (1.0 + np.exp(np.clip(-logits, -88.0, 88.0)))
    cdf_new = cdf + (1.0 - cdf) * probs
    active = (cdf_new < float(threshold)).astype(np.int32)
    return cdf_new, active, int(np.any(active != 0))


def ouro_exit_gate_bf16(
    h: Any,
    w_gate: Any,
    cum_prob: Any,
    active_mask: Any,
    continue_flag: Any,
    *,
    b_gate: float = 0.0,
    threshold: float = 0.9,
    target: str | None = None,
    stream: Any = None,
) -> Any:
    B, D = int(h.shape[0]), int(h.shape[1])
    eff_t = str(resolve_target(target))
    eff_s = resolve_stream(ref=h, stream=stream)
    nk = _cached_ptx(eff_t, "ouro_gate", "smol_ouro_exit_gate_bf16", lambda: ouro_exit_gate_bf16_ptx(eff_t))
    nk.launch(
        grid=(1, 1, 1),
        block=(256, 1, 1),
        args=[
            h,
            w_gate,
            cum_prob,
            active_mask,
            continue_flag,
            ("u32", B),
            ("u32", D),
            ("f32", float(b_gate)),
            ("f32", float(threshold)),
        ],
        stream=eff_s,
    )
    return continue_flag


# ---------------------------------------------------------------------------
# KV Collapse Analytics & Blackwell L2 Residency Planner
# ---------------------------------------------------------------------------


def kv_collapse_analytics(
    cfg: LoopedSmolConfig,
    *,
    batch_size: int = 16,
    seq_len: int = 4096,
    num_steps: int | None = None,
) -> dict[str, Any]:
    """Exact BF16 KV-cache collapse comparison: ``per_step`` vs ``shared_terminal`` vs ``looped_mla``."""
    r = cfg.loop_depth if num_steps is None else int(num_steps)
    toks = int(batch_size) * int(seq_len)
    L_core = cfg.num_core_layers
    L_edge = cfg.num_prelude_layers + cfg.num_coda_layers
    L_eff = L_edge + r * L_core

    gqa_elems = 2 * cfg.num_key_value_heads * cfg.head_dim
    mha_elems = 2 * cfg.num_attention_heads * cfg.head_dim
    mla_elems = cfg.kv_lora_rank + cfg.qk_rope_head_dim

    # Core-only KV bytes (where loop sharing collapses r x -> 1 x)
    core_per_step_gqa = r * L_core * toks * gqa_elems * 2
    core_shared_gqa = L_core * toks * gqa_elems * 2
    core_looped_mla = L_core * toks * mla_elems * 2
    core_dense_mha = r * L_core * toks * mha_elems * 2

    # Full-model KV bytes (Prelude + Core + Coda)
    full_dense_mha = L_eff * toks * mha_elems * 2
    full_per_step_gqa = L_eff * toks * gqa_elems * 2
    full_shared_gqa = (L_edge + L_core) * toks * gqa_elems * 2
    full_looped_mla = (L_edge + L_core) * toks * mla_elems * 2

    return {
        "preset": cfg.name,
        "batch_size": int(batch_size),
        "seq_len": int(seq_len),
        "loop_depth": r,
        "effective_depth": L_eff,
        "gqa_ratio": cfg.gqa_ratio,
        "core_per_step_gqa_mib": round(core_per_step_gqa / float(1 << 20), 3),
        "core_shared_terminal_mib": round(core_shared_gqa / float(1 << 20), 3),
        "core_looped_mla_mib": round(core_looped_mla / float(1 << 20), 3),
        "core_dense_mha_mib": round(core_dense_mha / float(1 << 20), 3),
        "core_shared_vs_per_step_ratio": round(core_per_step_gqa / max(1.0, float(core_shared_gqa)), 3),
        "core_shared_vs_dense_mha_ratio": round(core_dense_mha / max(1.0, float(core_shared_gqa)), 3),
        "core_looped_mla_vs_per_step_gqa_ratio": round(core_per_step_gqa / max(1.0, float(core_looped_mla)), 3),
        "core_looped_mla_vs_dense_mha_ratio": round(core_dense_mha / max(1.0, float(core_looped_mla)), 3),
        "full_dense_mha_mib": round(full_dense_mha / float(1 << 20), 3),
        "full_per_step_gqa_mib": round(full_per_step_gqa / float(1 << 20), 3),
        "full_shared_terminal_mib": round(full_shared_gqa / float(1 << 20), 3),
        "full_looped_mla_mib": round(full_looped_mla / float(1 << 20), 3),
        "full_shared_vs_per_step_ratio": round(full_per_step_gqa / max(1.0, float(full_shared_gqa)), 3),
        "full_looped_mla_vs_dense_mha_ratio": round(full_dense_mha / max(1.0, float(full_looped_mla)), 3),
    }


def build_smol_core_arena_layout(cfg: LoopedSmolConfig) -> Any:
    """Build ONE contiguous 64-element-aligned ``sleek.arena.Layout`` for all 4 Smol core layers."""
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
            H, Dl, Dr = cfg.num_attention_heads, cfg.kv_lora_rank, cfg.qk_rope_head_dim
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
            Hq, Hkv, Dh = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim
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
    return Layout([("smol_core", entries)], align=64)


def plan_smol_core_l2_residency(
    cfg: LoopedSmolConfig,
    *,
    device_keys: tuple[str, ...] = ("rtx5070ti", "b200", "b300"),
) -> dict[str, Any]:
    """Pure-CPU ``$0.00`` contiguous Arena size & Blackwell L2 residency prediction."""
    import sleek
    from sleek.arena import Arena

    layout = build_smol_core_arena_layout(cfg)
    meta_arena = Arena(layout, {"bf16": sleek.bfloat16}, device="meta")
    st = meta_arena.storage("bf16")
    arena_bytes = int(st.numel()) * int(st.element_size())
    arena_mib = arena_bytes / float(1 << 20)
    per_device = {}
    for key in device_keys:
        cap = BLACKWELL_L2_CAPACITY_MIB.get(key.lower(), 64)
        per_device[key] = {
            "l2_capacity_mib": cap,
            "fits_entire_core_in_l2": arena_mib <= (0.85 * float(cap)),
            "l2_utilization_pct": round(100.0 * arena_mib / float(cap), 2),
        }
    return {
        "preset": cfg.name,
        "kv_mode": cfg.kv_mode,
        "num_core_layers": cfg.num_core_layers,
        "arena_bytes": arena_bytes,
        "arena_mib": round(arena_mib, 3),
        "per_device": per_device,
    }


@contextlib.contextmanager
def pin_core_arena_l2(
    model: LoopedSmolDecodeModel,
    *,
    enabled: bool = True,
    hit_ratio: float = 1.0,
    stream: Any = None,
):
    """Pin the contiguous 4-layer Smol core Arena in Blackwell L2 via ``sleek.cuda.l2_persist_window``."""
    from sleek import cuda

    ptr, nbytes = model.core_arena_span()
    if not enabled or ptr == 0 or nbytes <= 0:
        yield {"pinned": False, "arena_bytes": nbytes}
        return
    with cuda.l2_persist_window(
        ptr,
        nbytes,
        hit_ratio=float(hit_ratio),
        miss_prop="streaming",
        auto_limit=True,
        stream=stream,
    ):
        yield {"pinned": True, "arena_ptr": ptr, "arena_bytes": nbytes}


# ---------------------------------------------------------------------------
# Decode Weight Containers & Float64 CPU Reference Oracle (3:1 RoPE:NoPE + 3 KV Modes)
# ---------------------------------------------------------------------------


def build_decode_rope_table_f32(max_seq: int, head_dim: int, *, theta: float = 50_000.0) -> np.ndarray:
    """Build ``[max_seq, head_dim]`` FP32 packed ``[cos(0..D/2), sin(0..D/2)]`` table for ``PagedKVCache``."""
    half = head_dim // 2
    inv_freq = 1.0 / (float(theta) ** (np.arange(0, half, dtype=np.float64) * 2.0 / float(head_dim)))
    angles = np.arange(max_seq, dtype=np.float64)[:, None] * inv_freq[None, :]
    return np.ascontiguousarray(np.concatenate([np.cos(angles), np.sin(angles)], axis=-1).astype(np.float32))


@dataclass
class DecodeBlockWeightsNP:
    use_rope: bool
    w_norm1: np.ndarray
    w_norm2: np.ndarray
    w_o: np.ndarray
    w_gate: np.ndarray
    w_up: np.ndarray
    w_down: np.ndarray
    w_q: np.ndarray | None = None
    w_k: np.ndarray | None = None
    w_v: np.ndarray | None = None
    w_q_nope: np.ndarray | None = None
    w_q_pe: np.ndarray | None = None
    w_kv_lat: np.ndarray | None = None
    w_k_pe: np.ndarray | None = None


@dataclass
class DecodeModelWeightsNP:
    config: LoopedSmolConfig
    prelude: list[DecodeBlockWeightsNP]
    core: list[DecodeBlockWeightsNP]
    coda: list[DecodeBlockWeightsNP]
    w_adapt: np.ndarray | None = None
    w_exit_gate: np.ndarray | None = None
    b_exit_gate: float = -1.0
    w_final_norm: np.ndarray | None = None


def _make_decode_block_weights(
    cfg: LoopedSmolConfig, rng: np.random.Generator, *, use_rope: bool, scale_mult: float = 0.25
) -> DecodeBlockWeightsNP:
    D, inter = cfg.hidden_size, cfg.intermediate_size
    inv_d = scale_mult / math.sqrt(float(D))
    inv_i = scale_mult / math.sqrt(float(inter))
    w_norm1 = np.ones((D,), dtype=np.float32)
    w_norm2 = np.ones((D,), dtype=np.float32)
    w_gate = rng.normal(0.0, inv_d, size=(inter, D)).astype(np.float32)
    w_up = rng.normal(0.0, inv_d, size=(inter, D)).astype(np.float32)
    w_down = rng.normal(0.0, inv_i, size=(D, inter)).astype(np.float32)

    if cfg.kv_mode == "looped_mla":
        H, Dl, Dr = cfg.num_attention_heads, cfg.kv_lora_rank, cfg.qk_rope_head_dim
        inv_hd = scale_mult / math.sqrt(float(H * Dl))
        return DecodeBlockWeightsNP(
            use_rope=use_rope,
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

    Hq, Hkv, Dh = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim
    inv_hq = scale_mult / math.sqrt(float(Hq * Dh))
    return DecodeBlockWeightsNP(
        use_rope=use_rope,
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


def make_decode_weights_np(
    cfg: LoopedSmolConfig, *, seed: int = 2026, scale_mult: float = 0.25
) -> DecodeModelWeightsNP:
    rng = np.random.default_rng(int(seed))
    D = cfg.hidden_size
    prelude = [
        _make_decode_block_weights(cfg, rng, use_rope=r, scale_mult=scale_mult)
        for r in cfg.prelude_rope_schedule()
    ]
    core = [
        _make_decode_block_weights(cfg, rng, use_rope=r, scale_mult=scale_mult)
        for r in cfg.core_rope_schedule()
    ]
    coda = [
        _make_decode_block_weights(cfg, rng, use_rope=r, scale_mult=scale_mult)
        for r in cfg.coda_rope_schedule()
    ]
    return DecodeModelWeightsNP(
        config=cfg,
        prelude=prelude,
        core=core,
        coda=coda,
        w_adapt=np.ones((D,), dtype=np.float32) if cfg.use_input_injection else None,
        w_exit_gate=rng.normal(0.0, 1.0 / math.sqrt(float(D)), size=(D,)).astype(np.float32),
        b_exit_gate=float(cfg.ouro_gate_bias_init),
        w_final_norm=np.ones((D,), dtype=np.float32),
    )


def _rope_neox_f64(x: np.ndarray, cos_sin: np.ndarray, positions: np.ndarray) -> np.ndarray:
    x64 = np.asarray(x, dtype=np.float64)
    cs = np.asarray(cos_sin, dtype=np.float64)
    pos = np.asarray(positions, dtype=np.int64)
    half = x64.shape[-1] // 2
    out = x64.copy()
    for b in range(x64.shape[0]):
        p = int(pos[b])
        if 0 <= p < cs.shape[0]:
            c, s = cs[p, :half], cs[p, half:]
            x0, x1 = x64[b, :, :half], x64[b, :, half:]
            out[b, :, :half] = x0 * c - x1 * s
            out[b, :, half:] = x0 * s + x1 * c
    return out


def _swiglu_f64(g: np.ndarray, u: np.ndarray) -> np.ndarray:
    sig = 1.0 / (1.0 + np.exp(np.clip(-g, -88.0, 88.0)))
    return (g * sig) * u


def _decode_block_ref_f64(
    x: np.ndarray,
    bw: DecodeBlockWeightsNP,
    cfg: LoopedSmolConfig,
    *,
    kv_pair: tuple[np.ndarray, np.ndarray],
    page_table: np.ndarray,
    kv_lens: np.ndarray,
    cos_sin: np.ndarray | None,
    residual_scale: float = 0.5,
    bf16_round: bool = False,
) -> tuple[np.ndarray, tuple[np.ndarray, np.ndarray]]:
    rnd = round_bf16_np if bf16_round else (lambda a: np.asarray(a, dtype=np.float64))
    B = x.shape[0]
    bs = cfg.kv_block_size
    h = rnd(x)
    h_norm = rnd(rms_mix_ref_f64(h, bw.w_norm1, eps=cfg.rms_norm_eps))
    positions, slots = compute_paged_slots_ref(page_table, kv_lens, bs)

    if cfg.kv_mode == "looped_mla":
        assert bw.w_q_nope is not None and bw.w_q_pe is not None
        assert bw.w_kv_lat is not None and bw.w_k_pe is not None
        H, Dl, Dr = cfg.num_attention_heads, cfg.kv_lora_rank, cfg.qk_rope_head_dim
        scale = 1.0 / math.sqrt(float(Dl + Dr))
        qn = rnd(h_norm @ bw.w_q_nope.astype(np.float64).T).reshape(B, H, Dl)
        qp = rnd(h_norm @ bw.w_q_pe.astype(np.float64).T).reshape(B, H, Dr)
        ckv = rnd(h_norm @ bw.w_kv_lat.astype(np.float64).T)
        kpe = rnd(h_norm @ bw.w_k_pe.astype(np.float64).T)
        cc, kc = np.asarray(kv_pair[0], dtype=np.float64).copy(), np.asarray(kv_pair[1], dtype=np.float64).copy()
        for b in range(B):
            sl = int(slots[b])
            if sl >= 0:
                cc[sl // bs, sl % bs] = ckv[b]
                kc[sl // bs, sl % bs] = kpe[b]
        attn = np.zeros((B, H, Dl), dtype=np.float64)
        for b in range(B):
            L = int(kv_lens[b])
            if L <= 0:
                continue
            c_seq = np.stack([cc[int(page_table[b, t // bs]), t % bs] for t in range(L)], axis=0)
            k_seq = np.stack([kc[int(page_table[b, t // bs]), t % bs] for t in range(L)], axis=0)
            for hd in range(H):
                sc = (c_seq @ qn[b, hd] + k_seq @ qp[b, hd]) * scale
                mx = float(np.max(sc))
                w = np.exp(sc - mx)
                attn[b, hd] = (w / float(np.sum(w))) @ c_seq
        attn_flat = rnd(attn).reshape(B, H * Dl)
        new_kv = (cc, kc)
    else:
        assert bw.w_q is not None and bw.w_k is not None and bw.w_v is not None
        Hq, Hkv, Dh = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim
        gqa = Hq // Hkv
        scale = 1.0 / math.sqrt(float(Dh))
        q = rnd(h_norm @ bw.w_q.astype(np.float64).T).reshape(B, Hq, Dh)
        k = rnd(h_norm @ bw.w_k.astype(np.float64).T).reshape(B, Hkv, Dh)
        v = rnd(h_norm @ bw.w_v.astype(np.float64).T).reshape(B, Hkv, Dh)
        if bw.use_rope:
            assert cos_sin is not None
            q = _rope_neox_f64(q, cos_sin, positions)
            k = _rope_neox_f64(k, cos_sin, positions)
        kc, vc = np.asarray(kv_pair[0], dtype=np.float64).copy(), np.asarray(kv_pair[1], dtype=np.float64).copy()
        for b in range(B):
            sl = int(slots[b])
            if sl >= 0:
                kc[sl // bs, sl % bs] = k[b]
                vc[sl // bs, sl % bs] = v[b]
        attn = np.zeros((B, Hq, Dh), dtype=np.float64)
        for b in range(B):
            L = int(kv_lens[b])
            if L <= 0:
                continue
            k_seq = np.stack([kc[int(page_table[b, t // bs]), t % bs] for t in range(L)], axis=0)
            v_seq = np.stack([vc[int(page_table[b, t // bs]), t % bs] for t in range(L)], axis=0)
            for hd in range(Hq):
                hk = hd // gqa
                sc = (k_seq[:, hk, :] @ q[b, hd, :]) * scale
                mx = float(np.max(sc))
                w = np.exp(sc - mx)
                attn[b, hd] = (w / float(np.sum(w))) @ v_seq[:, hk, :]
        attn_flat = rnd(attn).reshape(B, Hq * Dh)
        new_kv = (kc, vc)

    proj = rnd(attn_flat @ bw.w_o.astype(np.float64).T)
    h1 = rnd(h + residual_scale * proj)
    h1_n = rnd(rms_mix_ref_f64(h1, bw.w_norm2, eps=cfg.rms_norm_eps))
    gate = rnd(h1_n @ bw.w_gate.astype(np.float64).T)
    up = rnd(h1_n @ bw.w_up.astype(np.float64).T)
    down = rnd(rnd(_swiglu_f64(gate, up)) @ bw.w_down.astype(np.float64).T)
    return rnd(h1 + residual_scale * down), new_kv


def decode_model_forward_ref_f64(
    x: np.ndarray,
    weights: DecodeModelWeightsNP,
    *,
    kv_caches: dict[str, list[tuple[np.ndarray, np.ndarray]]],
    page_table: np.ndarray,
    kv_lens: np.ndarray,
    cos_sin: np.ndarray | None = None,
    max_steps: int | None = None,
    halt_mode: str = "fixed",
    tol_sq: float = 1e-6,
    exit_threshold: float | None = None,
    residual_scale: float = 0.5,
    bf16_round: bool = False,
) -> dict[str, Any]:
    """Exact float64 reference for Prelude -> Core (x K, 3:1 RoPE:NoPE) -> Coda decode."""
    cfg = weights.config
    K = cfg.loop_depth if max_steps is None else int(max_steps)
    caches = {sec: [(a.copy(), b.copy()) for a, b in pairs] for sec, pairs in kv_caches.items()}

    h = np.asarray(x, dtype=np.float64)
    for i, bw in enumerate(weights.prelude):
        h, caches["prelude"][i] = _decode_block_ref_f64(
            h, bw, cfg, kv_pair=caches["prelude"][i], page_table=page_table, kv_lens=kv_lens,
            cos_sin=cos_sin, residual_scale=residual_scale, bf16_round=bf16_round,
        )
    h_pre = h.copy()

    B = h.shape[0]
    cum_prob = np.zeros((B,), dtype=np.float64)
    thr = cfg.ouro_exit_threshold if exit_threshold is None else float(exit_threshold)
    ratios: list[float] = []
    trajectory: list[np.ndarray] = []
    steps_executed = 0

    for step in range(K):
        h_prev = h.copy()
        if cfg.use_input_injection:
            assert weights.w_adapt is not None
            cur = rms_mix_ref_f64(
                h_prev, weights.w_adapt, h_pre=h_pre, alpha=cfg.inject_alpha, beta=cfg.inject_beta, eps=cfg.rms_norm_eps
            )
            if bf16_round:
                cur = round_bf16_np(cur)
        else:
            cur = h_prev

        for li, bw in enumerate(weights.core):
            pidx = step * cfg.num_core_layers + li if cfg.kv_mode == "per_step" else li
            cur, caches["core"][pidx] = _decode_block_ref_f64(
                cur, bw, cfg, kv_pair=caches["core"][pidx], page_table=page_table, kv_lens=kv_lens,
                cos_sin=cos_sin, residual_scale=residual_scale, bf16_round=bf16_round,
            )

        h = cur
        steps_executed += 1
        trajectory.append(h.copy())
        cont_conv, ratio = convergence_halt_ref_f64(h, h_prev, tol_sq=tol_sq)
        ratios.append(ratio)

        if halt_mode == "convergence" and cont_conv == 0:
            break
        if halt_mode == "ouro_gate":
            assert weights.w_exit_gate is not None
            cum_prob, _act, cont_g = ouro_exit_gate_ref_f64(
                h, weights.w_exit_gate, cum_prob, b_gate=weights.b_exit_gate, threshold=thr
            )
            if cont_g == 0:
                break

    for i, bw in enumerate(weights.coda):
        h, caches["coda"][i] = _decode_block_ref_f64(
            h, bw, cfg, kv_pair=caches["coda"][i], page_table=page_table, kv_lens=kv_lens,
            cos_sin=cos_sin, residual_scale=residual_scale, bf16_round=bf16_round,
        )

    if weights.w_final_norm is not None:
        h = rms_mix_ref_f64(h, weights.w_final_norm, eps=cfg.rms_norm_eps)
        if bf16_round:
            h = round_bf16_np(h)

    return {
        "out": h,
        "steps_executed": steps_executed,
        "convergence_ratios": ratios,
        "cum_prob": cum_prob,
        "trajectory": trajectory,
        "kv_caches": caches,
    }


# ---------------------------------------------------------------------------
# Pure-CPU Reference Simulator for PingPongWhileRunner(..., unroll_k=2)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PingPongSimulationResult:
    final_state: np.ndarray
    iters_executed: int
    while_dispatches: int
    final_buffer: str  # "h0" or "h1"
    ratios: tuple[float, ...]
    mem_copies: int = 0


def simulate_pingpong_while_f64(
    h_init: np.ndarray,
    step_fn: Callable[[np.ndarray, int], np.ndarray],
    *,
    max_steps: int,
    unroll_k: int = 2,
    tol_sq: float = 0.0,
    init_continue: int = 1,
    halt_fn: Callable[[np.ndarray, np.ndarray, int], tuple[int, float]] | None = None,
) -> PingPongSimulationResult:
    """Exact CPU mirror of Track 1 ``sleek.graph.PingPongWhileRunner(..., unroll_k=2)``."""
    k = int(unroll_k)
    if k < 2 or (k % 2) != 0:
        raise ValueError(f"PingPongWhileRunner requires even unroll_k >= 2, got {k}")

    h0 = np.asarray(h_init, dtype=np.float64).copy()
    h1 = np.zeros_like(h0)
    steps_left = int(max_steps)
    iters_done = 0
    dispatches = 0
    cont_flag = 1 if init_continue else 0
    ratios: list[float] = []

    def _eval(curr: np.ndarray, prev: np.ndarray, s_idx: int) -> tuple[int, float]:
        if halt_fn is not None:
            return halt_fn(curr, prev, s_idx)
        return convergence_halt_ref_f64(curr, prev, tol_sq=tol_sq)

    while_cond = 1 if (steps_left > 0 and cont_flag != 0) else 0
    while while_cond != 0:
        dispatches += 1
        for sub in range(k):
            if sub == 0:
                src, dst_is_h1 = h0, True
            else:
                if while_cond == 0:
                    break
                dst_is_h1 = (sub % 2) == 0
                src = h0 if dst_is_h1 else h1
            nxt = np.asarray(step_fn(src, iters_done), dtype=np.float64)
            if dst_is_h1:
                h1 = nxt
            else:
                h0 = nxt
            cont_flag, ratio = _eval(nxt, src, iters_done)
            ratios.append(ratio)
            iters_done += 1
            steps_left -= 1
            while_cond = 1 if (steps_left > 0 and cont_flag != 0) else 0

    buf = "h0" if (iters_done % 2 == 0) else "h1"
    return PingPongSimulationResult(
        final_state=h0.copy() if buf == "h0" else h1.copy(),
        iters_executed=iters_done,
        while_dispatches=dispatches,
        final_buffer=buf,
        ratios=tuple(ratios),
        mem_copies=0,
    )


# ---------------------------------------------------------------------------
# Zero-PyTorch Blackwell GPU Decode Runtime + PingPongWhileRunner Integration
# ---------------------------------------------------------------------------


@dataclass
class DecodeWorkspace:
    batch_size: int
    h_norm: Any
    attn_proj: Any
    h_mid: Any
    gate: Any
    up: Any
    act: Any
    down: Any
    positions: Any
    slots: Any
    q: Any = None
    k: Any = None
    v: Any = None
    attn_out: Any = None
    q_nope: Any = None
    q_pe: Any = None
    ckv: Any = None
    kpe: Any = None
    mla_out: Any = None

    @classmethod
    def allocate(cls, cfg: LoopedSmolConfig, batch_size: int) -> DecodeWorkspace:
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
            positions=sleek.empty((B,), dtype=sleek.int32, device="cuda"),
            slots=sleek.empty((B,), dtype=sleek.int32, device="cuda"),
        )
        if cfg.kv_mode == "looped_mla":
            H, Dl, Dr = cfg.num_attention_heads, cfg.kv_lora_rank, cfg.qk_rope_head_dim
            ws.q_nope = sleek.empty((B, H * Dl), dtype=sleek.bfloat16, device="cuda")
            ws.q_pe = sleek.empty((B, H * Dr), dtype=sleek.bfloat16, device="cuda")
            ws.ckv = sleek.empty((B, Dl), dtype=sleek.bfloat16, device="cuda")
            ws.kpe = sleek.empty((B, Dr), dtype=sleek.bfloat16, device="cuda")
            ws.mla_out = sleek.empty((B, H, Dl), dtype=sleek.bfloat16, device="cuda")
        else:
            Hq, Hkv, Dh = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim
            ws.q = sleek.empty((B, Hq * Dh), dtype=sleek.bfloat16, device="cuda")
            ws.k = sleek.empty((B, Hkv * Dh), dtype=sleek.bfloat16, device="cuda")
            ws.v = sleek.empty((B, Hkv * Dh), dtype=sleek.bfloat16, device="cuda")
            ws.attn_out = sleek.empty((B, Hq, Dh), dtype=sleek.bfloat16, device="cuda")
        return ws


@dataclass
class DecodeKVState:
    config: LoopedSmolConfig
    prelude_pools: list[Any]
    core_pools: list[Any]
    coda_pools: list[Any]
    max_steps: int
    kv_layer_map: dict[tuple[int, int], int] = field(default_factory=dict)

    @classmethod
    def allocate(
        cls, cfg: LoopedSmolConfig, *, num_blocks: int, max_steps: int | None = None, target: str | None = None
    ) -> DecodeKVState:
        from sleek.mla import MLACache
        from sleek.paged_kv import PagedKVCache

        K = cfg.loop_depth if max_steps is None else int(max_steps)

        def _pool():
            if cfg.kv_mode == "looped_mla":
                return MLACache.allocate(
                    num_blocks=num_blocks,
                    block_size=cfg.kv_block_size,
                    d_latent=cfg.kv_lora_rank,
                    d_rope=cfg.qk_rope_head_dim,
                    target=target,
                )
            return PagedKVCache.allocate(
                num_blocks=num_blocks,
                block_size=cfg.kv_block_size,
                num_kv_heads=cfg.num_key_value_heads,
                head_dim=cfg.head_dim,
                target=target,
            )

        n_core = (K * cfg.num_core_layers) if cfg.kv_mode == "per_step" else cfg.num_core_layers
        lmap = {
            (li, s): (s * cfg.num_core_layers + li if cfg.kv_mode == "per_step" else li)
            for s in range(K)
            for li in range(cfg.num_core_layers)
        }
        return cls(
            config=cfg,
            prelude_pools=[_pool() for _ in range(cfg.num_prelude_layers)],
            core_pools=[_pool() for _ in range(n_core)],
            coda_pools=[_pool() for _ in range(cfg.num_coda_layers)],
            max_steps=K,
            kv_layer_map=lmap,
        )

    def core_pool(self, layer_idx: int, step_idx: int = 0) -> Any:
        if self.config.kv_mode == "per_step":
            return self.core_pools[self.kv_layer_map[(layer_idx, step_idx)]]
        return self.core_pools[layer_idx]

    @property
    def core_kv_bytes(self) -> int:
        return sum(int(p.nbytes) for p in self.core_pools)


class LoopedSmolDecodeBlock:
    """Single deterministic Blackwell decode block supporting 3:1 RoPE:NoPE GQA & Looped-MLA."""

    def __init__(
        self,
        cfg: LoopedSmolConfig,
        *,
        use_rope: bool,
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
        residual_scale: float = 0.5,
        target: str | None = None,
    ) -> None:
        self.cfg = cfg
        self.use_rope = bool(use_rope)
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
        self.residual_scale = float(residual_scale)
        self.target = target

    @classmethod
    def from_numpy(
        cls, cfg: LoopedSmolConfig, bw: DecodeBlockWeightsNP, *, residual_scale: float = 0.5, target: str | None = None
    ) -> LoopedSmolDecodeBlock:
        return cls(
            cfg,
            use_rope=bw.use_rope,
            w_norm1=to_cuda_bf16(bw.w_norm1),
            w_norm2=to_cuda_bf16(bw.w_norm2),
            w_o=to_cuda_bf16(bw.w_o),
            w_gate=to_cuda_bf16(bw.w_gate),
            w_up=to_cuda_bf16(bw.w_up),
            w_down=to_cuda_bf16(bw.w_down),
            w_q=None if bw.w_q is None else to_cuda_bf16(bw.w_q),
            w_k=None if bw.w_k is None else to_cuda_bf16(bw.w_k),
            w_v=None if bw.w_v is None else to_cuda_bf16(bw.w_v),
            w_q_nope=None if bw.w_q_nope is None else to_cuda_bf16(bw.w_q_nope),
            w_q_pe=None if bw.w_q_pe is None else to_cuda_bf16(bw.w_q_pe),
            w_kv_lat=None if bw.w_kv_lat is None else to_cuda_bf16(bw.w_kv_lat),
            w_k_pe=None if bw.w_k_pe is None else to_cuda_bf16(bw.w_k_pe),
            residual_scale=residual_scale,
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
        ws: DecodeWorkspace,
        split_k: int = 1,
        target: str | None = None,
        stream: Any = None,
    ) -> Any:
        from sleek.mla import mla_paged_decode
        from sleek.splitk import splitk_bf16_gemm

        cfg = self.cfg
        B = int(x.shape[0])
        eff_t = self.target if target is None else target
        rms_mix_bf16(x, self.w_norm1, eps=cfg.rms_norm_eps, out=ws.h_norm, target=eff_t, stream=stream)
        compute_paged_slots(
            page_table, kv_lens, block_size=cfg.kv_block_size, positions_out=ws.positions, slots_out=ws.slots,
            target=eff_t, stream=stream,
        )

        if cfg.kv_mode == "looped_mla":
            H, Dl, Dr = cfg.num_attention_heads, cfg.kv_lora_rank, cfg.qk_rope_head_dim
            scale = 1.0 / math.sqrt(float(Dl + Dr))
            splitk_bf16_gemm(ws.h_norm, self.w_q_nope, split_k=split_k, mode="deterministic", out=ws.q_nope, target=eff_t, stream=stream)
            splitk_bf16_gemm(ws.h_norm, self.w_q_pe, split_k=split_k, mode="deterministic", out=ws.q_pe, target=eff_t, stream=stream)
            splitk_bf16_gemm(ws.h_norm, self.w_kv_lat, split_k=split_k, mode="deterministic", out=ws.ckv, target=eff_t, stream=stream)
            splitk_bf16_gemm(ws.h_norm, self.w_k_pe, split_k=split_k, mode="deterministic", out=ws.kpe, target=eff_t, stream=stream)
            kv_pool.write_latent(ws.ckv, ws.kpe, ws.slots, stream=stream)
            mla_paged_decode(
                ws.q_nope.reshape((B, H, Dl)),
                ws.q_pe.reshape((B, H, Dr)),
                kv_pool.ckv_cache,
                kv_pool.kpe_cache,
                page_table=page_table,
                kv_lens=kv_lens,
                scale=scale,
                out=ws.mla_out,
                target=eff_t,
                stream=stream,
            )
            attn_flat = ws.mla_out.reshape((B, H * Dl))
        else:
            Hq, Hkv, Dh = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim
            scale = 1.0 / math.sqrt(float(Dh))
            splitk_bf16_gemm(ws.h_norm, self.w_q, split_k=split_k, mode="deterministic", out=ws.q, target=eff_t, stream=stream)
            splitk_bf16_gemm(ws.h_norm, self.w_k, split_k=split_k, mode="deterministic", out=ws.k, target=eff_t, stream=stream)
            splitk_bf16_gemm(ws.h_norm, self.w_v, split_k=split_k, mode="deterministic", out=ws.v, target=eff_t, stream=stream)
            q3 = ws.q.reshape((B, Hq, Dh))
            k3 = ws.k.reshape((B, Hkv, Dh))
            v3 = ws.v.reshape((B, Hkv, Dh))
            if self.use_rope:
                kv_pool.rope_and_write(q3, k3, v3, cos_sin, ws.positions, ws.slots, interleaved=False, stream=stream)
            else:
                kv_pool.write_tokens(k3, v3, ws.slots, stream=stream)
            kv_pool.decode_attention(q3, page_table, kv_lens, scale=scale, out=ws.attn_out, stream=stream)
            attn_flat = ws.attn_out.reshape((B, Hq * Dh))

        splitk_bf16_gemm(attn_flat, self.w_o, split_k=split_k, mode="deterministic", out=ws.attn_proj, target=eff_t, stream=stream)
        residual_add_bf16(x, ws.attn_proj, scale=self.residual_scale, out=ws.h_mid, target=eff_t, stream=stream)

        rms_mix_bf16(ws.h_mid, self.w_norm2, eps=cfg.rms_norm_eps, out=ws.h_norm, target=eff_t, stream=stream)
        splitk_bf16_gemm(ws.h_norm, self.w_gate, split_k=split_k, mode="deterministic", out=ws.gate, target=eff_t, stream=stream)
        splitk_bf16_gemm(ws.h_norm, self.w_up, split_k=split_k, mode="deterministic", out=ws.up, target=eff_t, stream=stream)
        swiglu_bf16(ws.gate, ws.up, out=ws.act, target=eff_t, stream=stream)
        splitk_bf16_gemm(ws.act, self.w_down, split_k=split_k, mode="deterministic", out=ws.down, target=eff_t, stream=stream)
        residual_add_bf16(ws.h_mid, ws.down, scale=self.residual_scale, out=out, target=eff_t, stream=stream)
        return out


class LoopedSmolDecodeModel:
    """Zero-PyTorch Blackwell Looped SmolLM3 decode model with contiguous core Arena & ``PingPongWhileRunner``."""

    def __init__(
        self,
        cfg: LoopedSmolConfig,
        *,
        prelude: list[LoopedSmolDecodeBlock],
        core: list[LoopedSmolDecodeBlock],
        coda: list[LoopedSmolDecodeBlock],
        w_adapt: Any = None,
        w_exit_gate: Any = None,
        b_exit_gate: float = -1.0,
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
        w_np: DecodeModelWeightsNP,
        *,
        max_seq_len: int = 2048,
        pack_core_arena: bool = True,
        residual_scale: float = 0.5,
        target: str | None = None,
    ) -> LoopedSmolDecodeModel:
        import sleek
        from sleek.arena import Arena

        cfg = w_np.config
        prelude = [LoopedSmolDecodeBlock.from_numpy(cfg, bw, residual_scale=residual_scale, target=target) for bw in w_np.prelude]
        coda = [LoopedSmolDecodeBlock.from_numpy(cfg, bw, residual_scale=residual_scale, target=target) for bw in w_np.coda]

        core_arena = None
        if pack_core_arena:
            layout = build_smol_core_arena_layout(cfg)
            core_arena = Arena(layout, {"bf16": sleek.bfloat16}, device="cuda")
            views: dict[str, Any] = {}
            for li, bw in enumerate(w_np.core):
                for fld in (
                    "w_norm1", "w_norm2", "w_o", "w_gate", "w_up", "w_down",
                    "w_q", "w_k", "w_v", "w_q_nope", "w_q_pe", "w_kv_lat", "w_k_pe",
                ):
                    arr = getattr(bw, fld)
                    if arr is not None:
                        nm = f"core_{li}_{fld}"
                        v = core_arena.view("bf16", nm)
                        v.copy_(to_cuda_bf16(arr))
                        views[nm] = v
            if w_np.w_adapt is not None:
                v = core_arena.view("bf16", "w_adapt")
                v.copy_(to_cuda_bf16(w_np.w_adapt))
                views["w_adapt"] = v
            core = [
                LoopedSmolDecodeBlock(
                    cfg,
                    use_rope=w_np.core[li].use_rope,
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
                    residual_scale=residual_scale,
                    target=target,
                )
                for li in range(cfg.num_core_layers)
            ]
            w_adapt = views.get("w_adapt")
        else:
            core = [LoopedSmolDecodeBlock.from_numpy(cfg, bw, residual_scale=residual_scale, target=target) for bw in w_np.core]
            w_adapt = None if w_np.w_adapt is None else to_cuda_bf16(w_np.w_adapt)

        w_exit_gate = (
            None
            if w_np.w_exit_gate is None
            else sleek.from_numpy(np.ascontiguousarray(w_np.w_exit_gate, dtype=np.float32)).to("cuda")
        )
        w_final_norm = None if w_np.w_final_norm is None else to_cuda_bf16(w_np.w_final_norm)
        cos_sin = (
            None
            if cfg.kv_mode == "looped_mla"
            else sleek.from_numpy(build_decode_rope_table_f32(max_seq_len, cfg.head_dim, theta=cfg.rope_theta)).to("cuda")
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
        if self.core_arena is None:
            return 0, 0
        st = self.core_arena.storage("bf16")
        return int(st.data_ptr()), int(st.numel()) * int(st.element_size())

    def forward_core_step(
        self,
        h_in: Any,
        h_pre: Any,
        h_out: Any,
        kv_state: DecodeKVState,
        page_table: Any,
        kv_lens: Any,
        *,
        ws: DecodeWorkspace,
        h_scratch: Any,
        step_idx: int = 0,
        split_k: int = 1,
        target: str | None = None,
        stream: Any = None,
    ) -> Any:
        eff_t = self.target if target is None else target
        if self.cfg.use_input_injection:
            cur_in = h_scratch
            rms_mix_bf16(
                h_in,
                self.w_adapt,
                h_pre=h_pre,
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
        kv_state: DecodeKVState,
        page_table: Any,
        kv_lens: Any,
        *,
        num_steps: int | None = None,
        ws: DecodeWorkspace | None = None,
        split_k: int = 1,
        target: str | None = None,
        stream: Any = None,
    ) -> Any:
        import sleek

        K = self.cfg.loop_depth if num_steps is None else int(num_steps)
        B, D = int(x.shape[0]), int(x.shape[1])
        eff_t = self.target if target is None else target
        w = DecodeWorkspace.allocate(self.cfg, B) if ws is None else ws
        buf_a = sleek.empty((B, D), dtype=sleek.bfloat16, device="cuda")
        buf_b = sleek.empty((B, D), dtype=sleek.bfloat16, device="cuda")
        h_scratch = sleek.empty((B, D), dtype=sleek.bfloat16, device="cuda")

        cur = x
        for pi, blk in enumerate(self.prelude):
            dst = buf_b if cur is buf_a else buf_a
            blk.forward_decode(
                cur, kv_state.prelude_pools[pi], page_table, kv_lens,
                cos_sin=self.cos_sin, out=dst, ws=w, split_k=split_k, target=eff_t, stream=stream,
            )
            cur = dst
        h_pre = sleek.empty((B, D), dtype=sleek.bfloat16, device="cuda")
        h_pre.copy_(cur)

        buf_a.copy_(h_pre)
        src_buf, dst_buf = buf_a, buf_b
        for step in range(K):
            self.forward_core_step(
                src_buf, h_pre, dst_buf, kv_state, page_table, kv_lens,
                ws=w, h_scratch=h_scratch, step_idx=step, split_k=split_k, target=eff_t, stream=stream,
            )
            src_buf, dst_buf = dst_buf, src_buf

        cur = src_buf
        for ci, blk in enumerate(self.coda):
            dst = dst_buf if cur is src_buf else src_buf
            blk.forward_decode(
                cur, kv_state.coda_pools[ci], page_table, kv_lens,
                cos_sin=self.cos_sin, out=dst, ws=w, split_k=split_k, target=eff_t, stream=stream,
            )
            cur = dst

        out = sleek.empty((B, D), dtype=sleek.bfloat16, device="cuda")
        if self.w_final_norm is not None:
            rms_mix_bf16(cur, self.w_final_norm, eps=self.cfg.rms_norm_eps, out=out, target=eff_t, stream=stream)
        else:
            out.copy_(cur)
        return out

    def capture_pingpong_while_runner(
        self,
        *,
        h0: Any,
        h1: Any,
        h_pre: Any,
        kv_state: DecodeKVState,
        page_table: Any,
        kv_lens: Any,
        ws: DecodeWorkspace,
        h_scratch: Any,
        halt_mode: str = "convergence",
        tol_sq: float = 0.0,
        exit_threshold: float | None = None,
        unroll_k: int = 2,
        split_k: int = 1,
        target: str | None = None,
        stream: Any = None,
    ) -> tuple[Any, dict[str, Any]]:
        """Capture the 4-layer Smol core into native Track 1 ``sleek.graph.PingPongWhileRunner(..., unroll_k=2)``."""
        import sleek
        from sleek import cuda
        from sleek.graph import PingPongWhileRunner

        if self.cfg.kv_mode == "per_step":
            raise ValueError("PingPongWhileRunner requires shared KV ('shared_terminal' or 'looped_mla').")
        if halt_mode not in ("fixed", "convergence", "ouro_gate"):
            raise ValueError(f"halt_mode must be 'fixed', 'convergence', or 'ouro_gate', got {halt_mode!r}")

        B = int(h0.shape[0])
        st = cuda.Stream() if stream is None else stream
        continue_flag = sleek.full((1,), 1, dtype=sleek.int32, device="cuda")
        step_idx = sleek.zeros((1,), dtype=sleek.int32, device="cuda")
        metric_out = sleek.zeros((1,), dtype=sleek.float32, device="cuda")
        cum_prob = sleek.zeros((B,), dtype=sleek.float32, device="cuda")
        active_mask = sleek.full((B,), 1, dtype=sleek.int32, device="cuda")
        thr = self.cfg.ouro_exit_threshold if exit_threshold is None else float(exit_threshold)

        def _emit(src_buf: Any, dst_buf: Any) -> None:
            self.forward_core_step(
                src_buf, h_pre, dst_buf, kv_state, page_table, kv_lens,
                ws=ws, h_scratch=h_scratch, step_idx=0, split_k=split_k, target=target, stream=st,
            )
            if halt_mode == "convergence":
                convergence_halt_bf16(
                    dst_buf, src_buf, continue_flag, tol_sq=tol_sq, metric_out=metric_out, target=target, stream=st
                )
            elif halt_mode == "ouro_gate":
                ouro_exit_gate_bf16(
                    dst_buf, self.w_exit_gate, cum_prob, active_mask, continue_flag,
                    b_gate=self.b_exit_gate, threshold=thr, target=target, stream=st,
                )

        with cuda.stream(st):
            _emit(h0, h1)
            _emit(h1, h0)
            st.synchronize()

        even_g = cuda.CUDAGraph()
        with cuda.graph(even_g, stream=st):
            _emit(h0, h1)

        odd_g = cuda.CUDAGraph()
        with cuda.graph(odd_g, stream=st):
            _emit(h1, h0)

        runner = PingPongWhileRunner(
            even_g,
            odd_g,
            continue_flag=continue_flag,
            unroll_k=int(unroll_k),
            step_idx=step_idx,
            init_flag=True,
            stream=st,
        )
        aux = {
            "continue_flag": continue_flag,
            "step_idx": step_idx,
            "metric_out": metric_out,
            "cum_prob": cum_prob,
            "active_mask": active_mask,
            "even_graph": even_g,
            "odd_graph": odd_g,
            "stream": st,
        }
        return runner, aux


# ---------------------------------------------------------------------------
# 64-Step Cross-Blackwell Lyapunov Parity Driver (CPU Oracle & Live GPU)
# ---------------------------------------------------------------------------


def _make_row_seeded_prefix_kv(
    cfg: LoopedSmolConfig,
    batch_size: int,
    kv_len_init: int,
    *,
    max_blocks_per_row: int = 4,
    seed: int = 101,
) -> tuple[dict[str, list[tuple[np.ndarray, np.ndarray]]], np.ndarray, np.ndarray]:
    bs = cfg.kv_block_size
    num_blocks = batch_size * max_blocks_per_row + 4
    pt = np.zeros((batch_size, max_blocks_per_row), dtype=np.int32)
    for b in range(batch_size):
        for lb in range(max_blocks_per_row):
            pt[b, lb] = b * max_blocks_per_row + lb
    kv_lens = np.full((batch_size,), int(kv_len_init), dtype=np.int32)

    def _alloc(layer_seed: int) -> tuple[np.ndarray, np.ndarray]:
        if cfg.kv_mode == "looped_mla":
            a = np.zeros((num_blocks, bs, cfg.kv_lora_rank), dtype=np.float32)
            b_arr = np.zeros((num_blocks, bs, cfg.qk_rope_head_dim), dtype=np.float32)
        else:
            a = np.zeros((num_blocks, bs, cfg.num_key_value_heads, cfg.head_dim), dtype=np.float32)
            b_arr = np.zeros((num_blocks, bs, cfg.num_key_value_heads, cfg.head_dim), dtype=np.float32)
        for row in range(batch_size):
            rng = np.random.default_rng((seed, layer_seed, row))
            for t in range(max(0, kv_len_init - 1)):
                pblk = int(pt[row, t // bs])
                off = t % bs
                a[pblk, off] = rng.normal(0.0, 0.2, size=a.shape[2:]).astype(np.float32)
                b_arr[pblk, off] = rng.normal(0.0, 0.2, size=b_arr.shape[2:]).astype(np.float32)
        return a, b_arr

    return {
        "prelude": [_alloc(1000 + i) for i in range(cfg.num_prelude_layers)],
        "core": [_alloc(2000 + i) for i in range(cfg.num_core_layers)],
        "coda": [_alloc(3000 + i) for i in range(cfg.num_coda_layers)],
    }, pt, kv_lens


def _row_seeded_x(batch_size: int, hidden_size: int, *, seed: int = 55) -> np.ndarray:
    x = np.empty((batch_size, hidden_size), dtype=np.float32)
    for b in range(batch_size):
        x[b] = np.random.default_rng((seed, b)).normal(0.0, 0.6, size=(hidden_size,)).astype(np.float32)
    return x


def run_lyapunov_parity_cpu(
    *,
    steps: int = 64,
    kv_modes: tuple[str, ...] = ("shared_terminal", "looped_mla"),
    perturb_eps: float = 1e-4,
    seed: int = 2026,
) -> dict[str, Any]:
    """Pure-CPU ``$0.00`` 64-step Lyapunov batch-invariance & perturbation amplification oracle."""
    mode_results: dict[str, Any] = {}
    digests: dict[str, str] = {}
    for kv_mode in kv_modes:
        cfg = LoopedSmolConfig(
            name=f"lyapunov_cpu_{kv_mode}",
            hidden_size=64,
            num_attention_heads=4,
            num_key_value_heads=1,
            intermediate_size=128,
            vocab_size=64,
            num_prelude_layers=0,
            num_core_layers=4,
            num_coda_layers=0,
            loop_depth=steps,
            seq_len=64,
            max_position_embeddings=64,
            no_rope_layer_interval=4,
            kv_mode=kv_mode,
            kv_lora_rank=128,
            qk_rope_head_dim=32,
            kv_block_size=16,
            use_input_injection=True,
        )
        w_np = make_decode_weights_np(cfg, seed=seed, scale_mult=0.45)
        cos_sin = build_decode_rope_table_f32(64, cfg.head_dim, theta=cfg.rope_theta)

        c1, pt1, l1 = _make_row_seeded_prefix_kv(cfg, 1, 10, seed=seed + 3)
        c16, pt16, l16 = _make_row_seeded_prefix_kv(cfg, 16, 10, seed=seed + 3)
        x1 = _row_seeded_x(1, cfg.hidden_size, seed=seed + 9)
        x16 = _row_seeded_x(16, cfg.hidden_size, seed=seed + 9)

        ref1 = decode_model_forward_ref_f64(
            x1, w_np, kv_caches=c1, page_table=pt1, kv_lens=l1, cos_sin=cos_sin, max_steps=steps, bf16_round=True
        )
        ref16 = decode_model_forward_ref_f64(
            x16, w_np, kv_caches=c16, page_table=pt16, kv_lens=l16, cos_sin=cos_sin, max_steps=steps, bf16_round=True
        )
        sha1 = bf16_sha256_np(ref1["out"][0:1])
        sha16 = bf16_sha256_np(ref16["out"][0:1])

        x_pert = x1.astype(np.float64).copy()
        x_pert[0, 0] += float(perturb_eps)
        base_f64 = decode_model_forward_ref_f64(
            x1.astype(np.float64), w_np, kv_caches=c1, page_table=pt1, kv_lens=l1, cos_sin=cos_sin, max_steps=steps
        )
        pert_f64 = decode_model_forward_ref_f64(
            x_pert, w_np, kv_caches=c1, page_table=pt1, kv_lens=l1, cos_sin=cos_sin, max_steps=steps
        )
        drifts = [float(np.linalg.norm(pert_f64["trajectory"][s] - base_f64["trajectory"][s])) for s in range(steps)]
        d0 = max(drifts[0], 1e-18)

        mode_results[kv_mode] = {
            "steps": steps,
            "core_rope_schedule": list(cfg.core_rope_schedule()),
            "batch_invariant_0bit": sha1 == sha16,
            "row0_b1_sha256": sha1,
            "row0_b16_sha256": sha16,
            "perturb_eps": float(perturb_eps),
            "step1_l2_drift": round(d0, 8),
            "step_last_l2_drift": round(drifts[-1], 8),
            "amplification_ratio": round(drifts[-1] / d0, 4),
            "checkpoint_drifts": {str(k): round(drifts[k - 1], 8) for k in CHECKPOINT_STEPS if k <= steps},
        }
        digests[f"{kv_mode}_k{steps}_row0"] = sha1

    digests["combined_sha256"] = hashlib.sha256(json.dumps(digests, sort_keys=True).encode("utf-8")).hexdigest()
    return {"mode": "cpu_oracle", "steps": steps, "modes": mode_results, "digests": digests}


def run_lyapunov_parity_gpu(
    *,
    steps: int = 64,
    kv_modes: tuple[str, ...] = ("shared_terminal", "looped_mla"),
    target: str | None = None,
    seed: int = 2026,
) -> dict[str, Any]:
    """Live Blackwell 64-step ``B=1 == B=16`` & eager-vs-``PingPongWhileRunner`` 0-bit SHA-256 verifier."""
    import sleek
    from sleek import cuda

    props = cuda.get_device_properties()
    drv = cuda.driver_version()
    mode_results: dict[str, Any] = {}
    digests: dict[str, str] = {}

    for kv_mode in kv_modes:
        cfg = get_preset("looped_smol_gpu_smoke").with_overrides(
            num_prelude_layers=0,
            num_core_layers=4,
            num_coda_layers=0,
            loop_depth=steps,
            kv_mode=kv_mode,
        )
        w_np = make_decode_weights_np(cfg, seed=seed, scale_mult=0.25)
        model = LoopedSmolDecodeModel.from_numpy(w_np, max_seq_len=128, pack_core_arena=True, target=target)

        per_b_sha: dict[int, str] = {}
        while_match = False
        while_iters = 0
        for B in (1, 16):
            c_np, pt_np, l_np = _make_row_seeded_prefix_kv(cfg, B, 20, seed=seed + 3)
            num_blks = c_np["core"][0][0].shape[0]
            kv_state = DecodeKVState.allocate(cfg, num_blocks=num_blks, max_steps=steps, target=target)
            for idx, pool in enumerate(kv_state.core_pools):
                a_np, b_np = c_np["core"][idx]
                if kv_mode == "looped_mla":
                    pool.ckv_cache.copy_(to_cuda_bf16(a_np))
                    pool.kpe_cache.copy_(to_cuda_bf16(b_np))
                else:
                    pool.k_cache.copy_(to_cuda_bf16(a_np))
                    pool.v_cache.copy_(to_cuda_bf16(b_np))

            pt_g = sleek.from_numpy(pt_np).to("cuda")
            l_g = sleek.from_numpy(l_np).to("cuda")
            x_g = to_cuda_bf16(_row_seeded_x(B, cfg.hidden_size, seed=seed + 9))
            with pin_core_arena_l2(model, enabled=True):
                out_eager = model.forward_decode_eager(x_g, kv_state, pt_g, l_g, num_steps=steps, split_k=1, target=target)
            cuda.synchronize()
            row0_u16 = np.ascontiguousarray(out_eager.view(sleek.uint16).cpu().numpy()[0:1], dtype="<u2")
            per_b_sha[B] = hashlib.sha256(row0_u16.tobytes()).hexdigest()

            if B == 16:
                # Re-seed identical KV pools and verify PingPongWhileRunner(unroll_k=2) matches eager 0-bit!
                for idx, pool in enumerate(kv_state.core_pools):
                    a_np, b_np = c_np["core"][idx]
                    if kv_mode == "looped_mla":
                        pool.ckv_cache.copy_(to_cuda_bf16(a_np))
                        pool.kpe_cache.copy_(to_cuda_bf16(b_np))
                    else:
                        pool.k_cache.copy_(to_cuda_bf16(a_np))
                        pool.v_cache.copy_(to_cuda_bf16(b_np))
                ws = DecodeWorkspace.allocate(cfg, B)
                h0 = sleek.empty((B, cfg.hidden_size), dtype=sleek.bfloat16, device="cuda")
                h1 = sleek.empty((B, cfg.hidden_size), dtype=sleek.bfloat16, device="cuda")
                h_pre = sleek.empty((B, cfg.hidden_size), dtype=sleek.bfloat16, device="cuda")
                h_scratch = sleek.empty((B, cfg.hidden_size), dtype=sleek.bfloat16, device="cuda")
                h0.copy_(x_g)
                h_pre.copy_(x_g)
                runner, aux = model.capture_pingpong_while_runner(
                    h0=h0, h1=h1, h_pre=h_pre, kv_state=kv_state, page_table=pt_g, kv_lens=l_g,
                    ws=ws, h_scratch=h_scratch, halt_mode="fixed", unroll_k=2, split_k=1, target=target,
                )
                # Re-restore KV & h0 after capture warmup
                for idx, pool in enumerate(kv_state.core_pools):
                    a_np, b_np = c_np["core"][idx]
                    if kv_mode == "looped_mla":
                        pool.ckv_cache.copy_(to_cuda_bf16(a_np))
                        pool.kpe_cache.copy_(to_cuda_bf16(b_np))
                    else:
                        pool.k_cache.copy_(to_cuda_bf16(a_np))
                        pool.v_cache.copy_(to_cuda_bf16(b_np))
                h0.copy_(x_g)
                aux["continue_flag"].fill_(1)
                with pin_core_arena_l2(model, enabled=True, stream=aux["stream"]):
                    while_iters = runner.run(steps, stream=aux["stream"])
                final_buf = h0 if (while_iters % 2 == 0) else h1
                out_while = sleek.empty((B, cfg.hidden_size), dtype=sleek.bfloat16, device="cuda")
                rms_mix_bf16(final_buf, model.w_final_norm, eps=cfg.rms_norm_eps, out=out_while, target=target)
                cuda.synchronize()
                w_u16 = np.ascontiguousarray(out_while.view(sleek.uint16).cpu().numpy(), dtype="<u2")
                e_u16 = np.ascontiguousarray(out_eager.view(sleek.uint16).cpu().numpy(), dtype="<u2")
                while_match = bool(np.array_equal(w_u16, e_u16))
                assert while_match, f"PingPongWhileRunner(unroll_k=2) vs eager bit mismatch in {kv_mode}"

        assert per_b_sha[1] == per_b_sha[16], f"64-step B=1 vs B=16 mismatch in {kv_mode}: {per_b_sha}"
        mode_results[kv_mode] = {
            "steps": steps,
            "row0_b1_sha256": per_b_sha[1],
            "row0_b16_sha256": per_b_sha[16],
            "batch_invariant_0bit": True,
            "pingpong_while_iters": while_iters,
            "pingpong_while_0bit_match": while_match,
            "core_arena_bytes": model.core_arena_span()[1],
        }
        digests[f"{kv_mode}_k{steps}_row0"] = per_b_sha[1]

    digests["combined_sha256"] = hashlib.sha256(json.dumps(digests, sort_keys=True).encode("utf-8")).hexdigest()
    return {
        "mode": "cuda_gpu",
        "gpu": props.name,
        "sm": f"sm_{props.major}{props.minor}",
        "driver": f"{drv[0]}.{drv[1]}",
        "steps": steps,
        "modes": mode_results,
        "digests": digests,
    }


def compare_cross_card_digests(reports: dict[str, dict[str, Any]]) -> dict[str, Any]:
    cards = sorted(reports.keys())
    if len(cards) < 2:
        raise ValueError("compare_cross_card_digests requires at least 2 card reports")
    ref = reports[cards[0]]["digests"]
    mismatches = {}
    for c in cards[1:]:
        cand = reports[c]["digests"]
        if cand != ref:
            mismatches[c] = {k: f"{ref.get(k)} != {cand.get(k)}" for k in sorted(set(ref) | set(cand)) if ref.get(k) != cand.get(k)}
    return {"cards": cards, "all_match": len(mismatches) == 0, "combined_sha256": ref.get("combined_sha256", ""), "mismatches": mismatches}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Looped SmolLM3 PingPongWhileRunner & 64-step Lyapunov Parity Driver")
    ap.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    ap.add_argument("--steps", type=int, default=64)
    ap.add_argument("--json-out", type=Path, default=None)
    args = ap.parse_args(argv)

    cfg_3b = get_preset("looped_smol_3b_equiv")
    out = {
        "ptx_compile_4target": compile_all_decode_ptx_helpers(),
        "kv_collapse_3b_r7": kv_collapse_analytics(cfg_3b, batch_size=16, seq_len=4096, num_steps=7),
        "kv_collapse_3b_r32": kv_collapse_analytics(cfg_3b, batch_size=16, seq_len=4096, num_steps=32),
        "l2_residency_proxy_135m": plan_smol_core_l2_residency(get_preset("looped_smol_proxy_135m")),
        "l2_residency_3b_equiv": plan_smol_core_l2_residency(cfg_3b),
        "lyapunov_64step": (
            run_lyapunov_parity_cpu(steps=args.steps)
            if args.device == "cpu"
            else run_lyapunov_parity_gpu(steps=args.steps)
        ),
    }
    text = json.dumps(out, indent=2) + "\n"
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(text, encoding="utf-8")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
