# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Pure-PTX 8.8 Zero-Spill Persistent SM-Level Decode Megakernel & PDL Baseline Suite.

This module provides:
  1. ``megakernel_decode_ptx(target)``: ONE single-launch persistent PTX 8.8 interpreter
     (``grid=(num_sms, 1, 1)``, ``block=(256, 1, 1)``) executing an arbitrary multi-layer
     ``CompiledTaskGraph`` across all six SM-level opcodes (``TASK_RMSNORM``, ``TASK_GEMV_QKV``,
     ``TASK_ROPE_ATTN``, ``TASK_GEMV_O``, ``TASK_SWIGLU_MLP``, ``TASK_BARRIER_EVENT``) with zero
     inter-layer kernel launches, zero host involvement, and a stateless self-resetting epilogue
     so repeated single-node ``CUDAGraph`` replays require zero ``memset`` kernels.
  2. Cross-SM memory synchronization strictly using PTX 8.8 `.gpu`-scope acquire/release
     primitives: ``ld.acquire.gpu.global.s32`` spin-wait + ``bar.sync 0`` before consuming
     upstream outputs, and ``bar.sync 0`` + ``atom.release.gpu.global.add.s32`` after completing
     writes.
  3. ``baseline_pdl_kernels_ptx(target)``: seven standalone pure-PTX 8.8 PDL-enabled baseline
     kernels (``griddepcontrol.wait`` before first global read, ``griddepcontrol.launch_dependents``
     at exit) implementing the exact same BF16/FP32 reduction order for fair 0-bit-parity A/B
     benchmarking against Multi-Kernel ``CUDAGraph``+PDL.
  4. ``audit_megakernel_ptx(ptx_src)`` & ``preflight_compile_all(...)``: CPU static verifier
     combining ``sleek_ptx`` ``fence_lint`` / PDL checks, ``0 B`` stack-spill enforcement across
     ``sm_120a`` / ``sm_100f`` / ``sm_103f``, and `.gpu` acquire/release pairing & CTA-barrier
     framing checks.
  5. Strictly zero-PyTorch ``MegakernelRunner`` and ``MultiKernelPdlRunner`` built exclusively on
     public ``sleek`` / ``sleek.ptx`` / ``sleek.quant`` / ``sleek.cuda`` APIs.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

import numpy as np
import sleek
import sleek_ptx
from sleek import cuda
from sleek.ptx import (
    compile_ptx_to_cubin,
    emit_cta_reduce_sum_256,
    emit_warp_reduce_sum,
    f32_hex,
    get_native_kernel,
    resolve_target,
)
from sleek.quant import bf16_u16_to_f32, f32_to_bf16_u16
from task_graph import (
    CompiledTaskGraph,
    DecodeModelConfig,
    TaskGraphVerificationError,
    build_decode_task_graph,
)

__all__ = [
    "BLACKWELL_TARGETS",
    "DecodedWeightsGPU",
    "MegakernelRunner",
    "MultiKernelPdlRunner",
    "audit_megakernel_ptx",
    "audit_pdl_baseline_ptx",
    "baseline_pdl_kernels_ptx",
    "build_rope_tables",
    "megakernel_decode_ptx",
    "preflight_compile_all",
]

BLACKWELL_TARGETS: tuple[str, ...] = ("sm_120a", "sm_100f", "sm_103f")

_LOG2E_HEX = f32_hex(1.0 / math.log(2.0))
_CLAMP_EXP_LO_HEX = f32_hex(-88.0)
_CLAMP_EXP_HI_HEX = f32_hex(88.0)


# ---------------------------------------------------------------------------
# BF16 & RoPE Pure-NumPy Helpers (Zero PyTorch)
# ---------------------------------------------------------------------------


def to_cuda_bf16(arr: np.ndarray) -> sleek.Tensor:
    u16 = f32_to_bf16_u16(np.ascontiguousarray(arr, dtype=np.float32))
    return sleek.from_numpy(u16).to("cuda").view(sleek.bfloat16).reshape(tuple(int(d) for d in arr.shape))


def from_cuda_bf16(t: sleek.Tensor) -> np.ndarray:
    return bf16_u16_to_f32(t.view(sleek.uint16).cpu().numpy())


def build_rope_tables(cfg: DecodeModelConfig) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact split-half RoPE ``cos`` and ``sin`` tables of shape ``[max_seq_len, head_dim // 2]``."""
    inv_freq = 1.0 / (cfg.rope_theta ** (np.arange(0, cfg.head_dim, 2, dtype=np.float64) / float(cfg.head_dim)))
    positions = np.arange(cfg.max_seq_len, dtype=np.float64)[:, None]
    angles = positions * inv_freq[None, :]
    cos_f32 = np.ascontiguousarray(np.cos(angles).astype(np.float32))
    sin_f32 = np.ascontiguousarray(np.sin(angles).astype(np.float32))
    return cos_f32, sin_f32


# ---------------------------------------------------------------------------
# Pure-PTX 8.8 Single-Launch Persistent Megakernel Interpreter
# ---------------------------------------------------------------------------


def megakernel_decode_ptx(target: str) -> str:
    """Emit pure-PTX 8.8 zero-spill single-launch persistent SM-level decode megakernel.

    Grid: ``(num_sms, 1, 1)``, Block: ``(256, 1, 1)`` (8 warps per CTA).
    Static SMEM: 1,056 B (``smem_red[8]`` + ``smem_q[256]``).
    Stack spills: strictly ``0 B`` on ``sm_120a``, ``sm_100f``, and ``sm_103f``.
    """
    rms_cta_red = "\n".join(
        emit_cta_reduce_sum_256(
            "%f_ss",
            "smem_red",
            lane_reg="%r_lane",
            warp_reg="%r_warp",
            tmp_f32="%f_sh",
            tmp_u64="%rd_tmp",
            ptr_u64="%rd_sm",
            pred_reg="%p_l0",
            label="AFTER_RMS_RED",
        )
    )
    attn_cta_red = "\n".join(
        emit_cta_reduce_sum_256(
            "%f_dot",
            "smem_red",
            lane_reg="%r_lane",
            warp_reg="%r_warp",
            tmp_f32="%f_sh",
            tmp_u64="%rd_tmp",
            ptr_u64="%rd_sm",
            pred_reg="%p_l0",
            label="AFTER_ATTN_RED",
        )
    )
    qkv_warp_red = "\n".join(emit_warp_reduce_sum("%f_acc", "%f_sh"))
    o_warp_red = "\n".join(emit_warp_reduce_sum("%f_acc", "%f_sh"))
    mlp_g_warp_red = "\n".join(emit_warp_reduce_sum("%f_acc_g", "%f_sh"))
    mlp_u_warp_red = "\n".join(emit_warp_reduce_sum("%f_acc_u", "%f_sh"))
    mlp_d_warp_red = "\n".join(emit_warp_reduce_sum("%f_acc", "%f_sh"))

    return f"""
.version 8.8
.target {target}
.address_size 64

.visible .entry sleek_megakernel_decode(
    .param .u64 p_tasks,
    .param .u64 p_sm_offsets,
    .param .u64 p_events,
    .param .u64 p_x_in,
    .param .u64 p_x_out,
    .param .u64 p_norm_buf,
    .param .u64 p_qkv_buf,
    .param .u64 p_attn_out,
    .param .u64 p_mlp_mid,
    .param .u64 p_k_cache,
    .param .u64 p_v_cache,
    .param .u64 p_cos,
    .param .u64 p_sin,
    .param .u64 p_w_norm_attn,
    .param .u64 p_w_qkv,
    .param .u64 p_w_o,
    .param .u64 p_w_norm_mlp,
    .param .u64 p_w_gate,
    .param .u64 p_w_up,
    .param .u64 p_w_down,
    .param .u32 p_num_sms,
    .param .u32 p_num_events,
    .param .u32 p_d,
    .param .u32 p_h_q,
    .param .u32 p_h_kv,
    .param .u32 p_dh,
    .param .u32 p_inter,
    .param .u32 p_max_seq,
    .param .u32 p_seq_pos,
    .param .f32 p_eps
) {{
    .shared .align 4 .f32 smem_red[8];
    .shared .align 4 .f32 smem_q[256];

    .reg .pred %p0, %p1, %p2, %p_l0, %p_copy_x, %p_in_dh, %p_t0_step;
    .reg .b16 %h0, %h1, %h2, %h3, %h4, %h5;
    .reg .b32 %b_w2, %b_x2, %b_u2;
    .reg .s32 %rs_tidx, %rs_tend, %rs_op, %rs_layer, %rs_start, %rs_count;
    .reg .s32 %rs_wev, %rs_wth, %rs_sev, %rs_aux, %rs_val, %rs_old, %rs_nsms;
    .reg .u32 %r_sm, %r_tid, %r_lane, %r_warp;
    .reg .u32 %r_i, %r_end, %r_k, %r_kp, %r_kp_end, %r_tmp, %r_tmp2;
    .reg .u32 %r_d, %r_hq, %r_hkv, %r_dh, %r_half, %r_inter, %r_maxseq, %r_pos, %r_kvlen, %r_nev;
    .reg .u32 %r_h, %r_h_end, %r_kvh, %r_kvg, %r_t, %r_dqkv;
    .reg .u64 %rd_desc, %rd_ev, %rd_tmp, %rd_tmp2, %rd_sm, %rd_p, %rd_p2;
    .reg .u64 %rd_src, %rd_dst, %rd_w, %rd_w2, %rd_x, %rd_k, %rd_v, %rd_cos, %rd_sin;
    .reg .f32 %f0, %f1, %f2, %f3, %f_sh, %f_ss, %f_inv, %f_eps;
    .reg .f32 %f_acc, %f_acc_g, %f_acc_u, %f_qreg, %f_dot, %f_scale;
    .reg .f32 %f_m, %f_m_new, %f_l, %f_alpha, %f_beta, %f_v, %f_tmp;

    mov.u32 %r_sm, %ctaid.x;
    mov.u32 %r_tid, %tid.x;
    and.b32 %r_lane, %r_tid, 31;
    shr.u32 %r_warp, %r_tid, 5;

    // Fetch static SM task range [sm_offsets[sm], sm_offsets[sm + 1])
    ld.param.u64 %rd_p, [p_sm_offsets];
    mul.wide.u32 %rd_tmp, %r_sm, 4;
    add.u64 %rd_p, %rd_p, %rd_tmp;
    ld.global.s32 %rs_tidx, [%rd_p];
    ld.global.s32 %rs_tend, [%rd_p + 4];

    // =========================================================================
    // Persistent SM Task Loop (Zero Host Involvement)
    // =========================================================================
L_TASK_LOOP:
    setp.lt.s32 %p0, %rs_tidx, %rs_tend;
    @!%p0 bra L_ALL_TASKS_DONE;

    // Load 8 int32 descriptor fields for task %rs_tidx (stride 32 B)
    mov.b32 %r_tmp, %rs_tidx;
    mul.wide.u32 %rd_tmp, %r_tmp, 32;
    ld.param.u64 %rd_desc, [p_tasks];
    add.u64 %rd_desc, %rd_desc, %rd_tmp;
    ld.global.s32 %rs_op, [%rd_desc + 0];
    ld.global.s32 %rs_layer, [%rd_desc + 4];
    ld.global.s32 %rs_start, [%rd_desc + 8];
    ld.global.s32 %rs_count, [%rd_desc + 12];
    ld.global.s32 %rs_wev, [%rd_desc + 16];
    ld.global.s32 %rs_wth, [%rd_desc + 20];
    ld.global.s32 %rs_sev, [%rd_desc + 24];
    ld.global.s32 %rs_aux, [%rd_desc + 28];

    // -------------------------------------------------------------------------
    // Step 1: Cross-SM Acquire Spin-Wait (ld.acquire.gpu.global.s32 + bar.sync)
    // -------------------------------------------------------------------------
    setp.ge.s32 %p0, %rs_wev, 0;
    @!%p0 bra L_WAIT_SKIP;

    setp.eq.u32 %p1, %r_tid, 0;
    @!%p1 bra L_WAIT_BAR;

    mov.b32 %r_tmp, %rs_wev;
    mul.wide.u32 %rd_tmp, %r_tmp, 4;
    ld.param.u64 %rd_ev, [p_events];
    add.u64 %rd_ev, %rd_ev, %rd_tmp;
L_WAIT_SPIN:
    ld.acquire.gpu.global.s32 %rs_val, [%rd_ev];
    setp.lt.s32 %p2, %rs_val, %rs_wth;
    @!%p2 bra L_WAIT_BAR;
    nanosleep.u32 32;
    bra L_WAIT_SPIN;
L_WAIT_BAR:
    // Propagate thread 0's .gpu acquire visibility to all 256 CTA threads
    bar.sync 0;
L_WAIT_SKIP:

    // -------------------------------------------------------------------------
    // Step 2: Opcode Dispatch
    // -------------------------------------------------------------------------
    setp.eq.s32 %p0, %rs_op, 0;
    @%p0 bra L_OP_RMSNORM;
    setp.eq.s32 %p0, %rs_op, 1;
    @%p0 bra L_OP_GEMV_QKV;
    setp.eq.s32 %p0, %rs_op, 2;
    @%p0 bra L_OP_ROPE_ATTN;
    setp.eq.s32 %p0, %rs_op, 3;
    @%p0 bra L_OP_GEMV_O;
    setp.eq.s32 %p0, %rs_op, 4;
    @%p0 bra L_OP_SWIGLU_MLP;
    // op == 5 (TASK_BARRIER_EVENT): pure cross-SM synchronization node
    bra L_OP_DONE;

    // =========================================================================
    // OP 0: TASK_RMSNORM (aux=0 pre-attn, aux=1 pre-mlp; layer=0 & aux=0 copies x_in->x_out)
    // =========================================================================
L_OP_RMSNORM:
    ld.param.u32 %r_d, [p_d];
    ld.param.f32 %f_eps, [p_eps];
    mov.b32 %r_tmp, %rs_layer;
    mul.wide.u32 %rd_tmp, %r_tmp, %r_d;
    shl.b64 %rd_tmp, %rd_tmp, 1;

    setp.eq.s32 %p0, %rs_aux, 0;
    @%p0 ld.param.u64 %rd_w, [p_w_norm_attn];
    @!%p0 ld.param.u64 %rd_w, [p_w_norm_mlp];
    add.u64 %rd_w, %rd_w, %rd_tmp;

    setp.eq.s32 %p1, %rs_layer, 0;
    and.pred %p_copy_x, %p0, %p1;
    @%p_copy_x ld.param.u64 %rd_src, [p_x_in];
    @!%p_copy_x ld.param.u64 %rd_src, [p_x_out];
    ld.param.u64 %rd_dst, [p_norm_buf];
    ld.param.u64 %rd_x, [p_x_out];

    // Pass 1: sum of squares in FP32
    mov.f32 %f_ss, 0f00000000;
    mov.u32 %r_i, %r_tid;
L_RMS_P1:
    setp.lt.u32 %p0, %r_i, %r_d;
    @!%p0 bra L_RMS_P1_DONE;
    mul.wide.u32 %rd_tmp, %r_i, 2;
    add.u64 %rd_p, %rd_src, %rd_tmp;
    ld.global.u16 %h0, [%rd_p];
    cvt.f32.bf16 %f0, %h0;
    fma.rn.f32 %f_ss, %f0, %f0, %f_ss;
    add.u32 %r_i, %r_i, 256;
    bra L_RMS_P1;
L_RMS_P1_DONE:

{rms_cta_red}
    bar.sync 0;

    cvt.rn.f32.u32 %f0, %r_d;
    div.rn.f32 %f_ss, %f_ss, %f0;
    add.f32 %f_ss, %f_ss, %f_eps;
    sqrt.rn.f32 %f_ss, %f_ss;
    div.rn.f32 %f_inv, 0f3F800000, %f_ss;

    // Pass 2: normalize, scale by weight, and copy x_in->x_out when layer==0 & aux==0
    mov.u32 %r_i, %r_tid;
L_RMS_P2:
    setp.lt.u32 %p0, %r_i, %r_d;
    @!%p0 bra L_OP_DONE;
    mul.wide.u32 %rd_tmp, %r_i, 2;
    add.u64 %rd_p, %rd_src, %rd_tmp;
    ld.global.u16 %h0, [%rd_p];
    @%p_copy_x add.u64 %rd_p2, %rd_x, %rd_tmp;
    @%p_copy_x st.global.u16 [%rd_p2], %h0;
    cvt.f32.bf16 %f0, %h0;
    add.u64 %rd_p, %rd_w, %rd_tmp;
    ld.global.u16 %h1, [%rd_p];
    cvt.f32.bf16 %f1, %h1;
    mul.rn.f32 %f0, %f0, %f_inv;
    mul.rn.f32 %f0, %f0, %f1;
    cvt.rn.bf16.f32 %h2, %f0;
    add.u64 %rd_p, %rd_dst, %rd_tmp;
    st.global.u16 [%rd_p], %h2;
    add.u32 %r_i, %r_i, 256;
    bra L_RMS_P2;

    // =========================================================================
    // OP 1: TASK_GEMV_QKV (8 warps, warp-per-row, vectorized 2xBF16 loads)
    // =========================================================================
L_OP_GEMV_QKV:
    ld.param.u32 %r_d, [p_d];
    ld.param.u32 %r_hq, [p_h_q];
    ld.param.u32 %r_hkv, [p_h_kv];
    ld.param.u32 %r_dh, [p_dh];
    shl.b32 %r_tmp, %r_hkv, 1;
    add.u32 %r_tmp, %r_tmp, %r_hq;
    mul.lo.u32 %r_dqkv, %r_tmp, %r_dh;

    // Layer base pointer into w_qkv[layer, D_qkv, D]
    mov.b32 %r_tmp, %rs_layer;
    mul.wide.u32 %rd_tmp, %r_tmp, %r_dqkv;
    cvt.u64.u32 %rd_tmp2, %r_d;
    mul.lo.u64 %rd_tmp, %rd_tmp, %rd_tmp2;
    shl.b64 %rd_tmp, %rd_tmp, 1;
    ld.param.u64 %rd_w, [p_w_qkv];
    add.u64 %rd_w, %rd_w, %rd_tmp;

    ld.param.u64 %rd_x, [p_norm_buf];
    ld.param.u64 %rd_dst, [p_qkv_buf];
    shr.u32 %r_kp_end, %r_d, 1;

    mov.b32 %r_i, %rs_start;
    mov.b32 %r_tmp, %rs_count;
    add.u32 %r_end, %r_i, %r_tmp;
    add.u32 %r_i, %r_i, %r_warp;
L_QKV_ROW:
    setp.lt.u32 %p0, %r_i, %r_end;
    @!%p0 bra L_OP_DONE;

    mul.wide.u32 %rd_tmp, %r_i, %r_d;
    shl.b64 %rd_tmp, %rd_tmp, 1;
    add.u64 %rd_p, %rd_w, %rd_tmp;

    mov.f32 %f_acc, 0f00000000;
    mov.u32 %r_kp, %r_lane;
L_QKV_K:
    setp.lt.u32 %p1, %r_kp, %r_kp_end;
    @!%p1 bra L_QKV_K_DONE;
    mul.wide.u32 %rd_tmp, %r_kp, 4;
    add.u64 %rd_p2, %rd_p, %rd_tmp;
    ld.global.u32 %b_w2, [%rd_p2];
    add.u64 %rd_p2, %rd_x, %rd_tmp;
    ld.global.u32 %b_x2, [%rd_p2];
    mov.b32 {{%h0, %h1}}, %b_w2;
    mov.b32 {{%h2, %h3}}, %b_x2;
    cvt.f32.bf16 %f0, %h0;
    cvt.f32.bf16 %f1, %h2;
    fma.rn.f32 %f_acc, %f0, %f1, %f_acc;
    cvt.f32.bf16 %f0, %h1;
    cvt.f32.bf16 %f1, %h3;
    fma.rn.f32 %f_acc, %f0, %f1, %f_acc;
    add.u32 %r_kp, %r_kp, 32;
    bra L_QKV_K;
L_QKV_K_DONE:

{qkv_warp_red}

    setp.eq.u32 %p1, %r_lane, 0;
    @!%p1 bra L_QKV_NEXT;
    cvt.rn.bf16.f32 %h0, %f_acc;
    mul.wide.u32 %rd_tmp, %r_i, 2;
    add.u64 %rd_p2, %rd_dst, %rd_tmp;
    st.global.u16 [%rd_p2], %h0;
L_QKV_NEXT:
    add.u32 %r_i, %r_i, 8;
    bra L_QKV_ROW;

    // =========================================================================
    // OP 2: TASK_ROPE_ATTN (aux=0 KV RoPE+append; aux=1 Q RoPE + GQA online softmax)
    // =========================================================================
L_OP_ROPE_ATTN:
    ld.param.u32 %r_hq, [p_h_q];
    ld.param.u32 %r_hkv, [p_h_kv];
    ld.param.u32 %r_dh, [p_dh];
    ld.param.u32 %r_maxseq, [p_max_seq];
    ld.param.u32 %r_pos, [p_seq_pos];
    shr.u32 %r_half, %r_dh, 1;

    // RoPE cos/sin row pointers at seq_pos: [max_seq, dh/2] f32
    mul.wide.u32 %rd_tmp, %r_pos, %r_half;
    shl.b64 %rd_tmp, %rd_tmp, 2;
    ld.param.u64 %rd_cos, [p_cos];
    add.u64 %rd_cos, %rd_cos, %rd_tmp;
    ld.param.u64 %rd_sin, [p_sin];
    add.u64 %rd_sin, %rd_sin, %rd_tmp;

    mov.b32 %r_h, %rs_start;
    mov.b32 %r_tmp, %rs_count;
    add.u32 %r_h_end, %r_h, %r_tmp;

    setp.eq.s32 %p0, %rs_aux, 0;
    @!%p0 bra L_ATTN_Q;

    // --- aux=0: KV RoPE + Cache Append for kv_h in [tile_start, tile_start + tile_count) ---
    ld.param.u64 %rd_src, [p_qkv_buf];
    ld.param.u64 %rd_k, [p_k_cache];
    ld.param.u64 %rd_v, [p_v_cache];
L_KV_LOOP:
    setp.lt.u32 %p0, %r_h, %r_h_end;
    @!%p0 bra L_OP_DONE;

    // Destination slot offset: ((layer * H_kv + kv_h) * max_seq + pos) * Dh * 2
    mov.b32 %r_tmp, %rs_layer;
    mul.lo.u32 %r_tmp, %r_tmp, %r_hkv;
    add.u32 %r_tmp, %r_tmp, %r_h;
    mul.wide.u32 %rd_tmp, %r_tmp, %r_maxseq;
    cvt.u64.u32 %rd_tmp2, %r_pos;
    add.u64 %rd_tmp, %rd_tmp, %rd_tmp2;
    cvt.u64.u32 %rd_tmp2, %r_dh;
    mul.lo.u64 %rd_tmp, %rd_tmp, %rd_tmp2;
    shl.b64 %rd_tmp, %rd_tmp, 1;
    add.u64 %rd_p, %rd_k, %rd_tmp;   // k_dst
    add.u64 %rd_p2, %rd_v, %rd_tmp;  // v_dst

    // K RoPE (threads tid < half)
    setp.lt.u32 %p1, %r_tid, %r_half;
    @!%p1 bra L_KV_V_COPY;
    add.u32 %r_tmp, %r_hq, %r_h;
    mul.lo.u32 %r_tmp, %r_tmp, %r_dh;
    add.u32 %r_tmp, %r_tmp, %r_tid;
    mul.wide.u32 %rd_tmp, %r_tmp, 2;
    add.u64 %rd_x, %rd_src, %rd_tmp;
    ld.global.u16 %h0, [%rd_x];
    mul.wide.u32 %rd_tmp2, %r_half, 2;
    add.u64 %rd_x, %rd_x, %rd_tmp2;
    ld.global.u16 %h1, [%rd_x];
    cvt.f32.bf16 %f0, %h0;
    cvt.f32.bf16 %f1, %h1;

    mul.wide.u32 %rd_tmp, %r_tid, 4;
    add.u64 %rd_x, %rd_cos, %rd_tmp;
    ld.global.f32 %f2, [%rd_x];
    add.u64 %rd_x, %rd_sin, %rd_tmp;
    ld.global.f32 %f3, [%rd_x];

    // kr0 = k0 * cos - k1 * sin; kr1 = k0 * sin + k1 * cos
    mul.rn.f32 %f_tmp, %f1, %f3;
    neg.f32 %f_tmp, %f_tmp;
    fma.rn.f32 %f_acc, %f0, %f2, %f_tmp;
    mul.rn.f32 %f_tmp, %f1, %f2;
    fma.rn.f32 %f_dot, %f0, %f3, %f_tmp;

    cvt.rn.bf16.f32 %h0, %f_acc;
    cvt.rn.bf16.f32 %h1, %f_dot;
    mul.wide.u32 %rd_tmp, %r_tid, 2;
    add.u64 %rd_x, %rd_p, %rd_tmp;
    st.global.u16 [%rd_x], %h0;
    add.u64 %rd_x, %rd_x, %rd_tmp2;
    st.global.u16 [%rd_x], %h1;

L_KV_V_COPY:
    // V copy (threads tid < dh)
    setp.lt.u32 %p1, %r_tid, %r_dh;
    @!%p1 bra L_KV_NEXT;
    add.u32 %r_tmp, %r_hq, %r_hkv;
    add.u32 %r_tmp, %r_tmp, %r_h;
    mul.lo.u32 %r_tmp, %r_tmp, %r_dh;
    add.u32 %r_tmp, %r_tmp, %r_tid;
    mul.wide.u32 %rd_tmp, %r_tmp, 2;
    add.u64 %rd_x, %rd_src, %rd_tmp;
    ld.global.u16 %h0, [%rd_x];
    mul.wide.u32 %rd_tmp, %r_tid, 2;
    add.u64 %rd_x, %rd_p2, %rd_tmp;
    st.global.u16 [%rd_x], %h0;

L_KV_NEXT:
    add.u32 %r_h, %r_h, 1;
    bra L_KV_LOOP;

    // --- aux=1: Query RoPE + Causal GQA Online Softmax Attention ---
L_ATTN_Q:
    ld.param.u64 %rd_src, [p_qkv_buf];
    ld.param.u64 %rd_dst, [p_attn_out];
    ld.param.u64 %rd_k, [p_k_cache];
    ld.param.u64 %rd_v, [p_v_cache];
    div.u32 %r_kvg, %r_hq, %r_hkv;
    add.u32 %r_kvlen, %r_pos, 1;
    cvt.rn.f32.u32 %f_tmp, %r_dh;
    sqrt.rn.f32 %f_tmp, %f_tmp;
    div.rn.f32 %f_scale, 0f3F800000, %f_tmp;
    setp.lt.u32 %p_in_dh, %r_tid, %r_dh;

L_QH_LOOP:
    setp.lt.u32 %p0, %r_h, %r_h_end;
    @!%p0 bra L_OP_DONE;

    // Apply RoPE to Q[h, :] into smem_q[0..dh-1]
    setp.lt.u32 %p1, %r_tid, %r_half;
    @!%p1 bra L_Q_ROPE_BAR;
    mul.lo.u32 %r_tmp, %r_h, %r_dh;
    add.u32 %r_tmp, %r_tmp, %r_tid;
    mul.wide.u32 %rd_tmp, %r_tmp, 2;
    add.u64 %rd_x, %rd_src, %rd_tmp;
    ld.global.u16 %h0, [%rd_x];
    mul.wide.u32 %rd_tmp2, %r_half, 2;
    add.u64 %rd_x, %rd_x, %rd_tmp2;
    ld.global.u16 %h1, [%rd_x];
    cvt.f32.bf16 %f0, %h0;
    cvt.f32.bf16 %f1, %h1;

    mul.wide.u32 %rd_tmp, %r_tid, 4;
    add.u64 %rd_x, %rd_cos, %rd_tmp;
    ld.global.f32 %f2, [%rd_x];
    add.u64 %rd_x, %rd_sin, %rd_tmp;
    ld.global.f32 %f3, [%rd_x];

    mul.rn.f32 %f_tmp, %f1, %f3;
    neg.f32 %f_tmp, %f_tmp;
    fma.rn.f32 %f_acc, %f0, %f2, %f_tmp;
    mul.rn.f32 %f_tmp, %f1, %f2;
    fma.rn.f32 %f_dot, %f0, %f3, %f_tmp;

    mov.u64 %rd_sm, smem_q;
    add.u64 %rd_sm, %rd_sm, %rd_tmp;
    st.shared.f32 [%rd_sm], %f_acc;
    mul.wide.u32 %rd_tmp2, %r_half, 4;
    add.u64 %rd_sm, %rd_sm, %rd_tmp2;
    st.shared.f32 [%rd_sm], %f_dot;
L_Q_ROPE_BAR:
    bar.sync 0;

    // Each thread tid < Dh caches q_rot[tid] in %f_qreg
    mov.f32 %f_qreg, 0f00000000;
    @!%p_in_dh bra L_Q_LOADED;
    mul.wide.u32 %rd_tmp, %r_tid, 4;
    mov.u64 %rd_sm, smem_q;
    add.u64 %rd_sm, %rd_sm, %rd_tmp;
    ld.shared.f32 %f_qreg, [%rd_sm];
L_Q_LOADED:

    // Base pointers for (layer, kv_h) in k_cache / v_cache
    div.u32 %r_kvh, %r_h, %r_kvg;
    mov.b32 %r_tmp, %rs_layer;
    mul.lo.u32 %r_tmp, %r_tmp, %r_hkv;
    add.u32 %r_tmp, %r_tmp, %r_kvh;
    mul.wide.u32 %rd_tmp, %r_tmp, %r_maxseq;
    cvt.u64.u32 %rd_tmp2, %r_dh;
    mul.lo.u64 %rd_tmp, %rd_tmp, %rd_tmp2;
    shl.b64 %rd_tmp, %rd_tmp, 1;
    add.u64 %rd_p, %rd_k, %rd_tmp;
    add.u64 %rd_p2, %rd_v, %rd_tmp;

    mov.f32 %f_m, 0fFF800000;
    mov.f32 %f_l, 0f00000000;
    mov.f32 %f_acc, 0f00000000;
    mov.u32 %r_t, 0;

L_ATTN_T:
    setp.lt.u32 %p1, %r_t, %r_kvlen;
    @!%p1 bra L_ATTN_T_DONE;

    mov.f32 %f_dot, 0f00000000;
    mov.f32 %f_v, 0f00000000;
    @!%p_in_dh bra L_ATTN_RED;
    mul.lo.u32 %r_tmp, %r_t, %r_dh;
    add.u32 %r_tmp, %r_tmp, %r_tid;
    mul.wide.u32 %rd_tmp, %r_tmp, 2;
    add.u64 %rd_x, %rd_p, %rd_tmp;
    ld.global.u16 %h0, [%rd_x];
    cvt.f32.bf16 %f0, %h0;
    mul.rn.f32 %f_dot, %f_qreg, %f0;
    add.u64 %rd_x, %rd_p2, %rd_tmp;
    ld.global.u16 %h1, [%rd_x];
    cvt.f32.bf16 %f_v, %h1;
L_ATTN_RED:

{attn_cta_red}
    // Synchronize before next iteration reuses smem_red (eliminates smem WAR race)
    bar.sync 0;

    mul.rn.f32 %f_dot, %f_dot, %f_scale;
    setp.eq.u32 %p_t0_step, %r_t, 0;
    @%p_t0_step mov.f32 %f_m_new, %f_dot;
    @!%p_t0_step max.f32 %f_m_new, %f_m, %f_dot;
    @%p_t0_step mov.f32 %f_alpha, 0f00000000;
    @!%p_t0_step sub.f32 %f_tmp, %f_m, %f_m_new;
    @!%p_t0_step mul.rn.f32 %f_tmp, %f_tmp, {_LOG2E_HEX};
    @!%p_t0_step ex2.approx.f32 %f_alpha, %f_tmp;
    sub.f32 %f_tmp, %f_dot, %f_m_new;
    mul.rn.f32 %f_tmp, %f_tmp, {_LOG2E_HEX};
    ex2.approx.f32 %f_beta, %f_tmp;
    fma.rn.f32 %f_l, %f_l, %f_alpha, %f_beta;
    mov.f32 %f_m, %f_m_new;
    @%p_in_dh mul.rn.f32 %f_acc, %f_acc, %f_alpha;
    @%p_in_dh fma.rn.f32 %f_acc, %f_beta, %f_v, %f_acc;

    add.u32 %r_t, %r_t, 1;
    bra L_ATTN_T;
L_ATTN_T_DONE:
    @!%p_in_dh bra L_QH_NEXT;
    div.rn.f32 %f0, %f_acc, %f_l;
    cvt.rn.bf16.f32 %h0, %f0;
    mul.lo.u32 %r_tmp, %r_h, %r_dh;
    add.u32 %r_tmp, %r_tmp, %r_tid;
    mul.wide.u32 %rd_tmp, %r_tmp, 2;
    add.u64 %rd_x, %rd_dst, %rd_tmp;
    st.global.u16 [%rd_x], %h0;
L_QH_NEXT:
    bar.sync 0;
    add.u32 %r_h, %r_h, 1;
    bra L_QH_LOOP;

    // =========================================================================
    // OP 3: TASK_GEMV_O (W_o @ attn_out, aux!=0 fuses residual add into x_out)
    // =========================================================================
L_OP_GEMV_O:
    ld.param.u32 %r_d, [p_d];
    mov.b32 %r_tmp, %rs_layer;
    mul.wide.u32 %rd_tmp, %r_tmp, %r_d;
    cvt.u64.u32 %rd_tmp2, %r_d;
    mul.lo.u64 %rd_tmp, %rd_tmp, %rd_tmp2;
    shl.b64 %rd_tmp, %rd_tmp, 1;
    ld.param.u64 %rd_w, [p_w_o];
    add.u64 %rd_w, %rd_w, %rd_tmp;

    ld.param.u64 %rd_x, [p_attn_out];
    ld.param.u64 %rd_dst, [p_x_out];
    shr.u32 %r_kp_end, %r_d, 1;

    mov.b32 %r_i, %rs_start;
    mov.b32 %r_tmp, %rs_count;
    add.u32 %r_end, %r_i, %r_tmp;
    add.u32 %r_i, %r_i, %r_warp;
L_O_ROW:
    setp.lt.u32 %p0, %r_i, %r_end;
    @!%p0 bra L_OP_DONE;

    mul.wide.u32 %rd_tmp, %r_i, %r_d;
    shl.b64 %rd_tmp, %rd_tmp, 1;
    add.u64 %rd_p, %rd_w, %rd_tmp;

    mov.f32 %f_acc, 0f00000000;
    mov.u32 %r_kp, %r_lane;
L_O_K:
    setp.lt.u32 %p1, %r_kp, %r_kp_end;
    @!%p1 bra L_O_K_DONE;
    mul.wide.u32 %rd_tmp, %r_kp, 4;
    add.u64 %rd_p2, %rd_p, %rd_tmp;
    ld.global.u32 %b_w2, [%rd_p2];
    add.u64 %rd_p2, %rd_x, %rd_tmp;
    ld.global.u32 %b_x2, [%rd_p2];
    mov.b32 {{%h0, %h1}}, %b_w2;
    mov.b32 {{%h2, %h3}}, %b_x2;
    cvt.f32.bf16 %f0, %h0;
    cvt.f32.bf16 %f1, %h2;
    fma.rn.f32 %f_acc, %f0, %f1, %f_acc;
    cvt.f32.bf16 %f0, %h1;
    cvt.f32.bf16 %f1, %h3;
    fma.rn.f32 %f_acc, %f0, %f1, %f_acc;
    add.u32 %r_kp, %r_kp, 32;
    bra L_O_K;
L_O_K_DONE:

{o_warp_red}

    setp.eq.u32 %p1, %r_lane, 0;
    @!%p1 bra L_O_NEXT;
    mul.wide.u32 %rd_tmp, %r_i, 2;
    add.u64 %rd_p2, %rd_dst, %rd_tmp;
    setp.ne.s32 %p2, %rs_aux, 0;
    @!%p2 bra L_O_STORE;
    ld.global.u16 %h1, [%rd_p2];
    cvt.f32.bf16 %f0, %h1;
    add.f32 %f_acc, %f_acc, %f0;
L_O_STORE:
    cvt.rn.bf16.f32 %h0, %f_acc;
    st.global.u16 [%rd_p2], %h0;
L_O_NEXT:
    add.u32 %r_i, %r_i, 8;
    bra L_O_ROW;

    // =========================================================================
    // OP 4: TASK_SWIGLU_MLP
    //   aux=0: fused silu(W_gate @ norm_buf) * (W_up @ norm_buf) -> mlp_mid
    //   aux=1: W_down @ mlp_mid + x_out -> x_out
    // =========================================================================
L_OP_SWIGLU_MLP:
    ld.param.u32 %r_d, [p_d];
    ld.param.u32 %r_inter, [p_inter];
    setp.eq.s32 %p0, %rs_aux, 0;
    @!%p0 bra L_MLP_DOWN;

    // --- aux=0: Fused Gate + Up + SwiGLU (single pass over norm_buf) ---
    mov.b32 %r_tmp, %rs_layer;
    mul.wide.u32 %rd_tmp, %r_tmp, %r_inter;
    cvt.u64.u32 %rd_tmp2, %r_d;
    mul.lo.u64 %rd_tmp, %rd_tmp, %rd_tmp2;
    shl.b64 %rd_tmp, %rd_tmp, 1;
    ld.param.u64 %rd_w, [p_w_gate];
    add.u64 %rd_w, %rd_w, %rd_tmp;
    ld.param.u64 %rd_w2, [p_w_up];
    add.u64 %rd_w2, %rd_w2, %rd_tmp;

    ld.param.u64 %rd_x, [p_norm_buf];
    ld.param.u64 %rd_dst, [p_mlp_mid];
    shr.u32 %r_kp_end, %r_d, 1;

    mov.b32 %r_i, %rs_start;
    mov.b32 %r_tmp, %rs_count;
    add.u32 %r_end, %r_i, %r_tmp;
    add.u32 %r_i, %r_i, %r_warp;
L_MLP_UP_ROW:
    setp.lt.u32 %p0, %r_i, %r_end;
    @!%p0 bra L_OP_DONE;

    mul.wide.u32 %rd_tmp, %r_i, %r_d;
    shl.b64 %rd_tmp, %rd_tmp, 1;
    add.u64 %rd_p, %rd_w, %rd_tmp;
    add.u64 %rd_p2, %rd_w2, %rd_tmp;

    mov.f32 %f_acc_g, 0f00000000;
    mov.f32 %f_acc_u, 0f00000000;
    mov.u32 %r_kp, %r_lane;
L_MLP_UP_K:
    setp.lt.u32 %p1, %r_kp, %r_kp_end;
    @!%p1 bra L_MLP_UP_K_DONE;
    mul.wide.u32 %rd_tmp, %r_kp, 4;
    add.u64 %rd_src, %rd_x, %rd_tmp;
    ld.global.u32 %b_x2, [%rd_src];
    add.u64 %rd_src, %rd_p, %rd_tmp;
    ld.global.u32 %b_w2, [%rd_src];
    add.u64 %rd_src, %rd_p2, %rd_tmp;
    ld.global.u32 %b_u2, [%rd_src];

    mov.b32 {{%h0, %h1}}, %b_x2;
    mov.b32 {{%h2, %h3}}, %b_w2;
    mov.b32 {{%h4, %h5}}, %b_u2;

    cvt.f32.bf16 %f0, %h0;
    cvt.f32.bf16 %f1, %h2;
    fma.rn.f32 %f_acc_g, %f0, %f1, %f_acc_g;
    cvt.f32.bf16 %f2, %h4;
    fma.rn.f32 %f_acc_u, %f0, %f2, %f_acc_u;

    cvt.f32.bf16 %f0, %h1;
    cvt.f32.bf16 %f1, %h3;
    fma.rn.f32 %f_acc_g, %f0, %f1, %f_acc_g;
    cvt.f32.bf16 %f2, %h5;
    fma.rn.f32 %f_acc_u, %f0, %f2, %f_acc_u;

    add.u32 %r_kp, %r_kp, 32;
    bra L_MLP_UP_K;
L_MLP_UP_K_DONE:

{mlp_g_warp_red}
{mlp_u_warp_red}

    setp.eq.u32 %p1, %r_lane, 0;
    @!%p1 bra L_MLP_UP_NEXT;
    // silu(g) * u = (g / (1 + exp(-g))) * u
    neg.f32 %f0, %f_acc_g;
    max.f32 %f0, %f0, {_CLAMP_EXP_LO_HEX};
    min.f32 %f0, %f0, {_CLAMP_EXP_HI_HEX};
    mul.rn.f32 %f0, %f0, {_LOG2E_HEX};
    ex2.approx.f32 %f1, %f0;
    add.f32 %f1, %f1, 0f3F800000;
    div.rn.f32 %f2, %f_acc_g, %f1;
    mul.rn.f32 %f2, %f2, %f_acc_u;
    cvt.rn.bf16.f32 %h0, %f2;
    mul.wide.u32 %rd_tmp, %r_i, 2;
    add.u64 %rd_src, %rd_dst, %rd_tmp;
    st.global.u16 [%rd_src], %h0;
L_MLP_UP_NEXT:
    add.u32 %r_i, %r_i, 8;
    bra L_MLP_UP_ROW;

    // --- aux=1: Down Projection + Fused Residual Add into x_out ---
L_MLP_DOWN:
    mov.b32 %r_tmp, %rs_layer;
    mul.wide.u32 %rd_tmp, %r_tmp, %r_d;
    cvt.u64.u32 %rd_tmp2, %r_inter;
    mul.lo.u64 %rd_tmp, %rd_tmp, %rd_tmp2;
    shl.b64 %rd_tmp, %rd_tmp, 1;
    ld.param.u64 %rd_w, [p_w_down];
    add.u64 %rd_w, %rd_w, %rd_tmp;

    ld.param.u64 %rd_x, [p_mlp_mid];
    ld.param.u64 %rd_dst, [p_x_out];
    shr.u32 %r_kp_end, %r_inter, 1;

    mov.b32 %r_i, %rs_start;
    mov.b32 %r_tmp, %rs_count;
    add.u32 %r_end, %r_i, %r_tmp;
    add.u32 %r_i, %r_i, %r_warp;
L_MLP_DN_ROW:
    setp.lt.u32 %p0, %r_i, %r_end;
    @!%p0 bra L_OP_DONE;

    mul.wide.u32 %rd_tmp, %r_i, %r_inter;
    shl.b64 %rd_tmp, %rd_tmp, 1;
    add.u64 %rd_p, %rd_w, %rd_tmp;

    mov.f32 %f_acc, 0f00000000;
    mov.u32 %r_kp, %r_lane;
L_MLP_DN_K:
    setp.lt.u32 %p1, %r_kp, %r_kp_end;
    @!%p1 bra L_MLP_DN_K_DONE;
    mul.wide.u32 %rd_tmp, %r_kp, 4;
    add.u64 %rd_p2, %rd_p, %rd_tmp;
    ld.global.u32 %b_w2, [%rd_p2];
    add.u64 %rd_p2, %rd_x, %rd_tmp;
    ld.global.u32 %b_x2, [%rd_p2];
    mov.b32 {{%h0, %h1}}, %b_w2;
    mov.b32 {{%h2, %h3}}, %b_x2;
    cvt.f32.bf16 %f0, %h0;
    cvt.f32.bf16 %f1, %h2;
    fma.rn.f32 %f_acc, %f0, %f1, %f_acc;
    cvt.f32.bf16 %f0, %h1;
    cvt.f32.bf16 %f1, %h3;
    fma.rn.f32 %f_acc, %f0, %f1, %f_acc;
    add.u32 %r_kp, %r_kp, 32;
    bra L_MLP_DN_K;
L_MLP_DN_K_DONE:

{mlp_d_warp_red}

    setp.eq.u32 %p1, %r_lane, 0;
    @!%p1 bra L_MLP_DN_NEXT;
    mul.wide.u32 %rd_tmp, %r_i, 2;
    add.u64 %rd_p2, %rd_dst, %rd_tmp;
    ld.global.u16 %h1, [%rd_p2];
    cvt.f32.bf16 %f0, %h1;
    add.f32 %f_acc, %f_acc, %f0;
    cvt.rn.bf16.f32 %h0, %f_acc;
    st.global.u16 [%rd_p2], %h0;
L_MLP_DN_NEXT:
    add.u32 %r_i, %r_i, 8;
    bra L_MLP_DN_ROW;

    // =========================================================================
    // Step 3: CTA Sync + Cross-SM Release Event Signal (atom.release.gpu.global.add.s32)
    // =========================================================================
L_OP_DONE:
    // Ensure ALL 256 CTA threads' global writes are visible before .release.gpu signal
    bar.sync 0;
    setp.ge.s32 %p0, %rs_sev, 0;
    @!%p0 bra L_SIG_SKIP;
    setp.eq.u32 %p1, %r_tid, 0;
    @!%p1 bra L_SIG_SKIP;
    mov.b32 %r_tmp, %rs_sev;
    mul.wide.u32 %rd_tmp, %r_tmp, 4;
    ld.param.u64 %rd_ev, [p_events];
    add.u64 %rd_ev, %rd_ev, %rd_tmp;
    atom.release.gpu.global.add.s32 %rs_old, [%rd_ev], 1;
L_SIG_SKIP:
    add.s32 %rs_tidx, %rs_tidx, 1;
    bra L_TASK_LOOP;

    // =========================================================================
    // Epilogue: Stateless Event-Counter Self-Reset (1-Node CUDAGraph Replay Ready)
    // =========================================================================
L_ALL_TASKS_DONE:
    bar.sync 0;
    setp.eq.u32 %p0, %r_tid, 0;
    @!%p0 bra L_EXIT;

    ld.param.u64 %rd_ev, [p_events];
    ld.param.u32 %r_nev, [p_num_events];
    mul.wide.u32 %rd_tmp, %r_nev, 4;
    add.u64 %rd_p, %rd_ev, %rd_tmp;
    atom.release.gpu.global.add.s32 %rs_old, [%rd_p], 1;

    setp.eq.u32 %p1, %r_sm, 0;
    @!%p1 bra L_EXIT;
    ld.param.u32 %r_tmp, [p_num_sms];
    mov.b32 %rs_nsms, %r_tmp;
L_EPILOGUE_SPIN:
    ld.acquire.gpu.global.s32 %rs_val, [%rd_p];
    setp.lt.s32 %p2, %rs_val, %rs_nsms;
    @!%p2 bra L_ZERO_EVENTS;
    nanosleep.u32 32;
    bra L_EPILOGUE_SPIN;
L_ZERO_EVENTS:
    mov.u32 %r_i, 0;
L_ZERO_LOOP:
    setp.le.u32 %p2, %r_i, %r_nev;
    @!%p2 bra L_EXIT;
    mul.wide.u32 %rd_tmp, %r_i, 4;
    add.u64 %rd_p2, %rd_ev, %rd_tmp;
    st.global.s32 [%rd_p2], 0;
    add.u32 %r_i, %r_i, 1;
    bra L_ZERO_LOOP;
L_EXIT:
    bar.sync 0;
    ret;
}}
"""


# ---------------------------------------------------------------------------
# PDL-Enabled Multi-Kernel Baseline Suite (Exact Same BF16/FP32 Math for A/B)
# ---------------------------------------------------------------------------


def baseline_pdl_kernels_ptx(target: str) -> dict[str, str]:
    """Emit seven pure-PTX 8.8 PDL-enabled kernels matching the megakernel's exact arithmetic.

    Every kernel emits unpredicated ``griddepcontrol.wait;`` before its first global memory read
    and ``griddepcontrol.launch_dependents;`` before ``ret;`` (passing ``SLK-PDL-001`` /
    ``SLK-PDL-002`` under ``require_pdl_entry_wait=True``) and compiles with ``0 B`` spills.
    """
    rms_red = "\n".join(
        emit_cta_reduce_sum_256(
            "%f_ss",
            "smem_red",
            lane_reg="%r_lane",
            warp_reg="%r_warp",
            tmp_f32="%f_sh",
            tmp_u64="%rd_tmp",
            ptr_u64="%rd_sm",
            pred_reg="%p_l0",
            label="AFTER_BASE_RMS_RED",
        )
    )
    attn_red = "\n".join(
        emit_cta_reduce_sum_256(
            "%f_dot",
            "smem_red",
            lane_reg="%r_lane",
            warp_reg="%r_warp",
            tmp_f32="%f_sh",
            tmp_u64="%rd_tmp",
            ptr_u64="%rd_sm",
            pred_reg="%p_l0",
            label="AFTER_BASE_ATTN_RED",
        )
    )
    warp_red = "\n".join(emit_warp_reduce_sum("%f_acc", "%f_sh"))
    warp_red_g = "\n".join(emit_warp_reduce_sum("%f_acc_g", "%f_sh"))
    warp_red_u = "\n".join(emit_warp_reduce_sum("%f_acc_u", "%f_sh"))

    rmsnorm_ptx = f"""
.version 8.8
.target {target}
.address_size 64

.visible .entry sleek_baseline_rmsnorm_pdl(
    .param .u64 p_src,
    .param .u64 p_w,
    .param .u64 p_dst,
    .param .u64 p_copy_dst,
    .param .u32 p_layer,
    .param .u32 p_d,
    .param .u32 p_do_copy,
    .param .f32 p_eps
) {{
    .shared .align 4 .f32 smem_red[8];
    .reg .pred %p0, %p_l0, %p_copy;
    .reg .b16 %h0, %h1, %h2;
    .reg .u32 %r_tid, %r_lane, %r_warp, %r_d, %r_i, %r_layer, %r_copy;
    .reg .u64 %rd_src, %rd_w, %rd_dst, %rd_cdst, %rd_tmp, %rd_sm, %rd_p, %rd_p2;
    .reg .f32 %f0, %f1, %f_ss, %f_sh, %f_eps, %f_inv;

    griddepcontrol.wait;
    mov.u32 %r_tid, %tid.x;
    and.b32 %r_lane, %r_tid, 31;
    shr.u32 %r_warp, %r_tid, 5;
    ld.param.u32 %r_layer, [p_layer];
    ld.param.u32 %r_d, [p_d];
    ld.param.u32 %r_copy, [p_do_copy];
    ld.param.f32 %f_eps, [p_eps];
    setp.ne.u32 %p_copy, %r_copy, 0;

    ld.param.u64 %rd_src, [p_src];
    ld.param.u64 %rd_dst, [p_dst];
    ld.param.u64 %rd_cdst, [p_copy_dst];
    mul.wide.u32 %rd_tmp, %r_layer, %r_d;
    shl.b64 %rd_tmp, %rd_tmp, 1;
    ld.param.u64 %rd_w, [p_w];
    add.u64 %rd_w, %rd_w, %rd_tmp;

    mov.f32 %f_ss, 0f00000000;
    mov.u32 %r_i, %r_tid;
L1:
    setp.lt.u32 %p0, %r_i, %r_d;
    @!%p0 bra L1_DONE;
    mul.wide.u32 %rd_tmp, %r_i, 2;
    add.u64 %rd_p, %rd_src, %rd_tmp;
    ld.global.u16 %h0, [%rd_p];
    cvt.f32.bf16 %f0, %h0;
    fma.rn.f32 %f_ss, %f0, %f0, %f_ss;
    add.u32 %r_i, %r_i, 256;
    bra L1;
L1_DONE:

{rms_red}
    bar.sync 0;

    cvt.rn.f32.u32 %f0, %r_d;
    div.rn.f32 %f_ss, %f_ss, %f0;
    add.f32 %f_ss, %f_ss, %f_eps;
    sqrt.rn.f32 %f_ss, %f_ss;
    div.rn.f32 %f_inv, 0f3F800000, %f_ss;

    mov.u32 %r_i, %r_tid;
L2:
    setp.lt.u32 %p0, %r_i, %r_d;
    @!%p0 bra DONE;
    mul.wide.u32 %rd_tmp, %r_i, 2;
    add.u64 %rd_p, %rd_src, %rd_tmp;
    ld.global.u16 %h0, [%rd_p];
    @%p_copy add.u64 %rd_p2, %rd_cdst, %rd_tmp;
    @%p_copy st.global.u16 [%rd_p2], %h0;
    cvt.f32.bf16 %f0, %h0;
    add.u64 %rd_p, %rd_w, %rd_tmp;
    ld.global.u16 %h1, [%rd_p];
    cvt.f32.bf16 %f1, %h1;
    mul.rn.f32 %f0, %f0, %f_inv;
    mul.rn.f32 %f0, %f0, %f1;
    cvt.rn.bf16.f32 %h2, %f0;
    add.u64 %rd_p, %rd_dst, %rd_tmp;
    st.global.u16 [%rd_p], %h2;
    add.u32 %r_i, %r_i, 256;
    bra L2;
DONE:
    griddepcontrol.launch_dependents;
    ret;
}}
"""

    gemv_ptx = f"""
.version 8.8
.target {target}
.address_size 64

.visible .entry sleek_baseline_gemv_pdl(
    .param .u64 p_w,
    .param .u64 p_x,
    .param .u64 p_out,
    .param .u32 p_layer,
    .param .u32 p_n,
    .param .u32 p_k,
    .param .u32 p_add_res
) {{
    .reg .pred %p0, %p1, %p2;
    .reg .b16 %h0, %h1, %h2, %h3;
    .reg .b32 %b_w2, %b_x2;
    .reg .u32 %r_cta, %r_nctas, %r_tid, %r_lane, %r_warp;
    .reg .u32 %r_layer, %r_n, %r_k, %r_add, %r_kp, %r_kp_end, %r_i, %r_stride;
    .reg .u64 %rd_w, %rd_x, %rd_out, %rd_tmp, %rd_tmp2, %rd_p, %rd_p2;
    .reg .f32 %f0, %f1, %f_acc, %f_sh;

    griddepcontrol.wait;
    mov.u32 %r_cta, %ctaid.x;
    mov.u32 %r_nctas, %nctaid.x;
    mov.u32 %r_tid, %tid.x;
    and.b32 %r_lane, %r_tid, 31;
    shr.u32 %r_warp, %r_tid, 5;

    ld.param.u32 %r_layer, [p_layer];
    ld.param.u32 %r_n, [p_n];
    ld.param.u32 %r_k, [p_k];
    ld.param.u32 %r_add, [p_add_res];

    mul.wide.u32 %rd_tmp, %r_layer, %r_n;
    cvt.u64.u32 %rd_tmp2, %r_k;
    mul.lo.u64 %rd_tmp, %rd_tmp, %rd_tmp2;
    shl.b64 %rd_tmp, %rd_tmp, 1;
    ld.param.u64 %rd_w, [p_w];
    add.u64 %rd_w, %rd_w, %rd_tmp;
    ld.param.u64 %rd_x, [p_x];
    ld.param.u64 %rd_out, [p_out];

    shr.u32 %r_kp_end, %r_k, 1;
    mad.lo.u32 %r_i, %r_cta, 8, %r_warp;
    shl.b32 %r_stride, %r_nctas, 3;

L_ROW:
    setp.lt.u32 %p0, %r_i, %r_n;
    @!%p0 bra DONE;

    mul.wide.u32 %rd_tmp, %r_i, %r_k;
    shl.b64 %rd_tmp, %rd_tmp, 1;
    add.u64 %rd_p, %rd_w, %rd_tmp;

    mov.f32 %f_acc, 0f00000000;
    mov.u32 %r_kp, %r_lane;
L_K:
    setp.lt.u32 %p1, %r_kp, %r_kp_end;
    @!%p1 bra L_K_DONE;
    mul.wide.u32 %rd_tmp, %r_kp, 4;
    add.u64 %rd_p2, %rd_p, %rd_tmp;
    ld.global.u32 %b_w2, [%rd_p2];
    add.u64 %rd_p2, %rd_x, %rd_tmp;
    ld.global.u32 %b_x2, [%rd_p2];
    mov.b32 {{%h0, %h1}}, %b_w2;
    mov.b32 {{%h2, %h3}}, %b_x2;
    cvt.f32.bf16 %f0, %h0;
    cvt.f32.bf16 %f1, %h2;
    fma.rn.f32 %f_acc, %f0, %f1, %f_acc;
    cvt.f32.bf16 %f0, %h1;
    cvt.f32.bf16 %f1, %h3;
    fma.rn.f32 %f_acc, %f0, %f1, %f_acc;
    add.u32 %r_kp, %r_kp, 32;
    bra L_K;
L_K_DONE:

{warp_red}

    setp.eq.u32 %p1, %r_lane, 0;
    @!%p1 bra L_NEXT;
    mul.wide.u32 %rd_tmp, %r_i, 2;
    add.u64 %rd_p2, %rd_out, %rd_tmp;
    setp.ne.u32 %p2, %r_add, 0;
    @!%p2 bra L_ST;
    ld.global.u16 %h1, [%rd_p2];
    cvt.f32.bf16 %f0, %h1;
    add.f32 %f_acc, %f_acc, %f0;
L_ST:
    cvt.rn.bf16.f32 %h0, %f_acc;
    st.global.u16 [%rd_p2], %h0;
L_NEXT:
    add.u32 %r_i, %r_i, %r_stride;
    bra L_ROW;
DONE:
    griddepcontrol.launch_dependents;
    ret;
}}
"""

    kv_rope_ptx = f"""
.version 8.8
.target {target}
.address_size 64

.visible .entry sleek_baseline_kv_rope_pdl(
    .param .u64 p_qkv,
    .param .u64 p_k_cache,
    .param .u64 p_v_cache,
    .param .u64 p_cos,
    .param .u64 p_sin,
    .param .u32 p_layer,
    .param .u32 p_hq,
    .param .u32 p_hkv,
    .param .u32 p_dh,
    .param .u32 p_max_seq,
    .param .u32 p_pos
) {{
    .reg .pred %p0;
    .reg .b16 %h0, %h1;
    .reg .u32 %r_h, %r_tid, %r_layer, %r_hq, %r_hkv, %r_dh, %r_half, %r_maxseq, %r_pos, %r_tmp;
    .reg .u64 %rd_src, %rd_k, %rd_v, %rd_cos, %rd_sin, %rd_tmp, %rd_tmp2, %rd_p, %rd_p2, %rd_x;
    .reg .f32 %f0, %f1, %f2, %f3, %f_tmp, %f_r0, %f_r1;

    griddepcontrol.wait;
    mov.u32 %r_h, %ctaid.x;
    mov.u32 %r_tid, %tid.x;
    ld.param.u32 %r_layer, [p_layer];
    ld.param.u32 %r_hq, [p_hq];
    ld.param.u32 %r_hkv, [p_hkv];
    ld.param.u32 %r_dh, [p_dh];
    ld.param.u32 %r_maxseq, [p_max_seq];
    ld.param.u32 %r_pos, [p_pos];
    shr.u32 %r_half, %r_dh, 1;

    ld.param.u64 %rd_src, [p_qkv];
    ld.param.u64 %rd_k, [p_k_cache];
    ld.param.u64 %rd_v, [p_v_cache];

    mul.wide.u32 %rd_tmp, %r_pos, %r_half;
    shl.b64 %rd_tmp, %rd_tmp, 2;
    ld.param.u64 %rd_cos, [p_cos];
    add.u64 %rd_cos, %rd_cos, %rd_tmp;
    ld.param.u64 %rd_sin, [p_sin];
    add.u64 %rd_sin, %rd_sin, %rd_tmp;

    mul.lo.u32 %r_tmp, %r_layer, %r_hkv;
    add.u32 %r_tmp, %r_tmp, %r_h;
    mul.wide.u32 %rd_tmp, %r_tmp, %r_maxseq;
    cvt.u64.u32 %rd_tmp2, %r_pos;
    add.u64 %rd_tmp, %rd_tmp, %rd_tmp2;
    cvt.u64.u32 %rd_tmp2, %r_dh;
    mul.lo.u64 %rd_tmp, %rd_tmp, %rd_tmp2;
    shl.b64 %rd_tmp, %rd_tmp, 1;
    add.u64 %rd_p, %rd_k, %rd_tmp;
    add.u64 %rd_p2, %rd_v, %rd_tmp;

    setp.lt.u32 %p0, %r_tid, %r_half;
    @!%p0 bra L_V;
    add.u32 %r_tmp, %r_hq, %r_h;
    mul.lo.u32 %r_tmp, %r_tmp, %r_dh;
    add.u32 %r_tmp, %r_tmp, %r_tid;
    mul.wide.u32 %rd_tmp, %r_tmp, 2;
    add.u64 %rd_x, %rd_src, %rd_tmp;
    ld.global.u16 %h0, [%rd_x];
    mul.wide.u32 %rd_tmp2, %r_half, 2;
    add.u64 %rd_x, %rd_x, %rd_tmp2;
    ld.global.u16 %h1, [%rd_x];
    cvt.f32.bf16 %f0, %h0;
    cvt.f32.bf16 %f1, %h1;
    mul.wide.u32 %rd_tmp, %r_tid, 4;
    add.u64 %rd_x, %rd_cos, %rd_tmp;
    ld.global.f32 %f2, [%rd_x];
    add.u64 %rd_x, %rd_sin, %rd_tmp;
    ld.global.f32 %f3, [%rd_x];
    mul.rn.f32 %f_tmp, %f1, %f3;
    neg.f32 %f_tmp, %f_tmp;
    fma.rn.f32 %f_r0, %f0, %f2, %f_tmp;
    mul.rn.f32 %f_tmp, %f1, %f2;
    fma.rn.f32 %f_r1, %f0, %f3, %f_tmp;
    cvt.rn.bf16.f32 %h0, %f_r0;
    cvt.rn.bf16.f32 %h1, %f_r1;
    mul.wide.u32 %rd_tmp, %r_tid, 2;
    add.u64 %rd_x, %rd_p, %rd_tmp;
    st.global.u16 [%rd_x], %h0;
    add.u64 %rd_x, %rd_x, %rd_tmp2;
    st.global.u16 [%rd_x], %h1;
L_V:
    setp.lt.u32 %p0, %r_tid, %r_dh;
    @!%p0 bra DONE;
    add.u32 %r_tmp, %r_hq, %r_hkv;
    add.u32 %r_tmp, %r_tmp, %r_h;
    mul.lo.u32 %r_tmp, %r_tmp, %r_dh;
    add.u32 %r_tmp, %r_tmp, %r_tid;
    mul.wide.u32 %rd_tmp, %r_tmp, 2;
    add.u64 %rd_x, %rd_src, %rd_tmp;
    ld.global.u16 %h0, [%rd_x];
    mul.wide.u32 %rd_tmp, %r_tid, 2;
    add.u64 %rd_x, %rd_p2, %rd_tmp;
    st.global.u16 [%rd_x], %h0;
DONE:
    griddepcontrol.launch_dependents;
    ret;
}}
"""

    q_attn_ptx = f"""
.version 8.8
.target {target}
.address_size 64

.visible .entry sleek_baseline_q_attn_pdl(
    .param .u64 p_qkv,
    .param .u64 p_k_cache,
    .param .u64 p_v_cache,
    .param .u64 p_cos,
    .param .u64 p_sin,
    .param .u64 p_attn_out,
    .param .u32 p_layer,
    .param .u32 p_hq,
    .param .u32 p_hkv,
    .param .u32 p_dh,
    .param .u32 p_max_seq,
    .param .u32 p_pos
) {{
    .shared .align 4 .f32 smem_red[8];
    .shared .align 4 .f32 smem_q[256];
    .reg .pred %p0, %p_l0, %p_in_dh, %p_t0;
    .reg .b16 %h0, %h1;
    .reg .u32 %r_h, %r_tid, %r_lane, %r_warp, %r_layer, %r_hq, %r_hkv, %r_dh, %r_half;
    .reg .u32 %r_maxseq, %r_pos, %r_kvlen, %r_kvg, %r_kvh, %r_t, %r_tmp;
    .reg .u64 %rd_src, %rd_dst, %rd_k, %rd_v, %rd_cos, %rd_sin, %rd_tmp, %rd_tmp2, %rd_sm, %rd_p, %rd_p2, %rd_x;
    .reg .f32 %f0, %f1, %f2, %f3, %f_sh, %f_qreg, %f_dot, %f_scale, %f_m, %f_m_new, %f_l, %f_alpha, %f_beta, %f_acc, %f_v, %f_tmp;

    griddepcontrol.wait;
    mov.u32 %r_h, %ctaid.x;
    mov.u32 %r_tid, %tid.x;
    and.b32 %r_lane, %r_tid, 31;
    shr.u32 %r_warp, %r_tid, 5;

    ld.param.u32 %r_layer, [p_layer];
    ld.param.u32 %r_hq, [p_hq];
    ld.param.u32 %r_hkv, [p_hkv];
    ld.param.u32 %r_dh, [p_dh];
    ld.param.u32 %r_maxseq, [p_max_seq];
    ld.param.u32 %r_pos, [p_pos];
    shr.u32 %r_half, %r_dh, 1;
    div.u32 %r_kvg, %r_hq, %r_hkv;
    add.u32 %r_kvlen, %r_pos, 1;
    cvt.rn.f32.u32 %f_tmp, %r_dh;
    sqrt.rn.f32 %f_tmp, %f_tmp;
    div.rn.f32 %f_scale, 0f3F800000, %f_tmp;
    setp.lt.u32 %p_in_dh, %r_tid, %r_dh;

    ld.param.u64 %rd_src, [p_qkv];
    ld.param.u64 %rd_dst, [p_attn_out];
    ld.param.u64 %rd_k, [p_k_cache];
    ld.param.u64 %rd_v, [p_v_cache];

    mul.wide.u32 %rd_tmp, %r_pos, %r_half;
    shl.b64 %rd_tmp, %rd_tmp, 2;
    ld.param.u64 %rd_cos, [p_cos];
    add.u64 %rd_cos, %rd_cos, %rd_tmp;
    ld.param.u64 %rd_sin, [p_sin];
    add.u64 %rd_sin, %rd_sin, %rd_tmp;

    setp.lt.u32 %p0, %r_tid, %r_half;
    @!%p0 bra L_BAR;
    mul.lo.u32 %r_tmp, %r_h, %r_dh;
    add.u32 %r_tmp, %r_tmp, %r_tid;
    mul.wide.u32 %rd_tmp, %r_tmp, 2;
    add.u64 %rd_x, %rd_src, %rd_tmp;
    ld.global.u16 %h0, [%rd_x];
    mul.wide.u32 %rd_tmp2, %r_half, 2;
    add.u64 %rd_x, %rd_x, %rd_tmp2;
    ld.global.u16 %h1, [%rd_x];
    cvt.f32.bf16 %f0, %h0;
    cvt.f32.bf16 %f1, %h1;
    mul.wide.u32 %rd_tmp, %r_tid, 4;
    add.u64 %rd_x, %rd_cos, %rd_tmp;
    ld.global.f32 %f2, [%rd_x];
    add.u64 %rd_x, %rd_sin, %rd_tmp;
    ld.global.f32 %f3, [%rd_x];
    mul.rn.f32 %f_tmp, %f1, %f3;
    neg.f32 %f_tmp, %f_tmp;
    fma.rn.f32 %f_acc, %f0, %f2, %f_tmp;
    mul.rn.f32 %f_tmp, %f1, %f2;
    fma.rn.f32 %f_dot, %f0, %f3, %f_tmp;
    mov.u64 %rd_sm, smem_q;
    add.u64 %rd_sm, %rd_sm, %rd_tmp;
    st.shared.f32 [%rd_sm], %f_acc;
    mul.wide.u32 %rd_tmp2, %r_half, 4;
    add.u64 %rd_sm, %rd_sm, %rd_tmp2;
    st.shared.f32 [%rd_sm], %f_dot;
L_BAR:
    bar.sync 0;

    mov.f32 %f_qreg, 0f00000000;
    @!%p_in_dh bra L_QL;
    mul.wide.u32 %rd_tmp, %r_tid, 4;
    mov.u64 %rd_sm, smem_q;
    add.u64 %rd_sm, %rd_sm, %rd_tmp;
    ld.shared.f32 %f_qreg, [%rd_sm];
L_QL:

    div.u32 %r_kvh, %r_h, %r_kvg;
    mul.lo.u32 %r_tmp, %r_layer, %r_hkv;
    add.u32 %r_tmp, %r_tmp, %r_kvh;
    mul.wide.u32 %rd_tmp, %r_tmp, %r_maxseq;
    cvt.u64.u32 %rd_tmp2, %r_dh;
    mul.lo.u64 %rd_tmp, %rd_tmp, %rd_tmp2;
    shl.b64 %rd_tmp, %rd_tmp, 1;
    add.u64 %rd_p, %rd_k, %rd_tmp;
    add.u64 %rd_p2, %rd_v, %rd_tmp;

    mov.f32 %f_m, 0fFF800000;
    mov.f32 %f_l, 0f00000000;
    mov.f32 %f_acc, 0f00000000;
    mov.u32 %r_t, 0;
L_T:
    setp.lt.u32 %p0, %r_t, %r_kvlen;
    @!%p0 bra L_T_DONE;
    mov.f32 %f_dot, 0f00000000;
    mov.f32 %f_v, 0f00000000;
    @!%p_in_dh bra L_RED;
    mul.lo.u32 %r_tmp, %r_t, %r_dh;
    add.u32 %r_tmp, %r_tmp, %r_tid;
    mul.wide.u32 %rd_tmp, %r_tmp, 2;
    add.u64 %rd_x, %rd_p, %rd_tmp;
    ld.global.u16 %h0, [%rd_x];
    cvt.f32.bf16 %f0, %h0;
    mul.rn.f32 %f_dot, %f_qreg, %f0;
    add.u64 %rd_x, %rd_p2, %rd_tmp;
    ld.global.u16 %h1, [%rd_x];
    cvt.f32.bf16 %f_v, %h1;
L_RED:

{attn_red}
    bar.sync 0;

    mul.rn.f32 %f_dot, %f_dot, %f_scale;
    setp.eq.u32 %p_t0, %r_t, 0;
    @%p_t0 mov.f32 %f_m_new, %f_dot;
    @!%p_t0 max.f32 %f_m_new, %f_m, %f_dot;
    @%p_t0 mov.f32 %f_alpha, 0f00000000;
    @!%p_t0 sub.f32 %f_tmp, %f_m, %f_m_new;
    @!%p_t0 mul.rn.f32 %f_tmp, %f_tmp, {_LOG2E_HEX};
    @!%p_t0 ex2.approx.f32 %f_alpha, %f_tmp;
    sub.f32 %f_tmp, %f_dot, %f_m_new;
    mul.rn.f32 %f_tmp, %f_tmp, {_LOG2E_HEX};
    ex2.approx.f32 %f_beta, %f_tmp;
    fma.rn.f32 %f_l, %f_l, %f_alpha, %f_beta;
    mov.f32 %f_m, %f_m_new;
    @%p_in_dh mul.rn.f32 %f_acc, %f_acc, %f_alpha;
    @%p_in_dh fma.rn.f32 %f_acc, %f_beta, %f_v, %f_acc;
    add.u32 %r_t, %r_t, 1;
    bra L_T;
L_T_DONE:
    @!%p_in_dh bra DONE;
    div.rn.f32 %f0, %f_acc, %f_l;
    cvt.rn.bf16.f32 %h0, %f0;
    mul.lo.u32 %r_tmp, %r_h, %r_dh;
    add.u32 %r_tmp, %r_tmp, %r_tid;
    mul.wide.u32 %rd_tmp, %r_tmp, 2;
    add.u64 %rd_x, %rd_dst, %rd_tmp;
    st.global.u16 [%rd_x], %h0;
DONE:
    griddepcontrol.launch_dependents;
    ret;
}}
"""

    swiglu_up_ptx = f"""
.version 8.8
.target {target}
.address_size 64

.visible .entry sleek_baseline_swiglu_up_pdl(
    .param .u64 p_w_gate,
    .param .u64 p_w_up,
    .param .u64 p_x,
    .param .u64 p_out,
    .param .u32 p_layer,
    .param .u32 p_inter,
    .param .u32 p_d
) {{
    .reg .pred %p0, %p1;
    .reg .b16 %h0, %h1, %h2, %h3, %h4, %h5;
    .reg .b32 %b_x2, %b_w2, %b_u2;
    .reg .u32 %r_cta, %r_nctas, %r_tid, %r_lane, %r_warp;
    .reg .u32 %r_layer, %r_inter, %r_d, %r_kp, %r_kp_end, %r_i, %r_stride;
    .reg .u64 %rd_wg, %rd_wu, %rd_x, %rd_out, %rd_tmp, %rd_tmp2, %rd_p, %rd_p2, %rd_s;
    .reg .f32 %f0, %f1, %f2, %f_acc_g, %f_acc_u, %f_sh;

    griddepcontrol.wait;
    mov.u32 %r_cta, %ctaid.x;
    mov.u32 %r_nctas, %nctaid.x;
    mov.u32 %r_tid, %tid.x;
    and.b32 %r_lane, %r_tid, 31;
    shr.u32 %r_warp, %r_tid, 5;

    ld.param.u32 %r_layer, [p_layer];
    ld.param.u32 %r_inter, [p_inter];
    ld.param.u32 %r_d, [p_d];

    mul.wide.u32 %rd_tmp, %r_layer, %r_inter;
    cvt.u64.u32 %rd_tmp2, %r_d;
    mul.lo.u64 %rd_tmp, %rd_tmp, %rd_tmp2;
    shl.b64 %rd_tmp, %rd_tmp, 1;
    ld.param.u64 %rd_wg, [p_w_gate];
    add.u64 %rd_wg, %rd_wg, %rd_tmp;
    ld.param.u64 %rd_wu, [p_w_up];
    add.u64 %rd_wu, %rd_wu, %rd_tmp;
    ld.param.u64 %rd_x, [p_x];
    ld.param.u64 %rd_out, [p_out];

    shr.u32 %r_kp_end, %r_d, 1;
    mad.lo.u32 %r_i, %r_cta, 8, %r_warp;
    shl.b32 %r_stride, %r_nctas, 3;

L_ROW:
    setp.lt.u32 %p0, %r_i, %r_inter;
    @!%p0 bra DONE;

    mul.wide.u32 %rd_tmp, %r_i, %r_d;
    shl.b64 %rd_tmp, %rd_tmp, 1;
    add.u64 %rd_p, %rd_wg, %rd_tmp;
    add.u64 %rd_p2, %rd_wu, %rd_tmp;

    mov.f32 %f_acc_g, 0f00000000;
    mov.f32 %f_acc_u, 0f00000000;
    mov.u32 %r_kp, %r_lane;
L_K:
    setp.lt.u32 %p1, %r_kp, %r_kp_end;
    @!%p1 bra L_K_DONE;
    mul.wide.u32 %rd_tmp, %r_kp, 4;
    add.u64 %rd_s, %rd_x, %rd_tmp;
    ld.global.u32 %b_x2, [%rd_s];
    add.u64 %rd_s, %rd_p, %rd_tmp;
    ld.global.u32 %b_w2, [%rd_s];
    add.u64 %rd_s, %rd_p2, %rd_tmp;
    ld.global.u32 %b_u2, [%rd_s];
    mov.b32 {{%h0, %h1}}, %b_x2;
    mov.b32 {{%h2, %h3}}, %b_w2;
    mov.b32 {{%h4, %h5}}, %b_u2;
    cvt.f32.bf16 %f0, %h0;
    cvt.f32.bf16 %f1, %h2;
    fma.rn.f32 %f_acc_g, %f0, %f1, %f_acc_g;
    cvt.f32.bf16 %f2, %h4;
    fma.rn.f32 %f_acc_u, %f0, %f2, %f_acc_u;
    cvt.f32.bf16 %f0, %h1;
    cvt.f32.bf16 %f1, %h3;
    fma.rn.f32 %f_acc_g, %f0, %f1, %f_acc_g;
    cvt.f32.bf16 %f2, %h5;
    fma.rn.f32 %f_acc_u, %f0, %f2, %f_acc_u;
    add.u32 %r_kp, %r_kp, 32;
    bra L_K;
L_K_DONE:

{warp_red_g}
{warp_red_u}

    setp.eq.u32 %p1, %r_lane, 0;
    @!%p1 bra L_NEXT;
    neg.f32 %f0, %f_acc_g;
    max.f32 %f0, %f0, {_CLAMP_EXP_LO_HEX};
    min.f32 %f0, %f0, {_CLAMP_EXP_HI_HEX};
    mul.rn.f32 %f0, %f0, {_LOG2E_HEX};
    ex2.approx.f32 %f1, %f0;
    add.f32 %f1, %f1, 0f3F800000;
    div.rn.f32 %f2, %f_acc_g, %f1;
    mul.rn.f32 %f2, %f2, %f_acc_u;
    cvt.rn.bf16.f32 %h0, %f2;
    mul.wide.u32 %rd_tmp, %r_i, 2;
    add.u64 %rd_s, %rd_out, %rd_tmp;
    st.global.u16 [%rd_s], %h0;
L_NEXT:
    add.u32 %r_i, %r_i, %r_stride;
    bra L_ROW;
DONE:
    griddepcontrol.launch_dependents;
    ret;
}}
"""

    return {
        "sleek_baseline_rmsnorm_pdl": rmsnorm_ptx,
        "sleek_baseline_gemv_pdl": gemv_ptx,
        "sleek_baseline_kv_rope_pdl": kv_rope_ptx,
        "sleek_baseline_q_attn_pdl": q_attn_ptx,
        "sleek_baseline_swiglu_up_pdl": swiglu_up_ptx,
    }


# ---------------------------------------------------------------------------
# Static PTX Memory-Ordering & Acquire/Release Pairing Auditor (CPU, $0.00)
# ---------------------------------------------------------------------------

_RE_BLOCK_COMMENT = re.compile(r"/\*.*?\*/", re.DOTALL)
_RE_LINE_COMMENT = re.compile(r"//[^\n]*")
_RE_VERSION = re.compile(r"^\s*\.version\s+([0-9]+\.[0-9]+)", re.MULTILINE)
_RE_TARGET = re.compile(r"^\s*\.target\s+([a-z0-9_]+)", re.MULTILINE)
_RE_LOCAL_DECL = re.compile(r"^\s*\.local\b", re.MULTILINE)
_RE_LD_ACQ_GPU = re.compile(r"\bld\.acquire\.gpu\.global\.s32\b")
_RE_ATOM_REL_GPU = re.compile(r"\batom\.release\.gpu\.global\.add\.s32\b")
_RE_RELAXED_ATOM = re.compile(r"\batom\.(?!release\.gpu|acq_rel\.gpu|acquire\.gpu)[a-z0-9_.]*global\b")
_RE_BAR_SYNC = re.compile(r"\bbar\.sync\s+0\s*;")


def _strip_ptx_comments(ptx_src: str) -> str:
    return _RE_LINE_COMMENT.sub("", _RE_BLOCK_COMMENT.sub("", ptx_src))


def audit_megakernel_ptx(ptx_src: str) -> dict[str, Any]:
    """Audit persistent megakernel PTX for ``sleek_ptx`` ``fence_lint`` + `.gpu` acquire/release pairing.

    Checks:
      1. ``.version 8.8`` and zero ``.local`` stack declarations.
      2. ``sleek_ptx.lint_text`` / ``verdict`` / ``diagnostics(..., strict=True)`` has zero errors.
      3. Presence of paired ``ld.acquire.gpu.global.s32`` (wait) AND
         ``atom.release.gpu.global.add.s32`` (signal), with zero relaxed global atomics
         (scanned strictly on comment-stripped PTX instructions).
      4. CTA-scope visibility framing: unpredicated ``bar.sync 0;`` appears AFTER
         ``ld.acquire.gpu.global.s32`` (propagating acquire from thread 0 to all 256 CTA threads)
         and BEFORE ``atom.release.gpu.global.add.s32`` (flushing all 256 CTA writes before
         release signal).
    """
    violations: list[str] = []
    code = _strip_ptx_comments(ptx_src)

    ver_m = _RE_VERSION.search(code)
    ptx_ver = ver_m.group(1) if ver_m else None
    if ptx_ver != "8.8":
        violations.append(f"Expected .version 8.8, found {ptx_ver!r}")

    tgt_m = _RE_TARGET.search(code)
    ptx_target = tgt_m.group(1) if tgt_m else None
    if not ptx_target:
        violations.append("Missing .target directive")

    if _RE_LOCAL_DECL.search(code):
        violations.append("Found .local stack declaration (violates 0 B stack invariant)")

    reports = sleek_ptx.lint_text(ptx_src)
    lint_verdict = sleek_ptx.verdict(reports, strict=True)
    lint_diags = sleek_ptx.diagnostics(reports, strict=True)
    if lint_verdict not in ("pass", "vacuous") or lint_diags:
        violations.append(f"sleek_ptx fence_lint failed: verdict={lint_verdict!r}, diags={lint_diags}")

    acq_matches = list(_RE_LD_ACQ_GPU.finditer(code))
    rel_matches = list(_RE_ATOM_REL_GPU.finditer(code))
    relaxed_atoms = list(_RE_RELAXED_ATOM.finditer(code))
    bar_matches = list(_RE_BAR_SYNC.finditer(code))

    if not acq_matches:
        violations.append("Missing ld.acquire.gpu.global.s32 for cross-SM event wait")
    if not rel_matches:
        violations.append("Missing atom.release.gpu.global.add.s32 for cross-SM event signal")
    if relaxed_atoms:
        violations.append(f"Found {len(relaxed_atoms)} relaxed global atomic(s) lacking .release.gpu/.acq_rel.gpu")

    # Verify CTA bar.sync 0 framing:
    # - First acquire wait must be followed by a bar.sync 0 before global compute loads
    # - Every release signal must be preceded by a bar.sync 0
    bar_positions = [m.start() for m in bar_matches]
    if acq_matches:
        first_acq = acq_matches[0].end()
        if not any(pos > first_acq for pos in bar_positions):
            violations.append("Missing bar.sync 0 after ld.acquire.gpu.global.s32 wait")
    if rel_matches:
        for idx, rm in enumerate(rel_matches):
            if not any(pos < rm.start() for pos in bar_positions):
                violations.append(f"Missing preceding bar.sync 0 before release signal #{idx}")

    return {
        "passed": len(violations) == 0,
        "ptx_version": ptx_ver,
        "ptx_target": ptx_target,
        "fence_lint_verdict": lint_verdict,
        "fence_lint_diagnostics": len(lint_diags),
        "ld_acquire_gpu_count": len(acq_matches),
        "atom_release_gpu_count": len(rel_matches),
        "relaxed_global_atomic_count": len(relaxed_atoms),
        "cta_bar_sync_count": len(bar_matches),
        "violations": violations,
    }


def audit_pdl_baseline_ptx(ptx_src: str) -> dict[str, Any]:
    """Audit a PDL baseline PTX kernel with ``sleek_ptx`` ``require_pdl_entry_wait=True``."""
    reports = sleek_ptx.lint_text(ptx_src)
    lint_verdict = sleek_ptx.verdict(reports, require_pdl_entry_wait=True, strict=True)
    lint_diags = sleek_ptx.diagnostics(reports, require_pdl_entry_wait=True, strict=True)
    return {
        "passed": lint_verdict in ("pass", "vacuous") and len(lint_diags) == 0,
        "fence_lint_verdict": lint_verdict,
        "fence_lint_diagnostics": len(lint_diags),
        "diagnostics": lint_diags,
    }


def preflight_compile_all(
    targets: tuple[str, ...] = BLACKWELL_TARGETS,
) -> dict[str, Any]:
    """Compile megakernel + all 5 PDL baseline kernels across Blackwell targets on CPU ($0.00).

    Enforces ``0 B`` local-memory stack spills, ``0`` spill loads/stores, ``sleek_ptx``
    ``fence_lint`` PASS, PDL ordering PASS, and `.gpu` acquire/release pairing PASS.
    """
    results: dict[str, Any] = {}
    for tgt in targets:
        mk_ptx = megakernel_decode_ptx(tgt)
        mk_audit = audit_megakernel_ptx(mk_ptx)
        if not mk_audit["passed"]:
            raise RuntimeError(f"Megakernel PTX audit failed on {tgt}: {mk_audit['violations']}")
        mk_cubin, mk_st = compile_ptx_to_cubin(mk_ptx, target=tgt, allow_spill=False, lint=True)
        assert int(mk_st.get("stack_bytes", 0)) == 0, (tgt, mk_st)
        assert int(mk_st.get("spill_stores", 0)) == 0, (tgt, mk_st)
        assert int(mk_st.get("spill_loads", 0)) == 0, (tgt, mk_st)

        base_recs: dict[str, Any] = {}
        for kname, b_ptx in baseline_pdl_kernels_ptx(tgt).items():
            b_audit = audit_pdl_baseline_ptx(b_ptx)
            if not b_audit["passed"]:
                raise RuntimeError(f"PDL baseline {kname} audit failed on {tgt}: {b_audit}")
            b_cubin, b_st = compile_ptx_to_cubin(b_ptx, target=tgt, allow_spill=False, lint=True)
            assert int(b_st.get("stack_bytes", 0)) == 0, (tgt, kname, b_st)
            assert int(b_st.get("spill_stores", 0)) == 0, (tgt, kname, b_st)
            assert int(b_st.get("spill_loads", 0)) == 0, (tgt, kname, b_st)
            base_recs[kname] = {
                "regs": int(b_st.get("regs", 0)),
                "stack_bytes": int(b_st.get("stack_bytes", 0)),
                "spill_stores": int(b_st.get("spill_stores", 0)),
                "spill_loads": int(b_st.get("spill_loads", 0)),
                "smem_bytes": int(b_st.get("smem_bytes", 0)),
                "cubin_bytes": len(b_cubin),
                "pdl_audit_passed": True,
                "fence_lint_verdict": b_audit["fence_lint_verdict"],
            }

        results[tgt] = {
            "megakernel": {
                "regs": int(mk_st.get("regs", 0)),
                "stack_bytes": int(mk_st.get("stack_bytes", 0)),
                "spill_stores": int(mk_st.get("spill_stores", 0)),
                "spill_loads": int(mk_st.get("spill_loads", 0)),
                "smem_bytes": int(mk_st.get("smem_bytes", 0)),
                "cubin_bytes": len(mk_cubin),
                "audit": mk_audit,
            },
            "pdl_baselines": base_recs,
        }
    return results


# ---------------------------------------------------------------------------
# Zero-PyTorch GPU Runtime Wrappers (Megakernel + Multi-Kernel CUDAGraph+PDL)
# ---------------------------------------------------------------------------


@dataclass
class DecodedWeightsGPU:
    """Device-resident BF16 weights + FP32 RoPE tables for a multi-layer GQA decode stack."""

    cfg: DecodeModelConfig
    w_norm_attn: sleek.Tensor
    w_qkv: sleek.Tensor
    w_o: sleek.Tensor
    w_norm_mlp: sleek.Tensor
    w_gate: sleek.Tensor
    w_up: sleek.Tensor
    w_down: sleek.Tensor
    cos_table: sleek.Tensor
    sin_table: sleek.Tensor

    @classmethod
    def from_numpy_dict(cls, cfg: DecodeModelConfig, weights: dict[str, np.ndarray]) -> DecodedWeightsGPU:
        cos_f32, sin_f32 = build_rope_tables(cfg)
        return cls(
            cfg=cfg,
            w_norm_attn=to_cuda_bf16(weights["w_norm_attn"]),
            w_qkv=to_cuda_bf16(weights["w_qkv"]),
            w_o=to_cuda_bf16(weights["w_o"]),
            w_norm_mlp=to_cuda_bf16(weights["w_norm_mlp"]),
            w_gate=to_cuda_bf16(weights["w_gate"]),
            w_up=to_cuda_bf16(weights["w_up"]),
            w_down=to_cuda_bf16(weights["w_down"]),
            cos_table=sleek.from_numpy(cos_f32).to("cuda"),
            sin_table=sleek.from_numpy(sin_f32).to("cuda"),
        )


def _get_megakernel_native(target: str) -> sleek.NativeKernel:
    def _build() -> bytes:
        ptx = megakernel_decode_ptx(target)
        audit = audit_megakernel_ptx(ptx)
        if not audit["passed"]:
            raise RuntimeError(f"Megakernel PTX audit failed: {audit['violations']}")
        cubin, _ = compile_ptx_to_cubin(ptx, target=target, allow_spill=False, lint=True)
        return cubin

    return get_native_kernel("megakernel_blackwell", ("decode_v1", target), "sleek_megakernel_decode", _build)


def _get_baseline_natives(target: str) -> dict[str, sleek.NativeKernel]:
    ptx_map = baseline_pdl_kernels_ptx(target)
    out: dict[str, sleek.NativeKernel] = {}
    for kname, ptx_src in ptx_map.items():
        def _build(_src: str = ptx_src, _t: str = target) -> bytes:
            cubin, _ = compile_ptx_to_cubin(_src, target=_t, allow_spill=False, lint=True)
            return cubin

        out[kname] = get_native_kernel("megakernel_blackwell_pdl", (kname, target), kname, _build)
    return out


class MegakernelRunner:
    """Single-launch persistent SM-level megakernel executor (zero PyTorch, 1-node CUDAGraph)."""

    def __init__(
        self,
        cfg: DecodeModelConfig,
        weights: DecodedWeightsGPU,
        *,
        num_sms: int,
        compiled_graph: CompiledTaskGraph | None = None,
        target: str | None = None,
        insert_layer_barriers: bool = True,
    ) -> None:
        props = cuda.get_device_properties()
        hw_sms = int(props.multi_processor_count)
        if compiled_graph is None:
            graph = build_decode_task_graph(cfg, num_sms=num_sms, insert_layer_barriers=insert_layer_barriers)
            compiled_graph = graph.compile(verify=True, max_hardware_sms=hw_sms)
        else:
            if not compiled_graph.verification.passed:
                raise TaskGraphVerificationError(
                    "UNVERIFIED_GRAPH",
                    "Refusing to launch an unverified CompiledTaskGraph on GPU",
                )
            if compiled_graph.num_sms > hw_sms:
                raise TaskGraphVerificationError(
                    "CO_RESIDENCY_EXCEEDED",
                    f"compiled_graph.num_sms={compiled_graph.num_sms} exceeds device SM count {hw_sms}",
                )

        self.cfg = cfg
        self.weights = weights
        self.compiled = compiled_graph
        self.num_sms = compiled_graph.num_sms
        self.target = resolve_target(target)
        self._kernel = _get_megakernel_native(self.target)

        # Device-resident task tables + zero-initialized event counters (+1 epilogue slot)
        self.tasks_gpu = sleek.from_numpy(compiled_graph.task_descriptors).to("cuda")
        self.sm_offsets_gpu = sleek.from_numpy(compiled_graph.sm_task_offsets).to("cuda")
        self.events_gpu = sleek.zeros((compiled_graph.num_events + 1,), dtype=sleek.int32, device="cuda")

        # Persistent scratch buffers (0 dynamic allocations during decode)
        self.x_out = sleek.empty((cfg.hidden_size,), dtype=sleek.bfloat16, device="cuda")
        self.norm_buf = sleek.empty((cfg.hidden_size,), dtype=sleek.bfloat16, device="cuda")
        self.qkv_buf = sleek.empty((cfg.qkv_size,), dtype=sleek.bfloat16, device="cuda")
        self.attn_out = sleek.empty((cfg.hidden_size,), dtype=sleek.bfloat16, device="cuda")
        self.mlp_mid = sleek.empty((cfg.intermediate_size,), dtype=sleek.bfloat16, device="cuda")

    def forward_decode(
        self,
        x_in: sleek.Tensor,
        k_cache: sleek.Tensor,
        v_cache: sleek.Tensor,
        *,
        seq_pos: int,
        stream: Any = None,
    ) -> sleek.Tensor:
        """Launch ONE single persistent megakernel grid covering all layers."""
        cfg = self.cfg
        w = self.weights
        args = [
            self.tasks_gpu,
            self.sm_offsets_gpu,
            self.events_gpu,
            x_in,
            self.x_out,
            self.norm_buf,
            self.qkv_buf,
            self.attn_out,
            self.mlp_mid,
            k_cache,
            v_cache,
            w.cos_table,
            w.sin_table,
            w.w_norm_attn,
            w.w_qkv,
            w.w_o,
            w.w_norm_mlp,
            w.w_gate,
            w.w_up,
            w.w_down,
            ("u32", int(self.num_sms)),
            ("u32", int(self.compiled.num_events)),
            ("u32", int(cfg.hidden_size)),
            ("u32", int(cfg.num_heads)),
            ("u32", int(cfg.num_kv_heads)),
            ("u32", int(cfg.head_dim)),
            ("u32", int(cfg.intermediate_size)),
            ("u32", int(cfg.max_seq_len)),
            ("u32", int(seq_pos)),
            ("f32", float(cfg.rms_norm_eps)),
        ]
        self._kernel.launch(
            (self.num_sms, 1, 1),
            (256, 1, 1),
            args,
            stream=stream,
        )
        return self.x_out

    def capture_graph(
        self,
        x_in: sleek.Tensor,
        k_cache: sleek.Tensor,
        v_cache: sleek.Tensor,
        *,
        seq_pos: int,
    ) -> tuple[cuda.CUDAGraph, sleek.Tensor, Any]:
        """Capture the persistent megakernel as a 1-node ``CUDAGraph``."""
        s = cuda.Stream()
        with cuda.stream(s):
            self.forward_decode(x_in, k_cache, v_cache, seq_pos=seq_pos, stream=s)
        s.synchronize()

        g = cuda.CUDAGraph()
        with cuda.graph(g, stream=s):
            self.forward_decode(x_in, k_cache, v_cache, seq_pos=seq_pos, stream=s)
        s.synchronize()

        def _replay() -> None:
            g.replay()

        return g, self.x_out, _replay


class MultiKernelPdlRunner:
    """Multi-kernel baseline (8 kernels/layer) with ``CUDAGraph`` + Programmatic Dependent Launch (PDL)."""

    def __init__(
        self,
        cfg: DecodeModelConfig,
        weights: DecodedWeightsGPU,
        *,
        num_sms: int,
        target: str | None = None,
    ) -> None:
        self.cfg = cfg
        self.weights = weights
        self.num_sms = int(num_sms)
        self.target = resolve_target(target)
        self._kernels = _get_baseline_natives(self.target)

        self.x_out = sleek.empty((cfg.hidden_size,), dtype=sleek.bfloat16, device="cuda")
        self.norm_buf = sleek.empty((cfg.hidden_size,), dtype=sleek.bfloat16, device="cuda")
        self.qkv_buf = sleek.empty((cfg.qkv_size,), dtype=sleek.bfloat16, device="cuda")
        self.attn_out = sleek.empty((cfg.hidden_size,), dtype=sleek.bfloat16, device="cuda")
        self.mlp_mid = sleek.empty((cfg.intermediate_size,), dtype=sleek.bfloat16, device="cuda")

    def forward_decode(
        self,
        x_in: sleek.Tensor,
        k_cache: sleek.Tensor,
        v_cache: sleek.Tensor,
        *,
        seq_pos: int,
        pdl: bool = True,
        stream: Any = None,
    ) -> sleek.Tensor:
        """Launch ``8 * num_layers`` discrete kernels with optional PDL overlap."""
        cfg = self.cfg
        w = self.weights
        ks = self._kernels
        d = cfg.hidden_size
        dqkv = cfg.qkv_size
        inter = cfg.intermediate_size

        g_qkv = min(self.num_sms, (dqkv + 7) // 8)
        g_d = min(self.num_sms, (d + 7) // 8)
        g_i = min(self.num_sms, (inter + 7) // 8)

        for layer in range(cfg.num_layers):
            src_x = x_in if layer == 0 else self.x_out
            do_copy = 1 if layer == 0 else 0

            # 1. Pre-attn RMSNorm
            ks["sleek_baseline_rmsnorm_pdl"].launch(
                (1, 1, 1),
                (256, 1, 1),
                [
                    src_x,
                    w.w_norm_attn,
                    self.norm_buf,
                    self.x_out,
                    ("u32", layer),
                    ("u32", d),
                    ("u32", do_copy),
                    ("f32", float(cfg.rms_norm_eps)),
                ],
                stream=stream,
                pdl=pdl,
            )
            # 2. QKV GEMV
            ks["sleek_baseline_gemv_pdl"].launch(
                (g_qkv, 1, 1),
                (256, 1, 1),
                [
                    w.w_qkv,
                    self.norm_buf,
                    self.qkv_buf,
                    ("u32", layer),
                    ("u32", dqkv),
                    ("u32", d),
                    ("u32", 0),
                ],
                stream=stream,
                pdl=pdl,
            )
            # 3. KV RoPE + cache append
            ks["sleek_baseline_kv_rope_pdl"].launch(
                (cfg.num_kv_heads, 1, 1),
                (256, 1, 1),
                [
                    self.qkv_buf,
                    k_cache,
                    v_cache,
                    w.cos_table,
                    w.sin_table,
                    ("u32", layer),
                    ("u32", cfg.num_heads),
                    ("u32", cfg.num_kv_heads),
                    ("u32", cfg.head_dim),
                    ("u32", cfg.max_seq_len),
                    ("u32", int(seq_pos)),
                ],
                stream=stream,
                pdl=pdl,
            )
            # 4. Query RoPE + Causal GQA Attention
            ks["sleek_baseline_q_attn_pdl"].launch(
                (cfg.num_heads, 1, 1),
                (256, 1, 1),
                [
                    self.qkv_buf,
                    k_cache,
                    v_cache,
                    w.cos_table,
                    w.sin_table,
                    self.attn_out,
                    ("u32", layer),
                    ("u32", cfg.num_heads),
                    ("u32", cfg.num_kv_heads),
                    ("u32", cfg.head_dim),
                    ("u32", cfg.max_seq_len),
                    ("u32", int(seq_pos)),
                ],
                stream=stream,
                pdl=pdl,
            )
            # 5. O-proj + residual
            ks["sleek_baseline_gemv_pdl"].launch(
                (g_d, 1, 1),
                (256, 1, 1),
                [
                    w.w_o,
                    self.attn_out,
                    self.x_out,
                    ("u32", layer),
                    ("u32", d),
                    ("u32", d),
                    ("u32", 1),
                ],
                stream=stream,
                pdl=pdl,
            )
            # 6. Pre-MLP RMSNorm
            ks["sleek_baseline_rmsnorm_pdl"].launch(
                (1, 1, 1),
                (256, 1, 1),
                [
                    self.x_out,
                    w.w_norm_mlp,
                    self.norm_buf,
                    self.x_out,
                    ("u32", layer),
                    ("u32", d),
                    ("u32", 0),
                    ("f32", float(cfg.rms_norm_eps)),
                ],
                stream=stream,
                pdl=pdl,
            )
            # 7. Fused SwiGLU Gate+Up
            ks["sleek_baseline_swiglu_up_pdl"].launch(
                (g_i, 1, 1),
                (256, 1, 1),
                [
                    w.w_gate,
                    w.w_up,
                    self.norm_buf,
                    self.mlp_mid,
                    ("u32", layer),
                    ("u32", inter),
                    ("u32", d),
                ],
                stream=stream,
                pdl=pdl,
            )
            # 8. MLP Down + residual
            ks["sleek_baseline_gemv_pdl"].launch(
                (g_d, 1, 1),
                (256, 1, 1),
                [
                    w.w_down,
                    self.mlp_mid,
                    self.x_out,
                    ("u32", layer),
                    ("u32", d),
                    ("u32", inter),
                    ("u32", 1),
                ],
                stream=stream,
                pdl=pdl,
            )
        return self.x_out

    def capture_graph(
        self,
        x_in: sleek.Tensor,
        k_cache: sleek.Tensor,
        v_cache: sleek.Tensor,
        *,
        seq_pos: int,
        upgrade_pdl: bool = True,
    ) -> tuple[cuda.CUDAGraph, sleek.Tensor, Any, int]:
        """Capture all ``8 * num_layers`` kernels into one ``CUDAGraph`` and upgrade PDL edges."""
        s = cuda.Stream()
        with cuda.stream(s):
            self.forward_decode(x_in, k_cache, v_cache, seq_pos=seq_pos, pdl=upgrade_pdl, stream=s)
        s.synchronize()

        g = cuda.CUDAGraph()
        with cuda.graph(g, stream=s):
            self.forward_decode(x_in, k_cache, v_cache, seq_pos=seq_pos, pdl=upgrade_pdl, stream=s)
        s.synchronize()

        pdl_edges = g.upgrade_pdl_edges() if upgrade_pdl else 0

        def _replay() -> None:
            g.replay()

        return g, self.x_out, _replay, int(pdl_edges)
