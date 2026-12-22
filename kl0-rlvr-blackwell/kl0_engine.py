# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Unified Zero-PyTorch Single-Engine KL=0 RLVR Runner on Blackwell.

Architectural guarantees (answering Thinking Machines Lab's Dec 14, 2026 KL0 launch natively):
  1. **Zero-Copy Shared Weight Slab (``0 us`` Colocated Weight Refit):** Rollout generation and
     policy-gradient training view the EXACT same contiguous ``sleek.arena.Arena`` parameter slab
     (in-place optimizer updates reflect instantaneously with zero NCCL M2N / memcpy refit).
  2. **Batch-Invariant Pure-PTX 8.8 Forward Kernels:** Both rollout and trainer invoke the exact
     same fixed-``tile_m=16, split_k=1`` BF16 GEMM (``sleek.splitk``), fixed 8-warp CTA-per-row
     RMSNorm, per-token RoPE, fixed-order causal online-softmax attention, SwiGLU, and chunked
     online-LSE logprob kernel (``rl_loss_ptx.py``) -> bit-for-bit identical log-probs across
     varying batch sizes (``B = 1, 3, 7, 16``), yielding exact ``KL(pi_rollout || pi_train) == 0.0``.
  3. **Optional CUDA 13.5 ``GreenContext`` SM Partitioning:** Spatially isolates colocated rollout
     vs. reference-logprob / trainer execution using ``sleek.cuda.split_sms(..., workqueue_balanced=True)``
     or dual-die ``sleek.cuda.partition_by_locality(...)`` + ``sleek.cuda.fork_join(...)``, remaining
     100% ``CUDAGraph``-capturable with zero work-queue head-of-line blocking.
"""
from __future__ import annotations

import functools
import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
import sleek
import sleek.arena as sarena
import sleek.cuda as scuda
import sleek.models as smodels
import sleek_ptx
from oracle import (
    RLConfig,
    batch_invariant_bf16_causal_attn_np,
    batch_invariant_bf16_linear_np,
    batch_invariant_bf16_rms_norm_np,
    batch_invariant_bf16_rope_np,
    batch_invariant_bf16_swiglu_np,
    compute_group_advantages_f64,
    extract_logprobs_chunked_bf16_np,
    linear_rl_loss_bwd_f64,
    linear_rl_loss_fwd_f64,
)
from rl_loss_ptx import (
    ChunkedRLLossWorkspace,
    _get_batch_invariant_gemm_kernel,
    _launch_bi_gemm_bf16,
    compile_rl_loss_kernels,
    get_rl_loss_kernels,
)
from sleek.ptx import (
    NativeKernel,
    compile_ptx_to_cubin,
    emit_warp_reduce_sum,
    f32_hex,
    get_native_kernel,
    resolve_stream,
    resolve_target,
)
from sleek.quant import bf16_u16_to_f32, f32_to_bf16_u16, lowbias32_np
from sleek.splitk import splitk_bf16_gemm_ptx

__all__ = [
    "GreenContextPlan",
    "GreenContextScheduler",
    "KL0Engine",
    "KL0ModelConfig",
    "RLVRStepRecord",
    "RolloutBatch",
    "SharedWeightSlab",
    "compile_kl0_engine_kernels",
    "kl0_adamw_step_bf16_ptx",
    "kl0_causal_attn_bf16_ptx",
    "kl0_embed_gather_bf16_ptx",
    "kl0_residual_add_bf16_ptx",
    "kl0_rms_norm_bf16_ptx",
    "kl0_rope_bf16_ptx",
    "kl0_swiglu_bf16_ptx",
    "verifiable_parity_reward_fn",
]

_LOG2E_HEX = f32_hex(1.0 / math.log(2.0))
_CLAMP_NEG88_HEX = f32_hex(-88.0)
_CLAMP_POS88_HEX = f32_hex(88.0)
_ONE_HEX = "0f3F800000"
_ZERO_HEX = "0f00000000"


# ---------------------------------------------------------------------------
# 1. Pure-PTX 8.8 Zero-Spill Batch-Invariant Engine Kernels (sm_120a/100f/103f)
# ---------------------------------------------------------------------------


def kl0_embed_gather_bf16_ptx(target: str) -> tuple[str, str]:
    """Per-token BF16 embedding gather ``out[t, d] = table[ids[t], d]`` (0-bit batch-invariant)."""
    kname = "sleek_kl0_embed_gather_bf16"
    ptx = f"""
.version 8.8
.target {target}
.address_size 64

.visible .entry {kname}(
    .param .u64 p_ids,
    .param .u64 p_table,
    .param .u64 p_out,
    .param .u32 p_tokens,
    .param .u32 p_hidden
)
.maxntid 256, 1, 1
{{
    .reg .pred %p_ok;
    .reg .b16 %h0;
    .reg .u32 %r_t, %r_d, %r_tok, %r_hid, %r_id;
    .reg .u64 %rd_ids, %rd_tbl, %rd_out, %rd_src, %rd_dst, %rd_off;

    mov.u32 %r_t, %ctaid.x;
    mov.u32 %r_d, %tid.x;
    ld.param.u32 %r_tok, [p_tokens];
    setp.ge.u32 %p_ok, %r_t, %r_tok;
    @%p_ok bra EXIT;

    ld.param.u64 %rd_ids, [p_ids];
    ld.param.u64 %rd_tbl, [p_table];
    ld.param.u64 %rd_out, [p_out];
    ld.param.u32 %r_hid, [p_hidden];

    mul.wide.u32 %rd_off, %r_t, 4;
    add.u64 %rd_ids, %rd_ids, %rd_off;
    ld.global.u32 %r_id, [%rd_ids];

    mul.wide.u32 %rd_src, %r_id, %r_hid;
    shl.b64 %rd_src, %rd_src, 1;
    add.u64 %rd_src, %rd_tbl, %rd_src;

    mul.wide.u32 %rd_dst, %r_t, %r_hid;
    shl.b64 %rd_dst, %rd_dst, 1;
    add.u64 %rd_dst, %rd_out, %rd_dst;

LOOP_D:
    setp.ge.u32 %p_ok, %r_d, %r_hid;
    @%p_ok bra EXIT;
    mul.wide.u32 %rd_off, %r_d, 2;
    add.u64 %rd_ids, %rd_src, %rd_off;
    ld.global.u16 %h0, [%rd_ids];
    add.u64 %rd_ids, %rd_dst, %rd_off;
    st.global.u16 [%rd_ids], %h0;
    add.u32 %r_d, %r_d, 256;
    bra LOOP_D;
EXIT:
    ret;
}}
"""
    return kname, ptx.strip() + "\n"


def kl0_rms_norm_bf16_ptx(target: str) -> tuple[str, str]:
    """Fixed 8-warp CTA-per-row BF16 RMSNorm (0-bit batch-invariant across B=1,3,7,16)."""
    kname = "sleek_kl0_rms_norm_bf16"
    lines: list[str] = [
        ".version 8.8",
        f".target {target}",
        ".address_size 64",
        "",
        f".visible .entry {kname}(",
        "    .param .u64 p_x,",
        "    .param .u64 p_w,",
        "    .param .u64 p_out,",
        "    .param .u32 p_rows,",
        "    .param .u32 p_cols,",
        "    .param .f32 p_eps",
        ")",
        ".maxntid 256, 1, 1",
        "{",
        "    .shared .align 4 .f32 sm_s[8];",
        "    .reg .pred %p_ok, %p_l0;",
        "    .reg .b16 %h0, %h1;",
        "    .reg .u32 %r_tid, %r_row, %lane, %warp, %rows, %cols, %c;",
        "    .reg .u64 %rd_x, %rd_w, %rd_o, %row_x, %row_o, %tmp_rd0;",
        "    .reg .f32 %eps, %sq, %vx, %vw, %sh, %inv_rms, %cols_f;",
        "",
        "    mov.u32 %r_tid, %tid.x;",
        "    mov.u32 %r_row, %ctaid.x;",
        "    ld.param.u32 %rows, [p_rows];",
        "    setp.ge.u32 %p_ok, %r_row, %rows;",
        "    @%p_ok bra EXIT;",
        "",
        "    and.b32 %lane, %r_tid, 31;",
        "    shr.u32 %warp, %r_tid, 5;",
        "    ld.param.u64 %rd_x, [p_x];",
        "    ld.param.u64 %rd_w, [p_w];",
        "    ld.param.u64 %rd_o, [p_out];",
        "    ld.param.u32 %cols, [p_cols];",
        "    ld.param.f32 %eps, [p_eps];",
        "",
        "    mul.wide.u32 %tmp_rd0, %r_row, %cols;",
        "    shl.b64 %tmp_rd0, %tmp_rd0, 1;",
        "    add.u64 %row_x, %rd_x, %tmp_rd0;",
        "    add.u64 %row_o, %rd_o, %tmp_rd0;",
        "",
        f"    mov.f32 %sq, {_ZERO_HEX};",
        "    mov.u32 %c, %r_tid;",
        "LOOP_SQ:",
        "    setp.ge.u32 %p_ok, %c, %cols;",
        "    @%p_ok bra DONE_SQ;",
        "    mul.wide.u32 %tmp_rd0, %c, 2;",
        "    add.u64 %tmp_rd0, %row_x, %tmp_rd0;",
        "    ld.global.u16 %h0, [%tmp_rd0];",
        "    cvt.f32.bf16 %vx, %h0;",
        "    fma.rn.f32 %sq, %vx, %vx, %sq;",
        "    add.u32 %c, %c, 256;",
        "    bra LOOP_SQ;",
        "DONE_SQ:",
    ]
    lines.extend(emit_warp_reduce_sum("%sq", "%sh"))
    lines.extend(
        [
            "    setp.eq.u32 %p_l0, %lane, 0;",
            "    @!%p_l0 bra AFTER_S;",
            "    mul.wide.u32 %tmp_rd0, %warp, 4;",
            "    mov.u64 %rd_x, sm_s;",
            "    add.u64 %rd_x, %rd_x, %tmp_rd0;",
            "    st.shared.f32 [%rd_x], %sq;",
            "AFTER_S:",
            "    bar.sync 0;",
            "    ld.shared.f32 %sq, [sm_s+0];",
        ]
    )
    for w_i in range(1, 8):
        lines.extend(
            [
                f"    ld.shared.f32 %sh, [sm_s+{w_i * 4}];",
                "    add.f32 %sq, %sq, %sh;",
            ]
        )
    lines.extend(
        [
            "    cvt.rn.f32.u32 %cols_f, %cols;",
            "    div.rn.f32 %sq, %sq, %cols_f;",
            "    add.f32 %sq, %sq, %eps;",
            "    sqrt.rn.f32 %sq, %sq;",
            f"    div.rn.f32 %inv_rms, {_ONE_HEX}, %sq;",
            "    mov.u32 %c, %r_tid;",
            "LOOP_OUT:",
            "    setp.ge.u32 %p_ok, %c, %cols;",
            "    @%p_ok bra EXIT;",
            "    mul.wide.u32 %tmp_rd0, %c, 2;",
            "    add.u64 %rd_x, %row_x, %tmp_rd0;",
            "    ld.global.u16 %h0, [%rd_x];",
            "    cvt.f32.bf16 %vx, %h0;",
            "    add.u64 %rd_x, %rd_w, %tmp_rd0;",
            "    ld.global.u16 %h1, [%rd_x];",
            "    cvt.f32.bf16 %vw, %h1;",
            "    mul.f32 %vx, %vx, %inv_rms;",
            "    mul.f32 %vx, %vx, %vw;",
            "    cvt.rn.bf16.f32 %h0, %vx;",
            "    add.u64 %rd_x, %row_o, %tmp_rd0;",
            "    st.global.u16 [%rd_x], %h0;",
            "    add.u32 %c, %c, 256;",
            "    bra LOOP_OUT;",
            "EXIT:",
            "    ret;",
            "}",
            "",
        ]
    )
    return kname, "\n".join(lines)


def kl0_rope_bf16_ptx(target: str) -> tuple[str, str]:
    """Per-token interleaved BF16 RoPE ``x[B, S, H, D]`` using FP32 ``cos/sin[S, D/2]`` (0-bit batch-invariant)."""
    kname = "sleek_kl0_rope_bf16"
    ptx = f"""
.version 8.8
.target {target}
.address_size 64

.visible .entry {kname}(
    .param .u64 p_x,
    .param .u64 p_cos,
    .param .u64 p_sin,
    .param .u64 p_out,
    .param .u32 p_total_rows,
    .param .u32 p_seq_len,
    .param .u32 p_n_heads,
    .param .u32 p_head_dim
)
.maxntid 256, 1, 1
{{
    .reg .pred %p_ok;
    .reg .b16 %he, %ho;
    .reg .u32 %r_row, %r_tid, %r_tot, %r_s, %r_nh, %r_hd, %r_half, %r_pos, %r_h, %r_p, %r_i0, %r_i1, %r_tmp;
    .reg .u64 %rd_x, %rd_c, %rd_sn, %rd_o, %rd_row, %rd_cs, %rd_off;
    .reg .f32 %xe, %xo, %cv, %sv, %ye, %yo, %tmpf;

    mov.u32 %r_row, %ctaid.x;
    mov.u32 %r_tid, %tid.x;
    ld.param.u32 %r_tot, [p_total_rows];
    setp.ge.u32 %p_ok, %r_row, %r_tot;
    @%p_ok bra EXIT;

    ld.param.u64 %rd_x, [p_x];
    ld.param.u64 %rd_c, [p_cos];
    ld.param.u64 %rd_sn, [p_sin];
    ld.param.u64 %rd_o, [p_out];
    ld.param.u32 %r_s, [p_seq_len];
    ld.param.u32 %r_nh, [p_n_heads];
    ld.param.u32 %r_hd, [p_head_dim];
    shr.u32 %r_half, %r_hd, 1;

    // r_row indexes (b, s, h): seq pos = (r_row / n_heads) % seq_len
    div.u32 %r_tmp, %r_row, %r_nh;
    rem.u32 %r_pos, %r_tmp, %r_s;

    mul.wide.u32 %rd_row, %r_row, %r_hd;
    shl.b64 %rd_row, %rd_row, 1;
    add.u64 %rd_x, %rd_x, %rd_row;
    add.u64 %rd_o, %rd_o, %rd_row;

    mul.wide.u32 %rd_cs, %r_pos, %r_half;
    shl.b64 %rd_cs, %rd_cs, 2;
    add.u64 %rd_c, %rd_c, %rd_cs;
    add.u64 %rd_sn, %rd_sn, %rd_cs;

    mov.u32 %r_p, %r_tid;
LOOP_P:
    setp.ge.u32 %p_ok, %r_p, %r_half;
    @%p_ok bra EXIT;
    shl.b32 %r_i0, %r_p, 1;
    add.u32 %r_i1, %r_i0, 1;
    mul.wide.u32 %rd_off, %r_i0, 2;
    add.u64 %rd_row, %rd_x, %rd_off;
    ld.global.u16 %he, [%rd_row];
    ld.global.u16 %ho, [%rd_row+2];
    cvt.f32.bf16 %xe, %he;
    cvt.f32.bf16 %xo, %ho;
    mul.wide.u32 %rd_cs, %r_p, 4;
    add.u64 %rd_row, %rd_c, %rd_cs;
    ld.global.f32 %cv, [%rd_row];
    add.u64 %rd_row, %rd_sn, %rd_cs;
    ld.global.f32 %sv, [%rd_row];
    mul.f32 %tmpf, %sv, %xo;
    neg.f32 %tmpf, %tmpf;
    fma.rn.f32 %ye, %cv, %xe, %tmpf;
    mul.f32 %tmpf, %cv, %xo;
    fma.rn.f32 %yo, %sv, %xe, %tmpf;
    cvt.rn.bf16.f32 %he, %ye;
    cvt.rn.bf16.f32 %ho, %yo;
    add.u64 %rd_row, %rd_o, %rd_off;
    st.global.u16 [%rd_row], %he;
    st.global.u16 [%rd_row+2], %ho;
    add.u32 %r_p, %r_p, 256;
    bra LOOP_P;
EXIT:
    ret;
}}
"""
    return kname, ptx.strip() + "\n"


def kl0_causal_attn_bf16_ptx(target: str) -> tuple[str, str]:
    """Batch-invariant causal online-softmax attention (1 CTA per (b, q_pos, head_q), fixed k=0..q_pos order)."""
    kname = "sleek_kl0_causal_attn_bf16"
    lines: list[str] = [
        ".version 8.8",
        f".target {target}",
        ".address_size 64",
        "",
        f".visible .entry {kname}(",
        "    .param .u64 p_q,",
        "    .param .u64 p_k,",
        "    .param .u64 p_v,",
        "    .param .u64 p_out,",
        "    .param .u32 p_batch,",
        "    .param .u32 p_seq,",
        "    .param .u32 p_hq,",
        "    .param .u32 p_hkv,",
        "    .param .u32 p_hd,",
        "    .param .f32 p_scale",
        ")",
        ".maxntid 128, 1, 1",
        "{",
        "    .shared .align 4 .f32 sm_dot[4];",
        "    .reg .pred %p_ok, %p_in, %p_l0, %p_first;",
        "    .reg .b16 %h0;",
        "    .reg .u32 %r_tid, %lane, %warp, %r_b, %r_tq, %r_hq_i, %r_kvi, %r_gqa;",
        "    .reg .u32 %r_B, %r_S, %r_HQ, %r_HKV, %r_HD, %r_tk, %r_tmp;",
        "    .reg .u64 %rd_q, %rd_k, %rd_v, %rd_o, %rd_qp, %rd_kp, %rd_vp, %rd_op, %rd_off;",
        "    .reg .f32 %scale, %qv, %kv, %vv, %dot, %sh, %sc, %m_cur, %m_new, %s_cur, %ea, %eb, %acc, %tmpf;",
        "",
        "    mov.u32 %r_tid, %tid.x;",
        "    mov.u32 %r_tq, %ctaid.x;",
        "    mov.u32 %r_hq_i, %ctaid.y;",
        "    mov.u32 %r_b, %ctaid.z;",
        "    ld.param.u32 %r_B, [p_batch];",
        "    ld.param.u32 %r_S, [p_seq];",
        "    ld.param.u32 %r_HQ, [p_hq];",
        "    ld.param.u32 %r_HKV, [p_hkv];",
        "    ld.param.u32 %r_HD, [p_hd];",
        "    ld.param.f32 %scale, [p_scale];",
        "    setp.ge.u32 %p_ok, %r_b, %r_B;",
        "    @%p_ok bra EXIT;",
        "    setp.ge.u32 %p_ok, %r_tq, %r_S;",
        "    @%p_ok bra EXIT;",
        "    setp.ge.u32 %p_ok, %r_hq_i, %r_HQ;",
        "    @%p_ok bra EXIT;",
        "",
        "    and.b32 %lane, %r_tid, 31;",
        "    shr.u32 %warp, %r_tid, 5;",
        "    div.u32 %r_gqa, %r_HQ, %r_HKV;",
        "    div.u32 %r_kvi, %r_hq_i, %r_gqa;",
        "    setp.lt.u32 %p_in, %r_tid, %r_HD;",
        "",
        "    ld.param.u64 %rd_q, [p_q];",
        "    ld.param.u64 %rd_k, [p_k];",
        "    ld.param.u64 %rd_v, [p_v];",
        "    ld.param.u64 %rd_o, [p_out];",
        "",
        "    // q/o layout: [B, S, HQ, HD]",
        "    mad.lo.u32 %r_tmp, %r_b, %r_S, %r_tq;",
        "    mad.lo.u32 %r_tmp, %r_tmp, %r_HQ, %r_hq_i;",
        "    mul.wide.u32 %rd_off, %r_tmp, %r_HD;",
        "    shl.b64 %rd_off, %rd_off, 1;",
        "    add.u64 %rd_qp, %rd_q, %rd_off;",
        "    add.u64 %rd_op, %rd_o, %rd_off;",
        "",
        f"    mov.f32 %qv, {_ZERO_HEX};",
        "    @!%p_in bra Q_LOADED;",
        "    mul.wide.u32 %rd_off, %r_tid, 2;",
        "    add.u64 %rd_qp, %rd_qp, %rd_off;",
        "    ld.global.u16 %h0, [%rd_qp];",
        "    cvt.f32.bf16 %qv, %h0;",
        "Q_LOADED:",
        f"    mov.f32 %m_cur, {_ZERO_HEX};",
        f"    mov.f32 %s_cur, {_ZERO_HEX};",
        f"    mov.f32 %acc, {_ZERO_HEX};",
        "    mov.u32 %r_tk, 0;",
        "LOOP_TK:",
        "    setp.gt.u32 %p_ok, %r_tk, %r_tq;",
        "    @%p_ok bra DONE_TK;",
        "    // k/v layout: [B, S, HKV, HD]",
        "    mad.lo.u32 %r_tmp, %r_b, %r_S, %r_tk;",
        "    mad.lo.u32 %r_tmp, %r_tmp, %r_HKV, %r_kvi;",
        "    mul.wide.u32 %rd_off, %r_tmp, %r_HD;",
        "    shl.b64 %rd_off, %rd_off, 1;",
        "    add.u64 %rd_kp, %rd_k, %rd_off;",
        "    add.u64 %rd_vp, %rd_v, %rd_off;",
        f"    mov.f32 %kv, {_ZERO_HEX};",
        f"    mov.f32 %vv, {_ZERO_HEX};",
        "    @!%p_in bra KV_LOADED;",
        "    mul.wide.u32 %rd_off, %r_tid, 2;",
        "    add.u64 %rd_kp, %rd_kp, %rd_off;",
        "    ld.global.u16 %h0, [%rd_kp];",
        "    cvt.f32.bf16 %kv, %h0;",
        "    add.u64 %rd_vp, %rd_vp, %rd_off;",
        "    ld.global.u16 %h0, [%rd_vp];",
        "    cvt.f32.bf16 %vv, %h0;",
        "KV_LOADED:",
        "    mul.f32 %dot, %qv, %kv;",
    ]
    lines.extend(emit_warp_reduce_sum("%dot", "%sh"))
    lines.extend(
        [
            "    setp.eq.u32 %p_l0, %lane, 0;",
            "    @!%p_l0 bra AFTER_DOT_ST;",
            "    mul.wide.u32 %rd_off, %warp, 4;",
            "    mov.u64 %rd_kp, sm_dot;",
            "    add.u64 %rd_kp, %rd_kp, %rd_off;",
            "    st.shared.f32 [%rd_kp], %dot;",
            "AFTER_DOT_ST:",
            "    bar.sync 0;",
            "    ld.shared.f32 %dot, [sm_dot+0];",
            "    ld.shared.f32 %sh, [sm_dot+4];",
            "    add.f32 %dot, %dot, %sh;",
            "    ld.shared.f32 %sh, [sm_dot+8];",
            "    add.f32 %dot, %dot, %sh;",
            "    ld.shared.f32 %sh, [sm_dot+12];",
            "    add.f32 %dot, %dot, %sh;",
            "    mul.f32 %sc, %dot, %scale;",
            f"    setp.le.f32 %p_first, %s_cur, {_ZERO_HEX};",
            "    @!%p_first bra ONLINE_UPD;",
            "    mov.f32 %m_cur, %sc;",
            f"    mov.f32 %s_cur, {_ONE_HEX};",
            "    mov.f32 %acc, %vv;",
            "    bra NEXT_TK;",
            "ONLINE_UPD:",
            "    max.f32 %m_new, %m_cur, %sc;",
            "    sub.f32 %tmpf, %m_cur, %m_new;",
            f"    max.f32 %tmpf, %tmpf, {_CLAMP_NEG88_HEX};",
            f"    mul.f32 %tmpf, %tmpf, {_LOG2E_HEX};",
            "    ex2.approx.f32 %ea, %tmpf;",
            "    sub.f32 %tmpf, %sc, %m_new;",
            f"    max.f32 %tmpf, %tmpf, {_CLAMP_NEG88_HEX};",
            f"    mul.f32 %tmpf, %tmpf, {_LOG2E_HEX};",
            "    ex2.approx.f32 %eb, %tmpf;",
            "    mul.f32 %acc, %acc, %ea;",
            "    fma.rn.f32 %acc, %vv, %eb, %acc;",
            "    fma.rn.f32 %s_cur, %s_cur, %ea, %eb;",
            "    mov.f32 %m_cur, %m_new;",
            "NEXT_TK:",
            "    bar.sync 0;",
            "    add.u32 %r_tk, %r_tk, 1;",
            "    bra LOOP_TK;",
            "DONE_TK:",
            "    @!%p_in bra EXIT;",
            "    div.rn.f32 %acc, %acc, %s_cur;",
            "    cvt.rn.bf16.f32 %h0, %acc;",
            "    mul.wide.u32 %rd_off, %r_tid, 2;",
            "    add.u64 %rd_op, %rd_op, %rd_off;",
            "    st.global.u16 [%rd_op], %h0;",
            "EXIT:",
            "    ret;",
            "}",
            "",
        ]
    )
    return kname, "\n".join(lines)


def kl0_swiglu_bf16_ptx(target: str) -> tuple[str, str]:
    """Elementwise BF16 SwiGLU ``out = silu(gate) * up`` (0-bit batch-invariant)."""
    kname = "sleek_kl0_swiglu_bf16"
    ptx = f"""
.version 8.8
.target {target}
.address_size 64

.visible .entry {kname}(
    .param .u64 p_gate,
    .param .u64 p_up,
    .param .u64 p_out,
    .param .u32 p_n
)
.maxntid 256, 1, 1
{{
    .reg .pred %p_ok;
    .reg .b16 %h0, %h1;
    .reg .u32 %r_bx, %r_tx, %r_i, %r_n;
    .reg .u64 %rd_g, %rd_u, %rd_o, %rd_off;
    .reg .f32 %g, %u, %ng, %ex, %sig, %y;

    mov.u32 %r_bx, %ctaid.x;
    mov.u32 %r_tx, %tid.x;
    mad.lo.u32 %r_i, %r_bx, 256, %r_tx;
    ld.param.u32 %r_n, [p_n];
    setp.ge.u32 %p_ok, %r_i, %r_n;
    @%p_ok bra EXIT;

    ld.param.u64 %rd_g, [p_gate];
    ld.param.u64 %rd_u, [p_up];
    ld.param.u64 %rd_o, [p_out];
    mul.wide.u32 %rd_off, %r_i, 2;
    add.u64 %rd_g, %rd_g, %rd_off;
    add.u64 %rd_u, %rd_u, %rd_off;
    add.u64 %rd_o, %rd_o, %rd_off;
    ld.global.u16 %h0, [%rd_g];
    ld.global.u16 %h1, [%rd_u];
    cvt.f32.bf16 %g, %h0;
    cvt.f32.bf16 %u, %h1;
    neg.f32 %ng, %g;
    max.f32 %ng, %ng, {_CLAMP_NEG88_HEX};
    min.f32 %ng, %ng, {_CLAMP_POS88_HEX};
    mul.f32 %ng, %ng, {_LOG2E_HEX};
    ex2.approx.f32 %ex, %ng;
    add.f32 %ex, %ex, {_ONE_HEX};
    div.rn.f32 %sig, {_ONE_HEX}, %ex;
    mul.f32 %y, %g, %sig;
    mul.f32 %y, %y, %u;
    cvt.rn.bf16.f32 %h0, %y;
    st.global.u16 [%rd_o], %h0;
EXIT:
    ret;
}}
"""
    return kname, ptx.strip() + "\n"


def kl0_residual_add_bf16_ptx(target: str) -> tuple[str, str]:
    """Elementwise BF16 residual add ``out = a + b`` (0-bit batch-invariant)."""
    kname = "sleek_kl0_residual_add_bf16"
    ptx = f"""
.version 8.8
.target {target}
.address_size 64

.visible .entry {kname}(
    .param .u64 p_a,
    .param .u64 p_b,
    .param .u64 p_out,
    .param .u32 p_n
)
.maxntid 256, 1, 1
{{
    .reg .pred %p_ok;
    .reg .b16 %h0, %h1;
    .reg .u32 %r_bx, %r_tx, %r_i, %r_n;
    .reg .u64 %rd_a, %rd_b, %rd_o, %rd_off;
    .reg .f32 %va, %vb, %vy;

    mov.u32 %r_bx, %ctaid.x;
    mov.u32 %r_tx, %tid.x;
    mad.lo.u32 %r_i, %r_bx, 256, %r_tx;
    ld.param.u32 %r_n, [p_n];
    setp.ge.u32 %p_ok, %r_i, %r_n;
    @%p_ok bra EXIT;

    ld.param.u64 %rd_a, [p_a];
    ld.param.u64 %rd_b, [p_b];
    ld.param.u64 %rd_o, [p_out];
    mul.wide.u32 %rd_off, %r_i, 2;
    add.u64 %rd_a, %rd_a, %rd_off;
    add.u64 %rd_b, %rd_b, %rd_off;
    add.u64 %rd_o, %rd_o, %rd_off;
    ld.global.u16 %h0, [%rd_a];
    ld.global.u16 %h1, [%rd_b];
    cvt.f32.bf16 %va, %h0;
    cvt.f32.bf16 %vb, %h1;
    add.f32 %vy, %va, %vb;
    cvt.rn.bf16.f32 %h0, %vy;
    st.global.u16 [%rd_o], %h0;
EXIT:
    ret;
}}
"""
    return kname, ptx.strip() + "\n"


def kl0_adamw_step_bf16_ptx(target: str) -> tuple[str, str]:
    """In-place FP32-master-weight AdamW directly publishing BF16 weights into the shared policy slab (0 us refit!)."""
    kname = "sleek_kl0_adamw_step_bf16"
    ptx = f"""
.version 8.8
.target {target}
.address_size 64

.visible .entry {kname}(
    .param .u64 p_param_bf16,
    .param .u64 p_master_f32,
    .param .u64 p_grad_f32,
    .param .u64 p_m_f32,
    .param .u64 p_v_f32,
    .param .u32 p_n,
    .param .f32 p_lr,
    .param .f32 p_beta1,
    .param .f32 p_beta2,
    .param .f32 p_inv_bc1,
    .param .f32 p_inv_bc2,
    .param .f32 p_eps,
    .param .f32 p_wd
)
.maxntid 256, 1, 1
{{
    .reg .pred %p_ok;
    .reg .b16 %h0;
    .reg .u32 %r_bx, %r_tx, %r_i, %r_n;
    .reg .u64 %rd_bf, %rd_w, %rd_g, %rd_m, %rd_v, %rd_off4, %rd_off2;
    .reg .f32 %w, %g, %m, %v, %lr, %b1, %b2, %om_b1, %om_b2, %ib1, %ib2, %eps, %wd, %mhat, %vhat, %denom, %upd;

    mov.u32 %r_bx, %ctaid.x;
    mov.u32 %r_tx, %tid.x;
    mad.lo.u32 %r_i, %r_bx, 256, %r_tx;
    ld.param.u32 %r_n, [p_n];
    setp.ge.u32 %p_ok, %r_i, %r_n;
    @%p_ok bra EXIT;

    ld.param.u64 %rd_bf, [p_param_bf16];
    ld.param.u64 %rd_w, [p_master_f32];
    ld.param.u64 %rd_g, [p_grad_f32];
    ld.param.u64 %rd_m, [p_m_f32];
    ld.param.u64 %rd_v, [p_v_f32];
    ld.param.f32 %lr, [p_lr];
    ld.param.f32 %b1, [p_beta1];
    ld.param.f32 %b2, [p_beta2];
    ld.param.f32 %ib1, [p_inv_bc1];
    ld.param.f32 %ib2, [p_inv_bc2];
    ld.param.f32 %eps, [p_eps];
    ld.param.f32 %wd, [p_wd];

    mul.wide.u32 %rd_off4, %r_i, 4;
    mul.wide.u32 %rd_off2, %r_i, 2;
    add.u64 %rd_w, %rd_w, %rd_off4;
    add.u64 %rd_g, %rd_g, %rd_off4;
    add.u64 %rd_m, %rd_m, %rd_off4;
    add.u64 %rd_v, %rd_v, %rd_off4;
    add.u64 %rd_bf, %rd_bf, %rd_off2;

    ld.global.f32 %w, [%rd_w];
    ld.global.f32 %g, [%rd_g];
    ld.global.f32 %m, [%rd_m];
    ld.global.f32 %v, [%rd_v];

    sub.f32 %om_b1, {_ONE_HEX}, %b1;
    sub.f32 %om_b2, {_ONE_HEX}, %b2;
    mul.f32 %m, %m, %b1;
    fma.rn.f32 %m, %om_b1, %g, %m;
    mul.f32 %v, %v, %b2;
    mul.f32 %upd, %g, %g;
    fma.rn.f32 %v, %om_b2, %upd, %v;

    mul.f32 %mhat, %m, %ib1;
    mul.f32 %vhat, %v, %ib2;
    sqrt.rn.f32 %denom, %vhat;
    add.f32 %denom, %denom, %eps;
    div.rn.f32 %upd, %mhat, %denom;
    fma.rn.f32 %upd, %wd, %w, %upd;
    neg.f32 %upd, %upd;
    fma.rn.f32 %w, %lr, %upd, %w;

    st.global.f32 [%rd_m], %m;
    st.global.f32 [%rd_v], %v;
    st.global.f32 [%rd_w], %w;
    cvt.rn.bf16.f32 %h0, %w;
    st.global.u16 [%rd_bf], %h0;
EXIT:
    ret;
}}
"""
    return kname, ptx.strip() + "\n"


@functools.lru_cache(maxsize=64)
def _compile_engine_cached(kind: str, target: str) -> tuple[str, bytes, dict[str, int], str]:
    emitters: dict[str, Callable[[str], tuple[str, str]]] = {
        "embed_gather": kl0_embed_gather_bf16_ptx,
        "rms_norm": kl0_rms_norm_bf16_ptx,
        "rope": kl0_rope_bf16_ptx,
        "causal_attn": kl0_causal_attn_bf16_ptx,
        "swiglu": kl0_swiglu_bf16_ptx,
        "residual_add": kl0_residual_add_bf16_ptx,
        "adamw_step": kl0_adamw_step_bf16_ptx,
    }
    if kind == "bi_gemm_m16":
        ptx = splitk_bf16_gemm_ptx(target, tile_m=16, epilogue="direct_bf16")
        kname = "sleek_splitk_bf16_m16_direct_bf16"
    elif kind in emitters:
        kname, ptx = emitters[kind](target)
    else:
        raise ValueError(f"Unknown KL0 engine kernel kind: {kind!r}")
    cubin, stats = compile_ptx_to_cubin(ptx, target=target, allow_spill=False, lint=True)
    return kname, cubin, stats, ptx


def compile_kl0_engine_kernels(target: str = "sm_100f") -> list[dict[str, Any]]:
    """CPU static preflight compiling all KL0 engine + batch-invariant GEMM + RL loss PTX kernels."""
    records: list[dict[str, Any]] = []
    for kind in ("embed_gather", "rms_norm", "rope", "causal_attn", "swiglu", "residual_add", "adamw_step", "bi_gemm_m16"):
        kname, cubin, st, ptx = _compile_engine_cached(kind, target)
        reports = sleek_ptx.lint_text(ptx)
        verdict = sleek_ptx.verdict(reports)
        assert verdict in ("pass", "vacuous"), f"{kname} ({target}) failed fence_lint: {sleek_ptx.reasons(reports)}"
        assert int(st.get("stack_bytes", 0)) == 0, f"{kname} ({target}) spilled stack: {st}"
        assert int(st.get("spill_stores", 0)) == 0 and int(st.get("spill_loads", 0)) == 0, f"{kname} ({target}) spilled: {st}"
        records.append(
            {
                "name": kname,
                "kind": kind,
                "target": target,
                "regs": int(st.get("regs", 0)),
                "stack_bytes": int(st.get("stack_bytes", 0)),
                "spill_stores": int(st.get("spill_stores", 0)),
                "spill_loads": int(st.get("spill_loads", 0)),
                "smem_bytes": int(st.get("smem_bytes", 0)),
                "cubin_bytes": len(cubin),
                "fence_lint_verdict": verdict,
            }
        )
    records.extend(compile_rl_loss_kernels(target))
    return records


def _get_engine_kernels(target: str) -> dict[str, NativeKernel]:
    out: dict[str, NativeKernel] = {}
    for kind in ("embed_gather", "rms_norm", "rope", "causal_attn", "swiglu", "residual_add", "adamw_step"):
        kname, cubin, _, _ = _compile_engine_cached(kind, target)
        out[kind] = get_native_kernel("kl0_engine", (kind, target), kname, cubin)
    out["bi_gemm"] = _get_batch_invariant_gemm_kernel(target)
    return out


# ---------------------------------------------------------------------------
# 2. Model Configuration & Zero-Copy Shared Weight Slab (sleek.arena.Arena)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class KL0ModelConfig:
    """Compact/production decoder-only model configuration for KL=0 single-engine RLVR."""

    vocab_size: int = 256
    hidden_size: int = 64
    intermediate_size: int = 128
    num_hidden_layers: int = 2
    num_attention_heads: int = 4
    num_key_value_heads: int = 2
    head_dim: int = 16
    max_seq_len: int = 128
    rms_norm_eps: float = 1e-6
    rope_theta: float = 10000.0
    tie_word_embeddings: bool = False

    def __post_init__(self) -> None:
        if self.vocab_size <= 0 or (self.vocab_size % 16) != 0:
            raise ValueError(f"vocab_size must be positive and divisible by 16, got {self.vocab_size}")
        if self.hidden_size <= 0 or (self.hidden_size % 64) != 0:
            raise ValueError(f"hidden_size must be positive and divisible by 64, got {self.hidden_size}")
        if self.intermediate_size <= 0 or (self.intermediate_size % 64) != 0:
            raise ValueError(f"intermediate_size must be positive and divisible by 64, got {self.intermediate_size}")
        if self.num_hidden_layers <= 0:
            raise ValueError(f"num_hidden_layers must be > 0, got {self.num_hidden_layers}")
        if self.num_attention_heads % self.num_key_value_heads != 0:
            raise ValueError("num_attention_heads must be divisible by num_key_value_heads")
        if self.num_attention_heads * self.head_dim != self.hidden_size:
            raise ValueError("num_attention_heads * head_dim must equal hidden_size")
        if self.head_dim <= 0 or self.head_dim > 128 or (self.head_dim % 2) != 0:
            raise ValueError(f"head_dim must be even and in (0, 128], got {self.head_dim}")

    @property
    def kv_dim(self) -> int:
        return self.num_key_value_heads * self.head_dim

    @classmethod
    def mini(cls) -> KL0ModelConfig:
        """Fast verification preset (64-aligned for Blackwell Tensor Core Split-K GEMM)."""
        return cls(
            vocab_size=256,
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
            max_seq_len=128,
        )

    @classmethod
    def b200_1b(cls) -> KL0ModelConfig:
        """1B-class Llama/Qwen reasoning preset for Modal B200/B300 benchmarks."""
        return cls(
            vocab_size=128_256,
            hidden_size=2048,
            intermediate_size=5632,
            num_hidden_layers=16,
            num_attention_heads=32,
            num_key_value_heads=8,
            head_dim=64,
            max_seq_len=16_384,
        )

    @classmethod
    def b200_8b(cls) -> KL0ModelConfig:
        """8B-class Llama-3 reasoning preset for peak VRAM & GreenContext planning."""
        return cls(
            vocab_size=128_256,
            hidden_size=4096,
            intermediate_size=14_336,
            num_hidden_layers=32,
            num_attention_heads=32,
            num_key_value_heads=8,
            head_dim=128,
            max_seq_len=16_384,
        )

    def to_sleek_transformer_config(self) -> smodels.TransformerConfig:
        """Convert to a public ``sleek.models.TransformerConfig`` for ``CausalLM`` / ``ContinuousBatchEngine``."""
        return smodels.TransformerConfig(
            vocab_size=self.vocab_size,
            hidden_size=self.hidden_size,
            intermediate_size=self.intermediate_size,
            num_hidden_layers=self.num_hidden_layers,
            num_attention_heads=self.num_attention_heads,
            num_key_value_heads=self.num_key_value_heads,
            head_dim=self.head_dim,
            max_position_embeddings=self.max_seq_len,
            rms_norm_eps=self.rms_norm_eps,
            rope_theta=self.rope_theta,
            tie_word_embeddings=self.tie_word_embeddings,
        )

    def param_layout(self) -> sarena.Layout:
        """Build contiguous ``sleek.arena.Layout`` shared directly by rollout and trainer."""
        groups: list[tuple[str, list[tuple[str, tuple[int, ...]]]]] = [
            ("embed", [("embed_tokens", (self.vocab_size, self.hidden_size))]),
        ]
        for i in range(self.num_hidden_layers):
            p = f"layers.{i}"
            groups.append(
                (
                    f"layer_{i}",
                    [
                        (f"{p}.input_norm", (self.hidden_size,)),
                        (f"{p}.q_proj", (self.hidden_size, self.hidden_size)),
                        (f"{p}.k_proj", (self.kv_dim, self.hidden_size)),
                        (f"{p}.v_proj", (self.kv_dim, self.hidden_size)),
                        (f"{p}.o_proj", (self.hidden_size, self.hidden_size)),
                        (f"{p}.post_norm", (self.hidden_size,)),
                        (f"{p}.gate_proj", (self.intermediate_size, self.hidden_size)),
                        (f"{p}.up_proj", (self.intermediate_size, self.hidden_size)),
                        (f"{p}.down_proj", (self.hidden_size, self.intermediate_size)),
                    ],
                )
            )
        tail: list[tuple[str, tuple[int, ...]]] = [("final_norm", (self.hidden_size,))]
        aliases: dict[str, str] = {}
        if self.tie_word_embeddings:
            aliases["lm_head"] = "embed_tokens"
        else:
            tail.append(("lm_head", (self.vocab_size, self.hidden_size)))
        groups.append(("head", tail))
        return sarena.Layout(groups, align=64, aliases=aliases or None)


class SharedWeightSlab:
    """Single contiguous parameter slab shared zero-copy between rollout and trainer (``0 us`` weight refit!).

    Supports both:
      - ``device="cpu"``: contiguous NumPy ``uint16`` (raw BF16 bits) storage backed by ``sleek.arena.Layout``
        offsets + FP32 master weights & AdamW moments for exact deterministic CPU testing.
      - ``device="cuda"``: contiguous ``sleek.arena.Arena`` (``"w"`` BF16 shared slab + ``"master"``, ``"m"``,
        ``"v"`` FP32 optimizer states) with optional frozen ``ref_arena`` snapshot for Schulman ``k3`` KL.
    """

    def __init__(
        self,
        cfg: KL0ModelConfig,
        *,
        device: str = "cpu",
        seed: int = 42,
        with_ref_snapshot: bool = True,
        locality_domain: int | None = None,
    ) -> None:
        self.cfg = cfg
        self.device = str(device)
        self.layout = cfg.param_layout()
        canonical_names = [r.name for r in self.layout.regions]
        alias_names = [a for a in self.layout.aliases if a not in canonical_names]
        self.param_names: tuple[str, ...] = tuple(canonical_names + alias_names)
        self.refit_bytes_copied: int = 0
        self.refit_time_us: float = 0.0
        self.step_count: int = 0

        rng = np.random.default_rng(int(seed))
        init_f32: dict[str, np.ndarray] = {}
        scale_lin = 1.0 / math.sqrt(float(cfg.hidden_size))
        for reg in self.layout.regions:
            name = reg.name
            shape = reg.shape
            if name.endswith("_norm"):
                arr = np.ones(shape, dtype=np.float32)
            elif name in ("embed_tokens", "lm_head"):
                arr = (rng.normal(0.0, 0.08, size=shape)).astype(np.float32)
            else:
                arr = (rng.normal(0.0, scale_lin * 0.5, size=shape)).astype(np.float32)
            init_f32[name] = np.ascontiguousarray(arr)

        if self.device == "cpu":
            total_elems = int(self.layout.total)
            self._policy_bf16_storage = np.zeros((total_elems,), dtype=np.uint16)
            self._master_f32_storage = np.zeros((total_elems,), dtype=np.float32)
            self._m_f32_storage = np.zeros((total_elems,), dtype=np.float32)
            self._v_f32_storage = np.zeros((total_elems,), dtype=np.float32)
            self._ref_bf16_storage = np.zeros((total_elems,), dtype=np.uint16) if with_ref_snapshot else None

            self.policy_views: dict[str, np.ndarray] = {}
            self.master_views: dict[str, np.ndarray] = {}
            self.m_views: dict[str, np.ndarray] = {}
            self.v_views: dict[str, np.ndarray] = {}
            self.ref_views: dict[str, np.ndarray] = {}

            for name in self.param_names:
                reg = self.layout.region(name)
                off = int(reg.offset)
                shape = reg.shape
                n = int(math.prod(shape))
                w_v = self._policy_bf16_storage[off : off + n].reshape(shape)
                ms_v = self._master_f32_storage[off : off + n].reshape(shape)
                m_v = self._m_f32_storage[off : off + n].reshape(shape)
                v_v = self._v_f32_storage[off : off + n].reshape(shape)
                if name in init_f32:
                    ms_v[...] = init_f32[name]
                    w_v[...] = f32_to_bf16_u16(ms_v)
                self.policy_views[name] = w_v
                self.master_views[name] = ms_v
                self.m_views[name] = m_v
                self.v_views[name] = v_v
                if self._ref_bf16_storage is not None:
                    r_v = self._ref_bf16_storage[off : off + n].reshape(shape)
                    if name in init_f32:
                        r_v[...] = w_v
                    self.ref_views[name] = r_v

            # Rollout and trainer point to the EXACT same view dictionary & underlying contiguous storage!
            self.rollout_views = self.policy_views
            self.trainer_views = self.policy_views
            self.arena: sarena.Arena | None = None
            self.ref_arena: sarena.Arena | None = None
        elif self.device == "cuda":
            ar_kw: dict[str, Any] = {"device": "cuda"}
            if locality_domain is not None:
                ar_kw["locality_domain"] = int(locality_domain)
            self.arena = sarena.Arena(
                self.layout,
                {"w": sleek.bfloat16, "master": sleek.float32, "m": sleek.float32, "v": sleek.float32},
                **ar_kw,
            )
            self.arena.storage("m").fill_(0.0)
            self.arena.storage("v").fill_(0.0)
            w_views = self.arena.views("w")
            ms_views = self.arena.views("master")
            for reg in self.layout.regions:
                name = reg.name
                ms_views[name].copy_(sleek.from_numpy(init_f32[name]))
                u16 = f32_to_bf16_u16(init_f32[name])
                w_views[name].copy_(sleek.from_numpy(u16).view(sleek.bfloat16).reshape(init_f32[name].shape))
            self.policy_views = w_views
            self.master_views = ms_views
            self.m_views = self.arena.views("m")
            self.v_views = self.arena.views("v")
            self.rollout_views = w_views
            self.trainer_views = w_views
            if with_ref_snapshot:
                self.ref_arena = sarena.Arena(self.layout, {"w": sleek.bfloat16}, **ar_kw)
                self.ref_arena.storage("w").copy_(self.arena.storage("w"))
                self.ref_views = self.ref_arena.views("w")
            else:
                self.ref_arena = None
                self.ref_views = {}
        else:
            raise ValueError(f"Unsupported device {device!r}; expected 'cpu' or 'cuda'")

    @property
    def policy_slab_bytes(self) -> int:
        return int(self.layout.total) * 2

    def verify_zero_copy_sharing(self) -> dict[str, Any]:
        """Prove every rollout weight tensor aliases the exact trainer weight tensor (0 B refit, 0 us)."""
        checked = 0
        shared_all = True
        for name in self.param_names:
            rv = self.rollout_views[name]
            tv = self.trainer_views[name]
            if self.device == "cpu":
                same = (
                    isinstance(rv, np.ndarray)
                    and isinstance(tv, np.ndarray)
                    and np.shares_memory(rv, tv)
                    and rv.__array_interface__["data"][0] == tv.__array_interface__["data"][0]
                    and rv.shape == tv.shape
                )
            else:
                same = int(rv.data_ptr()) == int(tv.data_ptr()) and tuple(rv.shape) == tuple(tv.shape)
            shared_all = shared_all and same
            checked += 1
        return {
            "zero_copy_shared": shared_all,
            "tensors_checked": checked,
            "policy_slab_bytes": self.policy_slab_bytes,
            "refit_bytes_copied": self.refit_bytes_copied,
            "refit_time_us": self.refit_time_us,
        }

    def get_f32_cpu(self, name: str, *, use_ref: bool = False) -> np.ndarray:
        """Unpack BF16 weight view to float32 on CPU (exact BF16 values)."""
        views = self.ref_views if use_ref else self.policy_views
        arr = views[name]
        if self.device == "cpu":
            return bf16_u16_to_f32(arr)
        return bf16_u16_to_f32(arr.view(sleek.uint16).cpu().numpy())

    def adamw_update_cpu(
        self,
        grads_f32: dict[str, np.ndarray],
        *,
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
    ) -> None:
        """In-place AdamW update directly on the shared policy slab (0 B / 0 us weight refit!)."""
        if self.device != "cpu":
            raise RuntimeError("adamw_update_cpu is only valid when device='cpu'")
        self.step_count += 1
        b1, b2 = float(betas[0]), float(betas[1])
        inv_bc1 = 1.0 / (1.0 - b1**self.step_count)
        inv_bc2 = 1.0 / (1.0 - b2**self.step_count)
        for name, grad in grads_f32.items():
            if name not in self.master_views:
                continue
            g = np.asarray(grad, dtype=np.float32)
            w = self.master_views[name]
            m = self.m_views[name]
            v = self.v_views[name]
            m[...] = b1 * m + (1.0 - b1) * g
            v[...] = b2 * v + (1.0 - b2) * (g * g)
            m_hat = m * inv_bc1
            v_hat = v * inv_bc2
            w[...] = w - float(lr) * (m_hat / (np.sqrt(v_hat) + float(eps)) + float(weight_decay) * w)
            # Publish updated BF16 weights directly into the shared policy slab (rollout sees it immediately!)
            self.policy_views[name][...] = f32_to_bf16_u16(w)


# ---------------------------------------------------------------------------
# 3. CUDA 13.5 GreenContext Spatial SM Partitioning Scheduler
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GreenContextPlan:
    """Hardware-aligned SM partition plan for colocated rollout + reference/train overlap."""

    device_name: str
    total_sms: int
    locality_domains: int
    rollout_sms: int
    train_ref_sms: int
    alignment: int
    workqueue_balanced: bool
    mode: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "device_name": self.device_name,
            "total_sms": self.total_sms,
            "locality_domains": self.locality_domains,
            "rollout_sms": self.rollout_sms,
            "train_ref_sms": self.train_ref_sms,
            "alignment": self.alignment,
            "workqueue_balanced": self.workqueue_balanced,
            "mode": self.mode,
        }

    def explain(self) -> str:
        return (
            f"GreenContextPlan({self.device_name}, total={self.total_sms} SMs, "
            f"domains={self.locality_domains}, rollout={self.rollout_sms} SMs, "
            f"train/ref={self.train_ref_sms} SMs, align={self.alignment}, "
            f"workqueue_balanced={self.workqueue_balanced}, mode={self.mode})"
        )


class GreenContextScheduler:
    """Optional CUDA 13.5 ``GreenContext`` spatial SM partitioner for colocated KL=0 RLVR.

    Uses public ``sleek.cuda.split_sms(..., workqueue_balanced=True)``,
    ``sleek.cuda.partition_by_locality(...)``, and ``sleek.cuda.fork_join(...)`` on GPU,
    and deterministic CPU planning/sequential execution on CPU (``$0.00`` preflight).
    """

    def __init__(
        self,
        *,
        enabled: bool = True,
        rollout_fraction: float = 0.35,
        workqueue_balanced: bool = True,
        prefer_locality_domains: bool = True,
    ) -> None:
        if not (0.1 <= float(rollout_fraction) <= 0.9):
            raise ValueError(f"rollout_fraction must be in [0.1, 0.9], got {rollout_fraction}")
        self.enabled = bool(enabled)
        self.rollout_fraction = float(rollout_fraction)
        self.workqueue_balanced = bool(workqueue_balanced)
        self.prefer_locality_domains = bool(prefer_locality_domains)
        self.gc_rollout: scuda.GreenContext | None = None
        self.gc_train_ref: scuda.GreenContext | None = None
        self.plan: GreenContextPlan | None = None

    @staticmethod
    def plan_for_device(
        *,
        device_name: str = "NVIDIA B200",
        total_sms: int = 148,
        locality_domains: int = 2,
        alignment: int = 8,
        rollout_fraction: float = 0.35,
        workqueue_balanced: bool = True,
        prefer_locality_domains: bool = True,
    ) -> GreenContextPlan:
        """Compute exact SM-aligned GreenContext split on CPU (0 GPU calls, $0.00)."""
        align = max(1, int(alignment))
        if prefer_locality_domains and locality_domains >= 2:
            per_dom = (int(total_sms) // int(locality_domains) // align) * align
            return GreenContextPlan(
                device_name=str(device_name),
                total_sms=int(total_sms),
                locality_domains=int(locality_domains),
                rollout_sms=per_dom,
                train_ref_sms=per_dom,
                alignment=align,
                workqueue_balanced=bool(workqueue_balanced),
                mode="locality_domain_split",
            )
        raw_r = max(align, int(round(int(total_sms) * float(rollout_fraction) / align)) * align)
        raw_r = min(raw_r, int(total_sms) - align)
        raw_t = ((int(total_sms) - raw_r) // align) * align
        return GreenContextPlan(
            device_name=str(device_name),
            total_sms=int(total_sms),
            locality_domains=int(locality_domains),
            rollout_sms=raw_r,
            train_ref_sms=raw_t,
            alignment=align,
            workqueue_balanced=bool(workqueue_balanced),
            mode="sm_split",
        )

    def provision_gpu(self) -> GreenContextPlan:
        """Provision live CUDA 13.5 ``GreenContext`` partitions via public ``sleek.cuda`` APIs."""
        topo = scuda.locality_info()
        if not self.enabled:
            self.plan = GreenContextPlan(
                device_name=topo.device_name,
                total_sms=topo.total_sms,
                locality_domains=topo.locality_domain_count,
                rollout_sms=topo.total_sms,
                train_ref_sms=topo.total_sms,
                alignment=max(1, topo.min_sm_partition_size),
                workqueue_balanced=self.workqueue_balanced,
                mode="disabled",
            )
            return self.plan

        if self.prefer_locality_domains and topo.locality_domain_count >= 2:
            gcs = scuda.partition_by_locality(mode="uniform", domains=[0, 1], workqueue_balanced=self.workqueue_balanced)
            self.gc_rollout, self.gc_train_ref = gcs[0], gcs[1]
            self.plan = GreenContextPlan(
                device_name=topo.device_name,
                total_sms=topo.total_sms,
                locality_domains=topo.locality_domain_count,
                rollout_sms=self.gc_rollout.sm_count,
                train_ref_sms=self.gc_train_ref.sm_count,
                alignment=max(1, topo.min_sm_partition_size),
                workqueue_balanced=self.gc_rollout.workqueue_balanced,
                mode="locality_domain_split",
            )
            return self.plan

        p = self.plan_for_device(
            device_name=topo.device_name,
            total_sms=topo.total_sms,
            locality_domains=topo.locality_domain_count,
            alignment=max(1, topo.min_sm_partition_size),
            rollout_fraction=self.rollout_fraction,
            workqueue_balanced=self.workqueue_balanced,
            prefer_locality_domains=False,
        )
        gcs = scuda.split_sms(
            [p.rollout_sms, p.train_ref_sms],
            workqueue_balanced=self.workqueue_balanced,
        )
        self.gc_rollout, self.gc_train_ref = gcs[0], gcs[1]
        self.plan = GreenContextPlan(
            device_name=topo.device_name,
            total_sms=topo.total_sms,
            locality_domains=topo.locality_domain_count,
            rollout_sms=self.gc_rollout.sm_count,
            train_ref_sms=self.gc_train_ref.sm_count,
            alignment=max(1, topo.min_sm_partition_size),
            workqueue_balanced=self.gc_rollout.workqueue_balanced,
            mode="sm_split",
        )
        return self.plan

    def run_overlapped(
        self,
        fn_rollout: Callable[[], Any],
        fn_train_ref: Callable[[], Any],
        *,
        parent_stream: scuda.Stream | None = None,
    ) -> tuple[Any, Any]:
        """Overlap rollout and ref/train branches via ``sleek.cuda.fork_join`` when provisioned, else run sequentially."""
        if self.gc_rollout is not None and self.gc_train_ref is not None:
            res = scuda.fork_join(
                [
                    ("kl0_rollout", self.gc_rollout, fn_rollout),
                    ("kl0_ref_or_train", self.gc_train_ref, fn_train_ref),
                ],
                parent_stream=parent_stream,
                region_prefix="kl0_greenctx",
            )
            return res[0], res[1]
        return fn_rollout(), fn_train_ref()


# ---------------------------------------------------------------------------
# 4. Rollout & Training Data Structures + Verifiable RLVR Reward Function
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RolloutBatch:
    """TITO (Token-In, Token-Out) rollout batch with exact rollout selected-token log-probs."""

    tokens: np.ndarray  # [B, S_total] int32
    targets: np.ndarray  # [B, S_total - 1] int32 (prompt positions masked with ignore_index)
    rollout_logprobs: np.ndarray  # [B, S_total - 1] float32 (exact bitwise rollout log-probs)
    prompt_len: int
    gen_len: int
    seq_ids: np.ndarray  # [M] int32


@dataclass(frozen=True)
class RLVRStepRecord:
    """Structured telemetry for a single unified KL=0 RLVR rollout+train step."""

    step: int
    algorithm: str
    loss: float
    pg_loss: float
    kl_loss: float
    mean_entropy: float
    clip_frac: float
    mean_tis: float
    mean_reward: float
    kl_rollout_train: float
    max_abs_logp_diff: float
    bitwise_parity: bool
    refit_bytes_copied: int
    refit_time_us: float
    valid_tokens: int


def verifiable_parity_reward_fn(tokens: np.ndarray, *, prompt_len: int, vocab_size: int) -> np.ndarray:
    """Deterministic RLVR verifier rewarding completions whose token sum matches a prompt-derived modular target."""
    toks = np.asarray(tokens, dtype=np.int64)
    b = toks.shape[0]
    rewards = np.zeros((b,), dtype=np.float64)
    for i in range(b):
        prompt_hash = int(np.sum(toks[i, :prompt_len])) % 4
        comp = toks[i, prompt_len:]
        comp_mod = int(np.sum(comp)) % 4
        exact_match = 1.0 if comp_mod == prompt_hash else 0.0
        # Smooth secondary shaping on token diversity (prevents degenerate constant collapse)
        diversity = float(len(set(int(x) for x in comp))) / max(1.0, float(len(comp)))
        rewards[i] = exact_match + 0.1 * diversity
    return rewards


# ---------------------------------------------------------------------------
# 5. Unified Single-Engine KL=0 RLVR Runner
# ---------------------------------------------------------------------------


class KL0Engine:
    """Native Single-Engine Zero-PyTorch KL=0 RLVR Runner (Rollout + Policy-Gradient Trainer).

    Both rollout generation and training share:
      - ONE contiguous weight slab (``SharedWeightSlab`` -> ``0 B`` / ``0 us`` weight refit)
      - ONE set of batch-invariant forward kernels (exact same floating-point reduction trees
        independent of batch size ``B``)
      - ONE chunked online-LSE log-prob kernel (``rl_loss_ptx`` -> zero ``[B, S, V]`` OOM)
      - Native TITO integer token buffers (zero detokenize/retokenize mismatch)
    """

    def __init__(
        self,
        cfg: KL0ModelConfig | None = None,
        *,
        device: str = "cpu",
        seed: int = 42,
        with_ref_snapshot: bool = True,
        green_ctx: GreenContextScheduler | None = None,
        target: str | None = None,
    ) -> None:
        self.cfg = KL0ModelConfig.mini() if cfg is None else cfg
        self.device = str(device)
        self.target = None if self.device == "cpu" else str(resolve_target(target))
        self.green_ctx = green_ctx or GreenContextScheduler(enabled=(self.device == "cuda"))
        loc_dom: int | None = None
        if self.device == "cuda" and self.green_ctx.enabled:
            self.green_ctx.provision_gpu()
        self.slab = SharedWeightSlab(
            self.cfg,
            device=self.device,
            seed=seed,
            with_ref_snapshot=with_ref_snapshot,
            locality_domain=loc_dom,
        )
        # Precompute exact float64-derived RoPE cos/sin tables [max_seq_len, head_dim // 2]
        half = self.cfg.head_dim // 2
        inv_freq = 1.0 / (float(self.cfg.rope_theta) ** (np.arange(0, half, dtype=np.float64) * 2.0 / float(self.cfg.head_dim)))
        angles = np.arange(self.cfg.max_seq_len, dtype=np.float64)[:, None] * inv_freq[None, :]
        self._cos_np = np.ascontiguousarray(np.cos(angles).astype(np.float32))
        self._sin_np = np.ascontiguousarray(np.sin(angles).astype(np.float32))
        if self.device == "cuda":
            self._cos_gpu = sleek.from_numpy(self._cos_np).to("cuda")
            self._sin_gpu = sleek.from_numpy(self._sin_np).to("cuda")
        else:
            self._cos_gpu = None
            self._sin_gpu = None

    def _forward_hidden_cpu(self, token_ids: np.ndarray, *, use_ref: bool = False) -> np.ndarray:
        """Exact BF16 batch-invariant transformer forward on CPU returning final normed hidden ``[B, S, D]``."""
        ids = np.asarray(token_ids, dtype=np.int64)
        if ids.ndim != 2:
            raise ValueError(f"token_ids must be 2-D [B, S], got {ids.shape}")
        b, s = ids.shape
        d = self.cfg.hidden_size
        hq = self.cfg.num_attention_heads
        hkv = self.cfg.num_key_value_heads
        hd = self.cfg.head_dim

        emb_w = self.slab.get_f32_cpu("embed_tokens", use_ref=use_ref)
        h = emb_w[ids].reshape(b * s, d)

        for i in range(self.cfg.num_hidden_layers):
            p = f"layers.{i}"
            h_norm = batch_invariant_bf16_rms_norm_np(
                h,
                self.slab.get_f32_cpu(f"{p}.input_norm", use_ref=use_ref),
                eps=self.cfg.rms_norm_eps,
            )
            q = batch_invariant_bf16_linear_np(h_norm, self.slab.get_f32_cpu(f"{p}.q_proj", use_ref=use_ref))
            k = batch_invariant_bf16_linear_np(h_norm, self.slab.get_f32_cpu(f"{p}.k_proj", use_ref=use_ref))
            v = batch_invariant_bf16_linear_np(h_norm, self.slab.get_f32_cpu(f"{p}.v_proj", use_ref=use_ref))

            q_rot = batch_invariant_bf16_rope_np(q.reshape(b, s, hq, hd), self._cos_np, self._sin_np)
            k_rot = batch_invariant_bf16_rope_np(k.reshape(b, s, hkv, hd), self._cos_np, self._sin_np)
            v_4d = v.reshape(b, s, hkv, hd)

            attn_out = batch_invariant_bf16_causal_attn_np(q_rot, k_rot, v_4d).reshape(b * s, d)
            o_proj = batch_invariant_bf16_linear_np(attn_out, self.slab.get_f32_cpu(f"{p}.o_proj", use_ref=use_ref))
            h = bf16_u16_to_f32(f32_to_bf16_u16(h + o_proj))

            h_norm2 = batch_invariant_bf16_rms_norm_np(
                h,
                self.slab.get_f32_cpu(f"{p}.post_norm", use_ref=use_ref),
                eps=self.cfg.rms_norm_eps,
            )
            gate = batch_invariant_bf16_linear_np(h_norm2, self.slab.get_f32_cpu(f"{p}.gate_proj", use_ref=use_ref))
            up = batch_invariant_bf16_linear_np(h_norm2, self.slab.get_f32_cpu(f"{p}.up_proj", use_ref=use_ref))
            act = batch_invariant_bf16_swiglu_np(gate, up)
            down = batch_invariant_bf16_linear_np(act, self.slab.get_f32_cpu(f"{p}.down_proj", use_ref=use_ref))
            h = bf16_u16_to_f32(f32_to_bf16_u16(h + down))

        h_final = batch_invariant_bf16_rms_norm_np(
            h,
            self.slab.get_f32_cpu("final_norm", use_ref=use_ref),
            eps=self.cfg.rms_norm_eps,
        )
        return h_final.reshape(b, s, d)

    def forward_hidden_gpu(
        self,
        token_ids_gpu: Any,
        *,
        use_ref: bool = False,
        stream: Any = None,
    ) -> Any:
        """Pure-PTX 8.8 batch-invariant GPU transformer forward returning final normed hidden ``[B, S, D]``."""
        assert self.device == "cuda" and self.target is not None
        eff_stream = resolve_stream(ref=token_ids_gpu, stream=stream)
        ks = _get_engine_kernels(self.target)
        views = self.slab.ref_views if use_ref else self.slab.policy_views
        b, s = int(token_ids_gpu.shape[0]), int(token_ids_gpu.shape[1])
        m = b * s
        d = self.cfg.hidden_size
        inter = self.cfg.intermediate_size
        hq = self.cfg.num_attention_heads
        hkv = self.cfg.num_key_value_heads
        hd = self.cfg.head_dim
        kv_dim = self.cfg.kv_dim

        h = sleek.empty((m, d), dtype=sleek.bfloat16, device="cuda")
        normed = sleek.empty((m, d), dtype=sleek.bfloat16, device="cuda")
        q_buf = sleek.empty((m, d), dtype=sleek.bfloat16, device="cuda")
        k_buf = sleek.empty((m, kv_dim), dtype=sleek.bfloat16, device="cuda")
        v_buf = sleek.empty((m, kv_dim), dtype=sleek.bfloat16, device="cuda")
        q_rot = sleek.empty((m, d), dtype=sleek.bfloat16, device="cuda")
        k_rot = sleek.empty((m, kv_dim), dtype=sleek.bfloat16, device="cuda")
        attn_buf = sleek.empty((m, d), dtype=sleek.bfloat16, device="cuda")
        proj_buf = sleek.empty((m, d), dtype=sleek.bfloat16, device="cuda")
        gate_buf = sleek.empty((m, inter), dtype=sleek.bfloat16, device="cuda")
        up_buf = sleek.empty((m, inter), dtype=sleek.bfloat16, device="cuda")
        act_buf = sleek.empty((m, inter), dtype=sleek.bfloat16, device="cuda")

        ks["embed_gather"].launch(
            (m, 1, 1),
            (256, 1, 1),
            [token_ids_gpu, views["embed_tokens"], h, ("u32", m), ("u32", d)],
            stream=eff_stream,
        )
        attn_scale = 1.0 / math.sqrt(float(hd))
        for i in range(self.cfg.num_hidden_layers):
            p = f"layers.{i}"
            ks["rms_norm"].launch(
                (m, 1, 1),
                (256, 1, 1),
                [h, views[f"{p}.input_norm"], normed, ("u32", m), ("u32", d), ("f32", float(self.cfg.rms_norm_eps))],
                stream=eff_stream,
            )
            _launch_bi_gemm_bf16(ks["bi_gemm"], normed, views[f"{p}.q_proj"], q_buf, stream=eff_stream)
            _launch_bi_gemm_bf16(ks["bi_gemm"], normed, views[f"{p}.k_proj"], k_buf, stream=eff_stream)
            _launch_bi_gemm_bf16(ks["bi_gemm"], normed, views[f"{p}.v_proj"], v_buf, stream=eff_stream)
            ks["rope"].launch(
                (m * hq, 1, 1),
                (256, 1, 1),
                [q_buf, self._cos_gpu, self._sin_gpu, q_rot, ("u32", m * hq), ("u32", s), ("u32", hq), ("u32", hd)],
                stream=eff_stream,
            )
            ks["rope"].launch(
                (m * hkv, 1, 1),
                (256, 1, 1),
                [k_buf, self._cos_gpu, self._sin_gpu, k_rot, ("u32", m * hkv), ("u32", s), ("u32", hkv), ("u32", hd)],
                stream=eff_stream,
            )
            ks["causal_attn"].launch(
                (s, hq, b),
                (128, 1, 1),
                [
                    q_rot,
                    k_rot,
                    v_buf,
                    attn_buf,
                    ("u32", b),
                    ("u32", s),
                    ("u32", hq),
                    ("u32", hkv),
                    ("u32", hd),
                    ("f32", attn_scale),
                ],
                stream=eff_stream,
            )
            _launch_bi_gemm_bf16(ks["bi_gemm"], attn_buf, views[f"{p}.o_proj"], proj_buf, stream=eff_stream)
            ks["residual_add"].launch(
                ((m * d + 255) // 256, 1, 1),
                (256, 1, 1),
                [h, proj_buf, h, ("u32", m * d)],
                stream=eff_stream,
            )
            ks["rms_norm"].launch(
                (m, 1, 1),
                (256, 1, 1),
                [h, views[f"{p}.post_norm"], normed, ("u32", m), ("u32", d), ("f32", float(self.cfg.rms_norm_eps))],
                stream=eff_stream,
            )
            _launch_bi_gemm_bf16(ks["bi_gemm"], normed, views[f"{p}.gate_proj"], gate_buf, stream=eff_stream)
            _launch_bi_gemm_bf16(ks["bi_gemm"], normed, views[f"{p}.up_proj"], up_buf, stream=eff_stream)
            ks["swiglu"].launch(
                ((m * inter + 255) // 256, 1, 1),
                (256, 1, 1),
                [gate_buf, up_buf, act_buf, ("u32", m * inter)],
                stream=eff_stream,
            )
            _launch_bi_gemm_bf16(ks["bi_gemm"], act_buf, views[f"{p}.down_proj"], proj_buf, stream=eff_stream)
            ks["residual_add"].launch(
                ((m * d + 255) // 256, 1, 1),
                (256, 1, 1),
                [h, proj_buf, h, ("u32", m * d)],
                stream=eff_stream,
            )

        ks["rms_norm"].launch(
            (m, 1, 1),
            (256, 1, 1),
            [h, views["final_norm"], normed, ("u32", m), ("u32", d), ("f32", float(self.cfg.rms_norm_eps))],
            stream=eff_stream,
        )
        return normed.reshape((b, s, d))

    def score_sequence_logprobs(
        self,
        token_ids: np.ndarray,
        targets: np.ndarray | None = None,
        *,
        mode: str = "train",
        use_ref: bool = False,
        temperature: float = 1.0,
        softcap: float = 0.0,
        ignore_index: int = -100,
        chunk_size: int | str = "auto",
        stream: Any = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Score exact ``(hidden_last, logprobs, lse, entropy)`` using the unified KL=0 forward + chunked LSE path.

        Both ``mode="rollout"`` and ``mode="train"`` invoke the EXACT same kernels on the EXACT same
        weight slab -> bitwise-identical ``logprobs`` across ``B = 1, 3, 7, 16`` (``KL == 0.000000``).
        """
        if mode not in ("rollout", "train"):
            raise ValueError(f"mode must be 'rollout' or 'train', got {mode!r}")
        ids = np.asarray(token_ids, dtype=np.int32)
        b, s = ids.shape
        if targets is None:
            if s < 2:
                raise ValueError("Need sequence length >= 2 when targets is None")
            in_ids = ids[:, :-1]
            tgt_2d = ids[:, 1:]
        else:
            in_ids = ids
            tgt_2d = np.asarray(targets, dtype=np.int32)
        b_eff, s_eff = in_ids.shape
        m = b_eff * s_eff

        if self.device == "cpu":
            h_3d = self._forward_hidden_cpu(in_ids, use_ref=use_ref)
            h_2d = h_3d.reshape(m, self.cfg.hidden_size)
            lm_w = self.slab.get_f32_cpu("lm_head", use_ref=use_ref)
            lp, lse, ent = extract_logprobs_chunked_bf16_np(
                h_2d,
                lm_w,
                tgt_2d.reshape(m),
                temperature=temperature,
                softcap=softcap,
                ignore_index=ignore_index,
                chunk_size=chunk_size,
            )
            return h_2d, lp.reshape(b_eff, s_eff), lse.reshape(b_eff, s_eff), ent.reshape(b_eff, s_eff)

        assert self.target is not None
        ids_gpu = sleek.from_numpy(np.ascontiguousarray(in_ids)).to("cuda")
        tgt_gpu = sleek.from_numpy(np.ascontiguousarray(tgt_2d.reshape(m))).to("cuda")
        h_3d_gpu = self.forward_hidden_gpu(ids_gpu, use_ref=use_ref, stream=stream)
        h_2d_gpu = h_3d_gpu.reshape((m, self.cfg.hidden_size))
        ws = ChunkedRLLossWorkspace.allocate(m, self.cfg.vocab_size, num_seqs=b_eff, chunk_size=chunk_size, device="cuda")
        views = self.slab.ref_views if use_ref else self.slab.policy_views
        kernels = get_rl_loss_kernels(self.target, dt_targets="int32")
        nk_gemm = _get_batch_invariant_gemm_kernel(self.target)
        inv_t = 1.0 / float(temperature)
        from oracle import chunk_spans

        for s0, e0 in chunk_spans(m, ws.chunk_size):
            rows = e0 - s0
            lg_c = ws.logits_scratch[:rows]
            _launch_bi_gemm_bf16(nk_gemm, h_2d_gpu[s0:e0], views["lm_head"], lg_c, stream=stream)
            kernels["fwd"].launch(
                (rows, 1, 1),
                (256, 1, 1),
                [
                    lg_c,
                    tgt_gpu[s0:e0],
                    ws.logp[s0:e0],
                    ws.lse[s0:e0],
                    ws.entropy[s0:e0],
                    ws.valid[s0:e0],
                    ("u32", rows),
                    ("u32", self.cfg.vocab_size),
                    ("i32", int(ignore_index)),
                    ("f32", inv_t),
                    ("f32", float(softcap)),
                ],
                stream=stream,
            )
        scuda.synchronize()
        h_cpu = bf16_u16_to_f32(h_2d_gpu.view(sleek.uint16).cpu().numpy())
        lp_cpu = ws.logp.cpu().numpy().reshape(b_eff, s_eff)
        lse_cpu = ws.lse.cpu().numpy().reshape(b_eff, s_eff)
        ent_cpu = ws.entropy.cpu().numpy().reshape(b_eff, s_eff)
        return h_cpu, lp_cpu, lse_cpu, ent_cpu

    def generate_rollout(
        self,
        prompts: np.ndarray,
        *,
        gen_len: int = 8,
        temperature: float = 1.0,
        softcap: float = 0.0,
        ignore_index: int = -100,
        seed: int = 0,
    ) -> RolloutBatch:
        """Autoregressive TITO rollout generation recording exact bitwise selected-token log-probs."""
        p_arr = np.asarray(prompts, dtype=np.int32)
        if p_arr.ndim != 2:
            raise ValueError(f"prompts must be 2-D [B, S_prompt], got {p_arr.shape}")
        b, p_len = p_arr.shape
        g_len = int(gen_len)
        if g_len <= 0:
            raise ValueError(f"gen_len must be > 0, got {g_len}")
        if p_len + g_len > self.cfg.max_seq_len:
            raise ValueError(f"prompt_len ({p_len}) + gen_len ({g_len}) exceeds max_seq_len ({self.cfg.max_seq_len})")

        cur = p_arr.copy()
        for step in range(g_len):
            # Predict next token from the last position using the exact batch-invariant forward!
            if self.device == "cpu":
                h_3d = self._forward_hidden_cpu(cur, use_ref=False)
                h_last = h_3d[:, -1, :]  # [B, D]
                lm_w = self.slab.get_f32_cpu("lm_head", use_ref=False)
                logits = batch_invariant_bf16_linear_np(h_last, lm_w).astype(np.float32)
            else:
                assert self.target is not None
                ids_gpu = sleek.from_numpy(np.ascontiguousarray(cur)).to("cuda")
                h_3d_gpu = self.forward_hidden_gpu(ids_gpu, use_ref=False)
                h_last_gpu = h_3d_gpu[:, -1, :]
                lg_gpu = sleek.empty((b, self.cfg.vocab_size), dtype=sleek.bfloat16, device="cuda")
                _launch_bi_gemm_bf16(_get_batch_invariant_gemm_kernel(self.target), h_last_gpu, self.slab.policy_views["lm_head"], lg_gpu)
                scuda.synchronize()
                logits = bf16_u16_to_f32(lg_gpu.view(sleek.uint16).cpu().numpy())

            inv_t = np.float32(1.0 / float(temperature))
            z = (np.float32(softcap) * np.tanh(logits / np.float32(softcap)) * inv_t) if softcap > 0.0 else (logits * inv_t)
            mx = np.max(z, axis=-1, keepdims=True)
            probs = np.exp(z - mx)
            probs = probs / np.sum(probs, axis=-1, keepdims=True)
            cdf = np.cumsum(probs, axis=-1)
            cdf[:, -1] = 1.0

            # Deterministic lowbias32 counter PRNG (matches GpuSampler / sleek.quant.lowbias32_np bit-for-bit)
            h_u32 = lowbias32_np(int(seed), int(step), 0, np.arange(b, dtype=np.uint32))
            u_vals = (h_u32.astype(np.float64) + 0.5) / float(1 << 32)
            next_tok = np.array([int(np.searchsorted(cdf[i], u_vals[i])) for i in range(b)], dtype=np.int32)
            next_tok = np.clip(next_tok, 0, self.cfg.vocab_size - 1)
            cur = np.concatenate([cur, next_tok[:, None]], axis=1)

        # Build shifted targets masking prompt positions with ignore_index
        targets = cur[:, 1:].copy()
        targets[:, : max(0, p_len - 1)] = int(ignore_index)

        # Extract EXACT rollout log-probs via the shared chunked online-LSE forward path!
        _, roll_lp, _, _ = self.score_sequence_logprobs(
            cur[:, :-1],
            targets,
            mode="rollout",
            use_ref=False,
            temperature=temperature,
            softcap=softcap,
            ignore_index=ignore_index,
        )
        s_eff = targets.shape[1]
        seq_ids = np.repeat(np.arange(b, dtype=np.int32), s_eff)
        return RolloutBatch(
            tokens=cur,
            targets=targets,
            rollout_logprobs=roll_lp,
            prompt_len=p_len,
            gen_len=g_len,
            seq_ids=seq_ids,
        )

    def rollout_and_train_step(
        self,
        prompts: np.ndarray,
        reward_fn: Callable[..., np.ndarray] = verifiable_parity_reward_fn,
        *,
        gen_len: int = 8,
        rl_cfg: RLConfig | None = None,
        group_size: int | None = None,
        lr: float = 2e-3,
        step_idx: int = 0,
        seed: int = 0,
    ) -> RLVRStepRecord:
        """Run one complete single-engine KL=0 RLVR rollout + policy-gradient training step."""
        cfg = RLConfig(algorithm="dapo", kl_coef=0.04, entropy_coef=0.01) if rl_cfg is None else rl_cfg
        roll = self.generate_rollout(
            prompts,
            gen_len=gen_len,
            temperature=cfg.temperature,
            softcap=cfg.softcap,
            ignore_index=cfg.ignore_index,
            seed=seed + step_idx * 97,
        )
        b, s_eff = roll.targets.shape
        m = b * s_eff
        rewards = reward_fn(roll.tokens, prompt_len=roll.prompt_len, vocab_size=self.cfg.vocab_size)
        g_size = b if group_size is None else int(group_size)
        seq_adv = compute_group_advantages_f64(rewards, group_size=g_size, normalize_std=True)
        tok_adv = np.repeat(seq_adv, s_eff).astype(np.float64)

        # Overlap ref-policy scoring with trainer forward when GreenContext is active!
        def _score_train() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
            return self.score_sequence_logprobs(
                roll.tokens[:, :-1],
                roll.targets,
                mode="train",
                use_ref=False,
                temperature=cfg.temperature,
                softcap=cfg.softcap,
                ignore_index=cfg.ignore_index,
                chunk_size=cfg.chunk_size,
            )

        def _score_ref() -> np.ndarray:
            if not self.slab.ref_views:
                return roll.rollout_logprobs.copy()
            _, rlp, _, _ = self.score_sequence_logprobs(
                roll.tokens[:, :-1],
                roll.targets,
                mode="train",
                use_ref=True,
                temperature=cfg.temperature,
                softcap=cfg.softcap,
                ignore_index=cfg.ignore_index,
                chunk_size=cfg.chunk_size,
            )
            return rlp

        (h_train, train_lp, _, _), ref_lp = self.green_ctx.run_overlapped(_score_train, _score_ref)

        # Exact KL=0 rollout-vs-train parity check BEFORE parameter step!
        valid_mask = roll.targets != int(cfg.ignore_index)
        roll_lp_flat = roll.rollout_logprobs.reshape(m)
        train_lp_flat = train_lp.reshape(m)
        valid_flat = valid_mask.reshape(m)
        diffs = np.abs(roll_lp_flat[valid_flat].astype(np.float64) - train_lp_flat[valid_flat].astype(np.float64))
        max_abs_diff = float(np.max(diffs)) if diffs.size > 0 else 0.0
        bitwise_ok = bool(
            np.array_equal(
                roll_lp_flat[valid_flat].view(np.uint32),
                train_lp_flat[valid_flat].view(np.uint32),
            )
        )
        kl_delta = roll_lp_flat[valid_flat].astype(np.float64) - train_lp_flat[valid_flat].astype(np.float64)
        kl_rt = float(np.mean(np.exp(kl_delta) - kl_delta - 1.0)) if kl_delta.size > 0 else 0.0

        # Chunked RL loss + analytical LM-head gradient + in-place update on shared policy slab!
        lm_w = self.slab.get_f32_cpu("lm_head", use_ref=False)
        fwd_res = linear_rl_loss_fwd_f64(
            h_train,
            lm_w,
            roll.targets.reshape(m),
            train_lp_flat.astype(np.float64),
            tok_adv,
            cfg=cfg,
            ref_logp=ref_lp.reshape(m).astype(np.float64),
            rollout_logp=roll_lp_flat.astype(np.float64),
            seq_ids=roll.seq_ids,
        )
        _, dw_lm = linear_rl_loss_bwd_f64(
            h_train,
            lm_w,
            roll.targets.reshape(m),
            train_lp_flat.astype(np.float64),
            tok_adv,
            d_loss=1.0,
            cfg=cfg,
            ref_logp=ref_lp.reshape(m).astype(np.float64),
            rollout_logp=roll_lp_flat.astype(np.float64),
            seq_ids=roll.seq_ids,
            need_dh=False,
            need_dw=True,
        )
        assert dw_lm is not None
        if self.device == "cpu":
            self.slab.adamw_update_cpu({"lm_head": dw_lm.astype(np.float32)}, lr=lr)
        else:
            # In-place pure-PTX AdamW on GPU directly mutating the shared BF16 policy_arena!
            assert self.target is not None and self.slab.arena is not None
            self.slab.step_count += 1
            ks = _get_engine_kernels(self.target)
            b1, b2 = 0.9, 0.999
            inv_bc1 = 1.0 / (1.0 - b1**self.slab.step_count)
            inv_bc2 = 1.0 / (1.0 - b2**self.slab.step_count)
            grad_gpu = sleek.from_numpy(np.ascontiguousarray(dw_lm.astype(np.float32))).to("cuda")
            n_elems = int(self.slab.policy_views["lm_head"].numel())
            ks["adamw_step"].launch(
                ((n_elems + 255) // 256, 1, 1),
                (256, 1, 1),
                [
                    self.slab.policy_views["lm_head"],
                    self.slab.master_views["lm_head"],
                    grad_gpu,
                    self.slab.m_views["lm_head"],
                    self.slab.v_views["lm_head"],
                    ("u32", n_elems),
                    ("f32", float(lr)),
                    ("f32", b1),
                    ("f32", b2),
                    ("f32", inv_bc1),
                    ("f32", inv_bc2),
                    ("f32", 1e-8),
                    ("f32", 0.01),
                ],
            )
            scuda.synchronize()

        return RLVRStepRecord(
            step=int(step_idx),
            algorithm=cfg.algorithm,
            loss=fwd_res.loss,
            pg_loss=fwd_res.pg_loss,
            kl_loss=fwd_res.kl_loss,
            mean_entropy=fwd_res.mean_entropy,
            clip_frac=fwd_res.clip_frac,
            mean_tis=fwd_res.mean_tis,
            mean_reward=float(np.mean(rewards)),
            kl_rollout_train=kl_rt,
            max_abs_logp_diff=max_abs_diff,
            bitwise_parity=bitwise_ok,
            refit_bytes_copied=self.slab.refit_bytes_copied,
            refit_time_us=self.slab.refit_time_us,
            valid_tokens=fwd_res.valid_tokens,
        )
