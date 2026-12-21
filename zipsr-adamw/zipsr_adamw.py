# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Standalone Clean-Room Blackwell ``ZipSRAdamW`` (4-bit preconditioner-space SR) & ``TorchZipSRAdamW``.

Built strictly on Sleek's generic public primitives:
  - ``sleek.quant``: ``NF4_CODEBOOK``, ``supports_hw_bf16_sr``, ``lowbias32_np``,
    ``sr_f32_to_bf16_u16_np``, ``emit_ptx_lowbias32``, ``emit_ptx_decode16``,
    ``emit_ptx_bracket16``, ``emit_ptx_load_elem``, ``emit_ptx_store_param``.
  - ``sleek.autograd.StaticArenaOptimizer``: static 16-byte-aligned scalar arena, fused GPU
    L2 gradient-norm clipping, pure-PTX ``tick_u32``, ``set_lr``, ``grad_norm``, ``locality_domain``,
    and ``CUDAGraph``-safe checkpointing.
  - ``sleek.compile_ptx_to_cubin``, ``sleek.NativeKernel``, ``sleek.arena.{Arena, Layout}``,
    and ``sleek._ptx_runtime.{resolve_target, resolve_stream, get_native_kernel}``.

Compresses AdamW optimizer state from ``12.0 B/param`` (FP32 master + m + v) down to
``~1.0625 B/param`` (``11.3x`` smaller) with:
  - 4-bit NormalFloat (NF4) first-moment quantization (``block_size=128``, optional targeted SR),
  - 4-bit Zero-Inclusive Preconditioner-Space Stochastic Rounding (``mode="zipsr"``, Update-SR)
    or Zero-Excluding EDEN calibration (``mode="ze_eden"``) or baseline state-space RTN
    (``mode="naive_rtn"``) for second moments,
  - Masterless BF16 parameter updates with unbiased stochastic rounding (native hardware
    ``cvt.rs.bf16x2.f32`` on ``sm_100a``/``sm_103a``; exact IEEE-safe software bit-add SR on
    ``sm_120a``/``sm_121a``/``sm_100f``/``sm_103f``),
  - 100% PyTorch-free core (``SLEEK_DSL_BLOCK=torch`` clean); ``TorchZipSRAdamW`` is resolved
    lazily via PEP 562 ``__getattr__`` only when explicitly requested.
"""
from __future__ import annotations

import functools
import math
from collections.abc import Callable, Iterable
from typing import TYPE_CHECKING, Any

import numpy as np

import sleek
import sleek.autograd as ag
import sleek.quant as sq
from sleek._dtype import bf16_u16_to_f32, f32_to_bf16_u16
from sleek._ptx_runtime import get_native_kernel, resolve_stream, resolve_target
from sleek.arena import Arena, Layout

if TYPE_CHECKING:
    TorchZipSRAdamW: Any

# Zero-inclusive 16-level non-negative second-moment codebook on [0, 1] for ZIP-SR.
# Spans 4 orders of magnitude in v (2 orders of magnitude in sqrt(v)) while retaining exact 0.0.
ZIPSR_V_CODEBOOK: tuple[float, ...] = (
    0.0,
    1.0e-4,
    3.5e-4,
    1.0e-3,
    2.8e-3,
    7.0e-3,
    1.6e-2,
    3.4e-2,
    6.8e-2,
    1.25e-1,
    2.15e-1,
    3.35e-1,
    4.85e-1,
    6.55e-1,
    8.30e-1,
    1.0,
)

# Zero-excluding 16-level positive second-moment codebook on (0, 1] for ZE-EDEN calibration.
ZE_EDEN_V_CODEBOOK: tuple[float, ...] = (
    1.0e-4,
    3.0e-4,
    8.0e-4,
    2.0e-3,
    5.0e-3,
    1.1e-2,
    2.3e-2,
    4.5e-2,
    8.5e-2,
    1.45e-1,
    2.30e-1,
    3.45e-1,
    4.90e-1,
    6.55e-1,
    8.25e-1,
    1.0,
)

ZIPSR_BLOCK_SIZE = 128

_NF4_F32 = np.asarray(sq.NF4_CODEBOOK, dtype=np.float32)
_ZIP_V_F32 = np.asarray(ZIPSR_V_CODEBOOK, dtype=np.float32)
_ZE_V_F32 = np.asarray(ZE_EDEN_V_CODEBOOK, dtype=np.float32)


def generate_zipsr_ptx(
    *,
    target: str,
    dt_p: str,
    dt_g: str,
    mode: str = "zipsr",
    stochastic_rounding: bool = True,
    sr_first_moment: bool = False,
    use_hw_cvt_rs: bool | None = None,
) -> tuple[str, str]:
    """Generate clean-room PTX 8.8 for 1-warp-per-128-elem block ZipSR / ZE-EDEN / naive-RTN 4-bit AdamW.

    Returns ``(kernel_name, ptx_source)``. Native ``cvt.rs.bf16x2.f32`` is emitted only when
    ``target`` is arch-specific ``sm_100a`` or ``sm_103a`` (and ``use_hw_cvt_rs`` is not ``False``);
    portable ``sm_100f``/``sm_103f`` and workstation ``sm_120a``/``sm_121a`` use exact IEEE-safe
    software bit-add stochastic rounding.
    """
    if mode not in ("zipsr", "ze_eden", "naive_rtn"):
        raise ValueError(f"Unsupported ZipSR mode {mode!r}; expected 'zipsr', 'ze_eden', or 'naive_rtn'")
    hw_rs = sq.supports_hw_bf16_sr(target) if use_hw_cvt_rs is None else bool(use_hw_cvt_rs)
    if hw_rs and not sq.supports_hw_bf16_sr(target):
        hw_rs = False

    v_cb = ZIPSR_V_CODEBOOK if mode in ("zipsr", "naive_rtn") else ZE_EDEN_V_CODEBOOK
    kname = f"sleek_zipsr_{mode}_{dt_p}_{dt_g}_srw{int(stochastic_rounding)}_srm{int(sr_first_moment)}_hw{int(hw_rs)}"

    lines: list[str] = [
        ".version 8.8",
        f".target {target}",
        ".address_size 64",
        "",
        f".visible .entry {kname}(",
        "    .param .u64 p_param,",
        "    .param .u64 p_grad,",
        "    .param .u64 p_mq,",
        "    .param .u64 p_vq,",
        "    .param .u64 p_sm,",
        "    .param .u64 p_sv,",
        "    .param .u64 p_lr,",
        "    .param .u64 p_inv_bc1,",
        "    .param .u64 p_inv_bc2,",
        "    .param .u64 p_inv_bc2_next,",
        "    .param .u64 p_clip_scale,",
        "    .param .u64 p_step_u32,",
        "    .param .u32 p_numel,",
        "    .param .u32 p_seed,",
        "    .param .u32 p_param_id,",
        "    .param .f32 p_wd,",
        "    .param .f32 p_b1,",
        "    .param .f32 p_b2,",
        "    .param .f32 p_eps",
        ") {",
        "    .reg .pred %p_valid<4>, %p_cb, %p_b0, %p_b1, %p_b2, %p_b3, %p_fin, %p_up, %p_pos, %p_l0;",
        "    .reg .b16 %tmp_h0, %sr_u16, %rn_u16, %mq_u16, %vq_u16;",
        "    .reg .u32 %r_tid, %r_ctaid, %lane, %warp_local, %blk_id, %base, %numel, %seed, %pid, %step;",
        "    .reg .u32 %idx<4>, %mq_raw, %vq_raw, %mq_pack, %vq_pack, %nib, %q_idx;",
        "    .reg .u32 %tmp_u<4>, %rng_u0;",
        "    .reg .b32 %rs_d, %rs_r;",
        "    .reg .u64 %rd_p, %rd_g, %rd_mq, %rd_vq, %rd_sm, %rd_sv, %rd_sc, %tmp_rd0;",
        "    .reg .f32 %lr, %inv_bc1, %inv_bc2, %inv_bc2_n, %clip_s, %wd, %b1, %b2, %one_m_b1, %one_m_b2, %eps;",
        "    .reg .f32 %sm_old, %sv_old, %sm_new, %sv_new, %inv_sm, %inv_sv, %decay;",
        "    .reg .f32 %m<4>, %v<4>, %am_lane, %av_lane, %shfl_v;",
        "    .reg .f32 %pval, %gval, %m_old, %v_old, %m_hat, %v_hat, %denom, %upd, %p_new;",
        "    .reg .f32 %u_norm, %q_lo, %q_hi, %v_lo, %v_hi, %psi_lo, %psi_hi, %psi_v, %p_hi, %u_rand;",
        "    .reg .f32 %tmp_f<4>, %cb_l0_<8>, %cb_l1_<4>, %cb_l2_<2>;",
    ]
    if mode == "ze_eden":
        lines.append("    .reg .f32 %sum_sv_true, %sum_sv_hat, %eden_ratio, %vhat_k;")
    lines.extend(
        [
            "",
            "    mov.u32 %r_tid, %tid.x;",
            "    mov.u32 %r_ctaid, %ctaid.x;",
            "    and.b32 %lane, %r_tid, 31;",
            "    shr.u32 %warp_local, %r_tid, 5;",
            "    shl.b32 %blk_id, %r_ctaid, 2;",
            "    add.u32 %blk_id, %blk_id, %warp_local;",
            "    shl.b32 %base, %blk_id, 7;",  # 128 elems per warp
            "    ld.param.u32 %numel, [p_numel];",
            "    setp.ge.u32 %p_l0, %base, %numel;",
            "    @%p_l0 bra EXIT;",
            "",
            "    ld.param.u64 %rd_p, [p_param];",
            "    ld.param.u64 %rd_g, [p_grad];",
            "    ld.param.u64 %rd_mq, [p_mq];",
            "    ld.param.u64 %rd_vq, [p_vq];",
            "    ld.param.u64 %rd_sm, [p_sm];",
            "    ld.param.u64 %rd_sv, [p_sv];",
            "    ld.param.u64 %rd_sc, [p_lr];          ld.global.f32 %lr, [%rd_sc];",
            "    ld.param.u64 %rd_sc, [p_inv_bc1];     ld.global.f32 %inv_bc1, [%rd_sc];",
            "    ld.param.u64 %rd_sc, [p_inv_bc2];     ld.global.f32 %inv_bc2, [%rd_sc];",
            "    ld.param.u64 %rd_sc, [p_inv_bc2_next]; ld.global.f32 %inv_bc2_n, [%rd_sc];",
            "    ld.param.u64 %rd_sc, [p_clip_scale];  ld.global.f32 %clip_s, [%rd_sc];",
            "    ld.param.u64 %rd_sc, [p_step_u32];    ld.global.u32 %step, [%rd_sc];",
            "    ld.param.u32 %seed, [p_seed];",
            "    ld.param.u32 %pid, [p_param_id];",
            "    ld.param.f32 %wd, [p_wd];",
            "    ld.param.f32 %b1, [p_b1];",
            "    ld.param.f32 %b2, [p_b2];",
            "    ld.param.f32 %eps, [p_eps];",
            "    sub.f32 %one_m_b1, 0f3F800000, %b1;",
            "    sub.f32 %one_m_b2, 0f3F800000, %b2;",
            "    mul.f32 %tmp_f0, %lr, %wd;",
            "    sub.f32 %decay, 0f3F800000, %tmp_f0;",
            "",
            "    // Load per-block scales",
            "    mul.wide.u32 %tmp_rd0, %blk_id, 4;",
            "    add.u64 %tmp_rd0, %rd_sm, %tmp_rd0;",
            "    ld.global.f32 %sm_old, [%tmp_rd0];",
            "    mul.wide.u32 %tmp_rd0, %blk_id, 4;",
            "    add.u64 %tmp_rd0, %rd_sv, %tmp_rd0;",
            "    ld.global.f32 %sv_old, [%tmp_rd0];",
            "",
            "    // Load 4 packed 4-bit nibbles (2 bytes = u16) per lane for m_q and v_q",
            "    shl.b32 %tmp_u0, %blk_id, 6;",
            "    shl.b32 %tmp_u1, %lane, 1;",
            "    add.u32 %tmp_u0, %tmp_u0, %tmp_u1;",
            "    cvt.u64.u32 %tmp_rd0, %tmp_u0;",
            "    add.u64 %tmp_rd0, %rd_mq, %tmp_rd0;",
            "    ld.global.u16 %mq_u16, [%tmp_rd0];",
            "    cvt.u32.u16 %mq_raw, %mq_u16;",
            "    cvt.u64.u32 %tmp_rd0, %tmp_u0;",
            "    add.u64 %tmp_rd0, %rd_vq, %tmp_rd0;",
            "    ld.global.u16 %vq_u16, [%tmp_rd0];",
            "    cvt.u32.u16 %vq_raw, %vq_u16;",
            "",
            "    mov.f32 %am_lane, 0f00000000;",
            "    mov.f32 %av_lane, 0f00000000;",
        ]
    )

    for k in range(4):
        lines.extend(
            [
                f"    // --- Element k={k} ---",
                "    shl.b32 %tmp_u0, %lane, 2;",
                f"    add.u32 %idx{k}, %base, %tmp_u0;",
                f"    add.u32 %idx{k}, %idx{k}, {k};",
                f"    setp.lt.u32 %p_valid{k}, %idx{k}, %numel;",
            ]
        )
        sq.emit_ptx_load_elem(lines, dt_p, "%rd_p", f"%idx{k}", "%pval", f"%p_valid{k}")
        sq.emit_ptx_load_elem(lines, dt_g, "%rd_g", f"%idx{k}", "%gval", f"%p_valid{k}")
        lines.append("    mul.f32 %gval, %gval, %clip_s;")
        lines.append(f"    shr.u32 %nib, %mq_raw, {4 * k};")
        lines.append("    and.b32 %nib, %nib, 15;")
        sq.emit_ptx_decode16(lines, sq.NF4_CODEBOOK, "%nib", "%m_old", "cb")
        lines.append("    mul.f32 %m_old, %m_old, %sm_old;")
        lines.append(f"    shr.u32 %nib, %vq_raw, {4 * k};")
        lines.append("    and.b32 %nib, %nib, 15;")
        sq.emit_ptx_decode16(lines, v_cb, "%nib", "%v_old", "cb")
        lines.append("    mul.f32 %v_old, %v_old, %sv_old;")
        lines.extend(
            [
                f"    mul.f32 %m{k}, %b1, %m_old;",
                f"    fma.rn.f32 %m{k}, %one_m_b1, %gval, %m{k};",
                "    mul.f32 %tmp_f0, %gval, %gval;",
                f"    mul.f32 %v{k}, %b2, %v_old;",
                f"    fma.rn.f32 %v{k}, %one_m_b2, %tmp_f0, %v{k};",
                f"    max.f32 %v{k}, %v{k}, 0f00000000;",
                f"    mul.f32 %m_hat, %m{k}, %inv_bc1;",
                f"    mul.f32 %v_hat, %v{k}, %inv_bc2;",
                "    sqrt.rn.f32 %denom, %v_hat;",
                "    add.f32 %denom, %denom, %eps;",
                "    div.rn.f32 %upd, %m_hat, %denom;",
                "    mul.f32 %p_new, %pval, %decay;",
                "    neg.f32 %upd, %upd;",
                "    fma.rn.f32 %p_new, %lr, %upd, %p_new;",
            ]
        )
        if dt_p == "bfloat16" and stochastic_rounding:
            sq.emit_ptx_lowbias32(lines, "%rng_u0", "%seed", "%step", "%pid", f"%idx{k}", "0x00000000")
        else:
            lines.append("    mov.u32 %rng_u0, 0;")
        sq.emit_ptx_store_param(
            lines,
            dt_p,
            "%rd_p",
            f"%idx{k}",
            "%p_new",
            "%rng_u0",
            f"%p_valid{k}",
            stochastic_rounding=stochastic_rounding,
            use_hw_cvt_rs=hw_rs,
        )
        lines.extend(
            [
                f"    abs.f32 %tmp_f0, %m{k};",
                f"    selp.f32 %tmp_f0, %tmp_f0, 0f00000000, %p_valid{k};",
                "    max.f32 %am_lane, %am_lane, %tmp_f0;",
                f"    selp.f32 %tmp_f1, %v{k}, 0f00000000, %p_valid{k};",
                "    max.f32 %av_lane, %av_lane, %tmp_f1;",
            ]
        )

    lines.append("")
    lines.append("    // Warp-wide max reduction for 128-element block scales")
    lines.append("    mov.f32 %sm_new, %am_lane;")
    lines.append("    mov.f32 %sv_new, %av_lane;")
    for off in (16, 8, 4, 2, 1):
        lines.append(f"    shfl.sync.bfly.b32 %shfl_v, %sm_new, {off}, 31, 0xffffffff;")
        lines.append("    max.f32 %sm_new, %sm_new, %shfl_v;")
        lines.append(f"    shfl.sync.bfly.b32 %shfl_v, %sv_new, {off}, 31, 0xffffffff;")
        lines.append("    max.f32 %sv_new, %sv_new, %shfl_v;")

    lines.extend(
        [
            "    setp.gt.f32 %p_pos, %sm_new, 0f00000000;",
            "    div.rn.f32 %tmp_f0, 0f3F800000, %sm_new;",
            "    selp.f32 %inv_sm, %tmp_f0, 0f00000000, %p_pos;",
            "    setp.gt.f32 %p_pos, %sv_new, 0f00000000;",
            "    div.rn.f32 %tmp_f0, 0f3F800000, %sv_new;",
            "    selp.f32 %inv_sv, %tmp_f0, 0f00000000, %p_pos;",
            "",
            "    mov.u32 %mq_pack, 0;",
            "    mov.u32 %vq_pack, 0;",
        ]
    )
    if mode == "ze_eden":
        lines.extend(
            [
                "    mov.f32 %sum_sv_true, 0f00000000;",
                "    mov.f32 %sum_sv_hat, 0f00000000;",
            ]
        )

    for k in range(4):
        lines.append(f"    // --- Quantize m[{k}] (NF4) ---")
        lines.append(f"    mul.f32 %u_norm, %m{k}, %inv_sm;")
        sq.emit_ptx_bracket16(lines, sq.NF4_CODEBOOK, "%u_norm", "%q_idx", "%q_lo", "%q_hi")
        if sr_first_moment:
            sq.emit_ptx_lowbias32(lines, "%rng_u0", "%seed", "%step", "%pid", f"%idx{k}", "0xBF58476D")
            lines.extend(
                [
                    "    shr.u32 %tmp_u0, %rng_u0, 8;",
                    "    cvt.rn.f32.u32 %u_rand, %tmp_u0;",
                    "    mul.f32 %u_rand, %u_rand, 0f33800000;",
                    "    sub.f32 %tmp_f1, %u_norm, %q_lo;",
                    "    sub.f32 %tmp_f2, %q_hi, %q_lo;",
                    "    max.f32 %tmp_f2, %tmp_f2, 0f0D800000;",
                    "    div.rn.f32 %p_hi, %tmp_f1, %tmp_f2;",
                    "    max.f32 %p_hi, %p_hi, 0f00000000;",
                    "    min.f32 %p_hi, %p_hi, 0f3F800000;",
                    "    setp.lt.f32 %p_up, %u_rand, %p_hi;",
                ]
            )
        else:
            lines.extend(
                [
                    "    add.f32 %tmp_f1, %q_lo, %q_hi;",
                    "    mul.f32 %tmp_f1, %tmp_f1, 0f3F000000;",
                    "    setp.ge.f32 %p_up, %u_norm, %tmp_f1;",
                ]
            )
        lines.extend(
            [
                "    add.u32 %tmp_u0, %q_idx, 1;",
                "    selp.u32 %q_idx, %tmp_u0, %q_idx, %p_up;",
                "    setp.gt.f32 %p_pos, %sm_new, 0f00000000;",
                "    selp.u32 %q_idx, %q_idx, 7, %p_pos;",
                f"    selp.u32 %q_idx, %q_idx, 7, %p_valid{k};",
                f"    shl.b32 %tmp_u0, %q_idx, {4 * k};",
                "    or.b32 %mq_pack, %mq_pack, %tmp_u0;",
            ]
        )

        lines.append(f"    // --- Quantize v[{k}] ({mode}) ---")
        lines.append(f"    mul.f32 %u_norm, %v{k}, %inv_sv;")
        sq.emit_ptx_bracket16(lines, v_cb, "%u_norm", "%q_idx", "%q_lo", "%q_hi")
        if mode == "zipsr":
            sq.emit_ptx_lowbias32(lines, "%rng_u0", "%seed", "%step", "%pid", f"%idx{k}", "0x9E3779B9")
            lines.extend(
                [
                    "    shr.u32 %tmp_u0, %rng_u0, 8;",
                    "    cvt.rn.f32.u32 %u_rand, %tmp_u0;",
                    "    mul.f32 %u_rand, %u_rand, 0f33800000;",
                    "    mul.f32 %v_lo, %sv_new, %q_lo;",
                    "    mul.f32 %v_hi, %sv_new, %q_hi;",
                    "    mul.f32 %tmp_f0, %v_lo, %inv_bc2_n;",
                    "    sqrt.rn.f32 %psi_lo, %tmp_f0;",
                    "    add.f32 %psi_lo, %psi_lo, %eps;",
                    "    mul.f32 %tmp_f0, %v_hi, %inv_bc2_n;",
                    "    sqrt.rn.f32 %psi_hi, %tmp_f0;",
                    "    add.f32 %psi_hi, %psi_hi, %eps;",
                    f"    mul.f32 %tmp_f0, %v{k}, %inv_bc2_n;",
                    "    sqrt.rn.f32 %psi_v, %tmp_f0;",
                    "    add.f32 %psi_v, %psi_v, %eps;",
                    "    sub.f32 %tmp_f1, %psi_hi, %psi_v;",
                    "    mul.f32 %tmp_f1, %psi_lo, %tmp_f1;",
                    "    sub.f32 %tmp_f2, %psi_hi, %psi_lo;",
                    "    mul.f32 %tmp_f2, %psi_v, %tmp_f2;",
                    "    setp.gt.f32 %p_pos, %tmp_f2, 0f0D800000;",
                    "    max.f32 %tmp_f2, %tmp_f2, 0f0D800000;",
                    "    div.rn.f32 %p_hi, %tmp_f1, %tmp_f2;",
                    "    selp.f32 %p_hi, %p_hi, 0f3F800000, %p_pos;",
                    "    max.f32 %p_hi, %p_hi, 0f00000000;",
                    "    min.f32 %p_hi, %p_hi, 0f3F800000;",
                    "    setp.ge.f32 %p_up, %u_rand, %p_hi;",
                ]
            )
        elif mode == "ze_eden":
            lines.extend(
                [
                    "    mul.f32 %v_lo, %sv_new, %q_lo;",
                    "    mul.f32 %v_hi, %sv_new, %q_hi;",
                    "    mul.f32 %tmp_f0, %v_lo, %inv_bc2_n;",
                    "    sqrt.rn.f32 %psi_lo, %tmp_f0;",
                    "    add.f32 %psi_lo, %psi_lo, %eps;",
                    "    mul.f32 %tmp_f0, %v_hi, %inv_bc2_n;",
                    "    sqrt.rn.f32 %psi_hi, %tmp_f0;",
                    "    add.f32 %psi_hi, %psi_hi, %eps;",
                    f"    mul.f32 %tmp_f0, %v{k}, %inv_bc2_n;",
                    "    sqrt.rn.f32 %psi_v, %tmp_f0;",
                    "    add.f32 %psi_v, %psi_v, %eps;",
                    "    add.f32 %tmp_f1, %psi_lo, %psi_hi;",
                    "    mul.f32 %tmp_f1, %psi_v, %tmp_f1;",
                    "    mul.f32 %tmp_f2, %psi_lo, %psi_hi;",
                    "    mul.f32 %tmp_f2, %tmp_f2, 0f40000000;",
                    "    setp.ge.f32 %p_up, %tmp_f1, %tmp_f2;",
                    "    selp.f32 %vhat_k, %v_hi, %v_lo, %p_up;",
                    f"    sqrt.rn.f32 %tmp_f0, %v{k};",
                    f"    selp.f32 %tmp_f0, %tmp_f0, 0f00000000, %p_valid{k};",
                    "    add.f32 %sum_sv_true, %sum_sv_true, %tmp_f0;",
                    "    sqrt.rn.f32 %tmp_f1, %vhat_k;",
                    f"    selp.f32 %tmp_f1, %tmp_f1, 0f00000000, %p_valid{k};",
                    "    add.f32 %sum_sv_hat, %sum_sv_hat, %tmp_f1;",
                ]
            )
        else:
            lines.extend(
                [
                    "    add.f32 %tmp_f1, %q_lo, %q_hi;",
                    "    mul.f32 %tmp_f1, %tmp_f1, 0f3F000000;",
                    "    setp.ge.f32 %p_up, %u_norm, %tmp_f1;",
                ]
            )

        lines.extend(
            [
                "    add.u32 %tmp_u0, %q_idx, 1;",
                "    selp.u32 %q_idx, %tmp_u0, %q_idx, %p_up;",
                "    setp.gt.f32 %p_pos, %sv_new, 0f00000000;",
                "    selp.u32 %q_idx, %q_idx, 0, %p_pos;",
                f"    selp.u32 %q_idx, %q_idx, 0, %p_valid{k};",
                f"    shl.b32 %tmp_u0, %q_idx, {4 * k};",
                "    or.b32 %vq_pack, %vq_pack, %tmp_u0;",
            ]
        )

    if mode == "ze_eden":
        for off in (16, 8, 4, 2, 1):
            lines.append(f"    shfl.sync.bfly.b32 %shfl_v, %sum_sv_true, {off}, 31, 0xffffffff;")
            lines.append("    add.f32 %sum_sv_true, %sum_sv_true, %shfl_v;")
            lines.append(f"    shfl.sync.bfly.b32 %shfl_v, %sum_sv_hat, {off}, 31, 0xffffffff;")
            lines.append("    add.f32 %sum_sv_hat, %sum_sv_hat, %shfl_v;")
        lines.extend(
            [
                "    setp.gt.f32 %p_pos, %sum_sv_hat, 0f0D800000;",
                "    div.rn.f32 %eden_ratio, %sum_sv_true, %sum_sv_hat;",
                "    max.f32 %eden_ratio, %eden_ratio, 0f3F000000;",
                "    min.f32 %eden_ratio, %eden_ratio, 0f40000000;",
                "    mul.f32 %eden_ratio, %eden_ratio, %eden_ratio;",
                "    selp.f32 %eden_ratio, %eden_ratio, 0f3F800000, %p_pos;",
                "    mul.f32 %sv_new, %sv_new, %eden_ratio;",
            ]
        )

    lines.extend(
        [
            "",
            "    // Store packed 4-bit nibbles (coalesced u16 per lane)",
            "    shl.b32 %tmp_u0, %blk_id, 6;",
            "    shl.b32 %tmp_u1, %lane, 1;",
            "    add.u32 %tmp_u0, %tmp_u0, %tmp_u1;",
            "    cvt.u16.u32 %mq_u16, %mq_pack;",
            "    cvt.u64.u32 %tmp_rd0, %tmp_u0;",
            "    add.u64 %tmp_rd0, %rd_mq, %tmp_rd0;",
            "    st.global.u16 [%tmp_rd0], %mq_u16;",
            "    cvt.u16.u32 %vq_u16, %vq_pack;",
            "    cvt.u64.u32 %tmp_rd0, %tmp_u0;",
            "    add.u64 %tmp_rd0, %rd_vq, %tmp_rd0;",
            "    st.global.u16 [%tmp_rd0], %vq_u16;",
            "",
            "    setp.eq.u32 %p_l0, %lane, 0;",
            "    @!%p_l0 bra EXIT;",
            "    mul.wide.u32 %tmp_rd0, %blk_id, 4;",
            "    add.u64 %tmp_rd0, %rd_sm, %tmp_rd0;",
            "    st.global.f32 [%tmp_rd0], %sm_new;",
            "    mul.wide.u32 %tmp_rd0, %blk_id, 4;",
            "    add.u64 %tmp_rd0, %rd_sv, %tmp_rd0;",
            "    st.global.f32 [%tmp_rd0], %sv_new;",
            "EXIT:",
            "    ret;",
            "}",
            "",
        ]
    )
    return kname, "\n".join(lines)


@functools.lru_cache(maxsize=64)
def compile_zipsr_cubin(
    target: str,
    dt_p: str,
    dt_g: str,
    mode: str,
    stochastic_rounding: bool,
    sr_first_moment: bool,
    use_hw_cvt_rs: bool | None = None,
    allow_spill: bool = False,
) -> tuple[str, bytes, dict[str, int], str]:
    """Pure-CPU compile & spill-check a ZipSR-AdamW kernel for any Blackwell target."""
    kname, ptx = generate_zipsr_ptx(
        target=target,
        dt_p=dt_p,
        dt_g=dt_g,
        mode=mode,
        stochastic_rounding=stochastic_rounding,
        sr_first_moment=sr_first_moment,
        use_hw_cvt_rs=use_hw_cvt_rs,
    )
    cubin, stats = sleek.compile_ptx_to_cubin(ptx, target=target, allow_spill=allow_spill)
    return kname, cubin, stats, ptx


def zipsr_step_numpy_param(
    param: np.ndarray,
    grad: np.ndarray,
    mq: np.ndarray,
    vq: np.ndarray,
    sm: np.ndarray,
    sv: np.ndarray,
    *,
    lr: float,
    beta1: float,
    beta2: float,
    eps: float,
    weight_decay: float,
    inv_bc1: float,
    inv_bc2: float,
    inv_bc2_next: float,
    clip_scale: float,
    step_u32: int,
    seed: int,
    param_id: int,
    mode: str,
    stochastic_rounding: bool,
    sr_first_moment: bool,
    is_bf16_u16: bool = False,
) -> None:
    """Bit-faithful CPU NumPy oracle for one ZipSR / ZE-EDEN / naive-RTN parameter update."""
    n = int(param.size)
    n_blocks = (n + ZIPSR_BLOCK_SIZE - 1) // ZIPSR_BLOCK_SIZE
    v_cb = _ZIP_V_F32 if mode in ("zipsr", "naive_rtn") else _ZE_V_F32

    if is_bf16_u16:
        p_flat = bf16_u16_to_f32(param.reshape(-1)).astype(np.float32)
    else:
        p_flat = np.asarray(param.reshape(-1), dtype=np.float32)
    g_flat = (np.asarray(grad.reshape(-1), dtype=np.float32) * np.float32(clip_scale)).astype(np.float32)

    mq_u8 = mq.reshape(-1)
    vq_u8 = vq.reshape(-1)
    mq_nib = np.empty(n_blocks * ZIPSR_BLOCK_SIZE, dtype=np.uint8)
    mq_nib[0::2] = mq_u8 & np.uint8(0x0F)
    mq_nib[1::2] = (mq_u8 >> np.uint8(4)) & np.uint8(0x0F)
    vq_nib = np.empty(n_blocks * ZIPSR_BLOCK_SIZE, dtype=np.uint8)
    vq_nib[0::2] = vq_u8 & np.uint8(0x0F)
    vq_nib[1::2] = (vq_u8 >> np.uint8(4)) & np.uint8(0x0F)

    sm_b = np.repeat(sm.astype(np.float32), ZIPSR_BLOCK_SIZE)[:n]
    sv_b = np.repeat(sv.astype(np.float32), ZIPSR_BLOCK_SIZE)[:n]
    m_old = _NF4_F32[mq_nib[:n]] * sm_b
    v_old = v_cb[vq_nib[:n]] * sv_b

    b1 = np.float32(beta1)
    b2 = np.float32(beta2)
    m_new = (b1 * m_old + (np.float32(1.0) - b1) * g_flat).astype(np.float32)
    v_new = np.maximum((b2 * v_old + (np.float32(1.0) - b2) * (g_flat * g_flat)).astype(np.float32), np.float32(0.0))

    m_hat = m_new * np.float32(inv_bc1)
    v_hat = v_new * np.float32(inv_bc2)
    denom = np.sqrt(v_hat) + np.float32(eps)
    p_new = (p_flat * np.float32(1.0 - lr * weight_decay) - np.float32(lr) * (m_hat / denom)).astype(np.float32)

    idx_arr = np.arange(n, dtype=np.uint32)
    if is_bf16_u16:
        if stochastic_rounding:
            r_w = sq.lowbias32_np(seed, step_u32, param_id, idx_arr, 0)
            param.reshape(-1)[:] = sq.sr_f32_to_bf16_u16_np(p_new, r_w)
        else:
            param.reshape(-1)[:] = f32_to_bf16_u16(p_new)
    elif param.dtype == np.float32:
        param.reshape(-1)[:] = p_new
    else:
        param.reshape(-1)[:] = p_new.astype(param.dtype)

    pad = n_blocks * ZIPSR_BLOCK_SIZE - n
    m_pad = np.pad(m_new, (0, pad), constant_values=0.0).reshape(n_blocks, ZIPSR_BLOCK_SIZE)
    v_pad = np.pad(v_new, (0, pad), constant_values=0.0).reshape(n_blocks, ZIPSR_BLOCK_SIZE)
    valid_mask = np.zeros(n_blocks * ZIPSR_BLOCK_SIZE, dtype=bool)
    valid_mask[:n] = True
    valid_2d = valid_mask.reshape(n_blocks, ZIPSR_BLOCK_SIZE)

    sm_new = np.max(np.abs(m_pad), axis=1).astype(np.float32)
    sv_new = np.max(v_pad, axis=1).astype(np.float32)

    inv_sm = np.where(sm_new > 0.0, np.float32(1.0) / np.where(sm_new > 0.0, sm_new, np.float32(1.0)), np.float32(0.0))
    u_m = np.clip(m_pad * inv_sm[:, None], np.float32(-1.0), np.float32(1.0))
    idx_m = np.clip(np.searchsorted(_NF4_F32, u_m, side="right") - 1, 0, 14)
    qlo_m = _NF4_F32[idx_m]
    qhi_m = _NF4_F32[idx_m + 1]
    if sr_first_moment:
        idx_full = np.arange(n_blocks * ZIPSR_BLOCK_SIZE, dtype=np.uint32).reshape(n_blocks, ZIPSR_BLOCK_SIZE)
        r_m = sq.lowbias32_np(seed, step_u32, param_id, idx_full, 0xBF58476D)
        u_rm = (r_m >> np.uint32(8)).astype(np.float32) * np.float32(2.0**-24)
        p_hi_m = np.clip((u_m - qlo_m) / np.maximum(qhi_m - qlo_m, np.float32(1e-30)), np.float32(0.0), np.float32(1.0))
        up_m = u_rm < p_hi_m
    else:
        up_m = u_m >= np.float32(0.5) * (qlo_m + qhi_m)
    mq_q = np.where(up_m, idx_m + 1, idx_m)
    mq_q = np.where((sm_new[:, None] > 0.0) & valid_2d, mq_q, 7).astype(np.uint8)

    inv_sv = np.where(sv_new > 0.0, np.float32(1.0) / np.where(sv_new > 0.0, sv_new, np.float32(1.0)), np.float32(0.0))
    u_v = np.clip(v_pad * inv_sv[:, None], v_cb[0], v_cb[15])
    idx_v = np.clip(np.searchsorted(v_cb, u_v, side="right") - 1, 0, 14)
    qlo_v = v_cb[idx_v]
    qhi_v = v_cb[idx_v + 1]
    if mode == "zipsr":
        idx_full = np.arange(n_blocks * ZIPSR_BLOCK_SIZE, dtype=np.uint32).reshape(n_blocks, ZIPSR_BLOCK_SIZE)
        r_v = sq.lowbias32_np(seed, step_u32, param_id, idx_full, 0x9E3779B9)
        u_rv = (r_v >> np.uint32(8)).astype(np.float32) * np.float32(2.0**-24)
        v_lo = sv_new[:, None] * qlo_v
        v_hi = sv_new[:, None] * qhi_v
        a_lo = np.sqrt(v_lo * np.float32(inv_bc2_next)) + np.float32(eps)
        a_hi = np.sqrt(v_hi * np.float32(inv_bc2_next)) + np.float32(eps)
        a_v = np.sqrt(v_pad * np.float32(inv_bc2_next)) + np.float32(eps)
        num_lo = a_lo * (a_hi - a_v)
        den_lo = a_v * (a_hi - a_lo)
        p_lo_v = np.where(
            den_lo > np.float32(1e-30),
            num_lo / np.maximum(den_lo, np.float32(1e-30)),
            np.float32(1.0),
        )
        p_lo_v = np.clip(p_lo_v, np.float32(0.0), np.float32(1.0))
        up_v = u_rv >= p_lo_v
    elif mode == "ze_eden":
        v_lo = sv_new[:, None] * qlo_v
        v_hi = sv_new[:, None] * qhi_v
        a_lo = np.sqrt(v_lo * np.float32(inv_bc2_next)) + np.float32(eps)
        a_hi = np.sqrt(v_hi * np.float32(inv_bc2_next)) + np.float32(eps)
        a_v = np.sqrt(v_pad * np.float32(inv_bc2_next)) + np.float32(eps)
        up_v = (a_v * (a_lo + a_hi)) >= (np.float32(2.0) * a_lo * a_hi)
        v_hat_q = np.where(up_v, v_hi, v_lo)
        sum_true = np.sum(np.where(valid_2d, np.sqrt(v_pad), np.float32(0.0)), axis=1)
        sum_hat = np.sum(np.where(valid_2d, np.sqrt(v_hat_q), np.float32(0.0)), axis=1)
        ratio = np.where(
            sum_hat > np.float32(1e-30),
            sum_true / np.maximum(sum_hat, np.float32(1e-30)),
            np.float32(1.0),
        )
        ratio = np.clip(ratio, np.float32(0.5), np.float32(2.0))
        sv_new = (sv_new * (ratio * ratio)).astype(np.float32)
    else:
        up_v = u_v >= np.float32(0.5) * (qlo_v + qhi_v)

    vq_q = np.where(up_v, idx_v + 1, idx_v)
    vq_q = np.where((sv_new[:, None] > 0.0) & valid_2d, vq_q, 0).astype(np.uint8)

    mq_flat = mq_q.reshape(-1)
    vq_flat = vq_q.reshape(-1)
    mq.reshape(-1)[:] = mq_flat[0::2] | (mq_flat[1::2] << np.uint8(4))
    vq.reshape(-1)[:] = vq_flat[0::2] | (vq_flat[1::2] << np.uint8(4))
    sm[:] = sm_new
    sv[:] = sv_new


class ZipSRAdamW(ag.StaticArenaOptimizer):
    """Static-arena, 100% ``CUDAGraph``-capturable 4-bit ZipSR-AdamW optimizer built on ``StaticArenaOptimizer``.

    Compresses AdamW optimizer state from ``12.0 B/param`` down to ``~1.0625 B/param`` (``11.3x`` smaller)
    using blockwise (``B=128``) 4-bit NF4 first moments, 4-bit Zero-Inclusive Preconditioner-Space Stochastic
    Rounding (``mode="zipsr"``) or Zero-Excluding EDEN calibration (``mode="ze_eden"``) second moments, and
    masterless BF16 stochastic rounding (auto-selecting native hardware ``cvt.rs.bf16x2.f32`` on
    ``sm_100a``/``sm_103a``).
    """

    def __init__(
        self,
        params: dict[str, Any],
        *,
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
        max_grad_norm: float | None = None,
        mode: str = "zipsr",
        block_size: int = ZIPSR_BLOCK_SIZE,
        stochastic_rounding: bool = True,
        sr_first_moment: bool = False,
        sr_param_names: set[str] | tuple[str, ...] | list[str] | None = None,
        seed: int = 0,
        use_hw_cvt_rs: bool | None = None,
        target: str | None = None,
        allow_spill: bool = False,
        locality_domain: int | None = None,
    ) -> None:
        if int(block_size) != ZIPSR_BLOCK_SIZE:
            raise ValueError(f"ZipSRAdamW currently supports block_size={ZIPSR_BLOCK_SIZE}, got {block_size}")
        if mode not in ("zipsr", "ze_eden", "naive_rtn"):
            raise ValueError(f"ZipSRAdamW mode must be 'zipsr', 'ze_eden', or 'naive_rtn', got {mode!r}")

        self._init_base(
            params,
            name="ZipSRAdamW",
            lr=lr,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
            max_grad_norm=max_grad_norm,
            seed=seed,
            use_hw_cvt_rs=use_hw_cvt_rs,
            allow_spill=allow_spill,
            locality_domain=locality_domain,
        )
        self.mode = str(mode)
        self.block_size = int(block_size)
        self.stochastic_rounding = bool(stochastic_rounding)
        self.sr_first_moment = bool(sr_first_moment)
        self.sr_param_names = frozenset(sr_param_names or ())

        if self.is_numpy:
            self.target = target or "cpu"
        else:
            prefer_arch = (target is None) and (use_hw_cvt_rs is not False)
            self.target = str(resolve_target(target, prefer_arch_specific=prefer_arch))

        self._n_blocks: dict[str, int] = {}
        for nm, p in self.params.items():
            numel = int(p.size) if self.is_numpy else int(p.numel())
            self._n_blocks[nm] = max(1, (numel + self.block_size - 1) // self.block_size)

        if self.is_numpy:
            self._np_mq = {
                nm: np.full(nb * (self.block_size // 2), 0x77, dtype=np.uint8)
                for nm, nb in self._n_blocks.items()
            }
            self._np_vq = {
                nm: np.zeros(nb * (self.block_size // 2), dtype=np.uint8)
                for nm, nb in self._n_blocks.items()
            }
            self._np_sm = {nm: np.zeros(nb, dtype=np.float32) for nm, nb in self._n_blocks.items()}
            self._np_sv = {nm: np.zeros(nb, dtype=np.float32) for nm, nb in self._n_blocks.items()}
            self.q_arena = None
            self.scale_arena = None
            self.state_bytes = self.estimate_state_bytes(
                {k: (tuple(int(d) for d in v.shape), str(v.dtype.name)) for k, v in self.params.items()},
                max_grad_norm=self.max_grad_norm,
            )
            return

        # Packed 4-bit uint8 Arena (m_q, v_q): 64 bytes per 128-element block
        q_items = [(nm, (self._n_blocks[nm] * (self.block_size // 2),)) for nm in self.param_names]
        self.q_layout = Layout([("q", q_items)], align=16)
        self.q_arena = Arena(
            self.q_layout,
            {"m_q": sleek.uint8, "v_q": sleek.uint8},
            device="cuda",
            locality_domain=self.locality_domain,
        )
        self.q_arena.storage("m_q").fill_(0x77)
        self.q_arena.storage("v_q").fill_(0)

        # Per-block FP32 scales Arena (s_m, s_v): 4 bytes per 128-element block
        sc_blk_items = [(nm, (self._n_blocks[nm],)) for nm in self.param_names]
        self.scale_layout = Layout([("scales", sc_blk_items)], align=16)
        self.scale_arena = Arena(
            self.scale_layout,
            {"s_m": sleek.float32, "s_v": sleek.float32},
            device="cuda",
            locality_domain=self.locality_domain,
        )
        self.scale_arena.storage("s_m").fill_(0.0)
        self.scale_arena.storage("s_v").fill_(0.0)

        self._init_gpu_scalars(alloc_step_u32=True)

        self.state_bytes = self.estimate_state_bytes(
            {k: (tuple(int(d) for d in v.shape), str(v.dtype.name)) for k, v in self.params.items()},
            max_grad_norm=self.max_grad_norm,
        )

    @staticmethod
    def estimate_state_bytes(
        param_specs: dict[str, tuple[tuple[int, ...], str]],
        *,
        max_grad_norm: float | None = None,
        block_size: int = ZIPSR_BLOCK_SIZE,
    ) -> int:
        """Exact GPU optimizer state bytes (packed 4-bit m_q/v_q + FP32 block scales + scalars)."""
        q_items = []
        s_items = []
        for nm, (sh, _dt) in param_specs.items():
            numel = int(math.prod(sh)) if sh else 1
            nb = max(1, (numel + int(block_size) - 1) // int(block_size))
            q_items.append((nm, (nb * (int(block_size) // 2),)))
            s_items.append((nm, (nb,)))
        q_layout = Layout([("q", q_items)], align=16)
        s_layout = Layout([("scales", s_items)], align=16)
        sc_bytes = ag.StaticArenaOptimizer.estimate_scalar_and_clip_bytes(
            param_specs, max_grad_norm=max_grad_norm, has_step_u32=True
        )
        return int(q_layout.total) * 2 + int(s_layout.total) * 4 * 2 + sc_bytes

    def explain(self) -> str:
        """Pure-CPU summary showing exact byte budget and compression vs FP32-master AdamW."""
        total_elems = self.total_params
        fp32_master_state = total_elems * 12
        ratio = fp32_master_state / max(1, self.state_bytes)
        clip_s = f", max_grad_norm={self.max_grad_norm:g}" if self.max_grad_norm is not None else ""
        return (
            f"ZipSRAdamW(mode={self.mode!r}, params={len(self.param_names)}, elems={total_elems:,}, "
            f"lr={self.lr:g}, betas=({self.beta1:g}, {self.beta2:g}), wd={self.weight_decay:g}, "
            f"eps={self.eps:g}{clip_s}, stochastic_rounding={self.stochastic_rounding}, "
            f"sr_first_moment={self.sr_first_moment}, block_size={self.block_size}, target={self.target!r})\n"
            f"  optimizer_state : {self.state_bytes:,} B ({self.state_bytes / (1 << 20):.3f} MiB, "
            f"{self.bytes_per_param:.3f} B/param vs 12.000 B/param FP32-master AdamW -> {ratio:.2f}x smaller)"
        )

    def _use_sr_m(self, name: str) -> bool:
        return self.sr_first_moment or (name in self.sr_param_names)

    def prepare(self, grads: dict[str, Any]) -> None:
        if self.is_numpy:
            return
        gkey = tuple(int(grads[nm].data_ptr()) for nm in self.param_names)
        if gkey == self._bound_key and self._bound_tick is not None:
            return

        clip_ops = self._build_clip_ops(grads, target=self.target)
        self._bound_tick = self._build_tick_u32_callable(target=self.target)

        updates: list[tuple[sleek.NativeKernel, tuple[int, int, int], tuple[int, int, int], list[Any]]] = []
        for nm in self.param_names:
            p = self.params[nm]
            g = grads[nm]
            dt_p = str(p.dtype.name)
            dt_g = str(g.dtype.name)
            sr_m = self._use_sr_m(nm)
            kname, cubin, _, _ = compile_zipsr_cubin(
                self.target,
                dt_p,
                dt_g,
                self.mode,
                self.stochastic_rounding,
                sr_m,
                self.use_hw_cvt_rs,
                self.allow_spill,
            )
            nk = get_native_kernel(
                "zipsr_exp",
                ("zipsr", self.target, dt_p, dt_g, self.mode, self.stochastic_rounding, sr_m, self.use_hw_cvt_rs),
                kname,
                cubin,
            )
            numel = int(p.numel())
            n_blocks = self._n_blocks[nm]
            grid_x = (n_blocks + 3) // 4
            args: list[Any] = [
                p,
                g,
                self.q_arena.view("m_q", nm),
                self.q_arena.view("v_q", nm),
                self.scale_arena.view("s_m", nm),
                self.scale_arena.view("s_v", nm),
                self._s_lr,
                self._s_inv_bc1,
                self._s_inv_bc2,
                self._s_inv_bc2_next,
                self._s_clip_scale,
                self._step_buf,
                ("u32", numel),
                ("u32", self.seed),
                ("u32", self._param_ids[nm]),
                ("f32", self.weight_decay),
                ("f32", self.beta1),
                ("f32", self.beta2),
                ("f32", self.eps),
            ]
            updates.append((nk, (grid_x, 1, 1), (128, 1, 1), args))

        self._bound_clip_ops = clip_ops
        self._bound_updates = updates
        self._bound_key = gkey

    @staticmethod
    def precompile_kernels(
        param_specs: dict[str, tuple[tuple[int, ...], str]],
        grad_specs: dict[str, tuple[tuple[int, ...], str]] | None = None,
        *,
        target: str | None = None,
        max_grad_norm: float | None = None,
        mode: str = "zipsr",
        stochastic_rounding: bool = True,
        sr_first_moment: bool = False,
        sr_param_names: set[str] | tuple[str, ...] | list[str] | None = None,
        use_hw_cvt_rs: bool | None = None,
        allow_spill: bool = False,
    ) -> dict[tuple[Any, ...], Any]:
        """Precompile all ``ZipSRAdamW`` GPU cubins & clip kernels on CPU without touching any GPU."""
        prefer_arch = (target is None) and (use_hw_cvt_rs is not False)
        eff_target = str(resolve_target(target, prefer_arch_specific=prefer_arch))
        cache: dict[tuple[Any, ...], Any] = {}
        g_specs = grad_specs or param_specs
        sr_set = frozenset(sr_param_names or ())

        ag.StaticArenaOptimizer.precompile_shared_kernels(
            cache,
            param_specs,
            g_specs,
            target=eff_target,
            max_grad_norm=max_grad_norm,
            use_u32_tick=True,
            allow_spill=allow_spill,
        )
        for nm, (_psh, dt_p) in param_specs.items():
            _gsh, dt_g = g_specs[nm]
            sr_m = bool(sr_first_moment) or (nm in sr_set)
            key = ("zipsr", eff_target, dt_p, dt_g, mode, bool(stochastic_rounding), sr_m, use_hw_cvt_rs)
            if key not in cache:
                cache[key] = compile_zipsr_cubin(
                    eff_target,
                    dt_p,
                    dt_g,
                    mode,
                    bool(stochastic_rounding),
                    sr_m,
                    use_hw_cvt_rs,
                    allow_spill,
                )
        return cache

    def state_dict(self) -> dict[str, np.ndarray]:
        """Serialize packed 4-bit states, scales, and step counters to pure NumPy arrays (zero pickle)."""
        if self.is_numpy:
            b1p = float(self.beta1**self.step_count) if self.step_count > 0 else 1.0
            b2p = float(self.beta2**self.step_count) if self.step_count > 0 else 1.0
            out: dict[str, np.ndarray] = {
                "step_count": np.array([self.step_count], dtype=np.int64),
                "lr": np.array([self.lr], dtype=np.float32),
                "b1p": np.array([b1p], dtype=np.float32),
                "b2p": np.array([b2p], dtype=np.float32),
                "grad_norm": np.array([self._last_np_grad_norm], dtype=np.float32),
            }
            for nm in self.param_names:
                out[f"m_q.{nm}"] = self._np_mq[nm].copy()
                out[f"v_q.{nm}"] = self._np_vq[nm].copy()
                out[f"s_m.{nm}"] = self._np_sm[nm].copy()
                out[f"s_v.{nm}"] = self._np_sv[nm].copy()
            return out

        out = self._gpu_scalar_state_dict()
        for nm in self.param_names:
            out[f"m_q.{nm}"] = np.ascontiguousarray(self.q_arena.view("m_q", nm).cpu().numpy(), dtype=np.uint8).copy()
            out[f"v_q.{nm}"] = np.ascontiguousarray(self.q_arena.view("v_q", nm).cpu().numpy(), dtype=np.uint8).copy()
            out[f"s_m.{nm}"] = np.ascontiguousarray(self.scale_arena.view("s_m", nm).cpu().numpy(), dtype=np.float32).copy()
            out[f"s_v.{nm}"] = np.ascontiguousarray(self.scale_arena.view("s_v", nm).cpu().numpy(), dtype=np.float32).copy()
        return out

    def load_state_dict(self, state: dict[str, np.ndarray]) -> None:
        """Restore packed 4-bit states in-place into existing static Arena buffers (CUDAGraph-safe)."""
        if "step_count" not in state or "lr" not in state:
            raise ValueError("ZipSRAdamW.load_state_dict: missing required 'step_count' or 'lr'")
        step_val = int(np.asarray(state["step_count"]).reshape(-1)[0])
        lr_val = float(np.asarray(state["lr"]).reshape(-1)[0])
        self.step_count = step_val
        self.lr = lr_val

        for nm in self.param_names:
            for prefix in ("m_q", "v_q", "s_m", "s_v"):
                key = f"{prefix}.{nm}"
                if key not in state:
                    raise ValueError(f"ZipSRAdamW.load_state_dict: missing {key!r}")

        if self.is_numpy:
            if "grad_norm" in state:
                self._last_np_grad_norm = float(np.asarray(state["grad_norm"]).reshape(-1)[0])
            for nm in self.param_names:
                self._np_mq[nm][...] = np.asarray(state[f"m_q.{nm}"], dtype=np.uint8)
                self._np_vq[nm][...] = np.asarray(state[f"v_q.{nm}"], dtype=np.uint8)
                self._np_sm[nm][...] = np.asarray(state[f"s_m.{nm}"], dtype=np.float32)
                self._np_sv[nm][...] = np.asarray(state[f"s_v.{nm}"], dtype=np.float32)
            return

        self._load_gpu_scalar_state(state, step_val=step_val, lr_val=lr_val)
        for nm in self.param_names:
            self.q_arena.view("m_q", nm).copy_(
                sleek.from_numpy(np.ascontiguousarray(state[f"m_q.{nm}"], dtype=np.uint8)).to("cuda")
            )
            self.q_arena.view("v_q", nm).copy_(
                sleek.from_numpy(np.ascontiguousarray(state[f"v_q.{nm}"], dtype=np.uint8)).to("cuda")
            )
            self.scale_arena.view("s_m", nm).copy_(
                sleek.from_numpy(np.ascontiguousarray(state[f"s_m.{nm}"], dtype=np.float32)).to("cuda")
            )
            self.scale_arena.view("s_v", nm).copy_(
                sleek.from_numpy(np.ascontiguousarray(state[f"s_v.{nm}"], dtype=np.float32)).to("cuda")
            )
        sleek.cuda.synchronize()

    def step(self, grads: dict[str, Any], *, lr: float | None = None) -> None:
        """Apply one 4-bit ZipSR-AdamW step in-place (100% ``CUDAGraph``-capturable)."""
        if lr is not None and float(lr) != self.lr:
            self.set_lr(float(lr))

        if self.is_numpy:
            self.step_count += 1
            t = self.step_count
            b1p = float(np.float32(self.beta1) ** t)
            b2p = float(np.float32(self.beta2) ** t)
            inv_bc1 = float(np.float32(1.0) / (np.float32(1.0) - np.float32(b1p)))
            inv_bc2 = float(np.float32(1.0) / (np.float32(1.0) - np.float32(b2p)))
            inv_bc2_next = float(np.float32(1.0) / (np.float32(1.0) - np.float32(b2p * self.beta2)))
            clip_scale = self._compute_np_clip_scale(grads, dtype=np.float32)
            for nm in self.param_names:
                zipsr_step_numpy_param(
                    self.params[nm],
                    grads[nm],
                    self._np_mq[nm],
                    self._np_vq[nm],
                    self._np_sm[nm],
                    self._np_sv[nm],
                    lr=self.lr,
                    beta1=self.beta1,
                    beta2=self.beta2,
                    eps=self.eps,
                    weight_decay=self.weight_decay,
                    inv_bc1=inv_bc1,
                    inv_bc2=inv_bc2,
                    inv_bc2_next=inv_bc2_next,
                    clip_scale=clip_scale,
                    step_u32=t,
                    seed=self.seed,
                    param_id=self._param_ids[nm],
                    mode=self.mode,
                    stochastic_rounding=self.stochastic_rounding,
                    sr_first_moment=self._use_sr_m(nm),
                    is_bf16_u16=(self.params[nm].dtype == np.uint16),
                )
            return

        self.prepare(grads)
        self.step_count += 1
        self._launch_clip_ops()
        self._bound_tick()
        for nk, grid, block, args in self._bound_updates:
            nk.launch(grid, block, args)


# --------------------------------------------------------------------------- Lazy PyTorch Drop-In (Zero Top-Level Import)

_TORCH_ZIPSR_CLS: type | None = None


def _build_torch_zipsr_class() -> type:
    global _TORCH_ZIPSR_CLS
    if _TORCH_ZIPSR_CLS is not None:
        return _TORCH_ZIPSR_CLS

    import torch

    dt_map: dict[torch.dtype, str] = {
        torch.bfloat16: "bfloat16",
        torch.float32: "float32",
        torch.float16: "float16",
    }

    def _is_capturing() -> bool:
        fn = getattr(torch.cuda, "is_current_stream_capturing", None)
        return bool(fn()) if fn is not None else False

    def _extract_named_params(params: Any) -> tuple[Any, dict[int, str]]:
        param_names: dict[int, str] = {}
        if isinstance(params, torch.Tensor):
            return [params], param_names
        plist = list(params)
        if not plist:
            return plist, param_names
        first = plist[0]
        if isinstance(first, tuple) and len(first) == 2 and isinstance(first[0], str):
            tensors = []
            for nm, p in plist:
                param_names[id(p)] = str(nm)
                tensors.append(p)
            return tensors, param_names
        if isinstance(first, dict):
            out_groups: list[dict[str, Any]] = []
            for grp in plist:
                g = dict(grp)
                g_params = list(g["params"])
                if g_params and isinstance(g_params[0], tuple) and len(g_params[0]) == 2 and isinstance(g_params[0][0], str):
                    tensors = []
                    for nm, p in g_params:
                        param_names[id(p)] = str(nm)
                        tensors.append(p)
                    g["params"] = tensors
                elif "names" in g:
                    names_seq = list(g.pop("names"))
                    for nm, p in zip(names_seq, g_params, strict=True):
                        param_names[id(p)] = str(nm)
                    g["params"] = g_params
                else:
                    g["params"] = g_params
                out_groups.append(g)
            return out_groups, param_names
        return plist, param_names

    class TorchZipSRAdamW(torch.optim.Optimizer):
        """Drop-in ``torch.optim.Optimizer`` for 4-bit ZipSR-AdamW (100% ``torch.cuda.CUDAGraph``-capturable)."""

        def __init__(
            self,
            params: Any,
            lr: float = 1e-3,
            betas: tuple[float, float] = (0.9, 0.999),
            eps: float = 1e-8,
            weight_decay: float = 0.01,
            *,
            mode: str = "zipsr",
            stochastic_rounding: bool = True,
            sr_first_moment: bool = False,
            sr_param_names: set[str] | Iterable[str] | None = None,
            max_grad_norm: float | None = None,
            seed: int = 0,
            use_hw_cvt_rs: bool | None = None,
            target: str | None = None,
            allow_spill: bool = False,
        ) -> None:
            if lr < 0.0:
                raise ValueError(f"Invalid learning rate: {lr}")
            if eps < 0.0:
                raise ValueError(f"Invalid epsilon value: {eps}")
            if not 0.0 <= betas[0] < 1.0 or not 0.0 <= betas[1] < 1.0:
                raise ValueError(f"Invalid betas: {betas}")
            if mode not in ("zipsr", "ze_eden", "naive_rtn"):
                raise ValueError(f"Unsupported mode {mode!r}; expected 'zipsr', 'ze_eden', or 'naive_rtn'")
            if max_grad_norm is not None and float(max_grad_norm) <= 0.0:
                raise ValueError(f"max_grad_norm must be > 0, got {max_grad_norm}")
            parsed_params, param_names = _extract_named_params(params)
            defaults = {
                "lr": float(lr),
                "betas": (float(betas[0]), float(betas[1])),
                "eps": float(eps),
                "weight_decay": float(weight_decay),
                "sr_first_moment": bool(sr_first_moment),
            }
            super().__init__(parsed_params, defaults)
            self._param_names: dict[int, str] = param_names
            self.mode = str(mode)
            self.stochastic_rounding = bool(stochastic_rounding)
            self.sr_param_names = frozenset(sr_param_names or ())
            self.max_grad_norm: float | None = None if max_grad_norm is None else float(max_grad_norm)
            self.seed: int = int(seed) & 0xFFFFFFFF
            self.use_hw_cvt_rs: bool | None = use_hw_cvt_rs
            self._explicit_target: str | None = target
            self.allow_spill: bool = bool(allow_spill)
            self._param_id_counter: int = 0
            self._group_state: dict[int, dict[str, Any]] = {}
            self._clip_bufs: dict[str, torch.Tensor] | None = None

        def _resolve_eff_target(self) -> str:
            prefer_arch = (self._explicit_target is None) and (self.use_hw_cvt_rs is not False)
            return str(resolve_target(self._explicit_target, prefer_arch_specific=prefer_arch))

        def _use_sr_m(self, p: torch.Tensor, group: dict[str, Any]) -> bool:
            if bool(group["sr_first_moment"]):
                return True
            if not self.sr_param_names:
                return False
            nm = self._param_names.get(id(p), getattr(p, "_sleek_name", ""))
            return nm in self.sr_param_names

        def _ensure_clip_bufs(self, device: torch.device) -> dict[str, torch.Tensor]:
            if self._clip_bufs is None or self._clip_bufs["raw"].device != device:
                raw = torch.zeros((3, 4), dtype=torch.float32, device=device)
                raw[2, 0] = 1.0
                self._clip_bufs = {
                    "raw": raw,
                    "total_sq": raw[0, :1],
                    "grad_norm": raw[1, :1],
                    "clip_scale": raw[2, :1],
                }
            return self._clip_bufs

        def _ensure_group_state(self, gi: int, group: dict[str, Any], device: torch.device) -> dict[str, Any]:
            gs = self._group_state.get(gi)
            if gs is None or gs["raw"].device != device:
                raw = torch.zeros((6, 4), dtype=torch.float32, device=device)
                lr_val = float(group["lr"])
                raw[0, 0] = lr_val
                raw[1:6, 0] = 1.0
                step_buf = torch.zeros((1,), dtype=torch.int32, device=device)
                gs = {
                    "raw": raw,
                    "lr": raw[0, :1],
                    "b1p": raw[1, :1],
                    "b2p": raw[2, :1],
                    "inv_bc1": raw[3, :1],
                    "inv_bc2": raw[4, :1],
                    "inv_bc2_next": raw[5, :1],
                    "step_buf": step_buf,
                    "last_lr": lr_val,
                }
                self._group_state[gi] = gs
            elif (not _is_capturing()) and float(group["lr"]) != gs["last_lr"]:
                lr_val = float(group["lr"])
                gs["lr"].fill_(lr_val)
                gs["last_lr"] = lr_val
            return gs

        def _ensure_param_state(self, p: torch.Tensor) -> dict[str, Any]:
            st = self.state[p]
            if not st:
                numel = int(p.numel())
                n_blocks = max(1, (numel + ZIPSR_BLOCK_SIZE - 1) // ZIPSR_BLOCK_SIZE)
                self._param_id_counter += 1
                st["param_id"] = self._param_id_counter
                st["n_blocks"] = n_blocks
                st["m_q"] = torch.full((n_blocks * 64,), 0x77, dtype=torch.uint8, device=p.device)
                st["v_q"] = torch.zeros((n_blocks * 64,), dtype=torch.uint8, device=p.device)
                st["s_m"] = torch.zeros((n_blocks,), dtype=torch.float32, device=p.device)
                st["s_v"] = torch.zeros((n_blocks,), dtype=torch.float32, device=p.device)
            return st

        def _launch_tick_u32(
            self,
            *,
            target: str,
            gs: dict[str, Any],
            clip_bufs: dict[str, torch.Tensor],
            beta1: float,
            beta2: float,
            with_clip: bool,
            stream: Any,
        ) -> None:
            tk_name, tk_cubin, _, _ = ag.StaticArenaOptimizer.compile_tick_u32_cubin(
                target, with_clip, self.allow_spill
            )
            tk_nk = get_native_kernel("zipsr_exp", ("tick_u32", target, with_clip), tk_name, tk_cubin)
            if with_clip:
                assert self.max_grad_norm is not None
                args: list[Any] = [
                    gs["step_buf"],
                    gs["b1p"],
                    gs["b2p"],
                    gs["inv_bc1"],
                    gs["inv_bc2"],
                    gs["inv_bc2_next"],
                    clip_bufs["total_sq"],
                    clip_bufs["grad_norm"],
                    clip_bufs["clip_scale"],
                    ("f32", float(self.max_grad_norm)),
                    ("f32", float(beta1)),
                    ("f32", float(beta2)),
                ]
            else:
                args = [
                    gs["step_buf"],
                    gs["b1p"],
                    gs["b2p"],
                    gs["inv_bc1"],
                    gs["inv_bc2"],
                    gs["inv_bc2_next"],
                    ("f32", float(beta1)),
                    ("f32", float(beta2)),
                ]
            tk_nk.launch((1, 1, 1), (1, 1, 1), args, stream=stream)

        def set_lr(self, lr: float) -> None:
            lr_val = float(lr)
            for gi, group in enumerate(self.param_groups):
                group["lr"] = lr_val
                gs = self._group_state.get(gi)
                if gs is not None:
                    gs["lr"].fill_(lr_val)
                    gs["last_lr"] = lr_val

        def grad_norm(self) -> float:
            if self._clip_bufs is None:
                return 0.0
            return float(self._clip_bufs["grad_norm"].item())

        @property
        def step_count(self) -> int:
            gs = self._group_state.get(0)
            return 0 if gs is None else int(gs["step_buf"].item())

        @property
        def state_bytes(self) -> int:
            seen: set[int] = set()
            total = 0

            def _add(t: Any) -> None:
                nonlocal total
                if isinstance(t, torch.Tensor):
                    ptr = int(t.data_ptr())
                    if ptr not in seen:
                        seen.add(ptr)
                        total += int(t.numel()) * int(t.element_size())

            for st in self.state.values():
                for v in st.values():
                    _add(v)
            for gs in self._group_state.values():
                _add(gs.get("raw"))
                _add(gs.get("step_buf"))
            if self._clip_bufs is not None:
                _add(self._clip_bufs.get("raw"))
            return total

        def prepare(self) -> None:
            """Eagerly allocate state buffers and precompile PTX kernels before ``torch.cuda.CUDAGraph`` capture."""
            eff_target = self._resolve_eff_target()
            ag.StaticArenaOptimizer.compile_tick_u32_cubin(eff_target, self.max_grad_norm is not None, self.allow_spill)
            if self.max_grad_norm is not None and len(self.param_groups) > 1:
                ag.StaticArenaOptimizer.compile_tick_u32_cubin(eff_target, False, self.allow_spill)
            for gi, group in enumerate(self.param_groups):
                for p in group["params"]:
                    if not p.is_cuda:
                        raise RuntimeError("TorchZipSRAdamW requires CUDA tensors")
                    if p.dtype not in dt_map:
                        raise TypeError(f"TorchZipSRAdamW: unsupported param dtype {p.dtype}")
                    self._ensure_clip_bufs(p.device)
                    self._ensure_group_state(gi, group, p.device)
                    self._ensure_param_state(p)
                    dt_p = dt_map[p.dtype]
                    dt_g = dt_map[p.grad.dtype] if (p.grad is not None and p.grad.dtype in dt_map) else dt_p
                    sr_m = self._use_sr_m(p, group)
                    kname, cubin, _, _ = compile_zipsr_cubin(
                        eff_target,
                        dt_p,
                        dt_g,
                        self.mode,
                        self.stochastic_rounding,
                        sr_m,
                        self.use_hw_cvt_rs,
                        self.allow_spill,
                    )
                    get_native_kernel(
                        "zipsr_exp",
                        ("zipsr", eff_target, dt_p, dt_g, self.mode, self.stochastic_rounding, sr_m, self.use_hw_cvt_rs),
                        kname,
                        cubin,
                    )

        def explain(self) -> str:
            n_elems = sum(int(p.numel()) for g in self.param_groups for p in g["params"])
            est = sum(
                max(1, (int(p.numel()) + 127) // 128) * (64 * 2 + 4 * 2)
                for g in self.param_groups
                for p in g["params"]
            )
            used = self.state_bytes or est
            ratio = (n_elems * 12) / max(1, used)
            clip_s = f", max_grad_norm={self.max_grad_norm:g}" if self.max_grad_norm is not None else ""
            return (
                f"TorchZipSRAdamW(mode={self.mode!r}, elems={n_elems:,}, "
                f"stochastic_rounding={self.stochastic_rounding}{clip_s}, "
                f"state_bytes={used:,} B ({used / (1 << 20):.3f} MiB, {ratio:.2f}x smaller than FP32-master AdamW))"
            )

        @torch.no_grad()
        def step(self, closure: Callable[[], Any] | None = None):
            loss = None
            if closure is not None:
                with torch.enable_grad():
                    loss = closure()

            eff_target = self._resolve_eff_target()
            active_by_group: list[tuple[int, dict[str, Any], list[tuple[torch.Tensor, torch.Tensor]]]] = []
            all_grads: list[torch.Tensor] = []
            first_ref: torch.Tensor | None = None

            for gi, group in enumerate(self.param_groups):
                pairs: list[tuple[torch.Tensor, torch.Tensor]] = []
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    if not p.is_cuda:
                        raise RuntimeError("TorchZipSRAdamW requires CUDA tensors")
                    if p.dtype not in dt_map:
                        raise TypeError(f"TorchZipSRAdamW: unsupported param dtype {p.dtype}")
                    g = p.grad if p.grad.is_contiguous() else p.grad.contiguous()
                    if g.dtype not in dt_map:
                        raise TypeError(f"TorchZipSRAdamW: unsupported grad dtype {g.dtype}")
                    if not p.is_contiguous():
                        raise ValueError("TorchZipSRAdamW requires contiguous parameters")
                    if first_ref is None:
                        first_ref = p
                    pairs.append((p, g))
                    all_grads.append(g)
                if pairs:
                    active_by_group.append((gi, group, pairs))

            if not active_by_group or first_ref is None:
                return loss

            clip_bufs = self._ensure_clip_bufs(first_ref.device)
            if self.max_grad_norm is not None:
                total_sq = clip_bufs["total_sq"]
                total_sq.zero_()
                for g in all_grads:
                    n_g = torch.linalg.vector_norm(g, dtype=torch.float32)
                    total_sq.add_(n_g * n_g)

            raw_stream = resolve_stream(ref=first_ref, stream=int(torch.cuda.current_stream(first_ref.device).cuda_stream))

            for idx_g, (gi, group, pairs) in enumerate(active_by_group):
                beta1, beta2 = float(group["betas"][0]), float(group["betas"][1])
                eps = float(group["eps"])
                wd = float(group["weight_decay"])
                gs = self._ensure_group_state(gi, group, first_ref.device)
                do_clip_tick = (self.max_grad_norm is not None) and (idx_g == 0)
                self._launch_tick_u32(
                    target=eff_target,
                    gs=gs,
                    clip_bufs=clip_bufs,
                    beta1=beta1,
                    beta2=beta2,
                    with_clip=do_clip_tick,
                    stream=raw_stream,
                )

                for p, g in pairs:
                    st = self._ensure_param_state(p)
                    numel = int(p.numel())
                    n_blocks = int(st["n_blocks"])
                    dt_p = dt_map[p.dtype]
                    dt_g = dt_map[g.dtype]
                    sr_m = self._use_sr_m(p, group)
                    kname, cubin, _, _ = compile_zipsr_cubin(
                        eff_target,
                        dt_p,
                        dt_g,
                        self.mode,
                        self.stochastic_rounding,
                        sr_m,
                        self.use_hw_cvt_rs,
                        self.allow_spill,
                    )
                    nk = get_native_kernel(
                        "zipsr_exp",
                        ("zipsr", eff_target, dt_p, dt_g, self.mode, self.stochastic_rounding, sr_m, self.use_hw_cvt_rs),
                        kname,
                        cubin,
                    )
                    grid_x = (n_blocks + 3) // 4
                    nk.launch(
                        (grid_x, 1, 1),
                        (128, 1, 1),
                        [
                            p,
                            g,
                            st["m_q"],
                            st["v_q"],
                            st["s_m"],
                            st["s_v"],
                            gs["lr"],
                            gs["inv_bc1"],
                            gs["inv_bc2"],
                            gs["inv_bc2_next"],
                            clip_bufs["clip_scale"],
                            gs["step_buf"],
                            ("u32", numel),
                            ("u32", self.seed),
                            ("u32", int(st["param_id"])),
                            ("f32", wd),
                            ("f32", beta1),
                            ("f32", beta2),
                            ("f32", eps),
                        ],
                        stream=raw_stream,
                    )
            return loss

    _TORCH_ZIPSR_CLS = TorchZipSRAdamW
    return TorchZipSRAdamW


def __getattr__(name: str) -> Any:
    if name == "TorchZipSRAdamW":
        cls = _build_torch_zipsr_class()
        globals()["TorchZipSRAdamW"] = cls
        return cls
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "ZE_EDEN_V_CODEBOOK",
    "ZIPSR_BLOCK_SIZE",
    "ZIPSR_V_CODEBOOK",
    "TorchZipSRAdamW",
    "ZipSRAdamW",
    "compile_zipsr_cubin",
    "generate_zipsr_ptx",
    "zipsr_step_numpy_param",
]
