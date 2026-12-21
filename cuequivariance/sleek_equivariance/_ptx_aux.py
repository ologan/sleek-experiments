# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Pure-PTX 8.8 auxiliary kernels for ``sleek_equivariance``.

Includes single-pass register-resident LayerNorm & RMSNorm (fwd + bwd), fused TriMul gate+mask+pack
and gate backward, sigmoid-mul, head/pair layout transposes, BF16 add, BF16<->FP32 cast, deterministic
column-sum reductions, and narrow-dimension BF16 GEMM helpers.
"""
from __future__ import annotations

import functools
from typing import Any

from sleek.ptx import (
    compile_ptx_to_cubin,
    emit_cta_reduce_sum_256,
    emit_ld_elem,
    emit_st_elem,
    emit_warp_reduce_sum,
    get_native_kernel,
    resolve_target,
)


def generate_layernorm_fwd_ptx(*, target: str, dt_w: str = "bfloat16") -> tuple[str, str]:
    """Single-pass register-resident LayerNorm forward (arbitrary ``D <= 2048``, saves ``mean`` & ``rstd``)."""
    kname = f"sleek_eq_ln_fwd_{dt_w}"
    lines: list[str] = [
        ".version 8.8",
        f".target {target}",
        ".address_size 64",
        "",
        f".visible .entry {kname}(",
        "    .param .u64 p_x,",
        "    .param .u64 p_w,",
        "    .param .u64 p_b,",
        "    .param .u64 p_y,",
        "    .param .u64 p_mean,",
        "    .param .u64 p_rstd,",
        "    .param .u32 p_m,",
        "    .param .u32 p_d,",
        "    .param .f32 p_eps,",
        "    .param .f32 p_inv_d",
        ") {",
        "    .shared .align 4 .f32 sm_s[8];",
        "    .shared .align 4 .f32 sm_q[8];",
        "    .reg .pred %p_ok, %p_c, %p_l0;",
        "    .reg .b16 %h0;",
        "    .reg .u32 %r_tid, %r_row, %lane, %warp, %m, %d, %col;",
        "    .reg .u64 %rd_x, %rd_w, %rd_b, %rd_y, %rd_mu, %rd_rs, %row_off, %pt;",
        "    .reg .f32 %eps, %inv_d, %sum, %sq, %sh, %mu, %var, %rs, %wv, %bv, %yv;",
        "    .reg .f32 %xr<8>;",
        "",
        "    mov.u32 %r_tid, %tid.x;",
        "    mov.u32 %r_row, %ctaid.x;",
        "    and.b32 %lane, %r_tid, 31;",
        "    shr.u32 %warp, %r_tid, 5;",
        "    ld.param.u32 %m, [p_m];",
        "    setp.ge.u32 %p_ok, %r_row, %m;",
        "    @%p_ok bra EXIT;",
        "    ld.param.u64 %rd_x, [p_x];",
        "    ld.param.u64 %rd_w, [p_w];",
        "    ld.param.u64 %rd_b, [p_b];",
        "    ld.param.u64 %rd_y, [p_y];",
        "    ld.param.u64 %rd_mu, [p_mean];",
        "    ld.param.u64 %rd_rs, [p_rstd];",
        "    ld.param.u32 %d, [p_d];",
        "    ld.param.f32 %eps, [p_eps];",
        "    ld.param.f32 %inv_d, [p_inv_d];",
        "    mul.wide.u32 %row_off, %r_row, %d; shl.b64 %row_off, %row_off, 1;",
        "    mov.f32 %sum, 0f00000000;",
        "    mov.f32 %sq, 0f00000000;",
    ]
    for k in range(8):
        lines.extend(
            [
                f"    add.u32 %col, %r_tid, {256 * k};",
                "    setp.lt.u32 %p_c, %col, %d;",
                f"    mov.f32 %xr{k}, 0f00000000;",
                f"    @!%p_c bra SK_L_{k};",
                "    mul.wide.u32 %pt, %col, 2; add.u64 %pt, %row_off, %pt; add.u64 %pt, %rd_x, %pt;",
                "    ld.global.u16 %h0, [%pt];",
                f"    cvt.f32.bf16 %xr{k}, %h0;",
                f"    add.f32 %sum, %sum, %xr{k};",
                f"    fma.rn.f32 %sq, %xr{k}, %xr{k}, %sq;",
                f"SK_L_{k}:",
            ]
        )
    lines.extend(emit_warp_reduce_sum("%sum", "%sh"))
    lines.extend(emit_warp_reduce_sum("%sq", "%sh"))
    lines.extend(
        [
            "    setp.eq.u32 %p_l0, %lane, 0;",
            "    @!%p_l0 bra AF_R;",
            "    mul.wide.u32 %pt, %warp, 4;",
            "    mov.u64 %rd_x, sm_s; add.u64 %rd_x, %rd_x, %pt; st.shared.f32 [%rd_x], %sum;",
            "    mov.u64 %rd_x, sm_q; add.u64 %rd_x, %rd_x, %pt; st.shared.f32 [%rd_x], %sq;",
            "AF_R:",
            "    bar.sync 0;",
            "    ld.shared.f32 %sum, [sm_s+0]; ld.shared.f32 %sq, [sm_q+0];",
        ]
    )
    for wi in range(1, 8):
        lines.append(f"    ld.shared.f32 %sh, [sm_s+{wi * 4}]; add.f32 %sum, %sum, %sh;")
        lines.append(f"    ld.shared.f32 %sh, [sm_q+{wi * 4}]; add.f32 %sq, %sq, %sh;")
    lines.extend(
        [
            "    mul.f32 %mu, %sum, %inv_d;",
            "    mul.f32 %var, %sq, %inv_d;",
            "    neg.f32 %sh, %mu;",
            "    fma.rn.f32 %var, %sh, %mu, %var;",
            "    max.f32 %var, %var, 0f00000000;",
            "    add.f32 %var, %var, %eps;",
            "    sqrt.rn.f32 %rs, %var; rcp.rn.f32 %rs, %rs;",
            "    setp.eq.u32 %p_l0, %r_tid, 0;",
            "    @!%p_l0 bra WR_Y;",
            "    mul.wide.u32 %pt, %r_row, 4;",
            "    add.u64 %rd_x, %rd_mu, %pt; st.global.f32 [%rd_x], %mu;",
            "    add.u64 %rd_x, %rd_rs, %pt; st.global.f32 [%rd_x], %rs;",
            "WR_Y:",
        ]
    )
    eb_w = 2 if dt_w == "bfloat16" else 4
    for k in range(8):
        lines.extend(
            [
                f"    add.u32 %col, %r_tid, {256 * k};",
                "    setp.lt.u32 %p_c, %col, %d;",
                f"    @!%p_c bra SK_S_{k};",
                f"    mul.wide.u32 %pt, %col, {eb_w};",
                "    add.u64 %rd_x, %rd_w, %pt;",
            ]
        )
        lines.extend(emit_ld_elem(dt_w, "%wv", "%rd_x"))
        lines.append("    add.u64 %rd_x, %rd_b, %pt;")
        lines.extend(emit_ld_elem(dt_w, "%bv", "%rd_x"))
        lines.extend(
            [
                f"    sub.f32 %yv, %xr{k}, %mu;",
                "    mul.f32 %yv, %yv, %rs;",
                "    fma.rn.f32 %yv, %yv, %wv, %bv;",
                "    cvt.rn.bf16.f32 %h0, %yv;",
                "    mul.wide.u32 %pt, %col, 2; add.u64 %pt, %row_off, %pt; add.u64 %pt, %rd_y, %pt;",
                "    st.global.u16 [%pt], %h0;",
                f"SK_S_{k}:",
            ]
        )
    lines.extend(["EXIT:", "    ret;", "}", ""])
    return kname, "\n".join(lines)


def generate_layernorm_bwd_ptx(*, target: str, dt_w: str = "bfloat16") -> tuple[str, str]:
    """Single-pass LayerNorm backward computing ``dx`` + CTA-partial ``dw_part`` and ``db_part`` (``D <= 2048``)."""
    kname = f"sleek_eq_ln_bwd_{dt_w}"
    eb_w = 2 if dt_w == "bfloat16" else 4
    lines: list[str] = [
        ".version 8.8",
        f".target {target}",
        ".address_size 64",
        "",
        f".visible .entry {kname}(",
        "    .param .u64 p_x,",
        "    .param .u64 p_w,",
        "    .param .u64 p_dy,",
        "    .param .u64 p_mean,",
        "    .param .u64 p_rstd,",
        "    .param .u64 p_dx,",
        "    .param .u64 p_dw_part,",
        "    .param .u64 p_db_part,",
        "    .param .u32 p_m,",
        "    .param .u32 p_d,",
        "    .param .u32 p_grid_x,",
        "    .param .f32 p_inv_d",
        ") {",
        "    .shared .align 4 .f32 sm_s1[8];",
        "    .shared .align 4 .f32 sm_s2[8];",
        "    .reg .pred %p_ok, %p_c, %p_l0;",
        "    .reg .b16 %h0;",
        "    .reg .u32 %r_tid, %r_cta, %lane, %warp, %m, %d, %gx, %row, %col;",
        "    .reg .u64 %rd_x, %rd_w, %rd_dy, %rd_mu, %rd_rs, %rd_dx, %rd_dwp, %rd_dbp, %row_off, %pt, %p2;",
        "    .reg .f32 %inv_d, %mu, %rs, %xv, %dyv, %s1, %s2, %sh, %dxv, %acc;",
        "    .reg .f32 %w_r<8>, %dw_r<8>, %db_r<8>, %xh_r<8>, %dyw_r<8>;",
        "",
        "    mov.u32 %r_tid, %tid.x;",
        "    mov.u32 %r_cta, %ctaid.x;",
        "    and.b32 %lane, %r_tid, 31;",
        "    shr.u32 %warp, %r_tid, 5;",
        "    ld.param.u64 %rd_x, [p_x];",
        "    ld.param.u64 %rd_w, [p_w];",
        "    ld.param.u64 %rd_dy, [p_dy];",
        "    ld.param.u64 %rd_mu, [p_mean];",
        "    ld.param.u64 %rd_rs, [p_rstd];",
        "    ld.param.u64 %rd_dx, [p_dx];",
        "    ld.param.u64 %rd_dwp, [p_dw_part];",
        "    ld.param.u64 %rd_dbp, [p_db_part];",
        "    ld.param.u32 %m, [p_m];",
        "    ld.param.u32 %d, [p_d];",
        "    ld.param.u32 %gx, [p_grid_x];",
        "    ld.param.f32 %inv_d, [p_inv_d];",
    ]
    for k in range(8):
        lines.extend(
            [
                f"    add.u32 %col, %r_tid, {256 * k};",
                "    setp.lt.u32 %p_c, %col, %d;",
                f"    mov.f32 %w_r{k}, 0f00000000; mov.f32 %dw_r{k}, 0f00000000; mov.f32 %db_r{k}, 0f00000000;",
                f"    @!%p_c bra SK_W_{k};",
                f"    mul.wide.u32 %pt, %col, {eb_w}; add.u64 %pt, %rd_w, %pt;",
            ]
        )
        lines.extend(emit_ld_elem(dt_w, f"%w_r{k}", "%pt"))
        lines.append(f"SK_W_{k}:")

    lines.extend(
        [
            "    mov.u32 %row, %r_cta;",
            "LOOP_R:",
            "    setp.ge.u32 %p_ok, %row, %m;",
            "    @%p_ok bra DONE_R;",
            "    mul.wide.u32 %pt, %row, 4;",
            "    add.u64 %p2, %rd_mu, %pt; ld.global.f32 %mu, [%p2];",
            "    add.u64 %p2, %rd_rs, %pt; ld.global.f32 %rs, [%p2];",
            "    mul.wide.u32 %row_off, %row, %d; shl.b64 %row_off, %row_off, 1;",
            "    mov.f32 %s1, 0f00000000; mov.f32 %s2, 0f00000000;",
        ]
    )
    for k in range(8):
        lines.extend(
            [
                f"    add.u32 %col, %r_tid, {256 * k};",
                "    setp.lt.u32 %p_c, %col, %d;",
                f"    @!%p_c bra SK_L_{k};",
                "    mul.wide.u32 %pt, %col, 2; add.u64 %p2, %row_off, %pt;",
                "    add.u64 %pt, %rd_x, %p2; ld.global.u16 %h0, [%pt]; cvt.f32.bf16 %xv, %h0;",
                "    add.u64 %pt, %rd_dy, %p2; ld.global.u16 %h0, [%pt]; cvt.f32.bf16 %dyv, %h0;",
                f"    sub.f32 %xh_r{k}, %xv, %mu; mul.f32 %xh_r{k}, %xh_r{k}, %rs;",
                f"    mul.f32 %dyw_r{k}, %dyv, %w_r{k};",
                f"    add.f32 %s1, %s1, %dyw_r{k};",
                f"    fma.rn.f32 %s2, %dyw_r{k}, %xh_r{k}, %s2;",
                f"    fma.rn.f32 %dw_r{k}, %dyv, %xh_r{k}, %dw_r{k};",
                f"    add.f32 %db_r{k}, %db_r{k}, %dyv;",
                f"SK_L_{k}:",
            ]
        )
    lines.extend(emit_warp_reduce_sum("%s1", "%sh"))
    lines.extend(emit_warp_reduce_sum("%s2", "%sh"))
    lines.extend(
        [
            "    setp.eq.u32 %p_l0, %lane, 0;",
            "    @!%p_l0 bra AF_S;",
            "    mul.wide.u32 %pt, %warp, 4;",
            "    mov.u64 %p2, sm_s1; add.u64 %p2, %p2, %pt; st.shared.f32 [%p2], %s1;",
            "    mov.u64 %p2, sm_s2; add.u64 %p2, %p2, %pt; st.shared.f32 [%p2], %s2;",
            "AF_S:",
            "    bar.sync 0;",
            "    ld.shared.f32 %s1, [sm_s1+0]; ld.shared.f32 %s2, [sm_s2+0];",
        ]
    )
    for wi in range(1, 8):
        lines.append(f"    ld.shared.f32 %sh, [sm_s1+{wi * 4}]; add.f32 %s1, %s1, %sh;")
        lines.append(f"    ld.shared.f32 %sh, [sm_s2+{wi * 4}]; add.f32 %s2, %s2, %sh;")
    lines.extend(["    mul.f32 %s1, %s1, %inv_d;", "    mul.f32 %s2, %s2, %inv_d;"])
    for k in range(8):
        lines.extend(
            [
                f"    add.u32 %col, %r_tid, {256 * k};",
                "    setp.lt.u32 %p_c, %col, %d;",
                f"    @!%p_c bra SK_ST_{k};",
                f"    sub.f32 %dxv, %dyw_r{k}, %s1;",
                f"    neg.f32 %acc, %xh_r{k};",
                "    fma.rn.f32 %dxv, %acc, %s2, %dxv;",
                "    mul.f32 %dxv, %dxv, %rs;",
                "    cvt.rn.bf16.f32 %h0, %dxv;",
                "    mul.wide.u32 %pt, %col, 2; add.u64 %pt, %row_off, %pt; add.u64 %pt, %rd_dx, %pt;",
                "    st.global.u16 [%pt], %h0;",
                f"SK_ST_{k}:",
            ]
        )
    lines.extend(
        [
            "    bar.sync 0;",
            "    add.u32 %row, %row, %gx;",
            "    bra LOOP_R;",
            "DONE_R:",
            "    mul.wide.u32 %row_off, %r_cta, %d; shl.b64 %row_off, %row_off, 2;",
        ]
    )
    for k in range(8):
        lines.extend(
            [
                f"    add.u32 %col, %r_tid, {256 * k};",
                "    setp.lt.u32 %p_c, %col, %d;",
                f"    @!%p_c bra SK_DW_{k};",
                "    mul.wide.u32 %pt, %col, 4; add.u64 %p2, %row_off, %pt;",
                f"    add.u64 %pt, %rd_dwp, %p2; st.global.f32 [%pt], %dw_r{k};",
                f"    add.u64 %pt, %rd_dbp, %p2; st.global.f32 [%pt], %db_r{k};",
                f"SK_DW_{k}:",
            ]
        )
    lines.extend(["    ret;", "}", ""])
    return kname, "\n".join(lines)


def generate_rmsnorm_fwd_ptx(*, target: str, dt_w: str = "bfloat16") -> tuple[str, str]:
    """Single-pass register-resident RMSNorm forward (arbitrary ``D <= 2048``, saves ``rstd``)."""
    kname = f"sleek_eq_rms_fwd_{dt_w}"
    eb_w = 2 if dt_w == "bfloat16" else 4
    lines: list[str] = [
        ".version 8.8",
        f".target {target}",
        ".address_size 64",
        "",
        f".visible .entry {kname}(",
        "    .param .u64 p_x,",
        "    .param .u64 p_w,",
        "    .param .u64 p_y,",
        "    .param .u64 p_rstd,",
        "    .param .u32 p_m,",
        "    .param .u32 p_d,",
        "    .param .f32 p_eps,",
        "    .param .f32 p_inv_d",
        ") {",
        "    .shared .align 4 .f32 sm_q[8];",
        "    .reg .pred %p_ok, %p_c, %p_l0;",
        "    .reg .b16 %h0;",
        "    .reg .u32 %r_tid, %r_row, %lane, %warp, %m, %d, %col;",
        "    .reg .u64 %rd_x, %rd_w, %rd_y, %rd_rs, %row_off, %pt, %p_off;",
        "    .reg .f32 %eps, %inv_d, %sq, %sh, %var, %rs, %wv, %yv;",
        "    .reg .f32 %xr<8>;",
        "",
        "    mov.u32 %r_tid, %tid.x;",
        "    mov.u32 %r_row, %ctaid.x;",
        "    and.b32 %lane, %r_tid, 31;",
        "    shr.u32 %warp, %r_tid, 5;",
        "    ld.param.u32 %m, [p_m];",
        "    setp.ge.u32 %p_ok, %r_row, %m;",
        "    @%p_ok bra EXIT;",
        "    ld.param.u64 %rd_x, [p_x];",
        "    ld.param.u64 %rd_w, [p_w];",
        "    ld.param.u64 %rd_y, [p_y];",
        "    ld.param.u64 %rd_rs, [p_rstd];",
        "    ld.param.u32 %d, [p_d];",
        "    ld.param.f32 %eps, [p_eps];",
        "    ld.param.f32 %inv_d, [p_inv_d];",
        "    mul.wide.u32 %row_off, %r_row, %d; shl.b64 %row_off, %row_off, 1;",
        "    mov.f32 %sq, 0f00000000;",
    ]
    for k in range(8):
        lines.extend(
            [
                f"    add.u32 %col, %r_tid, {256 * k};",
                "    setp.lt.u32 %p_c, %col, %d;",
                f"    mov.f32 %xr{k}, 0f00000000;",
                f"    @!%p_c bra SK_L_{k};",
                "    mul.wide.u32 %pt, %col, 2; add.u64 %pt, %row_off, %pt; add.u64 %pt, %rd_x, %pt;",
                "    ld.global.u16 %h0, [%pt];",
                f"    cvt.f32.bf16 %xr{k}, %h0;",
                f"    fma.rn.f32 %sq, %xr{k}, %xr{k}, %sq;",
                f"SK_L_{k}:",
            ]
        )
    lines.extend(
        emit_cta_reduce_sum_256(
            "%sq",
            "sm_q",
            tmp_u64="%pt",
            ptr_u64="%p_off",
            label="AF_R",
        )
    )
    lines.extend(
        [
            "    fma.rn.f32 %var, %sq, %inv_d, %eps;",
            "    sqrt.rn.f32 %rs, %var; rcp.rn.f32 %rs, %rs;",
            "    setp.eq.u32 %p_l0, %r_tid, 0;",
            "    @!%p_l0 bra WR_Y;",
            "    mul.wide.u32 %pt, %r_row, 4;",
            "    add.u64 %p_off, %rd_rs, %pt; st.global.f32 [%p_off], %rs;",
            "WR_Y:",
        ]
    )
    for k in range(8):
        lines.extend(
            [
                f"    add.u32 %col, %r_tid, {256 * k};",
                "    setp.lt.u32 %p_c, %col, %d;",
                f"    @!%p_c bra SK_S_{k};",
                f"    mul.wide.u32 %pt, %col, {eb_w};",
                "    add.u64 %p_off, %rd_w, %pt;",
            ]
        )
        lines.extend(emit_ld_elem(dt_w, "%wv", "%p_off"))
        lines.extend(
            [
                f"    mul.f32 %yv, %xr{k}, %rs;",
                "    mul.f32 %yv, %yv, %wv;",
                "    cvt.rn.bf16.f32 %h0, %yv;",
                "    mul.wide.u32 %pt, %col, 2; add.u64 %pt, %row_off, %pt; add.u64 %pt, %rd_y, %pt;",
                "    st.global.u16 [%pt], %h0;",
                f"SK_S_{k}:",
            ]
        )
    lines.extend(["EXIT:", "    ret;", "}", ""])
    return kname, "\n".join(lines)


def generate_rmsnorm_bwd_ptx(*, target: str, dt_w: str = "bfloat16") -> tuple[str, str]:
    """Single-pass RMSNorm backward computing ``dx`` + CTA-partial ``dw_part`` (``D <= 2048``)."""
    kname = f"sleek_eq_rms_bwd_{dt_w}"
    eb_w = 2 if dt_w == "bfloat16" else 4
    lines: list[str] = [
        ".version 8.8",
        f".target {target}",
        ".address_size 64",
        "",
        f".visible .entry {kname}(",
        "    .param .u64 p_x,",
        "    .param .u64 p_w,",
        "    .param .u64 p_dy,",
        "    .param .u64 p_rstd,",
        "    .param .u64 p_dx,",
        "    .param .u64 p_dw_part,",
        "    .param .u32 p_m,",
        "    .param .u32 p_d,",
        "    .param .u32 p_grid_x,",
        "    .param .f32 p_inv_d",
        ") {",
        "    .shared .align 4 .f32 sm_dot[8];",
        "    .reg .pred %p_ok, %p_c, %p_l0;",
        "    .reg .b16 %h0;",
        "    .reg .u32 %r_tid, %r_cta, %lane, %warp, %m, %d, %gx, %row, %col;",
        "    .reg .u64 %rd_x, %rd_w, %rd_dy, %rd_rs, %rd_dx, %rd_dwp, %row_off, %pt, %p2;",
        "    .reg .f32 %inv_d, %rs, %xv, %dyv, %dot, %sh, %dxv, %acc;",
        "    .reg .f32 %w_r<8>, %dw_r<8>, %xh_r<8>, %dyw_r<8>;",
        "",
        "    mov.u32 %r_tid, %tid.x;",
        "    mov.u32 %r_cta, %ctaid.x;",
        "    and.b32 %lane, %r_tid, 31;",
        "    shr.u32 %warp, %r_tid, 5;",
        "    ld.param.u64 %rd_x, [p_x];",
        "    ld.param.u64 %rd_w, [p_w];",
        "    ld.param.u64 %rd_dy, [p_dy];",
        "    ld.param.u64 %rd_rs, [p_rstd];",
        "    ld.param.u64 %rd_dx, [p_dx];",
        "    ld.param.u64 %rd_dwp, [p_dw_part];",
        "    ld.param.u32 %m, [p_m];",
        "    ld.param.u32 %d, [p_d];",
        "    ld.param.u32 %gx, [p_grid_x];",
        "    ld.param.f32 %inv_d, [p_inv_d];",
    ]
    for k in range(8):
        lines.extend(
            [
                f"    add.u32 %col, %r_tid, {256 * k};",
                "    setp.lt.u32 %p_c, %col, %d;",
                f"    mov.f32 %w_r{k}, 0f00000000; mov.f32 %dw_r{k}, 0f00000000;",
                f"    @!%p_c bra SK_W_{k};",
                f"    mul.wide.u32 %pt, %col, {eb_w}; add.u64 %pt, %rd_w, %pt;",
            ]
        )
        lines.extend(emit_ld_elem(dt_w, f"%w_r{k}", "%pt"))
        lines.append(f"SK_W_{k}:")

    lines.extend(
        [
            "    mov.u32 %row, %r_cta;",
            "LOOP_R:",
            "    setp.ge.u32 %p_ok, %row, %m;",
            "    @%p_ok bra DONE_R;",
            "    mul.wide.u32 %pt, %row, 4;",
            "    add.u64 %p2, %rd_rs, %pt; ld.global.f32 %rs, [%p2];",
            "    mul.wide.u32 %row_off, %row, %d; shl.b64 %row_off, %row_off, 1;",
            "    mov.f32 %dot, 0f00000000;",
        ]
    )
    for k in range(8):
        lines.extend(
            [
                f"    add.u32 %col, %r_tid, {256 * k};",
                "    setp.lt.u32 %p_c, %col, %d;",
                f"    @!%p_c bra SK_L_{k};",
                "    mul.wide.u32 %pt, %col, 2; add.u64 %p2, %row_off, %pt;",
                "    add.u64 %pt, %rd_x, %p2; ld.global.u16 %h0, [%pt]; cvt.f32.bf16 %xv, %h0;",
                "    add.u64 %pt, %rd_dy, %p2; ld.global.u16 %h0, [%pt]; cvt.f32.bf16 %dyv, %h0;",
                f"    mul.f32 %xh_r{k}, %xv, %rs;",
                f"    mul.f32 %dyw_r{k}, %dyv, %w_r{k};",
                f"    fma.rn.f32 %dot, %dyw_r{k}, %xh_r{k}, %dot;",
                f"    fma.rn.f32 %dw_r{k}, %dyv, %xh_r{k}, %dw_r{k};",
                f"SK_L_{k}:",
            ]
        )
    lines.extend(
        emit_cta_reduce_sum_256(
            "%dot",
            "sm_dot",
            tmp_u64="%pt",
            ptr_u64="%p2",
            label="AF_S",
        )
    )
    lines.append("    mul.f32 %dot, %dot, %inv_d;")
    for k in range(8):
        lines.extend(
            [
                f"    add.u32 %col, %r_tid, {256 * k};",
                "    setp.lt.u32 %p_c, %col, %d;",
                f"    @!%p_c bra SK_ST_{k};",
                f"    neg.f32 %acc, %xh_r{k};",
                f"    fma.rn.f32 %dxv, %acc, %dot, %dyw_r{k};",
                "    mul.f32 %dxv, %dxv, %rs;",
                "    cvt.rn.bf16.f32 %h0, %dxv;",
                "    mul.wide.u32 %pt, %col, 2; add.u64 %pt, %row_off, %pt; add.u64 %pt, %rd_dx, %pt;",
                "    st.global.u16 [%pt], %h0;",
                f"SK_ST_{k}:",
            ]
        )
    lines.extend(
        [
            "    bar.sync 0;",
            "    add.u32 %row, %row, %gx;",
            "    bra LOOP_R;",
            "DONE_R:",
            "    mul.wide.u32 %row_off, %r_cta, %d; shl.b64 %row_off, %row_off, 2;",
        ]
    )
    for k in range(8):
        lines.extend(
            [
                f"    add.u32 %col, %r_tid, {256 * k};",
                "    setp.lt.u32 %p_c, %col, %d;",
                f"    @!%p_c bra SK_DW_{k};",
                "    mul.wide.u32 %pt, %col, 4; add.u64 %p2, %row_off, %pt;",
                f"    add.u64 %pt, %rd_dwp, %p2; st.global.f32 [%pt], %dw_r{k};",
                f"SK_DW_{k}:",
            ]
        )
    lines.extend(["    ret;", "}", ""])
    return kname, "\n".join(lines)


def generate_trimul_gate_pack_ptx(*, target: str, has_mask: bool, mask_dt: str = "float32") -> tuple[str, str]:
    """Fused ``a = sigmoid(g_a)*p_a*mask``, ``b = sigmoid(g_b)*p_b*mask`` + ``(B,N,N,C) -> (B,C,N,N)`` pack."""
    kname = f"sleek_trimul_gate_pack_{'m_' + mask_dt if has_mask else 'nomask'}"
    lines: list[str] = [
        ".version 8.8",
        f".target {target}",
        ".address_size 64",
        "",
        f".visible .entry {kname}(",
        "    .param .u64 p_pin,",
        "    .param .u64 p_gin,",
    ]
    if has_mask:
        lines.append("    .param .u64 p_mask,")
    lines.extend(
        [
            "    .param .u64 p_a_bc,",
            "    .param .u64 p_b_bc,",
            "    .param .u32 p_b_dim,",
            "    .param .u32 p_nn,",
            "    .param .u32 p_c",
            ") {",
            "    .reg .pred %p_ok;",
            "    .reg .b16 %h0;",
            "    .reg .u16 %u8v;",
            "    .reg .u32 %r_tid, %r_cta, %r_ntid, %idx, %total, %b_dim, %nn, %c, %c_idx, %bnn, %b_idx, %ij, %in_off, %bc, %out_off;",
            "    .reg .u64 %rd_p, %rd_g, %rd_m, %rd_a, %rd_b, %pt;",
            "    .reg .f32 %pv, %gv, %sv, %mv, %t;",
            "",
            "    mov.u32 %r_tid, %tid.x; mov.u32 %r_cta, %ctaid.x; mov.u32 %r_ntid, %ntid.x;",
            "    mad.lo.u32 %idx, %r_cta, %r_ntid, %r_tid;",
            "    ld.param.u32 %b_dim, [p_b_dim];",
            "    ld.param.u32 %nn, [p_nn];",
            "    ld.param.u32 %c, [p_c];",
            "    mul.lo.u32 %bnn, %b_dim, %nn;",
            "    mul.lo.u32 %total, %bnn, %c;",
            "    setp.ge.u32 %p_ok, %idx, %total;",
            "    @%p_ok bra EXIT;",
            "    div.u32 %bnn, %idx, %c;",
            "    rem.u32 %c_idx, %idx, %c;",
            "    div.u32 %b_idx, %bnn, %nn;",
            "    rem.u32 %ij, %bnn, %nn;",
            "    ld.param.u64 %rd_p, [p_pin];",
            "    ld.param.u64 %rd_g, [p_gin];",
        ]
    )
    if has_mask:
        lines.append("    ld.param.u64 %rd_m, [p_mask];")
    lines.extend(
        [
            "    ld.param.u64 %rd_a, [p_a_bc];",
            "    ld.param.u64 %rd_b, [p_b_bc];",
            "    mov.f32 %mv, 0f3F800000;",
        ]
    )
    if has_mask:
        if mask_dt == "uint8":
            lines.extend(
                [
                    "    cvt.u64.u32 %pt, %bnn; add.u64 %pt, %rd_m, %pt;",
                    "    ld.global.u8 %u8v, [%pt];",
                    "    cvt.rn.f32.u16 %mv, %u8v;",
                    "    min.f32 %mv, %mv, 0f3F800000;",
                ]
            )
        elif mask_dt == "bfloat16":
            lines.extend(["    mul.wide.u32 %pt, %bnn, 2; add.u64 %pt, %rd_m, %pt; ld.global.u16 %h0, [%pt]; cvt.f32.bf16 %mv, %h0;"])
        else:
            lines.extend(["    mul.wide.u32 %pt, %bnn, 4; add.u64 %pt, %rd_m, %pt; ld.global.f32 %mv, [%pt];"])

    lines.extend(
        [
            "    shl.b32 %in_off, %c, 1;",
            "    mad.lo.u32 %in_off, %bnn, %in_off, %c_idx;",
            "    mad.lo.u32 %bc, %b_idx, %c, %c_idx;",
            "    mad.lo.u32 %out_off, %bc, %nn, %ij;",
            "    mul.wide.u32 %pt, %in_off, 2; add.u64 %pt, %rd_p, %pt; ld.global.u16 %h0, [%pt]; cvt.f32.bf16 %pv, %h0;",
            "    mul.wide.u32 %pt, %in_off, 2; add.u64 %pt, %rd_g, %pt; ld.global.u16 %h0, [%pt]; cvt.f32.bf16 %gv, %h0;",
            "    mul.f32 %t, %gv, 0fBFB8AA3B; ex2.approx.f32 %t, %t; add.f32 %t, %t, 0f3F800000; rcp.rn.f32 %sv, %t;",
            "    mul.f32 %pv, %pv, %sv; mul.f32 %pv, %pv, %mv;",
            "    cvt.rn.bf16.f32 %h0, %pv;",
            "    mul.wide.u32 %pt, %out_off, 2; add.u64 %pt, %rd_a, %pt; st.global.u16 [%pt], %h0;",
            "    add.u32 %in_off, %in_off, %c;",
            "    mul.wide.u32 %pt, %in_off, 2; add.u64 %pt, %rd_p, %pt; ld.global.u16 %h0, [%pt]; cvt.f32.bf16 %pv, %h0;",
            "    mul.wide.u32 %pt, %in_off, 2; add.u64 %pt, %rd_g, %pt; ld.global.u16 %h0, [%pt]; cvt.f32.bf16 %gv, %h0;",
            "    mul.f32 %t, %gv, 0fBFB8AA3B; ex2.approx.f32 %t, %t; add.f32 %t, %t, 0f3F800000; rcp.rn.f32 %sv, %t;",
            "    mul.f32 %pv, %pv, %sv; mul.f32 %pv, %pv, %mv;",
            "    cvt.rn.bf16.f32 %h0, %pv;",
            "    mul.wide.u32 %pt, %out_off, 2; add.u64 %pt, %rd_b, %pt; st.global.u16 [%pt], %h0;",
            "EXIT:",
            "    ret;",
            "}",
            "",
        ]
    )
    return kname, "\n".join(lines)


def generate_trimul_gate_bwd_ptx(*, target: str, has_mask: bool, mask_dt: str = "float32") -> tuple[str, str]:
    """Fused backward for ``a = sigmoid(g_a)*p_a*mask``, ``b = sigmoid(g_b)*p_b*mask`` reading ``da, db (B,N,N,C)``."""
    kname = f"sleek_trimul_gate_bwd_{'m_' + mask_dt if has_mask else 'nomask'}"
    lines: list[str] = [
        ".version 8.8",
        f".target {target}",
        ".address_size 64",
        "",
        f".visible .entry {kname}(",
        "    .param .u64 p_pin,",
        "    .param .u64 p_gin,",
    ]
    if has_mask:
        lines.append("    .param .u64 p_mask,")
    lines.extend(
        [
            "    .param .u64 p_da,",
            "    .param .u64 p_db,",
            "    .param .u64 p_dpin,",
            "    .param .u64 p_dgin,",
            "    .param .u32 p_bnn,",
            "    .param .u32 p_c",
            ") {",
            "    .reg .pred %p_ok;",
            "    .reg .b16 %h0;",
            "    .reg .u16 %u8v;",
            "    .reg .u32 %r_tid, %r_cta, %r_ntid, %idx, %total, %bnn, %c, %row, %c_idx, %in_off;",
            "    .reg .u64 %rd_p, %rd_g, %rd_m, %rd_da, %rd_db, %rd_dp, %rd_dg, %pt;",
            "    .reg .f32 %pv, %gv, %sv, %mv, %dv, %dpv, %dgv, %t;",
            "",
            "    mov.u32 %r_tid, %tid.x; mov.u32 %r_cta, %ctaid.x; mov.u32 %r_ntid, %ntid.x;",
            "    mad.lo.u32 %idx, %r_cta, %r_ntid, %r_tid;",
            "    ld.param.u32 %bnn, [p_bnn];",
            "    ld.param.u32 %c, [p_c];",
            "    mul.lo.u32 %total, %bnn, %c;",
            "    setp.ge.u32 %p_ok, %idx, %total;",
            "    @%p_ok bra EXIT;",
            "    div.u32 %row, %idx, %c;",
            "    rem.u32 %c_idx, %idx, %c;",
            "    ld.param.u64 %rd_p, [p_pin];",
            "    ld.param.u64 %rd_g, [p_gin];",
        ]
    )
    if has_mask:
        lines.append("    ld.param.u64 %rd_m, [p_mask];")
    lines.extend(
        [
            "    ld.param.u64 %rd_da, [p_da];",
            "    ld.param.u64 %rd_db, [p_db];",
            "    ld.param.u64 %rd_dp, [p_dpin];",
            "    ld.param.u64 %rd_dg, [p_dgin];",
            "    mov.f32 %mv, 0f3F800000;",
        ]
    )
    if has_mask:
        if mask_dt == "uint8":
            lines.extend(
                [
                    "    cvt.u64.u32 %pt, %row; add.u64 %pt, %rd_m, %pt;",
                    "    ld.global.u8 %u8v, [%pt]; cvt.rn.f32.u16 %mv, %u8v; min.f32 %mv, %mv, 0f3F800000;",
                ]
            )
        elif mask_dt == "bfloat16":
            lines.extend(["    mul.wide.u32 %pt, %row, 2; add.u64 %pt, %rd_m, %pt; ld.global.u16 %h0, [%pt]; cvt.f32.bf16 %mv, %h0;"])
        else:
            lines.extend(["    mul.wide.u32 %pt, %row, 4; add.u64 %pt, %rd_m, %pt; ld.global.f32 %mv, [%pt];"])

    lines.extend(["    shl.b32 %in_off, %c, 1;", "    mad.lo.u32 %in_off, %row, %in_off, %c_idx;"])
    for half, rd_d in ((0, "%rd_da"), (1, "%rd_db")):
        if half == 1:
            lines.append("    add.u32 %in_off, %in_off, %c;")
        lines.extend(
            [
                f"    mul.wide.u32 %pt, %idx, 2; add.u64 %pt, {rd_d}, %pt; ld.global.u16 %h0, [%pt]; cvt.f32.bf16 %dv, %h0;",
                "    mul.wide.u32 %pt, %in_off, 2; add.u64 %pt, %rd_p, %pt; ld.global.u16 %h0, [%pt]; cvt.f32.bf16 %pv, %h0;",
                "    mul.wide.u32 %pt, %in_off, 2; add.u64 %pt, %rd_g, %pt; ld.global.u16 %h0, [%pt]; cvt.f32.bf16 %gv, %h0;",
                "    mul.f32 %t, %gv, 0fBFB8AA3B; ex2.approx.f32 %t, %t; add.f32 %t, %t, 0f3F800000; rcp.rn.f32 %sv, %t;",
                "    mul.f32 %dv, %dv, %mv;",
                "    mul.f32 %dpv, %dv, %sv;",
                "    sub.f32 %t, 0f3F800000, %sv;",
                "    mul.f32 %dgv, %dpv, %pv; mul.f32 %dgv, %dgv, %t;",
                "    cvt.rn.bf16.f32 %h0, %dpv; mul.wide.u32 %pt, %in_off, 2; add.u64 %pt, %rd_dp, %pt; st.global.u16 [%pt], %h0;",
                "    cvt.rn.bf16.f32 %h0, %dgv; mul.wide.u32 %pt, %in_off, 2; add.u64 %pt, %rd_dg, %pt; st.global.u16 [%pt], %h0;",
            ]
        )
    lines.extend(["EXIT:", "    ret;", "}", ""])
    return kname, "\n".join(lines)


def generate_sigmoid_mul_ptx(*, target: str, backward: bool) -> tuple[str, str]:
    """Fused ``y = sigmoid(g) * x`` (and analytic backward ``dg, dx``) on BF16 contiguous buffers."""
    kname = f"sleek_eq_sigmul_{'bwd' if backward else 'fwd'}_bf16"
    if not backward:
        ptx = f"""
.version 8.8
.target {target}
.address_size 64

.visible .entry {kname}(
    .param .u64 p_x,
    .param .u64 p_g,
    .param .u64 p_y,
    .param .u32 p_n
) {{
    .reg .pred %p_ok;
    .reg .b16 %h0;
    .reg .u32 %r_tid, %r_cta, %r_ntid, %idx, %n;
    .reg .u64 %rd_x, %rd_g, %rd_y, %pt;
    .reg .f32 %xv, %gv, %sv, %t;

    mov.u32 %r_tid, %tid.x; mov.u32 %r_cta, %ctaid.x; mov.u32 %r_ntid, %ntid.x;
    mad.lo.u32 %idx, %r_cta, %r_ntid, %r_tid;
    ld.param.u32 %n, [p_n];
    setp.ge.u32 %p_ok, %idx, %n;
    @%p_ok bra EXIT;
    ld.param.u64 %rd_x, [p_x]; ld.param.u64 %rd_g, [p_g]; ld.param.u64 %rd_y, [p_y];
    mul.wide.u32 %pt, %idx, 2;
    add.u64 %rd_x, %rd_x, %pt; ld.global.u16 %h0, [%rd_x]; cvt.f32.bf16 %xv, %h0;
    add.u64 %rd_g, %rd_g, %pt; ld.global.u16 %h0, [%rd_g]; cvt.f32.bf16 %gv, %h0;
    mul.f32 %t, %gv, 0fBFB8AA3B; ex2.approx.f32 %t, %t; add.f32 %t, %t, 0f3F800000; rcp.rn.f32 %sv, %t;
    mul.f32 %xv, %xv, %sv;
    cvt.rn.bf16.f32 %h0, %xv;
    add.u64 %rd_y, %rd_y, %pt; st.global.u16 [%rd_y], %h0;
EXIT:
    ret;
}}
"""
        return kname, ptx.strip() + "\n"

    ptx = f"""
.version 8.8
.target {target}
.address_size 64

.visible .entry {kname}(
    .param .u64 p_x,
    .param .u64 p_g,
    .param .u64 p_dy,
    .param .u64 p_dx,
    .param .u64 p_dg,
    .param .u32 p_n
) {{
    .reg .pred %p_ok;
    .reg .b16 %h0;
    .reg .u32 %r_tid, %r_cta, %r_ntid, %idx, %n;
    .reg .u64 %rd_x, %rd_g, %rd_dy, %rd_dx, %rd_dg, %pt;
    .reg .f32 %xv, %gv, %dyv, %sv, %dxv, %dgv, %t;

    mov.u32 %r_tid, %tid.x; mov.u32 %r_cta, %ctaid.x; mov.u32 %r_ntid, %ntid.x;
    mad.lo.u32 %idx, %r_cta, %r_ntid, %r_tid;
    ld.param.u32 %n, [p_n];
    setp.ge.u32 %p_ok, %idx, %n;
    @%p_ok bra EXIT;
    ld.param.u64 %rd_x, [p_x]; ld.param.u64 %rd_g, [p_g]; ld.param.u64 %rd_dy, [p_dy];
    ld.param.u64 %rd_dx, [p_dx]; ld.param.u64 %rd_dg, [p_dg];
    mul.wide.u32 %pt, %idx, 2;
    add.u64 %rd_x, %rd_x, %pt; ld.global.u16 %h0, [%rd_x]; cvt.f32.bf16 %xv, %h0;
    add.u64 %rd_g, %rd_g, %pt; ld.global.u16 %h0, [%rd_g]; cvt.f32.bf16 %gv, %h0;
    add.u64 %rd_dy, %rd_dy, %pt; ld.global.u16 %h0, [%rd_dy]; cvt.f32.bf16 %dyv, %h0;
    mul.f32 %t, %gv, 0fBFB8AA3B; ex2.approx.f32 %t, %t; add.f32 %t, %t, 0f3F800000; rcp.rn.f32 %sv, %t;
    mul.f32 %dxv, %dyv, %sv;
    sub.f32 %t, 0f3F800000, %sv;
    mul.f32 %dgv, %dxv, %xv; mul.f32 %dgv, %dgv, %t;
    cvt.rn.bf16.f32 %h0, %dxv; add.u64 %rd_dx, %rd_dx, %pt; st.global.u16 [%rd_dx], %h0;
    cvt.rn.bf16.f32 %h0, %dgv; add.u64 %rd_dg, %rd_dg, %pt; st.global.u16 [%rd_dg], %h0;
EXIT:
    ret;
}}
"""
    return kname, ptx.strip() + "\n"


def generate_transpose_bhtd_ptx(*, target: str, to_bhtd: bool) -> tuple[str, str]:
    """Transpose ``[B, T, H, D] <-> [B, H, T, D]`` BF16 in one zero-spill PTX kernel."""
    kname = f"sleek_eq_trans_{'bthd_to_bhtd' if to_bhtd else 'bhtd_to_bthd'}"
    ptx = f"""
.version 8.8
.target {target}
.address_size 64

.visible .entry {kname}(
    .param .u64 p_in,
    .param .u64 p_out,
    .param .u32 p_b,
    .param .u32 p_h,
    .param .u32 p_t,
    .param .u32 p_d
) {{
    .reg .pred %p_ok;
    .reg .b16 %h0;
    .reg .u32 %r_tid, %r_cta, %r_ntid, %idx, %total, %b, %h, %t, %d, %bi, %hi, %ti, %di, %tmp, %in_i, %out_i;
    .reg .u64 %rd_in, %rd_out, %pt;

    mov.u32 %r_tid, %tid.x; mov.u32 %r_cta, %ctaid.x; mov.u32 %r_ntid, %ntid.x;
    mad.lo.u32 %idx, %r_cta, %r_ntid, %r_tid;
    ld.param.u32 %b, [p_b]; ld.param.u32 %h, [p_h]; ld.param.u32 %t, [p_t]; ld.param.u32 %d, [p_d];
    mul.lo.u32 %tmp, %b, %h; mul.lo.u32 %tmp, %tmp, %t; mul.lo.u32 %total, %tmp, %d;
    setp.ge.u32 %p_ok, %idx, %total;
    @%p_ok bra EXIT;
    rem.u32 %di, %idx, %d; div.u32 %tmp, %idx, %d;
    rem.u32 %ti, %tmp, %t; div.u32 %tmp, %tmp, %t;
    rem.u32 %hi, %tmp, %h; div.u32 %bi, %tmp, %h;
    mad.lo.u32 %tmp, %bi, %t, %ti;
    mad.lo.u32 %tmp, %tmp, %h, %hi;
    mad.lo.u32 %tmp, %tmp, %d, %di;
    mov.u32 %in_i, {'%tmp' if to_bhtd else '%idx'};
    mov.u32 %out_i, {'%idx' if to_bhtd else '%tmp'};
    ld.param.u64 %rd_in, [p_in]; ld.param.u64 %rd_out, [p_out];
    mul.wide.u32 %pt, %in_i, 2; add.u64 %pt, %rd_in, %pt; ld.global.u16 %h0, [%pt];
    mul.wide.u32 %pt, %out_i, 2; add.u64 %pt, %rd_out, %pt; st.global.u16 [%pt], %h0;
EXIT:
    ret;
}}
"""
    return kname, ptx.strip() + "\n"


def generate_transpose_bnnh_to_bhnn_ptx(*, target: str, to_bhnn: bool, dt: str = "float32") -> tuple[str, str]:
    """Transpose ``[B, N, N, H] <-> [B, H, N, N]`` (FP32 or BF16) for zero-copy ``attention_pair_bias``."""
    eb = 2 if dt == "bfloat16" else 4
    kname = f"sleek_eq_ztrans_{'to_bhnn' if to_bhnn else 'to_bnnh'}_{dt}"
    lines = [
        ".version 8.8",
        f".target {target}",
        ".address_size 64",
        "",
        f".visible .entry {kname}(",
        "    .param .u64 p_in,",
        "    .param .u64 p_out,",
        "    .param .u32 p_b,",
        "    .param .u32 p_nn,",
        "    .param .u32 p_h",
        ") {",
        "    .reg .pred %p_ok;",
        "    .reg .b16 %h0;",
        "    .reg .f32 %f0;",
        "    .reg .u32 %r_tid, %r_cta, %r_ntid, %idx, %total, %b, %nn, %h, %bi, %hi, %ij, %tmp, %in_i, %out_i;",
        "    .reg .u64 %rd_in, %rd_out, %pt;",
        "",
        "    mov.u32 %r_tid, %tid.x; mov.u32 %r_cta, %ctaid.x; mov.u32 %r_ntid, %ntid.x;",
        "    mad.lo.u32 %idx, %r_cta, %r_ntid, %r_tid;",
        "    ld.param.u32 %b, [p_b]; ld.param.u32 %nn, [p_nn]; ld.param.u32 %h, [p_h];",
        "    mul.lo.u32 %tmp, %b, %h; mul.lo.u32 %total, %tmp, %nn;",
        "    setp.ge.u32 %p_ok, %idx, %total;",
        "    @%p_ok bra EXIT;",
        "    rem.u32 %ij, %idx, %nn; div.u32 %tmp, %idx, %nn;",
        "    rem.u32 %hi, %tmp, %h; div.u32 %bi, %tmp, %h;",
        "    mad.lo.u32 %tmp, %bi, %nn, %ij;",
        "    mad.lo.u32 %tmp, %tmp, %h, %hi;",
        f"    mov.u32 %in_i, {'%tmp' if to_bhnn else '%idx'};",
        f"    mov.u32 %out_i, {'%idx' if to_bhnn else '%tmp'};",
        "    ld.param.u64 %rd_in, [p_in]; ld.param.u64 %rd_out, [p_out];",
        f"    mul.wide.u32 %pt, %in_i, {eb}; add.u64 %pt, %rd_in, %pt;",
        "    ld.global.u16 %h0, [%pt];" if dt == "bfloat16" else "    ld.global.f32 %f0, [%pt];",
        f"    mul.wide.u32 %pt, %out_i, {eb}; add.u64 %pt, %rd_out, %pt;",
        "    st.global.u16 [%pt], %h0;" if dt == "bfloat16" else "    st.global.f32 [%pt], %f0;",
        "EXIT:",
        "    ret;",
        "}",
        "",
    ]
    return kname, "\n".join(lines)


def generate_add_inplace_bf16_ptx(*, target: str) -> tuple[str, str]:
    """Elementwise ``dst[i] = bf16(f32(a[i]) + f32(b[i]))``."""
    kname = "sleek_eq_add_bf16"
    ptx = f"""
.version 8.8
.target {target}
.address_size 64

.visible .entry {kname}(
    .param .u64 p_a,
    .param .u64 p_b,
    .param .u64 p_out,
    .param .u32 p_n
) {{
    .reg .pred %p_ok;
    .reg .b16 %h0, %h1;
    .reg .u32 %r_tid, %r_cta, %r_ntid, %idx, %n;
    .reg .u64 %rd_a, %rd_b, %rd_o, %pt;
    .reg .f32 %fa, %fb;

    mov.u32 %r_tid, %tid.x; mov.u32 %r_cta, %ctaid.x; mov.u32 %r_ntid, %ntid.x;
    mad.lo.u32 %idx, %r_cta, %r_ntid, %r_tid;
    ld.param.u32 %n, [p_n];
    setp.ge.u32 %p_ok, %idx, %n;
    @%p_ok bra EXIT;
    ld.param.u64 %rd_a, [p_a]; ld.param.u64 %rd_b, [p_b]; ld.param.u64 %rd_o, [p_out];
    mul.wide.u32 %pt, %idx, 2;
    add.u64 %rd_a, %rd_a, %pt; ld.global.u16 %h0, [%rd_a]; cvt.f32.bf16 %fa, %h0;
    add.u64 %rd_b, %rd_b, %pt; ld.global.u16 %h1, [%rd_b]; cvt.f32.bf16 %fb, %h1;
    add.f32 %fa, %fa, %fb;
    cvt.rn.bf16.f32 %h0, %fa;
    add.u64 %rd_o, %rd_o, %pt; st.global.u16 [%rd_o], %h0;
EXIT:
    ret;
}}
"""
    return kname, ptx.strip() + "\n"


def generate_cast_bf16_f32_ptx(*, target: str, to_f32: bool) -> tuple[str, str]:
    """Elementwise ``bf16 <-> f32`` cast."""
    kname = f"sleek_eq_cast_{'bf16_to_f32' if to_f32 else 'f32_to_bf16'}"
    if to_f32:
        body = (
            "    mul.wide.u32 %pt, %idx, 2; add.u64 %rd_in, %rd_in, %pt; ld.global.u16 %h0, [%rd_in]; cvt.f32.bf16 %f0, %h0;\n"
            "    mul.wide.u32 %pt, %idx, 4; add.u64 %rd_out, %rd_out, %pt; st.global.f32 [%rd_out], %f0;"
        )
    else:
        body = (
            "    mul.wide.u32 %pt, %idx, 4; add.u64 %rd_in, %rd_in, %pt; ld.global.f32 %f0, [%rd_in]; cvt.rn.bf16.f32 %h0, %f0;\n"
            "    mul.wide.u32 %pt, %idx, 2; add.u64 %rd_out, %rd_out, %pt; st.global.u16 [%rd_out], %h0;"
        )
    ptx = f"""
.version 8.8
.target {target}
.address_size 64

.visible .entry {kname}(
    .param .u64 p_in,
    .param .u64 p_out,
    .param .u32 p_n
) {{
    .reg .pred %p_ok;
    .reg .b16 %h0;
    .reg .f32 %f0;
    .reg .u32 %r_tid, %r_cta, %r_ntid, %idx, %n;
    .reg .u64 %rd_in, %rd_out, %pt;

    mov.u32 %r_tid, %tid.x; mov.u32 %r_cta, %ctaid.x; mov.u32 %r_ntid, %ntid.x;
    mad.lo.u32 %idx, %r_cta, %r_ntid, %r_tid;
    ld.param.u32 %n, [p_n];
    setp.ge.u32 %p_ok, %idx, %n;
    @%p_ok bra EXIT;
    ld.param.u64 %rd_in, [p_in]; ld.param.u64 %rd_out, [p_out];
{body}
EXIT:
    ret;
}}
"""
    return kname, ptx.strip() + "\n"


def generate_colsum_2d_ptx(*, target: str, dt_in: str, dt_out: str) -> tuple[str, str]:
    """Deterministic ascending column sum ``out[d] = sum_m x[m, d]`` for bias & partial-dw reductions."""
    kname = f"sleek_eq_colsum_{dt_in}_{dt_out}"
    eb_in = 2 if dt_in == "bfloat16" else 4
    eb_out = 2 if dt_out == "bfloat16" else 4
    lines = [
        ".version 8.8",
        f".target {target}",
        ".address_size 64",
        "",
        f".visible .entry {kname}(",
        "    .param .u64 p_x,",
        "    .param .u64 p_out,",
        "    .param .u32 p_m,",
        "    .param .u32 p_d",
        ") {",
        "    .reg .pred %p_ok;",
        "    .reg .b16 %h0;",
        "    .reg .u32 %r_tid, %r_cta, %r_ntid, %col, %m, %d, %r;",
        "    .reg .u64 %rd_x, %rd_o, %off, %stride, %pt;",
        "    .reg .f32 %acc, %v;",
        "",
        "    mov.u32 %r_tid, %tid.x; mov.u32 %r_cta, %ctaid.x; mov.u32 %r_ntid, %ntid.x;",
        "    mad.lo.u32 %col, %r_cta, %r_ntid, %r_tid;",
        "    ld.param.u32 %d, [p_d];",
        "    setp.ge.u32 %p_ok, %col, %d;",
        "    @%p_ok bra EXIT;",
        "    ld.param.u64 %rd_x, [p_x]; ld.param.u64 %rd_o, [p_out]; ld.param.u32 %m, [p_m];",
        f"    mul.wide.u32 %stride, %d, {eb_in};",
        f"    mul.wide.u32 %off, %col, {eb_in}; add.u64 %off, %rd_x, %off;",
        "    mov.f32 %acc, 0f00000000; mov.u32 %r, 0;",
        "LOOP_R:",
        "    setp.ge.u32 %p_ok, %r, %m; @%p_ok bra DONE_R;",
    ]
    lines.extend(emit_ld_elem(dt_in, "%v", "%off"))
    lines.extend(["    add.f32 %acc, %acc, %v;", "    add.u64 %off, %off, %stride;", "    add.u32 %r, %r, 1;", "    bra LOOP_R;", "DONE_R:"])
    lines.append(f"    mul.wide.u32 %pt, %col, {eb_out}; add.u64 %pt, %rd_o, %pt;")
    lines.extend(emit_st_elem(dt_out, "%acc", "%pt"))
    lines.extend(["EXIT:", "    ret;", "}", ""])
    return kname, "\n".join(lines)


def generate_small_gemm_bf16_ptx(
    *, target: str, trans_a: bool, trans_b: bool, dt_out: str = "bfloat16", has_bias: bool = False
) -> tuple[str, str]:
    """General-shape zero-spill BF16 GEMM fallback for narrow dims (e.g. ``H=4`` in ``attention_pair_bias``)."""
    kname = f"sleek_eq_gemm_sm_{'T' if trans_a else 'N'}{'T' if trans_b else 'N'}_{dt_out}{'_b' if has_bias else ''}"
    lines = [
        ".version 8.8",
        f".target {target}",
        ".address_size 64",
        "",
        f".visible .entry {kname}(",
        "    .param .u64 p_a,",
        "    .param .u64 p_b,",
    ]
    if has_bias:
        lines.append("    .param .u64 p_bias,")
    lines.extend(
        [
            "    .param .u64 p_c,",
            "    .param .u32 p_m,",
            "    .param .u32 p_n,",
            "    .param .u32 p_k",
            ") {",
            "    .reg .pred %p_ok;",
            "    .reg .b16 %h0;",
            "    .reg .u32 %r_tid, %r_bx, %r_ntid, %total, %elem, %row, %col, %m, %n, %k, %ki, %idx;",
            "    .reg .u64 %rd_a, %rd_b, %rd_bias, %rd_c, %pt;",
            "    .reg .f32 %acc, %va, %vb, %vbias;",
            "",
            "    mov.u32 %r_tid, %tid.x; mov.u32 %r_bx, %ctaid.x; mov.u32 %r_ntid, %ntid.x;",
            "    mad.lo.u32 %elem, %r_bx, %r_ntid, %r_tid;",
            "    ld.param.u32 %m, [p_m]; ld.param.u32 %n, [p_n]; ld.param.u32 %k, [p_k];",
            "    mul.lo.u32 %total, %m, %n;",
            "    setp.ge.u32 %p_ok, %elem, %total; @%p_ok bra EXIT;",
            "    div.u32 %row, %elem, %n;",
            "    rem.u32 %col, %elem, %n;",
            "    ld.param.u64 %rd_a, [p_a]; ld.param.u64 %rd_b, [p_b]; ld.param.u64 %rd_c, [p_c];",
        ]
    )
    if has_bias:
        lines.append("    ld.param.u64 %rd_bias, [p_bias];")
    lines.extend(
        [
            "    mov.f32 %acc, 0f00000000;",
            "    mov.u32 %ki, 0;",
            "LOOP_K:",
            "    setp.ge.u32 %p_ok, %ki, %k; @%p_ok bra DONE_K;",
            "    mad.lo.u32 %idx, %ki, %m, %row;" if trans_a else "    mad.lo.u32 %idx, %row, %k, %ki;",
            "    mul.wide.u32 %pt, %idx, 2; add.u64 %pt, %rd_a, %pt; ld.global.u16 %h0, [%pt]; cvt.f32.bf16 %va, %h0;",
            "    mad.lo.u32 %idx, %col, %k, %ki;" if trans_b else "    mad.lo.u32 %idx, %ki, %n, %col;",
            "    mul.wide.u32 %pt, %idx, 2; add.u64 %pt, %rd_b, %pt; ld.global.u16 %h0, [%pt]; cvt.f32.bf16 %vb, %h0;",
            "    fma.rn.f32 %acc, %va, %vb, %acc;",
            "    add.u32 %ki, %ki, 1; bra LOOP_K;",
            "DONE_K:",
        ]
    )
    if has_bias:
        lines.extend(
            [
                "    mul.wide.u32 %pt, %col, 2; add.u64 %pt, %rd_bias, %pt; ld.global.u16 %h0, [%pt]; cvt.f32.bf16 %vbias, %h0;",
                "    add.f32 %acc, %acc, %vbias;",
            ]
        )
    eb_o = 2 if dt_out == "bfloat16" else 4
    lines.append(f"    mad.lo.u32 %idx, %row, %n, %col; mul.wide.u32 %pt, %idx, {eb_o}; add.u64 %pt, %rd_c, %pt;")
    lines.extend(emit_st_elem(dt_out, "%acc", "%pt"))
    lines.extend(["EXIT:", "    ret;", "}", ""])
    return kname, "\n".join(lines)


def generate_small_gemm_kred_bf16_ptx(*, target: str, dt_out: str = "bfloat16") -> tuple[str, str]:
    """CTA-parallel K-reduction GEMM ``C[M, N] = A^T @ B`` for small ``M*N`` and huge ``K`` (e.g. ``dw_z``)."""
    kname = f"sleek_eq_gemm_kred_TN_{dt_out}"
    eb_o = 2 if dt_out == "bfloat16" else 4
    lines = [
        ".version 8.8",
        f".target {target}",
        ".address_size 64",
        "",
        f".visible .entry {kname}(",
        "    .param .u64 p_a,",
        "    .param .u64 p_b,",
        "    .param .u64 p_c,",
        "    .param .u32 p_m,",
        "    .param .u32 p_n,",
        "    .param .u32 p_k",
        ") {",
        "    .shared .align 4 .f32 sm_r[8];",
        "    .reg .pred %p_ok, %p_l0;",
        "    .reg .b16 %h0;",
        "    .reg .u32 %r_tid, %lane, %warp, %out_i, %row, %col, %m, %n, %k, %ki, %idx;",
        "    .reg .u64 %rd_a, %rd_b, %rd_c, %pt;",
        "    .reg .f32 %acc, %va, %vb, %sh;",
        "",
        "    mov.u32 %r_tid, %tid.x;",
        "    and.b32 %lane, %r_tid, 31;",
        "    shr.u32 %warp, %r_tid, 5;",
        "    mov.u32 %out_i, %ctaid.x;",
        "    ld.param.u32 %m, [p_m]; ld.param.u32 %n, [p_n]; ld.param.u32 %k, [p_k];",
        "    div.u32 %row, %out_i, %n;",
        "    rem.u32 %col, %out_i, %n;",
        "    ld.param.u64 %rd_a, [p_a]; ld.param.u64 %rd_b, [p_b]; ld.param.u64 %rd_c, [p_c];",
        "    mov.f32 %acc, 0f00000000;",
        "    mov.u32 %ki, %r_tid;",
        "LOOP_K:",
        "    setp.ge.u32 %p_ok, %ki, %k; @%p_ok bra DONE_K;",
        "    mad.lo.u32 %idx, %ki, %m, %row;",
        "    mul.wide.u32 %pt, %idx, 2; add.u64 %pt, %rd_a, %pt; ld.global.u16 %h0, [%pt]; cvt.f32.bf16 %va, %h0;",
        "    mad.lo.u32 %idx, %ki, %n, %col;",
        "    mul.wide.u32 %pt, %idx, 2; add.u64 %pt, %rd_b, %pt; ld.global.u16 %h0, [%pt]; cvt.f32.bf16 %vb, %h0;",
        "    fma.rn.f32 %acc, %va, %vb, %acc;",
        "    add.u32 %ki, %ki, 256; bra LOOP_K;",
        "DONE_K:",
    ]
    lines.extend(emit_warp_reduce_sum("%acc", "%sh"))
    lines.extend(
        [
            "    setp.eq.u32 %p_l0, %lane, 0;",
            "    @!%p_l0 bra AF_S;",
            "    mul.wide.u32 %pt, %warp, 4; mov.u64 %rd_a, sm_r; add.u64 %rd_a, %rd_a, %pt; st.shared.f32 [%rd_a], %acc;",
            "AF_S:",
            "    bar.sync 0;",
            "    setp.eq.u32 %p_l0, %r_tid, 0;",
            "    @!%p_l0 bra EXIT;",
            "    ld.shared.f32 %acc, [sm_r+0];",
        ]
    )
    for wi in range(1, 8):
        lines.append(f"    ld.shared.f32 %sh, [sm_r+{wi * 4}]; add.f32 %acc, %acc, %sh;")
    lines.append(f"    mul.wide.u32 %pt, %out_i, {eb_o}; add.u64 %pt, %rd_c, %pt;")
    lines.extend(emit_st_elem(dt_out, "%acc", "%pt"))
    lines.extend(["EXIT:", "    ret;", "}", ""])
    return kname, "\n".join(lines)


@functools.lru_cache(maxsize=64)
def compile_eq_aux_cubin(target: str, kind: str, arg1: Any = "", arg2: Any = "", allow_spill: bool = False):
    if kind == "ln_fwd":
        kn, ptx = generate_layernorm_fwd_ptx(target=target, dt_w=str(arg1))
    elif kind == "ln_bwd":
        kn, ptx = generate_layernorm_bwd_ptx(target=target, dt_w=str(arg1))
    elif kind == "rmsnorm_fwd":
        kn, ptx = generate_rmsnorm_fwd_ptx(target=target, dt_w=str(arg1))
    elif kind == "rmsnorm_bwd":
        kn, ptx = generate_rmsnorm_bwd_ptx(target=target, dt_w=str(arg1))
    elif kind == "trimul_pack":
        kn, ptx = generate_trimul_gate_pack_ptx(target=target, has_mask=bool(arg1), mask_dt=str(arg2))
    elif kind == "trimul_bwd":
        kn, ptx = generate_trimul_gate_bwd_ptx(target=target, has_mask=bool(arg1), mask_dt=str(arg2))
    elif kind == "sigmul":
        kn, ptx = generate_sigmoid_mul_ptx(target=target, backward=bool(arg1))
    elif kind == "trans_bhtd":
        kn, ptx = generate_transpose_bhtd_ptx(target=target, to_bhtd=bool(arg1))
    elif kind == "ztrans":
        kn, ptx = generate_transpose_bnnh_to_bhnn_ptx(target=target, to_bhnn=bool(arg1), dt=str(arg2))
    elif kind == "add_bf16":
        kn, ptx = generate_add_inplace_bf16_ptx(target=target)
    elif kind == "cast":
        kn, ptx = generate_cast_bf16_f32_ptx(target=target, to_f32=bool(arg1))
    elif kind == "colsum":
        kn, ptx = generate_colsum_2d_ptx(target=target, dt_in=str(arg1), dt_out=str(arg2))
    elif kind == "gemm_sm":
        ta, tb, dto, hb = arg1
        kn, ptx = generate_small_gemm_bf16_ptx(
            target=target, trans_a=bool(ta), trans_b=bool(tb), dt_out=str(dto), has_bias=bool(hb)
        )
    elif kind == "gemm_kred":
        kn, ptx = generate_small_gemm_kred_bf16_ptx(target=target, dt_out=str(arg1))
    else:
        raise ValueError(f"Unknown aux kernel kind: {kind!r}")
    cubin, stats = compile_ptx_to_cubin(ptx, target=target, allow_spill=allow_spill)
    return kn, cubin, stats, ptx


def get_eq_aux_kernel(target: str | None, kind: str, arg1: Any = "", arg2: Any = "") -> Any:
    tgt = str(resolve_target(target, fallback="sm_100f") or "sm_100f")
    kn, c, _, _ = compile_eq_aux_cubin(tgt, kind, arg1, arg2, False)
    return get_native_kernel("eq_aux", (tgt, kind, arg1, arg2), kn, c)
