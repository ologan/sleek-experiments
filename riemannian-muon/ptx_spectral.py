# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Pure-PTX 8.8 zero-spill Blackwell kernels for spectral & Riemannian matrix optimizers.

Clean-room PTX 8.8 primitives built strictly on public ``sleek.ptx`` and ``sleek_ptx`` APIs
(``SLEEK_DSL_BLOCK=torch`` clean, zero ``sleek._*`` private imports, strict ``0 B`` local-memory
stack spills and ``sleek_ptx`` ``fence_lint`` clean across ``sm_120a``, ``sm_100f``, and
``sm_103f``):

1. **Deterministic Frobenius Normalization** (zero float atomics, zero host sync):
   - ``frob_row_sq_ptx``: 8-warp CTA reduction per row -> ``row_sq[M]``.
   - ``frob_finalize_inv_ptx``: 8-warp CTA reduction over ``row_sq`` ->
     ``inv_norm = 1 / (safety_factor * sqrt(sum) + eps)``.
   - ``frob_scale_ptx``: elementwise ``Y = X * inv_norm_buf[0]``.
2. **Symmetry-Exploiting Spectral Gram & Quintic Polynomial Primitives**:
   - ``sym_gram_ptx``: Fused BF16/FP32 symmetric Gram ``G = X @ X^T`` launching strictly
     ``T*(T+1)//2`` upper-triangular ``32x32`` tiles (~50% fewer CTAs & FLOPs than general GEMM)
     with bit-exact upper/lower mirror store.
   - ``sym_poly_quad_ptx``: Fused symmetric quadratic combiner ``B = b*G + c*(G @ G^T)`` in a
     single ``T*(T+1)//2`` upper-triangular pass (zero ``G^2`` HBM write), parameterized at
     runtime by ``(b, c)`` to serve Vanilla Muon, Polar Express (``arXiv:2505.16932``), and
     Gram Newton-Schulz with one compiled cubin.
   - ``poly_apply_gemm_ptx``: Fused residual polynomial combiner GEMM
     ``Y = a*C + beta*(B @ X)`` (serves ``Y = a_k*X + B_k@X``, Gram-NS ``Q``/``R`` updates and
     restarts, Stiefel tangent projection ``T = G - W @ S``, iMuon horizontal ``H = G - W @ P``,
     and Skewon ``Y @ W`` / ``Y @ (Y @ W)``).
3. **Riemannian Stiefel & Oblique Manifold Primitives**:
   - ``stiefel_sym_skew_wtg_ptx``: Single upper-triangular pass computing ``P = W^T G`` together
     with exact symmetric ``S = 0.5*(W^T G + G^T W)`` and exact skew-symmetric
     ``Omega = 0.5*(W^T G - G^T W)`` for iMuon (``arXiv:2605.09238``) and Stiefel tangent
     projection.
   - ``skewon_skew_gwt_ptx``: Single upper-triangular pass computing the closed-form Skewon
     (``arXiv:2608.06218``) skew-symmetric generator ``A = 0.5*(G W^T - W G^T)`` with exact
     skew-mirror stores.
   - ``mano_oblique_step_ptx``: Single-launch fused Oblique-manifold step (``arXiv:2601.23000``)
     combining EMA momentum, column-wise tangent projection, tangent unit normalization, and
     unit-sphere column retraction in one 8-warp CTA per column (``32 B`` SMEM, zero GEMMs).
4. **Graph-Safe Utility Primitives**:
   - ``linear_combine3_ptx``: Coalesced ``Out = c0*A + c1*B + c2*C`` (for closed-form Skewon
     Cayley/geodesic retractions and auxiliary combinations).
   - ``momentum_ema_ptx``: Graph-safe EMA momentum update with device ``clip_scale`` pointer
     (plus optional Nesterov output ``X_0 = g_scaled + beta * M_new``).
   - ``param_step_ptx``: Graph-safe Euclidean decoupled weight-decay + update step reading
     device ``lr`` pointer.
   - ``identity_init_ptx``: Zero-host-sync ``Q = I_r`` initializer for Gram-NS restarts.
   - ``transpose_2d_ptx``: Bank-conflict-free ``16x16`` SMEM-padded 2-D matrix transpose.
"""
from __future__ import annotations

import math
from typing import Any

import sleek_ptx
from sleek.ptx import (
    NativeKernel,
    compile_ptx_to_cubin,
    emit_cta_reduce_sum_256,
    emit_ld_elem,
    emit_st_elem,
    f32_hex,
    get_native_kernel,
    resolve_stream,
    resolve_target,
)

__all__ = [
    "BLACKWELL_TARGETS",
    "TILE_K",
    "TILE_MN",
    "compile_all_spectral_kernels",
    "compile_spectral_kernel",
    "frob_finalize_inv_ptx",
    "frob_row_sq_ptx",
    "frob_scale_ptx",
    "identity_init_ptx",
    "launch_frob_normalize",
    "launch_identity_init",
    "launch_linear_combine3",
    "launch_mano_oblique_step",
    "launch_momentum_ema",
    "launch_param_step",
    "launch_poly_apply_gemm",
    "launch_skewon_cayley_step",
    "launch_skewon_skew_gwt",
    "launch_stiefel_sym_skew_wtg",
    "launch_sym_gram",
    "launch_sym_poly_quad",
    "launch_transpose_2d",
    "linear_combine3_ptx",
    "mano_oblique_step_ptx",
    "momentum_ema_ptx",
    "param_step_ptx",
    "poly_apply_gemm_ptx",
    "skewon_cayley_step_ptx",
    "skewon_skew_gwt_ptx",
    "stiefel_sym_skew_wtg_ptx",
    "sym_gram_ptx",
    "sym_poly_quad_ptx",
    "transpose_2d_ptx",
    "upper_tri_tile_count",
]

BLACKWELL_TARGETS: tuple[str, ...] = ("sm_120a", "sm_100f", "sm_103f")
TILE_MN = 32
TILE_K = 16

_F32_ZERO = f32_hex(0.0)
_F32_ONE = f32_hex(1.0)
_F32_HALF = f32_hex(0.5)
_F32_QUARTER = f32_hex(0.25)
_F64_ONE = "0d3FF0000000000000"
_F64_HALF = "0d3FE0000000000000"


def _norm_dt(dt: str) -> str:
    s = str(dt).strip().lower()
    if s in ("bfloat16", "bf16"):
        return "bfloat16"
    if s in ("float32", "f32"):
        return "float32"
    raise ValueError(f"Unsupported spectral kernel dtype {dt!r}; expected 'bfloat16' or 'float32'")


def _dt_tag(dt: str) -> str:
    return "bf16" if _norm_dt(dt) == "bfloat16" else "f32"


def _elem_bytes(dt: str) -> int:
    return 2 if _norm_dt(dt) == "bfloat16" else 4


def upper_tri_tile_count(dim: int, tile: int = TILE_MN) -> int:
    """Exact number of upper-triangular ``tile x tile`` blocks covering a ``dim x dim`` matrix."""
    t = max(1, (int(dim) + int(tile) - 1) // int(tile))
    return (t * (t + 1)) // 2


def _emit_tri_tile_decode(
    lines: list[str],
    *,
    bid_reg: str = "%bid",
    tile_i_reg: str = "%tile_i",
    tile_j_reg: str = "%tile_j",
) -> None:
    """Emit exact 1-to-1 upper-triangular CTA decoding: ``bid -> (tile_i, tile_j)`` with ``tile_i <= tile_j``.

    Uses exact FP64 ``floor((sqrt(8*bid + 1) - 1) / 2)`` followed by two integer boundary guards
    so every ``u32`` block index decodes bit-exactly without wasted lower-triangle CTA launches.
    """
    lines.extend(
        [
            f"    mul.wide.u32 %rd_k8, {bid_reg}, 8;",
            "    add.u64 %rd_k8, %rd_k8, 1;",
            "    cvt.rn.f64.u64 %fd_k8, %rd_k8;",
            "    sqrt.rn.f64 %fd_sq, %fd_k8;",
            f"    sub.f64 %fd_sq, %fd_sq, {_F64_ONE};",
            f"    mul.f64 %fd_sq, %fd_sq, {_F64_HALF};",
            f"    cvt.rzi.u32.f64 {tile_j_reg}, %fd_sq;",
            f"    cvt.u64.u32 %rd_bid, {bid_reg};",
            f"    add.u32 %r_t1, {tile_j_reg}, 1;",
            f"    add.u32 %r_t2, {tile_j_reg}, 2;",
            "    mul.wide.u32 %rd_tri, %r_t1, %r_t2;",
            "    shr.u64 %rd_tri, %rd_tri, 1;",
            "    setp.le.u64 %p_tri, %rd_tri, %rd_bid;",
            f"    @%p_tri add.u32 {tile_j_reg}, {tile_j_reg}, 1;",
            f"    add.u32 %r_t1, {tile_j_reg}, 1;",
            f"    mul.wide.u32 %rd_tri, {tile_j_reg}, %r_t1;",
            "    shr.u64 %rd_tri, %rd_tri, 1;",
            "    setp.gt.u64 %p_tri, %rd_tri, %rd_bid;",
            f"    @%p_tri sub.u32 {tile_j_reg}, {tile_j_reg}, 1;",
            f"    add.u32 %r_t1, {tile_j_reg}, 1;",
            f"    mul.wide.u32 %rd_tri, {tile_j_reg}, %r_t1;",
            "    shr.u64 %rd_tri, %rd_tri, 1;",
            "    sub.u64 %rd_c, %rd_bid, %rd_tri;",
            f"    cvt.u32.u64 {tile_i_reg}, %rd_c;",
        ]
    )


# ---------------------------------------------------------------------------
# 1. Deterministic Frobenius Normalization Kernels (0 atomics, 0 host syncs)
# ---------------------------------------------------------------------------


def frob_row_sq_ptx(target: str, *, dtype: str = "bfloat16") -> tuple[str, str]:
    """Generate PTX 8.8 for deterministic 8-warp per-row sum-of-squares ``row_sq[r] = sum_c X[r, c]^2``."""
    dt = _norm_dt(dtype)
    eb = _elem_bytes(dt)
    kname = f"sleek_rm_frob_row_sq_{_dt_tag(dt)}"
    lines: list[str] = [
        ".version 8.8",
        f".target {target}",
        ".address_size 64",
        "",
        f".visible .entry {kname}(",
        "    .param .u64 p_x,",
        "    .param .u64 p_row_sq,",
        "    .param .u32 p_rows,",
        "    .param .u32 p_cols",
        ") {",
        "    .shared .align 4 .f32 sm_red[8];",
        "    .reg .pred %p_l0, %p_loop;",
        "    .reg .b16 %h0;",
        "    .reg .u32 %r_tid, %row, %rows, %cols, %c, %lane, %warp;",
        "    .reg .u64 %rd_x, %rd_out, %rd_row, %rd_off, %tmp_rd0, %p_off;",
        "    .reg .f32 %acc, %val, %sh;",
        "",
        "    mov.u32 %row, %ctaid.x;",
        "    ld.param.u32 %rows, [p_rows];",
        "    setp.ge.u32 %p_l0, %row, %rows;",
        "    @%p_l0 bra EXIT;",
        "",
        "    ld.param.u64 %rd_x, [p_x];",
        "    ld.param.u64 %rd_out, [p_row_sq];",
        "    ld.param.u32 %cols, [p_cols];",
        "    mov.u32 %r_tid, %tid.x;",
        "    and.b32 %lane, %r_tid, 31;",
        "    shr.u32 %warp, %r_tid, 5;",
        "    mul.wide.u32 %rd_row, %row, %cols;",
        f"    mul.lo.u64 %rd_row, %rd_row, {eb};",
        "    add.u64 %rd_x, %rd_x, %rd_row;",
        f"    mov.f32 %acc, {_F32_ZERO};",
        "    mov.u32 %c, %r_tid;",
        "LOOP_C:",
        "    setp.ge.u32 %p_loop, %c, %cols;",
        "    @%p_loop bra DONE_C;",
        f"    mul.wide.u32 %rd_off, %c, {eb};",
        "    add.u64 %rd_off, %rd_x, %rd_off;",
        *emit_ld_elem(dt, "%val", "%rd_off", "%h0"),
        "    fma.rn.f32 %acc, %val, %val, %acc;",
        "    add.u32 %c, %c, 256;",
        "    bra LOOP_C;",
        "DONE_C:",
        *emit_cta_reduce_sum_256("%acc", "sm_red", label="AFTER_ROW_RED_ST"),
        "    setp.eq.u32 %p_l0, %r_tid, 0;",
        "    @!%p_l0 bra EXIT;",
        "    mul.wide.u32 %rd_off, %row, 4;",
        "    add.u64 %rd_out, %rd_out, %rd_off;",
        "    st.global.f32 [%rd_out], %acc;",
        "EXIT:",
        "    ret;",
        "}",
    ]
    return kname, "\n".join(lines) + "\n"


def frob_finalize_inv_ptx(target: str) -> tuple[str, str]:
    """Generate PTX 8.8 for 1-CTA deterministic ``inv_norm[0] = 1 / (safety_factor * sqrt(sum(row_sq)) + eps)``."""
    kname = "sleek_rm_frob_finalize_inv"
    lines: list[str] = [
        ".version 8.8",
        f".target {target}",
        ".address_size 64",
        "",
        f".visible .entry {kname}(",
        "    .param .u64 p_row_sq,",
        "    .param .u64 p_inv_norm,",
        "    .param .u32 p_rows,",
        "    .param .f32 p_safety,",
        "    .param .f32 p_eps",
        ") {",
        "    .shared .align 4 .f32 sm_red[8];",
        "    .reg .pred %p_l0, %p_loop;",
        "    .reg .u32 %r_tid, %rows, %i, %lane, %warp;",
        "    .reg .u64 %rd_in, %rd_out, %rd_off, %tmp_rd0, %p_off;",
        "    .reg .f32 %acc, %val, %sh, %safety, %eps, %norm, %denom, %inv;",
        "",
        "    ld.param.u64 %rd_in, [p_row_sq];",
        "    ld.param.u64 %rd_out, [p_inv_norm];",
        "    ld.param.u32 %rows, [p_rows];",
        "    ld.param.f32 %safety, [p_safety];",
        "    ld.param.f32 %eps, [p_eps];",
        "    mov.u32 %r_tid, %tid.x;",
        "    and.b32 %lane, %r_tid, 31;",
        "    shr.u32 %warp, %r_tid, 5;",
        f"    mov.f32 %acc, {_F32_ZERO};",
        "    mov.u32 %i, %r_tid;",
        "LOOP_R:",
        "    setp.ge.u32 %p_loop, %i, %rows;",
        "    @%p_loop bra DONE_R;",
        "    mul.wide.u32 %rd_off, %i, 4;",
        "    add.u64 %rd_off, %rd_in, %rd_off;",
        "    ld.global.f32 %val, [%rd_off];",
        "    add.f32 %acc, %acc, %val;",
        "    add.u32 %i, %i, 256;",
        "    bra LOOP_R;",
        "DONE_R:",
        *emit_cta_reduce_sum_256("%acc", "sm_red", label="AFTER_FIN_RED_ST"),
        "    setp.eq.u32 %p_l0, %r_tid, 0;",
        "    @!%p_l0 bra EXIT;",
        "    sqrt.rn.f32 %norm, %acc;",
        "    fma.rn.f32 %denom, %safety, %norm, %eps;",
        f"    div.rn.f32 %inv, {_F32_ONE}, %denom;",
        "    st.global.f32 [%rd_out], %inv;",
        "EXIT:",
        "    ret;",
        "}",
    ]
    return kname, "\n".join(lines) + "\n"


def frob_scale_ptx(
    target: str,
    *,
    in_dtype: str = "bfloat16",
    out_dtype: str = "bfloat16",
) -> tuple[str, str]:
    """Generate PTX 8.8 scaling ``Y[i] = X[i] * inv_norm_buf[0]`` (zero host sync)."""
    idt = _norm_dt(in_dtype)
    odt = _norm_dt(out_dtype)
    ieb = _elem_bytes(idt)
    oeb = _elem_bytes(odt)
    kname = f"sleek_rm_frob_scale_{_dt_tag(idt)}_{_dt_tag(odt)}"
    lines: list[str] = [
        ".version 8.8",
        f".target {target}",
        ".address_size 64",
        "",
        f".visible .entry {kname}(",
        "    .param .u64 p_x,",
        "    .param .u64 p_y,",
        "    .param .u64 p_inv_norm,",
        "    .param .u32 p_numel",
        ") {",
        "    .reg .pred %p_oob;",
        "    .reg .b16 %h0;",
        "    .reg .u32 %idx, %numel, %r_ctaid, %r_tid;",
        "    .reg .u64 %rd_x, %rd_y, %rd_sc, %rd_off;",
        "    .reg .f32 %inv, %val;",
        "",
        "    mov.u32 %r_ctaid, %ctaid.x;",
        "    mov.u32 %r_tid, %tid.x;",
        "    mad.lo.u32 %idx, %r_ctaid, 256, %r_tid;",
        "    ld.param.u32 %numel, [p_numel];",
        "    setp.ge.u32 %p_oob, %idx, %numel;",
        "    @%p_oob bra EXIT;",
        "",
        "    ld.param.u64 %rd_x, [p_x];",
        "    ld.param.u64 %rd_y, [p_y];",
        "    ld.param.u64 %rd_sc, [p_inv_norm];",
        "    ld.global.f32 %inv, [%rd_sc];",
        f"    mul.wide.u32 %rd_off, %idx, {ieb};",
        "    add.u64 %rd_off, %rd_x, %rd_off;",
        *emit_ld_elem(idt, "%val", "%rd_off", "%h0"),
        "    mul.f32 %val, %val, %inv;",
        f"    mul.wide.u32 %rd_off, %idx, {oeb};",
        "    add.u64 %rd_off, %rd_y, %rd_off;",
        *emit_st_elem(odt, "%val", "%rd_off", "%h0"),
        "EXIT:",
        "    ret;",
        "}",
    ]
    return kname, "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# 2. Fused Symmetry-Exploiting Gram & Quintic Polynomial Kernels
# ---------------------------------------------------------------------------


def sym_gram_ptx(
    target: str,
    *,
    in_dtype: str = "bfloat16",
    out_dtype: str = "bfloat16",
) -> tuple[str, str]:
    """Generate PTX 8.8 for upper-triangle fused symmetric Gram ``G = X @ X^T`` (``[M, K] -> [M, M]``).

    Launches strictly ``T*(T+1)//2`` CTAs (``T = ceil(M / 32)``), achieving nearly ``2x`` fewer
    FLOPs and global reads than general GEMM, and mirror-stores ``G[j, i] = G[i, j]`` for
    bit-exact matrix symmetry.
    """
    idt = _norm_dt(in_dtype)
    odt = _norm_dt(out_dtype)
    ieb = _elem_bytes(idt)
    oeb = _elem_bytes(odt)
    kname = f"sleek_rm_sym_gram_{_dt_tag(idt)}_{_dt_tag(odt)}"
    lines: list[str] = [
        ".version 8.8",
        f".target {target}",
        ".address_size 64",
        "",
        f".visible .entry {kname}(",
        "    .param .u64 p_x,",
        "    .param .u64 p_g,",
        "    .param .u32 p_m,",
        "    .param .u32 p_k",
        ") {",
        "    .shared .align 16 .f32 smA[512];",
        "    .shared .align 16 .f32 smB[512];",
        "    .reg .pred %p_tri, %p_kloop, %p_in, %p_kk, %p_ok, %p_le, %p_lt;",
        "    .reg .b16 %h0;",
        "    .reg .u32 %bid, %r_tid, %m, %k, %tile_i, %tile_j, %r_t1, %r_t2;",
        "    .reg .u32 %row_base, %col_base, %tr, %tc, %k0, %kk;",
        "    .reg .u32 %e, %rl, %cl, %gr, %gc, %sidx, %gi, %gj;",
        "    .reg .u64 %rd_x, %rd_g, %rd_k8, %rd_bid, %rd_tri, %rd_c, %rd_off, %rd_sp;",
        "    .reg .f64 %fd_k8, %fd_sq;",
        "    .reg .f32 %acc00, %acc01, %acc10, %acc11, %a0, %a1, %b0, %b1, %vload;",
        "",
        "    mov.u32 %bid, %ctaid.x;",
        "    mov.u32 %r_tid, %tid.x;",
        "    ld.param.u64 %rd_x, [p_x];",
        "    ld.param.u64 %rd_g, [p_g];",
        "    ld.param.u32 %m, [p_m];",
        "    ld.param.u32 %k, [p_k];",
        "",
    ]
    _emit_tri_tile_decode(lines)
    lines.extend(
        [
            "    shl.b32 %row_base, %tile_i, 5;",
            "    shl.b32 %col_base, %tile_j, 5;",
            "    shr.u32 %tr, %r_tid, 4;",
            "    and.b32 %tc, %r_tid, 15;",
            f"    mov.f32 %acc00, {_F32_ZERO};",
            f"    mov.f32 %acc01, {_F32_ZERO};",
            f"    mov.f32 %acc10, {_F32_ZERO};",
            f"    mov.f32 %acc11, {_F32_ZERO};",
            "    mov.u32 %k0, 0;",
            "K_LOOP:",
            "    setp.ge.u32 %p_kloop, %k0, %k;",
            "    @%p_kloop bra K_DONE;",
        ]
    )

    # Load 32x16 = 512 elements into smA (rows tile_i) and smB (rows tile_j): 2 elems/thread
    for pass_i, off_add in enumerate((0, 256)):
        lbl_a = f"L_A_{pass_i}"
        lbl_b = f"L_B_{pass_i}"
        lines.extend(
            [
                f"    add.u32 %e, %r_tid, {off_add};",
                "    shr.u32 %rl, %e, 4;",
                "    and.b32 %cl, %e, 15;",
                "    add.u32 %gc, %k0, %cl;",
                "    add.u32 %gr, %row_base, %rl;",
                f"    mov.f32 %vload, {_F32_ZERO};",
                "    setp.lt.u32 %p_in, %gr, %m;",
                "    setp.lt.and.u32 %p_in, %gc, %k, %p_in;",
                f"    @!%p_in bra {lbl_a};",
                "    mul.wide.u32 %rd_off, %gr, %k;",
                "    cvt.u64.u32 %rd_c, %gc;",
                "    add.u64 %rd_off, %rd_off, %rd_c;",
                f"    mul.lo.u64 %rd_off, %rd_off, {ieb};",
                "    add.u64 %rd_off, %rd_x, %rd_off;",
                *emit_ld_elem(idt, "%vload", "%rd_off", "%h0"),
                f"{lbl_a}:",
                "    mul.wide.u32 %rd_off, %e, 4;",
                "    mov.u64 %rd_sp, smA;",
                "    add.u64 %rd_sp, %rd_sp, %rd_off;",
                "    st.shared.f32 [%rd_sp], %vload;",
                "    add.u32 %gr, %col_base, %rl;",
                f"    mov.f32 %vload, {_F32_ZERO};",
                "    setp.lt.u32 %p_in, %gr, %m;",
                "    setp.lt.and.u32 %p_in, %gc, %k, %p_in;",
                f"    @!%p_in bra {lbl_b};",
                "    mul.wide.u32 %rd_off, %gr, %k;",
                "    cvt.u64.u32 %rd_c, %gc;",
                "    add.u64 %rd_off, %rd_off, %rd_c;",
                f"    mul.lo.u64 %rd_off, %rd_off, {ieb};",
                "    add.u64 %rd_off, %rd_x, %rd_off;",
                *emit_ld_elem(idt, "%vload", "%rd_off", "%h0"),
                f"{lbl_b}:",
                "    mul.wide.u32 %rd_off, %e, 4;",
                "    mov.u64 %rd_sp, smB;",
                "    add.u64 %rd_sp, %rd_sp, %rd_off;",
                "    st.shared.f32 [%rd_sp], %vload;",
            ]
        )

    lines.extend(
        [
            "    bar.sync 0;",
            "    mov.u32 %kk, 0;",
            "KK_LOOP:",
            "    setp.ge.u32 %p_kk, %kk, 16;",
            "    @%p_kk bra KK_DONE;",
            "    shl.b32 %sidx, %tr, 5;",
            "    add.u32 %sidx, %sidx, %kk;",
            "    mul.wide.u32 %rd_off, %sidx, 4;",
            "    mov.u64 %rd_sp, smA;",
            "    add.u64 %rd_sp, %rd_sp, %rd_off;",
            "    ld.shared.f32 %a0, [%rd_sp];",
            "    ld.shared.f32 %a1, [%rd_sp+64];",
            "    shl.b32 %sidx, %tc, 5;",
            "    add.u32 %sidx, %sidx, %kk;",
            "    mul.wide.u32 %rd_off, %sidx, 4;",
            "    mov.u64 %rd_sp, smB;",
            "    add.u64 %rd_sp, %rd_sp, %rd_off;",
            "    ld.shared.f32 %b0, [%rd_sp];",
            "    ld.shared.f32 %b1, [%rd_sp+64];",
            "    fma.rn.f32 %acc00, %a0, %b0, %acc00;",
            "    fma.rn.f32 %acc01, %a0, %b1, %acc01;",
            "    fma.rn.f32 %acc10, %a1, %b0, %acc10;",
            "    fma.rn.f32 %acc11, %a1, %b1, %acc11;",
            "    add.u32 %kk, %kk, 1;",
            "    bra KK_LOOP;",
            "KK_DONE:",
            "    bar.sync 0;",
            "    add.u32 %k0, %k0, 16;",
            "    bra K_LOOP;",
            "K_DONE:",
        ]
    )

    # Symmetric mirror store for 2x2 micro-tile
    micro = ((0, 0, "%acc00"), (0, 1, "%acc01"), (1, 0, "%acc10"), (1, 1, "%acc11"))
    for idx_m, (dr, dc, acc_reg) in enumerate(micro):
        lbl_skip = f"ST_SKIP_{idx_m}"
        lbl_mir = f"ST_MIR_{idx_m}"
        lines.extend(
            [
                "    shl.b32 %gi, %tr, 1;",
                f"    add.u32 %gi, %gi, {dr};",
                "    add.u32 %gi, %row_base, %gi;",
                "    shl.b32 %gj, %tc, 1;",
                f"    add.u32 %gj, %gj, {dc};",
                "    add.u32 %gj, %col_base, %gj;",
                "    setp.lt.u32 %p_ok, %gi, %m;",
                "    setp.lt.and.u32 %p_ok, %gj, %m, %p_ok;",
                "    setp.le.and.u32 %p_le, %gi, %gj, %p_ok;",
                f"    @!%p_le bra {lbl_skip};",
                "    mul.wide.u32 %rd_off, %gi, %m;",
                "    cvt.u64.u32 %rd_c, %gj;",
                "    add.u64 %rd_off, %rd_off, %rd_c;",
                f"    mul.lo.u64 %rd_off, %rd_off, {oeb};",
                "    add.u64 %rd_off, %rd_g, %rd_off;",
                *emit_st_elem(odt, acc_reg, "%rd_off", "%h0"),
                "    setp.lt.u32 %p_lt, %gi, %gj;",
                f"    @!%p_lt bra {lbl_mir};",
                "    mul.wide.u32 %rd_off, %gj, %m;",
                "    cvt.u64.u32 %rd_c, %gi;",
                "    add.u64 %rd_off, %rd_off, %rd_c;",
                f"    mul.lo.u64 %rd_off, %rd_off, {oeb};",
                "    add.u64 %rd_off, %rd_g, %rd_off;",
                *emit_st_elem(odt, acc_reg, "%rd_off", "%h0"),
                f"{lbl_mir}:",
                f"{lbl_skip}:",
            ]
        )

    lines.extend(["    ret;", "}"])
    return kname, "\n".join(lines) + "\n"


def sym_poly_quad_ptx(target: str, *, dtype: str = "bfloat16") -> tuple[str, str]:
    """Generate PTX 8.8 for fused symmetric quadratic polynomial ``B = b*G + c*(G @ G^T)``.

    Exploits symmetry of ``G`` via ``T*(T+1)//2`` upper-triangular CTA launches and fuses the
    Horner/Estrin linear combination ``b*G + c*G^2`` directly in the epilogue with mirror stores,
    eliminating any intermediate ``G^2`` HBM buffer. Runtime ``(b, c)`` parameters serve Vanilla
    Muon, Polar Express (``arXiv:2505.16932``), and Gram Newton-Schulz with one cubin.
    """
    dt = _norm_dt(dtype)
    eb = _elem_bytes(dt)
    kname = f"sleek_rm_sym_poly_quad_{_dt_tag(dt)}"
    lines: list[str] = [
        ".version 8.8",
        f".target {target}",
        ".address_size 64",
        "",
        f".visible .entry {kname}(",
        "    .param .u64 p_g,",
        "    .param .u64 p_b_out,",
        "    .param .u32 p_m,",
        "    .param .f32 p_b,",
        "    .param .f32 p_c",
        ") {",
        "    .shared .align 16 .f32 smA[512];",
        "    .shared .align 16 .f32 smB[512];",
        "    .reg .pred %p_tri, %p_kloop, %p_in, %p_kk, %p_ok, %p_le, %p_lt;",
        "    .reg .b16 %h0;",
        "    .reg .u32 %bid, %r_tid, %m, %tile_i, %tile_j, %r_t1, %r_t2;",
        "    .reg .u32 %row_base, %col_base, %tr, %tc, %k0, %kk;",
        "    .reg .u32 %e, %rl, %cl, %gr, %gc, %sidx, %gi, %gj;",
        "    .reg .u64 %rd_g, %rd_out, %rd_k8, %rd_bid, %rd_tri, %rd_c, %rd_off, %rd_sp;",
        "    .reg .f64 %fd_k8, %fd_sq;",
        "    .reg .f32 %coef_b, %coef_c, %gval, %oval;",
        "    .reg .f32 %acc00, %acc01, %acc10, %acc11, %a0, %a1, %b0, %b1, %vload;",
        "",
        "    mov.u32 %bid, %ctaid.x;",
        "    mov.u32 %r_tid, %tid.x;",
        "    ld.param.u64 %rd_g, [p_g];",
        "    ld.param.u64 %rd_out, [p_b_out];",
        "    ld.param.u32 %m, [p_m];",
        "    ld.param.f32 %coef_b, [p_b];",
        "    ld.param.f32 %coef_c, [p_c];",
        "",
    ]
    _emit_tri_tile_decode(lines)
    lines.extend(
        [
            "    shl.b32 %row_base, %tile_i, 5;",
            "    shl.b32 %col_base, %tile_j, 5;",
            "    shr.u32 %tr, %r_tid, 4;",
            "    and.b32 %tc, %r_tid, 15;",
            f"    mov.f32 %acc00, {_F32_ZERO};",
            f"    mov.f32 %acc01, {_F32_ZERO};",
            f"    mov.f32 %acc10, {_F32_ZERO};",
            f"    mov.f32 %acc11, {_F32_ZERO};",
            "    mov.u32 %k0, 0;",
            "K_LOOP:",
            "    setp.ge.u32 %p_kloop, %k0, %m;",
            "    @%p_kloop bra K_DONE;",
        ]
    )

    for pass_i, off_add in enumerate((0, 256)):
        lbl_a = f"QA_{pass_i}"
        lbl_b = f"QB_{pass_i}"
        lines.extend(
            [
                f"    add.u32 %e, %r_tid, {off_add};",
                "    shr.u32 %rl, %e, 4;",
                "    and.b32 %cl, %e, 15;",
                "    add.u32 %gc, %k0, %cl;",
                "    add.u32 %gr, %row_base, %rl;",
                f"    mov.f32 %vload, {_F32_ZERO};",
                "    setp.lt.u32 %p_in, %gr, %m;",
                "    setp.lt.and.u32 %p_in, %gc, %m, %p_in;",
                f"    @!%p_in bra {lbl_a};",
                "    mul.wide.u32 %rd_off, %gr, %m;",
                "    cvt.u64.u32 %rd_c, %gc;",
                "    add.u64 %rd_off, %rd_off, %rd_c;",
                f"    mul.lo.u64 %rd_off, %rd_off, {eb};",
                "    add.u64 %rd_off, %rd_g, %rd_off;",
                *emit_ld_elem(dt, "%vload", "%rd_off", "%h0"),
                f"{lbl_a}:",
                "    mul.wide.u32 %rd_off, %e, 4;",
                "    mov.u64 %rd_sp, smA;",
                "    add.u64 %rd_sp, %rd_sp, %rd_off;",
                "    st.shared.f32 [%rd_sp], %vload;",
                "    add.u32 %gr, %col_base, %rl;",
                f"    mov.f32 %vload, {_F32_ZERO};",
                "    setp.lt.u32 %p_in, %gr, %m;",
                "    setp.lt.and.u32 %p_in, %gc, %m, %p_in;",
                f"    @!%p_in bra {lbl_b};",
                "    mul.wide.u32 %rd_off, %gr, %m;",
                "    cvt.u64.u32 %rd_c, %gc;",
                "    add.u64 %rd_off, %rd_off, %rd_c;",
                f"    mul.lo.u64 %rd_off, %rd_off, {eb};",
                "    add.u64 %rd_off, %rd_g, %rd_off;",
                *emit_ld_elem(dt, "%vload", "%rd_off", "%h0"),
                f"{lbl_b}:",
                "    mul.wide.u32 %rd_off, %e, 4;",
                "    mov.u64 %rd_sp, smB;",
                "    add.u64 %rd_sp, %rd_sp, %rd_off;",
                "    st.shared.f32 [%rd_sp], %vload;",
            ]
        )

    lines.extend(
        [
            "    bar.sync 0;",
            "    mov.u32 %kk, 0;",
            "KK_LOOP:",
            "    setp.ge.u32 %p_kk, %kk, 16;",
            "    @%p_kk bra KK_DONE;",
            "    shl.b32 %sidx, %tr, 5;",
            "    add.u32 %sidx, %sidx, %kk;",
            "    mul.wide.u32 %rd_off, %sidx, 4;",
            "    mov.u64 %rd_sp, smA;",
            "    add.u64 %rd_sp, %rd_sp, %rd_off;",
            "    ld.shared.f32 %a0, [%rd_sp];",
            "    ld.shared.f32 %a1, [%rd_sp+64];",
            "    shl.b32 %sidx, %tc, 5;",
            "    add.u32 %sidx, %sidx, %kk;",
            "    mul.wide.u32 %rd_off, %sidx, 4;",
            "    mov.u64 %rd_sp, smB;",
            "    add.u64 %rd_sp, %rd_sp, %rd_off;",
            "    ld.shared.f32 %b0, [%rd_sp];",
            "    ld.shared.f32 %b1, [%rd_sp+64];",
            "    fma.rn.f32 %acc00, %a0, %b0, %acc00;",
            "    fma.rn.f32 %acc01, %a0, %b1, %acc01;",
            "    fma.rn.f32 %acc10, %a1, %b0, %acc10;",
            "    fma.rn.f32 %acc11, %a1, %b1, %acc11;",
            "    add.u32 %kk, %kk, 1;",
            "    bra KK_LOOP;",
            "KK_DONE:",
            "    bar.sync 0;",
            "    add.u32 %k0, %k0, 16;",
            "    bra K_LOOP;",
            "K_DONE:",
        ]
    )

    micro = ((0, 0, "%acc00"), (0, 1, "%acc01"), (1, 0, "%acc10"), (1, 1, "%acc11"))
    for idx_m, (dr, dc, acc_reg) in enumerate(micro):
        lbl_skip = f"QST_SKIP_{idx_m}"
        lbl_mir = f"QST_MIR_{idx_m}"
        lines.extend(
            [
                "    shl.b32 %gi, %tr, 1;",
                f"    add.u32 %gi, %gi, {dr};",
                "    add.u32 %gi, %row_base, %gi;",
                "    shl.b32 %gj, %tc, 1;",
                f"    add.u32 %gj, %gj, {dc};",
                "    add.u32 %gj, %col_base, %gj;",
                "    setp.lt.u32 %p_ok, %gi, %m;",
                "    setp.lt.and.u32 %p_ok, %gj, %m, %p_ok;",
                "    setp.le.and.u32 %p_le, %gi, %gj, %p_ok;",
                f"    @!%p_le bra {lbl_skip};",
                "    mul.wide.u32 %rd_off, %gi, %m;",
                "    cvt.u64.u32 %rd_c, %gj;",
                "    add.u64 %rd_off, %rd_off, %rd_c;",
                f"    mul.lo.u64 %rd_off, %rd_off, {eb};",
                "    add.u64 %rd_sp, %rd_g, %rd_off;",
                *emit_ld_elem(dt, "%gval", "%rd_sp", "%h0"),
                "    mul.f32 %oval, %coef_b, %gval;",
                f"    fma.rn.f32 %oval, %coef_c, {acc_reg}, %oval;",
                "    add.u64 %rd_sp, %rd_out, %rd_off;",
                *emit_st_elem(dt, "%oval", "%rd_sp", "%h0"),
                "    setp.lt.u32 %p_lt, %gi, %gj;",
                f"    @!%p_lt bra {lbl_mir};",
                "    mul.wide.u32 %rd_off, %gj, %m;",
                "    cvt.u64.u32 %rd_c, %gi;",
                "    add.u64 %rd_off, %rd_off, %rd_c;",
                f"    mul.lo.u64 %rd_off, %rd_off, {eb};",
                "    add.u64 %rd_sp, %rd_out, %rd_off;",
                *emit_st_elem(dt, "%oval", "%rd_sp", "%h0"),
                f"{lbl_mir}:",
                f"{lbl_skip}:",
            ]
        )

    lines.extend(["    ret;", "}"])
    return kname, "\n".join(lines) + "\n"


def poly_apply_gemm_ptx(target: str, *, dtype: str = "bfloat16") -> tuple[str, str]:
    """Generate PTX 8.8 for fused residual polynomial GEMM ``Y = a*C + beta*(B @ X)``.

    Computes ``[M, K] @ [K, N]`` in FP32 accumulators with ``32x32`` tiles (``BK=16``, 256 threads)
    and fuses ``a * C + beta * acc`` directly in the epilogue (skipping the ``C`` load when
    ``a == 0``). Serves Vanilla Muon, Polar Express, Gram-NS, iMuon, and Skewon.
    """
    dt = _norm_dt(dtype)
    eb = _elem_bytes(dt)
    kname = f"sleek_rm_poly_apply_gemm_{_dt_tag(dt)}"
    lines: list[str] = [
        ".version 8.8",
        f".target {target}",
        ".address_size 64",
        "",
        f".visible .entry {kname}(",
        "    .param .u64 p_b,",
        "    .param .u64 p_x,",
        "    .param .u64 p_c,",
        "    .param .u64 p_y,",
        "    .param .u32 p_m,",
        "    .param .u32 p_n,",
        "    .param .u32 p_k,",
        "    .param .f32 p_a,",
        "    .param .f32 p_beta",
        ") {",
        "    .shared .align 16 .f32 smA[512];",
        "    .shared .align 16 .f32 smB[512];",
        "    .reg .pred %p_kloop, %p_in, %p_kk, %p_ok, %p_has_a;",
        "    .reg .b16 %h0;",
        "    .reg .u32 %r_tid, %m, %n, %k, %row_base, %col_base, %tr, %tc, %k0, %kk;",
        "    .reg .u32 %e, %rl, %cl, %gr, %gc, %sidx, %gi, %gj;",
        "    .reg .u64 %rd_b, %rd_x, %rd_c, %rd_y, %rd_off, %rd_tmp, %rd_sp;",
        "    .reg .f32 %coef_a, %coef_beta, %cval, %oval;",
        "    .reg .f32 %acc00, %acc01, %acc10, %acc11, %a0, %a1, %b0, %b1, %vload;",
        "",
        "    mov.u32 %r_tid, %tid.x;",
        "    mov.u32 %row_base, %ctaid.y;",
        "    mov.u32 %col_base, %ctaid.x;",
        "    shl.b32 %row_base, %row_base, 5;",
        "    shl.b32 %col_base, %col_base, 5;",
        "    ld.param.u64 %rd_b, [p_b];",
        "    ld.param.u64 %rd_x, [p_x];",
        "    ld.param.u64 %rd_c, [p_c];",
        "    ld.param.u64 %rd_y, [p_y];",
        "    ld.param.u32 %m, [p_m];",
        "    ld.param.u32 %n, [p_n];",
        "    ld.param.u32 %k, [p_k];",
        "    ld.param.f32 %coef_a, [p_a];",
        "    ld.param.f32 %coef_beta, [p_beta];",
        f"    setp.ne.f32 %p_has_a, %coef_a, {_F32_ZERO};",
        "    shr.u32 %tr, %r_tid, 4;",
        "    and.b32 %tc, %r_tid, 15;",
        f"    mov.f32 %acc00, {_F32_ZERO};",
        f"    mov.f32 %acc01, {_F32_ZERO};",
        f"    mov.f32 %acc10, {_F32_ZERO};",
        f"    mov.f32 %acc11, {_F32_ZERO};",
        "    mov.u32 %k0, 0;",
        "K_LOOP:",
        "    setp.ge.u32 %p_kloop, %k0, %k;",
        "    @%p_kloop bra K_DONE;",
    ]

    # smA: B[row_base + rl, k0 + cl] (32x16), smB: X[k0 + rl_b, col_base + cl_b] (16x32)
    for pass_i, off_add in enumerate((0, 256)):
        lbl_a = f"PA_{pass_i}"
        lbl_b = f"PB_{pass_i}"
        lines.extend(
            [
                f"    add.u32 %e, %r_tid, {off_add};",
                # Load B tile (32x16)
                "    shr.u32 %rl, %e, 4;",
                "    and.b32 %cl, %e, 15;",
                "    add.u32 %gr, %row_base, %rl;",
                "    add.u32 %gc, %k0, %cl;",
                f"    mov.f32 %vload, {_F32_ZERO};",
                "    setp.lt.u32 %p_in, %gr, %m;",
                "    setp.lt.and.u32 %p_in, %gc, %k, %p_in;",
                f"    @!%p_in bra {lbl_a};",
                "    mul.wide.u32 %rd_off, %gr, %k;",
                "    cvt.u64.u32 %rd_tmp, %gc;",
                "    add.u64 %rd_off, %rd_off, %rd_tmp;",
                f"    mul.lo.u64 %rd_off, %rd_off, {eb};",
                "    add.u64 %rd_off, %rd_b, %rd_off;",
                *emit_ld_elem(dt, "%vload", "%rd_off", "%h0"),
                f"{lbl_a}:",
                "    mul.wide.u32 %rd_off, %e, 4;",
                "    mov.u64 %rd_sp, smA;",
                "    add.u64 %rd_sp, %rd_sp, %rd_off;",
                "    st.shared.f32 [%rd_sp], %vload;",
                # Load X tile (16x32): row = e >> 5 (0..15), col = e & 31 (0..31)
                "    shr.u32 %rl, %e, 5;",
                "    and.b32 %cl, %e, 31;",
                "    add.u32 %gr, %k0, %rl;",
                "    add.u32 %gc, %col_base, %cl;",
                f"    mov.f32 %vload, {_F32_ZERO};",
                "    setp.lt.u32 %p_in, %gr, %k;",
                "    setp.lt.and.u32 %p_in, %gc, %n, %p_in;",
                f"    @!%p_in bra {lbl_b};",
                "    mul.wide.u32 %rd_off, %gr, %n;",
                "    cvt.u64.u32 %rd_tmp, %gc;",
                "    add.u64 %rd_off, %rd_off, %rd_tmp;",
                f"    mul.lo.u64 %rd_off, %rd_off, {eb};",
                "    add.u64 %rd_off, %rd_x, %rd_off;",
                *emit_ld_elem(dt, "%vload", "%rd_off", "%h0"),
                f"{lbl_b}:",
                "    mul.wide.u32 %rd_off, %e, 4;",
                "    mov.u64 %rd_sp, smB;",
                "    add.u64 %rd_sp, %rd_sp, %rd_off;",
                "    st.shared.f32 [%rd_sp], %vload;",
            ]
        )

    lines.extend(
        [
            "    bar.sync 0;",
            "    mov.u32 %kk, 0;",
            "KK_LOOP:",
            "    setp.ge.u32 %p_kk, %kk, 16;",
            "    @%p_kk bra KK_DONE;",
            "    shl.b32 %sidx, %tr, 5;",
            "    add.u32 %sidx, %sidx, %kk;",
            "    mul.wide.u32 %rd_off, %sidx, 4;",
            "    mov.u64 %rd_sp, smA;",
            "    add.u64 %rd_sp, %rd_sp, %rd_off;",
            "    ld.shared.f32 %a0, [%rd_sp];",
            "    ld.shared.f32 %a1, [%rd_sp+64];",
            "    shl.b32 %sidx, %kk, 5;",
            "    shl.b32 %cl, %tc, 1;",
            "    add.u32 %sidx, %sidx, %cl;",
            "    mul.wide.u32 %rd_off, %sidx, 4;",
            "    mov.u64 %rd_sp, smB;",
            "    add.u64 %rd_sp, %rd_sp, %rd_off;",
            "    ld.shared.f32 %b0, [%rd_sp];",
            "    ld.shared.f32 %b1, [%rd_sp+4];",
            "    fma.rn.f32 %acc00, %a0, %b0, %acc00;",
            "    fma.rn.f32 %acc01, %a0, %b1, %acc01;",
            "    fma.rn.f32 %acc10, %a1, %b0, %acc10;",
            "    fma.rn.f32 %acc11, %a1, %b1, %acc11;",
            "    add.u32 %kk, %kk, 1;",
            "    bra KK_LOOP;",
            "KK_DONE:",
            "    bar.sync 0;",
            "    add.u32 %k0, %k0, 16;",
            "    bra K_LOOP;",
            "K_DONE:",
        ]
    )

    micro = ((0, 0, "%acc00"), (0, 1, "%acc01"), (1, 0, "%acc10"), (1, 1, "%acc11"))
    for idx_m, (dr, dc, acc_reg) in enumerate(micro):
        lbl_skip = f"PST_SKIP_{idx_m}"
        lbl_noa = f"PST_NOA_{idx_m}"
        lines.extend(
            [
                "    shl.b32 %gi, %tr, 1;",
                f"    add.u32 %gi, %gi, {dr};",
                "    add.u32 %gi, %row_base, %gi;",
                "    shl.b32 %gj, %tc, 1;",
                f"    add.u32 %gj, %gj, {dc};",
                "    add.u32 %gj, %col_base, %gj;",
                "    setp.lt.u32 %p_ok, %gi, %m;",
                "    setp.lt.and.u32 %p_ok, %gj, %n, %p_ok;",
                f"    @!%p_ok bra {lbl_skip};",
                "    mul.wide.u32 %rd_off, %gi, %n;",
                "    cvt.u64.u32 %rd_tmp, %gj;",
                "    add.u64 %rd_off, %rd_off, %rd_tmp;",
                f"    mul.lo.u64 %rd_off, %rd_off, {eb};",
                f"    mul.f32 %oval, %coef_beta, {acc_reg};",
                f"    @!%p_has_a bra {lbl_noa};",
                "    add.u64 %rd_sp, %rd_c, %rd_off;",
                *emit_ld_elem(dt, "%cval", "%rd_sp", "%h0"),
                "    fma.rn.f32 %oval, %coef_a, %cval, %oval;",
                f"{lbl_noa}:",
                "    add.u64 %rd_sp, %rd_y, %rd_off;",
                *emit_st_elem(dt, "%oval", "%rd_sp", "%h0"),
                f"{lbl_skip}:",
            ]
        )

    lines.extend(["    ret;", "}"])
    return kname, "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# 3. Fused Stiefel (iMuon & Skewon) and Oblique (Mano) Manifold Kernels
# ---------------------------------------------------------------------------


def stiefel_sym_skew_wtg_ptx(target: str, *, dtype: str = "bfloat16") -> tuple[str, str]:
    """Generate PTX 8.8 computing ``S = sym(W^T G)``, ``Omega = skew(W^T G)``, and ``P = W^T G``.

    Given ``W, G in R^{M x N}``, launches strictly ``T*(T+1)//2`` upper-triangular ``32x32`` CTAs
    (``T = ceil(N / 32)``), accumulates both ``P_ij = W_i^T G_j`` and ``P_ji = W_j^T G_i``
    simultaneously in registers (``8 KiB`` SMEM), and mirror-stores exact symmetric ``S``, exact
    skew-symmetric ``Omega`` (zero diagonal), and ``P`` in one fused pass.
    """
    dt = _norm_dt(dtype)
    eb = _elem_bytes(dt)
    kname = f"sleek_rm_stiefel_sym_skew_wtg_{_dt_tag(dt)}"
    lines: list[str] = [
        ".version 8.8",
        f".target {target}",
        ".address_size 64",
        "",
        f".visible .entry {kname}(",
        "    .param .u64 p_w,",
        "    .param .u64 p_g,",
        "    .param .u64 p_sym,",
        "    .param .u64 p_skew,",
        "    .param .u64 p_wtg,",
        "    .param .u32 p_m,",
        "    .param .u32 p_n",
        ") {",
        "    .shared .align 16 .f32 smWi[512];",
        "    .shared .align 16 .f32 smGj[512];",
        "    .shared .align 16 .f32 smWj[512];",
        "    .shared .align 16 .f32 smGi[512];",
        "    .reg .pred %p_tri, %p_kloop, %p_in, %p_kk, %p_ok, %p_le, %p_lt;",
        "    .reg .b16 %h0;",
        "    .reg .u32 %bid, %r_tid, %m, %n, %tile_i, %tile_j, %r_t1, %r_t2;",
        "    .reg .u32 %row_base, %col_base, %tr, %tc, %k0, %kk;",
        "    .reg .u32 %e, %rl, %cl, %gr, %gc, %sidx, %gi, %gj;",
        "    .reg .u64 %rd_w, %rd_g, %rd_k8, %rd_bid, %rd_tri, %rd_c, %rd_off, %rd_sp;",
        "    .reg .u64 %rd_base, %rd_off_t;",
        "    .reg .f64 %fd_k8, %fd_sq;",
        "    .reg .f32 %pij00, %pij01, %pij10, %pij11;",
        "    .reg .f32 %pji00, %pji01, %pji10, %pji11;",
        "    .reg .f32 %a0, %a1, %b0, %b1, %vload, %sval, %oval, %neg_o;",
        "",
        "    mov.u32 %bid, %ctaid.x;",
        "    mov.u32 %r_tid, %tid.x;",
        "    ld.param.u64 %rd_w, [p_w];",
        "    ld.param.u64 %rd_g, [p_g];",
        "    ld.param.u32 %m, [p_m];",
        "    ld.param.u32 %n, [p_n];",
        "",
    ]
    _emit_tri_tile_decode(lines)
    lines.extend(
        [
            "    shl.b32 %row_base, %tile_i, 5;",
            "    shl.b32 %col_base, %tile_j, 5;",
            "    shr.u32 %tr, %r_tid, 4;",
            "    and.b32 %tc, %r_tid, 15;",
            f"    mov.f32 %pij00, {_F32_ZERO};",
            f"    mov.f32 %pij01, {_F32_ZERO};",
            f"    mov.f32 %pij10, {_F32_ZERO};",
            f"    mov.f32 %pij11, {_F32_ZERO};",
            f"    mov.f32 %pji00, {_F32_ZERO};",
            f"    mov.f32 %pji01, {_F32_ZERO};",
            f"    mov.f32 %pji10, {_F32_ZERO};",
            f"    mov.f32 %pji11, {_F32_ZERO};",
            "    mov.u32 %k0, 0;",
            "K_LOOP:",
            "    setp.ge.u32 %p_kloop, %k0, %m;",
            "    @%p_kloop bra K_DONE;",
        ]
    )

    # Load 16x32 slices of W and G along M (row = k0 + kk, col = base + cl) stored as [col_local * 16 + kk]
    # Wait: store as [kk * 32 + col_local] (exact coalesced global loads along N!)
    for pass_i, off_add in enumerate((0, 256)):
        for tag, ptr_reg, base_reg, sm_sym in (
            ("WI", "%rd_w", "%row_base", "smWi"),
            ("GI", "%rd_g", "%row_base", "smGi"),
            ("WJ", "%rd_w", "%col_base", "smWj"),
            ("GJ", "%rd_g", "%col_base", "smGj"),
        ):
            lbl = f"L_{tag}_{pass_i}"
            lines.extend(
                [
                    f"    add.u32 %e, %r_tid, {off_add};",
                    "    shr.u32 %rl, %e, 5;",
                    "    and.b32 %cl, %e, 31;",
                    "    add.u32 %gr, %k0, %rl;",
                    f"    add.u32 %gc, {base_reg}, %cl;",
                    f"    mov.f32 %vload, {_F32_ZERO};",
                    "    setp.lt.u32 %p_in, %gr, %m;",
                    "    setp.lt.and.u32 %p_in, %gc, %n, %p_in;",
                    f"    @!%p_in bra {lbl};",
                    "    mul.wide.u32 %rd_off, %gr, %n;",
                    "    cvt.u64.u32 %rd_c, %gc;",
                    "    add.u64 %rd_off, %rd_off, %rd_c;",
                    f"    mul.lo.u64 %rd_off, %rd_off, {eb};",
                    f"    add.u64 %rd_off, {ptr_reg}, %rd_off;",
                    *emit_ld_elem(dt, "%vload", "%rd_off", "%h0"),
                    f"{lbl}:",
                    "    mul.wide.u32 %rd_off, %e, 4;",
                    f"    mov.u64 %rd_sp, {sm_sym};",
                    "    add.u64 %rd_sp, %rd_sp, %rd_off;",
                    "    st.shared.f32 [%rd_sp], %vload;",
                ]
            )

    lines.extend(
        [
            "    bar.sync 0;",
            "    mov.u32 %kk, 0;",
            "KK_LOOP:",
            "    setp.ge.u32 %p_kk, %kk, 16;",
            "    @%p_kk bra KK_DONE;",
            # P_ij: sum_kk smWi[kk, 2*tr + {0,1}] * smGj[kk, 2*tc + {0,1}]
            "    shl.b32 %sidx, %kk, 5;",
            "    shl.b32 %cl, %tr, 1;",
            "    add.u32 %sidx, %sidx, %cl;",
            "    mul.wide.u32 %rd_off, %sidx, 4;",
            "    mov.u64 %rd_sp, smWi;",
            "    add.u64 %rd_sp, %rd_sp, %rd_off;",
            "    ld.shared.f32 %a0, [%rd_sp];",
            "    ld.shared.f32 %a1, [%rd_sp+4];",
            "    shl.b32 %sidx, %kk, 5;",
            "    shl.b32 %cl, %tc, 1;",
            "    add.u32 %sidx, %sidx, %cl;",
            "    mul.wide.u32 %rd_off, %sidx, 4;",
            "    mov.u64 %rd_sp, smGj;",
            "    add.u64 %rd_sp, %rd_sp, %rd_off;",
            "    ld.shared.f32 %b0, [%rd_sp];",
            "    ld.shared.f32 %b1, [%rd_sp+4];",
            "    fma.rn.f32 %pij00, %a0, %b0, %pij00;",
            "    fma.rn.f32 %pij01, %a0, %b1, %pij01;",
            "    fma.rn.f32 %pij10, %a1, %b0, %pij10;",
            "    fma.rn.f32 %pij11, %a1, %b1, %pij11;",
            # P_ji (transposed entry [gj, gi]): sum_kk smGi[kk, 2*tr + {0,1}] * smWj[kk, 2*tc + {0,1}]
            "    shl.b32 %sidx, %kk, 5;",
            "    shl.b32 %cl, %tr, 1;",
            "    add.u32 %sidx, %sidx, %cl;",
            "    mul.wide.u32 %rd_off, %sidx, 4;",
            "    mov.u64 %rd_sp, smGi;",
            "    add.u64 %rd_sp, %rd_sp, %rd_off;",
            "    ld.shared.f32 %a0, [%rd_sp];",
            "    ld.shared.f32 %a1, [%rd_sp+4];",
            "    shl.b32 %sidx, %kk, 5;",
            "    shl.b32 %cl, %tc, 1;",
            "    add.u32 %sidx, %sidx, %cl;",
            "    mul.wide.u32 %rd_off, %sidx, 4;",
            "    mov.u64 %rd_sp, smWj;",
            "    add.u64 %rd_sp, %rd_sp, %rd_off;",
            "    ld.shared.f32 %b0, [%rd_sp];",
            "    ld.shared.f32 %b1, [%rd_sp+4];",
            "    fma.rn.f32 %pji00, %a0, %b0, %pji00;",
            "    fma.rn.f32 %pji01, %a0, %b1, %pji01;",
            "    fma.rn.f32 %pji10, %a1, %b0, %pji10;",
            "    fma.rn.f32 %pji11, %a1, %b1, %pji11;",
            "    add.u32 %kk, %kk, 1;",
            "    bra KK_LOOP;",
            "KK_DONE:",
            "    bar.sync 0;",
            "    add.u32 %k0, %k0, 16;",
            "    bra K_LOOP;",
            "K_DONE:",
        ]
    )

    micro = (
        (0, 0, "%pij00", "%pji00"),
        (0, 1, "%pij01", "%pji01"),
        (1, 0, "%pij10", "%pji10"),
        (1, 1, "%pij11", "%pji11"),
    )
    for idx_m, (dr, dc, r_pij, r_pji) in enumerate(micro):
        lbl_skip = f"WST_SKIP_{idx_m}"
        lbl_mir = f"WST_MIR_{idx_m}"
        lines.extend(
            [
                "    shl.b32 %gi, %tr, 1;",
                f"    add.u32 %gi, %gi, {dr};",
                "    add.u32 %gi, %row_base, %gi;",
                "    shl.b32 %gj, %tc, 1;",
                f"    add.u32 %gj, %gj, {dc};",
                "    add.u32 %gj, %col_base, %gj;",
                "    setp.lt.u32 %p_ok, %gi, %n;",
                "    setp.lt.and.u32 %p_ok, %gj, %n, %p_ok;",
                "    setp.le.and.u32 %p_le, %gi, %gj, %p_ok;",
                f"    @!%p_le bra {lbl_skip};",
                f"    add.f32 %sval, {r_pij}, {r_pji};",
                f"    mul.f32 %sval, %sval, {_F32_HALF};",
                f"    sub.f32 %oval, {r_pij}, {r_pji};",
                f"    mul.f32 %oval, %oval, {_F32_HALF};",
                "    setp.lt.u32 %p_lt, %gi, %gj;",
                f"    selp.f32 %oval, %oval, {_F32_ZERO}, %p_lt;",
                "    neg.f32 %neg_o, %oval;",
                "    mul.wide.u32 %rd_off, %gi, %n;",
                "    cvt.u64.u32 %rd_c, %gj;",
                "    add.u64 %rd_off, %rd_off, %rd_c;",
                f"    mul.lo.u64 %rd_off, %rd_off, {eb};",
                "    ld.param.u64 %rd_base, [p_sym];",
                "    add.u64 %rd_sp, %rd_base, %rd_off;",
                *emit_st_elem(dt, "%sval", "%rd_sp", "%h0"),
                "    ld.param.u64 %rd_base, [p_skew];",
                "    add.u64 %rd_sp, %rd_base, %rd_off;",
                *emit_st_elem(dt, "%oval", "%rd_sp", "%h0"),
                "    ld.param.u64 %rd_base, [p_wtg];",
                "    add.u64 %rd_sp, %rd_base, %rd_off;",
                *emit_st_elem(dt, r_pij, "%rd_sp", "%h0"),
                f"    @!%p_lt bra {lbl_mir};",
                "    mul.wide.u32 %rd_off_t, %gj, %n;",
                "    cvt.u64.u32 %rd_c, %gi;",
                "    add.u64 %rd_off_t, %rd_off_t, %rd_c;",
                f"    mul.lo.u64 %rd_off_t, %rd_off_t, {eb};",
                "    ld.param.u64 %rd_base, [p_sym];",
                "    add.u64 %rd_sp, %rd_base, %rd_off_t;",
                *emit_st_elem(dt, "%sval", "%rd_sp", "%h0"),
                "    ld.param.u64 %rd_base, [p_skew];",
                "    add.u64 %rd_sp, %rd_base, %rd_off_t;",
                *emit_st_elem(dt, "%neg_o", "%rd_sp", "%h0"),
                "    ld.param.u64 %rd_base, [p_wtg];",
                "    add.u64 %rd_sp, %rd_base, %rd_off_t;",
                *emit_st_elem(dt, r_pji, "%rd_sp", "%h0"),
                f"{lbl_mir}:",
                f"{lbl_skip}:",
            ]
        )

    lines.extend(["    ret;", "}"])
    return kname, "\n".join(lines) + "\n"


def skewon_skew_gwt_ptx(target: str, *, dtype: str = "bfloat16") -> tuple[str, str]:
    """Generate PTX 8.8 for Skewon (``arXiv:2608.06218``) skew-symmetric generator ``A = 0.5*(G W^T - W G^T)``.

    Launches strictly ``T*(T+1)//2`` upper-triangular ``32x32`` CTAs (``T = ceil(M / 32)``) and
    mirror-stores exact skew-symmetric ``A[j, i] = -A[i, j]`` with exact ``0.0`` diagonal.
    """
    dt = _norm_dt(dtype)
    eb = _elem_bytes(dt)
    kname = f"sleek_rm_skewon_skew_gwt_{_dt_tag(dt)}"
    lines: list[str] = [
        ".version 8.8",
        f".target {target}",
        ".address_size 64",
        "",
        f".visible .entry {kname}(",
        "    .param .u64 p_g,",
        "    .param .u64 p_w,",
        "    .param .u64 p_a_out,",
        "    .param .u32 p_m,",
        "    .param .u32 p_n",
        ") {",
        "    .shared .align 16 .f32 smGi[512];",
        "    .shared .align 16 .f32 smWj[512];",
        "    .shared .align 16 .f32 smWi[512];",
        "    .shared .align 16 .f32 smGj[512];",
        "    .reg .pred %p_tri, %p_kloop, %p_in, %p_kk, %p_ok, %p_le, %p_lt;",
        "    .reg .b16 %h0;",
        "    .reg .u32 %bid, %r_tid, %m, %n, %tile_i, %tile_j, %r_t1, %r_t2;",
        "    .reg .u32 %row_base, %col_base, %tr, %tc, %k0, %kk;",
        "    .reg .u32 %e, %rl, %cl, %gr, %gc, %sidx, %gi, %gj;",
        "    .reg .u64 %rd_g, %rd_w, %rd_out, %rd_k8, %rd_bid, %rd_tri, %rd_c, %rd_off, %rd_sp;",
        "    .reg .f64 %fd_k8, %fd_sq;",
        "    .reg .f32 %gw00, %gw01, %gw10, %gw11;",
        "    .reg .f32 %wg00, %wg01, %wg10, %wg11;",
        "    .reg .f32 %a0, %a1, %b0, %b1, %vload, %oval, %neg_o;",
        "",
        "    mov.u32 %bid, %ctaid.x;",
        "    mov.u32 %r_tid, %tid.x;",
        "    ld.param.u64 %rd_g, [p_g];",
        "    ld.param.u64 %rd_w, [p_w];",
        "    ld.param.u64 %rd_out, [p_a_out];",
        "    ld.param.u32 %m, [p_m];",
        "    ld.param.u32 %n, [p_n];",
        "",
    ]
    _emit_tri_tile_decode(lines)
    lines.extend(
        [
            "    shl.b32 %row_base, %tile_i, 5;",
            "    shl.b32 %col_base, %tile_j, 5;",
            "    shr.u32 %tr, %r_tid, 4;",
            "    and.b32 %tc, %r_tid, 15;",
            f"    mov.f32 %gw00, {_F32_ZERO};",
            f"    mov.f32 %gw01, {_F32_ZERO};",
            f"    mov.f32 %gw10, {_F32_ZERO};",
            f"    mov.f32 %gw11, {_F32_ZERO};",
            f"    mov.f32 %wg00, {_F32_ZERO};",
            f"    mov.f32 %wg01, {_F32_ZERO};",
            f"    mov.f32 %wg10, {_F32_ZERO};",
            f"    mov.f32 %wg11, {_F32_ZERO};",
            "    mov.u32 %k0, 0;",
            "K_LOOP:",
            "    setp.ge.u32 %p_kloop, %k0, %n;",
            "    @%p_kloop bra K_DONE;",
        ]
    )

    for pass_i, off_add in enumerate((0, 256)):
        for tag, ptr_reg, base_reg, sm_sym in (
            ("GI", "%rd_g", "%row_base", "smGi"),
            ("WI", "%rd_w", "%row_base", "smWi"),
            ("WJ", "%rd_w", "%col_base", "smWj"),
            ("GJ", "%rd_g", "%col_base", "smGj"),
        ):
            lbl = f"SK_{tag}_{pass_i}"
            lines.extend(
                [
                    f"    add.u32 %e, %r_tid, {off_add};",
                    "    shr.u32 %rl, %e, 4;",
                    "    and.b32 %cl, %e, 15;",
                    f"    add.u32 %gr, {base_reg}, %rl;",
                    "    add.u32 %gc, %k0, %cl;",
                    f"    mov.f32 %vload, {_F32_ZERO};",
                    "    setp.lt.u32 %p_in, %gr, %m;",
                    "    setp.lt.and.u32 %p_in, %gc, %n, %p_in;",
                    f"    @!%p_in bra {lbl};",
                    "    mul.wide.u32 %rd_off, %gr, %n;",
                    "    cvt.u64.u32 %rd_c, %gc;",
                    "    add.u64 %rd_off, %rd_off, %rd_c;",
                    f"    mul.lo.u64 %rd_off, %rd_off, {eb};",
                    f"    add.u64 %rd_off, {ptr_reg}, %rd_off;",
                    *emit_ld_elem(dt, "%vload", "%rd_off", "%h0"),
                    f"{lbl}:",
                    "    mul.wide.u32 %rd_off, %e, 4;",
                    f"    mov.u64 %rd_sp, {sm_sym};",
                    "    add.u64 %rd_sp, %rd_sp, %rd_off;",
                    "    st.shared.f32 [%rd_sp], %vload;",
                ]
            )

    lines.extend(
        [
            "    bar.sync 0;",
            "    mov.u32 %kk, 0;",
            "KK_LOOP:",
            "    setp.ge.u32 %p_kk, %kk, 16;",
            "    @%p_kk bra KK_DONE;",
            "    shl.b32 %sidx, %tr, 5;",
            "    add.u32 %sidx, %sidx, %kk;",
            "    mul.wide.u32 %rd_off, %sidx, 4;",
            "    mov.u64 %rd_sp, smGi;",
            "    add.u64 %rd_sp, %rd_sp, %rd_off;",
            "    ld.shared.f32 %a0, [%rd_sp];",
            "    ld.shared.f32 %a1, [%rd_sp+64];",
            "    shl.b32 %sidx, %tc, 5;",
            "    add.u32 %sidx, %sidx, %kk;",
            "    mul.wide.u32 %rd_off, %sidx, 4;",
            "    mov.u64 %rd_sp, smWj;",
            "    add.u64 %rd_sp, %rd_sp, %rd_off;",
            "    ld.shared.f32 %b0, [%rd_sp];",
            "    ld.shared.f32 %b1, [%rd_sp+64];",
            "    fma.rn.f32 %gw00, %a0, %b0, %gw00;",
            "    fma.rn.f32 %gw01, %a0, %b1, %gw01;",
            "    fma.rn.f32 %gw10, %a1, %b0, %gw10;",
            "    fma.rn.f32 %gw11, %a1, %b1, %gw11;",
            "    shl.b32 %sidx, %tr, 5;",
            "    add.u32 %sidx, %sidx, %kk;",
            "    mul.wide.u32 %rd_off, %sidx, 4;",
            "    mov.u64 %rd_sp, smWi;",
            "    add.u64 %rd_sp, %rd_sp, %rd_off;",
            "    ld.shared.f32 %a0, [%rd_sp];",
            "    ld.shared.f32 %a1, [%rd_sp+64];",
            "    shl.b32 %sidx, %tc, 5;",
            "    add.u32 %sidx, %sidx, %kk;",
            "    mul.wide.u32 %rd_off, %sidx, 4;",
            "    mov.u64 %rd_sp, smGj;",
            "    add.u64 %rd_sp, %rd_sp, %rd_off;",
            "    ld.shared.f32 %b0, [%rd_sp];",
            "    ld.shared.f32 %b1, [%rd_sp+64];",
            "    fma.rn.f32 %wg00, %a0, %b0, %wg00;",
            "    fma.rn.f32 %wg01, %a0, %b1, %wg01;",
            "    fma.rn.f32 %wg10, %a1, %b0, %wg10;",
            "    fma.rn.f32 %wg11, %a1, %b1, %wg11;",
            "    add.u32 %kk, %kk, 1;",
            "    bra KK_LOOP;",
            "KK_DONE:",
            "    bar.sync 0;",
            "    add.u32 %k0, %k0, 16;",
            "    bra K_LOOP;",
            "K_DONE:",
        ]
    )

    micro = (
        (0, 0, "%gw00", "%wg00"),
        (0, 1, "%gw01", "%wg01"),
        (1, 0, "%gw10", "%wg10"),
        (1, 1, "%gw11", "%wg11"),
    )
    for idx_m, (dr, dc, r_gw, r_wg) in enumerate(micro):
        lbl_skip = f"SKST_SKIP_{idx_m}"
        lbl_mir = f"SKST_MIR_{idx_m}"
        lines.extend(
            [
                "    shl.b32 %gi, %tr, 1;",
                f"    add.u32 %gi, %gi, {dr};",
                "    add.u32 %gi, %row_base, %gi;",
                "    shl.b32 %gj, %tc, 1;",
                f"    add.u32 %gj, %gj, {dc};",
                "    add.u32 %gj, %col_base, %gj;",
                "    setp.lt.u32 %p_ok, %gi, %m;",
                "    setp.lt.and.u32 %p_ok, %gj, %m, %p_ok;",
                "    setp.le.and.u32 %p_le, %gi, %gj, %p_ok;",
                f"    @!%p_le bra {lbl_skip};",
                f"    sub.f32 %oval, {r_gw}, {r_wg};",
                f"    mul.f32 %oval, %oval, {_F32_HALF};",
                "    setp.lt.u32 %p_lt, %gi, %gj;",
                f"    selp.f32 %oval, %oval, {_F32_ZERO}, %p_lt;",
                "    neg.f32 %neg_o, %oval;",
                "    mul.wide.u32 %rd_off, %gi, %m;",
                "    cvt.u64.u32 %rd_c, %gj;",
                "    add.u64 %rd_off, %rd_off, %rd_c;",
                f"    mul.lo.u64 %rd_off, %rd_off, {eb};",
                "    add.u64 %rd_sp, %rd_out, %rd_off;",
                *emit_st_elem(dt, "%oval", "%rd_sp", "%h0"),
                f"    @!%p_lt bra {lbl_mir};",
                "    mul.wide.u32 %rd_off, %gj, %m;",
                "    cvt.u64.u32 %rd_c, %gi;",
                "    add.u64 %rd_off, %rd_off, %rd_c;",
                f"    mul.lo.u64 %rd_off, %rd_off, {eb};",
                "    add.u64 %rd_sp, %rd_out, %rd_off;",
                *emit_st_elem(dt, "%neg_o", "%rd_sp", "%h0"),
                f"{lbl_mir}:",
                f"{lbl_skip}:",
            ]
        )

    lines.extend(["    ret;", "}"])
    return kname, "\n".join(lines) + "\n"


def mano_oblique_step_ptx(target: str, *, dtype: str = "bfloat16") -> tuple[str, str]:
    """Generate PTX 8.8 for single-launch Oblique-manifold ``Mano`` (``arXiv:2601.23000``) step.

    One 256-thread (8-warp) CTA per column ``j`` of ``W[M, N]`` (``32 B`` SMEM, zero GEMMs,
    zero float atomics, zero host sync):
      1. Momentum EMA ``M_new = beta * M + (1 - beta) * (clip_scale * G)`` + column dot ``<W, M_new>``.
      2. Tangent projection ``T = M_new - <W, M_new> * W`` + column norm ``||T||_2``.
      3. Normalized tangent step ``W_cand = (1 - lr*wd) * W - lr * T / (||T||_2 + eps)`` + ``||W_cand||_2``.
      4. Unit-sphere retraction ``W_new = W_cand / (||W_cand||_2 + eps)`` preserving ``||W_{:,j}||_2 = 1``.
    """
    dt = _norm_dt(dtype)
    eb = _elem_bytes(dt)
    kname = f"sleek_rm_mano_oblique_step_{_dt_tag(dt)}"
    lines: list[str] = [
        ".version 8.8",
        f".target {target}",
        ".address_size 64",
        "",
        f".visible .entry {kname}(",
        "    .param .u64 p_w,",
        "    .param .u64 p_g,",
        "    .param .u64 p_m_buf,",
        "    .param .u64 p_lr,",
        "    .param .u64 p_clip_scale,",
        "    .param .u32 p_rows,",
        "    .param .u32 p_cols,",
        "    .param .f32 p_beta,",
        "    .param .f32 p_wd,",
        "    .param .f32 p_eps",
        ") {",
        "    .shared .align 4 .f32 sm_red[8];",
        "    .reg .pred %p_l0, %p_loop;",
        "    .reg .b16 %h0;",
        "    .reg .u32 %r_tid, %col, %rows, %cols, %r, %lane, %warp;",
        "    .reg .u64 %rd_w, %rd_g, %rd_m, %rd_sc, %rd_off, %rd_col, %rd_ptr, %tmp_rd0, %p_off;",
        "    .reg .f32 %lr, %clip_s, %beta, %one_m_b, %wd, %eps, %decay;",
        "    .reg .f32 %wval, %gval, %mval, %tval, %wcand, %sh;",
        "    .reg .f32 %dot_wm, %tsq, %inv_tn, %wsq, %inv_wn, %step_scale;",
        "",
        "    mov.u32 %col, %ctaid.x;",
        "    ld.param.u32 %cols, [p_cols];",
        "    setp.ge.u32 %p_l0, %col, %cols;",
        "    @%p_l0 bra EXIT;",
        "",
        "    ld.param.u64 %rd_w, [p_w];",
        "    ld.param.u64 %rd_g, [p_g];",
        "    ld.param.u64 %rd_m, [p_m_buf];",
        "    ld.param.u64 %rd_sc, [p_lr];         ld.global.f32 %lr, [%rd_sc];",
        "    ld.param.u64 %rd_sc, [p_clip_scale]; ld.global.f32 %clip_s, [%rd_sc];",
        "    ld.param.u32 %rows, [p_rows];",
        "    ld.param.f32 %beta, [p_beta];",
        "    ld.param.f32 %wd, [p_wd];",
        "    ld.param.f32 %eps, [p_eps];",
        f"    sub.f32 %one_m_b, {_F32_ONE}, %beta;",
        "    mul.f32 %decay, %lr, %wd;",
        f"    sub.f32 %decay, {_F32_ONE}, %decay;",
        "    mov.u32 %r_tid, %tid.x;",
        "    and.b32 %lane, %r_tid, 31;",
        "    shr.u32 %warp, %r_tid, 5;",
        "    cvt.u64.u32 %rd_col, %col;",
        "",
        "    // Pass 1: Update momentum M_new & accumulate <W, M_new>",
        f"    mov.f32 %dot_wm, {_F32_ZERO};",
        "    mov.u32 %r, %r_tid;",
        "PASS1:",
        "    setp.ge.u32 %p_loop, %r, %rows;",
        "    @%p_loop bra PASS1_DONE;",
        "    mul.wide.u32 %rd_off, %r, %cols;",
        "    add.u64 %rd_off, %rd_off, %rd_col;",
        f"    mul.lo.u64 %rd_off, %rd_off, {eb};",
        "    add.u64 %rd_ptr, %rd_w, %rd_off;",
        *emit_ld_elem(dt, "%wval", "%rd_ptr", "%h0"),
        "    add.u64 %rd_ptr, %rd_g, %rd_off;",
        *emit_ld_elem(dt, "%gval", "%rd_ptr", "%h0"),
        "    mul.f32 %gval, %gval, %clip_s;",
        "    add.u64 %rd_ptr, %rd_m, %rd_off;",
        *emit_ld_elem(dt, "%mval", "%rd_ptr", "%h0"),
        "    mul.f32 %mval, %beta, %mval;",
        "    fma.rn.f32 %mval, %one_m_b, %gval, %mval;",
        *emit_st_elem(dt, "%mval", "%rd_ptr", "%h0"),
        "    fma.rn.f32 %dot_wm, %wval, %mval, %dot_wm;",
        "    add.u32 %r, %r, 256;",
        "    bra PASS1;",
        "PASS1_DONE:",
        *emit_cta_reduce_sum_256("%dot_wm", "sm_red", label="AFTER_M1_RED"),
        "    bar.sync 0;",
        "",
        "    // Pass 2: Accumulate tangent norm ||M_new - <W, M_new> * W||_2^2",
        f"    mov.f32 %tsq, {_F32_ZERO};",
        "    mov.u32 %r, %r_tid;",
        "PASS2:",
        "    setp.ge.u32 %p_loop, %r, %rows;",
        "    @%p_loop bra PASS2_DONE;",
        "    mul.wide.u32 %rd_off, %r, %cols;",
        "    add.u64 %rd_off, %rd_off, %rd_col;",
        f"    mul.lo.u64 %rd_off, %rd_off, {eb};",
        "    add.u64 %rd_ptr, %rd_w, %rd_off;",
        *emit_ld_elem(dt, "%wval", "%rd_ptr", "%h0"),
        "    add.u64 %rd_ptr, %rd_m, %rd_off;",
        *emit_ld_elem(dt, "%mval", "%rd_ptr", "%h0"),
        "    neg.f32 %tval, %dot_wm;",
        "    fma.rn.f32 %tval, %tval, %wval, %mval;",
        "    fma.rn.f32 %tsq, %tval, %tval, %tsq;",
        "    add.u32 %r, %r, 256;",
        "    bra PASS2;",
        "PASS2_DONE:",
        *emit_cta_reduce_sum_256("%tsq", "sm_red", label="AFTER_M2_RED"),
        "    bar.sync 0;",
        "    sqrt.rn.f32 %inv_tn, %tsq;",
        "    add.f32 %inv_tn, %inv_tn, %eps;",
        f"    div.rn.f32 %inv_tn, {_F32_ONE}, %inv_tn;",
        "    mul.f32 %step_scale, %lr, %inv_tn;",
        "",
        "    // Pass 3: Accumulate retracted candidate norm ||decay*W - (lr/||T||)*T||_2^2",
        f"    mov.f32 %wsq, {_F32_ZERO};",
        "    mov.u32 %r, %r_tid;",
        "PASS3:",
        "    setp.ge.u32 %p_loop, %r, %rows;",
        "    @%p_loop bra PASS3_DONE;",
        "    mul.wide.u32 %rd_off, %r, %cols;",
        "    add.u64 %rd_off, %rd_off, %rd_col;",
        f"    mul.lo.u64 %rd_off, %rd_off, {eb};",
        "    add.u64 %rd_ptr, %rd_w, %rd_off;",
        *emit_ld_elem(dt, "%wval", "%rd_ptr", "%h0"),
        "    add.u64 %rd_ptr, %rd_m, %rd_off;",
        *emit_ld_elem(dt, "%mval", "%rd_ptr", "%h0"),
        "    neg.f32 %tval, %dot_wm;",
        "    fma.rn.f32 %tval, %tval, %wval, %mval;",
        "    mul.f32 %wcand, %decay, %wval;",
        "    neg.f32 %tval, %tval;",
        "    fma.rn.f32 %wcand, %step_scale, %tval, %wcand;",
        "    fma.rn.f32 %wsq, %wcand, %wcand, %wsq;",
        "    add.u32 %r, %r, 256;",
        "    bra PASS3;",
        "PASS3_DONE:",
        *emit_cta_reduce_sum_256("%wsq", "sm_red", label="AFTER_M3_RED"),
        "    bar.sync 0;",
        "    sqrt.rn.f32 %inv_wn, %wsq;",
        "    max.f32 %inv_wn, %inv_wn, %eps;",
        f"    div.rn.f32 %inv_wn, {_F32_ONE}, %inv_wn;",
        "",
        "    // Pass 4: Write unit-sphere retracted W_new[:, col]",
        "    mov.u32 %r, %r_tid;",
        "PASS4:",
        "    setp.ge.u32 %p_loop, %r, %rows;",
        "    @%p_loop bra EXIT;",
        "    mul.wide.u32 %rd_off, %r, %cols;",
        "    add.u64 %rd_off, %rd_off, %rd_col;",
        f"    mul.lo.u64 %rd_off, %rd_off, {eb};",
        "    add.u64 %rd_ptr, %rd_w, %rd_off;",
        *emit_ld_elem(dt, "%wval", "%rd_ptr", "%h0"),
        "    add.u64 %rd_ptr, %rd_m, %rd_off;",
        *emit_ld_elem(dt, "%mval", "%rd_ptr", "%h0"),
        "    neg.f32 %tval, %dot_wm;",
        "    fma.rn.f32 %tval, %tval, %wval, %mval;",
        "    mul.f32 %wcand, %decay, %wval;",
        "    neg.f32 %tval, %tval;",
        "    fma.rn.f32 %wcand, %step_scale, %tval, %wcand;",
        "    mul.f32 %wcand, %wcand, %inv_wn;",
        "    add.u64 %rd_ptr, %rd_w, %rd_off;",
        *emit_st_elem(dt, "%wcand", "%rd_ptr", "%h0"),
        "    add.u32 %r, %r, 256;",
        "    bra PASS4;",
        "EXIT:",
        "    ret;",
        "}",
    ]
    return kname, "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# 4. Graph-Safe Utility Primitives (EMA, Step, Linear Combine3, Identity, Transpose)
# ---------------------------------------------------------------------------


def skewon_cayley_step_ptx(target: str, *, dtype: str = "bfloat16") -> tuple[str, str]:
    """Generate PTX 8.8 for graph-safe closed-form Skewon Cayley retraction reading device ``lr``.

    For skew-symmetric partial isometry ``Y = -msign(skew(M W^T))`` (satisfying ``Y^3 = -Y``),
    the exact Cayley transform ``(I - (eta/2) Y)^{-1} (I + (eta/2) Y) W`` collapses without any
    matrix inversion to:
        ``W_new = W + (eta / (1 + eta^2/4)) * (Y W) + ((eta^2/2) / (1 + eta^2/4)) * (Y^2 W)``.
    Reading ``eta`` from device scalar pointer ``p_lr`` preserves ``CUDAGraph`` ``set_lr()`` safety.
    """
    dt = _norm_dt(dtype)
    eb = _elem_bytes(dt)
    kname = f"sleek_rm_skewon_cayley_step_{_dt_tag(dt)}"
    lines: list[str] = [
        ".version 8.8",
        f".target {target}",
        ".address_size 64",
        "",
        f".visible .entry {kname}(",
        "    .param .u64 p_w,",
        "    .param .u64 p_yw,",
        "    .param .u64 p_y2w,",
        "    .param .u64 p_out,",
        "    .param .u64 p_lr,",
        "    .param .u32 p_numel",
        ") {",
        "    .reg .pred %p_oob;",
        "    .reg .b16 %h0;",
        "    .reg .u32 %idx, %numel, %r_ctaid, %r_tid;",
        "    .reg .u64 %rd_w, %rd_yw, %rd_y2w, %rd_out, %rd_sc, %rd_off, %rd_ptr;",
        "    .reg .f32 %eta, %eta2, %denom, %c1, %c2, %vw, %vyw, %vy2w, %acc;",
        "",
        "    mov.u32 %r_ctaid, %ctaid.x;",
        "    mov.u32 %r_tid, %tid.x;",
        "    mad.lo.u32 %idx, %r_ctaid, 256, %r_tid;",
        "    ld.param.u32 %numel, [p_numel];",
        "    setp.ge.u32 %p_oob, %idx, %numel;",
        "    @%p_oob bra EXIT;",
        "",
        "    ld.param.u64 %rd_w, [p_w];",
        "    ld.param.u64 %rd_yw, [p_yw];",
        "    ld.param.u64 %rd_y2w, [p_y2w];",
        "    ld.param.u64 %rd_out, [p_out];",
        "    ld.param.u64 %rd_sc, [p_lr];",
        "    ld.global.f32 %eta, [%rd_sc];",
        "    mul.f32 %eta2, %eta, %eta;",
        f"    fma.rn.f32 %denom, {_F32_QUARTER}, %eta2, {_F32_ONE};",
        "    div.rn.f32 %c1, %eta, %denom;",
        f"    mul.f32 %c2, {_F32_HALF}, %eta2;",
        "    div.rn.f32 %c2, %c2, %denom;",
        f"    mul.wide.u32 %rd_off, %idx, {eb};",
        "    add.u64 %rd_ptr, %rd_w, %rd_off;",
        *emit_ld_elem(dt, "%vw", "%rd_ptr", "%h0"),
        "    add.u64 %rd_ptr, %rd_yw, %rd_off;",
        *emit_ld_elem(dt, "%vyw", "%rd_ptr", "%h0"),
        "    add.u64 %rd_ptr, %rd_y2w, %rd_off;",
        *emit_ld_elem(dt, "%vy2w", "%rd_ptr", "%h0"),
        "    fma.rn.f32 %acc, %c1, %vyw, %vw;",
        "    fma.rn.f32 %acc, %c2, %vy2w, %acc;",
        "    add.u64 %rd_ptr, %rd_out, %rd_off;",
        *emit_st_elem(dt, "%acc", "%rd_ptr", "%h0"),
        "EXIT:",
        "    ret;",
        "}",
    ]
    return kname, "\n".join(lines) + "\n"


def linear_combine3_ptx(target: str, *, dtype: str = "bfloat16") -> tuple[str, str]:
    """Generate PTX 8.8 computing ``Out[i] = c0*A[i] + c1*B[i] + c2*C[i]`` (supports Skewon Cayley/geodesic)."""
    dt = _norm_dt(dtype)
    eb = _elem_bytes(dt)
    kname = f"sleek_rm_linear_combine3_{_dt_tag(dt)}"
    lines: list[str] = [
        ".version 8.8",
        f".target {target}",
        ".address_size 64",
        "",
        f".visible .entry {kname}(",
        "    .param .u64 p_a,",
        "    .param .u64 p_b,",
        "    .param .u64 p_c,",
        "    .param .u64 p_out,",
        "    .param .u32 p_numel,",
        "    .param .f32 p_c0,",
        "    .param .f32 p_c1,",
        "    .param .f32 p_c2",
        ") {",
        "    .reg .pred %p_oob;",
        "    .reg .b16 %h0;",
        "    .reg .u32 %idx, %numel, %r_ctaid, %r_tid;",
        "    .reg .u64 %rd_a, %rd_b, %rd_c, %rd_out, %rd_off, %rd_ptr;",
        "    .reg .f32 %c0, %c1, %c2, %va, %vb, %vc, %acc;",
        "",
        "    mov.u32 %r_ctaid, %ctaid.x;",
        "    mov.u32 %r_tid, %tid.x;",
        "    mad.lo.u32 %idx, %r_ctaid, 256, %r_tid;",
        "    ld.param.u32 %numel, [p_numel];",
        "    setp.ge.u32 %p_oob, %idx, %numel;",
        "    @%p_oob bra EXIT;",
        "",
        "    ld.param.u64 %rd_a, [p_a];",
        "    ld.param.u64 %rd_b, [p_b];",
        "    ld.param.u64 %rd_c, [p_c];",
        "    ld.param.u64 %rd_out, [p_out];",
        "    ld.param.f32 %c0, [p_c0];",
        "    ld.param.f32 %c1, [p_c1];",
        "    ld.param.f32 %c2, [p_c2];",
        f"    mul.wide.u32 %rd_off, %idx, {eb};",
        "    add.u64 %rd_ptr, %rd_a, %rd_off;",
        *emit_ld_elem(dt, "%va", "%rd_ptr", "%h0"),
        "    add.u64 %rd_ptr, %rd_b, %rd_off;",
        *emit_ld_elem(dt, "%vb", "%rd_ptr", "%h0"),
        "    add.u64 %rd_ptr, %rd_c, %rd_off;",
        *emit_ld_elem(dt, "%vc", "%rd_ptr", "%h0"),
        "    mul.f32 %acc, %c0, %va;",
        "    fma.rn.f32 %acc, %c1, %vb, %acc;",
        "    fma.rn.f32 %acc, %c2, %vc, %acc;",
        "    add.u64 %rd_ptr, %rd_out, %rd_off;",
        *emit_st_elem(dt, "%acc", "%rd_ptr", "%h0"),
        "EXIT:",
        "    ret;",
        "}",
    ]
    return kname, "\n".join(lines) + "\n"


def momentum_ema_ptx(target: str, *, dtype: str = "bfloat16", nesterov: bool = False) -> tuple[str, str]:
    """Generate PTX 8.8 for graph-safe momentum EMA ``M = beta*M + (1-beta)*(clip*G)`` into ``M`` & ``X0``."""
    dt = _norm_dt(dtype)
    eb = _elem_bytes(dt)
    kname = f"sleek_rm_momentum_ema_{_dt_tag(dt)}_nest{int(bool(nesterov))}"
    lines: list[str] = [
        ".version 8.8",
        f".target {target}",
        ".address_size 64",
        "",
        f".visible .entry {kname}(",
        "    .param .u64 p_m,",
        "    .param .u64 p_g,",
        "    .param .u64 p_x0,",
        "    .param .u64 p_clip_scale,",
        "    .param .u32 p_numel,",
        "    .param .f32 p_beta",
        ") {",
        "    .reg .pred %p_oob;",
        "    .reg .b16 %h0;",
        "    .reg .u32 %idx, %numel, %r_ctaid, %r_tid;",
        "    .reg .u64 %rd_m, %rd_g, %rd_x0, %rd_sc, %rd_off, %rd_ptr;",
        "    .reg .f32 %beta, %one_m_b, %clip_s, %mval, %gval, %xval;",
        "",
        "    mov.u32 %r_ctaid, %ctaid.x;",
        "    mov.u32 %r_tid, %tid.x;",
        "    mad.lo.u32 %idx, %r_ctaid, 256, %r_tid;",
        "    ld.param.u32 %numel, [p_numel];",
        "    setp.ge.u32 %p_oob, %idx, %numel;",
        "    @%p_oob bra EXIT;",
        "",
        "    ld.param.u64 %rd_m, [p_m];",
        "    ld.param.u64 %rd_g, [p_g];",
        "    ld.param.u64 %rd_x0, [p_x0];",
        "    ld.param.u64 %rd_sc, [p_clip_scale];",
        "    ld.global.f32 %clip_s, [%rd_sc];",
        "    ld.param.f32 %beta, [p_beta];",
        f"    sub.f32 %one_m_b, {_F32_ONE}, %beta;",
        f"    mul.wide.u32 %rd_off, %idx, {eb};",
        "    add.u64 %rd_ptr, %rd_m, %rd_off;",
        *emit_ld_elem(dt, "%mval", "%rd_ptr", "%h0"),
        "    add.u64 %rd_ptr, %rd_g, %rd_off;",
        *emit_ld_elem(dt, "%gval", "%rd_ptr", "%h0"),
        "    mul.f32 %gval, %gval, %clip_s;",
        "    mul.f32 %mval, %beta, %mval;",
        "    fma.rn.f32 %mval, %one_m_b, %gval, %mval;",
        "    add.u64 %rd_ptr, %rd_m, %rd_off;",
        *emit_st_elem(dt, "%mval", "%rd_ptr", "%h0"),
    ]
    if nesterov:
        lines.extend(
            [
                "    mul.f32 %xval, %one_m_b, %gval;",
                "    fma.rn.f32 %xval, %beta, %mval, %xval;",
            ]
        )
    else:
        lines.append("    mov.f32 %xval, %mval;")
    lines.extend(
        [
            "    add.u64 %rd_ptr, %rd_x0, %rd_off;",
            *emit_st_elem(dt, "%xval", "%rd_ptr", "%h0"),
            "EXIT:",
            "    ret;",
            "}",
        ]
    )
    return kname, "\n".join(lines) + "\n"


def param_step_ptx(target: str, *, dtype: str = "bfloat16") -> tuple[str, str]:
    """Generate PTX 8.8 for graph-safe decoupled weight-decay step ``W = (1 - lr*wd)*W + sign*lr*scale*U``."""
    dt = _norm_dt(dtype)
    eb = _elem_bytes(dt)
    kname = f"sleek_rm_param_step_{_dt_tag(dt)}"
    lines: list[str] = [
        ".version 8.8",
        f".target {target}",
        ".address_size 64",
        "",
        f".visible .entry {kname}(",
        "    .param .u64 p_w,",
        "    .param .u64 p_u,",
        "    .param .u64 p_out,",
        "    .param .u64 p_lr,",
        "    .param .u32 p_numel,",
        "    .param .f32 p_wd,",
        "    .param .f32 p_update_scale",
        ") {",
        "    .reg .pred %p_oob;",
        "    .reg .b16 %h0;",
        "    .reg .u32 %idx, %numel, %r_ctaid, %r_tid;",
        "    .reg .u64 %rd_w, %rd_u, %rd_out, %rd_sc, %rd_off, %rd_ptr;",
        "    .reg .f32 %lr, %wd, %uscale, %decay, %eff, %wval, %uval, %outv;",
        "",
        "    mov.u32 %r_ctaid, %ctaid.x;",
        "    mov.u32 %r_tid, %tid.x;",
        "    mad.lo.u32 %idx, %r_ctaid, 256, %r_tid;",
        "    ld.param.u32 %numel, [p_numel];",
        "    setp.ge.u32 %p_oob, %idx, %numel;",
        "    @%p_oob bra EXIT;",
        "",
        "    ld.param.u64 %rd_w, [p_w];",
        "    ld.param.u64 %rd_u, [p_u];",
        "    ld.param.u64 %rd_out, [p_out];",
        "    ld.param.u64 %rd_sc, [p_lr];",
        "    ld.global.f32 %lr, [%rd_sc];",
        "    ld.param.f32 %wd, [p_wd];",
        "    ld.param.f32 %uscale, [p_update_scale];",
        "    mul.f32 %decay, %lr, %wd;",
        f"    sub.f32 %decay, {_F32_ONE}, %decay;",
        "    mul.f32 %eff, %lr, %uscale;",
        f"    mul.wide.u32 %rd_off, %idx, {eb};",
        "    add.u64 %rd_ptr, %rd_w, %rd_off;",
        *emit_ld_elem(dt, "%wval", "%rd_ptr", "%h0"),
        "    add.u64 %rd_ptr, %rd_u, %rd_off;",
        *emit_ld_elem(dt, "%uval", "%rd_ptr", "%h0"),
        "    mul.f32 %outv, %decay, %wval;",
        "    fma.rn.f32 %outv, %eff, %uval, %outv;",
        "    add.u64 %rd_ptr, %rd_out, %rd_off;",
        *emit_st_elem(dt, "%outv", "%rd_ptr", "%h0"),
        "EXIT:",
        "    ret;",
        "}",
    ]
    return kname, "\n".join(lines) + "\n"


def identity_init_ptx(target: str, *, dtype: str = "bfloat16") -> tuple[str, str]:
    """Generate PTX 8.8 initializing an ``M x M`` identity matrix ``Q = I_M`` (zero host sync)."""
    dt = _norm_dt(dtype)
    eb = _elem_bytes(dt)
    kname = f"sleek_rm_identity_init_{_dt_tag(dt)}"
    lines: list[str] = [
        ".version 8.8",
        f".target {target}",
        ".address_size 64",
        "",
        f".visible .entry {kname}(",
        "    .param .u64 p_q,",
        "    .param .u32 p_m",
        ") {",
        "    .reg .pred %p_oob, %p_diag;",
        "    .reg .b16 %h0;",
        "    .reg .u32 %idx, %total, %m, %r, %c, %r_ctaid, %r_tid;",
        "    .reg .u64 %rd_q, %rd_off;",
        "    .reg .f32 %val;",
        "",
        "    mov.u32 %r_ctaid, %ctaid.x;",
        "    mov.u32 %r_tid, %tid.x;",
        "    mad.lo.u32 %idx, %r_ctaid, 256, %r_tid;",
        "    ld.param.u32 %m, [p_m];",
        "    mul.lo.u32 %total, %m, %m;",
        "    setp.ge.u32 %p_oob, %idx, %total;",
        "    @%p_oob bra EXIT;",
        "",
        "    ld.param.u64 %rd_q, [p_q];",
        "    div.u32 %r, %idx, %m;",
        "    rem.u32 %c, %idx, %m;",
        "    setp.eq.u32 %p_diag, %r, %c;",
        f"    selp.f32 %val, {_F32_ONE}, {_F32_ZERO}, %p_diag;",
        f"    mul.wide.u32 %rd_off, %idx, {eb};",
        "    add.u64 %rd_off, %rd_q, %rd_off;",
        *emit_st_elem(dt, "%val", "%rd_off", "%h0"),
        "EXIT:",
        "    ret;",
        "}",
    ]
    return kname, "\n".join(lines) + "\n"


def transpose_2d_ptx(target: str, *, dtype: str = "bfloat16") -> tuple[str, str]:
    """Generate PTX 8.8 for coalesced bank-conflict-free ``16x16`` SMEM-padded 2-D matrix transpose."""
    dt = _norm_dt(dtype)
    eb = _elem_bytes(dt)
    kname = f"sleek_rm_transpose_2d_{_dt_tag(dt)}"
    lines: list[str] = [
        ".version 8.8",
        f".target {target}",
        ".address_size 64",
        "",
        f".visible .entry {kname}(",
        "    .param .u64 p_in,",
        "    .param .u64 p_out,",
        "    .param .u32 p_rows,",
        "    .param .u32 p_cols",
        ") {",
        "    .shared .align 16 .f32 smT[272];",  # 16 * 17 padded stride
        "    .reg .pred %p_in, %p_out;",
        "    .reg .b16 %h0;",
        "    .reg .u32 %r_tid, %lx, %ly, %bx, %by, %rows, %cols, %r, %c, %sidx;",
        "    .reg .u64 %rd_in, %rd_out, %rd_off, %rd_tmp, %rd_sp;",
        "    .reg .f32 %val;",
        "",
        "    mov.u32 %r_tid, %tid.x;",
        "    and.b32 %lx, %r_tid, 15;",
        "    shr.u32 %ly, %r_tid, 4;",
        "    mov.u32 %bx, %ctaid.x;",
        "    mov.u32 %by, %ctaid.y;",
        "    ld.param.u64 %rd_in, [p_in];",
        "    ld.param.u64 %rd_out, [p_out];",
        "    ld.param.u32 %rows, [p_rows];",
        "    ld.param.u32 %cols, [p_cols];",
        "",
        "    shl.b32 %r, %by, 4;",
        "    add.u32 %r, %r, %ly;",
        "    shl.b32 %c, %bx, 4;",
        "    add.u32 %c, %c, %lx;",
        f"    mov.f32 %val, {_F32_ZERO};",
        "    setp.lt.u32 %p_in, %r, %rows;",
        "    setp.lt.and.u32 %p_in, %c, %cols, %p_in;",
        "    @!%p_in bra SKIP_LD;",
        "    mul.wide.u32 %rd_off, %r, %cols;",
        "    cvt.u64.u32 %rd_tmp, %c;",
        "    add.u64 %rd_off, %rd_off, %rd_tmp;",
        f"    mul.lo.u64 %rd_off, %rd_off, {eb};",
        "    add.u64 %rd_off, %rd_in, %rd_off;",
        *emit_ld_elem(dt, "%val", "%rd_off", "%h0"),
        "SKIP_LD:",
        "    mad.lo.u32 %sidx, %ly, 17, %lx;",
        "    mul.wide.u32 %rd_off, %sidx, 4;",
        "    mov.u64 %rd_sp, smT;",
        "    add.u64 %rd_sp, %rd_sp, %rd_off;",
        "    st.shared.f32 [%rd_sp], %val;",
        "    bar.sync 0;",
        "",
        "    // Write transposed tile: out_row = bx*16 + ly, out_col = by*16 + lx",
        "    shl.b32 %r, %bx, 4;",
        "    add.u32 %r, %r, %ly;",
        "    shl.b32 %c, %by, 4;",
        "    add.u32 %c, %c, %lx;",
        "    setp.lt.u32 %p_out, %r, %cols;",
        "    setp.lt.and.u32 %p_out, %c, %rows, %p_out;",
        "    @!%p_out bra EXIT;",
        "    mad.lo.u32 %sidx, %lx, 17, %ly;",
        "    mul.wide.u32 %rd_off, %sidx, 4;",
        "    mov.u64 %rd_sp, smT;",
        "    add.u64 %rd_sp, %rd_sp, %rd_off;",
        "    ld.shared.f32 %val, [%rd_sp];",
        "    mul.wide.u32 %rd_off, %r, %rows;",
        "    cvt.u64.u32 %rd_tmp, %c;",
        "    add.u64 %rd_off, %rd_off, %rd_tmp;",
        f"    mul.lo.u64 %rd_off, %rd_off, {eb};",
        "    add.u64 %rd_off, %rd_out, %rd_off;",
        *emit_st_elem(dt, "%val", "%rd_off", "%h0"),
        "EXIT:",
        "    ret;",
        "}",
    ]
    return kname, "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# CPU Static Preflight Compilation & Fence-Lint Audit ($0.00)
# ---------------------------------------------------------------------------


def compile_spectral_kernel(
    kname: str,
    ptx_src: str,
    target: str,
    *,
    allow_spill: bool = False,
) -> dict[str, Any]:
    """Compile a pure-PTX 8.8 spectral kernel on CPU, enforcing ``0 B`` spills and ``sleek_ptx`` lint."""
    reports = sleek_ptx.lint_text(ptx_src)
    diags = sleek_ptx.diagnostics(reports)
    verdict = sleek_ptx.verdict(reports)
    if verdict == "fail" or diags:
        raise RuntimeError(f"sleek_ptx fence_lint failed for {kname} ({target}): verdict={verdict}, diags={diags}")
    cubin, stats = compile_ptx_to_cubin(ptx_src, target=target, allow_spill=allow_spill, lint=True)
    stack_b = int(stats.get("stack_bytes", 0))
    sp_st = int(stats.get("spill_stores", 0))
    sp_ld = int(stats.get("spill_loads", 0))
    if not allow_spill and (stack_b != 0 or sp_st != 0 or sp_ld != 0):
        raise RuntimeError(f"Non-zero spill for {kname} ({target}): {stats}")
    return {
        "name": kname,
        "target": target,
        "regs": int(stats.get("regs", 0)),
        "stack_bytes": stack_b,
        "spill_stores": sp_st,
        "spill_loads": sp_ld,
        "smem_bytes": int(stats.get("smem_bytes", 0)),
        "cubin_bytes": len(cubin),
        "fence_lint_verdict": verdict,
        "fence_lint_diagnostics": len(diags),
        "cubin": cubin,
        "ptx": ptx_src,
    }


def _all_kernel_specs(target: str, dtypes: tuple[str, ...]) -> list[tuple[str, str]]:
    specs: list[tuple[str, str]] = [frob_finalize_inv_ptx(target)]
    for dt in dtypes:
        specs.extend(
            [
                frob_row_sq_ptx(target, dtype=dt),
                frob_scale_ptx(target, in_dtype=dt, out_dtype=dt),
                sym_gram_ptx(target, in_dtype=dt, out_dtype=dt),
                sym_poly_quad_ptx(target, dtype=dt),
                poly_apply_gemm_ptx(target, dtype=dt),
                stiefel_sym_skew_wtg_ptx(target, dtype=dt),
                skewon_skew_gwt_ptx(target, dtype=dt),
                skewon_cayley_step_ptx(target, dtype=dt),
                mano_oblique_step_ptx(target, dtype=dt),
                linear_combine3_ptx(target, dtype=dt),
                momentum_ema_ptx(target, dtype=dt, nesterov=False),
                momentum_ema_ptx(target, dtype=dt, nesterov=True),
                param_step_ptx(target, dtype=dt),
                identity_init_ptx(target, dtype=dt),
                transpose_2d_ptx(target, dtype=dt),
            ]
        )
    return specs


def compile_all_spectral_kernels(
    targets: tuple[str, ...] = BLACKWELL_TARGETS,
    *,
    dtypes: tuple[str, ...] = ("bfloat16", "float32"),
    allow_spill: bool = False,
    include_bytes: bool = False,
) -> list[dict[str, Any]]:
    """Compile and statically audit every PTX 8.8 kernel across all requested Blackwell targets on CPU."""
    records: list[dict[str, Any]] = []
    for tgt in targets:
        for kname, ptx_src in _all_kernel_specs(tgt, dtypes):
            rec = compile_spectral_kernel(kname, ptx_src, tgt, allow_spill=allow_spill)
            if not include_bytes:
                rec = {k: v for k, v in rec.items() if k not in ("cubin", "ptx")}
            records.append(rec)
    return records


# ---------------------------------------------------------------------------
# GPU NativeKernel Launch Helpers (100% CUDAGraph-capturable, zero allocs)
# ---------------------------------------------------------------------------


def _load_nk(key: tuple[Any, ...], kname: str, ptx_src: str, target: str) -> NativeKernel:
    def _build() -> bytes:
        cubin, _ = compile_ptx_to_cubin(ptx_src, target=target, allow_spill=False, lint=True)
        return cubin

    return get_native_kernel("riemannian_muon", key, kname, _build)


def launch_frob_normalize(
    x: Any,
    y: Any,
    row_sq_buf: Any,
    inv_norm_buf: Any,
    *,
    rows: int,
    cols: int,
    safety_factor: float = 1.0,
    eps: float = 1e-7,
    target: str | None = None,
    stream: Any = None,
) -> None:
    """Launch 3-kernel deterministic Frobenius normalization ``y = x / (safety * ||x||_F + eps)``."""
    tgt = str(resolve_target(target))
    st = resolve_stream(x, stream)
    dt_in = _norm_dt(str(x.dtype.name))
    dt_out = _norm_dt(str(y.dtype.name))
    numel = int(rows) * int(cols)

    k1, p1 = frob_row_sq_ptx(tgt, dtype=dt_in)
    nk1 = _load_nk(("frob_row_sq", tgt, dt_in), k1, p1, tgt)
    nk1.launch((int(rows), 1, 1), (256, 1, 1), [x, row_sq_buf, ("u32", int(rows)), ("u32", int(cols))], stream=st)

    k2, p2 = frob_finalize_inv_ptx(tgt)
    nk2 = _load_nk(("frob_finalize_inv", tgt), k2, p2, tgt)
    nk2.launch(
        (1, 1, 1),
        (256, 1, 1),
        [row_sq_buf, inv_norm_buf, ("u32", int(rows)), ("f32", float(safety_factor)), ("f32", float(eps))],
        stream=st,
    )

    k3, p3 = frob_scale_ptx(tgt, in_dtype=dt_in, out_dtype=dt_out)
    nk3 = _load_nk(("frob_scale", tgt, dt_in, dt_out), k3, p3, tgt)
    grid_x = max(1, (numel + 255) // 256)
    nk3.launch((grid_x, 1, 1), (256, 1, 1), [x, y, inv_norm_buf, ("u32", numel)], stream=st)


def launch_sym_gram(
    x: Any,
    g_out: Any,
    *,
    m: int,
    k: int,
    target: str | None = None,
    stream: Any = None,
) -> None:
    """Launch symmetry-exploiting ``G = X @ X^T`` using strictly ``T*(T+1)//2`` upper-triangle CTAs."""
    tgt = str(resolve_target(target))
    st = resolve_stream(x, stream)
    dt_in = _norm_dt(str(x.dtype.name))
    dt_out = _norm_dt(str(g_out.dtype.name))
    kname, ptx_src = sym_gram_ptx(tgt, in_dtype=dt_in, out_dtype=dt_out)
    nk = _load_nk(("sym_gram", tgt, dt_in, dt_out), kname, ptx_src, tgt)
    n_tiles = upper_tri_tile_count(m, TILE_MN)
    nk.launch((n_tiles, 1, 1), (256, 1, 1), [x, g_out, ("u32", int(m)), ("u32", int(k))], stream=st)


def launch_sym_poly_quad(
    g: Any,
    b_out: Any,
    *,
    m: int,
    b: float,
    c: float,
    target: str | None = None,
    stream: Any = None,
) -> None:
    """Launch fused symmetric quadratic polynomial ``B = b*G + c*(G @ G^T)``."""
    tgt = str(resolve_target(target))
    st = resolve_stream(g, stream)
    dt = _norm_dt(str(g.dtype.name))
    kname, ptx_src = sym_poly_quad_ptx(tgt, dtype=dt)
    nk = _load_nk(("sym_poly_quad", tgt, dt), kname, ptx_src, tgt)
    n_tiles = upper_tri_tile_count(m, TILE_MN)
    nk.launch(
        (n_tiles, 1, 1),
        (256, 1, 1),
        [g, b_out, ("u32", int(m)), ("f32", float(b)), ("f32", float(c))],
        stream=st,
    )


def launch_poly_apply_gemm(
    b_mat: Any,
    x_mat: Any,
    c_mat: Any,
    y_out: Any,
    *,
    m: int,
    n: int,
    k: int,
    a: float,
    beta: float = 1.0,
    target: str | None = None,
    stream: Any = None,
) -> None:
    """Launch fused residual GEMM ``Y = a*C + beta*(B @ X)``."""
    tgt = str(resolve_target(target))
    st = resolve_stream(b_mat, stream)
    dt = _norm_dt(str(b_mat.dtype.name))
    kname, ptx_src = poly_apply_gemm_ptx(tgt, dtype=dt)
    nk = _load_nk(("poly_apply_gemm", tgt, dt), kname, ptx_src, tgt)
    gx = max(1, (int(n) + TILE_MN - 1) // TILE_MN)
    gy = max(1, (int(m) + TILE_MN - 1) // TILE_MN)
    nk.launch(
        (gx, gy, 1),
        (256, 1, 1),
        [
            b_mat,
            x_mat,
            c_mat,
            y_out,
            ("u32", int(m)),
            ("u32", int(n)),
            ("u32", int(k)),
            ("f32", float(a)),
            ("f32", float(beta)),
        ],
        stream=st,
    )


def launch_stiefel_sym_skew_wtg(
    w: Any,
    g: Any,
    sym_out: Any,
    skew_out: Any,
    wtg_out: Any,
    *,
    m: int,
    n: int,
    target: str | None = None,
    stream: Any = None,
) -> None:
    """Launch fused Stiefel ``W^T G -> (sym, skew, wtg)`` upper-triangular kernel."""
    tgt = str(resolve_target(target))
    st = resolve_stream(w, stream)
    dt = _norm_dt(str(w.dtype.name))
    kname, ptx_src = stiefel_sym_skew_wtg_ptx(tgt, dtype=dt)
    nk = _load_nk(("stiefel_sym_skew_wtg", tgt, dt), kname, ptx_src, tgt)
    n_tiles = upper_tri_tile_count(n, TILE_MN)
    nk.launch(
        (n_tiles, 1, 1),
        (256, 1, 1),
        [w, g, sym_out, skew_out, wtg_out, ("u32", int(m)), ("u32", int(n))],
        stream=st,
    )


def launch_skewon_skew_gwt(
    g: Any,
    w: Any,
    a_out: Any,
    *,
    m: int,
    n: int,
    target: str | None = None,
    stream: Any = None,
) -> None:
    """Launch fused Skewon skew-symmetric generator ``A = 0.5*(G W^T - W G^T)``."""
    tgt = str(resolve_target(target))
    st = resolve_stream(w, stream)
    dt = _norm_dt(str(w.dtype.name))
    kname, ptx_src = skewon_skew_gwt_ptx(tgt, dtype=dt)
    nk = _load_nk(("skewon_skew_gwt", tgt, dt), kname, ptx_src, tgt)
    n_tiles = upper_tri_tile_count(m, TILE_MN)
    nk.launch((n_tiles, 1, 1), (256, 1, 1), [g, w, a_out, ("u32", int(m)), ("u32", int(n))], stream=st)


def launch_skewon_cayley_step(
    w: Any,
    yw: Any,
    y2w: Any,
    out: Any,
    lr_buf: Any,
    *,
    numel: int,
    target: str | None = None,
    stream: Any = None,
) -> None:
    """Launch graph-safe closed-form Skewon Cayley retraction reading device ``lr_buf``."""
    tgt = str(resolve_target(target))
    st = resolve_stream(w, stream)
    dt = _norm_dt(str(w.dtype.name))
    kname, ptx_src = skewon_cayley_step_ptx(tgt, dtype=dt)
    nk = _load_nk(("skewon_cayley_step", tgt, dt), kname, ptx_src, tgt)
    gx = max(1, (int(numel) + 255) // 256)
    nk.launch((gx, 1, 1), (256, 1, 1), [w, yw, y2w, out, lr_buf, ("u32", int(numel))], stream=st)


def launch_mano_oblique_step(
    w: Any,
    g: Any,
    m_buf: Any,
    lr_buf: Any,
    clip_scale_buf: Any,
    *,
    rows: int,
    cols: int,
    beta: float,
    weight_decay: float,
    eps: float = 1e-8,
    target: str | None = None,
    stream: Any = None,
) -> None:
    """Launch fused single-CTA-per-column Oblique-manifold Mano step."""
    tgt = str(resolve_target(target))
    st = resolve_stream(w, stream)
    dt = _norm_dt(str(w.dtype.name))
    kname, ptx_src = mano_oblique_step_ptx(tgt, dtype=dt)
    nk = _load_nk(("mano_oblique_step", tgt, dt), kname, ptx_src, tgt)
    nk.launch(
        (int(cols), 1, 1),
        (256, 1, 1),
        [
            w,
            g,
            m_buf,
            lr_buf,
            clip_scale_buf,
            ("u32", int(rows)),
            ("u32", int(cols)),
            ("f32", float(beta)),
            ("f32", float(weight_decay)),
            ("f32", float(eps)),
        ],
        stream=st,
    )


def launch_linear_combine3(
    a: Any,
    b: Any,
    c: Any,
    out: Any,
    *,
    numel: int,
    c0: float,
    c1: float,
    c2: float,
    target: str | None = None,
    stream: Any = None,
) -> None:
    """Launch ``Out = c0*A + c1*B + c2*C``."""
    tgt = str(resolve_target(target))
    st = resolve_stream(a, stream)
    dt = _norm_dt(str(a.dtype.name))
    kname, ptx_src = linear_combine3_ptx(tgt, dtype=dt)
    nk = _load_nk(("linear_combine3", tgt, dt), kname, ptx_src, tgt)
    gx = max(1, (int(numel) + 255) // 256)
    nk.launch(
        (gx, 1, 1),
        (256, 1, 1),
        [a, b, c, out, ("u32", int(numel)), ("f32", float(c0)), ("f32", float(c1)), ("f32", float(c2))],
        stream=st,
    )


def launch_momentum_ema(
    m_buf: Any,
    g: Any,
    x0_out: Any,
    clip_scale_buf: Any,
    *,
    numel: int,
    beta: float,
    nesterov: bool = False,
    target: str | None = None,
    stream: Any = None,
) -> None:
    """Launch graph-safe momentum EMA update writing ``m_buf`` and ``x0_out``."""
    tgt = str(resolve_target(target))
    st = resolve_stream(m_buf, stream)
    dt = _norm_dt(str(m_buf.dtype.name))
    kname, ptx_src = momentum_ema_ptx(tgt, dtype=dt, nesterov=nesterov)
    nk = _load_nk(("momentum_ema", tgt, dt, bool(nesterov)), kname, ptx_src, tgt)
    gx = max(1, (int(numel) + 255) // 256)
    nk.launch(
        (gx, 1, 1),
        (256, 1, 1),
        [m_buf, g, x0_out, clip_scale_buf, ("u32", int(numel)), ("f32", float(beta))],
        stream=st,
    )


def launch_param_step(
    w: Any,
    u: Any,
    out: Any,
    lr_buf: Any,
    *,
    numel: int,
    weight_decay: float,
    update_scale: float = -1.0,
    target: str | None = None,
    stream: Any = None,
) -> None:
    """Launch graph-safe ``out = (1 - lr*wd)*w + lr*update_scale*u``."""
    tgt = str(resolve_target(target))
    st = resolve_stream(w, stream)
    dt = _norm_dt(str(w.dtype.name))
    kname, ptx_src = param_step_ptx(tgt, dtype=dt)
    nk = _load_nk(("param_step", tgt, dt), kname, ptx_src, tgt)
    gx = max(1, (int(numel) + 255) // 256)
    nk.launch(
        (gx, 1, 1),
        (256, 1, 1),
        [w, u, out, lr_buf, ("u32", int(numel)), ("f32", float(weight_decay)), ("f32", float(update_scale))],
        stream=st,
    )


def launch_identity_init(
    q: Any,
    *,
    m: int,
    target: str | None = None,
    stream: Any = None,
) -> None:
    """Launch zero-host-sync ``Q = I_m`` initializer."""
    tgt = str(resolve_target(target))
    st = resolve_stream(q, stream)
    dt = _norm_dt(str(q.dtype.name))
    kname, ptx_src = identity_init_ptx(tgt, dtype=dt)
    nk = _load_nk(("identity_init", tgt, dt), kname, ptx_src, tgt)
    total = int(m) * int(m)
    gx = max(1, (total + 255) // 256)
    nk.launch((gx, 1, 1), (256, 1, 1), [q, ("u32", int(m))], stream=st)


def launch_transpose_2d(
    inp: Any,
    out: Any,
    *,
    rows: int,
    cols: int,
    target: str | None = None,
    stream: Any = None,
) -> None:
    """Launch coalesced bank-conflict-free ``16x16`` 2-D matrix transpose."""
    tgt = str(resolve_target(target))
    st = resolve_stream(inp, stream)
    dt = _norm_dt(str(inp.dtype.name))
    kname, ptx_src = transpose_2d_ptx(tgt, dtype=dt)
    nk = _load_nk(("transpose_2d", tgt, dt), kname, ptx_src, tgt)
    gx = max(1, math.ceil(int(cols) / 16))
    gy = max(1, math.ceil(int(rows) / 16))
    nk.launch((gx, gy, 1), (256, 1, 1), [inp, out, ("u32", int(rows)), ("u32", int(cols))], stream=st)
