# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Pure-PTX 8.8 sparse Clebsch-Gordan / Segmented Tensor Product (STP) kernels (fwd + dx/dy/dw bwd).

Compiles sparse equivariant contractions directly into zero-spill Blackwell PTX without
materializing the dense ``[N, C, L1, L2]`` outer-product tensor.
"""
from __future__ import annotations

import functools
import hashlib
from typing import Any

from sleek.ptx import (
    compile_ptx_to_cubin,
    emit_ld_elem,
    emit_st_elem,
    emit_warp_reduce_sum,
    f32_hex,
    get_native_kernel,
    resolve_target,
)


def _stp_sig_hash(
    instructions: tuple[tuple[int, int, int, int, float], ...],
    l1: int,
    l2: int,
    l3: int,
    n_weights: int,
    per_edge_weight: bool,
    dt: str,
) -> str:
    h = hashlib.sha256(repr((instructions, l1, l2, l3, n_weights, per_edge_weight, dt)).encode("utf-8"))
    return h.hexdigest()[:12]


def generate_stp_fwd_ptx(
    *,
    target: str,
    instructions: tuple[tuple[int, int, int, int, float], ...],
    l1: int,
    l2: int,
    l3: int,
    n_weights: int,
    per_edge_weight: bool,
    dt: str,
) -> tuple[str, str]:
    """Zero-spill PTX forward for sparse Clebsch-Gordan contraction ``out[n,c,k] = sum cg*w*x[n,c,i]*y[n,j]``."""
    eb = 2 if dt == "bfloat16" else 4
    sig = _stp_sig_hash(instructions, l1, l2, l3, n_weights, per_edge_weight, dt)
    kname = f"sleek_stp_fwd_{sig}"
    by_k: dict[int, list[tuple[int, int, int, float]]] = {k: [] for k in range(l3)}
    for i, j, k, w, cg in instructions:
        by_k[k].append((i, j, w, cg))

    lines: list[str] = [
        ".version 8.8",
        f".target {target}",
        ".address_size 64",
        "",
        f".visible .entry {kname}(",
        "    .param .u64 p_x,",
        "    .param .u64 p_y,",
        "    .param .u64 p_w,",
        "    .param .u64 p_out,",
        "    .param .u32 p_n,",
        "    .param .u32 p_c",
        ") {",
        "    .reg .pred %p_ok;",
        "    .reg .b16 %h0;",
        "    .reg .u32 %r_tid, %r_bx, %r_by, %r_ntid, %n, %c, %nc;",
        "    .reg .u64 %rd_x, %rd_y, %rd_w, %rd_o, %bx, %by, %bw, %bo, %pt;",
        "    .reg .f32 %acc, %vx, %vy, %vw, %prod;",
        "",
        "    mov.u32 %r_tid, %tid.x;",
        "    mov.u32 %r_bx, %ctaid.y;",
        "    mov.u32 %r_by, %ctaid.x;",
        "    mov.u32 %r_ntid, %ntid.x;",
        "    mad.lo.u32 %r_tid, %r_bx, %r_ntid, %r_tid;",
        "    ld.param.u32 %n, [p_n];",
        "    ld.param.u32 %c, [p_c];",
        "    setp.ge.u32 %p_ok, %r_tid, %c;",
        "    @%p_ok bra EXIT;",
        "    setp.ge.u32 %p_ok, %r_by, %n;",
        "    @%p_ok bra EXIT;",
        "    ld.param.u64 %rd_x, [p_x];",
        "    ld.param.u64 %rd_y, [p_y];",
        "    ld.param.u64 %rd_w, [p_w];",
        "    ld.param.u64 %rd_o, [p_out];",
        "    mad.lo.u32 %nc, %r_by, %c, %r_tid;",
        f"    mul.wide.u32 %bx, %nc, {l1 * eb}; add.u64 %bx, %rd_x, %bx;",
        f"    mul.wide.u32 %by, %r_by, {l2 * eb}; add.u64 %by, %rd_y, %by;",
        f"    mul.wide.u32 %bw, {'%nc' if per_edge_weight else '%r_tid'}, {n_weights * eb}; add.u64 %bw, %rd_w, %bw;",
        f"    mul.wide.u32 %bo, %nc, {l3 * eb}; add.u64 %bo, %rd_o, %bo;",
    ]
    for k in range(l3):
        lines.append("    mov.f32 %acc, 0f00000000;")
        for i, j, w_i, cg in by_k[k]:
            lines.append(f"    add.u64 %pt, %bx, {i * eb};")
            lines.extend(emit_ld_elem(dt, "%vx", "%pt"))
            lines.append(f"    add.u64 %pt, %by, {j * eb};")
            lines.extend(emit_ld_elem(dt, "%vy", "%pt"))
            lines.append(f"    add.u64 %pt, %bw, {w_i * eb};")
            lines.extend(emit_ld_elem(dt, "%vw", "%pt"))
            lines.extend(
                [
                    "    mul.f32 %prod, %vx, %vy;",
                    "    mul.f32 %prod, %prod, %vw;",
                    f"    fma.rn.f32 %acc, %prod, {f32_hex(cg)}, %acc;",
                ]
            )
        lines.append(f"    add.u64 %pt, %bo, {k * eb};")
        lines.extend(emit_st_elem(dt, "%acc", "%pt"))
    lines.extend(["EXIT:", "    ret;", "}", ""])
    return kname, "\n".join(lines)


def generate_stp_bwd_dx_dw_ptx(
    *,
    target: str,
    instructions: tuple[tuple[int, int, int, int, float], ...],
    l1: int,
    l2: int,
    l3: int,
    n_weights: int,
    per_edge_weight: bool,
    dt: str,
) -> tuple[str, str]:
    """Zero-spill analytic backward computing ``dx[n,c,i]`` (and ``dw[n,c,w]`` when ``per_edge_weight``)."""
    eb = 2 if dt == "bfloat16" else 4
    sig = _stp_sig_hash(instructions, l1, l2, l3, n_weights, per_edge_weight, dt)
    kname = f"sleek_stp_bwd_dx_{sig}"
    by_i: dict[int, list[tuple[int, int, int, float]]] = {i: [] for i in range(l1)}
    by_w: dict[int, list[tuple[int, int, int, float]]] = {w_i: [] for w_i in range(n_weights)}
    for i, j, k, w_i, cg in instructions:
        by_i[i].append((j, k, w_i, cg))
        by_w[w_i].append((i, j, k, cg))

    lines: list[str] = [
        ".version 8.8",
        f".target {target}",
        ".address_size 64",
        "",
        f".visible .entry {kname}(",
        "    .param .u64 p_x,",
        "    .param .u64 p_y,",
        "    .param .u64 p_w,",
        "    .param .u64 p_dout,",
        "    .param .u64 p_dx,",
        "    .param .u64 p_dw,",
        "    .param .u32 p_n,",
        "    .param .u32 p_c",
        ") {",
        "    .reg .pred %p_ok;",
        "    .reg .b16 %h0;",
        "    .reg .u32 %r_tid, %r_bx, %r_by, %r_ntid, %n, %c, %nc;",
        "    .reg .u64 %rd_x, %rd_y, %rd_w, %rd_do, %rd_dx, %rd_dw, %bx, %by, %bw, %bdo, %bdx, %bdw, %pt;",
        "    .reg .f32 %acc, %vx, %vy, %vw, %vdo, %prod;",
        "",
        "    mov.u32 %r_tid, %tid.x;",
        "    mov.u32 %r_bx, %ctaid.y;",
        "    mov.u32 %r_by, %ctaid.x;",
        "    mov.u32 %r_ntid, %ntid.x;",
        "    mad.lo.u32 %r_tid, %r_bx, %r_ntid, %r_tid;",
        "    ld.param.u32 %n, [p_n];",
        "    ld.param.u32 %c, [p_c];",
        "    setp.ge.u32 %p_ok, %r_tid, %c;",
        "    @%p_ok bra EXIT;",
        "    setp.ge.u32 %p_ok, %r_by, %n;",
        "    @%p_ok bra EXIT;",
        "    ld.param.u64 %rd_x, [p_x];",
        "    ld.param.u64 %rd_y, [p_y];",
        "    ld.param.u64 %rd_w, [p_w];",
        "    ld.param.u64 %rd_do, [p_dout];",
        "    ld.param.u64 %rd_dx, [p_dx];",
        "    ld.param.u64 %rd_dw, [p_dw];",
        "    mad.lo.u32 %nc, %r_by, %c, %r_tid;",
        f"    mul.wide.u32 %bx, %nc, {l1 * eb}; add.u64 %bx, %rd_x, %bx;",
        f"    mul.wide.u32 %by, %r_by, {l2 * eb}; add.u64 %by, %rd_y, %by;",
        f"    mul.wide.u32 %bw, {'%nc' if per_edge_weight else '%r_tid'}, {n_weights * eb}; add.u64 %bw, %rd_w, %bw;",
        f"    mul.wide.u32 %bdo, %nc, {l3 * eb}; add.u64 %bdo, %rd_do, %bdo;",
        f"    mul.wide.u32 %bdx, %nc, {l1 * eb}; add.u64 %bdx, %rd_dx, %bdx;",
    ]
    for i in range(l1):
        lines.append("    mov.f32 %acc, 0f00000000;")
        for j, k, w_i, cg in by_i[i]:
            lines.append(f"    add.u64 %pt, %by, {j * eb};")
            lines.extend(emit_ld_elem(dt, "%vy", "%pt"))
            lines.append(f"    add.u64 %pt, %bw, {w_i * eb};")
            lines.extend(emit_ld_elem(dt, "%vw", "%pt"))
            lines.append(f"    add.u64 %pt, %bdo, {k * eb};")
            lines.extend(emit_ld_elem(dt, "%vdo", "%pt"))
            lines.extend(
                [
                    "    mul.f32 %prod, %vy, %vw;",
                    "    mul.f32 %prod, %prod, %vdo;",
                    f"    fma.rn.f32 %acc, %prod, {f32_hex(cg)}, %acc;",
                ]
            )
        lines.append(f"    add.u64 %pt, %bdx, {i * eb};")
        lines.extend(emit_st_elem(dt, "%acc", "%pt"))

    if per_edge_weight:
        lines.append(f"    mul.wide.u32 %bdw, %nc, {n_weights * eb}; add.u64 %bdw, %rd_dw, %bdw;")
        for w_i in range(n_weights):
            lines.append("    mov.f32 %acc, 0f00000000;")
            for i, j, k, cg in by_w[w_i]:
                lines.append(f"    add.u64 %pt, %bx, {i * eb};")
                lines.extend(emit_ld_elem(dt, "%vx", "%pt"))
                lines.append(f"    add.u64 %pt, %by, {j * eb};")
                lines.extend(emit_ld_elem(dt, "%vy", "%pt"))
                lines.append(f"    add.u64 %pt, %bdo, {k * eb};")
                lines.extend(emit_ld_elem(dt, "%vdo", "%pt"))
                lines.extend(
                    [
                        "    mul.f32 %prod, %vx, %vy;",
                        "    mul.f32 %prod, %prod, %vdo;",
                        f"    fma.rn.f32 %acc, %prod, {f32_hex(cg)}, %acc;",
                    ]
                )
            lines.append(f"    add.u64 %pt, %bdw, {w_i * eb};")
            lines.extend(emit_st_elem(dt, "%acc", "%pt"))

    lines.extend(["EXIT:", "    ret;", "}", ""])
    return kname, "\n".join(lines)


def generate_stp_bwd_dy_ptx(
    *,
    target: str,
    instructions: tuple[tuple[int, int, int, int, float], ...],
    l1: int,
    l2: int,
    l3: int,
    n_weights: int,
    per_edge_weight: bool,
    dt: str,
) -> tuple[str, str]:
    """Deterministic zero-atomic CTA reduction across channels ``C`` for ``dy[n, j]``."""
    eb = 2 if dt == "bfloat16" else 4
    sig = _stp_sig_hash(instructions, l1, l2, l3, n_weights, per_edge_weight, dt)
    kname = f"sleek_stp_bwd_dy_{sig}"
    by_j: dict[int, list[tuple[int, int, int, float]]] = {j: [] for j in range(l2)}
    for i, j, k, w_i, cg in instructions:
        by_j[j].append((i, k, w_i, cg))

    lines: list[str] = [
        ".version 8.8",
        f".target {target}",
        ".address_size 64",
        "",
        f".visible .entry {kname}(",
        "    .param .u64 p_x,",
        "    .param .u64 p_w,",
        "    .param .u64 p_dout,",
        "    .param .u64 p_dy,",
        "    .param .u32 p_n,",
        "    .param .u32 p_c",
        ") {",
        "    .shared .align 4 .f32 sm_red[4];",
        "    .reg .pred %p_ok, %p_l0;",
        "    .reg .b16 %h0;",
        "    .reg .u32 %r_tid, %lane, %warp, %r_n, %n, %c, %cc, %nc;",
        "    .reg .u64 %rd_x, %rd_w, %rd_do, %rd_dy, %bx, %bw, %bdo, %bdy, %pt, %sm_p;",
        "    .reg .f32 %acc, %vx, %vw, %vdo, %prod, %sh;",
        "",
        "    mov.u32 %r_tid, %tid.x;",
        "    and.b32 %lane, %r_tid, 31;",
        "    shr.u32 %warp, %r_tid, 5;",
        "    mov.u32 %r_n, %ctaid.x;",
        "    ld.param.u32 %n, [p_n];",
        "    setp.ge.u32 %p_ok, %r_n, %n;",
        "    @%p_ok bra EXIT;",
        "    ld.param.u32 %c, [p_c];",
        "    ld.param.u64 %rd_x, [p_x];",
        "    ld.param.u64 %rd_w, [p_w];",
        "    ld.param.u64 %rd_do, [p_dout];",
        "    ld.param.u64 %rd_dy, [p_dy];",
        f"    mul.wide.u32 %bdy, %r_n, {l2 * eb}; add.u64 %bdy, %rd_dy, %bdy;",
    ]
    for j in range(l2):
        lines.extend(
            [
                "    mov.f32 %acc, 0f00000000;",
                "    mov.u32 %cc, %r_tid;",
                f"LOOP_C_{j}:",
                "    setp.ge.u32 %p_ok, %cc, %c;",
                f"    @%p_ok bra DONE_C_{j};",
                "    mad.lo.u32 %nc, %r_n, %c, %cc;",
                f"    mul.wide.u32 %bx, %nc, {l1 * eb}; add.u64 %bx, %rd_x, %bx;",
                f"    mul.wide.u32 %bw, {'%nc' if per_edge_weight else '%cc'}, {n_weights * eb}; add.u64 %bw, %rd_w, %bw;",
                f"    mul.wide.u32 %bdo, %nc, {l3 * eb}; add.u64 %bdo, %rd_do, %bdo;",
            ]
        )
        for i, k, w_i, cg in by_j[j]:
            lines.append(f"    add.u64 %pt, %bx, {i * eb};")
            lines.extend(emit_ld_elem(dt, "%vx", "%pt"))
            lines.append(f"    add.u64 %pt, %bw, {w_i * eb};")
            lines.extend(emit_ld_elem(dt, "%vw", "%pt"))
            lines.append(f"    add.u64 %pt, %bdo, {k * eb};")
            lines.extend(emit_ld_elem(dt, "%vdo", "%pt"))
            lines.extend(
                [
                    "    mul.f32 %prod, %vx, %vw;",
                    "    mul.f32 %prod, %prod, %vdo;",
                    f"    fma.rn.f32 %acc, %prod, {f32_hex(cg)}, %acc;",
                ]
            )
        lines.extend(
            [
                "    add.u32 %cc, %cc, 128;",
                f"    bra LOOP_C_{j};",
                f"DONE_C_{j}:",
            ]
        )
        lines.extend(emit_warp_reduce_sum("%acc", "%sh"))
        lines.extend(
            [
                "    setp.eq.u32 %p_l0, %lane, 0;",
                f"    @!%p_l0 bra AFTER_S_{j};",
                "    mul.wide.u32 %sm_p, %warp, 4;",
                "    mov.u64 %pt, sm_red;",
                "    add.u64 %pt, %pt, %sm_p;",
                "    st.shared.f32 [%pt], %acc;",
                f"AFTER_S_{j}:",
                "    bar.sync 0;",
                "    setp.eq.u32 %p_l0, %r_tid, 0;",
                f"    @!%p_l0 bra NEXT_J_{j};",
                "    ld.shared.f32 %acc, [sm_red+0];",
                "    ld.shared.f32 %sh, [sm_red+4]; add.f32 %acc, %acc, %sh;",
                "    ld.shared.f32 %sh, [sm_red+8]; add.f32 %acc, %acc, %sh;",
                "    ld.shared.f32 %sh, [sm_red+12]; add.f32 %acc, %acc, %sh;",
                f"    add.u64 %pt, %bdy, {j * eb};",
            ]
        )
        lines.extend(emit_st_elem(dt, "%acc", "%pt"))
        lines.extend([f"NEXT_J_{j}:", "    bar.sync 0;"])

    lines.extend(["EXIT:", "    ret;", "}", ""])
    return kname, "\n".join(lines)


def generate_stp_bwd_shared_dw_ptx(
    *,
    target: str,
    instructions: tuple[tuple[int, int, int, int, float], ...],
    l1: int,
    l2: int,
    l3: int,
    n_weights: int,
    dt: str,
) -> tuple[str, str]:
    """Deterministic CTA reduction over edges ``N`` for shared ``dw[c, w]``."""
    eb = 2 if dt == "bfloat16" else 4
    sig = _stp_sig_hash(instructions, l1, l2, l3, n_weights, False, dt)
    kname = f"sleek_stp_bwd_dw_sh_{sig}"
    by_w: dict[int, list[tuple[int, int, int, float]]] = {w_i: [] for w_i in range(n_weights)}
    for i, j, k, w_i, cg in instructions:
        by_w[w_i].append((i, j, k, cg))

    lines: list[str] = [
        ".version 8.8",
        f".target {target}",
        ".address_size 64",
        "",
        f".visible .entry {kname}(",
        "    .param .u64 p_x,",
        "    .param .u64 p_y,",
        "    .param .u64 p_dout,",
        "    .param .u64 p_dw,",
        "    .param .u32 p_n,",
        "    .param .u32 p_c",
        ") {",
        "    .shared .align 4 .f32 sm_red[4];",
        "    .reg .pred %p_ok, %p_l0;",
        "    .reg .b16 %h0;",
        "    .reg .u32 %r_tid, %lane, %warp, %r_c, %n, %c, %nn, %nc;",
        "    .reg .u64 %rd_x, %rd_y, %rd_do, %rd_dw, %bx, %by, %bdo, %bdw, %pt, %sm_p;",
        "    .reg .f32 %acc, %vx, %vy, %vdo, %prod, %sh;",
        "",
        "    mov.u32 %r_tid, %tid.x;",
        "    and.b32 %lane, %r_tid, 31;",
        "    shr.u32 %warp, %r_tid, 5;",
        "    mov.u32 %r_c, %ctaid.x;",
        "    ld.param.u32 %c, [p_c];",
        "    setp.ge.u32 %p_ok, %r_c, %c;",
        "    @%p_ok bra EXIT;",
        "    ld.param.u32 %n, [p_n];",
        "    ld.param.u64 %rd_x, [p_x];",
        "    ld.param.u64 %rd_y, [p_y];",
        "    ld.param.u64 %rd_do, [p_dout];",
        "    ld.param.u64 %rd_dw, [p_dw];",
        f"    mul.wide.u32 %bdw, %r_c, {n_weights * eb}; add.u64 %bdw, %rd_dw, %bdw;",
    ]
    for w_i in range(n_weights):
        lines.extend(
            [
                "    mov.f32 %acc, 0f00000000;",
                "    mov.u32 %nn, %r_tid;",
                f"LOOP_N_{w_i}:",
                "    setp.ge.u32 %p_ok, %nn, %n;",
                f"    @%p_ok bra DONE_N_{w_i};",
                "    mad.lo.u32 %nc, %nn, %c, %r_c;",
                f"    mul.wide.u32 %bx, %nc, {l1 * eb}; add.u64 %bx, %rd_x, %bx;",
                f"    mul.wide.u32 %by, %nn, {l2 * eb}; add.u64 %by, %rd_y, %by;",
                f"    mul.wide.u32 %bdo, %nc, {l3 * eb}; add.u64 %bdo, %rd_do, %bdo;",
            ]
        )
        for i, j, k, cg in by_w[w_i]:
            lines.append(f"    add.u64 %pt, %bx, {i * eb};")
            lines.extend(emit_ld_elem(dt, "%vx", "%pt"))
            lines.append(f"    add.u64 %pt, %by, {j * eb};")
            lines.extend(emit_ld_elem(dt, "%vy", "%pt"))
            lines.append(f"    add.u64 %pt, %bdo, {k * eb};")
            lines.extend(emit_ld_elem(dt, "%vdo", "%pt"))
            lines.extend(
                [
                    "    mul.f32 %prod, %vx, %vy;",
                    "    mul.f32 %prod, %prod, %vdo;",
                    f"    fma.rn.f32 %acc, %prod, {f32_hex(cg)}, %acc;",
                ]
            )
        lines.extend(["    add.u32 %nn, %nn, 128;", f"    bra LOOP_N_{w_i};", f"DONE_N_{w_i}:"])
        lines.extend(emit_warp_reduce_sum("%acc", "%sh"))
        lines.extend(
            [
                "    setp.eq.u32 %p_l0, %lane, 0;",
                f"    @!%p_l0 bra AFTER_W_{w_i};",
                "    mul.wide.u32 %sm_p, %warp, 4;",
                "    mov.u64 %pt, sm_red;",
                "    add.u64 %pt, %pt, %sm_p;",
                "    st.shared.f32 [%pt], %acc;",
                f"AFTER_W_{w_i}:",
                "    bar.sync 0;",
                "    setp.eq.u32 %p_l0, %r_tid, 0;",
                f"    @!%p_l0 bra NEXT_W_{w_i};",
                "    ld.shared.f32 %acc, [sm_red+0];",
                "    ld.shared.f32 %sh, [sm_red+4]; add.f32 %acc, %acc, %sh;",
                "    ld.shared.f32 %sh, [sm_red+8]; add.f32 %acc, %acc, %sh;",
                "    ld.shared.f32 %sh, [sm_red+12]; add.f32 %acc, %acc, %sh;",
                f"    add.u64 %pt, %bdw, {w_i * eb};",
            ]
        )
        lines.extend(emit_st_elem(dt, "%acc", "%pt"))
        lines.extend([f"NEXT_W_{w_i}:", "    bar.sync 0;"])

    lines.extend(["EXIT:", "    ret;", "}", ""])
    return kname, "\n".join(lines)


@functools.lru_cache(maxsize=64)
def compile_stp_cubin(
    target: str,
    instructions: tuple[tuple[int, int, int, int, float], ...],
    l1: int,
    l2: int,
    l3: int,
    n_weights: int,
    per_edge_weight: bool,
    dt: str,
    kind: str,
    allow_spill: bool = False,
):
    if kind == "fwd":
        kn, ptx = generate_stp_fwd_ptx(
            target=target,
            instructions=instructions,
            l1=l1,
            l2=l2,
            l3=l3,
            n_weights=n_weights,
            per_edge_weight=per_edge_weight,
            dt=dt,
        )
    elif kind == "bwd_dx":
        kn, ptx = generate_stp_bwd_dx_dw_ptx(
            target=target,
            instructions=instructions,
            l1=l1,
            l2=l2,
            l3=l3,
            n_weights=n_weights,
            per_edge_weight=per_edge_weight,
            dt=dt,
        )
    elif kind == "bwd_dy":
        kn, ptx = generate_stp_bwd_dy_ptx(
            target=target,
            instructions=instructions,
            l1=l1,
            l2=l2,
            l3=l3,
            n_weights=n_weights,
            per_edge_weight=per_edge_weight,
            dt=dt,
        )
    elif kind == "bwd_dw_shared":
        kn, ptx = generate_stp_bwd_shared_dw_ptx(
            target=target,
            instructions=instructions,
            l1=l1,
            l2=l2,
            l3=l3,
            n_weights=n_weights,
            dt=dt,
        )
    else:
        raise ValueError(f"Unknown STP kernel kind: {kind!r}")
    cubin, stats = compile_ptx_to_cubin(ptx, target=target, allow_spill=allow_spill)
    return kn, cubin, stats, ptx


def get_stp_kernel(
    target: str | None,
    instructions: tuple[tuple[int, int, int, int, float], ...],
    l1: int,
    l2: int,
    l3: int,
    n_weights: int,
    per_edge_weight: bool,
    dt: str,
    kind: str,
) -> Any:
    tgt = str(resolve_target(target, fallback="sm_100f") or "sm_100f")
    kn, c, _, _ = compile_stp_cubin(tgt, instructions, l1, l2, l3, n_weights, per_edge_weight, dt, kind, False)
    return get_native_kernel("eq_stp", (tgt, kn), kn, c)
