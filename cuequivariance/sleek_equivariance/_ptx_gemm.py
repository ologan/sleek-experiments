# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Pure-PTX 8.8 batched Blackwell Tensor Core BF16 GEMM (``mma.sync.aligned.m16n8k16``).

Fuses ``(B, C, N, N)`` <-> ``(B, N, N, C)`` layout scatter/gather for Triangle Multiplicative Update
forward and backward with ``0 B`` local-memory stack spills across ``sm_120a``, ``sm_100f``, ``sm_103f``.
"""
from __future__ import annotations

import functools
from typing import Any

from sleek.ptx import compile_ptx_to_cubin, get_native_kernel, resolve_target


def generate_batched_tc_gemm_bf16_ptx(
    *,
    target: str,
    trans_a: bool,
    trans_b: bool,
    a_layout: str = "bcnn",
    b_layout: str = "bcnn",
    out_layout: str = "bnnc",
) -> tuple[str, str]:
    """4-warp (128-thread) ``32x32x16`` Blackwell Tensor Core BF16 batched GEMM for ``(B, C, N, N)``.

    Supports arbitrary ``N >= 1`` (boundary-predicated zero-padded tiles), all transpose combinations
    (``NT``, ``TN``, ``NN``, ``TT``), and fused ``bcnn`` (``[B, C, N, N]``) <-> ``bnnc`` (``[B, N, N, C]``)
    layouts so Triangle Multiplicative Update forward & backward never allocate output transpose buffers.
    """
    for lay in (a_layout, b_layout, out_layout):
        if lay not in ("bcnn", "bnnc"):
            raise ValueError(f"Unsupported layout {lay!r}")
    ta = "T" if trans_a else "N"
    tb = "T" if trans_b else "N"
    kname = f"sleek_btc_gemm_{ta}{tb}_{a_layout}_{b_layout}_{out_layout}"

    def _emit_addr_bcnn_or_bnnc(lay: str, row_r: str, col_r: str, base_r: str, dst_r: str) -> list[str]:
        if lay == "bcnn":
            return [
                f"    mad.lo.u32 %t_idx, {row_r}, %n, {col_r};",
                f"    mul.wide.u32 {dst_r}, %t_idx, 2;",
                f"    add.u64 {dst_r}, {base_r}, {dst_r};",
            ]
        return [
            f"    mad.lo.u32 %t_idx, {row_r}, %n, {col_r};",
            "    mad.lo.u32 %t_idx, %t_idx, %c, %c_idx;",
            f"    mul.wide.u32 {dst_r}, %t_idx, 2;",
            f"    add.u64 {dst_r}, {base_r}, {dst_r};",
        ]

    lines: list[str] = [
        ".version 8.8",
        f".target {target}",
        ".address_size 64",
        "",
        f".visible .entry {kname}(",
        "    .param .u64 p_a,",
        "    .param .u64 p_b,",
        "    .param .u64 p_out,",
        "    .param .u32 p_b_dim,",
        "    .param .u32 p_c_dim,",
        "    .param .u32 p_n_dim",
        ") {",
        "    // Padded 32x24 BF16 tiles (48 B row stride -> zero SMEM bank conflicts, 3 KB total)",
        "    .shared .align 16 .b16 sm_a[768];",
        "    .shared .align 16 .b16 sm_b[768];",
        "    .reg .pred %p_ok, %p_in;",
        "    .reg .b16 %h0;",
        "    .reg .b32 %a<4>, %b<4>;",
        "    .reg .u32 %r_tid, %lane, %warp, %wm, %wn, %gid, %tg, %m0, %n0, %bc, %b_idx, %c_idx, %b_dim, %c, %n;",
        "    .reg .u32 %k0, %lr, %lc, %gr, %gc, %t_idx, %sm_off, %r0, %r1, %c0, %c1;",
        "    .reg .u64 %rd_a, %rd_b, %rd_o, %ba, %bb, %bo, %pt, %sm_base;",
        "    .reg .f32 %d<8>;",
        "",
        "    mov.u32 %r_tid, %tid.x;",
        "    and.b32 %lane, %r_tid, 31;",
        "    shr.u32 %warp, %r_tid, 5;",
        "    shr.u32 %wm, %warp, 1;",
        "    and.b32 %wn, %warp, 1;",
        "    shr.u32 %gid, %lane, 2;",
        "    and.b32 %tg, %lane, 3;",
        "    mov.u32 %n0, %ctaid.x; shl.b32 %n0, %n0, 5;",
        "    mov.u32 %m0, %ctaid.y; shl.b32 %m0, %m0, 5;",
        "    mov.u32 %bc, %ctaid.z;",
        "    ld.param.u32 %b_dim, [p_b_dim];",
        "    ld.param.u32 %c, [p_c_dim];",
        "    ld.param.u32 %n, [p_n_dim];",
        "    div.u32 %b_idx, %bc, %c;",
        "    rem.u32 %c_idx, %bc, %c;",
        "    ld.param.u64 %rd_a, [p_a];",
        "    ld.param.u64 %rd_b, [p_b];",
        "    ld.param.u64 %rd_o, [p_out];",
    ]
    lines.append("    mul.lo.u32 %t_idx, %n, %n;")
    for lay, rd_in, b_out in ((a_layout, "%rd_a", "%ba"), (b_layout, "%rd_b", "%bb"), (out_layout, "%rd_o", "%bo")):
        if lay == "bcnn":
            lines.extend(
                [
                    f"    mul.wide.u32 {b_out}, %bc, %t_idx;",
                    f"    shl.b64 {b_out}, {b_out}, 1;",
                    f"    add.u64 {b_out}, {rd_in}, {b_out};",
                ]
            )
        else:
            lines.extend(
                [
                    "    mul.lo.u32 %sm_off, %b_idx, %c;",
                    f"    mul.wide.u32 {b_out}, %sm_off, %t_idx;",
                    f"    shl.b64 {b_out}, {b_out}, 1;",
                    f"    add.u64 {b_out}, {rd_in}, {b_out};",
                ]
            )

    for i in range(8):
        lines.append(f"    mov.f32 %d{i}, 0f00000000;")

    lines.extend(
        [
            "    mov.u32 %k0, 0;",
            "LOOP_K:",
            "    setp.ge.u32 %p_ok, %k0, %n;",
            "    @%p_ok bra DONE_K;",
            "    // 128 threads load 32x16 = 512 BF16 elems -> 4 iterations per thread",
        ]
    )
    for it in range(4):
        lines.extend(
            [
                f"    add.u32 %t_idx, %r_tid, {it * 128};",
                "    shr.u32 %lr, %t_idx, 4;",
                "    and.b32 %lc, %t_idx, 15;",
                "    mad.lo.u32 %sm_off, %lr, 24, %lc;",
                "    mul.wide.u32 %sm_base, %sm_off, 2;",
                "    add.u32 %gr, %m0, %lr;",
                "    add.u32 %gc, %k0, %lc;",
                "    setp.lt.u32 %p_in, %gr, %n;",
                "    setp.lt.and.u32 %p_in, %gc, %n, %p_in;",
                "    mov.u16 %h0, 0;",
                f"    @!%p_in bra SKIP_A_{it};",
            ]
        )
        lines.extend(_emit_addr_bcnn_or_bnnc(a_layout, "%gc" if trans_a else "%gr", "%gr" if trans_a else "%gc", "%ba", "%pt"))
        lines.extend(
            [
                "    ld.global.u16 %h0, [%pt];",
                f"SKIP_A_{it}:",
                "    mov.u64 %pt, sm_a;",
                "    add.u64 %pt, %pt, %sm_base;",
                "    st.shared.u16 [%pt], %h0;",
                "    add.u32 %gr, %n0, %lr;",
                "    add.u32 %gc, %k0, %lc;",
                "    setp.lt.u32 %p_in, %gr, %n;",
                "    setp.lt.and.u32 %p_in, %gc, %n, %p_in;",
                "    mov.u16 %h0, 0;",
                f"    @!%p_in bra SKIP_B_{it};",
            ]
        )
        lines.extend(_emit_addr_bcnn_or_bnnc(b_layout, "%gr" if trans_b else "%gc", "%gc" if trans_b else "%gr", "%bb", "%pt"))
        lines.extend(
            [
                "    ld.global.u16 %h0, [%pt];",
                f"SKIP_B_{it}:",
                "    mov.u64 %pt, sm_b;",
                "    add.u64 %pt, %pt, %sm_base;",
                "    st.shared.u16 [%pt], %h0;",
            ]
        )

    lines.extend(
        [
            "    bar.sync 0;",
            "    shl.b32 %r0, %wm, 4;",
            "    add.u32 %r0, %r0, %gid;",
            "    add.u32 %r1, %r0, 8;",
            "    shl.b32 %c0, %tg, 1;",
            "    add.u32 %c1, %c0, 8;",
            "    mov.u64 %sm_base, sm_a;",
            "    mad.lo.u32 %sm_off, %r0, 24, %c0; mul.wide.u32 %pt, %sm_off, 2; add.u64 %pt, %sm_base, %pt; ld.shared.b32 %a0, [%pt];",
            "    mad.lo.u32 %sm_off, %r1, 24, %c0; mul.wide.u32 %pt, %sm_off, 2; add.u64 %pt, %sm_base, %pt; ld.shared.b32 %a1, [%pt];",
            "    mad.lo.u32 %sm_off, %r0, 24, %c1; mul.wide.u32 %pt, %sm_off, 2; add.u64 %pt, %sm_base, %pt; ld.shared.b32 %a2, [%pt];",
            "    mad.lo.u32 %sm_off, %r1, 24, %c1; mul.wide.u32 %pt, %sm_off, 2; add.u64 %pt, %sm_base, %pt; ld.shared.b32 %a3, [%pt];",
            "    shl.b32 %r0, %wn, 4;",
            "    add.u32 %r0, %r0, %gid;",
            "    add.u32 %r1, %r0, 8;",
            "    mov.u64 %sm_base, sm_b;",
            "    mad.lo.u32 %sm_off, %r0, 24, %c0; mul.wide.u32 %pt, %sm_off, 2; add.u64 %pt, %sm_base, %pt; ld.shared.b32 %b0, [%pt];",
            "    mad.lo.u32 %sm_off, %r0, 24, %c1; mul.wide.u32 %pt, %sm_off, 2; add.u64 %pt, %sm_base, %pt; ld.shared.b32 %b1, [%pt];",
            "    mad.lo.u32 %sm_off, %r1, 24, %c0; mul.wide.u32 %pt, %sm_off, 2; add.u64 %pt, %sm_base, %pt; ld.shared.b32 %b2, [%pt];",
            "    mad.lo.u32 %sm_off, %r1, 24, %c1; mul.wide.u32 %pt, %sm_off, 2; add.u64 %pt, %sm_base, %pt; ld.shared.b32 %b3, [%pt];",
            "    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%d0, %d1, %d2, %d3}, {%a0, %a1, %a2, %a3}, {%b0, %b1}, {%d0, %d1, %d2, %d3};",
            "    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%d4, %d5, %d6, %d7}, {%a0, %a1, %a2, %a3}, {%b2, %b3}, {%d4, %d5, %d6, %d7};",
            "    bar.sync 0;",
            "    add.u32 %k0, %k0, 16;",
            "    bra LOOP_K;",
            "DONE_K:",
            "    shl.b32 %r0, %wm, 4; add.u32 %r0, %r0, %m0; add.u32 %r0, %r0, %gid;",
            "    add.u32 %r1, %r0, 8;",
            "    shl.b32 %c0, %wn, 4; add.u32 %c0, %c0, %n0; shl.b32 %t_idx, %tg, 1; add.u32 %c0, %c0, %t_idx;",
        ]
    )
    out_coords = [
        ("%d0", "%r0", 0),
        ("%d1", "%r0", 1),
        ("%d2", "%r1", 0),
        ("%d3", "%r1", 1),
        ("%d4", "%r0", 8),
        ("%d5", "%r0", 9),
        ("%d6", "%r1", 8),
        ("%d7", "%r1", 9),
    ]
    for idx_o, (dreg, rreg, coff) in enumerate(out_coords):
        lines.extend(
            [
                f"    add.u32 %gc, %c0, {coff};",
                f"    setp.lt.u32 %p_in, {rreg}, %n;",
                "    setp.lt.and.u32 %p_in, %gc, %n, %p_in;",
                f"    @!%p_in bra SKIP_O_{idx_o};",
            ]
        )
        lines.extend(_emit_addr_bcnn_or_bnnc(out_layout, rreg, "%gc", "%bo", "%pt"))
        lines.extend(
            [
                f"    cvt.rn.bf16.f32 %h0, {dreg};",
                "    st.global.u16 [%pt], %h0;",
                f"SKIP_O_{idx_o}:",
            ]
        )
    lines.extend(["    ret;", "}", ""])
    return kname, "\n".join(lines)


@functools.lru_cache(maxsize=64)
def compile_batched_tc_gemm_cubin(
    target: str,
    trans_a: bool,
    trans_b: bool,
    a_layout: str = "bcnn",
    b_layout: str = "bcnn",
    out_layout: str = "bnnc",
    allow_spill: bool = False,
):
    kn, ptx = generate_batched_tc_gemm_bf16_ptx(
        target=target,
        trans_a=trans_a,
        trans_b=trans_b,
        a_layout=a_layout,
        b_layout=b_layout,
        out_layout=out_layout,
    )
    cubin, stats = compile_ptx_to_cubin(ptx, target=target, allow_spill=allow_spill)
    return kn, cubin, stats, ptx


def get_batched_tc_gemm_kernel(
    target: str | None,
    trans_a: bool,
    trans_b: bool,
    a_layout: str = "bcnn",
    b_layout: str = "bcnn",
    out_layout: str = "bnnc",
) -> Any:
    tgt = str(resolve_target(target, fallback="sm_100f") or "sm_100f")
    kn, c, _, _ = compile_batched_tc_gemm_cubin(tgt, trans_a, trans_b, a_layout, b_layout, out_layout, False)
    return get_native_kernel("eq_btc_gemm", (tgt, kn), kn, c)
