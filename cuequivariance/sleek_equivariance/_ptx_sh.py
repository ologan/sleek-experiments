# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Pure-PTX 8.8 real orthonormal spherical harmonics kernels (``l_max in 0..4``, fwd + analytic bwd).

Single-pass register-only kernels enforcing ``0 B`` local-memory stack spills across ``sm_120a``,
``sm_100f``, and ``sm_103f``.
"""
from __future__ import annotations

import functools
import math
from typing import Any

from sleek.ptx import (
    compile_ptx_to_cubin,
    emit_ld_elem,
    emit_st_elem,
    f32_hex,
    get_native_kernel,
    resolve_target,
)


def _sh_constants(normalization: str) -> dict[str, float]:
    if normalization not in ("component", "integral"):
        raise ValueError(f"normalization must be 'component' or 'integral', got {normalization!r}")
    s = 1.0 if normalization == "component" else (1.0 / math.sqrt(4.0 * math.pi))
    return {
        "c00": s * 1.0,
        "c1": s * math.sqrt(3.0),
        "c2_xy": s * math.sqrt(15.0),
        "c2_0": s * (0.5 * math.sqrt(5.0)),
        "c2_2": s * (0.5 * math.sqrt(15.0)),
        "c3_3": s * math.sqrt(35.0 / 8.0),
        "c3_2": s * math.sqrt(105.0),
        "c3_1": s * math.sqrt(21.0 / 8.0),
        "c3_0": s * (0.5 * math.sqrt(7.0)),
        "c3_p2": s * (0.5 * math.sqrt(105.0)),
        "c4_m4": s * (1.5 * math.sqrt(35.0)),
        "c4_3": s * (0.75 * math.sqrt(70.0)),
        "c4_m2": s * (1.5 * math.sqrt(5.0)),
        "c4_1": s * (0.75 * math.sqrt(10.0)),
        "c4_0": s * (3.0 / 8.0),
        "c4_p2": s * (0.75 * math.sqrt(5.0)),
        "c4_p4": s * (0.375 * math.sqrt(35.0)),
    }


def generate_spherical_harmonics_fwd_ptx(
    *,
    target: str,
    l_max: int,
    normalize: bool,
    normalization: str,
    dt: str,
) -> tuple[str, str]:
    """Single-pass register-only PTX kernel for real spherical harmonics ``Y_l^m`` (``l_max in 0..4``)."""
    if l_max not in (0, 1, 2, 3, 4):
        raise ValueError(f"spherical_harmonics supports l_max in 0..4, got {l_max}")
    if dt not in ("float32", "bfloat16"):
        raise ValueError(f"spherical_harmonics supports float32/bfloat16, got {dt!r}")
    n_out = (l_max + 1) * (l_max + 1)
    eb = 2 if dt == "bfloat16" else 4
    c = _sh_constants(normalization)
    kname = f"sleek_sh_fwd_l{l_max}_{'n1' if normalize else 'n0'}_{normalization[:4]}_{dt}"
    lines: list[str] = [
        ".version 8.8",
        f".target {target}",
        ".address_size 64",
        "",
        f".visible .entry {kname}(",
        "    .param .u64 p_vecs,",
        "    .param .u64 p_out,",
        "    .param .u32 p_n",
        ") {",
        "    .reg .pred %p_ok, %p_nz;",
        "    .reg .b16 %h0;",
        "    .reg .u32 %r_tid, %r_cta, %r_ntid, %idx, %n;",
        "    .reg .u64 %rd_v, %rd_o, %p_v, %p_o;",
        "    .reg .f32 %x, %y, %z, %r2, %invr, %x2, %y2, %z2, %xy, %yz, %xz, %x2my2, %t0, %t1, %v;",
        "",
        "    mov.u32 %r_tid, %tid.x;",
        "    mov.u32 %r_cta, %ctaid.x;",
        "    mov.u32 %r_ntid, %ntid.x;",
        "    mad.lo.u32 %idx, %r_cta, %r_ntid, %r_tid;",
        "    ld.param.u32 %n, [p_n];",
        "    setp.ge.u32 %p_ok, %idx, %n;",
        "    @%p_ok bra EXIT;",
        "    ld.param.u64 %rd_v, [p_vecs];",
        "    ld.param.u64 %rd_o, [p_out];",
        f"    mul.wide.u32 %p_v, %idx, {3 * eb};",
        "    add.u64 %p_v, %rd_v, %p_v;",
        f"    mul.wide.u32 %p_o, %idx, {n_out * eb};",
        "    add.u64 %p_o, %rd_o, %p_o;",
    ]
    lines.extend(emit_ld_elem(dt, "%x", "%p_v"))
    lines.append(f"    add.u64 %p_v, %p_v, {eb};")
    lines.extend(emit_ld_elem(dt, "%y", "%p_v"))
    lines.append(f"    add.u64 %p_v, %p_v, {eb};")
    lines.extend(emit_ld_elem(dt, "%z", "%p_v"))

    if normalize:
        lines.extend(
            [
                "    mul.f32 %r2, %x, %x;",
                "    fma.rn.f32 %r2, %y, %y, %r2;",
                "    fma.rn.f32 %r2, %z, %z, %r2;",
                f"    setp.gt.f32 %p_nz, %r2, {f32_hex(1e-24)};",
                "    mov.f32 %invr, 0f00000000;",
                "    @%p_nz sqrt.rn.f32 %t0, %r2;",
                "    @%p_nz rcp.rn.f32 %invr, %t0;",
                "    mul.f32 %x, %x, %invr;",
                "    mul.f32 %y, %y, %invr;",
                "    mul.f32 %z, %z, %invr;",
            ]
        )

    def _store_k(k_idx: int, reg: str) -> None:
        if k_idx > 0:
            lines.append(f"    add.u64 %p_o, %p_o, {eb};")
        lines.extend(emit_st_elem(dt, reg, "%p_o"))

    # l = 0: Y_0^0
    lines.append(f"    mov.f32 %v, {f32_hex(c['c00'])};")
    _store_k(0, "%v")

    if l_max >= 1:
        # l = 1: (y, z, x) * sqrt(3)
        lines.append(f"    mul.f32 %v, %y, {f32_hex(c['c1'])};")
        _store_k(1, "%v")
        lines.append(f"    mul.f32 %v, %z, {f32_hex(c['c1'])};")
        _store_k(2, "%v")
        lines.append(f"    mul.f32 %v, %x, {f32_hex(c['c1'])};")
        _store_k(3, "%v")

    if l_max >= 2:
        lines.extend(
            [
                "    mul.f32 %x2, %x, %x;",
                "    mul.f32 %y2, %y, %y;",
                "    mul.f32 %z2, %z, %z;",
                "    mul.f32 %xy, %x, %y;",
                "    mul.f32 %yz, %y, %z;",
                "    mul.f32 %xz, %x, %z;",
                "    sub.f32 %x2my2, %x2, %y2;",
            ]
        )
        # m = -2: sqrt(15) * xy
        lines.append(f"    mul.f32 %v, %xy, {f32_hex(c['c2_xy'])};")
        _store_k(4, "%v")
        # m = -1: sqrt(15) * yz
        lines.append(f"    mul.f32 %v, %yz, {f32_hex(c['c2_xy'])};")
        _store_k(5, "%v")
        # m = 0: sqrt(5)/2 * (3*z^2 - 1) -> zero when r2 == 0 if normalize!
        lines.append(f"    fma.rn.f32 %t0, %z2, {f32_hex(3.0)}, {f32_hex(-1.0)};")
        if normalize:
            lines.append("    selp.f32 %t0, %t0, 0f00000000, %p_nz;")
        lines.append(f"    mul.f32 %v, %t0, {f32_hex(c['c2_0'])};")
        _store_k(6, "%v")
        # m = +1: sqrt(15) * xz
        lines.append(f"    mul.f32 %v, %xz, {f32_hex(c['c2_xy'])};")
        _store_k(7, "%v")
        # m = +2: sqrt(15)/2 * (x^2 - y^2)
        lines.append(f"    mul.f32 %v, %x2my2, {f32_hex(c['c2_2'])};")
        _store_k(8, "%v")

    if l_max >= 3:
        # m = -3: c3_3 * y * (3x^2 - y^2)
        lines.extend(
            [
                f"    fma.rn.f32 %t0, %x2, {f32_hex(3.0)}, 0f00000000;",
                "    sub.f32 %t0, %t0, %y2;",
                "    mul.f32 %t0, %y, %t0;",
                f"    mul.f32 %v, %t0, {f32_hex(c['c3_3'])};",
            ]
        )
        _store_k(9, "%v")
        # m = -2: c3_2 * x * y * z
        lines.extend(["    mul.f32 %t0, %xy, %z;", f"    mul.f32 %v, %t0, {f32_hex(c['c3_2'])};"])
        _store_k(10, "%v")
        # m = -1: c3_1 * y * (5z^2 - 1)
        lines.extend(
            [
                f"    fma.rn.f32 %t1, %z2, {f32_hex(5.0)}, {f32_hex(-1.0)};",
                "    mul.f32 %t0, %y, %t1;",
                f"    mul.f32 %v, %t0, {f32_hex(c['c3_1'])};",
            ]
        )
        _store_k(11, "%v")
        # m = 0: c3_0 * z * (5z^2 - 3)
        lines.extend(
            [
                f"    fma.rn.f32 %t0, %z2, {f32_hex(5.0)}, {f32_hex(-3.0)};",
                "    mul.f32 %t0, %z, %t0;",
                f"    mul.f32 %v, %t0, {f32_hex(c['c3_0'])};",
            ]
        )
        _store_k(12, "%v")
        # m = +1: c3_1 * x * (5z^2 - 1)
        lines.extend(["    mul.f32 %t0, %x, %t1;", f"    mul.f32 %v, %t0, {f32_hex(c['c3_1'])};"])
        _store_k(13, "%v")
        # m = +2: c3_p2 * z * (x^2 - y^2)
        lines.extend(["    mul.f32 %t0, %z, %x2my2;", f"    mul.f32 %v, %t0, {f32_hex(c['c3_p2'])};"])
        _store_k(14, "%v")
        # m = +3: c3_3 * x * (x^2 - 3y^2)
        lines.extend(
            [
                f"    mul.f32 %t0, %y2, {f32_hex(3.0)};",
                "    sub.f32 %t0, %x2, %t0;",
                "    mul.f32 %t0, %x, %t0;",
                f"    mul.f32 %v, %t0, {f32_hex(c['c3_3'])};",
            ]
        )
        _store_k(15, "%v")

    if l_max >= 4:
        # m = -4: c4_m4 * xy * (x^2 - y^2)
        lines.extend(["    mul.f32 %t0, %xy, %x2my2;", f"    mul.f32 %v, %t0, {f32_hex(c['c4_m4'])};"])
        _store_k(16, "%v")
        # m = -3: c4_3 * yz * (3x^2 - y^2)
        lines.extend(
            [
                f"    mul.f32 %t0, %x2, {f32_hex(3.0)};",
                "    sub.f32 %t0, %t0, %y2;",
                "    mul.f32 %t0, %yz, %t0;",
                f"    mul.f32 %v, %t0, {f32_hex(c['c4_3'])};",
            ]
        )
        _store_k(17, "%v")
        # m = -2: c4_m2 * xy * (7z^2 - 1)
        lines.extend(
            [
                f"    fma.rn.f32 %t1, %z2, {f32_hex(7.0)}, {f32_hex(-1.0)};",
                "    mul.f32 %t0, %xy, %t1;",
                f"    mul.f32 %v, %t0, {f32_hex(c['c4_m2'])};",
            ]
        )
        _store_k(18, "%v")
        # m = -1: c4_1 * yz * (7z^2 - 3)
        lines.extend(
            [
                f"    fma.rn.f32 %t0, %z2, {f32_hex(7.0)}, {f32_hex(-3.0)};",
                "    mul.f32 %v, %yz, %t0;",
                f"    mul.f32 %v, %v, {f32_hex(c['c4_1'])};",
            ]
        )
        _store_k(19, "%v")
        # m = 0: c4_0 * (35z^4 - 30z^2 + 3) -> zero if r2 == 0 and normalize
        lines.extend(
            [
                f"    fma.rn.f32 %v, %z2, {f32_hex(35.0)}, {f32_hex(-30.0)};",
                f"    fma.rn.f32 %v, %v, %z2, {f32_hex(3.0)};",
            ]
        )
        if normalize:
            lines.append("    selp.f32 %v, %v, 0f00000000, %p_nz;")
        lines.append(f"    mul.f32 %v, %v, {f32_hex(c['c4_0'])};")
        _store_k(20, "%v")
        # m = +1: c4_1 * xz * (7z^2 - 3)
        lines.extend(["    mul.f32 %v, %xz, %t0;", f"    mul.f32 %v, %v, {f32_hex(c['c4_1'])};"])
        _store_k(21, "%v")
        # m = +2: c4_p2 * (x^2 - y^2) * (7z^2 - 1)
        lines.extend(["    mul.f32 %v, %x2my2, %t1;", f"    mul.f32 %v, %v, {f32_hex(c['c4_p2'])};"])
        _store_k(22, "%v")
        # m = +3: c4_3 * xz * (x^2 - 3y^2)
        lines.extend(
            [
                f"    mul.f32 %t0, %y2, {f32_hex(3.0)};",
                "    sub.f32 %t0, %x2, %t0;",
                "    mul.f32 %v, %xz, %t0;",
                f"    mul.f32 %v, %v, {f32_hex(c['c4_3'])};",
            ]
        )
        _store_k(23, "%v")
        # m = +4: c4_p4 * (x^4 - 6x^2y^2 + y^4) = c4_p4 * ((x^2 - y^2)^2 - 4 x^2 y^2)
        lines.extend(
            [
                "    mul.f32 %t0, %x2my2, %x2my2;",
                "    mul.f32 %t1, %xy, %xy;",
                f"    fma.rn.f32 %v, %t1, {f32_hex(-4.0)}, %t0;",
                f"    mul.f32 %v, %v, {f32_hex(c['c4_p4'])};",
            ]
        )
        _store_k(24, "%v")

    lines.extend(["EXIT:", "    ret;", "}", ""])
    return kname, "\n".join(lines)


def generate_spherical_harmonics_bwd_ptx(
    *,
    target: str,
    l_max: int,
    normalize: bool,
    normalization: str,
    dt: str,
) -> tuple[str, str]:
    """Single-pass register-only analytic backward for real spherical harmonics ``d_vecs``."""
    if l_max not in (0, 1, 2, 3, 4):
        raise ValueError(f"spherical_harmonics supports l_max in 0..4, got {l_max}")
    if dt not in ("float32", "bfloat16"):
        raise ValueError(f"spherical_harmonics supports float32/bfloat16, got {dt!r}")
    n_out = (l_max + 1) * (l_max + 1)
    eb = 2 if dt == "bfloat16" else 4
    c = _sh_constants(normalization)
    kname = f"sleek_sh_bwd_l{l_max}_{'n1' if normalize else 'n0'}_{normalization[:4]}_{dt}"
    lines: list[str] = [
        ".version 8.8",
        f".target {target}",
        ".address_size 64",
        "",
        f".visible .entry {kname}(",
        "    .param .u64 p_vecs,",
        "    .param .u64 p_dout,",
        "    .param .u64 p_dvecs,",
        "    .param .u32 p_n",
        ") {",
        "    .reg .pred %p_ok, %p_nz;",
        "    .reg .b16 %h0;",
        "    .reg .u32 %r_tid, %r_cta, %r_ntid, %idx, %n;",
        "    .reg .u64 %rd_v, %rd_do, %rd_dv, %p_v, %p_do, %p_dv;",
        "    .reg .f32 %x, %y, %z, %r2, %invr, %gx, %gy, %gz, %g, %t0, %t1, %t2;",
        "    .reg .f32 %x2, %y2, %z2, %xy, %yz, %xz, %x2my2, %dot;",
        "",
        "    mov.u32 %r_tid, %tid.x;",
        "    mov.u32 %r_cta, %ctaid.x;",
        "    mov.u32 %r_ntid, %ntid.x;",
        "    mad.lo.u32 %idx, %r_cta, %r_ntid, %r_tid;",
        "    ld.param.u32 %n, [p_n];",
        "    setp.ge.u32 %p_ok, %idx, %n;",
        "    @%p_ok bra EXIT;",
        "    ld.param.u64 %rd_v, [p_vecs];",
        "    ld.param.u64 %rd_do, [p_dout];",
        "    ld.param.u64 %rd_dv, [p_dvecs];",
        f"    mul.wide.u32 %p_v, %idx, {3 * eb};",
        "    add.u64 %p_v, %rd_v, %p_v;",
        f"    mul.wide.u32 %p_do, %idx, {n_out * eb};",
        "    add.u64 %p_do, %rd_do, %p_do;",
        f"    mul.wide.u32 %p_dv, %idx, {3 * eb};",
        "    add.u64 %p_dv, %rd_dv, %p_dv;",
        "    mov.f32 %gx, 0f00000000;",
        "    mov.f32 %gy, 0f00000000;",
        "    mov.f32 %gz, 0f00000000;",
    ]
    lines.extend(emit_ld_elem(dt, "%x", "%p_v"))
    lines.append(f"    add.u64 %p_v, %p_v, {eb};")
    lines.extend(emit_ld_elem(dt, "%y", "%p_v"))
    lines.append(f"    add.u64 %p_v, %p_v, {eb};")
    lines.extend(emit_ld_elem(dt, "%z", "%p_v"))

    if normalize:
        lines.extend(
            [
                "    mul.f32 %r2, %x, %x;",
                "    fma.rn.f32 %r2, %y, %y, %r2;",
                "    fma.rn.f32 %r2, %z, %z, %r2;",
                f"    setp.gt.f32 %p_nz, %r2, {f32_hex(1e-24)};",
                "    @!%p_nz bra STORE_ZERO;",
                "    sqrt.rn.f32 %t0, %r2;",
                "    rcp.rn.f32 %invr, %t0;",
                "    mul.f32 %x, %x, %invr;",
                "    mul.f32 %y, %y, %invr;",
                "    mul.f32 %z, %z, %invr;",
            ]
        )

    def _load_g(k_idx: int) -> None:
        lines.append(f"    add.u64 %p_v, %p_do, {k_idx * eb};")
        lines.extend(emit_ld_elem(dt, "%g", "%p_v"))

    if l_max >= 1:
        _load_g(1)
        lines.append(f"    fma.rn.f32 %gy, %g, {f32_hex(c['c1'])}, %gy;")
        _load_g(2)
        lines.append(f"    fma.rn.f32 %gz, %g, {f32_hex(c['c1'])}, %gz;")
        _load_g(3)
        lines.append(f"    fma.rn.f32 %gx, %g, {f32_hex(c['c1'])}, %gx;")

    if l_max >= 2:
        lines.extend(
            [
                "    mul.f32 %x2, %x, %x;",
                "    mul.f32 %y2, %y, %y;",
                "    mul.f32 %z2, %z, %z;",
                "    mul.f32 %xy, %x, %y;",
                "    mul.f32 %yz, %y, %z;",
                "    mul.f32 %xz, %x, %z;",
                "    sub.f32 %x2my2, %x2, %y2;",
            ]
        )
        _load_g(4)
        lines.extend(
            [
                f"    mul.f32 %t0, %g, {f32_hex(c['c2_xy'])};",
                "    fma.rn.f32 %gx, %t0, %y, %gx;",
                "    fma.rn.f32 %gy, %t0, %x, %gy;",
            ]
        )
        _load_g(5)
        lines.extend(
            [
                f"    mul.f32 %t0, %g, {f32_hex(c['c2_xy'])};",
                "    fma.rn.f32 %gy, %t0, %z, %gy;",
                "    fma.rn.f32 %gz, %t0, %y, %gz;",
            ]
        )
        _load_g(6)
        lines.extend(
            [
                f"    mul.f32 %t0, %g, {f32_hex(6.0 * c['c2_0'])};",
                "    fma.rn.f32 %gz, %t0, %z, %gz;",
            ]
        )
        _load_g(7)
        lines.extend(
            [
                f"    mul.f32 %t0, %g, {f32_hex(c['c2_xy'])};",
                "    fma.rn.f32 %gx, %t0, %z, %gx;",
                "    fma.rn.f32 %gz, %t0, %x, %gz;",
            ]
        )
        _load_g(8)
        lines.extend(
            [
                f"    mul.f32 %t0, %g, {f32_hex(2.0 * c['c2_2'])};",
                "    fma.rn.f32 %gx, %t0, %x, %gx;",
                "    neg.f32 %t1, %t0;",
                "    fma.rn.f32 %gy, %t1, %y, %gy;",
            ]
        )

    if l_max >= 3:
        _load_g(9)
        lines.extend(
            [
                f"    mul.f32 %t0, %g, {f32_hex(c['c3_3'])};",
                f"    mul.f32 %t1, %xy, {f32_hex(6.0)};",
                "    fma.rn.f32 %gx, %t0, %t1, %gx;",
                f"    mul.f32 %t1, %x2my2, {f32_hex(3.0)};",
                "    fma.rn.f32 %gy, %t0, %t1, %gy;",
            ]
        )
        _load_g(10)
        lines.extend(
            [
                f"    mul.f32 %t0, %g, {f32_hex(c['c3_2'])};",
                "    fma.rn.f32 %gx, %t0, %yz, %gx;",
                "    fma.rn.f32 %gy, %t0, %xz, %gy;",
                "    fma.rn.f32 %gz, %t0, %xy, %gz;",
            ]
        )
        _load_g(11)
        lines.extend(
            [
                f"    mul.f32 %t0, %g, {f32_hex(c['c3_1'])};",
                f"    fma.rn.f32 %t1, %z2, {f32_hex(5.0)}, {f32_hex(-1.0)};",
                "    fma.rn.f32 %gy, %t0, %t1, %gy;",
                f"    mul.f32 %t2, %yz, {f32_hex(10.0)};",
                "    fma.rn.f32 %gz, %t0, %t2, %gz;",
            ]
        )
        _load_g(12)
        lines.extend(
            [
                f"    mul.f32 %t0, %g, {f32_hex(c['c3_0'])};",
                f"    fma.rn.f32 %t2, %z2, {f32_hex(15.0)}, {f32_hex(-3.0)};",
                "    fma.rn.f32 %gz, %t0, %t2, %gz;",
            ]
        )
        _load_g(13)
        lines.extend(
            [
                f"    mul.f32 %t0, %g, {f32_hex(c['c3_1'])};",
                "    fma.rn.f32 %gx, %t0, %t1, %gx;",
                f"    mul.f32 %t2, %xz, {f32_hex(10.0)};",
                "    fma.rn.f32 %gz, %t0, %t2, %gz;",
            ]
        )
        _load_g(14)
        lines.extend(
            [
                f"    mul.f32 %t0, %g, {f32_hex(c['c3_p2'])};",
                f"    mul.f32 %t1, %xz, {f32_hex(2.0)};",
                "    fma.rn.f32 %gx, %t0, %t1, %gx;",
                f"    mul.f32 %t1, %yz, {f32_hex(-2.0)};",
                "    fma.rn.f32 %gy, %t0, %t1, %gy;",
                "    fma.rn.f32 %gz, %t0, %x2my2, %gz;",
            ]
        )
        _load_g(15)
        lines.extend(
            [
                f"    mul.f32 %t0, %g, {f32_hex(c['c3_3'])};",
                f"    mul.f32 %t1, %x2my2, {f32_hex(3.0)};",
                "    fma.rn.f32 %gx, %t0, %t1, %gx;",
                f"    mul.f32 %t1, %xy, {f32_hex(-6.0)};",
                "    fma.rn.f32 %gy, %t0, %t1, %gy;",
            ]
        )

    if l_max >= 4:
        _load_g(16)
        lines.extend(
            [
                f"    mul.f32 %t0, %g, {f32_hex(c['c4_m4'])};",
                f"    mul.f32 %t1, %x2, {f32_hex(3.0)};",
                "    sub.f32 %t1, %t1, %y2;",
                "    mul.f32 %t1, %y, %t1;",
                "    fma.rn.f32 %gx, %t0, %t1, %gx;",
                f"    mul.f32 %t1, %y2, {f32_hex(3.0)};",
                "    sub.f32 %t1, %x2, %t1;",
                "    mul.f32 %t1, %x, %t1;",
                "    fma.rn.f32 %gy, %t0, %t1, %gy;",
            ]
        )
        _load_g(17)
        lines.extend(
            [
                f"    mul.f32 %t0, %g, {f32_hex(c['c4_3'])};",
                "    mul.f32 %t1, %xy, %z;",
                f"    mul.f32 %t1, %t1, {f32_hex(6.0)};",
                "    fma.rn.f32 %gx, %t0, %t1, %gx;",
                "    mul.f32 %t1, %z, %x2my2;",
                f"    mul.f32 %t1, %t1, {f32_hex(3.0)};",
                "    fma.rn.f32 %gy, %t0, %t1, %gy;",
                f"    mul.f32 %t1, %x2, {f32_hex(3.0)};",
                "    sub.f32 %t1, %t1, %y2;",
                "    mul.f32 %t1, %y, %t1;",
                "    fma.rn.f32 %gz, %t0, %t1, %gz;",
            ]
        )
        _load_g(18)
        lines.extend(
            [
                f"    mul.f32 %t0, %g, {f32_hex(c['c4_m2'])};",
                f"    fma.rn.f32 %t1, %z2, {f32_hex(7.0)}, {f32_hex(-1.0)};",
                "    mul.f32 %t2, %y, %t1;",
                "    fma.rn.f32 %gx, %t0, %t2, %gx;",
                "    mul.f32 %t2, %x, %t1;",
                "    fma.rn.f32 %gy, %t0, %t2, %gy;",
                "    mul.f32 %t2, %xy, %z;",
                f"    mul.f32 %t2, %t2, {f32_hex(14.0)};",
                "    fma.rn.f32 %gz, %t0, %t2, %gz;",
            ]
        )
        _load_g(19)
        lines.extend(
            [
                f"    mul.f32 %t0, %g, {f32_hex(c['c4_1'])};",
                f"    fma.rn.f32 %t2, %z2, {f32_hex(7.0)}, {f32_hex(-3.0)};",
                "    mul.f32 %t2, %z, %t2;",
                "    fma.rn.f32 %gy, %t0, %t2, %gy;",
                f"    fma.rn.f32 %t2, %z2, {f32_hex(21.0)}, {f32_hex(-3.0)};",
                "    mul.f32 %t2, %y, %t2;",
                "    fma.rn.f32 %gz, %t0, %t2, %gz;",
            ]
        )
        _load_g(20)
        lines.extend(
            [
                f"    mul.f32 %t0, %g, {f32_hex(c['c4_0'])};",
                f"    fma.rn.f32 %t2, %z2, {f32_hex(140.0)}, {f32_hex(-60.0)};",
                "    mul.f32 %t2, %z, %t2;",
                "    fma.rn.f32 %gz, %t0, %t2, %gz;",
            ]
        )
        _load_g(21)
        lines.extend(
            [
                f"    mul.f32 %t0, %g, {f32_hex(c['c4_1'])};",
                f"    fma.rn.f32 %t2, %z2, {f32_hex(7.0)}, {f32_hex(-3.0)};",
                "    mul.f32 %t2, %z, %t2;",
                "    fma.rn.f32 %gx, %t0, %t2, %gx;",
                f"    fma.rn.f32 %t2, %z2, {f32_hex(21.0)}, {f32_hex(-3.0)};",
                "    mul.f32 %t2, %x, %t2;",
                "    fma.rn.f32 %gz, %t0, %t2, %gz;",
            ]
        )
        _load_g(22)
        lines.extend(
            [
                f"    mul.f32 %t0, %g, {f32_hex(c['c4_p2'])};",
                f"    mul.f32 %t2, %x, {f32_hex(2.0)};",
                "    mul.f32 %t2, %t2, %t1;",
                "    fma.rn.f32 %gx, %t0, %t2, %gx;",
                f"    mul.f32 %t2, %y, {f32_hex(-2.0)};",
                "    mul.f32 %t2, %t2, %t1;",
                "    fma.rn.f32 %gy, %t0, %t2, %gy;",
                f"    mul.f32 %t2, %z, {f32_hex(14.0)};",
                "    mul.f32 %t2, %t2, %x2my2;",
                "    fma.rn.f32 %gz, %t0, %t2, %gz;",
            ]
        )
        _load_g(23)
        lines.extend(
            [
                f"    mul.f32 %t0, %g, {f32_hex(c['c4_3'])};",
                "    mul.f32 %t1, %z, %x2my2;",
                f"    mul.f32 %t1, %t1, {f32_hex(3.0)};",
                "    fma.rn.f32 %gx, %t0, %t1, %gx;",
                "    mul.f32 %t1, %xy, %z;",
                f"    mul.f32 %t1, %t1, {f32_hex(-6.0)};",
                "    fma.rn.f32 %gy, %t0, %t1, %gy;",
                f"    mul.f32 %t1, %y2, {f32_hex(3.0)};",
                "    sub.f32 %t1, %x2, %t1;",
                "    mul.f32 %t1, %x, %t1;",
                "    fma.rn.f32 %gz, %t0, %t1, %gz;",
            ]
        )
        _load_g(24)
        lines.extend(
            [
                f"    mul.f32 %t0, %g, {f32_hex(4.0 * c['c4_p4'])};",
                f"    mul.f32 %t1, %y2, {f32_hex(3.0)};",
                "    sub.f32 %t1, %x2, %t1;",
                "    mul.f32 %t1, %x, %t1;",
                "    fma.rn.f32 %gx, %t0, %t1, %gx;",
                f"    mul.f32 %t1, %x2, {f32_hex(3.0)};",
                "    sub.f32 %t1, %y2, %t1;",
                "    mul.f32 %t1, %y, %t1;",
                "    fma.rn.f32 %gy, %t0, %t1, %gy;",
            ]
        )

    if normalize:
        lines.extend(
            [
                "    mul.f32 %dot, %gx, %x;",
                "    fma.rn.f32 %dot, %gy, %y, %dot;",
                "    fma.rn.f32 %dot, %gz, %z, %dot;",
                "    neg.f32 %dot, %dot;",
                "    fma.rn.f32 %gx, %dot, %x, %gx;",
                "    fma.rn.f32 %gy, %dot, %y, %gy;",
                "    fma.rn.f32 %gz, %dot, %z, %gz;",
                "    mul.f32 %gx, %gx, %invr;",
                "    mul.f32 %gy, %gy, %invr;",
                "    mul.f32 %gz, %gz, %invr;",
                "STORE_ZERO:",
            ]
        )

    lines.extend(emit_st_elem(dt, "%gx", "%p_dv"))
    lines.append(f"    add.u64 %p_dv, %p_dv, {eb};")
    lines.extend(emit_st_elem(dt, "%gy", "%p_dv"))
    lines.append(f"    add.u64 %p_dv, %p_dv, {eb};")
    lines.extend(emit_st_elem(dt, "%gz", "%p_dv"))
    lines.extend(["EXIT:", "    ret;", "}", ""])
    return kname, "\n".join(lines)


@functools.lru_cache(maxsize=64)
def compile_sh_cubin(
    target: str, l_max: int, normalize: bool, normalization: str, dt: str, backward: bool, allow_spill: bool = False
):
    gen = generate_spherical_harmonics_bwd_ptx if backward else generate_spherical_harmonics_fwd_ptx
    kn, ptx = gen(target=target, l_max=l_max, normalize=normalize, normalization=normalization, dt=dt)
    cubin, stats = compile_ptx_to_cubin(ptx, target=target, allow_spill=allow_spill)
    return kn, cubin, stats, ptx


def get_sh_kernel(target: str | None, l_max: int, normalize: bool, normalization: str, dt: str, backward: bool) -> Any:
    tgt = str(resolve_target(target, fallback="sm_100f") or "sm_100f")
    kn, c, _, _ = compile_sh_cubin(tgt, l_max, normalize, normalization, dt, backward, False)
    return get_native_kernel("eq_sh", (tgt, l_max, normalize, normalization, dt, backward), kn, c)
