# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Pure-PTX 8.8/9.5 ``0 B``-spill Blackwell kernels for DeepSeek mHC vs. mHC-lite.

Built strictly on public Sleek APIs (``sleek``, ``sleek.ptx``, ``sleek.cuda``, ``sleek_ptx``)
with zero PyTorch dependencies (``SLEEK_DSL_BLOCK=torch`` clean) and zero ``sleek._*`` private
imports.

Implements all eight fused pure-PTX kernels (supporting ``bfloat16`` with 128-byte coalesced
``vec2`` loads/stores when ``D % 2 == 0``, scalar ``bfloat16`` for odd ``D``, and ``float32``):
  1. ``mhc_sinkhorn_proj_fwd``: Pure register-resident ``4x4`` Sinkhorn-Knopp (``t_max=20``)
     doubly-stochastic projection (0 B SMEM, 0 B spills, 4 warps = 4 tokens per CTA).
  2. ``mhc_lite_bvn_proj_fwd``: Pure register-resident 24-permutation Birkhoff–von Neumann
     softmax + convex combination (0 B SMEM, 0 B spills, exact machine-precision doubly-stochastic).
  3. ``mhc_pre_fwd`` / ``mhc_pre_bwd``: Fused pre-branch collapse ``x_in = sigmoid(h_pre) @ x``
     and analytic backward VJP (with optional in-place ``dx`` accumulation).
  4. ``mhc_post_res_fwd`` / ``mhc_post_res_bwd``: DeepSeek mHC fused register-resident Sinkhorn
     (``t_max=20``) + ``x_out = H_res @ x + (2*sigmoid(h_post))^T @ y`` + exact reverse-mode
     20-step Sinkhorn adjoint VJP (zero bank conflicts, atomic-free deterministic CTA reduction).
  5. ``mhc_lite_post_res_fwd`` / ``mhc_lite_post_res_bwd``: mHC-lite fused register-resident
     24-permutation BvN + stream mix + exact closed-form softmax/permutation adjoint VJP.

Every kernel is statically verified on CPU for:
  - ``0 B`` local-memory stack spills across ``sm_120a``, ``sm_100f``, ``sm_103f``, and ``sm_107f``,
  - ``sleek_ptx`` 15-rule ``fence_lint`` PASS (0 errors, 0 warnings),
  - ``CUDAGraph`` capture safety (0 dynamic allocations with preallocated outputs, 0 host syncs).
"""
from __future__ import annotations

import ctypes
import math
from collections.abc import Callable
from typing import Any

import sleek_ptx
from oracle import (
    DEFAULT_SINKHORN_ITERS,
    ENTRY_TO_PERMS,
    NUM_PERMS,
    NUM_STREAMS,
    PERMS_S4,
    SIGMOID_CLAMP,
    SINKHORN_EPS,
)
from sleek.ptx import (
    NativeKernel,
    compile_ptx_to_cubin,
    dtype_name,
    f32_hex,
    get_native_kernel,
    resolve_stream,
    resolve_target,
)

import sleek

__all__ = [
    "ALL_PREFLIGHT_TARGETS",
    "compile_all_kernels",
    "mhc_layer_bwd",
    "mhc_layer_fwd",
    "mhc_lite_bvn_proj_fwd",
    "mhc_lite_bvn_proj_fwd_ptx",
    "mhc_lite_layer_bwd",
    "mhc_lite_layer_fwd",
    "mhc_lite_post_res_bwd",
    "mhc_lite_post_res_bwd_ptx",
    "mhc_lite_post_res_fwd",
    "mhc_lite_post_res_fwd_ptx",
    "mhc_post_res_bwd",
    "mhc_post_res_bwd_ptx",
    "mhc_post_res_fwd",
    "mhc_post_res_fwd_ptx",
    "mhc_pre_bwd",
    "mhc_pre_bwd_ptx",
    "mhc_pre_fwd",
    "mhc_pre_fwd_ptx",
    "mhc_sinkhorn_proj_fwd",
    "mhc_sinkhorn_proj_fwd_ptx",
    "ptx_version_for_target",
]

ALL_PREFLIGHT_TARGETS: tuple[str, ...] = ("sm_120a", "sm_100f", "sm_103f", "sm_107f")

_LOG2E_HEX = f32_hex(1.0 / math.log(2.0))
_SINKHORN_EPS_HEX = f32_hex(SINKHORN_EPS)
_SIG_LO_HEX = f32_hex(-SIGMOID_CLAMP)
_SIG_HI_HEX = f32_hex(SIGMOID_CLAMP)
_NEG_INF_HEX = "0fFF800000"
_ZERO_HEX = "0f00000000"
_HALF_HEX = "0f3F000000"
_ONE_HEX = "0f3F800000"
_TWO_HEX = "0f40000000"

# Precompute 30-bit packed 6x5-bit permutation indices for each of the 16 matrix entries (r*4 + c).
_PACKED_ENTRY_PERMS: tuple[int, ...] = tuple(
    sum((k & 0x1F) << (5 * j) for j, k in enumerate(grp)) for grp in ENTRY_TO_PERMS
)

# Precompute 6x32-bit packed words holding all 24 8-bit permutations pi_k = (p0 | p1<<2 | p2<<4 | p3<<6).
# Word grp (0..5) holds permutations 4*grp .. 4*grp+3 in byte slots 0..3.
_PACKED_PERM_WORDS: tuple[int, ...] = tuple(
    sum(
        (
            (
                (PERMS_S4[4 * grp + sub][0])
                | (PERMS_S4[4 * grp + sub][1] << 2)
                | (PERMS_S4[4 * grp + sub][2] << 4)
                | (PERMS_S4[4 * grp + sub][3] << 6)
            )
            << (8 * sub)
        )
        for sub in range(4)
    )
    for grp in range(6)
)


def ptx_version_for_target(target: str) -> str:
    """Return PTX ISA version: ``8.8`` for Blackwell (``sm_120a``/``sm_100f``/``sm_103f``), ``9.5`` for ``sm_107*``/``sm_110*``."""
    return "9.5" if str(target).startswith(("sm_107", "sm_110")) else "8.8"


def _check_cuda_tensor(name: str, t: Any, want_dts: tuple[str, ...], fn_name: str) -> str:
    if not getattr(t, "is_cuda", False):
        raise TypeError(f"{fn_name}: {name} must live on CUDA")
    dt = dtype_name(t)
    if dt not in want_dts:
        raise TypeError(f"{fn_name}: {name} must have dtype in {want_dts}, got {dt}")
    if hasattr(t, "is_contiguous") and not t.is_contiguous():
        raise ValueError(f"{fn_name}: {name} must be contiguous")
    return dt


def _choose_fwd_tiles_d(m: int, n_units: int) -> int:
    max_tiles = max(1, (n_units + 255) // 256)
    if m >= 128 or m <= 0:
        return 1
    want = max(1, (128 + m - 1) // m)
    return min(max_tiles, want)


def _sleek_dtype(dt: str) -> Any:
    if dt == "bfloat16":
        return sleek.bfloat16
    if dt == "float32":
        return sleek.float32
    raise ValueError(f"Unsupported dtype {dt!r}; expected 'bfloat16' or 'float32'")


# ---------------------------------------------------------------------------
# PTX Codegen Building Blocks (Register-Resident Sinkhorn, BvN, Sigmoid, Reduce)
# ---------------------------------------------------------------------------


def _emit_sigmoid_f32(dst: str, src: str, tmp: str) -> list[str]:
    """Emit ``dst = 1 / (1 + exp(-clamp(src, -80, 80)))`` using 1 temp f32 register."""
    return [
        f"    neg.f32 {tmp}, {src};",
        f"    max.f32 {tmp}, {tmp}, {_SIG_LO_HEX};",
        f"    min.f32 {tmp}, {tmp}, {_SIG_HI_HEX};",
        f"    mul.rn.f32 {tmp}, {tmp}, {_LOG2E_HEX};",
        f"    ex2.approx.f32 {tmp}, {tmp};",
        f"    add.f32 {tmp}, {tmp}, {_ONE_HEX};",
        f"    div.rn.f32 {dst}, {_ONE_HEX}, {tmp};",
    ]


def _emit_warp_sinkhorn_fwd(
    *,
    num_iters: int,
    save_checkpoint: bool = False,
    label_prefix: str = "SK",
) -> list[str]:
    """Emit register-resident 16-lane warp-cooperative ``4x4`` Sinkhorn-Knopp forward.

    Preconditions (all 32 lanes of the warp enter converged):
      - ``%r_lane`` is ``lane_id in 0..31``.
      - ``%rd_z_m`` points to ``h_res_logits[m, 0]`` (16 contiguous FP32 values).
    Outputs:
      - Lanes ``0..15`` hold final ``H_res[lane]`` in ``%f_m`` (and initial ``M0[lane]`` in ``%f_m0``).
      - If ``save_checkpoint`` is True, writes ``smem_M0[16]``, ``smem_R[num_iters*16]``,
        ``smem_M[num_iters*16]``, ``smem_r[num_iters*4]``, ``smem_c[num_iters*4]`` with 0 bank conflicts.
    """
    if num_iters < 1:
        raise ValueError(f"num_iters must be >= 1, got {num_iters}")
    out: list[str] = [
        "    // Load 4x4 raw logits into lanes 0..15 (lanes 16..31 carry -inf, isolated by 4-bit bfly)",
        "    setp.lt.u32 %p_l16, %r_lane, 16;",
        f"    mov.f32 %f_z, {_NEG_INF_HEX};",
        "    mul.wide.u32 %rd_tmp, %r_lane, 4;",
        "    add.u64 %rd_p, %rd_z_m, %rd_tmp;",
        "    @%p_l16 ld.global.f32 %f_z, [%rd_p];",
        "    // 16-lane max reduction (lanes 0..15 never mix with 16..31)",
        "    mov.f32 %f_max, %f_z;",
        "    shfl.sync.bfly.b32 %f_shfl, %f_max, 1, 31, 0xffffffff;",
        "    max.f32 %f_max, %f_max, %f_shfl;",
        "    shfl.sync.bfly.b32 %f_shfl, %f_max, 2, 31, 0xffffffff;",
        "    max.f32 %f_max, %f_max, %f_shfl;",
        "    shfl.sync.bfly.b32 %f_shfl, %f_max, 4, 31, 0xffffffff;",
        "    max.f32 %f_max, %f_max, %f_shfl;",
        "    shfl.sync.bfly.b32 %f_shfl, %f_max, 8, 31, 0xffffffff;",
        "    max.f32 %f_max, %f_max, %f_shfl;",
        "    // M^(0) = exp(Z - max(Z)) in registers (lanes 16..31 set to 0.0)",
        "    sub.f32 %f_tmp, %f_z, %f_max;",
        f"    mul.rn.f32 %f_tmp, %f_tmp, {_LOG2E_HEX};",
        "    ex2.approx.f32 %f_m0, %f_tmp;",
        f"    selp.f32 %f_m0, %f_m0, {_ZERO_HEX}, %p_l16;",
        "    mov.f32 %f_m, %f_m0;",
    ]
    if save_checkpoint:
        out.extend(
            [
                "    mul.wide.u32 %rd_off, %r_lane, 4;",
                "    mov.u64 %rd_sm, smem_M0;",
                "    add.u64 %rd_sm, %rd_sm, %rd_off;",
                "    @%p_l16 st.shared.f32 [%rd_sm], %f_m0;",
                "    shr.u32 %r_row, %r_lane, 2;",
                "    and.b32 %r_col, %r_lane, 3;",
                "    setp.eq.u32 %p_col0, %r_col, 0;",
                "    and.pred %p_col0, %p_col0, %p_l16;",
                "    setp.eq.u32 %p_row0, %r_row, 0;",
                "    and.pred %p_row0, %p_row0, %p_l16;",
            ]
        )

    out.extend(
        [
            f"    // {num_iters} alternating row/column Sinkhorn-Knopp normalizations in FP32 registers",
            "    mov.u32 %r_t, 0;",
            f"{label_prefix}_LOOP:",
            f"    setp.lt.u32 %p_t, %r_t, {num_iters};",
            f"    @!%p_t bra {label_prefix}_DONE;",
            "    // Row sum across c in {0,1,2,3} (xor 1, xor 2)",
            "    shfl.sync.bfly.b32 %f_shfl, %f_m, 1, 31, 0xffffffff;",
            "    add.f32 %f_rs, %f_m, %f_shfl;",
            "    shfl.sync.bfly.b32 %f_shfl, %f_rs, 2, 31, 0xffffffff;",
            "    add.f32 %f_rs, %f_rs, %f_shfl;",
            f"    max.f32 %f_rs, %f_rs, {_SINKHORN_EPS_HEX};",
            "    div.rn.f32 %f_r, %f_m, %f_rs;",
            "    // Col sum across r in {0,1,2,3} (xor 4, xor 8)",
            "    shfl.sync.bfly.b32 %f_shfl, %f_r, 4, 31, 0xffffffff;",
            "    add.f32 %f_cs, %f_r, %f_shfl;",
            "    shfl.sync.bfly.b32 %f_shfl, %f_cs, 8, 31, 0xffffffff;",
            "    add.f32 %f_cs, %f_cs, %f_shfl;",
            f"    max.f32 %f_cs, %f_cs, {_SINKHORN_EPS_HEX};",
            "    div.rn.f32 %f_m, %f_r, %f_cs;",
        ]
    )
    if save_checkpoint:
        out.extend(
            [
                "    shl.b32 %r_idx, %r_t, 4;",
                "    add.u32 %r_idx, %r_idx, %r_lane;",
                "    mul.wide.u32 %rd_off, %r_idx, 4;",
                "    mov.u64 %rd_sm, smem_R;",
                "    add.u64 %rd_sm, %rd_sm, %rd_off;",
                "    @%p_l16 st.shared.f32 [%rd_sm], %f_r;",
                "    mov.u64 %rd_sm, smem_M;",
                "    add.u64 %rd_sm, %rd_sm, %rd_off;",
                "    @%p_l16 st.shared.f32 [%rd_sm], %f_m;",
                "    shl.b32 %r_idx, %r_t, 2;",
                "    add.u32 %r_idx2, %r_idx, %r_row;",
                "    mul.wide.u32 %rd_off, %r_idx2, 4;",
                "    mov.u64 %rd_sm, smem_r;",
                "    add.u64 %rd_sm, %rd_sm, %rd_off;",
                "    @%p_col0 st.shared.f32 [%rd_sm], %f_rs;",
                "    add.u32 %r_idx2, %r_idx, %r_col;",
                "    mul.wide.u32 %rd_off, %r_idx2, 4;",
                "    mov.u64 %rd_sm, smem_c;",
                "    add.u64 %rd_sm, %rd_sm, %rd_off;",
                "    @%p_row0 st.shared.f32 [%rd_sm], %f_cs;",
            ]
        )
    out.extend(
        [
            "    add.u32 %r_t, %r_t, 1;",
            f"    bra {label_prefix}_LOOP;",
            f"{label_prefix}_DONE:",
        ]
    )
    return out


def _emit_warp_bvn_fwd(*, save_alpha_smem: bool = False) -> list[str]:
    """Emit register-resident 24-permutation Birkhoff–von Neumann softmax + exact ``4x4`` H_res.

    Preconditions (all 32 lanes of the warp enter converged):
      - ``%r_lane`` is ``lane_id in 0..31``.
      - ``%rd_a_m`` points to ``a_logits[m, 0]`` (24 contiguous FP32 values).
    Outputs:
      - Lanes ``0..23`` hold ``alpha[lane]`` in ``%f_alpha``.
      - Lanes ``0..15`` hold exact doubly-stochastic ``H_res[lane]`` in ``%f_m``.
      - Zero SMEM used during projection (optionally writes ``smem_alpha[24]`` if ``save_alpha_smem``).
    """
    out: list[str] = [
        "    // Load 24 permutation logits into lanes 0..23 (lanes 24..31 carry -inf)",
        "    setp.lt.u32 %p_l24, %r_lane, 24;",
        "    setp.lt.u32 %p_l16, %r_lane, 16;",
        f"    mov.f32 %f_z, {_NEG_INF_HEX};",
        "    mul.wide.u32 %rd_tmp, %r_lane, 4;",
        "    add.u64 %rd_p, %rd_a_m, %rd_tmp;",
        "    @%p_l24 ld.global.f32 %f_z, [%rd_p];",
        "    // 32-lane warp max over 24 logits (lanes 24..31 masked to -inf)",
        "    mov.f32 %f_max, %f_z;",
    ]
    for off in (16, 8, 4, 2, 1):
        out.append(f"    shfl.sync.bfly.b32 %f_shfl, %f_max, {off}, 31, 0xffffffff;")
        out.append("    max.f32 %f_max, %f_max, %f_shfl;")
    out.extend(
        [
            "    sub.f32 %f_tmp, %f_z, %f_max;",
            f"    mul.rn.f32 %f_tmp, %f_tmp, {_LOG2E_HEX};",
            "    ex2.approx.f32 %f_ex, %f_tmp;",
            f"    selp.f32 %f_ex, %f_ex, {_ZERO_HEX}, %p_l24;",
            "    // 32-lane warp sum of exponentials",
            "    mov.f32 %f_sum, %f_ex;",
        ]
    )
    for off in (16, 8, 4, 2, 1):
        out.append(f"    shfl.sync.bfly.b32 %f_shfl, %f_sum, {off}, 31, 0xffffffff;")
        out.append("    add.f32 %f_sum, %f_sum, %f_shfl;")
    out.extend(
        [
            "    div.rn.f32 %f_alpha, %f_ex, %f_sum;",
            f"    selp.f32 %f_alpha, %f_alpha, {_ZERO_HEX}, %p_l24;",
        ]
    )
    if save_alpha_smem:
        out.extend(
            [
                "    mul.wide.u32 %rd_off, %r_lane, 4;",
                "    mov.u64 %rd_sm, smem_alpha;",
                "    add.u64 %rd_sm, %rd_sm, %rd_off;",
                "    @%p_l24 st.shared.f32 [%rd_sm], %f_alpha;",
            ]
        )
    out.append("    // Decode 30-bit packed 6x5-bit permutation gather indices for lane 0..15 (zero SMEM/local!)")
    out.append("    mov.u32 %r_pack, 0;")
    for idx, packed in enumerate(_PACKED_ENTRY_PERMS):
        out.append(f"    setp.eq.u32 %p_sel, %r_lane, {idx};")
        out.append(f"    selp.u32 %r_pack, 0x{packed:08X}, %r_pack, %p_sel;")
    out.append("    // Balanced 6-term register shuffle sum H_res[r,c] = sum_{pi_k(r)==c} alpha_k")
    for s in range(6):
        if s == 0:
            out.append("    and.b32 %r_kidx, %r_pack, 31;")
        else:
            out.append(f"    shr.u32 %r_kidx, %r_pack, {5 * s};")
            out.append("    and.b32 %r_kidx, %r_kidx, 31;")
        out.append(f"    shfl.sync.idx.b32 %f_b{s}, %f_alpha, %r_kidx, 31, 0xffffffff;")
    out.extend(
        [
            "    add.f32 %f_b0, %f_b0, %f_b1;",
            "    add.f32 %f_b2, %f_b2, %f_b3;",
            "    add.f32 %f_b4, %f_b4, %f_b5;",
            "    add.f32 %f_m, %f_b0, %f_b2;",
            "    add.f32 %f_m, %f_m, %f_b4;",
        ]
    )
    return out


def _emit_warp_reduce_to_smem_20(acc_regs: list[str]) -> list[str]:
    """Warp-reduce 20 FP32 accumulators and store lane 0 results to ``smem_red[warp_id * 32 + idx]``."""
    assert len(acc_regs) == 20
    lines: list[str] = [
        "    // Warp-reduce 20 accumulators (16 dH_res + 4 dH_post) into zero-bank-conflict smem_red[8][32]",
        "    shl.b32 %r_wbase, %r_warp, 5;",
        "    setp.eq.u32 %p_l0, %r_lane, 0;",
    ]
    for idx, reg in enumerate(acc_regs):
        for off in (16, 8, 4, 2, 1):
            lines.append(f"    shfl.sync.bfly.b32 %f_shfl, {reg}, {off}, 31, 0xffffffff;")
            lines.append(f"    add.f32 {reg}, {reg}, %f_shfl;")
        lines.extend(
            [
                f"    add.u32 %r_idx, %r_wbase, {idx};",
                "    mul.wide.u32 %rd_off, %r_idx, 4;",
                "    mov.u64 %rd_sm, smem_red;",
                "    add.u64 %rd_sm, %rd_sm, %rd_off;",
                f"    @%p_l0 st.shared.f32 [%rd_sm], {reg};",
            ]
        )
    return lines


def _emit_warp0_cta_reduce_20(dst_reg: str) -> list[str]:
    """Warp 0 lanes ``0..19`` sum ``smem_red[w * 32 + lane]`` across ``w = 0..7`` (0 bank conflicts)."""
    lines: list[str] = [
        f"    mov.f32 {dst_reg}, {_ZERO_HEX};",
        "    setp.lt.u32 %p_l20, %r_lane, 20;",
    ]
    for w in range(8):
        lines.extend(
            [
                f"    add.u32 %r_idx, %r_lane, {w * 32};",
                "    mul.wide.u32 %rd_off, %r_idx, 4;",
                "    mov.u64 %rd_sm, smem_red;",
                "    add.u64 %rd_sm, %rd_sm, %rd_off;",
                "    @%p_l20 ld.shared.f32 %f_tmp, [%rd_sm];",
                f"    @%p_l20 add.f32 {dst_reg}, {dst_reg}, %f_tmp;",
            ]
        )
    return lines


def _emit_load_elem(dt: str, ptr_reg: str, dst_f32: str, h_tmp: str) -> list[str]:
    if dt == "bfloat16":
        return [
            f"    ld.global.u16 {h_tmp}, [{ptr_reg}];",
            f"    cvt.f32.bf16 {dst_f32}, {h_tmp};",
        ]
    return [f"    ld.global.f32 {dst_f32}, [{ptr_reg}];"]


def _emit_store_elem(dt: str, ptr_reg: str, src_f32: str, h_tmp: str) -> list[str]:
    if dt == "bfloat16":
        return [
            f"    cvt.rn.bf16.f32 {h_tmp}, {src_f32};",
            f"    st.global.u16 [{ptr_reg}], {h_tmp};",
        ]
    return [f"    st.global.f32 [{ptr_reg}], {src_f32};"]


# ---------------------------------------------------------------------------
# Kernel 1 & 2: Standalone Matrix-Only Projections (0 B SMEM, 0 B Spills)
# ---------------------------------------------------------------------------


def mhc_sinkhorn_proj_fwd_ptx(
    target: str,
    *,
    num_iters: int = DEFAULT_SINKHORN_ITERS,
) -> tuple[str, str]:
    """Generate pure-PTX 8.8/9.5 kernel for register-resident ``4x4`` Sinkhorn-Knopp projection."""
    ver = ptx_version_for_target(target)
    kname = f"sleek_mhc_sinkhorn_proj_t{num_iters}"
    lines: list[str] = [
        f".version {ver}",
        f".target {target}",
        ".address_size 64",
        "",
        f".visible .entry {kname}(",
        "    .param .u64 p_z,",
        "    .param .u64 p_h,",
        "    .param .u32 p_m",
        ") {",
        "    .reg .pred %p_m, %p_l16, %p_t;",
        "    .reg .u32 %r_tid, %r_ctaid, %r_lane, %r_warp, %r_tok, %r_m, %r_t;",
        "    .reg .u64 %rd_z, %rd_h, %rd_z_m, %rd_h_m, %rd_tmp, %rd_p;",
        "    .reg .f32 %f_z, %f_max, %f_shfl, %f_tmp, %f_m0, %f_m, %f_rs, %f_r, %f_cs;",
        "",
        "    mov.u32 %r_tid, %tid.x;",
        "    mov.u32 %r_ctaid, %ctaid.x;",
        "    and.b32 %r_lane, %r_tid, 31;",
        "    shr.u32 %r_warp, %r_tid, 5;",
        "    shl.b32 %r_tok, %r_ctaid, 2;",
        "    add.u32 %r_tok, %r_tok, %r_warp;",
        "    ld.param.u32 %r_m, [p_m];",
        "    setp.ge.u32 %p_m, %r_tok, %r_m;",
        "    @%p_m bra EXIT;",
        "",
        "    ld.param.u64 %rd_z, [p_z];",
        "    ld.param.u64 %rd_h, [p_h];",
        "    mul.wide.u32 %rd_tmp, %r_tok, 64;",
        "    add.u64 %rd_z_m, %rd_z, %rd_tmp;",
        "    add.u64 %rd_h_m, %rd_h, %rd_tmp;",
    ]
    lines.extend(_emit_warp_sinkhorn_fwd(num_iters=num_iters, save_checkpoint=False, label_prefix="SKP"))
    lines.extend(
        [
            "    mul.wide.u32 %rd_tmp, %r_lane, 4;",
            "    add.u64 %rd_p, %rd_h_m, %rd_tmp;",
            "    @%p_l16 st.global.f32 [%rd_p], %f_m;",
            "EXIT:",
            "    ret;",
            "}",
            "",
        ]
    )
    return kname, "\n".join(lines)


def mhc_lite_bvn_proj_fwd_ptx(target: str) -> tuple[str, str]:
    """Generate pure-PTX 8.8/9.5 kernel for register-resident 24-perm BvN projection (0 B SMEM)."""
    ver = ptx_version_for_target(target)
    kname = "sleek_mhc_lite_bvn_proj"
    lines: list[str] = [
        f".version {ver}",
        f".target {target}",
        ".address_size 64",
        "",
        f".visible .entry {kname}(",
        "    .param .u64 p_a,",
        "    .param .u64 p_h,",
        "    .param .u64 p_alpha,",
        "    .param .u32 p_m",
        ") {",
        "    .reg .pred %p_m, %p_l24, %p_l16, %p_sel, %p_has_alpha;",
        "    .reg .u32 %r_tid, %r_ctaid, %r_lane, %r_warp, %r_tok, %r_m, %r_pack, %r_kidx;",
        "    .reg .u64 %rd_a, %rd_h, %rd_al, %rd_a_m, %rd_h_m, %rd_al_m, %rd_tmp, %rd_p;",
        "    .reg .f32 %f_z, %f_max, %f_shfl, %f_tmp, %f_ex, %f_sum, %f_alpha, %f_m;",
        "    .reg .f32 %f_b<6>;",
        "",
        "    mov.u32 %r_tid, %tid.x;",
        "    mov.u32 %r_ctaid, %ctaid.x;",
        "    and.b32 %r_lane, %r_tid, 31;",
        "    shr.u32 %r_warp, %r_tid, 5;",
        "    shl.b32 %r_tok, %r_ctaid, 2;",
        "    add.u32 %r_tok, %r_tok, %r_warp;",
        "    ld.param.u32 %r_m, [p_m];",
        "    setp.ge.u32 %p_m, %r_tok, %r_m;",
        "    @%p_m bra EXIT;",
        "",
        "    ld.param.u64 %rd_a, [p_a];",
        "    ld.param.u64 %rd_h, [p_h];",
        "    ld.param.u64 %rd_al, [p_alpha];",
        "    mul.wide.u32 %rd_tmp, %r_tok, 96;",
        "    add.u64 %rd_a_m, %rd_a, %rd_tmp;",
        "    add.u64 %rd_al_m, %rd_al, %rd_tmp;",
        "    mul.wide.u32 %rd_tmp, %r_tok, 64;",
        "    add.u64 %rd_h_m, %rd_h, %rd_tmp;",
    ]
    lines.extend(_emit_warp_bvn_fwd(save_alpha_smem=False))
    lines.extend(
        [
            "    mul.wide.u32 %rd_tmp, %r_lane, 4;",
            "    add.u64 %rd_p, %rd_h_m, %rd_tmp;",
            "    @%p_l16 st.global.f32 [%rd_p], %f_m;",
            "    setp.ne.u64 %p_has_alpha, %rd_al, 0;",
            "    and.pred %p_has_alpha, %p_has_alpha, %p_l24;",
            "    add.u64 %rd_p, %rd_al_m, %rd_tmp;",
            "    @%p_has_alpha st.global.f32 [%rd_p], %f_alpha;",
            "EXIT:",
            "    ret;",
            "}",
            "",
        ]
    )
    return kname, "\n".join(lines)


# ---------------------------------------------------------------------------
# Kernel 3 & 4: Pre-Branch Collapse (Shared by mHC and mHC-lite)
# ---------------------------------------------------------------------------


def mhc_pre_fwd_ptx(
    target: str,
    *,
    dt: str = "bfloat16",
    vec2: bool = True,
) -> tuple[str, str]:
    """Generate pure-PTX 8.8/9.5 kernel for ``x_in = sigmoid(h_pre_logits) @ x``."""
    use_vec2 = bool(vec2 and dt == "bfloat16")
    ver = ptx_version_for_target(target)
    kname = f"sleek_mhc_pre_fwd_{dt}_v{2 if use_vec2 else 1}"
    elem_bytes = 2 if dt == "bfloat16" else 4
    unit_bytes = 4 if use_vec2 else elem_bytes

    lines: list[str] = [
        f".version {ver}",
        f".target {target}",
        ".address_size 64",
        "",
        f".visible .entry {kname}(",
        "    .param .u64 p_x,",
        "    .param .u64 p_hpre_logits,",
        "    .param .u64 p_xin,",
        "    .param .u64 p_hpre_out,",
        "    .param .u32 p_d",
        ") {",
        "    .shared .align 16 .f32 smem_hpre[4];",
        "    .reg .pred %p_t4, %p_u, %p_w_hpre, %p_y0;",
        "    .reg .b16 %h_lo, %h_hi;",
        "    .reg .b32 %b_x<4>, %b_o;",
        "    .reg .u32 %r_tid, %r_m, %r_by, %r_gy, %r_d, %r_nunits, %r_u, %r_stride_u;",
        "    .reg .u64 %rd_x, %rd_hl, %rd_xi, %rd_ho, %rd_xm, %rd_xim, %rd_sd, %rd_off, %rd_p, %rd_sm, %rd_tmp;",
        "    .reg .f32 %f_z, %f_tmp, %f_sig, %hp<4>, %fx<4>, %fo, %fo_a, %fo_b;",
        "",
        "    mov.u32 %r_tid, %tid.x;",
        "    mov.u32 %r_m, %ctaid.x;",
        "    mov.u32 %r_by, %ctaid.y;",
        "    mov.u32 %r_gy, %nctaid.y;",
        "    ld.param.u32 %r_d, [p_d];",
        "    ld.param.u64 %rd_x, [p_x];",
        "    ld.param.u64 %rd_hl, [p_hpre_logits];",
        "    ld.param.u64 %rd_xi, [p_xin];",
        "    ld.param.u64 %rd_ho, [p_hpre_out];",
        "",
        "    // Threads 0..3 compute H_pre = sigmoid(h_pre_logits[m, 0..3])",
        "    setp.lt.u32 %p_t4, %r_tid, 4;",
        "    @!%p_t4 bra L_PRE_SYNC;",
        "    mul.wide.u32 %rd_tmp, %r_m, 16;",
        "    mul.wide.u32 %rd_off, %r_tid, 4;",
        "    add.u64 %rd_p, %rd_hl, %rd_tmp;",
        "    add.u64 %rd_p, %rd_p, %rd_off;",
        "    ld.global.f32 %f_z, [%rd_p];",
    ]
    lines.extend(_emit_sigmoid_f32("%f_sig", "%f_z", "%f_tmp"))
    lines.extend(
        [
            "    mov.u64 %rd_sm, smem_hpre;",
            "    add.u64 %rd_sm, %rd_sm, %rd_off;",
            "    st.shared.f32 [%rd_sm], %f_sig;",
            "    setp.ne.u64 %p_w_hpre, %rd_ho, 0;",
            "    setp.eq.u32 %p_y0, %r_by, 0;",
            "    and.pred %p_w_hpre, %p_w_hpre, %p_y0;",
            "    add.u64 %rd_p, %rd_ho, %rd_tmp;",
            "    add.u64 %rd_p, %rd_p, %rd_off;",
            "    @%p_w_hpre st.global.f32 [%rd_p], %f_sig;",
            "L_PRE_SYNC:",
            "    bar.sync 0;",
            "    ld.shared.f32 %hp0, [smem_hpre + 0];",
            "    ld.shared.f32 %hp1, [smem_hpre + 4];",
            "    ld.shared.f32 %hp2, [smem_hpre + 8];",
            "    ld.shared.f32 %hp3, [smem_hpre + 12];",
            "",
            f"    mul.wide.u32 %rd_sd, %r_d, {elem_bytes};",
            "    mul.wide.u32 %rd_tmp, %r_m, %r_d;",
            f"    mul.lo.u64 %rd_xim, %rd_tmp, {elem_bytes};",
            "    add.u64 %rd_xim, %rd_xi, %rd_xim;",
            f"    mul.lo.u64 %rd_xm, %rd_tmp, {4 * elem_bytes};",
            "    add.u64 %rd_xm, %rd_x, %rd_xm;",
            f"    shr.u32 %r_nunits, %r_d, {1 if use_vec2 else 0};",
            "    shl.b32 %r_u, %r_by, 8;",
            "    add.u32 %r_u, %r_u, %r_tid;",
            "    shl.b32 %r_stride_u, %r_gy, 8;",
            "L_LOOP:",
            "    setp.lt.u32 %p_u, %r_u, %r_nunits;",
            "    @!%p_u bra EXIT;",
            f"    mul.wide.u32 %rd_off, %r_u, {unit_bytes};",
            "    add.u64 %rd_p, %rd_xm, %rd_off;",
        ]
    )
    if use_vec2:
        for s in range(4):
            lines.append(f"    ld.global.b32 %b_x{s}, [%rd_p];")
            if s < 3:
                lines.append("    add.u64 %rd_p, %rd_p, %rd_sd;")
        # Low half
        for s in range(4):
            lines.append(f"    mov.b32 {{%h_lo, %h_hi}}, %b_x{s};")
            lines.append(f"    cvt.f32.bf16 %fx{s}, %h_lo;")
        lines.extend(
            [
                "    mul.f32 %fo_a, %hp0, %fx0;",
                "    fma.rn.f32 %fo_a, %hp1, %fx1, %fo_a;",
                "    fma.rn.f32 %fo_a, %hp2, %fx2, %fo_a;",
                "    fma.rn.f32 %fo_a, %hp3, %fx3, %fo_a;",
            ]
        )
        # High half
        for s in range(4):
            lines.append(f"    mov.b32 {{%h_lo, %h_hi}}, %b_x{s};")
            lines.append(f"    cvt.f32.bf16 %fx{s}, %h_hi;")
        lines.extend(
            [
                "    mul.f32 %fo_b, %hp0, %fx0;",
                "    fma.rn.f32 %fo_b, %hp1, %fx1, %fo_b;",
                "    fma.rn.f32 %fo_b, %hp2, %fx2, %fo_b;",
                "    fma.rn.f32 %fo_b, %hp3, %fx3, %fo_b;",
                "    cvt.rn.bf16.f32 %h_lo, %fo_a;",
                "    cvt.rn.bf16.f32 %h_hi, %fo_b;",
                "    mov.b32 %b_o, {%h_lo, %h_hi};",
                "    add.u64 %rd_p, %rd_xim, %rd_off;",
                "    st.global.b32 [%rd_p], %b_o;",
            ]
        )
    else:
        for s in range(4):
            lines.extend(_emit_load_elem(dt, "%rd_p", f"%fx{s}", "%h_lo"))
            if s < 3:
                lines.append("    add.u64 %rd_p, %rd_p, %rd_sd;")
        lines.extend(
            [
                "    mul.f32 %fo, %hp0, %fx0;",
                "    fma.rn.f32 %fo, %hp1, %fx1, %fo;",
                "    fma.rn.f32 %fo, %hp2, %fx2, %fo;",
                "    fma.rn.f32 %fo, %hp3, %fx3, %fo;",
                "    add.u64 %rd_p, %rd_xim, %rd_off;",
            ]
        )
        lines.extend(_emit_store_elem(dt, "%rd_p", "%fo", "%h_lo"))

    lines.extend(
        [
            "    add.u32 %r_u, %r_u, %r_stride_u;",
            "    bra L_LOOP;",
            "EXIT:",
            "    ret;",
            "}",
            "",
        ]
    )
    return kname, "\n".join(lines)


def mhc_pre_bwd_ptx(
    target: str,
    *,
    dt: str = "bfloat16",
    vec2: bool = True,
) -> tuple[str, str]:
    """Generate pure-PTX 8.8/9.5 analytic backward VJP for ``mhc_pre_fwd`` (with optional ``dx`` accumulate)."""
    use_vec2 = bool(vec2 and dt == "bfloat16")
    ver = ptx_version_for_target(target)
    kname = f"sleek_mhc_pre_bwd_{dt}_v{2 if use_vec2 else 1}"
    elem_bytes = 2 if dt == "bfloat16" else 4
    unit_bytes = 4 if use_vec2 else elem_bytes

    lines: list[str] = [
        f".version {ver}",
        f".target {target}",
        ".address_size 64",
        "",
        f".visible .entry {kname}(",
        "    .param .u64 p_dxin,",
        "    .param .u64 p_x,",
        "    .param .u64 p_hpre_logits,",
        "    .param .u64 p_dx,",
        "    .param .u64 p_dhpre_logits,",
        "    .param .u32 p_d,",
        "    .param .u32 p_acc_dx",
        ") {",
        "    .shared .align 16 .f32 smem_hpre[4];",
        "    .shared .align 16 .f32 smem_red[32];",
        "    .reg .pred %p_t4, %p_u, %p_acc, %p_l0;",
        "    .reg .b16 %h_lo, %h_hi, %h_o<4>;",
        "    .reg .b32 %b_x<4>, %b_dxi, %b_dx_old, %b_o;",
        "    .reg .u32 %r_tid, %r_m, %r_lane, %r_warp, %r_d, %r_nunits, %r_u, %r_acc, %r_idx;",
        "    .reg .u64 %rd_dxi, %rd_x, %rd_hl, %rd_dx, %rd_dhl, %rd_xm, %rd_dxm, %rd_dxim, %rd_sd, %rd_off, %rd_p, %rd_sm, %rd_tmp;",
        "    .reg .f32 %f_z, %f_tmp, %f_sig, %f_shfl, %f_dxi, %f_dx_old, %f_dx_new, %f_one_m;",
        "    .reg .f32 %hp<4>, %fx<4>, %acc<4>;",
        "",
        "    mov.u32 %r_tid, %tid.x;",
        "    mov.u32 %r_m, %ctaid.x;",
        "    and.b32 %r_lane, %r_tid, 31;",
        "    shr.u32 %r_warp, %r_tid, 5;",
        "    ld.param.u32 %r_d, [p_d];",
        "    ld.param.u32 %r_acc, [p_acc_dx];",
        "    setp.ne.u32 %p_acc, %r_acc, 0;",
        "    ld.param.u64 %rd_dxi, [p_dxin];",
        "    ld.param.u64 %rd_x, [p_x];",
        "    ld.param.u64 %rd_hl, [p_hpre_logits];",
        "    ld.param.u64 %rd_dx, [p_dx];",
        "    ld.param.u64 %rd_dhl, [p_dhpre_logits];",
        "",
        "    setp.lt.u32 %p_t4, %r_tid, 4;",
        "    @!%p_t4 bra L_SYNC1;",
        "    mul.wide.u32 %rd_tmp, %r_m, 16;",
        "    mul.wide.u32 %rd_off, %r_tid, 4;",
        "    add.u64 %rd_p, %rd_hl, %rd_tmp;",
        "    add.u64 %rd_p, %rd_p, %rd_off;",
        "    ld.global.f32 %f_z, [%rd_p];",
    ]
    lines.extend(_emit_sigmoid_f32("%f_sig", "%f_z", "%f_tmp"))
    lines.extend(
        [
            "    mov.u64 %rd_sm, smem_hpre;",
            "    add.u64 %rd_sm, %rd_sm, %rd_off;",
            "    st.shared.f32 [%rd_sm], %f_sig;",
            "L_SYNC1:",
            "    bar.sync 0;",
            "    ld.shared.f32 %hp0, [smem_hpre + 0];",
            "    ld.shared.f32 %hp1, [smem_hpre + 4];",
            "    ld.shared.f32 %hp2, [smem_hpre + 8];",
            "    ld.shared.f32 %hp3, [smem_hpre + 12];",
            f"    mov.f32 %acc0, {_ZERO_HEX};",
            f"    mov.f32 %acc1, {_ZERO_HEX};",
            f"    mov.f32 %acc2, {_ZERO_HEX};",
            f"    mov.f32 %acc3, {_ZERO_HEX};",
            "",
            f"    mul.wide.u32 %rd_sd, %r_d, {elem_bytes};",
            "    mul.wide.u32 %rd_tmp, %r_m, %r_d;",
            f"    mul.lo.u64 %rd_dxim, %rd_tmp, {elem_bytes};",
            "    add.u64 %rd_dxim, %rd_dxi, %rd_dxim;",
            f"    mul.lo.u64 %rd_xm, %rd_tmp, {4 * elem_bytes};",
            "    add.u64 %rd_xm, %rd_x, %rd_xm;",
            f"    mul.lo.u64 %rd_dxm, %rd_tmp, {4 * elem_bytes};",
            "    add.u64 %rd_dxm, %rd_dx, %rd_dxm;",
            f"    shr.u32 %r_nunits, %r_d, {1 if use_vec2 else 0};",
            "    mov.u32 %r_u, %r_tid;",
            "L_LOOP:",
            "    setp.lt.u32 %p_u, %r_u, %r_nunits;",
            "    @!%p_u bra L_REDUCE;",
            f"    mul.wide.u32 %rd_off, %r_u, {unit_bytes};",
        ]
    )
    if use_vec2:
        lines.extend(
            [
                "    add.u64 %rd_p, %rd_dxim, %rd_off;",
                "    ld.global.b32 %b_dxi, [%rd_p];",
                "    add.u64 %rd_p, %rd_xm, %rd_off;",
            ]
        )
        for s in range(4):
            lines.append(f"    ld.global.b32 %b_x{s}, [%rd_p];")
            if s < 3:
                lines.append("    add.u64 %rd_p, %rd_p, %rd_sd;")
        # Process low half -> accumulate + store low bf16 in %h_o{s}
        lines.extend(
            [
                "    mov.b32 {%h_lo, %h_hi}, %b_dxi;",
                "    cvt.f32.bf16 %f_dxi, %h_lo;",
            ]
        )
        for s in range(4):
            lines.extend(
                [
                    f"    mov.b32 {{%h_lo, %h_hi}}, %b_x{s};",
                    f"    cvt.f32.bf16 %fx{s}, %h_lo;",
                    f"    fma.rn.f32 %acc{s}, %f_dxi, %fx{s}, %acc{s};",
                ]
            )
        lines.append("    add.u64 %rd_p, %rd_dxm, %rd_off;")
        for s in range(4):
            lines.extend(
                [
                    f"    mul.f32 %f_dx_new, %hp{s}, %f_dxi;",
                    "    mov.b32 %b_dx_old, 0;",
                    "    @%p_acc ld.global.b32 %b_dx_old, [%rd_p];",
                    "    mov.b32 {%h_lo, %h_hi}, %b_dx_old;",
                    "    cvt.f32.bf16 %f_dx_old, %h_lo;",
                    "    @%p_acc add.f32 %f_dx_new, %f_dx_new, %f_dx_old;",
                    f"    cvt.rn.bf16.f32 %h_o{s}, %f_dx_new;",
                    # Save high half of existing dx if accumulating? Reload cleanly below in high pass!
                ]
            )
            if s < 3:
                lines.append("    add.u64 %rd_p, %rd_p, %rd_sd;")
        # High half
        lines.extend(
            [
                "    mov.b32 {%h_lo, %h_hi}, %b_dxi;",
                "    cvt.f32.bf16 %f_dxi, %h_hi;",
            ]
        )
        for s in range(4):
            lines.extend(
                [
                    f"    mov.b32 {{%h_lo, %h_hi}}, %b_x{s};",
                    f"    cvt.f32.bf16 %fx{s}, %h_hi;",
                    f"    fma.rn.f32 %acc{s}, %f_dxi, %fx{s}, %acc{s};",
                ]
            )
        lines.append("    add.u64 %rd_p, %rd_dxm, %rd_off;")
        for s in range(4):
            lines.extend(
                [
                    f"    mul.f32 %f_dx_new, %hp{s}, %f_dxi;",
                    "    mov.b32 %b_dx_old, 0;",
                    "    @%p_acc ld.global.b32 %b_dx_old, [%rd_p];",
                    "    mov.b32 {%h_lo, %h_hi}, %b_dx_old;",
                    "    cvt.f32.bf16 %f_dx_old, %h_hi;",
                    "    @%p_acc add.f32 %f_dx_new, %f_dx_new, %f_dx_old;",
                    "    cvt.rn.bf16.f32 %h_hi, %f_dx_new;",
                    f"    mov.b32 %b_o, {{%h_o{s}, %h_hi}};",
                    "    st.global.b32 [%rd_p], %b_o;",
                ]
            )
            if s < 3:
                lines.append("    add.u64 %rd_p, %rd_p, %rd_sd;")
    else:
        lines.append("    add.u64 %rd_p, %rd_dxim, %rd_off;")
        lines.extend(_emit_load_elem(dt, "%rd_p", "%f_dxi", "%h_lo"))
        lines.append("    add.u64 %rd_p, %rd_xm, %rd_off;")
        for s in range(4):
            lines.extend(_emit_load_elem(dt, "%rd_p", f"%fx{s}", "%h_lo"))
            lines.append(f"    fma.rn.f32 %acc{s}, %f_dxi, %fx{s}, %acc{s};")
            if s < 3:
                lines.append("    add.u64 %rd_p, %rd_p, %rd_sd;")
        lines.append("    add.u64 %rd_p, %rd_dxm, %rd_off;")
        for s in range(4):
            lines.append(f"    mul.f32 %f_dx_new, %hp{s}, %f_dxi;")
            lines.append(f"    mov.f32 %f_dx_old, {_ZERO_HEX};")
            if dt == "bfloat16":
                lines.extend(
                    [
                        "    @%p_acc ld.global.u16 %h_lo, [%rd_p];",
                        "    @%p_acc cvt.f32.bf16 %f_dx_old, %h_lo;",
                    ]
                )
            else:
                lines.append("    @%p_acc ld.global.f32 %f_dx_old, [%rd_p];")
            lines.append("    @%p_acc add.f32 %f_dx_new, %f_dx_new, %f_dx_old;")
            lines.extend(_emit_store_elem(dt, "%rd_p", "%f_dx_new", "%h_lo"))
            if s < 3:
                lines.append("    add.u64 %rd_p, %rd_p, %rd_sd;")

    lines.extend(
        [
            "    add.u32 %r_u, %r_u, 256;",
            "    bra L_LOOP;",
            "L_REDUCE:",
            "    setp.eq.u32 %p_l0, %r_lane, 0;",
        ]
    )
    for s in range(4):
        for off in (16, 8, 4, 2, 1):
            lines.append(f"    shfl.sync.bfly.b32 %f_shfl, %acc{s}, {off}, 31, 0xffffffff;")
            lines.append(f"    add.f32 %acc{s}, %acc{s}, %f_shfl;")
        lines.extend(
            [
                "    shl.b32 %r_idx, %r_warp, 2;",
                f"    add.u32 %r_idx, %r_idx, {s};",
                "    mul.wide.u32 %rd_off, %r_idx, 4;",
                "    mov.u64 %rd_sm, smem_red;",
                "    add.u64 %rd_sm, %rd_sm, %rd_off;",
                f"    @%p_l0 st.shared.f32 [%rd_sm], %acc{s};",
            ]
        )
    lines.extend(
        [
            "    bar.sync 0;",
            "    @!%p_t4 bra EXIT;",
            f"    mov.f32 %f_z, {_ZERO_HEX};",
        ]
    )
    for w in range(8):
        lines.extend(
            [
                f"    add.u32 %r_idx, %r_tid, {w * 4};",
                "    mul.wide.u32 %rd_off, %r_idx, 4;",
                "    mov.u64 %rd_sm, smem_red;",
                "    add.u64 %rd_sm, %rd_sm, %rd_off;",
                "    ld.shared.f32 %f_tmp, [%rd_sm];",
                "    add.f32 %f_z, %f_z, %f_tmp;",
            ]
        )
    lines.extend(
        [
            "    mul.wide.u32 %rd_off, %r_tid, 4;",
            "    mov.u64 %rd_sm, smem_hpre;",
            "    add.u64 %rd_sm, %rd_sm, %rd_off;",
            "    ld.shared.f32 %f_sig, [%rd_sm];",
            f"    sub.f32 %f_one_m, {_ONE_HEX}, %f_sig;",
            "    mul.f32 %f_tmp, %f_sig, %f_one_m;",
            "    mul.f32 %f_z, %f_z, %f_tmp;",
            "    mul.wide.u32 %rd_tmp, %r_m, 16;",
            "    add.u64 %rd_p, %rd_dhl, %rd_tmp;",
            "    add.u64 %rd_p, %rd_p, %rd_off;",
            "    st.global.f32 [%rd_p], %f_z;",
            "EXIT:",
            "    ret;",
            "}",
            "",
        ]
    )
    return kname, "\n".join(lines)


# ---------------------------------------------------------------------------
# Shared Stream-Mix Body for Forward & Backward Post+Res Kernels
# ---------------------------------------------------------------------------


def _emit_post_res_fwd_body(dt: str, use_vec2: bool) -> list[str]:
    """Emit the 256-thread coalesced stream-mix body ``x_out = H_res @ x + H_post^T @ y``."""
    elem_bytes = 2 if dt == "bfloat16" else 4
    unit_bytes = 4 if use_vec2 else elem_bytes
    lines: list[str] = ["    bar.sync 0;"]
    for i in range(4):
        for j in range(4):
            lines.append(f"    ld.shared.f32 %h{i}{j}, [smem_H + {(i * 4 + j) * 4}];")
    for i in range(4):
        lines.append(f"    ld.shared.f32 %hp{i}, [smem_hp + {i * 4}];")
    lines.extend(
        [
            f"    mul.wide.u32 %rd_sd, %r_d, {elem_bytes};",
            "    mul.wide.u32 %rd_tmp, %r_m, %r_d;",
            f"    mul.lo.u64 %rd_ym, %rd_tmp, {elem_bytes};",
            "    add.u64 %rd_ym, %rd_y, %rd_ym;",
            f"    mul.lo.u64 %rd_xm, %rd_tmp, {4 * elem_bytes};",
            "    add.u64 %rd_xm, %rd_x, %rd_xm;",
            f"    mul.lo.u64 %rd_om, %rd_tmp, {4 * elem_bytes};",
            "    add.u64 %rd_om, %rd_out, %rd_om;",
            f"    shr.u32 %r_nunits, %r_d, {1 if use_vec2 else 0};",
            "    shl.b32 %r_u, %r_by, 8;",
            "    add.u32 %r_u, %r_u, %r_tid;",
            "    shl.b32 %r_stride_u, %r_gy, 8;",
            "L_MIX_LOOP:",
            "    setp.lt.u32 %p_u, %r_u, %r_nunits;",
            "    @!%p_u bra EXIT;",
            f"    mul.wide.u32 %rd_off, %r_u, {unit_bytes};",
        ]
    )
    if use_vec2:
        lines.extend(
            [
                "    add.u64 %rd_p, %rd_ym, %rd_off;",
                "    ld.global.b32 %b_y, [%rd_p];",
                "    add.u64 %rd_p, %rd_xm, %rd_off;",
            ]
        )
        for j in range(4):
            lines.append(f"    ld.global.b32 %b_x{j}, [%rd_p];")
            if j < 3:
                lines.append("    add.u64 %rd_p, %rd_p, %rd_sd;")
        # Low half
        lines.extend(
            [
                "    mov.b32 {%h_lo, %h_hi}, %b_y;",
                "    cvt.f32.bf16 %fy, %h_lo;",
            ]
        )
        for j in range(4):
            lines.append(f"    mov.b32 {{%h_lo, %h_hi}}, %b_x{j};")
            lines.append(f"    cvt.f32.bf16 %fx{j}, %h_lo;")
        for i in range(4):
            lines.extend(
                [
                    f"    mul.f32 %fo{i}, %hp{i}, %fy;",
                    f"    fma.rn.f32 %fo{i}, %h{i}0, %fx0, %fo{i};",
                    f"    fma.rn.f32 %fo{i}, %h{i}1, %fx1, %fo{i};",
                    f"    fma.rn.f32 %fo{i}, %h{i}2, %fx2, %fo{i};",
                    f"    fma.rn.f32 %fo{i}, %h{i}3, %fx3, %fo{i};",
                    f"    cvt.rn.bf16.f32 %h_o{i}, %fo{i};",
                ]
            )
        # High half
        lines.extend(
            [
                "    mov.b32 {%h_lo, %h_hi}, %b_y;",
                "    cvt.f32.bf16 %fy, %h_hi;",
            ]
        )
        for j in range(4):
            lines.append(f"    mov.b32 {{%h_lo, %h_hi}}, %b_x{j};")
            lines.append(f"    cvt.f32.bf16 %fx{j}, %h_hi;")
        lines.append("    add.u64 %rd_p, %rd_om, %rd_off;")
        for i in range(4):
            lines.extend(
                [
                    f"    mul.f32 %fo{i}, %hp{i}, %fy;",
                    f"    fma.rn.f32 %fo{i}, %h{i}0, %fx0, %fo{i};",
                    f"    fma.rn.f32 %fo{i}, %h{i}1, %fx1, %fo{i};",
                    f"    fma.rn.f32 %fo{i}, %h{i}2, %fx2, %fo{i};",
                    f"    fma.rn.f32 %fo{i}, %h{i}3, %fx3, %fo{i};",
                    "    cvt.rn.bf16.f32 %h_hi, %fo" + str(i) + ";",
                    f"    mov.b32 %b_o, {{%h_o{i}, %h_hi}};",
                    "    st.global.b32 [%rd_p], %b_o;",
                ]
            )
            if i < 3:
                lines.append("    add.u64 %rd_p, %rd_p, %rd_sd;")
    else:
        lines.append("    add.u64 %rd_p, %rd_ym, %rd_off;")
        lines.extend(_emit_load_elem(dt, "%rd_p", "%fy", "%h_lo"))
        lines.append("    add.u64 %rd_p, %rd_xm, %rd_off;")
        for j in range(4):
            lines.extend(_emit_load_elem(dt, "%rd_p", f"%fx{j}", "%h_lo"))
            if j < 3:
                lines.append("    add.u64 %rd_p, %rd_p, %rd_sd;")
        lines.append("    add.u64 %rd_p, %rd_om, %rd_off;")
        for i in range(4):
            lines.extend(
                [
                    f"    mul.f32 %fo{i}, %hp{i}, %fy;",
                    f"    fma.rn.f32 %fo{i}, %h{i}0, %fx0, %fo{i};",
                    f"    fma.rn.f32 %fo{i}, %h{i}1, %fx1, %fo{i};",
                    f"    fma.rn.f32 %fo{i}, %h{i}2, %fx2, %fo{i};",
                    f"    fma.rn.f32 %fo{i}, %h{i}3, %fx3, %fo{i};",
                ]
            )
            lines.extend(_emit_store_elem(dt, "%rd_p", f"%fo{i}", "%h_lo"))
            if i < 3:
                lines.append("    add.u64 %rd_p, %rd_p, %rd_sd;")

    lines.extend(
        [
            "    add.u32 %r_u, %r_u, %r_stride_u;",
            "    bra L_MIX_LOOP;",
            "EXIT:",
            "    ret;",
        ]
    )
    return lines


def _emit_post_res_bwd_phase2(dt: str, use_vec2: bool) -> list[str]:
    """Emit Phase 2 of backward: compute ``dx``, ``dy``, and CTA-reduce ``dH_res[16]`` + ``dH_post[4]``."""
    elem_bytes = 2 if dt == "bfloat16" else 4
    unit_bytes = 4 if use_vec2 else elem_bytes
    acc_regs = [f"%adh{i}{j}" for i in range(4) for j in range(4)] + [f"%adp{i}" for i in range(4)]

    lines: list[str] = ["    bar.sync 0;"]
    for i in range(4):
        for j in range(4):
            lines.append(f"    ld.shared.f32 %h{i}{j}, [smem_H + {(i * 4 + j) * 4}];")
    for i in range(4):
        lines.append(f"    ld.shared.f32 %hp{i}, [smem_hp + {i * 4}];")
    for reg in acc_regs:
        lines.append(f"    mov.f32 {reg}, {_ZERO_HEX};")

    lines.extend(
        [
            f"    mul.wide.u32 %rd_sd, %r_d, {elem_bytes};",
            "    mul.wide.u32 %rd_tmp, %r_m, %r_d;",
            f"    mul.lo.u64 %rd_ym, %rd_tmp, {elem_bytes};",
            "    add.u64 %rd_ym, %rd_y, %rd_ym;",
            f"    mul.lo.u64 %rd_dym, %rd_tmp, {elem_bytes};",
            "    add.u64 %rd_dym, %rd_dy, %rd_dym;",
            f"    mul.lo.u64 %rd_xm, %rd_tmp, {4 * elem_bytes};",
            "    add.u64 %rd_xm, %rd_x, %rd_xm;",
            f"    mul.lo.u64 %rd_dom, %rd_tmp, {4 * elem_bytes};",
            "    add.u64 %rd_dom, %rd_do, %rd_dom;",
            f"    mul.lo.u64 %rd_dxm, %rd_tmp, {4 * elem_bytes};",
            "    add.u64 %rd_dxm, %rd_dx, %rd_dxm;",
            f"    shr.u32 %r_nunits, %r_d, {1 if use_vec2 else 0};",
            "    mov.u32 %r_u, %r_tid;",
            "L_BWD_LOOP:",
            "    setp.lt.u32 %p_u, %r_u, %r_nunits;",
            "    @!%p_u bra L_BWD_REDUCE;",
            f"    mul.wide.u32 %rd_off, %r_u, {unit_bytes};",
        ]
    )

    if use_vec2:
        lines.extend(
            [
                "    add.u64 %rd_p, %rd_ym, %rd_off;",
                "    ld.global.b32 %b_y, [%rd_p];",
                "    add.u64 %rd_p, %rd_xm, %rd_off;",
            ]
        )
        for j in range(4):
            lines.append(f"    ld.global.b32 %b_x{j}, [%rd_p];")
            if j < 3:
                lines.append("    add.u64 %rd_p, %rd_p, %rd_sd;")
        lines.append("    add.u64 %rd_p, %rd_dom, %rd_off;")
        for i in range(4):
            lines.append(f"    ld.global.b32 %b_do{i}, [%rd_p];")
            if i < 3:
                lines.append("    add.u64 %rd_p, %rd_p, %rd_sd;")

        # --- Low half ---
        lines.extend(
            [
                "    mov.b32 {%h_lo, %h_hi}, %b_y;",
                "    cvt.f32.bf16 %fy, %h_lo;",
            ]
        )
        for j in range(4):
            lines.append(f"    mov.b32 {{%h_lo, %h_hi}}, %b_x{j};")
            lines.append(f"    cvt.f32.bf16 %fx{j}, %h_lo;")
        for i in range(4):
            lines.append(f"    mov.b32 {{%h_lo, %h_hi}}, %b_do{i};")
            lines.append(f"    cvt.f32.bf16 %fdo{i}, %h_lo;")
        for j in range(4):
            lines.extend(
                [
                    f"    mul.f32 %fdx, %h0{j}, %fdo0;",
                    f"    fma.rn.f32 %fdx, %h1{j}, %fdo1, %fdx;",
                    f"    fma.rn.f32 %fdx, %h2{j}, %fdo2, %fdx;",
                    f"    fma.rn.f32 %fdx, %h3{j}, %fdo3, %fdx;",
                    f"    cvt.rn.bf16.f32 %h_dx{j}, %fdx;",
                ]
            )
        lines.extend(
            [
                "    mul.f32 %fdy, %hp0, %fdo0;",
                "    fma.rn.f32 %fdy, %hp1, %fdo1, %fdy;",
                "    fma.rn.f32 %fdy, %hp2, %fdo2, %fdy;",
                "    fma.rn.f32 %fdy, %hp3, %fdo3, %fdy;",
                "    cvt.rn.bf16.f32 %h_dy, %fdy;",
            ]
        )
        for i in range(4):
            lines.append(f"    fma.rn.f32 %adp{i}, %fdo{i}, %fy, %adp{i};")
            for j in range(4):
                lines.append(f"    fma.rn.f32 %adh{i}{j}, %fdo{i}, %fx{j}, %adh{i}{j};")

        # --- High half ---
        lines.extend(
            [
                "    mov.b32 {%h_lo, %h_hi}, %b_y;",
                "    cvt.f32.bf16 %fy, %h_hi;",
            ]
        )
        for j in range(4):
            lines.append(f"    mov.b32 {{%h_lo, %h_hi}}, %b_x{j};")
            lines.append(f"    cvt.f32.bf16 %fx{j}, %h_hi;")
        for i in range(4):
            lines.append(f"    mov.b32 {{%h_lo, %h_hi}}, %b_do{i};")
            lines.append(f"    cvt.f32.bf16 %fdo{i}, %h_hi;")
        lines.append("    add.u64 %rd_p, %rd_dxm, %rd_off;")
        for j in range(4):
            lines.extend(
                [
                    f"    mul.f32 %fdx, %h0{j}, %fdo0;",
                    f"    fma.rn.f32 %fdx, %h1{j}, %fdo1, %fdx;",
                    f"    fma.rn.f32 %fdx, %h2{j}, %fdo2, %fdx;",
                    f"    fma.rn.f32 %fdx, %h3{j}, %fdo3, %fdx;",
                    "    cvt.rn.bf16.f32 %h_hi, %fdx;",
                    f"    mov.b32 %b_o, {{%h_dx{j}, %h_hi}};",
                    "    st.global.b32 [%rd_p], %b_o;",
                ]
            )
            if j < 3:
                lines.append("    add.u64 %rd_p, %rd_p, %rd_sd;")
        lines.extend(
            [
                "    mul.f32 %fdy, %hp0, %fdo0;",
                "    fma.rn.f32 %fdy, %hp1, %fdo1, %fdy;",
                "    fma.rn.f32 %fdy, %hp2, %fdo2, %fdy;",
                "    fma.rn.f32 %fdy, %hp3, %fdo3, %fdy;",
                "    cvt.rn.bf16.f32 %h_hi, %fdy;",
                "    mov.b32 %b_o, {%h_dy, %h_hi};",
                "    add.u64 %rd_p, %rd_dym, %rd_off;",
                "    st.global.b32 [%rd_p], %b_o;",
            ]
        )
        for i in range(4):
            lines.append(f"    fma.rn.f32 %adp{i}, %fdo{i}, %fy, %adp{i};")
            for j in range(4):
                lines.append(f"    fma.rn.f32 %adh{i}{j}, %fdo{i}, %fx{j}, %adh{i}{j};")
    else:
        lines.append("    add.u64 %rd_p, %rd_ym, %rd_off;")
        lines.extend(_emit_load_elem(dt, "%rd_p", "%fy", "%h_lo"))
        lines.append("    add.u64 %rd_p, %rd_xm, %rd_off;")
        for j in range(4):
            lines.extend(_emit_load_elem(dt, "%rd_p", f"%fx{j}", "%h_lo"))
            if j < 3:
                lines.append("    add.u64 %rd_p, %rd_p, %rd_sd;")
        lines.append("    add.u64 %rd_p, %rd_dom, %rd_off;")
        for i in range(4):
            lines.extend(_emit_load_elem(dt, "%rd_p", f"%fdo{i}", "%h_lo"))
            if i < 3:
                lines.append("    add.u64 %rd_p, %rd_p, %rd_sd;")
        lines.append("    add.u64 %rd_p, %rd_dxm, %rd_off;")
        for j in range(4):
            lines.extend(
                [
                    f"    mul.f32 %fdx, %h0{j}, %fdo0;",
                    f"    fma.rn.f32 %fdx, %h1{j}, %fdo1, %fdx;",
                    f"    fma.rn.f32 %fdx, %h2{j}, %fdo2, %fdx;",
                    f"    fma.rn.f32 %fdx, %h3{j}, %fdo3, %fdx;",
                ]
            )
            lines.extend(_emit_store_elem(dt, "%rd_p", "%fdx", "%h_lo"))
            if j < 3:
                lines.append("    add.u64 %rd_p, %rd_p, %rd_sd;")
        lines.extend(
            [
                "    mul.f32 %fdy, %hp0, %fdo0;",
                "    fma.rn.f32 %fdy, %hp1, %fdo1, %fdy;",
                "    fma.rn.f32 %fdy, %hp2, %fdo2, %fdy;",
                "    fma.rn.f32 %fdy, %hp3, %fdo3, %fdy;",
                "    add.u64 %rd_p, %rd_dym, %rd_off;",
            ]
        )
        lines.extend(_emit_store_elem(dt, "%rd_p", "%fdy", "%h_lo"))
        for i in range(4):
            lines.append(f"    fma.rn.f32 %adp{i}, %fdo{i}, %fy, %adp{i};")
            for j in range(4):
                lines.append(f"    fma.rn.f32 %adh{i}{j}, %fdo{i}, %fx{j}, %adh{i}{j};")

    lines.extend(
        [
            "    add.u32 %r_u, %r_u, 256;",
            "    bra L_BWD_LOOP;",
            "L_BWD_REDUCE:",
        ]
    )
    lines.extend(_emit_warp_reduce_to_smem_20(acc_regs))
    lines.append("    bar.sync 0;")
    return lines


def _emit_warp0_hpost_grad_store() -> list[str]:
    """Warp 0 lanes ``0..3`` compute ``dh_post_logits[m, i] = dH_post[i] * hp[i] * (1 - 0.5 * hp[i])``."""
    return [
        "    // Pull dH_post[0..3] from lanes 16..19 via shfl.sync.idx (all 32 lanes execute uniformly)",
        "    add.u32 %r_idx, %r_lane, 16;",
        "    and.b32 %r_idx, %r_idx, 31;",
        "    shfl.sync.idx.b32 %f_dhp, %f_dh, %r_idx, 31, 0xffffffff;",
        "    setp.lt.u32 %p_l4, %r_lane, 4;",
        "    @!%p_l4 bra L_AFTER_HPOST_GRAD;",
        "    mul.wide.u32 %rd_off, %r_lane, 4;",
        "    mov.u64 %rd_sm, smem_hp;",
        "    add.u64 %rd_sm, %rd_sm, %rd_off;",
        "    ld.shared.f32 %f_tmp, [%rd_sm];",
        f"    mul.f32 %f_half_hp, %f_tmp, {_HALF_HEX};",
        f"    sub.f32 %f_half_hp, {_ONE_HEX}, %f_half_hp;",
        "    mul.f32 %f_tmp, %f_tmp, %f_half_hp;",
        "    mul.f32 %f_dhp, %f_dhp, %f_tmp;",
        "    mul.wide.u32 %rd_tmp, %r_m, 16;",
        "    add.u64 %rd_p, %rd_dhp_out, %rd_tmp;",
        "    add.u64 %rd_p, %rd_p, %rd_off;",
        "    st.global.f32 [%rd_p], %f_dhp;",
        "L_AFTER_HPOST_GRAD:",
    ]


# ---------------------------------------------------------------------------
# Kernel 5 & 6: DeepSeek mHC Fused Forward & Analytic Backward (Sinkhorn t_max=20)
# ---------------------------------------------------------------------------


def mhc_post_res_fwd_ptx(
    target: str,
    *,
    dt: str = "bfloat16",
    num_iters: int = DEFAULT_SINKHORN_ITERS,
    vec2: bool = True,
) -> tuple[str, str]:
    """Generate pure-PTX 8.8/9.5 DeepSeek mHC fused Sinkhorn + stream-mix forward kernel."""
    use_vec2 = bool(vec2 and dt == "bfloat16")
    ver = ptx_version_for_target(target)
    kname = f"sleek_mhc_post_res_fwd_{dt}_t{num_iters}_v{2 if use_vec2 else 1}"

    lines: list[str] = [
        f".version {ver}",
        f".target {target}",
        ".address_size 64",
        "",
        f".visible .entry {kname}(",
        "    .param .u64 p_x,",
        "    .param .u64 p_y,",
        "    .param .u64 p_hres_logits,",
        "    .param .u64 p_hpost_logits,",
        "    .param .u64 p_out,",
        "    .param .u64 p_hres_out,",
        "    .param .u32 p_d",
        ") {",
        "    .shared .align 16 .f32 smem_H[16];",
        "    .shared .align 16 .f32 smem_hp[4];",
        "    .reg .pred %p_w0, %p_l16, %p_l4, %p_t, %p_u, %p_w_hres, %p_y0;",
        "    .reg .b16 %h_lo, %h_hi, %h_o<4>;",
        "    .reg .b32 %b_x<4>, %b_y, %b_o;",
        "    .reg .u32 %r_tid, %r_m, %r_by, %r_gy, %r_lane, %r_warp, %r_d, %r_nunits, %r_u, %r_stride_u, %r_t;",
        "    .reg .u64 %rd_x, %rd_y, %rd_z, %rd_hpl, %rd_out, %rd_hro;",
        "    .reg .u64 %rd_z_m, %rd_xm, %rd_ym, %rd_om, %rd_sd, %rd_off, %rd_p, %rd_sm, %rd_tmp;",
        "    .reg .f32 %f_z, %f_max, %f_shfl, %f_tmp, %f_m0, %f_m, %f_rs, %f_r, %f_cs, %f_sig;",
        "    .reg .f32 %h00, %h01, %h02, %h03, %h10, %h11, %h12, %h13;",
        "    .reg .f32 %h20, %h21, %h22, %h23, %h30, %h31, %h32, %h33;",
        "    .reg .f32 %hp<4>, %fx<4>, %fy, %fo<4>;",
        "",
        "    mov.u32 %r_tid, %tid.x;",
        "    mov.u32 %r_m, %ctaid.x;",
        "    mov.u32 %r_by, %ctaid.y;",
        "    mov.u32 %r_gy, %nctaid.y;",
        "    and.b32 %r_lane, %r_tid, 31;",
        "    shr.u32 %r_warp, %r_tid, 5;",
        "    ld.param.u32 %r_d, [p_d];",
        "    ld.param.u64 %rd_x, [p_x];",
        "    ld.param.u64 %rd_y, [p_y];",
        "    ld.param.u64 %rd_z, [p_hres_logits];",
        "    ld.param.u64 %rd_hpl, [p_hpost_logits];",
        "    ld.param.u64 %rd_out, [p_out];",
        "    ld.param.u64 %rd_hro, [p_hres_out];",
        "",
        "    // Phase 1: Warp 0 computes 20-step Sinkhorn-Knopp H_res + H_post = 2*sigmoid in registers",
        "    setp.eq.u32 %p_w0, %r_warp, 0;",
        "    @!%p_w0 bra L_AFTER_PROJ;",
        "    mul.wide.u32 %rd_tmp, %r_m, 64;",
        "    add.u64 %rd_z_m, %rd_z, %rd_tmp;",
    ]
    lines.extend(_emit_warp_sinkhorn_fwd(num_iters=num_iters, save_checkpoint=False, label_prefix="SKF"))
    lines.extend(
        [
            "    mul.wide.u32 %rd_off, %r_lane, 4;",
            "    mov.u64 %rd_sm, smem_H;",
            "    add.u64 %rd_sm, %rd_sm, %rd_off;",
            "    @%p_l16 st.shared.f32 [%rd_sm], %f_m;",
            "    setp.ne.u64 %p_w_hres, %rd_hro, 0;",
            "    setp.eq.u32 %p_y0, %r_by, 0;",
            "    and.pred %p_w_hres, %p_w_hres, %p_y0;",
            "    and.pred %p_w_hres, %p_w_hres, %p_l16;",
            "    mul.wide.u32 %rd_tmp, %r_m, 64;",
            "    add.u64 %rd_p, %rd_hro, %rd_tmp;",
            "    add.u64 %rd_p, %rd_p, %rd_off;",
            "    @%p_w_hres st.global.f32 [%rd_p], %f_m;",
            "",
            "    // Lanes 0..3 compute H_post = 2 * sigmoid(h_post_logits)",
            "    setp.lt.u32 %p_l4, %r_lane, 4;",
            "    @!%p_l4 bra L_AFTER_PROJ;",
            "    mul.wide.u32 %rd_tmp, %r_m, 16;",
            "    add.u64 %rd_p, %rd_hpl, %rd_tmp;",
            "    add.u64 %rd_p, %rd_p, %rd_off;",
            "    ld.global.f32 %f_z, [%rd_p];",
        ]
    )
    lines.extend(_emit_sigmoid_f32("%f_sig", "%f_z", "%f_tmp"))
    lines.extend(
        [
            f"    mul.f32 %f_sig, %f_sig, {_TWO_HEX};",
            "    mov.u64 %rd_sm, smem_hp;",
            "    add.u64 %rd_sm, %rd_sm, %rd_off;",
            "    st.shared.f32 [%rd_sm], %f_sig;",
            "L_AFTER_PROJ:",
        ]
    )
    lines.extend(_emit_post_res_fwd_body(dt, use_vec2))
    lines.extend(["}", ""])
    return kname, "\n".join(lines)


def mhc_post_res_bwd_ptx(
    target: str,
    *,
    dt: str = "bfloat16",
    num_iters: int = DEFAULT_SINKHORN_ITERS,
    vec2: bool = True,
) -> tuple[str, str]:
    """Generate pure-PTX 8.8/9.5 DeepSeek mHC analytic backward VJP (exact ``t_max``-step Sinkhorn adjoint)."""
    use_vec2 = bool(vec2 and dt == "bfloat16")
    ver = ptx_version_for_target(target)
    kname = f"sleek_mhc_post_res_bwd_{dt}_t{num_iters}_v{2 if use_vec2 else 1}"

    lines: list[str] = [
        f".version {ver}",
        f".target {target}",
        ".address_size 64",
        "",
        f".visible .entry {kname}(",
        "    .param .u64 p_do,",
        "    .param .u64 p_x,",
        "    .param .u64 p_y,",
        "    .param .u64 p_hres_logits,",
        "    .param .u64 p_hpost_logits,",
        "    .param .u64 p_dx,",
        "    .param .u64 p_dy,",
        "    .param .u64 p_dhres_logits,",
        "    .param .u64 p_dhpost_logits,",
        "    .param .u32 p_d",
        ") {",
        "    .shared .align 16 .f32 smem_H[16];",
        "    .shared .align 16 .f32 smem_hp[4];",
        "    .shared .align 16 .f32 smem_M0[16];",
        f"    .shared .align 16 .f32 smem_R[{num_iters * 16}];",
        f"    .shared .align 16 .f32 smem_M[{num_iters * 16}];",
        f"    .shared .align 16 .f32 smem_r[{num_iters * 4}];",
        f"    .shared .align 16 .f32 smem_c[{num_iters * 4}];",
        "    .shared .align 16 .f32 smem_red[256];",
        "    .reg .pred %p_w0, %p_l16, %p_l20, %p_l4, %p_l0, %p_col0, %p_row0, %p_t, %p_u;",
        "    .reg .b16 %h_lo, %h_hi, %h_dx<4>, %h_dy;",
        "    .reg .b32 %b_x<4>, %b_do<4>, %b_y, %b_o;",
        "    .reg .u32 %r_tid, %r_m, %r_lane, %r_warp, %r_d, %r_nunits, %r_u, %r_t;",
        "    .reg .u32 %r_row, %r_col, %r_idx, %r_idx2, %r_wbase;",
        "    .reg .u64 %rd_do, %rd_x, %rd_y, %rd_z, %rd_hpl, %rd_dx, %rd_dy, %rd_dz_out, %rd_dhp_out;",
        "    .reg .u64 %rd_z_m, %rd_xm, %rd_dom, %rd_dxm, %rd_ym, %rd_dym, %rd_sd, %rd_off, %rd_p, %rd_sm, %rd_tmp;",
        "    .reg .f32 %f_z, %f_max, %f_shfl, %f_tmp, %f_m0, %f_m, %f_rs, %f_r, %f_cs, %f_sig;",
        "    .reg .f32 %f_dh, %f_g, %f_dot, %f_dhp, %f_half_hp;",
        "    .reg .f32 %h00, %h01, %h02, %h03, %h10, %h11, %h12, %h13;",
        "    .reg .f32 %h20, %h21, %h22, %h23, %h30, %h31, %h32, %h33, %hp<4>;",
        "    .reg .f32 %adh00, %adh01, %adh02, %adh03, %adh10, %adh11, %adh12, %adh13;",
        "    .reg .f32 %adh20, %adh21, %adh22, %adh23, %adh30, %adh31, %adh32, %adh33, %adp<4>;",
        "    .reg .f32 %fx<4>, %fdo<4>, %fy, %fdx, %fdy;",
        "",
        "    mov.u32 %r_tid, %tid.x;",
        "    mov.u32 %r_m, %ctaid.x;",
        "    and.b32 %r_lane, %r_tid, 31;",
        "    shr.u32 %r_warp, %r_tid, 5;",
        "    ld.param.u32 %r_d, [p_d];",
        "    ld.param.u64 %rd_do, [p_do];",
        "    ld.param.u64 %rd_x, [p_x];",
        "    ld.param.u64 %rd_y, [p_y];",
        "    ld.param.u64 %rd_z, [p_hres_logits];",
        "    ld.param.u64 %rd_hpl, [p_hpost_logits];",
        "    ld.param.u64 %rd_dx, [p_dx];",
        "    ld.param.u64 %rd_dy, [p_dy];",
        "    ld.param.u64 %rd_dz_out, [p_dhres_logits];",
        "    ld.param.u64 %rd_dhp_out, [p_dhpost_logits];",
        "",
        "    // Phase 1: Warp 0 recomputes Sinkhorn-Knopp forward & saves 3.2 KB zero-conflict checkpoint",
        "    setp.eq.u32 %p_w0, %r_warp, 0;",
        "    @!%p_w0 bra L_AFTER_PHASE1;",
        "    mul.wide.u32 %rd_tmp, %r_m, 64;",
        "    add.u64 %rd_z_m, %rd_z, %rd_tmp;",
    ]
    lines.extend(_emit_warp_sinkhorn_fwd(num_iters=num_iters, save_checkpoint=True, label_prefix="SKB"))
    lines.extend(
        [
            "    mul.wide.u32 %rd_off, %r_lane, 4;",
            "    mov.u64 %rd_sm, smem_H;",
            "    add.u64 %rd_sm, %rd_sm, %rd_off;",
            "    @%p_l16 st.shared.f32 [%rd_sm], %f_m;",
            "    setp.lt.u32 %p_l4, %r_lane, 4;",
            "    @!%p_l4 bra L_AFTER_PHASE1;",
            "    mul.wide.u32 %rd_tmp, %r_m, 16;",
            "    add.u64 %rd_p, %rd_hpl, %rd_tmp;",
            "    add.u64 %rd_p, %rd_p, %rd_off;",
            "    ld.global.f32 %f_z, [%rd_p];",
        ]
    )
    lines.extend(_emit_sigmoid_f32("%f_sig", "%f_z", "%f_tmp"))
    lines.extend(
        [
            f"    mul.f32 %f_sig, %f_sig, {_TWO_HEX};",
            "    mov.u64 %rd_sm, smem_hp;",
            "    add.u64 %rd_sm, %rd_sm, %rd_off;",
            "    st.shared.f32 [%rd_sm], %f_sig;",
            "L_AFTER_PHASE1:",
        ]
    )
    lines.extend(_emit_post_res_bwd_phase2(dt, use_vec2))

    # Phase 3: Warp 0 CTA-reduces dH_res[16] & dH_post[4], then executes exact reverse Sinkhorn adjoint
    lines.extend(
        [
            "    // Phase 3: Warp 0 CTA reduction + exact reverse-mode Sinkhorn adjoint",
            "    @!%p_w0 bra EXIT;",
        ]
    )
    lines.extend(_emit_warp0_cta_reduce_20("%f_dh"))
    lines.extend(_emit_warp0_hpost_grad_store())
    lines.extend(
        [
            "    setp.lt.u32 %p_l16, %r_lane, 16;",
            "    shr.u32 %r_row, %r_lane, 2;",
            "    and.b32 %r_col, %r_lane, 3;",
            f"    selp.f32 %f_g, %f_dh, {_ZERO_HEX}, %p_l16;",
            f"    mov.u32 %r_t, {num_iters - 1};",
            "L_ADJ_LOOP:",
            "    // Adjoint of col norm: M = R / c_sum",
            "    shl.b32 %r_idx, %r_t, 4;",
            "    add.u32 %r_idx, %r_idx, %r_lane;",
            "    mul.wide.u32 %rd_off, %r_idx, 4;",
            "    mov.u64 %rd_sm, smem_M;",
            "    add.u64 %rd_sm, %rd_sm, %rd_off;",
            f"    mov.f32 %f_m, {_ZERO_HEX};",
            "    @%p_l16 ld.shared.f32 %f_m, [%rd_sm];",
            "    shl.b32 %r_idx2, %r_t, 2;",
            "    add.u32 %r_idx, %r_idx2, %r_col;",
            "    mul.wide.u32 %rd_off, %r_idx, 4;",
            "    mov.u64 %rd_sm, smem_c;",
            "    add.u64 %rd_sm, %rd_sm, %rd_off;",
            f"    mov.f32 %f_cs, {_ONE_HEX};",
            "    @%p_l16 ld.shared.f32 %f_cs, [%rd_sm];",
            "    mul.f32 %f_dot, %f_g, %f_m;",
            "    shfl.sync.bfly.b32 %f_shfl, %f_dot, 4, 31, 0xffffffff;",
            "    add.f32 %f_dot, %f_dot, %f_shfl;",
            "    shfl.sync.bfly.b32 %f_shfl, %f_dot, 8, 31, 0xffffffff;",
            "    add.f32 %f_dot, %f_dot, %f_shfl;",
            "    sub.f32 %f_g, %f_g, %f_dot;",
            "    div.rn.f32 %f_g, %f_g, %f_cs;",
            "",
            "    // Adjoint of row norm: R = M_prev / r_sum",
            "    shl.b32 %r_idx, %r_t, 4;",
            "    add.u32 %r_idx, %r_idx, %r_lane;",
            "    mul.wide.u32 %rd_off, %r_idx, 4;",
            "    mov.u64 %rd_sm, smem_R;",
            "    add.u64 %rd_sm, %rd_sm, %rd_off;",
            f"    mov.f32 %f_r, {_ZERO_HEX};",
            "    @%p_l16 ld.shared.f32 %f_r, [%rd_sm];",
            "    add.u32 %r_idx, %r_idx2, %r_row;",
            "    mul.wide.u32 %rd_off, %r_idx, 4;",
            "    mov.u64 %rd_sm, smem_r;",
            "    add.u64 %rd_sm, %rd_sm, %rd_off;",
            f"    mov.f32 %f_rs, {_ONE_HEX};",
            "    @%p_l16 ld.shared.f32 %f_rs, [%rd_sm];",
            "    mul.f32 %f_dot, %f_g, %f_r;",
            "    shfl.sync.bfly.b32 %f_shfl, %f_dot, 1, 31, 0xffffffff;",
            "    add.f32 %f_dot, %f_dot, %f_shfl;",
            "    shfl.sync.bfly.b32 %f_shfl, %f_dot, 2, 31, 0xffffffff;",
            "    add.f32 %f_dot, %f_dot, %f_shfl;",
            "    sub.f32 %f_g, %f_g, %f_dot;",
            "    div.rn.f32 %f_g, %f_g, %f_rs;",
            "",
            "    setp.eq.u32 %p_t, %r_t, 0;",
            "    @%p_t bra L_ADJ_DONE;",
            "    sub.u32 %r_t, %r_t, 1;",
            "    bra L_ADJ_LOOP;",
            "L_ADJ_DONE:",
            "    // Final exp adjoint: dZ = g * M^(0) (max-shift term vanishes identically!)",
            "    mul.wide.u32 %rd_off, %r_lane, 4;",
            "    mov.u64 %rd_sm, smem_M0;",
            "    add.u64 %rd_sm, %rd_sm, %rd_off;",
            f"    mov.f32 %f_m0, {_ZERO_HEX};",
            "    @%p_l16 ld.shared.f32 %f_m0, [%rd_sm];",
            "    mul.f32 %f_g, %f_g, %f_m0;",
            "    mul.wide.u32 %rd_tmp, %r_m, 64;",
            "    add.u64 %rd_p, %rd_dz_out, %rd_tmp;",
            "    add.u64 %rd_p, %rd_p, %rd_off;",
            "    @%p_l16 st.global.f32 [%rd_p], %f_g;",
            "EXIT:",
            "    ret;",
            "}",
            "",
        ]
    )
    return kname, "\n".join(lines)


# ---------------------------------------------------------------------------
# Kernel 7 & 8: mHC-lite Fused Forward & Analytic Backward (24-Perm Exact BvN)
# ---------------------------------------------------------------------------


def mhc_lite_post_res_fwd_ptx(
    target: str,
    *,
    dt: str = "bfloat16",
    vec2: bool = True,
) -> tuple[str, str]:
    """Generate pure-PTX 8.8/9.5 mHC-lite fused 24-perm BvN + stream-mix forward kernel."""
    use_vec2 = bool(vec2 and dt == "bfloat16")
    ver = ptx_version_for_target(target)
    kname = f"sleek_mhc_lite_post_res_fwd_{dt}_v{2 if use_vec2 else 1}"

    lines: list[str] = [
        f".version {ver}",
        f".target {target}",
        ".address_size 64",
        "",
        f".visible .entry {kname}(",
        "    .param .u64 p_x,",
        "    .param .u64 p_y,",
        "    .param .u64 p_a_logits,",
        "    .param .u64 p_hpost_logits,",
        "    .param .u64 p_out,",
        "    .param .u64 p_hres_out,",
        "    .param .u32 p_d",
        ") {",
        "    .shared .align 16 .f32 smem_H[16];",
        "    .shared .align 16 .f32 smem_hp[4];",
        "    .reg .pred %p_w0, %p_l24, %p_l16, %p_l4, %p_sel, %p_u, %p_w_hres, %p_y0;",
        "    .reg .b16 %h_lo, %h_hi, %h_o<4>;",
        "    .reg .b32 %b_x<4>, %b_y, %b_o;",
        "    .reg .u32 %r_tid, %r_m, %r_by, %r_gy, %r_lane, %r_warp, %r_d, %r_nunits, %r_u, %r_stride_u;",
        "    .reg .u32 %r_pack, %r_kidx;",
        "    .reg .u64 %rd_x, %rd_y, %rd_a, %rd_hpl, %rd_out, %rd_hro;",
        "    .reg .u64 %rd_a_m, %rd_xm, %rd_ym, %rd_om, %rd_sd, %rd_off, %rd_p, %rd_sm, %rd_tmp;",
        "    .reg .f32 %f_z, %f_max, %f_shfl, %f_tmp, %f_ex, %f_sum, %f_alpha, %f_m, %f_sig;",
        "    .reg .f32 %f_b<6>;",
        "    .reg .f32 %h00, %h01, %h02, %h03, %h10, %h11, %h12, %h13;",
        "    .reg .f32 %h20, %h21, %h22, %h23, %h30, %h31, %h32, %h33;",
        "    .reg .f32 %hp<4>, %fx<4>, %fy, %fo<4>;",
        "",
        "    mov.u32 %r_tid, %tid.x;",
        "    mov.u32 %r_m, %ctaid.x;",
        "    mov.u32 %r_by, %ctaid.y;",
        "    mov.u32 %r_gy, %nctaid.y;",
        "    and.b32 %r_lane, %r_tid, 31;",
        "    shr.u32 %r_warp, %r_tid, 5;",
        "    ld.param.u32 %r_d, [p_d];",
        "    ld.param.u64 %rd_x, [p_x];",
        "    ld.param.u64 %rd_y, [p_y];",
        "    ld.param.u64 %rd_a, [p_a_logits];",
        "    ld.param.u64 %rd_hpl, [p_hpost_logits];",
        "    ld.param.u64 %rd_out, [p_out];",
        "    ld.param.u64 %rd_hro, [p_hres_out];",
        "",
        "    // Phase 1: Warp 0 computes exact 24-perm BvN H_res + H_post = 2*sigmoid in registers (0 Sinkhorn iters!)",
        "    setp.eq.u32 %p_w0, %r_warp, 0;",
        "    @!%p_w0 bra L_AFTER_PROJ;",
        "    mul.wide.u32 %rd_tmp, %r_m, 96;",
        "    add.u64 %rd_a_m, %rd_a, %rd_tmp;",
    ]
    lines.extend(_emit_warp_bvn_fwd(save_alpha_smem=False))
    lines.extend(
        [
            "    mul.wide.u32 %rd_off, %r_lane, 4;",
            "    mov.u64 %rd_sm, smem_H;",
            "    add.u64 %rd_sm, %rd_sm, %rd_off;",
            "    @%p_l16 st.shared.f32 [%rd_sm], %f_m;",
            "    setp.ne.u64 %p_w_hres, %rd_hro, 0;",
            "    setp.eq.u32 %p_y0, %r_by, 0;",
            "    and.pred %p_w_hres, %p_w_hres, %p_y0;",
            "    and.pred %p_w_hres, %p_w_hres, %p_l16;",
            "    mul.wide.u32 %rd_tmp, %r_m, 64;",
            "    add.u64 %rd_p, %rd_hro, %rd_tmp;",
            "    add.u64 %rd_p, %rd_p, %rd_off;",
            "    @%p_w_hres st.global.f32 [%rd_p], %f_m;",
            "",
            "    setp.lt.u32 %p_l4, %r_lane, 4;",
            "    @!%p_l4 bra L_AFTER_PROJ;",
            "    mul.wide.u32 %rd_tmp, %r_m, 16;",
            "    add.u64 %rd_p, %rd_hpl, %rd_tmp;",
            "    add.u64 %rd_p, %rd_p, %rd_off;",
            "    ld.global.f32 %f_z, [%rd_p];",
        ]
    )
    lines.extend(_emit_sigmoid_f32("%f_sig", "%f_z", "%f_tmp"))
    lines.extend(
        [
            f"    mul.f32 %f_sig, %f_sig, {_TWO_HEX};",
            "    mov.u64 %rd_sm, smem_hp;",
            "    add.u64 %rd_sm, %rd_sm, %rd_off;",
            "    st.shared.f32 [%rd_sm], %f_sig;",
            "L_AFTER_PROJ:",
        ]
    )
    lines.extend(_emit_post_res_fwd_body(dt, use_vec2))
    lines.extend(["}", ""])
    return kname, "\n".join(lines)


def mhc_lite_post_res_bwd_ptx(
    target: str,
    *,
    dt: str = "bfloat16",
    vec2: bool = True,
) -> tuple[str, str]:
    """Generate pure-PTX 8.8/9.5 mHC-lite exact analytic backward VJP (0 Sinkhorn loops!)."""
    use_vec2 = bool(vec2 and dt == "bfloat16")
    ver = ptx_version_for_target(target)
    kname = f"sleek_mhc_lite_post_res_bwd_{dt}_v{2 if use_vec2 else 1}"

    lines: list[str] = [
        f".version {ver}",
        f".target {target}",
        ".address_size 64",
        "",
        f".visible .entry {kname}(",
        "    .param .u64 p_do,",
        "    .param .u64 p_x,",
        "    .param .u64 p_y,",
        "    .param .u64 p_a_logits,",
        "    .param .u64 p_hpost_logits,",
        "    .param .u64 p_dx,",
        "    .param .u64 p_dy,",
        "    .param .u64 p_da_logits,",
        "    .param .u64 p_dhpost_logits,",
        "    .param .u32 p_d",
        ") {",
        "    .shared .align 16 .f32 smem_H[16];",
        "    .shared .align 16 .f32 smem_hp[4];",
        "    .shared .align 16 .f32 smem_alpha[24];",
        "    .shared .align 16 .f32 smem_red[256];",
        "    .reg .pred %p_w0, %p_l24, %p_l20, %p_l16, %p_l4, %p_l0, %p_sel, %p_u;",
        "    .reg .b16 %h_lo, %h_hi, %h_dx<4>, %h_dy;",
        "    .reg .b32 %b_x<4>, %b_do<4>, %b_y, %b_o;",
        "    .reg .u32 %r_tid, %r_m, %r_lane, %r_warp, %r_d, %r_nunits, %r_u;",
        "    .reg .u32 %r_pack, %r_kidx, %r_idx, %r_wbase, %r_grp, %r_sub, %r_pbits, %r_c;",
        "    .reg .u64 %rd_do, %rd_x, %rd_y, %rd_a, %rd_hpl, %rd_dx, %rd_dy, %rd_da_out, %rd_dhp_out;",
        "    .reg .u64 %rd_a_m, %rd_xm, %rd_dom, %rd_dxm, %rd_ym, %rd_dym, %rd_sd, %rd_off, %rd_p, %rd_sm, %rd_tmp;",
        "    .reg .f32 %f_z, %f_max, %f_shfl, %f_tmp, %f_ex, %f_sum, %f_alpha, %f_m, %f_sig;",
        "    .reg .f32 %f_b<6>, %f_dh, %f_gk, %f_gbar, %f_da, %f_dhp, %f_half_hp;",
        "    .reg .f32 %h00, %h01, %h02, %h03, %h10, %h11, %h12, %h13;",
        "    .reg .f32 %h20, %h21, %h22, %h23, %h30, %h31, %h32, %h33, %hp<4>;",
        "    .reg .f32 %adh00, %adh01, %adh02, %adh03, %adh10, %adh11, %adh12, %adh13;",
        "    .reg .f32 %adh20, %adh21, %adh22, %adh23, %adh30, %adh31, %adh32, %adh33, %adp<4>;",
        "    .reg .f32 %fx<4>, %fdo<4>, %fy, %fdx, %fdy;",
        "",
        "    mov.u32 %r_tid, %tid.x;",
        "    mov.u32 %r_m, %ctaid.x;",
        "    and.b32 %r_lane, %r_tid, 31;",
        "    shr.u32 %r_warp, %r_tid, 5;",
        "    ld.param.u32 %r_d, [p_d];",
        "    ld.param.u64 %rd_do, [p_do];",
        "    ld.param.u64 %rd_x, [p_x];",
        "    ld.param.u64 %rd_y, [p_y];",
        "    ld.param.u64 %rd_a, [p_a_logits];",
        "    ld.param.u64 %rd_hpl, [p_hpost_logits];",
        "    ld.param.u64 %rd_dx, [p_dx];",
        "    ld.param.u64 %rd_dy, [p_dy];",
        "    ld.param.u64 %rd_da_out, [p_da_logits];",
        "    ld.param.u64 %rd_dhp_out, [p_dhpost_logits];",
        "",
        "    // Phase 1: Warp 0 computes 24-perm softmax alpha + H_res + H_post (only 96 B extra SMEM!)",
        "    setp.eq.u32 %p_w0, %r_warp, 0;",
        "    @!%p_w0 bra L_AFTER_PHASE1;",
        "    mul.wide.u32 %rd_tmp, %r_m, 96;",
        "    add.u64 %rd_a_m, %rd_a, %rd_tmp;",
    ]
    lines.extend(_emit_warp_bvn_fwd(save_alpha_smem=True))
    lines.extend(
        [
            "    mul.wide.u32 %rd_off, %r_lane, 4;",
            "    mov.u64 %rd_sm, smem_H;",
            "    add.u64 %rd_sm, %rd_sm, %rd_off;",
            "    @%p_l16 st.shared.f32 [%rd_sm], %f_m;",
            "    setp.lt.u32 %p_l4, %r_lane, 4;",
            "    @!%p_l4 bra L_AFTER_PHASE1;",
            "    mul.wide.u32 %rd_tmp, %r_m, 16;",
            "    add.u64 %rd_p, %rd_hpl, %rd_tmp;",
            "    add.u64 %rd_p, %rd_p, %rd_off;",
            "    ld.global.f32 %f_z, [%rd_p];",
        ]
    )
    lines.extend(_emit_sigmoid_f32("%f_sig", "%f_z", "%f_tmp"))
    lines.extend(
        [
            f"    mul.f32 %f_sig, %f_sig, {_TWO_HEX};",
            "    mov.u64 %rd_sm, smem_hp;",
            "    add.u64 %rd_sm, %rd_sm, %rd_off;",
            "    st.shared.f32 [%rd_sm], %f_sig;",
            "L_AFTER_PHASE1:",
        ]
    )
    lines.extend(_emit_post_res_bwd_phase2(dt, use_vec2))

    # Phase 3: Warp 0 CTA-reduces dH_res[16] & dH_post[4], then exact 24-perm softmax VJP in registers
    lines.extend(
        [
            "    // Phase 3: Warp 0 CTA reduction + exact closed-form 24-perm BvN VJP",
            "    @!%p_w0 bra EXIT;",
        ]
    )
    lines.extend(_emit_warp0_cta_reduce_20("%f_dh"))
    lines.extend(_emit_warp0_hpost_grad_store())
    lines.extend(
        [
            "    // Decode 8-bit permutation pi_k = (c0 | c1<<2 | c2<<4 | c3<<6) from 6 packed u32 immediates",
            "    setp.lt.u32 %p_l24, %r_lane, 24;",
            "    shr.u32 %r_grp, %r_lane, 2;",
            "    and.b32 %r_sub, %r_lane, 3;",
            "    shl.b32 %r_sub, %r_sub, 3;",
            "    mov.u32 %r_pack, 0;",
        ]
    )
    for grp, word in enumerate(_PACKED_PERM_WORDS):
        lines.append(f"    setp.eq.u32 %p_sel, %r_grp, {grp};")
        lines.append(f"    selp.u32 %r_pack, 0x{word:08X}, %r_pack, %p_sel;")
    lines.extend(
        [
            "    shr.u32 %r_pbits, %r_pack, %r_sub;",
            "    // g_k = sum_{r=0}^3 dH_res[r, pi_k(r)] via 4 uniform shfl.sync.idx",
            "    and.b32 %r_c, %r_pbits, 3;",
            "    shfl.sync.idx.b32 %f_b0, %f_dh, %r_c, 31, 0xffffffff;",
            "    shr.u32 %r_c, %r_pbits, 2;",
            "    and.b32 %r_c, %r_c, 3;",
            "    add.u32 %r_c, %r_c, 4;",
            "    shfl.sync.idx.b32 %f_b1, %f_dh, %r_c, 31, 0xffffffff;",
            "    shr.u32 %r_c, %r_pbits, 4;",
            "    and.b32 %r_c, %r_c, 3;",
            "    add.u32 %r_c, %r_c, 8;",
            "    shfl.sync.idx.b32 %f_b2, %f_dh, %r_c, 31, 0xffffffff;",
            "    shr.u32 %r_c, %r_pbits, 6;",
            "    and.b32 %r_c, %r_c, 3;",
            "    add.u32 %r_c, %r_c, 12;",
            "    shfl.sync.idx.b32 %f_b3, %f_dh, %r_c, 31, 0xffffffff;",
            "    add.f32 %f_b0, %f_b0, %f_b1;",
            "    add.f32 %f_b2, %f_b2, %f_b3;",
            "    add.f32 %f_gk, %f_b0, %f_b2;",
            "    // Load alpha_k from smem_alpha[0..23] and compute g_bar = sum_{k=0}^{23} alpha_k * g_k",
            "    mul.wide.u32 %rd_off, %r_lane, 4;",
            "    mov.u64 %rd_sm, smem_alpha;",
            "    add.u64 %rd_sm, %rd_sm, %rd_off;",
            f"    mov.f32 %f_alpha, {_ZERO_HEX};",
            "    @%p_l24 ld.shared.f32 %f_alpha, [%rd_sm];",
            "    mul.f32 %f_gbar, %f_alpha, %f_gk;",
            f"    selp.f32 %f_gbar, %f_gbar, {_ZERO_HEX}, %p_l24;",
        ]
    )
    for off in (16, 8, 4, 2, 1):
        lines.append(f"    shfl.sync.bfly.b32 %f_shfl, %f_gbar, {off}, 31, 0xffffffff;")
        lines.append("    add.f32 %f_gbar, %f_gbar, %f_shfl;")
    lines.extend(
        [
            "    sub.f32 %f_da, %f_gk, %f_gbar;",
            "    mul.f32 %f_da, %f_alpha, %f_da;",
            "    mul.wide.u32 %rd_tmp, %r_m, 96;",
            "    add.u64 %rd_p, %rd_da_out, %rd_tmp;",
            "    add.u64 %rd_p, %rd_p, %rd_off;",
            "    @%p_l24 st.global.f32 [%rd_p], %f_da;",
            "EXIT:",
            "    ret;",
            "}",
            "",
        ]
    )
    return kname, "\n".join(lines)


# ---------------------------------------------------------------------------
# Static CPU Preflight & Fence-Lint Audit Across All Blackwell / Next-Gen Targets
# ---------------------------------------------------------------------------


def compile_all_kernels(
    target: str,
    *,
    dtypes: tuple[str, ...] = ("bfloat16", "float32"),
    num_iters: int = DEFAULT_SINKHORN_ITERS,
    include_scalar_bf16: bool = True,
) -> list[dict[str, Any]]:
    """Compile every mHC and mHC-lite PTX kernel on CPU, asserting ``0 B`` spills and ``fence_lint`` PASS."""
    specs: list[tuple[str, str, str]] = [
        ("mhc_sinkhorn_proj_fwd", *mhc_sinkhorn_proj_fwd_ptx(target, num_iters=num_iters)),
        ("mhc_lite_bvn_proj_fwd", *mhc_lite_bvn_proj_fwd_ptx(target)),
    ]
    for dt in dtypes:
        vec_modes = (True, False) if (dt == "bfloat16" and include_scalar_bf16) else (dt == "bfloat16",)
        for v2 in vec_modes:
            tag = f"{dt}_v{2 if (v2 and dt == 'bfloat16') else 1}"
            specs.extend(
                [
                    (f"mhc_pre_fwd/{tag}", *mhc_pre_fwd_ptx(target, dt=dt, vec2=v2)),
                    (f"mhc_pre_bwd/{tag}", *mhc_pre_bwd_ptx(target, dt=dt, vec2=v2)),
                    (
                        f"mhc_post_res_fwd/{tag}",
                        *mhc_post_res_fwd_ptx(target, dt=dt, num_iters=num_iters, vec2=v2),
                    ),
                    (
                        f"mhc_post_res_bwd/{tag}",
                        *mhc_post_res_bwd_ptx(target, dt=dt, num_iters=num_iters, vec2=v2),
                    ),
                    (f"mhc_lite_post_res_fwd/{tag}", *mhc_lite_post_res_fwd_ptx(target, dt=dt, vec2=v2)),
                    (f"mhc_lite_post_res_bwd/{tag}", *mhc_lite_post_res_bwd_ptx(target, dt=dt, vec2=v2)),
                ]
            )

    records: list[dict[str, Any]] = []
    for label, kname, ptx in specs:
        reports = sleek_ptx.lint_text(ptx)
        diags = sleek_ptx.diagnostics(reports)
        verdict = sleek_ptx.verdict(reports)
        if diags:
            raise AssertionError(f"sleek_ptx fence_lint failed for {label} ({target}): {diags}")
        cubin, stats = compile_ptx_to_cubin(ptx, target=target, allow_spill=False, lint=True)
        stack_b = int(stats.get("stack_bytes", 0))
        sp_st = int(stats.get("spill_stores", 0))
        sp_ld = int(stats.get("spill_loads", 0))
        if stack_b != 0 or sp_st != 0 or sp_ld != 0:
            raise AssertionError(f"Non-zero spill for {label} ({target}): {stats}")
        records.append(
            {
                "name": label,
                "kernel_name": kname,
                "target": target,
                "ptx_version": ptx_version_for_target(target),
                "regs": int(stats.get("regs", 0)),
                "stack_bytes": stack_b,
                "spill_stores": sp_st,
                "spill_loads": sp_ld,
                "smem_bytes": int(stats.get("smem_bytes", 0)),
                "cubin_bytes": len(cubin),
                "fence_lint_verdict": verdict,
                "fence_lint_diagnostics": len(diags),
            }
        )
    return records


# ---------------------------------------------------------------------------
# GPU Launch Wrappers (100% CUDAGraph-Safe, Zero Host Sync, Public sleek.*)
# ---------------------------------------------------------------------------


def _get_kernel(
    key: tuple[Any, ...],
    kname: str,
    ptx_fn: Callable[[], str],
    target: str,
) -> NativeKernel:
    def _build() -> bytes:
        cubin, _ = compile_ptx_to_cubin(ptx_fn(), target=target, allow_spill=False, lint=True)
        return cubin

    return get_native_kernel("mhc_vs_mhc_lite", (target, *key), kname, _build)


def mhc_sinkhorn_proj_fwd(
    h_res_logits: sleek.Tensor,
    *,
    num_iters: int = DEFAULT_SINKHORN_ITERS,
    out: sleek.Tensor | None = None,
    target: str | None = None,
    stream: Any = None,
) -> sleek.Tensor:
    """Launch register-resident ``4x4`` Sinkhorn-Knopp projection ``[M, 4, 4] -> [M, 4, 4]`` (FP32)."""
    _check_cuda_tensor("h_res_logits", h_res_logits, ("float32",), "mhc_sinkhorn_proj_fwd")
    if h_res_logits.ndim != 3 or tuple(h_res_logits.shape[1:]) != (NUM_STREAMS, NUM_STREAMS):
        raise ValueError(f"h_res_logits must have shape (M, 4, 4), got {tuple(h_res_logits.shape)}")
    m = int(h_res_logits.shape[0])
    if out is None:
        out = sleek.empty((m, NUM_STREAMS, NUM_STREAMS), dtype=sleek.float32, device="cuda")
    else:
        _check_cuda_tensor("out", out, ("float32",), "mhc_sinkhorn_proj_fwd")
    if m == 0:
        return out
    tgt = resolve_target(target)
    kname, _ = mhc_sinkhorn_proj_fwd_ptx(tgt, num_iters=num_iters)
    nk = _get_kernel(
        ("sk_proj", num_iters),
        kname,
        lambda: mhc_sinkhorn_proj_fwd_ptx(tgt, num_iters=num_iters)[1],
        tgt,
    )
    grid_x = (m + 3) // 4
    nk.launch(
        (grid_x, 1, 1),
        (128, 1, 1),
        (ctypes.c_uint64(h_res_logits.data_ptr()), ctypes.c_uint64(out.data_ptr()), ctypes.c_uint32(m)),
        stream=resolve_stream(stream),
    )
    return out


def mhc_lite_bvn_proj_fwd(
    a_logits: sleek.Tensor,
    *,
    out: sleek.Tensor | None = None,
    out_alpha: sleek.Tensor | None = None,
    target: str | None = None,
    stream: Any = None,
) -> sleek.Tensor:
    """Launch register-resident 24-perm BvN projection ``[M, 24] -> [M, 4, 4]`` (FP32)."""
    _check_cuda_tensor("a_logits", a_logits, ("float32",), "mhc_lite_bvn_proj_fwd")
    if a_logits.ndim != 2 or int(a_logits.shape[1]) != NUM_PERMS:
        raise ValueError(f"a_logits must have shape (M, 24), got {tuple(a_logits.shape)}")
    m = int(a_logits.shape[0])
    if out is None:
        out = sleek.empty((m, NUM_STREAMS, NUM_STREAMS), dtype=sleek.float32, device="cuda")
    else:
        _check_cuda_tensor("out", out, ("float32",), "mhc_lite_bvn_proj_fwd")
    al_ptr = 0
    if out_alpha is not None:
        _check_cuda_tensor("out_alpha", out_alpha, ("float32",), "mhc_lite_bvn_proj_fwd")
        al_ptr = int(out_alpha.data_ptr())
    if m == 0:
        return out
    tgt = resolve_target(target)
    kname, _ = mhc_lite_bvn_proj_fwd_ptx(tgt)
    nk = _get_kernel(("bvn_proj",), kname, lambda: mhc_lite_bvn_proj_fwd_ptx(tgt)[1], tgt)
    grid_x = (m + 3) // 4
    nk.launch(
        (grid_x, 1, 1),
        (128, 1, 1),
        (
            ctypes.c_uint64(a_logits.data_ptr()),
            ctypes.c_uint64(out.data_ptr()),
            ctypes.c_uint64(al_ptr),
            ctypes.c_uint32(m),
        ),
        stream=resolve_stream(stream),
    )
    return out


def mhc_pre_fwd(
    x: sleek.Tensor,
    h_pre_logits: sleek.Tensor,
    *,
    out: sleek.Tensor | None = None,
    out_h_pre: sleek.Tensor | None = None,
    target: str | None = None,
    stream: Any = None,
) -> sleek.Tensor:
    """Launch fused pre-branch collapse ``x_in = sigmoid(h_pre_logits) @ x``."""
    dt = _check_cuda_tensor("x", x, ("bfloat16", "float32"), "mhc_pre_fwd")
    _check_cuda_tensor("h_pre_logits", h_pre_logits, ("float32",), "mhc_pre_fwd")
    if x.ndim != 3 or int(x.shape[1]) != NUM_STREAMS:
        raise ValueError(f"x must have shape (M, 4, D), got {tuple(x.shape)}")
    m, _, d = (int(x.shape[0]), int(x.shape[1]), int(x.shape[2]))
    if tuple(h_pre_logits.shape) != (m, NUM_STREAMS):
        raise ValueError(f"h_pre_logits must have shape ({m}, 4), got {tuple(h_pre_logits.shape)}")
    if out is None:
        out = sleek.empty((m, d), dtype=_sleek_dtype(dt), device="cuda")
    else:
        _check_cuda_tensor("out", out, (dt,), "mhc_pre_fwd")
    hpre_ptr = 0
    if out_h_pre is not None:
        _check_cuda_tensor("out_h_pre", out_h_pre, ("float32",), "mhc_pre_fwd")
        hpre_ptr = int(out_h_pre.data_ptr())
    if m == 0 or d == 0:
        return out
    use_vec2 = dt == "bfloat16" and (d % 2 == 0)
    n_units = (d // 2) if use_vec2 else d
    tiles_d = _choose_fwd_tiles_d(m, n_units)
    tgt = resolve_target(target)
    kname, _ = mhc_pre_fwd_ptx(tgt, dt=dt, vec2=use_vec2)
    nk = _get_kernel(
        ("pre_fwd", dt, use_vec2),
        kname,
        lambda: mhc_pre_fwd_ptx(tgt, dt=dt, vec2=use_vec2)[1],
        tgt,
    )
    nk.launch(
        (m, tiles_d, 1),
        (256, 1, 1),
        (
            ctypes.c_uint64(x.data_ptr()),
            ctypes.c_uint64(h_pre_logits.data_ptr()),
            ctypes.c_uint64(out.data_ptr()),
            ctypes.c_uint64(hpre_ptr),
            ctypes.c_uint32(d),
        ),
        stream=resolve_stream(stream),
    )
    return out


def mhc_pre_bwd(
    dx_in: sleek.Tensor,
    x: sleek.Tensor,
    h_pre_logits: sleek.Tensor,
    *,
    dx: sleek.Tensor | None = None,
    dh_pre_logits: sleek.Tensor | None = None,
    accumulate_dx: bool = False,
    target: str | None = None,
    stream: Any = None,
) -> tuple[sleek.Tensor, sleek.Tensor]:
    """Launch analytic backward VJP for ``mhc_pre_fwd`` (optionally accumulating into ``dx``)."""
    dt = _check_cuda_tensor("x", x, ("bfloat16", "float32"), "mhc_pre_bwd")
    _check_cuda_tensor("dx_in", dx_in, (dt,), "mhc_pre_bwd")
    _check_cuda_tensor("h_pre_logits", h_pre_logits, ("float32",), "mhc_pre_bwd")
    m, _, d = (int(x.shape[0]), int(x.shape[1]), int(x.shape[2]))
    if dx is None:
        if accumulate_dx:
            raise ValueError("accumulate_dx=True requires an existing dx tensor")
        dx = sleek.empty((m, NUM_STREAMS, d), dtype=_sleek_dtype(dt), device="cuda")
    else:
        _check_cuda_tensor("dx", dx, (dt,), "mhc_pre_bwd")
    if dh_pre_logits is None:
        dh_pre_logits = sleek.empty((m, NUM_STREAMS), dtype=sleek.float32, device="cuda")
    else:
        _check_cuda_tensor("dh_pre_logits", dh_pre_logits, ("float32",), "mhc_pre_bwd")
    if m == 0 or d == 0:
        return dx, dh_pre_logits
    use_vec2 = dt == "bfloat16" and (d % 2 == 0)
    tgt = resolve_target(target)
    kname, _ = mhc_pre_bwd_ptx(tgt, dt=dt, vec2=use_vec2)
    nk = _get_kernel(
        ("pre_bwd", dt, use_vec2),
        kname,
        lambda: mhc_pre_bwd_ptx(tgt, dt=dt, vec2=use_vec2)[1],
        tgt,
    )
    nk.launch(
        (m, 1, 1),
        (256, 1, 1),
        (
            ctypes.c_uint64(dx_in.data_ptr()),
            ctypes.c_uint64(x.data_ptr()),
            ctypes.c_uint64(h_pre_logits.data_ptr()),
            ctypes.c_uint64(dx.data_ptr()),
            ctypes.c_uint64(dh_pre_logits.data_ptr()),
            ctypes.c_uint32(d),
            ctypes.c_uint32(1 if accumulate_dx else 0),
        ),
        stream=resolve_stream(stream),
    )
    return dx, dh_pre_logits


def mhc_post_res_fwd(
    x: sleek.Tensor,
    y: sleek.Tensor,
    h_res_logits: sleek.Tensor,
    h_post_logits: sleek.Tensor,
    *,
    num_iters: int = DEFAULT_SINKHORN_ITERS,
    out: sleek.Tensor | None = None,
    out_h_res: sleek.Tensor | None = None,
    target: str | None = None,
    stream: Any = None,
) -> sleek.Tensor:
    """Launch DeepSeek mHC fused Sinkhorn-Knopp (``t_max=20``) + residual stream mix forward."""
    dt = _check_cuda_tensor("x", x, ("bfloat16", "float32"), "mhc_post_res_fwd")
    _check_cuda_tensor("y", y, (dt,), "mhc_post_res_fwd")
    _check_cuda_tensor("h_res_logits", h_res_logits, ("float32",), "mhc_post_res_fwd")
    _check_cuda_tensor("h_post_logits", h_post_logits, ("float32",), "mhc_post_res_fwd")
    m, _, d = (int(x.shape[0]), int(x.shape[1]), int(x.shape[2]))
    if tuple(y.shape) != (m, d):
        raise ValueError(f"y must have shape ({m}, {d}), got {tuple(y.shape)}")
    if tuple(h_res_logits.shape) != (m, NUM_STREAMS, NUM_STREAMS):
        raise ValueError(f"h_res_logits must have shape ({m}, 4, 4), got {tuple(h_res_logits.shape)}")
    if tuple(h_post_logits.shape) != (m, NUM_STREAMS):
        raise ValueError(f"h_post_logits must have shape ({m}, 4), got {tuple(h_post_logits.shape)}")
    if out is None:
        out = sleek.empty((m, NUM_STREAMS, d), dtype=_sleek_dtype(dt), device="cuda")
    else:
        _check_cuda_tensor("out", out, (dt,), "mhc_post_res_fwd")
    hres_ptr = 0
    if out_h_res is not None:
        _check_cuda_tensor("out_h_res", out_h_res, ("float32",), "mhc_post_res_fwd")
        hres_ptr = int(out_h_res.data_ptr())
    if m == 0 or d == 0:
        return out
    use_vec2 = dt == "bfloat16" and (d % 2 == 0)
    n_units = (d // 2) if use_vec2 else d
    tiles_d = _choose_fwd_tiles_d(m, n_units)
    tgt = resolve_target(target)
    kname, _ = mhc_post_res_fwd_ptx(tgt, dt=dt, num_iters=num_iters, vec2=use_vec2)
    nk = _get_kernel(
        ("mhc_fwd", dt, num_iters, use_vec2),
        kname,
        lambda: mhc_post_res_fwd_ptx(tgt, dt=dt, num_iters=num_iters, vec2=use_vec2)[1],
        tgt,
    )
    nk.launch(
        (m, tiles_d, 1),
        (256, 1, 1),
        (
            ctypes.c_uint64(x.data_ptr()),
            ctypes.c_uint64(y.data_ptr()),
            ctypes.c_uint64(h_res_logits.data_ptr()),
            ctypes.c_uint64(h_post_logits.data_ptr()),
            ctypes.c_uint64(out.data_ptr()),
            ctypes.c_uint64(hres_ptr),
            ctypes.c_uint32(d),
        ),
        stream=resolve_stream(stream),
    )
    return out


def mhc_post_res_bwd(
    dx_out: sleek.Tensor,
    x: sleek.Tensor,
    y: sleek.Tensor,
    h_res_logits: sleek.Tensor,
    h_post_logits: sleek.Tensor,
    *,
    num_iters: int = DEFAULT_SINKHORN_ITERS,
    dx: sleek.Tensor | None = None,
    dy: sleek.Tensor | None = None,
    dh_res_logits: sleek.Tensor | None = None,
    dh_post_logits: sleek.Tensor | None = None,
    target: str | None = None,
    stream: Any = None,
) -> tuple[sleek.Tensor, sleek.Tensor, sleek.Tensor, sleek.Tensor]:
    """Launch DeepSeek mHC fused analytic backward VJP (exact ``t_max``-step Sinkhorn adjoint)."""
    dt = _check_cuda_tensor("x", x, ("bfloat16", "float32"), "mhc_post_res_bwd")
    _check_cuda_tensor("dx_out", dx_out, (dt,), "mhc_post_res_bwd")
    _check_cuda_tensor("y", y, (dt,), "mhc_post_res_bwd")
    _check_cuda_tensor("h_res_logits", h_res_logits, ("float32",), "mhc_post_res_bwd")
    _check_cuda_tensor("h_post_logits", h_post_logits, ("float32",), "mhc_post_res_bwd")
    m, _, d = (int(x.shape[0]), int(x.shape[1]), int(x.shape[2]))
    sdt = _sleek_dtype(dt)
    if dx is None:
        dx = sleek.empty((m, NUM_STREAMS, d), dtype=sdt, device="cuda")
    if dy is None:
        dy = sleek.empty((m, d), dtype=sdt, device="cuda")
    if dh_res_logits is None:
        dh_res_logits = sleek.empty((m, NUM_STREAMS, NUM_STREAMS), dtype=sleek.float32, device="cuda")
    if dh_post_logits is None:
        dh_post_logits = sleek.empty((m, NUM_STREAMS), dtype=sleek.float32, device="cuda")
    if m == 0 or d == 0:
        return dx, dy, dh_res_logits, dh_post_logits
    use_vec2 = dt == "bfloat16" and (d % 2 == 0)
    tgt = resolve_target(target)
    kname, _ = mhc_post_res_bwd_ptx(tgt, dt=dt, num_iters=num_iters, vec2=use_vec2)
    nk = _get_kernel(
        ("mhc_bwd", dt, num_iters, use_vec2),
        kname,
        lambda: mhc_post_res_bwd_ptx(tgt, dt=dt, num_iters=num_iters, vec2=use_vec2)[1],
        tgt,
    )
    nk.launch(
        (m, 1, 1),
        (256, 1, 1),
        (
            ctypes.c_uint64(dx_out.data_ptr()),
            ctypes.c_uint64(x.data_ptr()),
            ctypes.c_uint64(y.data_ptr()),
            ctypes.c_uint64(h_res_logits.data_ptr()),
            ctypes.c_uint64(h_post_logits.data_ptr()),
            ctypes.c_uint64(dx.data_ptr()),
            ctypes.c_uint64(dy.data_ptr()),
            ctypes.c_uint64(dh_res_logits.data_ptr()),
            ctypes.c_uint64(dh_post_logits.data_ptr()),
            ctypes.c_uint32(d),
        ),
        stream=resolve_stream(stream),
    )
    return dx, dy, dh_res_logits, dh_post_logits


def mhc_lite_post_res_fwd(
    x: sleek.Tensor,
    y: sleek.Tensor,
    a_logits: sleek.Tensor,
    h_post_logits: sleek.Tensor,
    *,
    out: sleek.Tensor | None = None,
    out_h_res: sleek.Tensor | None = None,
    target: str | None = None,
    stream: Any = None,
) -> sleek.Tensor:
    """Launch mHC-lite fused 24-perm BvN + residual stream mix forward (0 Sinkhorn iterations)."""
    dt = _check_cuda_tensor("x", x, ("bfloat16", "float32"), "mhc_lite_post_res_fwd")
    _check_cuda_tensor("y", y, (dt,), "mhc_lite_post_res_fwd")
    _check_cuda_tensor("a_logits", a_logits, ("float32",), "mhc_lite_post_res_fwd")
    _check_cuda_tensor("h_post_logits", h_post_logits, ("float32",), "mhc_lite_post_res_fwd")
    m, _, d = (int(x.shape[0]), int(x.shape[1]), int(x.shape[2]))
    if tuple(y.shape) != (m, d):
        raise ValueError(f"y must have shape ({m}, {d}), got {tuple(y.shape)}")
    if tuple(a_logits.shape) != (m, NUM_PERMS):
        raise ValueError(f"a_logits must have shape ({m}, 24), got {tuple(a_logits.shape)}")
    if tuple(h_post_logits.shape) != (m, NUM_STREAMS):
        raise ValueError(f"h_post_logits must have shape ({m}, 4), got {tuple(h_post_logits.shape)}")
    if out is None:
        out = sleek.empty((m, NUM_STREAMS, d), dtype=_sleek_dtype(dt), device="cuda")
    else:
        _check_cuda_tensor("out", out, (dt,), "mhc_lite_post_res_fwd")
    hres_ptr = 0
    if out_h_res is not None:
        _check_cuda_tensor("out_h_res", out_h_res, ("float32",), "mhc_lite_post_res_fwd")
        hres_ptr = int(out_h_res.data_ptr())
    if m == 0 or d == 0:
        return out
    use_vec2 = dt == "bfloat16" and (d % 2 == 0)
    n_units = (d // 2) if use_vec2 else d
    tiles_d = _choose_fwd_tiles_d(m, n_units)
    tgt = resolve_target(target)
    kname, _ = mhc_lite_post_res_fwd_ptx(tgt, dt=dt, vec2=use_vec2)
    nk = _get_kernel(
        ("mhc_lite_fwd", dt, use_vec2),
        kname,
        lambda: mhc_lite_post_res_fwd_ptx(tgt, dt=dt, vec2=use_vec2)[1],
        tgt,
    )
    nk.launch(
        (m, tiles_d, 1),
        (256, 1, 1),
        (
            ctypes.c_uint64(x.data_ptr()),
            ctypes.c_uint64(y.data_ptr()),
            ctypes.c_uint64(a_logits.data_ptr()),
            ctypes.c_uint64(h_post_logits.data_ptr()),
            ctypes.c_uint64(out.data_ptr()),
            ctypes.c_uint64(hres_ptr),
            ctypes.c_uint32(d),
        ),
        stream=resolve_stream(stream),
    )
    return out


def mhc_lite_post_res_bwd(
    dx_out: sleek.Tensor,
    x: sleek.Tensor,
    y: sleek.Tensor,
    a_logits: sleek.Tensor,
    h_post_logits: sleek.Tensor,
    *,
    dx: sleek.Tensor | None = None,
    dy: sleek.Tensor | None = None,
    da_logits: sleek.Tensor | None = None,
    dh_post_logits: sleek.Tensor | None = None,
    target: str | None = None,
    stream: Any = None,
) -> tuple[sleek.Tensor, sleek.Tensor, sleek.Tensor, sleek.Tensor]:
    """Launch mHC-lite fused analytic backward VJP (exact 24-perm BvN softmax adjoint)."""
    dt = _check_cuda_tensor("x", x, ("bfloat16", "float32"), "mhc_lite_post_res_bwd")
    _check_cuda_tensor("dx_out", dx_out, (dt,), "mhc_lite_post_res_bwd")
    _check_cuda_tensor("y", y, (dt,), "mhc_lite_post_res_bwd")
    _check_cuda_tensor("a_logits", a_logits, ("float32",), "mhc_lite_post_res_bwd")
    _check_cuda_tensor("h_post_logits", h_post_logits, ("float32",), "mhc_lite_post_res_bwd")
    m, _, d = (int(x.shape[0]), int(x.shape[1]), int(x.shape[2]))
    sdt = _sleek_dtype(dt)
    if dx is None:
        dx = sleek.empty((m, NUM_STREAMS, d), dtype=sdt, device="cuda")
    if dy is None:
        dy = sleek.empty((m, d), dtype=sdt, device="cuda")
    if da_logits is None:
        da_logits = sleek.empty((m, NUM_PERMS), dtype=sleek.float32, device="cuda")
    if dh_post_logits is None:
        dh_post_logits = sleek.empty((m, NUM_STREAMS), dtype=sleek.float32, device="cuda")
    if m == 0 or d == 0:
        return dx, dy, da_logits, dh_post_logits
    use_vec2 = dt == "bfloat16" and (d % 2 == 0)
    tgt = resolve_target(target)
    kname, _ = mhc_lite_post_res_bwd_ptx(tgt, dt=dt, vec2=use_vec2)
    nk = _get_kernel(
        ("mhc_lite_bwd", dt, use_vec2),
        kname,
        lambda: mhc_lite_post_res_bwd_ptx(tgt, dt=dt, vec2=use_vec2)[1],
        tgt,
    )
    nk.launch(
        (m, 1, 1),
        (256, 1, 1),
        (
            ctypes.c_uint64(dx_out.data_ptr()),
            ctypes.c_uint64(x.data_ptr()),
            ctypes.c_uint64(y.data_ptr()),
            ctypes.c_uint64(a_logits.data_ptr()),
            ctypes.c_uint64(h_post_logits.data_ptr()),
            ctypes.c_uint64(dx.data_ptr()),
            ctypes.c_uint64(dy.data_ptr()),
            ctypes.c_uint64(da_logits.data_ptr()),
            ctypes.c_uint64(dh_post_logits.data_ptr()),
            ctypes.c_uint32(d),
        ),
        stream=resolve_stream(stream),
    )
    return dx, dy, da_logits, dh_post_logits


# ---------------------------------------------------------------------------
# High-Level Full-Layer Wrappers: x_out = H_res @ x + H_post^T @ f(H_pre @ x)
# ---------------------------------------------------------------------------


def mhc_layer_fwd(
    x: sleek.Tensor,
    h_res_logits: sleek.Tensor,
    h_pre_logits: sleek.Tensor,
    h_post_logits: sleek.Tensor,
    sublayer_fwd: Callable[[sleek.Tensor], sleek.Tensor] | None = None,
    *,
    num_iters: int = DEFAULT_SINKHORN_ITERS,
    x_in_buf: sleek.Tensor | None = None,
    out_buf: sleek.Tensor | None = None,
    out_h_res: sleek.Tensor | None = None,
    target: str | None = None,
    stream: Any = None,
) -> tuple[sleek.Tensor, sleek.Tensor, sleek.Tensor]:
    """Full DeepSeek mHC layer forward: ``x_in = H_pre @ x``, ``y = f(x_in)``, ``x_out = H_res @ x + H_post^T @ y``."""
    x_in = mhc_pre_fwd(x, h_pre_logits, out=x_in_buf, target=target, stream=stream)
    y = x_in if sublayer_fwd is None else sublayer_fwd(x_in)
    x_out = mhc_post_res_fwd(
        x,
        y,
        h_res_logits,
        h_post_logits,
        num_iters=num_iters,
        out=out_buf,
        out_h_res=out_h_res,
        target=target,
        stream=stream,
    )
    return x_out, x_in, y


def mhc_layer_bwd(
    dx_out: sleek.Tensor,
    x: sleek.Tensor,
    x_in: sleek.Tensor,
    y: sleek.Tensor,
    h_res_logits: sleek.Tensor,
    h_pre_logits: sleek.Tensor,
    h_post_logits: sleek.Tensor,
    sublayer_bwd: Callable[[sleek.Tensor, sleek.Tensor], sleek.Tensor] | None = None,
    *,
    num_iters: int = DEFAULT_SINKHORN_ITERS,
    dx_buf: sleek.Tensor | None = None,
    dy_buf: sleek.Tensor | None = None,
    dh_res_buf: sleek.Tensor | None = None,
    dh_pre_buf: sleek.Tensor | None = None,
    dh_post_buf: sleek.Tensor | None = None,
    target: str | None = None,
    stream: Any = None,
) -> dict[str, sleek.Tensor]:
    """Full DeepSeek mHC layer backward VJP fusing ``dx = dx_res + dx_pre`` in-place (zero extra pass)."""
    dx_res, dy, dh_res, dh_post = mhc_post_res_bwd(
        dx_out,
        x,
        y,
        h_res_logits,
        h_post_logits,
        num_iters=num_iters,
        dx=dx_buf,
        dy=dy_buf,
        dh_res_logits=dh_res_buf,
        dh_post_logits=dh_post_buf,
        target=target,
        stream=stream,
    )
    dx_in = dy if sublayer_bwd is None else sublayer_bwd(dy, x_in)
    dx, dh_pre = mhc_pre_bwd(
        dx_in,
        x,
        h_pre_logits,
        dx=dx_res,
        dh_pre_logits=dh_pre_buf,
        accumulate_dx=True,
        target=target,
        stream=stream,
    )
    return {
        "dx": dx,
        "dh_res_logits": dh_res,
        "dh_pre_logits": dh_pre,
        "dh_post_logits": dh_post,
    }


def mhc_lite_layer_fwd(
    x: sleek.Tensor,
    a_logits: sleek.Tensor,
    h_pre_logits: sleek.Tensor,
    h_post_logits: sleek.Tensor,
    sublayer_fwd: Callable[[sleek.Tensor], sleek.Tensor] | None = None,
    *,
    x_in_buf: sleek.Tensor | None = None,
    out_buf: sleek.Tensor | None = None,
    out_h_res: sleek.Tensor | None = None,
    target: str | None = None,
    stream: Any = None,
) -> tuple[sleek.Tensor, sleek.Tensor, sleek.Tensor]:
    """Full mHC-lite layer forward: ``x_in = H_pre @ x``, ``y = f(x_in)``, ``x_out = H_res(a) @ x + H_post^T @ y``."""
    x_in = mhc_pre_fwd(x, h_pre_logits, out=x_in_buf, target=target, stream=stream)
    y = x_in if sublayer_fwd is None else sublayer_fwd(x_in)
    x_out = mhc_lite_post_res_fwd(
        x,
        y,
        a_logits,
        h_post_logits,
        out=out_buf,
        out_h_res=out_h_res,
        target=target,
        stream=stream,
    )
    return x_out, x_in, y


def mhc_lite_layer_bwd(
    dx_out: sleek.Tensor,
    x: sleek.Tensor,
    x_in: sleek.Tensor,
    y: sleek.Tensor,
    a_logits: sleek.Tensor,
    h_pre_logits: sleek.Tensor,
    h_post_logits: sleek.Tensor,
    sublayer_bwd: Callable[[sleek.Tensor, sleek.Tensor], sleek.Tensor] | None = None,
    *,
    dx_buf: sleek.Tensor | None = None,
    dy_buf: sleek.Tensor | None = None,
    da_buf: sleek.Tensor | None = None,
    dh_pre_buf: sleek.Tensor | None = None,
    dh_post_buf: sleek.Tensor | None = None,
    target: str | None = None,
    stream: Any = None,
) -> dict[str, sleek.Tensor]:
    """Full mHC-lite layer backward VJP fusing ``dx = dx_res + dx_pre`` in-place (zero extra pass)."""
    dx_res, dy, da, dh_post = mhc_lite_post_res_bwd(
        dx_out,
        x,
        y,
        a_logits,
        h_post_logits,
        dx=dx_buf,
        dy=dy_buf,
        da_logits=da_buf,
        dh_post_logits=dh_post_buf,
        target=target,
        stream=stream,
    )
    dx_in = dy if sublayer_bwd is None else sublayer_bwd(dy, x_in)
    dx, dh_pre = mhc_pre_bwd(
        dx_in,
        x,
        h_pre_logits,
        dx=dx_res,
        dh_pre_logits=dh_pre_buf,
        accumulate_dx=True,
        target=target,
        stream=stream,
    )
    return {
        "dx": dx,
        "da_logits": da,
        "dh_pre_logits": dh_pre,
        "dh_post_logits": dh_post,
    }
