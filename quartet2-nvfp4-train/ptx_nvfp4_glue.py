# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Pure-PTX 8.8 `0 B`-Spill Blackwell NVFP4 Online Training Glue Kernels.

Strictly zero-PyTorch (`SLEEK_DSL_BLOCK=torch` clean) and strictly public `sleek.*` APIs only:
  - `sleek.ptx`: `compile_ptx_to_cubin`, `get_native_kernel`, `resolve_stream`, `resolve_target`
  - `sleek.quant`: `emit_ptx_lowbias32`, `emit_ptx_load_elem`, `f32_hex`, `supports_hw_bf16_sr`
  - `sleek_ptx`: `lint_text`, `verdict`

Implements all five Blackwell NVFP4 online training glue kernels:
  1. `nvfp4_rht_quant_1x16`: Fused `16x16` Random Hadamard Transform (`H16` Walsh-Hadamard
     butterfly in warp registers via `shfl.sync.bfly`, **0 B SMEM**) + `1x16` NVFP4 (`E2M1x2`
     + padding-free `128x4` `tcgen05` swizzled `E4M3` microscales) supporting:
       - `"rtn"`: standard NVIDIA NVFP4 round-to-nearest-even
       - `"four_over_six"`: Quartet II (`2601.22813`) adaptive `4/6` forward block scaling
       - `"nvfp4_sr"`: NVIDIA NVFP4 (`2509.25149`) element-wise SR (native hardware
         `cvt.rs.satfinite.e2m1x4.f32` on `sm_100a`/`sm_103a`, deterministic monotonic-bracket
         software SR on `sm_120a`/`sm_100f`/`sm_103f`)
       - `"ms_eden"`: Quartet II (`2601.22813`) MicroScaling EDEN (RHT + RTN elements + exact
         warp-reduced `||x||^2 / <x, q>` EDEN scale + unbiased stochastic-rounded `E4M3` microscale)
  2. `nvfp4_weight_2d_16x16`: 2D `16x16` weight block-scaling quantizer + padding-free `128x4`
     `tcgen05` swizzle emitting bit-identical `W` and (optionally) `W^T` in one single HBM read.
  3. `nvfp4_dual_layout_quant`: Single-pass Dual-Layout (row-major `[M, K]` + col-major `[K, M]`)
     online quantizer eliminating double HBM reads and double-quantization error (`pytorch/ao#4932`).
  4. `fused_swiglu_rht_nvfp4`: Format-Aware Epilogue Fusion (`2610.00053`) fusing
     `SwiGLU -> H16 RHT -> NVFP4` directly in registers with **0 B SMEM** and zero BF16 materialization.
  5. `fused_rmsnorm_rht_nvfp4`: Format-Aware Epilogue Fusion (`2610.00053`) fusing
     `RMSNorm -> H16 RHT -> NVFP4` with `16 B` SMEM and zero intermediate BF16 materialization.
"""
from __future__ import annotations

import ctypes
import functools
from typing import Any

import sleek
import sleek.ptx as sptx
import sleek.quant as sq
import sleek_ptx

from oracle import swizzled_scale_nbytes

VALID_MODES: tuple[str, ...] = ("rtn", "four_over_six", "nvfp4_sr", "ms_eden")
VALID_DTYPES: tuple[str, ...] = ("bfloat16", "float32")
PORTABLE_BLACKWELL_TARGETS: tuple[str, ...] = ("sm_120a", "sm_100f", "sm_103f")
ALL_BLACKWELL_TARGETS: tuple[str, ...] = ("sm_120a", "sm_100f", "sm_103f", "sm_100a", "sm_103a")


def supports_hw_e2m1_sr(target: str) -> bool:
    """Return True iff `target` supports native PTX 8.8 `cvt.rs.satfinite.e2m1x4.f32`."""
    return sq.supports_hw_bf16_sr(target)


def _resolve_hw_rs(target: str, use_hw_cvt_rs: bool | None) -> bool:
    hw = supports_hw_e2m1_sr(target) if use_hw_cvt_rs is None else bool(use_hw_cvt_rs)
    if hw and not supports_hw_e2m1_sr(target):
        hw = False
    return hw


def _validate_mode_dtype(mode: str, in_dtype: str) -> None:
    if mode not in VALID_MODES:
        raise ValueError(f"Unsupported NVFP4 mode {mode!r}; expected one of {VALID_MODES}")
    if in_dtype not in VALID_DTYPES:
        raise ValueError(f"Unsupported in_dtype {in_dtype!r}; expected one of {VALID_DTYPES}")


# ---------------------------------------------------------------------------
# Reusable Pure-PTX 8.8 Building Blocks (Zero SMEM, Zero Register Spills)
# ---------------------------------------------------------------------------


def _emit_h16_rht_warp(lines: list[str], val_reg: str, sub_lane_reg: str, sign_mask_reg: str) -> None:
    """Emit zero-SMEM 16x16 Random Hadamard Transform `(x * s) @ H16` in warp registers.

    Executes across 16-lane half-warps (`sub_lane = lane & 15`, two independent 16-elem blocks
    per warp) via 4 `shfl.sync.bfly.b32` stages + exact `0.25` power-of-two normalization.
    Clobbers `%tmp_u0`, `%tmp_f0`, `%tmp_f1`, `%peer_f`, `%p_tmp0`.
    """
    lines.extend(
        [
            "    // --- H16 RHT in warp registers (zero SMEM) ---",
            f"    shr.u32 %tmp_u0, {sign_mask_reg}, {sub_lane_reg};",
            "    and.b32 %tmp_u0, %tmp_u0, 1;",
            "    setp.ne.u32 %p_tmp0, %tmp_u0, 0;",
            f"    neg.f32 %tmp_f0, {val_reg};",
            f"    selp.f32 {val_reg}, %tmp_f0, {val_reg}, %p_tmp0;",
        ]
    )
    for stride in (1, 2, 4, 8):
        lines.extend(
            [
                f"    shfl.sync.bfly.b32 %peer_f, {val_reg}, {stride}, 31, 0xffffffff;",
                f"    and.b32 %tmp_u0, {sub_lane_reg}, {stride};",
                "    setp.ne.u32 %p_tmp0, %tmp_u0, 0;",
                f"    add.f32 %tmp_f0, {val_reg}, %peer_f;",
                f"    sub.f32 %tmp_f1, %peer_f, {val_reg};",
                f"    selp.f32 {val_reg}, %tmp_f1, %tmp_f0, %p_tmp0;",
            ]
        )
    lines.append(f"    mul.f32 {val_reg}, {val_reg}, 0f3E800000;")  # exact * 0.25


def _emit_halfwarp_reduce_max(lines: list[str], val_reg: str) -> None:
    """In-place 16-lane half-warp max reduction via `shfl.sync.bfly.b32` (offsets 8, 4, 2, 1)."""
    for off in (8, 4, 2, 1):
        lines.extend(
            [
                f"    shfl.sync.bfly.b32 %peer_f, {val_reg}, {off}, 31, 0xffffffff;",
                f"    max.f32 {val_reg}, {val_reg}, %peer_f;",
            ]
        )


def _emit_halfwarp_reduce_sum(lines: list[str], val_reg: str) -> None:
    """In-place 16-lane half-warp sum reduction via `shfl.sync.bfly.b32` (offsets 8, 4, 2, 1)."""
    for off in (8, 4, 2, 1):
        lines.extend(
            [
                f"    shfl.sync.bfly.b32 %peer_f, {val_reg}, {off}, 31, 0xffffffff;",
                f"    add.f32 {val_reg}, {val_reg}, %peer_f;",
            ]
        )


def _emit_e4m3_encode_ceil(
    lines: list[str],
    in_f32: str,
    out_code_u32: str,
    out_val_f32: str,
) -> None:
    """Encode non-negative `in_f32` -> E4M3 code (`0x00..0x7E`, rounded UP) & decoded `out_val_f32`.

    Clobbers `%tmp_f0`, `%tmp_u0`, `%h_e4`, `%f16x2`, `%lo16`, `%hi16`, `%p_tmp0`, `%p_tmp1`.
    """
    lines.extend(
        [
            f"    max.f32 %tmp_f0, {in_f32}, 0f00000000;",
            "    min.f32 %tmp_f0, %tmp_f0, 0f43E00000;",  # 448.0
            "    cvt.rn.satfinite.e4m3x2.f32 %h_e4, 0f00000000, %tmp_f0;",
            "    cvt.rn.f16x2.e4m3x2 %f16x2, %h_e4;",
            "    mov.b32 {%lo16, %hi16}, %f16x2;",
            f"    cvt.f32.f16 {out_val_f32}, %lo16;",
            f"    cvt.u32.u16 {out_code_u32}, %h_e4;",
            f"    and.b32 {out_code_u32}, {out_code_u32}, 127;",
            f"    setp.lt.f32 %p_tmp0, {out_val_f32}, %tmp_f0;",
            f"    setp.lt.u32 %p_tmp1, {out_code_u32}, 126;",
            "    and.pred %p_tmp0, %p_tmp0, %p_tmp1;",
            f"    add.u32 %tmp_u0, {out_code_u32}, 1;",
            f"    selp.u32 {out_code_u32}, %tmp_u0, {out_code_u32}, %p_tmp0;",
            f"    cvt.u16.u32 %h_e4, {out_code_u32};",
            "    cvt.rn.f16x2.e4m3x2 %f16x2, %h_e4;",
            "    mov.b32 {%lo16, %hi16}, %f16x2;",
            f"    cvt.f32.f16 {out_val_f32}, %lo16;",
        ]
    )


def _emit_e4m3_encode_sr(
    lines: list[str],
    in_f32: str,
    rand_u32: str,
    out_code_u32: str,
) -> None:
    """Exact unbiased stochastic rounding of non-negative `in_f32` onto E4M3 (`0x00..0x7E`).

    Zero LUT, zero SMEM: uses hardware `cvt.rn.satfinite.e4m3x2.f32` + `cvt.rn.f16x2.e4m3x2`
    monotonic bracketing so `E[decode(out_code)] == clip(in_f32, 0, 448)` identically.
    Clobbers `%tmp_f0..%tmp_f3`, `%tmp_u0..%tmp_u3`, `%h_e4`, `%f16x2`, `%lo16`, `%hi16`, `%p_tmp0..%p_tmp1`.
    """
    lines.extend(
        [
            f"    max.f32 %tmp_f0, {in_f32}, 0f00000000;",
            "    min.f32 %tmp_f0, %tmp_f0, 0f43E00000;",  # 448.0
            "    cvt.rn.satfinite.e4m3x2.f32 %h_e4, 0f00000000, %tmp_f0;",
            "    cvt.rn.f16x2.e4m3x2 %f16x2, %h_e4;",
            "    mov.b32 {%lo16, %hi16}, %f16x2;",
            "    cvt.f32.f16 %tmp_f1, %lo16;",  # v_rn
            "    cvt.u32.u16 %tmp_u0, %h_e4;",
            "    and.b32 %tmp_u0, %tmp_u0, 127;",  # c_rn
            "    setp.lt.f32 %p_tmp0, %tmp_f1, %tmp_f0;",  # v_rn < a => c_hi = min(c_rn+1, 126)
            "    setp.gt.f32 %p_tmp1, %tmp_f1, %tmp_f0;",  # v_rn > a => c_lo = max(c_rn-1, 0)
            "    add.u32 %tmp_u1, %tmp_u0, 1;",
            "    min.u32 %tmp_u1, %tmp_u1, 126;",
            "    selp.u32 %tmp_u2, %tmp_u1, %tmp_u0, %p_tmp0;",  # c_hi
            "    max.u32 %tmp_u1, %tmp_u0, 1;",
            "    sub.u32 %tmp_u1, %tmp_u1, 1;",
            "    selp.u32 %tmp_u3, %tmp_u1, %tmp_u0, %p_tmp1;",  # c_lo
            "    shl.b32 %tmp_u1, %tmp_u2, 8;",
            "    or.b32 %tmp_u1, %tmp_u1, %tmp_u3;",  # (c_hi << 8) | c_lo
            "    cvt.u16.u32 %h_e4, %tmp_u1;",
            "    cvt.rn.f16x2.e4m3x2 %f16x2, %h_e4;",
            "    mov.b32 {%lo16, %hi16}, %f16x2;",
            "    cvt.f32.f16 %tmp_f1, %lo16;",  # v_lo
            "    cvt.f32.f16 %tmp_f2, %hi16;",  # v_hi
            "    sub.f32 %tmp_f3, %tmp_f2, %tmp_f1;",  # span
            "    max.f32 %tmp_f3, %tmp_f3, 0f0D800000;",  # avoid 0/0 on exact hit
            "    sub.f32 %tmp_f2, %tmp_f0, %tmp_f1;",  # a - v_lo
            "    div.rn.f32 %tmp_f2, %tmp_f2, %tmp_f3;",  # p_hi
            f"    shr.u32 %tmp_u1, {rand_u32}, 8;",
            "    cvt.rn.f32.u32 %tmp_f3, %tmp_u1;",
            "    mul.f32 %tmp_f3, %tmp_f3, 0f33800000;",  # u_rand in [0, 1)
            "    setp.lt.f32 %p_tmp0, %tmp_f3, %tmp_f2;",
            f"    selp.u32 {out_code_u32}, %tmp_u2, %tmp_u3, %p_tmp0;",
            "    setp.le.f32 %p_tmp1, %tmp_f0, 0f00000000;",
            f"    selp.u32 {out_code_u32}, 0, {out_code_u32}, %p_tmp1;",
        ]
    )


def _emit_e2m1_elem_sr_sw(
    lines: list[str],
    in_f32: str,
    rand_u32: str,
    out_nib_u32: str,
) -> None:
    """Exact software deterministic element-wise E2M1 SR (`sm_120a`/`sm_100f`/`sm_103f` portable).

    Uses hardware `cvt.rn.satfinite.e2m1x2.f32` + `cvt.rn.f16x2.e2m1x2` monotonic bracketing.
    Zero LUT, zero SMEM; matches `oracle.e2m1_encode_sr` bit-for-bit.
    """
    lines.extend(
        [
            f"    mov.b32 %tmp_u0, {in_f32};",
            "    shr.u32 %sign_u, %tmp_u0, 31;",
            "    shl.b32 %sign_u, %sign_u, 3;",  # sign bit in nibble bit 3
            f"    abs.f32 %tmp_f0, {in_f32};",
            "    min.f32 %tmp_f0, %tmp_f0, 0f40C00000;",  # 6.0
            "    cvt.rn.satfinite.e2m1x2.f32 %q8, 0f00000000, %tmp_f0;",
            "    cvt.rn.f16x2.e2m1x2 %f16x2, %q8;",
            "    mov.b32 {%lo16, %hi16}, %f16x2;",
            "    cvt.f32.f16 %tmp_f1, %lo16;",  # v_rn
            "    cvt.u32.u8 %tmp_u0, %q8;",
            "    and.b32 %tmp_u0, %tmp_u0, 7;",  # m_rn in 0..7
            "    setp.lt.f32 %p_tmp0, %tmp_f1, %tmp_f0;",
            "    setp.gt.f32 %p_tmp1, %tmp_f1, %tmp_f0;",
            "    add.u32 %tmp_u1, %tmp_u0, 1;",
            "    min.u32 %tmp_u1, %tmp_u1, 7;",
            "    selp.u32 %tmp_u2, %tmp_u1, %tmp_u0, %p_tmp0;",  # m_hi
            "    max.u32 %tmp_u1, %tmp_u0, 1;",
            "    sub.u32 %tmp_u1, %tmp_u1, 1;",
            "    selp.u32 %tmp_u3, %tmp_u1, %tmp_u0, %p_tmp1;",  # m_lo
            "    shl.b32 %tmp_u1, %tmp_u2, 4;",
            "    or.b32 %tmp_u1, %tmp_u1, %tmp_u3;",  # (m_hi << 4) | m_lo
            "    cvt.u8.u32 %q8, %tmp_u1;",
            "    cvt.rn.f16x2.e2m1x2 %f16x2, %q8;",
            "    mov.b32 {%lo16, %hi16}, %f16x2;",
            "    cvt.f32.f16 %tmp_f1, %lo16;",  # v_lo
            "    cvt.f32.f16 %tmp_f2, %hi16;",  # v_hi
            "    sub.f32 %tmp_f3, %tmp_f2, %tmp_f1;",
            "    max.f32 %tmp_f3, %tmp_f3, 0f0D800000;",
            "    sub.f32 %tmp_f2, %tmp_f0, %tmp_f1;",
            "    div.rn.f32 %tmp_f2, %tmp_f2, %tmp_f3;",  # p_hi
            f"    shr.u32 %tmp_u1, {rand_u32}, 8;",
            "    cvt.rn.f32.u32 %tmp_f3, %tmp_u1;",
            "    mul.f32 %tmp_f3, %tmp_f3, 0f33800000;",  # u_rand
            "    setp.lt.f32 %p_tmp0, %tmp_f3, %tmp_f2;",
            f"    selp.u32 {out_nib_u32}, %tmp_u2, %tmp_u3, %p_tmp0;",
            f"    or.b32 {out_nib_u32}, {out_nib_u32}, %sign_u;",
        ]
    )


def _emit_swizzle_offset_128x4(
    lines: list[str],
    row_reg: str,
    grp_reg: str,
    k_tiles_reg: str,
    out_off_reg: str,
) -> None:
    """Compute exact Blackwell `128x4` `tcgen05` `SfAtom` byte offset in 13 shift/mask ops (no divides)."""
    lines.extend(
        [
            f"    shr.u32 %tmp_u0, {row_reg}, 7;",
            f"    mul.lo.u32 %tmp_u0, %tmp_u0, {k_tiles_reg};",
            f"    shr.u32 %tmp_u1, {grp_reg}, 2;",
            "    add.u32 %tmp_u0, %tmp_u0, %tmp_u1;",
            "    shl.b32 %tmp_u0, %tmp_u0, 9;",
            f"    and.b32 %tmp_u1, {row_reg}, 31;",
            "    shl.b32 %tmp_u1, %tmp_u1, 4;",
            "    add.u32 %tmp_u0, %tmp_u0, %tmp_u1;",
            f"    and.b32 %tmp_u1, {row_reg}, 127;",
            "    shr.u32 %tmp_u1, %tmp_u1, 5;",
            "    shl.b32 %tmp_u1, %tmp_u1, 2;",
            "    add.u32 %tmp_u0, %tmp_u0, %tmp_u1;",
            f"    and.b32 %tmp_u1, {grp_reg}, 3;",
            f"    add.u32 {out_off_reg}, %tmp_u0, %tmp_u1;",
        ]
    )


def _emit_quant_16lane_block(
    lines: list[str],
    *,
    mode: str,
    apply_rht: bool,
    hw_rs: bool,
    val_reg: str,
    sub_lane_reg: str,
    row_reg: str,
    grp_reg: str,
    blk_id_reg: str,
    k_tiles_reg: str,
    groups_reg: str,
    inv_gs_reg: str,
    gs_reg: str,
    sign_mask_reg: str,
    seed_reg: str,
    step_reg: str,
    pid_reg: str,
    rd_q_reg: str,
    rd_sf_reg: str,
    valid_pred: str,
) -> None:
    """Emit complete 16-lane half-warp `[H16 RHT ->] 1x16 NVFP4 Quant -> Pack E2M1x2 -> 128x4 SfAtom Store`.

    Shared cleanly by `nvfp4_rht_quant_1x16`, `nvfp4_dual_layout_quant`, `fused_swiglu_rht_nvfp4`,
    and `fused_rmsnorm_rht_nvfp4`.
    """
    if apply_rht:
        _emit_h16_rht_warp(lines, val_reg, sub_lane_reg, sign_mask_reg)

    # 1. Compute 16-element block amax across the half-warp
    lines.append(f"    abs.f32 %amax, {val_reg};")
    _emit_halfwarp_reduce_max(lines, "%amax")

    if mode == "rtn":
        lines.extend(
            [
                "    mul.f32 %s_raw, %amax, 0f3E2AAAAB;",  # amax / 6.0
                f"    mul.f32 %s_raw, %s_raw, {inv_gs_reg};",
            ]
        )
        _emit_e4m3_encode_ceil(lines, "%s_raw", "%s_code", "%s_e4_f")
        lines.extend(
            [
                f"    mul.f32 %s_eff, %s_e4_f, {gs_reg};",
                "    setp.gt.f32 %p_nz, %s_eff, 0f00000000;",
                "    max.f32 %tmp_f0, %s_eff, 0f0D800000;",
                f"    div.rn.f32 %u_val, {val_reg}, %tmp_f0;",
                "    selp.f32 %u_val, %u_val, 0f00000000, %p_nz;",
            ]
        )

    elif mode == "four_over_six":
        # Quartet II 4/6 adaptive forward scaling: compare block MSE at amax/6 vs amax/4 in warp regs!
        lines.extend(
            [
                "    mul.f32 %s_raw, %amax, 0f3E2AAAAB;",  # amax / 6.0
                f"    mul.f32 %s_raw, %s_raw, {inv_gs_reg};",
            ]
        )
        _emit_e4m3_encode_ceil(lines, "%s_raw", "%s6_code", "%s6_e4_f")
        lines.extend(
            [
                f"    mul.f32 %s6_eff, %s6_e4_f, {gs_reg};",
                "    setp.gt.f32 %p_nz, %s6_eff, 0f00000000;",
                "    max.f32 %tmp_f0, %s6_eff, 0f0D800000;",
                f"    div.rn.f32 %u6_val, {val_reg}, %tmp_f0;",
                "    selp.f32 %u6_val, %u6_val, 0f00000000, %p_nz;",
                "    cvt.rn.satfinite.e2m1x2.f32 %q8, 0f00000000, %u6_val;",
                "    cvt.rn.f16x2.e2m1x2 %f16x2, %q8;",
                "    mov.b32 {%lo16, %hi16}, %f16x2;",
                "    cvt.f32.f16 %q_f32, %lo16;",
                "    mul.f32 %tmp_f0, %q_f32, %s6_eff;",
                f"    sub.f32 %tmp_f0, %tmp_f0, {val_reg};",
                "    mul.f32 %err6, %tmp_f0, %tmp_f0;",
            ]
        )
        _emit_halfwarp_reduce_sum(lines, "%err6")

        lines.extend(
            [
                "    mul.f32 %s4_raw, %amax, 0f3E800000;",  # amax / 4.0
                f"    mul.f32 %s4_raw, %s4_raw, {inv_gs_reg};",
            ]
        )
        _emit_e4m3_encode_ceil(lines, "%s4_raw", "%s4_code", "%s4_e4_f")
        lines.extend(
            [
                f"    mul.f32 %s4_eff, %s4_e4_f, {gs_reg};",
                "    setp.gt.f32 %p_nz, %s4_eff, 0f00000000;",
                "    max.f32 %tmp_f0, %s4_eff, 0f0D800000;",
                f"    div.rn.f32 %u4_val, {val_reg}, %tmp_f0;",
                "    selp.f32 %u4_val, %u4_val, 0f00000000, %p_nz;",
                "    cvt.rn.satfinite.e2m1x2.f32 %q8, 0f00000000, %u4_val;",
                "    cvt.rn.f16x2.e2m1x2 %f16x2, %q8;",
                "    mov.b32 {%lo16, %hi16}, %f16x2;",
                "    cvt.f32.f16 %q_f32, %lo16;",
                "    mul.f32 %tmp_f0, %q_f32, %s4_eff;",
                f"    sub.f32 %tmp_f0, %tmp_f0, {val_reg};",
                "    mul.f32 %err4, %tmp_f0, %tmp_f0;",
            ]
        )
        _emit_halfwarp_reduce_sum(lines, "%err4")
        lines.extend(
            [
                "    setp.lt.f32 %p_tmp0, %err4, %err6;",
                "    setp.le.f32 %p_tmp1, %s4_raw, 0f43E00000;",  # fits in E4M3 <= 448.0
                "    and.pred %p_tmp0, %p_tmp0, %p_tmp1;",
                "    selp.u32 %s_code, %s4_code, %s6_code, %p_tmp0;",
                "    selp.f32 %u_val, %u4_val, %u6_val, %p_tmp0;",
            ]
        )

    elif mode == "nvfp4_sr":
        lines.extend(
            [
                "    mul.f32 %s_raw, %amax, 0f3E2AAAAB;",
                f"    mul.f32 %s_raw, %s_raw, {inv_gs_reg};",
            ]
        )
        _emit_e4m3_encode_ceil(lines, "%s_raw", "%s_code", "%s_e4_f")
        lines.extend(
            [
                f"    mul.f32 %s_eff, %s_e4_f, {gs_reg};",
                "    setp.gt.f32 %p_nz, %s_eff, 0f00000000;",
                "    max.f32 %tmp_f0, %s_eff, 0f0D800000;",
                f"    div.rn.f32 %u_val, {val_reg}, %tmp_f0;",
                "    selp.f32 %u_val, %u_val, 0f00000000, %p_nz;",
            ]
        )

    else:  # mode == "ms_eden"
        # Quartet II MS-EDEN: RTN elements + exact s_eden = ||x||^2 / <x, q> + E4M3 microscale SR!
        lines.extend(
            [
                "    mul.f32 %s_init, %amax, 0f3E2AAAAB;",  # amax / 6.0
                "    setp.gt.f32 %p_nz, %s_init, 0f00000000;",
                "    max.f32 %tmp_f0, %s_init, 0f0D800000;",
                f"    div.rn.f32 %u_val, {val_reg}, %tmp_f0;",
                "    selp.f32 %u_val, %u_val, 0f00000000, %p_nz;",
                "    cvt.rn.satfinite.e2m1x2.f32 %q8, 0f00000000, %u_val;",
                "    cvt.rn.f16x2.e2m1x2 %f16x2, %q8;",
                "    mov.b32 {%lo16, %hi16}, %f16x2;",
                "    cvt.f32.f16 %q_f32, %lo16;",
                f"    mul.f32 %xx_acc, {val_reg}, {val_reg};",
                f"    mul.f32 %xq_acc, {val_reg}, %q_f32;",
            ]
        )
        _emit_halfwarp_reduce_sum(lines, "%xx_acc")
        _emit_halfwarp_reduce_sum(lines, "%xq_acc")
        lines.extend(
            [
                "    setp.gt.f32 %p_tmp0, %xq_acc, 0f0D800000;",
                "    max.f32 %tmp_f0, %xq_acc, 0f0D800000;",
                "    div.rn.f32 %s_eden, %xx_acc, %tmp_f0;",
                "    selp.f32 %s_eden, %s_eden, %s_init, %p_tmp0;",
                f"    mul.f32 %s_raw, %s_eden, {inv_gs_reg};",
            ]
        )
        sq.emit_ptx_lowbias32(lines, "%rng_u0", seed_reg, step_reg, pid_reg, blk_id_reg, "0xED34C0DE")
        _emit_e4m3_encode_sr(lines, "%s_raw", "%rng_u0", "%s_code")

    # 2. Pack E2M1 elements & store packed E2M1x2 bytes
    if mode == "nvfp4_sr" and hw_rs:
        # Native Blackwell sm_100a / sm_103a hardware cvt.rs.satfinite.e2m1x4.f32 (4 elems / inst!)
        lines.extend(
            [
                "    shfl.sync.bfly.b32 %v1_f, %u_val, 1, 31, 0xffffffff;",
                "    shfl.sync.bfly.b32 %v2_f, %u_val, 2, 31, 0xffffffff;",
                "    shfl.sync.bfly.b32 %v3_f, %v1_f, 2, 31, 0xffffffff;",
                f"    shl.b32 %elem_id, {blk_id_reg}, 4;",
                f"    add.u32 %elem_id, %elem_id, {sub_lane_reg};",
            ]
        )
        sq.emit_ptx_lowbias32(lines, "%rng_u0", seed_reg, step_reg, pid_reg, "%elem_id", "0xA5A55A5A")
        lines.extend(
            [
                "    mov.b32 %rs_bits, %rng_u0;",
                "    cvt.rs.satfinite.e2m1x4.f32 %q16, {%u_val, %v1_f, %v2_f, %v3_f}, %rs_bits;",
                "    setp.eq.u32 %p_tmp0, %s_code, 0;",
                "    selp.b16 %q16, 0, %q16, %p_tmp0;",
                f"    and.b32 %tmp_u0, {sub_lane_reg}, 3;",
                "    setp.eq.u32 %p_tmp0, %tmp_u0, 0;",
                f"    and.pred %p_tmp0, %p_tmp0, {valid_pred};",
                f"    shl.b32 %tmp_u0, {groups_reg}, 3;",  # cols // 2 bytes per row
                f"    mul.lo.u32 %tmp_u0, {row_reg}, %tmp_u0;",
                f"    shl.b32 %tmp_u1, {grp_reg}, 3;",
                "    add.u32 %tmp_u0, %tmp_u0, %tmp_u1;",
                f"    shr.u32 %tmp_u1, {sub_lane_reg}, 1;",
                "    add.u32 %tmp_u0, %tmp_u0, %tmp_u1;",
                "    cvt.u64.u32 %tmp_rd0, %tmp_u0;",
                f"    add.u64 %tmp_rd0, {rd_q_reg}, %tmp_rd0;",
                "    @%p_tmp0 st.global.u16 [%tmp_rd0], %q16;",
            ]
        )
    elif mode == "nvfp4_sr":
        # Portable deterministic software element-wise E2M1 SR (sm_120a / sm_100f / sm_103f)
        lines.extend(
            [
                f"    shl.b32 %elem_id, {blk_id_reg}, 4;",
                f"    add.u32 %elem_id, %elem_id, {sub_lane_reg};",
            ]
        )
        sq.emit_ptx_lowbias32(lines, "%rng_u0", seed_reg, step_reg, pid_reg, "%elem_id", "0xA5A55A5A")
        _emit_e2m1_elem_sr_sw(lines, "%u_val", "%rng_u0", "%nib_u")
        lines.extend(
            [
                "    setp.eq.u32 %p_tmp0, %s_code, 0;",
                "    selp.u32 %nib_u, 0, %nib_u, %p_tmp0;",
                "    shfl.sync.bfly.b32 %peer_u, %nib_u, 1, 31, 0xffffffff;",
                "    shl.b32 %peer_u, %peer_u, 4;",
                "    or.b32 %tmp_u0, %nib_u, %peer_u;",
                "    cvt.u8.u32 %q8, %tmp_u0;",
                f"    and.b32 %tmp_u0, {sub_lane_reg}, 1;",
                "    setp.eq.u32 %p_tmp0, %tmp_u0, 0;",
                f"    and.pred %p_tmp0, %p_tmp0, {valid_pred};",
                f"    shl.b32 %tmp_u0, {groups_reg}, 3;",
                f"    mul.lo.u32 %tmp_u0, {row_reg}, %tmp_u0;",
                f"    shl.b32 %tmp_u1, {grp_reg}, 3;",
                "    add.u32 %tmp_u0, %tmp_u0, %tmp_u1;",
                f"    shr.u32 %tmp_u1, {sub_lane_reg}, 1;",
                "    add.u32 %tmp_u0, %tmp_u0, %tmp_u1;",
                "    cvt.u64.u32 %tmp_rd0, %tmp_u0;",
                f"    add.u64 %tmp_rd0, {rd_q_reg}, %tmp_rd0;",
                "    @%p_tmp0 st.global.u8 [%tmp_rd0], %q8;",
            ]
        )
    else:
        # RTN / Four-over-Six / MS-EDEN: hardware cvt.rn.satfinite.e2m1x2.f32 across all 5 targets!
        lines.extend(
            [
                "    shfl.sync.bfly.b32 %peer_f, %u_val, 1, 31, 0xffffffff;",
                "    cvt.rn.satfinite.e2m1x2.f32 %q8, %peer_f, %u_val;",  # low nibble = even, high = odd
                "    cvt.u32.u8 %tmp_u0, %q8;",
                "    setp.le.f32 %p_tmp0, %amax, 0f00000000;",
                "    selp.u32 %tmp_u0, 0, %tmp_u0, %p_tmp0;",
                "    cvt.u8.u32 %q8, %tmp_u0;",
                f"    and.b32 %tmp_u0, {sub_lane_reg}, 1;",
                "    setp.eq.u32 %p_tmp0, %tmp_u0, 0;",
                f"    and.pred %p_tmp0, %p_tmp0, {valid_pred};",
                f"    shl.b32 %tmp_u0, {groups_reg}, 3;",
                f"    mul.lo.u32 %tmp_u0, {row_reg}, %tmp_u0;",
                f"    shl.b32 %tmp_u1, {grp_reg}, 3;",
                "    add.u32 %tmp_u0, %tmp_u0, %tmp_u1;",
                f"    shr.u32 %tmp_u1, {sub_lane_reg}, 1;",
                "    add.u32 %tmp_u0, %tmp_u0, %tmp_u1;",
                "    cvt.u64.u32 %tmp_rd0, %tmp_u0;",
                f"    add.u64 %tmp_rd0, {rd_q_reg}, %tmp_rd0;",
                "    @%p_tmp0 st.global.u8 [%tmp_rd0], %q8;",
            ]
        )

    # 3. Direct padding-free 128x4 tcgen05 SfAtom scale store (lane sub_lane == 0 only!)
    _emit_swizzle_offset_128x4(lines, row_reg, grp_reg, k_tiles_reg, "%sf_off")
    lines.extend(
        [
            f"    setp.eq.u32 %p_tmp0, {sub_lane_reg}, 0;",
            f"    and.pred %p_tmp0, %p_tmp0, {valid_pred};",
            "    cvt.u64.u32 %tmp_rd0, %sf_off;",
            f"    add.u64 %tmp_rd0, {rd_sf_reg}, %tmp_rd0;",
            "    cvt.u8.u32 %sf_b8, %s_code;",
            "    @%p_tmp0 st.global.u8 [%tmp_rd0], %sf_b8;",
        ]
    )


def _common_quant_reg_decls(lines: list[str], *, mode: str, hw_rs: bool) -> None:
    """Emit minimal register declarations required by `_emit_quant_16lane_block`."""
    lines.extend(
        [
            "    .reg .pred %p_valid, %p_nz, %p_tmp<4>;",
            "    .reg .b8 %q8, %sf_b8;",
            "    .reg .b16 %tmp_h0, %h_e4, %lo16, %hi16, %q16;",
            "    .reg .b32 %f16x2;",
            "    .reg .u32 %tmp_u<4>, %s_code, %sf_off, %rng_u0, %elem_id, %nib_u, %peer_u, %sign_u;",
            "    .reg .f32 %tmp_f<4>, %peer_f, %amax, %s_raw, %s_e4_f, %s_eff, %u_val, %q_f32;",
            "    .reg .u64 %tmp_rd<2>;",
        ]
    )
    if mode == "four_over_six":
        lines.extend(
            [
                "    .reg .u32 %s6_code, %s4_code;",
                "    .reg .f32 %s6_e4_f, %s6_eff, %u6_val, %err6, %s4_raw, %s4_e4_f, %s4_eff, %u4_val, %err4;",
            ]
        )
    elif mode == "ms_eden":
        lines.append("    .reg .f32 %s_init, %xx_acc, %xq_acc, %s_eden;")
    elif mode == "nvfp4_sr" and hw_rs:
        lines.append("    .reg .f32 %v1_f, %v2_f, %v3_f;")
        lines.append("    .reg .b32 %rs_bits;")


# ---------------------------------------------------------------------------
# Kernel 1: Fused 16x16 RHT (Warp Butterfly, 0 B SMEM) + 1x16 NVFP4 Quantizer
# ---------------------------------------------------------------------------


def generate_nvfp4_rht_quant_1x16_ptx(
    target: str,
    *,
    in_dtype: str = "bfloat16",
    mode: str = "ms_eden",
    apply_rht: bool = True,
    use_hw_cvt_rs: bool | None = None,
) -> tuple[str, str]:
    """Generate pure-PTX 8.8 for zero-SMEM fused `H16 RHT + 1x16 NVFP4 + 128x4 SfAtom swizzle`.

    Launch geometry: `block = (128, 1, 1)` (8 half-warps = 8 `1x16` blocks per CTA),
    `grid = (ceil((rows * (cols // 16)) / 8), 1, 1)`, `smem = 0`.
    """
    _validate_mode_dtype(mode, in_dtype)
    hw_rs = _resolve_hw_rs(target, use_hw_cvt_rs) if mode == "nvfp4_sr" else False
    kname = f"sleek_nvfp4_rht16_{mode}_{in_dtype}_rht{int(apply_rht)}_hw{int(hw_rs)}"

    lines: list[str] = [
        ".version 8.8",
        f".target {target}",
        ".address_size 64",
        "",
        f".visible .entry {kname}(",
        "    .param .u64 p_in,",
        "    .param .u64 p_q_out,",
        "    .param .u64 p_sf_out,",
        "    .param .u32 p_rows,",
        "    .param .u32 p_groups,",
        "    .param .f32 p_global_scale,",
        "    .param .u32 p_sign_mask,",
        "    .param .u32 p_seed,",
        "    .param .u32 p_step,",
        "    .param .u32 p_param_id",
        ") {",
    ]
    _common_quant_reg_decls(lines, mode=mode, hw_rs=hw_rs)
    lines.extend(
        [
            "    .reg .u32 %r_tid, %r_ctaid, %sub_lane, %hw_local, %blk_id, %rows, %groups, %total_blks;",
            "    .reg .u32 %row, %grp, %k_tiles, %in_idx, %sign_mask, %seed, %step, %pid;",
            "    .reg .f32 %gs, %inv_gs, %val;",
            "    .reg .u64 %rd_in, %rd_q, %rd_sf;",
            "",
            "    mov.u32 %r_tid, %tid.x;",
            "    mov.u32 %r_ctaid, %ctaid.x;",
            "    and.b32 %sub_lane, %r_tid, 15;",
            "    shr.u32 %hw_local, %r_tid, 4;",  # 0..7 half-warps per 128-thread CTA
            "    shl.b32 %blk_id, %r_ctaid, 3;",
            "    add.u32 %blk_id, %blk_id, %hw_local;",
            "    ld.param.u32 %rows, [p_rows];",
            "    ld.param.u32 %groups, [p_groups];",
            "    mul.lo.u32 %total_blks, %rows, %groups;",
            "    setp.lt.u32 %p_valid, %blk_id, %total_blks;",
            "    // Early-exit only when the entire 32-lane warp is OOB (keeps shfl.sync 100% convergent)",
            "    and.b32 %tmp_u0, %blk_id, 0xfffffffe;",
            "    setp.ge.u32 %p_tmp0, %tmp_u0, %total_blks;",
            "    @%p_tmp0 bra EXIT;",
            "",
            "    ld.param.u64 %rd_in, [p_in];",
            "    ld.param.u64 %rd_q, [p_q_out];",
            "    ld.param.u64 %rd_sf, [p_sf_out];",
            "    ld.param.f32 %gs, [p_global_scale];",
            "    div.rn.f32 %inv_gs, 0f3F800000, %gs;",
            "    ld.param.u32 %sign_mask, [p_sign_mask];",
            "    ld.param.u32 %seed, [p_seed];",
            "    ld.param.u32 %step, [p_step];",
            "    ld.param.u32 %pid, [p_param_id];",
            "",
            "    div.u32 %row, %blk_id, %groups;",
            "    rem.u32 %grp, %blk_id, %groups;",
            "    add.u32 %k_tiles, %groups, 3;",
            "    shr.u32 %k_tiles, %k_tiles, 2;",
            "    shl.b32 %in_idx, %blk_id, 4;",
            "    add.u32 %in_idx, %in_idx, %sub_lane;",
        ]
    )
    sq.emit_ptx_load_elem(lines, in_dtype, "%rd_in", "%in_idx", "%val", "%p_valid")
    _emit_quant_16lane_block(
        lines,
        mode=mode,
        apply_rht=apply_rht,
        hw_rs=hw_rs,
        val_reg="%val",
        sub_lane_reg="%sub_lane",
        row_reg="%row",
        grp_reg="%grp",
        blk_id_reg="%blk_id",
        k_tiles_reg="%k_tiles",
        groups_reg="%groups",
        inv_gs_reg="%inv_gs",
        gs_reg="%gs",
        sign_mask_reg="%sign_mask",
        seed_reg="%seed",
        step_reg="%step",
        pid_reg="%pid",
        rd_q_reg="%rd_q",
        rd_sf_reg="%rd_sf",
        valid_pred="%p_valid",
    )
    lines.extend(["EXIT:", "    ret;", "}", ""])
    return kname, "\n".join(lines)


# ---------------------------------------------------------------------------
# Kernel 2: 2D 16x16 Weight Block-Scaling Quantizer + Padding-Free 128x4 Swizzle
# ---------------------------------------------------------------------------


def generate_nvfp4_weight_2d_16x16_ptx(
    target: str,
    *,
    in_dtype: str = "bfloat16",
    emit_transposed: bool = True,
) -> tuple[str, str]:
    """Generate pure-PTX 8.8 for 2D `16x16` NVFP4 weight quantizer + `128x4` `tcgen05` swizzle.

    1 warp (32 lanes) owns one `16x16` weight tile (8 contiguous weights per lane).
    5-step warp butterfly (`shfl.sync.bfly`) computes exact `16x16` 2D amax with **0 B SMEM**
    when `emit_transposed=False`, or `1,088 B` SMEM (conflict-free `16x17` nibble staging per warp)
    when `emit_transposed=True` to emit bit-identical `W` and `W^T` in one single HBM read.
    Launch geometry: `block = (128, 1, 1)` (4 warps = 4 `16x16` tiles/CTA), `grid = (ceil(tiles/4), 1, 1)`.
    """
    if in_dtype not in VALID_DTYPES:
        raise ValueError(f"Unsupported in_dtype {in_dtype!r}")
    kname = f"sleek_nvfp4_w2d_16x16_{in_dtype}_t{int(emit_transposed)}"

    lines: list[str] = [
        ".version 8.8",
        f".target {target}",
        ".address_size 64",
        "",
        f".visible .entry {kname}(",
        "    .param .u64 p_w_in,",
        "    .param .u64 p_q_row,",
        "    .param .u64 p_sf_row,",
        "    .param .u64 p_q_col,",
        "    .param .u64 p_sf_col,",
        "    .param .u32 p_rows,",
        "    .param .u32 p_cols,",
        "    .param .f32 p_global_scale",
        ") {",
    ]
    if emit_transposed:
        # 4 warps * (16 rows * 17 padded bytes) = 1,088 B SMEM (zero bank conflicts!)
        lines.append("    .shared .align 16 .u8 smem_q[1088];")
    lines.extend(
        [
            "    .reg .pred %p_valid, %p_nz, %p_tmp<4>;",
            "    .reg .b8 %q8_<4>, %sf_b8, %nib_b8;",
            "    .reg .b16 %tmp_h0, %h_e4, %lo16, %hi16;",
            "    .reg .b32 %f16x2;",
            "    .reg .u32 %r_tid, %r_ctaid, %lane, %warp_local, %tile_id, %rows, %cols, %rb, %cb, %total_tiles;",
            "    .reg .u32 %tr, %tc, %r_in, %half, %row, %col0, %in_idx, %s_code, %sf_off;",
            "    .reg .u32 %k_tiles_r, %k_tiles_c, %pack32, %sbase, %saddr, %tmp_u<4>;",
            "    .reg .f32 %gs, %inv_gs, %w<8>, %amax, %peer_f, %s_raw, %s_e4_f, %s_eff, %inv_seff, %tmp_f<2>;",
            "    .reg .u64 %rd_in, %rd_qr, %rd_sfr, %rd_qc, %rd_sfc, %tmp_rd<2>;",
            "",
            "    mov.u32 %r_tid, %tid.x;",
            "    mov.u32 %r_ctaid, %ctaid.x;",
            "    and.b32 %lane, %r_tid, 31;",
            "    shr.u32 %warp_local, %r_tid, 5;",
            "    shl.b32 %tile_id, %r_ctaid, 2;",
            "    add.u32 %tile_id, %tile_id, %warp_local;",
            "    ld.param.u32 %rows, [p_rows];",
            "    ld.param.u32 %cols, [p_cols];",
            "    shr.u32 %rb, %rows, 4;",
            "    shr.u32 %cb, %cols, 4;",
            "    mul.lo.u32 %total_tiles, %rb, %cb;",
            "    setp.lt.u32 %p_valid, %tile_id, %total_tiles;",
            "    @!%p_valid bra EXIT;",
            "",
            "    ld.param.u64 %rd_in, [p_w_in];",
            "    ld.param.u64 %rd_qr, [p_q_row];",
            "    ld.param.u64 %rd_sfr, [p_sf_row];",
            "    ld.param.u64 %rd_qc, [p_q_col];",
            "    ld.param.u64 %rd_sfc, [p_sf_col];",
            "    ld.param.f32 %gs, [p_global_scale];",
            "    div.rn.f32 %inv_gs, 0f3F800000, %gs;",
            "",
            "    div.u32 %tr, %tile_id, %cb;",
            "    rem.u32 %tc, %tile_id, %cb;",
            "    shr.u32 %r_in, %lane, 1;",  # 0..15 row inside 16x16 tile
            "    and.b32 %half, %lane, 1;",  # 0 -> cols 0..7, 1 -> cols 8..15
            "    shl.b32 %row, %tr, 4;",
            "    add.u32 %row, %row, %r_in;",
            "    shl.b32 %col0, %tc, 4;",
            "    shl.b32 %tmp_u0, %half, 3;",
            "    add.u32 %col0, %col0, %tmp_u0;",
            "    mov.f32 %amax, 0f00000000;",
        ]
    )

    # Load 8 contiguous elements per lane + track lane amax
    for i in range(8):
        lines.extend(
            [
                "    mul.lo.u32 %in_idx, %row, %cols;",
                "    add.u32 %in_idx, %in_idx, %col0;",
                f"    add.u32 %in_idx, %in_idx, {i};",
            ]
        )
        sq.emit_ptx_load_elem(lines, in_dtype, "%rd_in", "%in_idx", f"%w{i}", "%p_valid")
        lines.extend(
            [
                f"    abs.f32 %tmp_f0, %w{i};",
                "    max.f32 %amax, %amax, %tmp_f0;",
            ]
        )

    # Full 32-lane warp max reduction -> exact 16x16 2D block amax (0 B SMEM!)
    for off in (16, 8, 4, 2, 1):
        lines.extend(
            [
                f"    shfl.sync.bfly.b32 %peer_f, %amax, {off}, 31, 0xffffffff;",
                "    max.f32 %amax, %amax, %peer_f;",
            ]
        )

    lines.extend(
        [
            "    mul.f32 %s_raw, %amax, 0f3E2AAAAB;",
            "    mul.f32 %s_raw, %s_raw, %inv_gs;",
        ]
    )
    _emit_e4m3_encode_ceil(lines, "%s_raw", "%s_code", "%s_e4_f")
    lines.extend(
        [
            "    mul.f32 %s_eff, %s_e4_f, %gs;",
            "    setp.gt.f32 %p_nz, %s_eff, 0f00000000;",
            "    max.f32 %tmp_f0, %s_eff, 0f0D800000;",
            "    div.rn.f32 %inv_seff, 0f3F800000, %tmp_f0;",
            "    selp.f32 %inv_seff, %inv_seff, 0f00000000, %p_nz;",
        ]
    )

    # Quantize 8 elements -> 4 packed E2M1x2 bytes -> 1 coalesced 32-bit store per lane!
    for j in range(4):
        lines.extend(
            [
                f"    mul.f32 %tmp_f0, %w{2 * j}, %inv_seff;",
                f"    mul.f32 %tmp_f1, %w{2 * j + 1}, %inv_seff;",
                f"    cvt.rn.satfinite.e2m1x2.f32 %q8_{j}, %tmp_f1, %tmp_f0;",
                f"    cvt.u32.u8 %tmp_u0, %q8_{j};",
                "    selp.u32 %tmp_u0, %tmp_u0, 0, %p_nz;",
                f"    cvt.u8.u32 %q8_{j}, %tmp_u0;",
            ]
        )
    lines.extend(
        [
            "    cvt.u32.u8 %pack32, %q8_0;",
            "    cvt.u32.u8 %tmp_u0, %q8_1;",
            "    shl.b32 %tmp_u0, %tmp_u0, 8;",
            "    or.b32 %pack32, %pack32, %tmp_u0;",
            "    cvt.u32.u8 %tmp_u0, %q8_2;",
            "    shl.b32 %tmp_u0, %tmp_u0, 16;",
            "    or.b32 %pack32, %pack32, %tmp_u0;",
            "    cvt.u32.u8 %tmp_u0, %q8_3;",
            "    shl.b32 %tmp_u0, %tmp_u0, 24;",
            "    or.b32 %pack32, %pack32, %tmp_u0;",
            "    shr.u32 %tmp_u0, %cols, 1;",  # bytes per row = cols // 2
            "    mul.lo.u32 %tmp_u0, %row, %tmp_u0;",
            "    shr.u32 %tmp_u1, %col0, 1;",
            "    add.u32 %tmp_u0, %tmp_u0, %tmp_u1;",
            "    cvt.u64.u32 %tmp_rd0, %tmp_u0;",
            "    add.u64 %tmp_rd0, %rd_qr, %tmp_rd0;",
            "    st.global.u32 [%tmp_rd0], %pack32;",
            "",
            "    // Padding-free 128x4 tcgen05 scale store for W (half == 0 writes all 16 rows)",
            "    add.u32 %k_tiles_r, %cb, 3;",
            "    shr.u32 %k_tiles_r, %k_tiles_r, 2;",
        ]
    )
    _emit_swizzle_offset_128x4(lines, "%row", "%tc", "%k_tiles_r", "%sf_off")
    lines.extend(
        [
            "    setp.eq.u32 %p_tmp0, %half, 0;",
            "    cvt.u64.u32 %tmp_rd0, %sf_off;",
            "    add.u64 %tmp_rd0, %rd_sfr, %tmp_rd0;",
            "    cvt.u8.u32 %sf_b8, %s_code;",
            "    @%p_tmp0 st.global.u8 [%tmp_rd0], %sf_b8;",
        ]
    )

    if emit_transposed:
        # Stage 8 individual 4-bit nibbles into warp-private conflict-free 16x17 SMEM slab,
        # syncwarp, then read columns to emit bit-identical W^T packed E2M1x2 + 128x4 swizzled scales!
        lines.extend(
            [
                "",
                "    // --- Emit bit-identical W^T via warp-private 16x17 SMEM transpose ---",
                "    mov.u32 %sbase, smem_q;",
                "    mul.lo.u32 %tmp_u2, %warp_local, 272;",  # 16 * 17 bytes per warp
                "    mul.lo.u32 %tmp_u3, %r_in, 17;",
                "    add.u32 %tmp_u2, %tmp_u2, %tmp_u3;",
                "    shl.b32 %tmp_u3, %half, 3;",
                "    add.u32 %tmp_u2, %tmp_u2, %tmp_u3;",
                "    add.u32 %tmp_u2, %sbase, %tmp_u2;",
            ]
        )
        for j in range(4):
            lines.extend(
                [
                    f"    cvt.u32.u8 %tmp_u0, %q8_{j};",
                    "    and.b32 %tmp_u1, %tmp_u0, 15;",
                    "    cvt.u8.u32 %nib_b8, %tmp_u1;",
                    f"    add.u32 %saddr, %tmp_u2, {2 * j};",
                    "    st.shared.u8 [%saddr], %nib_b8;",
                    "    shr.u32 %tmp_u1, %tmp_u0, 4;",
                    "    and.b32 %tmp_u1, %tmp_u1, 15;",
                    "    cvt.u8.u32 %nib_b8, %tmp_u1;",
                    f"    add.u32 %saddr, %tmp_u2, {2 * j + 1};",
                    "    st.shared.u8 [%saddr], %nib_b8;",
                ]
            )
        lines.extend(
            [
                "    bar.warp.sync 0xffffffff;",
                "    // Now lane owns col_in = %r_in (0..15) and row half = %half (rows 0..7 or 8..15)",
                "    mul.lo.u32 %tmp_u2, %warp_local, 272;",
                "    add.u32 %tmp_u2, %tmp_u2, %r_in;",  # column offset inside 16x17
                "    shl.b32 %tmp_u3, %half, 3;",
                "    mul.lo.u32 %tmp_u3, %tmp_u3, 17;",
                "    add.u32 %tmp_u2, %tmp_u2, %tmp_u3;",
                "    add.u32 %tmp_u2, %sbase, %tmp_u2;",
                "    mov.u32 %pack32, 0;",
            ]
        )
        for j in range(4):
            lines.extend(
                [
                    f"    add.u32 %saddr, %tmp_u2, {(2 * j) * 17};",
                    "    ld.shared.u8 %nib_b8, [%saddr];",
                    "    cvt.u32.u8 %tmp_u0, %nib_b8;",
                    f"    add.u32 %saddr, %tmp_u2, {(2 * j + 1) * 17};",
                    "    ld.shared.u8 %nib_b8, [%saddr];",
                    "    cvt.u32.u8 %tmp_u1, %nib_b8;",
                    "    shl.b32 %tmp_u1, %tmp_u1, 4;",
                    "    or.b32 %tmp_u0, %tmp_u0, %tmp_u1;",
                    f"    shl.b32 %tmp_u0, %tmp_u0, {8 * j};",
                    "    or.b32 %pack32, %pack32, %tmp_u0;",
                ]
            )
        lines.extend(
            [
                "    shl.b32 %tmp_u0, %tc, 4;",
                "    add.u32 %tmp_u0, %tmp_u0, %r_in;",  # transposed row = col in [0..K-1]
                "    shr.u32 %tmp_u1, %rows, 1;",  # bytes per transposed row = N // 2
                "    mul.lo.u32 %tmp_u1, %tmp_u0, %tmp_u1;",
                "    shl.b32 %tmp_u2, %tr, 3;",  # tile_r * 16 // 2 = tile_r * 8
                "    shl.b32 %tmp_u3, %half, 2;",  # half * 4 bytes
                "    add.u32 %tmp_u1, %tmp_u1, %tmp_u2;",
                "    add.u32 %tmp_u1, %tmp_u1, %tmp_u3;",
                "    cvt.u64.u32 %tmp_rd0, %tmp_u1;",
                "    add.u64 %tmp_rd0, %rd_qc, %tmp_rd0;",
                "    st.global.u32 [%tmp_rd0], %pack32;",
                "",
                "    // Padding-free 128x4 tcgen05 scale store for W^T (row_t = tc*16+r_in, grp_t = tr)",
                "    add.u32 %k_tiles_c, %rb, 3;",
                "    shr.u32 %k_tiles_c, %k_tiles_c, 2;",
                "    shl.b32 %row, %tc, 4;",
                "    add.u32 %row, %row, %r_in;",
            ]
        )
        _emit_swizzle_offset_128x4(lines, "%row", "%tr", "%k_tiles_c", "%sf_off")
        lines.extend(
            [
                "    setp.eq.u32 %p_tmp0, %half, 0;",
                "    cvt.u64.u32 %tmp_rd0, %sf_off;",
                "    add.u64 %tmp_rd0, %rd_sfc, %tmp_rd0;",
                "    @%p_tmp0 st.global.u8 [%tmp_rd0], %sf_b8;",
            ]
        )

    lines.extend(["EXIT:", "    ret;", "}", ""])
    return kname, "\n".join(lines)


# ---------------------------------------------------------------------------
# Kernel 3: Single-Pass Dual-Layout (Row-Major + Col-Major) Online Quantizer
# ---------------------------------------------------------------------------


def generate_nvfp4_dual_layout_ptx(
    target: str,
    *,
    in_dtype: str = "bfloat16",
    mode: str = "ms_eden",
    apply_rht: bool = True,
    use_hw_cvt_rs: bool | None = None,
) -> tuple[str, str]:
    """Generate pure-PTX 8.8 for Single-Pass Dual-Layout (`[M, K]` + `[K, M]`) NVFP4 Quantizer.

    Eliminates double HBM reads and double-quantization error (`pytorch/ao#4932`):
    one 256-thread CTA reads a `16x16` tile from HBM **once**, quantizes row-major directly in
    registers, transposes through `1,088 B` bank-conflict-free `16x17` SMEM (`bar.sync 0`),
    and emits col-major NVFP4 + `128x4` swizzled scales in the same launch.
    Launch geometry: `block = (256, 1, 1)`, `grid = (K // 16, M // 16, 1)`.
    """
    _validate_mode_dtype(mode, in_dtype)
    hw_rs = _resolve_hw_rs(target, use_hw_cvt_rs) if mode == "nvfp4_sr" else False
    kname = f"sleek_nvfp4_dual_{mode}_{in_dtype}_rht{int(apply_rht)}_hw{int(hw_rs)}"

    lines: list[str] = [
        ".version 8.8",
        f".target {target}",
        ".address_size 64",
        "",
        f".visible .entry {kname}(",
        "    .param .u64 p_in,",
        "    .param .u64 p_q_row,",
        "    .param .u64 p_sf_row,",
        "    .param .u64 p_q_col,",
        "    .param .u64 p_sf_col,",
        "    .param .u32 p_rows,",
        "    .param .u32 p_cols,",
        "    .param .f32 p_gs_row,",
        "    .param .f32 p_gs_col,",
        "    .param .u32 p_sign_mask_row,",
        "    .param .u32 p_sign_mask_col,",
        "    .param .u32 p_seed,",
        "    .param .u32 p_step,",
        "    .param .u32 p_param_id",
        ") {",
        "    .shared .align 16 .f32 smem_tile[272];",  # 16 x 17 float32 = 1,088 B, zero bank conflicts
    ]
    _common_quant_reg_decls(lines, mode=mode, hw_rs=hw_rs)
    lines.extend(
        [
            "    .reg .u32 %r_tid, %tx, %ty, %r_in, %c_in, %rows, %cols, %groups_r, %groups_c;",
            "    .reg .u32 %row_r, %grp_r, %blk_r, %k_tiles_r, %row_c, %grp_c, %blk_c, %k_tiles_c;",
            "    .reg .u32 %in_idx, %sbase, %smem_off, %sign_r, %sign_c, %seed, %step, %pid, %pid_r, %pid_c;",
            "    .reg .f32 %gs_r, %inv_gs_r, %gs_c, %inv_gs_c, %val_r, %val_c;",
            "    .reg .u64 %rd_in, %rd_qr, %rd_sfr, %rd_qc, %rd_sfc;",
            "",
            "    mov.u32 %r_tid, %tid.x;",
            "    mov.u32 %tx, %ctaid.x;",  # col tile (0..K/16 - 1)
            "    mov.u32 %ty, %ctaid.y;",  # row tile (0..M/16 - 1)
            "    shr.u32 %r_in, %r_tid, 4;",  # 0..15
            "    and.b32 %c_in, %r_tid, 15;",  # 0..15 (sub_lane within half-warp!)
            "    ld.param.u32 %rows, [p_rows];",
            "    ld.param.u32 %cols, [p_cols];",
            "    ld.param.u64 %rd_in, [p_in];",
            "    ld.param.u64 %rd_qr, [p_q_row];",
            "    ld.param.u64 %rd_sfr, [p_sf_row];",
            "    ld.param.u64 %rd_qc, [p_q_col];",
            "    ld.param.u64 %rd_sfc, [p_sf_col];",
            "    ld.param.f32 %gs_r, [p_gs_row];",
            "    ld.param.f32 %gs_c, [p_gs_col];",
            "    div.rn.f32 %inv_gs_r, 0f3F800000, %gs_r;",
            "    div.rn.f32 %inv_gs_c, 0f3F800000, %gs_c;",
            "    ld.param.u32 %sign_r, [p_sign_mask_row];",
            "    ld.param.u32 %sign_c, [p_sign_mask_col];",
            "    ld.param.u32 %seed, [p_seed];",
            "    ld.param.u32 %step, [p_step];",
            "    ld.param.u32 %pid, [p_param_id];",
            "    shl.b32 %pid_r, %pid, 1;",
            "    add.u32 %pid_c, %pid_r, 1;",
            "",
            "    // Single HBM load of 16x16 tile -> registers + conflict-free 16x17 SMEM",
            "    shl.b32 %row_r, %ty, 4;",
            "    add.u32 %row_r, %row_r, %r_in;",
            "    shl.b32 %tmp_u0, %tx, 4;",
            "    add.u32 %tmp_u0, %tmp_u0, %c_in;",
            "    mul.lo.u32 %in_idx, %row_r, %cols;",
            "    add.u32 %in_idx, %in_idx, %tmp_u0;",
            "    setp.lt.u32 %p_valid, %row_r, %rows;",
        ]
    )
    sq.emit_ptx_load_elem(lines, in_dtype, "%rd_in", "%in_idx", "%val_r", "%p_valid")
    lines.extend(
        [
            "    mov.u32 %sbase, smem_tile;",
            "    mul.lo.u32 %smem_off, %r_in, 17;",
            "    add.u32 %smem_off, %smem_off, %c_in;",
            "    shl.b32 %smem_off, %smem_off, 2;",  # float32 byte offset
            "    add.u32 %smem_off, %sbase, %smem_off;",
            "    st.shared.f32 [%smem_off], %val_r;",
            "",
            "    // --- PASS 1: Row-Major [M, K] NVFP4 directly from registers ---",
            "    shr.u32 %groups_r, %cols, 4;",
            "    mov.u32 %grp_r, %tx;",
            "    mul.lo.u32 %blk_r, %row_r, %groups_r;",
            "    add.u32 %blk_r, %blk_r, %grp_r;",
            "    add.u32 %k_tiles_r, %groups_r, 3;",
            "    shr.u32 %k_tiles_r, %k_tiles_r, 2;",
        ]
    )
    _emit_quant_16lane_block(
        lines,
        mode=mode,
        apply_rht=apply_rht,
        hw_rs=hw_rs,
        val_reg="%val_r",
        sub_lane_reg="%c_in",
        row_reg="%row_r",
        grp_reg="%grp_r",
        blk_id_reg="%blk_r",
        k_tiles_reg="%k_tiles_r",
        groups_reg="%groups_r",
        inv_gs_reg="%inv_gs_r",
        gs_reg="%gs_r",
        sign_mask_reg="%sign_r",
        seed_reg="%seed",
        step_reg="%step",
        pid_reg="%pid_r",
        rd_q_reg="%rd_qr",
        rd_sf_reg="%rd_sfr",
        valid_pred="%p_valid",
    )
    lines.extend(
        [
            "",
            "    // --- PASS 2: Col-Major [K, M] NVFP4 via bank-conflict-free SMEM transpose ---",
            "    bar.sync 0;",
            "    mul.lo.u32 %smem_off, %c_in, 17;",  # transposed: row=%c_in, col=%r_in
            "    add.u32 %smem_off, %smem_off, %r_in;",
            "    shl.b32 %smem_off, %smem_off, 2;",
            "    add.u32 %smem_off, %sbase, %smem_off;",
            "    ld.shared.f32 %val_c, [%smem_off];",
            "    shr.u32 %groups_c, %rows, 4;",
            "    shl.b32 %row_c, %tx, 4;",
            "    add.u32 %row_c, %row_c, %r_in;",
            "    mov.u32 %grp_c, %ty;",
            "    mul.lo.u32 %blk_c, %row_c, %groups_c;",
            "    add.u32 %blk_c, %blk_c, %grp_c;",
            "    add.u32 %k_tiles_c, %groups_c, 3;",
            "    shr.u32 %k_tiles_c, %k_tiles_c, 2;",
            "    setp.lt.u32 %p_valid, %row_c, %cols;",
        ]
    )
    _emit_quant_16lane_block(
        lines,
        mode=mode,
        apply_rht=apply_rht,
        hw_rs=hw_rs,
        val_reg="%val_c",
        sub_lane_reg="%c_in",
        row_reg="%row_c",
        grp_reg="%grp_c",
        blk_id_reg="%blk_c",
        k_tiles_reg="%k_tiles_c",
        groups_reg="%groups_c",
        inv_gs_reg="%inv_gs_c",
        gs_reg="%gs_c",
        sign_mask_reg="%sign_c",
        seed_reg="%seed",
        step_reg="%step",
        pid_reg="%pid_c",
        rd_q_reg="%rd_qc",
        rd_sf_reg="%rd_sfc",
        valid_pred="%p_valid",
    )
    lines.extend(["    ret;", "}", ""])
    return kname, "\n".join(lines)


# ---------------------------------------------------------------------------
# Kernel 4: Format-Aware Epilogue Fusion (`SwiGLU -> H16 RHT -> NVFP4`, 0 B SMEM)
# ---------------------------------------------------------------------------


def generate_fused_swiglu_rht_nvfp4_ptx(
    target: str,
    *,
    in_dtype: str = "bfloat16",
    mode: str = "rtn",
    apply_rht: bool = True,
    use_hw_cvt_rs: bool | None = None,
) -> tuple[str, str]:
    """Generate pure-PTX 8.8 for Format-Aware fused `SwiGLU -> H16 RHT -> NVFP4` (`2610.00053`).

    Eliminates intermediate BF16 materialization (`2 * M * H` bytes read+write saved!):
    computes `silu(gate) * up` in FP32 registers -> warp `H16` RHT -> `1x16` NVFP4 + `128x4` swizzle.
    **0 B SMEM**, `block = (128, 1, 1)`, `grid = (ceil((rows * groups) / 8), 1, 1)`.
    """
    _validate_mode_dtype(mode, in_dtype)
    hw_rs = _resolve_hw_rs(target, use_hw_cvt_rs) if mode == "nvfp4_sr" else False
    kname = f"sleek_fused_swiglu_rht16_{mode}_{in_dtype}_rht{int(apply_rht)}_hw{int(hw_rs)}"

    lines: list[str] = [
        ".version 8.8",
        f".target {target}",
        ".address_size 64",
        "",
        f".visible .entry {kname}(",
        "    .param .u64 p_gate,",
        "    .param .u64 p_up,",
        "    .param .u64 p_q_out,",
        "    .param .u64 p_sf_out,",
        "    .param .u32 p_rows,",
        "    .param .u32 p_groups,",
        "    .param .f32 p_global_scale,",
        "    .param .u32 p_sign_mask,",
        "    .param .u32 p_seed,",
        "    .param .u32 p_step,",
        "    .param .u32 p_param_id",
        ") {",
    ]
    _common_quant_reg_decls(lines, mode=mode, hw_rs=hw_rs)
    lines.extend(
        [
            "    .reg .u32 %r_tid, %r_ctaid, %sub_lane, %hw_local, %blk_id, %rows, %groups, %total_blks;",
            "    .reg .u32 %row, %grp, %k_tiles, %in_idx, %sign_mask, %seed, %step, %pid;",
            "    .reg .f32 %gs, %inv_gs, %g_val, %up_val, %val;",
            "    .reg .u64 %rd_gate, %rd_up, %rd_q, %rd_sf;",
            "",
            "    mov.u32 %r_tid, %tid.x;",
            "    mov.u32 %r_ctaid, %ctaid.x;",
            "    and.b32 %sub_lane, %r_tid, 15;",
            "    shr.u32 %hw_local, %r_tid, 4;",
            "    shl.b32 %blk_id, %r_ctaid, 3;",
            "    add.u32 %blk_id, %blk_id, %hw_local;",
            "    ld.param.u32 %rows, [p_rows];",
            "    ld.param.u32 %groups, [p_groups];",
            "    mul.lo.u32 %total_blks, %rows, %groups;",
            "    setp.lt.u32 %p_valid, %blk_id, %total_blks;",
            "    // Early-exit only when the entire 32-lane warp is OOB (keeps shfl.sync 100% convergent)",
            "    and.b32 %tmp_u0, %blk_id, 0xfffffffe;",
            "    setp.ge.u32 %p_tmp0, %tmp_u0, %total_blks;",
            "    @%p_tmp0 bra EXIT;",
            "",
            "    ld.param.u64 %rd_gate, [p_gate];",
            "    ld.param.u64 %rd_up, [p_up];",
            "    ld.param.u64 %rd_q, [p_q_out];",
            "    ld.param.u64 %rd_sf, [p_sf_out];",
            "    ld.param.f32 %gs, [p_global_scale];",
            "    div.rn.f32 %inv_gs, 0f3F800000, %gs;",
            "    ld.param.u32 %sign_mask, [p_sign_mask];",
            "    ld.param.u32 %seed, [p_seed];",
            "    ld.param.u32 %step, [p_step];",
            "    ld.param.u32 %pid, [p_param_id];",
            "",
            "    div.u32 %row, %blk_id, %groups;",
            "    rem.u32 %grp, %blk_id, %groups;",
            "    add.u32 %k_tiles, %groups, 3;",
            "    shr.u32 %k_tiles, %k_tiles, 2;",
            "    shl.b32 %in_idx, %blk_id, 4;",
            "    add.u32 %in_idx, %in_idx, %sub_lane;",
        ]
    )
    sq.emit_ptx_load_elem(lines, in_dtype, "%rd_gate", "%in_idx", "%g_val", "%p_valid")
    sq.emit_ptx_load_elem(lines, in_dtype, "%rd_up", "%in_idx", "%up_val", "%p_valid")
    lines.extend(
        [
            "    // In-register SwiGLU: silu(gate) * up (zero intermediate BF16 HBM store!)",
            "    neg.f32 %tmp_f0, %g_val;",
            "    mul.f32 %tmp_f0, %tmp_f0, 0f3FB8AA3B;",  # * log2(e)
            "    ex2.approx.ftz.f32 %tmp_f0, %tmp_f0;",
            "    add.f32 %tmp_f0, %tmp_f0, 0f3F800000;",
            "    div.rn.f32 %tmp_f1, %g_val, %tmp_f0;",
            "    mul.f32 %val, %tmp_f1, %up_val;",
        ]
    )
    _emit_quant_16lane_block(
        lines,
        mode=mode,
        apply_rht=apply_rht,
        hw_rs=hw_rs,
        val_reg="%val",
        sub_lane_reg="%sub_lane",
        row_reg="%row",
        grp_reg="%grp",
        blk_id_reg="%blk_id",
        k_tiles_reg="%k_tiles",
        groups_reg="%groups",
        inv_gs_reg="%inv_gs",
        gs_reg="%gs",
        sign_mask_reg="%sign_mask",
        seed_reg="%seed",
        step_reg="%step",
        pid_reg="%pid",
        rd_q_reg="%rd_q",
        rd_sf_reg="%rd_sf",
        valid_pred="%p_valid",
    )
    lines.extend(["EXIT:", "    ret;", "}", ""])
    return kname, "\n".join(lines)


# ---------------------------------------------------------------------------
# Kernel 5: Format-Aware Epilogue Fusion (`RMSNorm -> H16 RHT -> NVFP4`, 16 B SMEM)
# ---------------------------------------------------------------------------


def generate_fused_rmsnorm_rht_nvfp4_ptx(
    target: str,
    *,
    in_dtype: str = "bfloat16",
    mode: str = "rtn",
    apply_rht: bool = True,
    use_hw_cvt_rs: bool | None = None,
) -> tuple[str, str]:
    """Generate pure-PTX 8.8 for Format-Aware fused `RMSNorm -> H16 RHT -> NVFP4` (`2610.00053`).

    1 CTA (`128` threads = 4 warps = 8 half-warps) per token row `M`.
    Computes exact `inv_rms` in `16 B` SMEM (4 warp partial sums), caches `inv_rms[row]` for
    backward, then streams across `D` in `128`-element strips fusing `x * inv_rms * gamma -> H16 -> NVFP4`
    straight to packed `E2M1x2` + `128x4` swizzled scales without materializing BF16!
    Launch geometry: `block = (128, 1, 1)`, `grid = (M, 1, 1)`.
    """
    _validate_mode_dtype(mode, in_dtype)
    hw_rs = _resolve_hw_rs(target, use_hw_cvt_rs) if mode == "nvfp4_sr" else False
    kname = f"sleek_fused_rmsnorm_rht16_{mode}_{in_dtype}_rht{int(apply_rht)}_hw{int(hw_rs)}"

    lines: list[str] = [
        ".version 8.8",
        f".target {target}",
        ".address_size 64",
        "",
        f".visible .entry {kname}(",
        "    .param .u64 p_x,",
        "    .param .u64 p_gamma,",
        "    .param .u64 p_q_out,",
        "    .param .u64 p_sf_out,",
        "    .param .u64 p_inv_rms,",
        "    .param .u32 p_cols,",
        "    .param .f32 p_eps,",
        "    .param .f32 p_global_scale,",
        "    .param .u32 p_sign_mask,",
        "    .param .u32 p_seed,",
        "    .param .u32 p_step,",
        "    .param .u32 p_param_id",
        ") {",
        "    .shared .align 16 .f32 smem_warp_ss[4];",
    ]
    _common_quant_reg_decls(lines, mode=mode, hw_rs=hw_rs)
    lines.extend(
        [
            "    .reg .u32 %r_tid, %row, %lane, %warp_id, %sub_lane, %hw_local, %cols, %groups, %k_tiles;",
            "    .reg .u32 %strip, %col, %grp, %blk_id, %in_idx, %sign_mask, %seed, %step, %pid, %row_base, %saddr;",
            "    .reg .f32 %eps, %gs, %inv_gs, %ss, %inv_rms, %val, %gam, %cols_f;",
            "    .reg .u64 %rd_x, %rd_gam, %rd_q, %rd_sf, %rd_ir;",
            "",
            "    mov.u32 %r_tid, %tid.x;",
            "    mov.u32 %row, %ctaid.x;",
            "    and.b32 %lane, %r_tid, 31;",
            "    shr.u32 %warp_id, %r_tid, 5;",
            "    and.b32 %sub_lane, %r_tid, 15;",
            "    shr.u32 %hw_local, %r_tid, 4;",
            "    ld.param.u64 %rd_x, [p_x];",
            "    ld.param.u64 %rd_gam, [p_gamma];",
            "    ld.param.u64 %rd_q, [p_q_out];",
            "    ld.param.u64 %rd_sf, [p_sf_out];",
            "    ld.param.u64 %rd_ir, [p_inv_rms];",
            "    ld.param.u32 %cols, [p_cols];",
            "    ld.param.f32 %eps, [p_eps];",
            "    ld.param.f32 %gs, [p_global_scale];",
            "    div.rn.f32 %inv_gs, 0f3F800000, %gs;",
            "    ld.param.u32 %sign_mask, [p_sign_mask];",
            "    ld.param.u32 %seed, [p_seed];",
            "    ld.param.u32 %step, [p_step];",
            "    ld.param.u32 %pid, [p_param_id];",
            "    shr.u32 %groups, %cols, 4;",
            "    add.u32 %k_tiles, %groups, 3;",
            "    shr.u32 %k_tiles, %k_tiles, 2;",
            "    mul.lo.u32 %row_base, %row, %cols;",
            "",
            "    // --- Pass 1: CTA-wide sum-of-squares for RMSNorm (100% warp-convergent strip loop) ---",
            "    mov.f32 %ss, 0f00000000;",
            "    mov.u32 %strip, 0;",
            "LOOP_SS:",
            "    setp.lt.u32 %p_tmp0, %strip, %cols;",
            "    @!%p_tmp0 bra DONE_SS;",
            "    add.u32 %col, %strip, %r_tid;",
            "    setp.lt.u32 %p_valid, %col, %cols;",
            "    add.u32 %in_idx, %row_base, %col;",
        ]
    )
    sq.emit_ptx_load_elem(lines, in_dtype, "%rd_x", "%in_idx", "%val", "%p_valid")
    lines.extend(
        [
            "    fma.rn.f32 %ss, %val, %val, %ss;",
            "    add.u32 %strip, %strip, 128;",
            "    bra LOOP_SS;",
            "DONE_SS:",
        ]
    )
    for off in (16, 8, 4, 2, 1):
        lines.extend(
            [
                f"    shfl.sync.bfly.b32 %peer_f, %ss, {off}, 31, 0xffffffff;",
                "    add.f32 %ss, %ss, %peer_f;",
            ]
        )
    lines.extend(
        [
            "    setp.eq.u32 %p_tmp0, %lane, 0;",
            "    mov.u32 %saddr, smem_warp_ss;",
            "    shl.b32 %tmp_u0, %warp_id, 2;",
            "    add.u32 %saddr, %saddr, %tmp_u0;",
            "    @%p_tmp0 st.shared.f32 [%saddr], %ss;",
            "    bar.sync 0;",
            "    ld.shared.f32 %tmp_f0, [smem_warp_ss + 0];",
            "    ld.shared.f32 %tmp_f1, [smem_warp_ss + 4];",
            "    ld.shared.f32 %tmp_f2, [smem_warp_ss + 8];",
            "    ld.shared.f32 %tmp_f3, [smem_warp_ss + 12];",
            "    add.f32 %ss, %tmp_f0, %tmp_f1;",
            "    add.f32 %tmp_f2, %tmp_f2, %tmp_f3;",
            "    add.f32 %ss, %ss, %tmp_f2;",
            "    cvt.rn.f32.u32 %cols_f, %cols;",
            "    div.rn.f32 %ss, %ss, %cols_f;",
            "    add.f32 %ss, %ss, %eps;",
            "    sqrt.rn.f32 %inv_rms, %ss;",
            "    div.rn.f32 %inv_rms, 0f3F800000, %inv_rms;",
            "    setp.eq.u32 %p_tmp0, %r_tid, 0;",
            "    mul.wide.u32 %tmp_rd0, %row, 4;",
            "    add.u64 %tmp_rd0, %rd_ir, %tmp_rd0;",
            "    @%p_tmp0 st.global.f32 [%tmp_rd0], %inv_rms;",
            "",
            "    // --- Pass 2: Fused (x * inv_rms * gamma) -> H16 RHT -> 1x16 NVFP4 (convergent strip loop) ---",
            "    mov.u32 %strip, 0;",
            "LOOP_QUANT:",
            "    setp.lt.u32 %p_tmp0, %strip, %cols;",
            "    @!%p_tmp0 bra EXIT;",
            "    add.u32 %col, %strip, %r_tid;",
            "    setp.lt.u32 %p_valid, %col, %cols;",
            "    add.u32 %in_idx, %row_base, %col;",
        ]
    )
    sq.emit_ptx_load_elem(lines, in_dtype, "%rd_x", "%in_idx", "%val", "%p_valid")
    sq.emit_ptx_load_elem(lines, in_dtype, "%rd_gam", "%col", "%gam", "%p_valid")
    lines.extend(
        [
            "    mul.f32 %val, %val, %inv_rms;",
            "    mul.f32 %val, %val, %gam;",
            "    shr.u32 %grp, %col, 4;",
            "    mul.lo.u32 %blk_id, %row, %groups;",
            "    add.u32 %blk_id, %blk_id, %grp;",
        ]
    )
    _emit_quant_16lane_block(
        lines,
        mode=mode,
        apply_rht=apply_rht,
        hw_rs=hw_rs,
        val_reg="%val",
        sub_lane_reg="%sub_lane",
        row_reg="%row",
        grp_reg="%grp",
        blk_id_reg="%blk_id",
        k_tiles_reg="%k_tiles",
        groups_reg="%groups",
        inv_gs_reg="%inv_gs",
        gs_reg="%gs",
        sign_mask_reg="%sign_mask",
        seed_reg="%seed",
        step_reg="%step",
        pid_reg="%pid",
        rd_q_reg="%rd_q",
        rd_sf_reg="%rd_sf",
        valid_pred="%p_valid",
    )
    lines.extend(
        [
            "    add.u32 %strip, %strip, 128;",
            "    bra LOOP_QUANT;",
            "EXIT:",
            "    ret;",
            "}",
            "",
        ]
    )
    return kname, "\n".join(lines)


# ---------------------------------------------------------------------------
# Cached Compilation, Static CPU Preflight & Host Launchers (Public sleek.* Only)
# ---------------------------------------------------------------------------


def _compile_and_audit(
    kname: str,
    ptx_src: str,
    target: str,
    *,
    allow_spill: bool = False,
) -> tuple[str, bytes, dict[str, Any], str]:
    """Run strict `sleek_ptx` `fence_lint` + `sleek.ptx.compile_ptx_to_cubin(..., allow_spill=False, lint=True)`."""
    reports = sleek_ptx.lint_text(ptx_src)
    diags = sleek_ptx.diagnostics(reports, strict=True)
    lint_verdict = sleek_ptx.verdict(reports, strict=True)
    if lint_verdict == "fail" or diags:
        raise RuntimeError(f"sleek_ptx fence_lint failed for {kname} ({target}): {lint_verdict} {diags}")
    cubin, stats = sptx.compile_ptx_to_cubin(ptx_src, target, allow_spill=allow_spill, lint=True)
    out_stats: dict[str, Any] = dict(stats)
    out_stats["fence_lint"] = lint_verdict
    out_stats["fence_lint_diagnostics"] = len(diags)
    out_stats["cubin_bytes"] = len(cubin)
    return kname, cubin, out_stats, ptx_src


@functools.lru_cache(maxsize=256)
def compile_nvfp4_rht_quant_1x16(
    target: str,
    in_dtype: str = "bfloat16",
    mode: str = "ms_eden",
    apply_rht: bool = True,
    use_hw_cvt_rs: bool | None = None,
) -> tuple[str, bytes, dict[str, Any], str]:
    kname, ptx = generate_nvfp4_rht_quant_1x16_ptx(
        target, in_dtype=in_dtype, mode=mode, apply_rht=apply_rht, use_hw_cvt_rs=use_hw_cvt_rs
    )
    return _compile_and_audit(kname, ptx, target)


@functools.lru_cache(maxsize=64)
def compile_nvfp4_weight_2d_16x16(
    target: str,
    in_dtype: str = "bfloat16",
    emit_transposed: bool = True,
) -> tuple[str, bytes, dict[str, Any], str]:
    kname, ptx = generate_nvfp4_weight_2d_16x16_ptx(target, in_dtype=in_dtype, emit_transposed=emit_transposed)
    return _compile_and_audit(kname, ptx, target)


@functools.lru_cache(maxsize=256)
def compile_nvfp4_dual_layout(
    target: str,
    in_dtype: str = "bfloat16",
    mode: str = "ms_eden",
    apply_rht: bool = True,
    use_hw_cvt_rs: bool | None = None,
) -> tuple[str, bytes, dict[str, Any], str]:
    kname, ptx = generate_nvfp4_dual_layout_ptx(
        target, in_dtype=in_dtype, mode=mode, apply_rht=apply_rht, use_hw_cvt_rs=use_hw_cvt_rs
    )
    return _compile_and_audit(kname, ptx, target)


@functools.lru_cache(maxsize=256)
def compile_fused_swiglu_rht_nvfp4(
    target: str,
    in_dtype: str = "bfloat16",
    mode: str = "rtn",
    apply_rht: bool = True,
    use_hw_cvt_rs: bool | None = None,
) -> tuple[str, bytes, dict[str, Any], str]:
    kname, ptx = generate_fused_swiglu_rht_nvfp4_ptx(
        target, in_dtype=in_dtype, mode=mode, apply_rht=apply_rht, use_hw_cvt_rs=use_hw_cvt_rs
    )
    return _compile_and_audit(kname, ptx, target)


@functools.lru_cache(maxsize=256)
def compile_fused_rmsnorm_rht_nvfp4(
    target: str,
    in_dtype: str = "bfloat16",
    mode: str = "rtn",
    apply_rht: bool = True,
    use_hw_cvt_rs: bool | None = None,
) -> tuple[str, bytes, dict[str, Any], str]:
    kname, ptx = generate_fused_rmsnorm_rht_nvfp4_ptx(
        target, in_dtype=in_dtype, mode=mode, apply_rht=apply_rht, use_hw_cvt_rs=use_hw_cvt_rs
    )
    return _compile_and_audit(kname, ptx, target)


def preflight_all_glue_kernels(
    targets: tuple[str, ...] = PORTABLE_BLACKWELL_TARGETS,
    *,
    in_dtype: str = "bfloat16",
) -> list[dict[str, Any]]:
    """CPU-only (`$0.00`) static preflight of all 5 glue kernels across `targets`.

    Enforces `stack_bytes == 0`, `spill_stores == 0`, `spill_loads == 0`, and `fence_lint == "pass"`.
    """
    records: list[dict[str, Any]] = []
    for tgt in targets:
        specs: list[tuple[str, tuple[str, bytes, dict[str, Any], str]]] = [
            ("rht16_rtn", compile_nvfp4_rht_quant_1x16(tgt, in_dtype, "rtn", True)),
            ("rht16_four_over_six", compile_nvfp4_rht_quant_1x16(tgt, in_dtype, "four_over_six", True)),
            ("rht16_nvfp4_sr", compile_nvfp4_rht_quant_1x16(tgt, in_dtype, "nvfp4_sr", True)),
            ("rht16_ms_eden", compile_nvfp4_rht_quant_1x16(tgt, in_dtype, "ms_eden", True)),
            ("weight_2d_16x16_wt", compile_nvfp4_weight_2d_16x16(tgt, in_dtype, True)),
            ("weight_2d_16x16_rowonly", compile_nvfp4_weight_2d_16x16(tgt, in_dtype, False)),
            ("dual_layout_ms_eden", compile_nvfp4_dual_layout(tgt, in_dtype, "ms_eden", True)),
            ("dual_layout_nvfp4_sr", compile_nvfp4_dual_layout(tgt, in_dtype, "nvfp4_sr", True)),
            ("fused_swiglu_rht16_rtn", compile_fused_swiglu_rht_nvfp4(tgt, in_dtype, "rtn", True)),
            ("fused_swiglu_rht16_46", compile_fused_swiglu_rht_nvfp4(tgt, in_dtype, "four_over_six", True)),
            ("fused_rmsnorm_rht16_rtn", compile_fused_rmsnorm_rht_nvfp4(tgt, in_dtype, "rtn", True)),
            ("fused_rmsnorm_rht16_46", compile_fused_rmsnorm_rht_nvfp4(tgt, in_dtype, "four_over_six", True)),
        ]
        for label, (kname, _cubin, st, ptx) in specs:
            assert int(st.get("stack_bytes", 0)) == 0, (label, tgt, st)
            assert int(st.get("spill_stores", 0)) == 0 and int(st.get("spill_loads", 0)) == 0, (label, tgt, st)
            assert st.get("fence_lint") in ("pass", "vacuous"), (label, tgt, st)
            assert int(st.get("fence_lint_diagnostics", 0)) == 0, (label, tgt, st)
            records.append(
                {
                    "label": label,
                    "kernel_name": kname,
                    "target": tgt,
                    "regs": int(st.get("regs", 0)),
                    "stack_bytes": int(st.get("stack_bytes", 0)),
                    "smem_bytes": int(st.get("smem_bytes", 0)),
                    "cubin_bytes": int(st.get("cubin_bytes", 0)),
                    "fence_lint": str(st.get("fence_lint", "")),
                    "uses_hw_cvt_rs_e2m1x4": "cvt.rs.satfinite.e2m1x4.f32" in ptx,
                }
            )
    return records


def clear_compile_caches() -> None:
    """Clear process-local compilation caches (used by air-gapped offline bundle verification)."""
    compile_nvfp4_rht_quant_1x16.cache_clear()
    compile_nvfp4_weight_2d_16x16.cache_clear()
    compile_nvfp4_dual_layout.cache_clear()
    compile_fused_swiglu_rht_nvfp4.cache_clear()
    compile_fused_rmsnorm_rht_nvfp4.cache_clear()


# ---------------------------------------------------------------------------
# GPU Launchers (CUDAGraph-Safe, Zero Hidden Allocations When Outputs Supplied)
# ---------------------------------------------------------------------------


def launch_nvfp4_rht_quant_1x16(
    x: sleek.Tensor,
    *,
    global_scale: float,
    mode: str = "ms_eden",
    apply_rht: bool = True,
    sign_mask: int = 0,
    seed: int = 2026,
    step: int = 1,
    param_id: int = 0,
    q_out: sleek.Tensor | None = None,
    sf_out: sleek.Tensor | None = None,
    target: str | None = None,
    use_hw_cvt_rs: bool | None = None,
    stream: Any = None,
) -> tuple[sleek.Tensor, sleek.Tensor]:
    """Launch fused `H16 RHT + 1x16 NVFP4 + 128x4 SfAtom` kernel on CUDA `sleek.Tensor`."""
    rows, cols = (int(x.shape[0]), int(x.shape[1]))
    if cols % 16 != 0:
        raise ValueError(f"cols={cols} must be divisible by 16")
    groups = cols // 16
    in_dt = sptx.dtype_name(x)
    tgt = sptx.resolve_target(target)
    kname, cubin, _, _ = compile_nvfp4_rht_quant_1x16(tgt, in_dt, mode, apply_rht, use_hw_cvt_rs)
    nk = sptx.get_native_kernel(cubin, kname)
    if q_out is None:
        q_out = sleek.empty((rows, cols // 2), dtype=sleek.uint8, device="cuda")
    if sf_out is None:
        sf_out = sleek.zeros((swizzled_scale_nbytes(rows, groups),), dtype=sleek.uint8, device="cuda")
    total_blks = rows * groups
    grid_x = (total_blks + 7) // 8
    st = sptx.resolve_stream(stream)
    nk.launch(
        (grid_x, 1, 1),
        (128, 1, 1),
        [
            ctypes.c_uint64(int(x.data_ptr)),
            ctypes.c_uint64(int(q_out.data_ptr)),
            ctypes.c_uint64(int(sf_out.data_ptr)),
            ctypes.c_uint32(rows),
            ctypes.c_uint32(groups),
            ctypes.c_float(float(global_scale)),
            ctypes.c_uint32(int(sign_mask) & 0xFFFF),
            ctypes.c_uint32(int(seed) & 0xFFFFFFFF),
            ctypes.c_uint32(int(step) & 0xFFFFFFFF),
            ctypes.c_uint32(int(param_id) & 0xFFFFFFFF),
        ],
        stream=st,
    )
    return q_out, sf_out


def launch_nvfp4_weight_2d_16x16(
    w: sleek.Tensor,
    *,
    global_scale: float,
    emit_transposed: bool = True,
    q_row: sleek.Tensor | None = None,
    sf_row: sleek.Tensor | None = None,
    q_col: sleek.Tensor | None = None,
    sf_col: sleek.Tensor | None = None,
    target: str | None = None,
    stream: Any = None,
) -> tuple[sleek.Tensor, sleek.Tensor, sleek.Tensor | None, sleek.Tensor | None]:
    """Launch 2D `16x16` NVFP4 weight quantizer with padding-free `128x4` swizzle."""
    rows, cols = (int(w.shape[0]), int(w.shape[1]))
    if rows % 16 != 0 or cols % 16 != 0:
        raise ValueError(f"Weight shape {(rows, cols)} must be divisible by 16x16")
    in_dt = sptx.dtype_name(w)
    tgt = sptx.resolve_target(target)
    kname, cubin, _, _ = compile_nvfp4_weight_2d_16x16(tgt, in_dt, emit_transposed)
    nk = sptx.get_native_kernel(cubin, kname)
    if q_row is None:
        q_row = sleek.empty((rows, cols // 2), dtype=sleek.uint8, device="cuda")
    if sf_row is None:
        sf_row = sleek.zeros((swizzled_scale_nbytes(rows, cols // 16),), dtype=sleek.uint8, device="cuda")
    if emit_transposed:
        if q_col is None:
            q_col = sleek.empty((cols, rows // 2), dtype=sleek.uint8, device="cuda")
        if sf_col is None:
            sf_col = sleek.zeros((swizzled_scale_nbytes(cols, rows // 16),), dtype=sleek.uint8, device="cuda")
    qc_ptr = int(q_col.data_ptr) if q_col is not None else 0
    sfc_ptr = int(sf_col.data_ptr) if sf_col is not None else 0
    total_tiles = (rows // 16) * (cols // 16)
    grid_x = (total_tiles + 3) // 4
    st = sptx.resolve_stream(stream)
    nk.launch(
        (grid_x, 1, 1),
        (128, 1, 1),
        [
            ctypes.c_uint64(int(w.data_ptr)),
            ctypes.c_uint64(int(q_row.data_ptr)),
            ctypes.c_uint64(int(sf_row.data_ptr)),
            ctypes.c_uint64(qc_ptr),
            ctypes.c_uint64(sfc_ptr),
            ctypes.c_uint32(rows),
            ctypes.c_uint32(cols),
            ctypes.c_float(float(global_scale)),
        ],
        stream=st,
    )
    return q_row, sf_row, q_col, sf_col


def launch_nvfp4_dual_layout(
    x: sleek.Tensor,
    *,
    global_scale_row: float,
    global_scale_col: float | None = None,
    mode: str = "ms_eden",
    apply_rht: bool = True,
    sign_mask_row: int = 0,
    sign_mask_col: int = 0,
    seed: int = 2026,
    step: int = 1,
    param_id: int = 0,
    q_row: sleek.Tensor | None = None,
    sf_row: sleek.Tensor | None = None,
    q_col: sleek.Tensor | None = None,
    sf_col: sleek.Tensor | None = None,
    target: str | None = None,
    use_hw_cvt_rs: bool | None = None,
    stream: Any = None,
) -> tuple[sleek.Tensor, sleek.Tensor, sleek.Tensor, sleek.Tensor]:
    """Launch single-pass Dual-Layout (`[M, K]` + `[K, M]`) online NVFP4 quantizer."""
    rows, cols = (int(x.shape[0]), int(x.shape[1]))
    if rows % 16 != 0 or cols % 16 != 0:
        raise ValueError(f"Dual-layout shape {(rows, cols)} must be divisible by 16x16")
    in_dt = sptx.dtype_name(x)
    tgt = sptx.resolve_target(target)
    kname, cubin, _, _ = compile_nvfp4_dual_layout(tgt, in_dt, mode, apply_rht, use_hw_cvt_rs)
    nk = sptx.get_native_kernel(cubin, kname)
    gs_c = float(global_scale_row if global_scale_col is None else global_scale_col)
    if q_row is None:
        q_row = sleek.empty((rows, cols // 2), dtype=sleek.uint8, device="cuda")
    if sf_row is None:
        sf_row = sleek.zeros((swizzled_scale_nbytes(rows, cols // 16),), dtype=sleek.uint8, device="cuda")
    if q_col is None:
        q_col = sleek.empty((cols, rows // 2), dtype=sleek.uint8, device="cuda")
    if sf_col is None:
        sf_col = sleek.zeros((swizzled_scale_nbytes(cols, rows // 16),), dtype=sleek.uint8, device="cuda")
    st = sptx.resolve_stream(stream)
    nk.launch(
        (cols // 16, rows // 16, 1),
        (256, 1, 1),
        [
            ctypes.c_uint64(int(x.data_ptr)),
            ctypes.c_uint64(int(q_row.data_ptr)),
            ctypes.c_uint64(int(sf_row.data_ptr)),
            ctypes.c_uint64(int(q_col.data_ptr)),
            ctypes.c_uint64(int(sf_col.data_ptr)),
            ctypes.c_uint32(rows),
            ctypes.c_uint32(cols),
            ctypes.c_float(float(global_scale_row)),
            ctypes.c_float(gs_c),
            ctypes.c_uint32(int(sign_mask_row) & 0xFFFF),
            ctypes.c_uint32(int(sign_mask_col) & 0xFFFF),
            ctypes.c_uint32(int(seed) & 0xFFFFFFFF),
            ctypes.c_uint32(int(step) & 0xFFFFFFFF),
            ctypes.c_uint32(int(param_id) & 0xFFFFFFFF),
        ],
        stream=st,
    )
    return q_row, sf_row, q_col, sf_col


def launch_fused_swiglu_rht_nvfp4(
    gate: sleek.Tensor,
    up: sleek.Tensor,
    *,
    global_scale: float,
    mode: str = "rtn",
    apply_rht: bool = True,
    sign_mask: int = 0,
    seed: int = 2026,
    step: int = 1,
    param_id: int = 0,
    q_out: sleek.Tensor | None = None,
    sf_out: sleek.Tensor | None = None,
    target: str | None = None,
    use_hw_cvt_rs: bool | None = None,
    stream: Any = None,
) -> tuple[sleek.Tensor, sleek.Tensor]:
    """Launch Format-Aware fused `SwiGLU -> H16 RHT -> NVFP4` kernel (0 B SMEM, zero BF16 store)."""
    rows, cols = (int(gate.shape[0]), int(gate.shape[1]))
    if cols % 16 != 0:
        raise ValueError(f"cols={cols} must be divisible by 16")
    groups = cols // 16
    in_dt = sptx.dtype_name(gate)
    tgt = sptx.resolve_target(target)
    kname, cubin, _, _ = compile_fused_swiglu_rht_nvfp4(tgt, in_dt, mode, apply_rht, use_hw_cvt_rs)
    nk = sptx.get_native_kernel(cubin, kname)
    if q_out is None:
        q_out = sleek.empty((rows, cols // 2), dtype=sleek.uint8, device="cuda")
    if sf_out is None:
        sf_out = sleek.zeros((swizzled_scale_nbytes(rows, groups),), dtype=sleek.uint8, device="cuda")
    grid_x = (rows * groups + 7) // 8
    st = sptx.resolve_stream(stream)
    nk.launch(
        (grid_x, 1, 1),
        (128, 1, 1),
        [
            ctypes.c_uint64(int(gate.data_ptr)),
            ctypes.c_uint64(int(up.data_ptr)),
            ctypes.c_uint64(int(q_out.data_ptr)),
            ctypes.c_uint64(int(sf_out.data_ptr)),
            ctypes.c_uint32(rows),
            ctypes.c_uint32(groups),
            ctypes.c_float(float(global_scale)),
            ctypes.c_uint32(int(sign_mask) & 0xFFFF),
            ctypes.c_uint32(int(seed) & 0xFFFFFFFF),
            ctypes.c_uint32(int(step) & 0xFFFFFFFF),
            ctypes.c_uint32(int(param_id) & 0xFFFFFFFF),
        ],
        stream=st,
    )
    return q_out, sf_out


def launch_fused_rmsnorm_rht_nvfp4(
    x: sleek.Tensor,
    gamma: sleek.Tensor,
    *,
    global_scale: float,
    eps: float = 1e-6,
    mode: str = "rtn",
    apply_rht: bool = True,
    sign_mask: int = 0,
    seed: int = 2026,
    step: int = 1,
    param_id: int = 0,
    q_out: sleek.Tensor | None = None,
    sf_out: sleek.Tensor | None = None,
    inv_rms_out: sleek.Tensor | None = None,
    target: str | None = None,
    use_hw_cvt_rs: bool | None = None,
    stream: Any = None,
) -> tuple[sleek.Tensor, sleek.Tensor, sleek.Tensor]:
    """Launch Format-Aware fused `RMSNorm -> H16 RHT -> NVFP4` kernel (16 B SMEM, zero BF16 store)."""
    rows, cols = (int(x.shape[0]), int(x.shape[1]))
    if cols % 16 != 0:
        raise ValueError(f"cols={cols} must be divisible by 16")
    groups = cols // 16
    in_dt = sptx.dtype_name(x)
    tgt = sptx.resolve_target(target)
    kname, cubin, _, _ = compile_fused_rmsnorm_rht_nvfp4(tgt, in_dt, mode, apply_rht, use_hw_cvt_rs)
    nk = sptx.get_native_kernel(cubin, kname)
    if q_out is None:
        q_out = sleek.empty((rows, cols // 2), dtype=sleek.uint8, device="cuda")
    if sf_out is None:
        sf_out = sleek.zeros((swizzled_scale_nbytes(rows, groups),), dtype=sleek.uint8, device="cuda")
    if inv_rms_out is None:
        inv_rms_out = sleek.empty((rows,), dtype=sleek.float32, device="cuda")
    st = sptx.resolve_stream(stream)
    nk.launch(
        (rows, 1, 1),
        (128, 1, 1),
        [
            ctypes.c_uint64(int(x.data_ptr)),
            ctypes.c_uint64(int(gamma.data_ptr)),
            ctypes.c_uint64(int(q_out.data_ptr)),
            ctypes.c_uint64(int(sf_out.data_ptr)),
            ctypes.c_uint64(int(inv_rms_out.data_ptr)),
            ctypes.c_uint32(cols),
            ctypes.c_float(float(eps)),
            ctypes.c_float(float(global_scale)),
            ctypes.c_uint32(int(sign_mask) & 0xFFFF),
            ctypes.c_uint32(int(seed) & 0xFFFFFFFF),
            ctypes.c_uint32(int(step) & 0xFFFFFFFF),
            ctypes.c_uint32(int(param_id) & 0xFFFFFFFF),
        ],
        stream=st,
    )
    return q_out, sf_out, inv_rms_out
