# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Clean-room pure-PTX 8.8/9.5 zero-spill Blackwell helper kernels for H-Net.

All kernels strictly use public ``sleek.ptx`` APIs (zero PyTorch, zero private ``sleek._*``
imports), compile with ``allow_spill=False, lint=True`` (``0 B`` local-memory stack spills,
``0`` fence-lint errors) across ``sm_120a``, ``sm_100f``, ``sm_103f``, and ``sm_107f``, and
perform zero dynamic allocations and zero host syncs so every training and async decode graph
is 100% ``CUDAGraph``-capturable.
"""
from __future__ import annotations

import inspect
from typing import Any

import numpy as np
import sleek.autograd as ag
from sleek.ptx import (
    NativeKernel,
    compile_ptx_to_cubin,
    dtype_name,
    emit_cta_reduce_sum_256,
    emit_ld_elem,
    emit_st_elem,
    get_native_kernel,
    resolve_stream,
    resolve_target,
)

__all__ = [
    "BLACKWELL_TARGETS",
    "cast_tensor_gpu",
    "cast_tensor_ptx",
    "compile_all_hnet_ptx_helpers",
    "concat_channels_3_gpu",
    "concat_channels_3_ptx",
    "decode_linear_gpu",
    "decode_linear_ptx",
    "decode_pad_slice_gpu",
    "decode_pad_slice_ptx",
    "decode_res_add_gpu",
    "decode_res_add_ptx",
    "decode_rms_norm_gpu",
    "decode_rms_norm_ptx",
    "decode_router_step_gpu",
    "decode_router_step_ptx",
    "doc_id_to_masks_gpu",
    "doc_id_to_masks_ptx",
    "fp32_linear_bf16_io",
    "fp32_linear_bwd_dw_gpu",
    "fp32_linear_bwd_dw_part_ptx",
    "fp32_linear_bwd_dw_reduce_ptx",
    "fp32_linear_bwd_dx_gpu",
    "fp32_linear_bwd_dx_ptx",
    "fp32_linear_fwd_gpu",
    "fp32_linear_fwd_ptx",
    "pad_channels_learned",
    "pad_channels_learned_bwd_dpad_gpu",
    "pad_channels_learned_bwd_dpad_ptx",
    "pad_channels_learned_bwd_dx_gpu",
    "pad_channels_learned_bwd_dx_ptx",
    "pad_channels_learned_fwd_gpu",
    "pad_channels_learned_fwd_ptx",
    "ratio_loss_bwd_gpu",
    "ratio_loss_bwd_ptx",
    "ratio_loss_fwd_gpu",
    "ratio_loss_fwd_ptx",
    "router_prob_bwd_gpu",
    "router_prob_bwd_ptx",
    "router_prob_fwd_gpu",
    "router_prob_fwd_ptx",
    "selected_confidence_bwd_gpu",
    "selected_confidence_bwd_ptx",
    "selected_confidence_fwd_gpu",
    "selected_confidence_fwd_ptx",
    "split_channels_3_gpu",
    "split_channels_3_ptx",
    "ste_modulate_bwd_gpu",
    "ste_modulate_bwd_ptx",
    "ste_modulate_fwd_gpu",
    "ste_modulate_fwd_ptx",
    "threshold_boundary_gpu",
    "threshold_boundary_ptx",
]

BLACKWELL_TARGETS: tuple[str, ...] = ("sm_120a", "sm_100f", "sm_103f", "sm_107f")
_FP32_OR_BF16 = ("float32", "bfloat16")


def _ptx_version(target: str) -> str:
    tgt = str(target).strip()
    if not tgt:
        raise ValueError("target must be a non-empty SM architecture string")
    return "9.5" if tgt.startswith(("sm_107", "sm_110")) else "8.8"


def _elem_shift(dt: str) -> int:
    if dt == "float32":
        return 2
    if dt == "bfloat16":
        return 1
    raise TypeError(f"Unsupported dtype {dt!r}; expected float32 or bfloat16")


def _check_dt(dt: Any, name: str) -> str:
    norm = dtype_name(dt)
    if norm not in _FP32_OR_BF16:
        raise TypeError(f"{name} must be float32 or bfloat16, got {norm!r}")
    return norm


def _load_kernel(key: tuple[Any, ...], kname: str, ptx_src: str, target: str) -> NativeKernel:
    def _compile() -> bytes:
        cubin, _ = compile_ptx_to_cubin(ptx_src, target=target, allow_spill=False, lint=True)
        return cubin

    return get_native_kernel("hnet_repro", (*key, target), kname, _compile)


# ---------------------------------------------------------------------------
# 1. Split / Concat 3 Last-Axis Channel Slices (Mamba-2 in_proj & conv1d)
# ---------------------------------------------------------------------------


def _tensor_ptr_aligned(t: Any | None, align_bytes: int) -> bool:
    if t is None:
        return True
    fn = getattr(t, "data_ptr", None)
    if callable(fn):
        return (int(fn()) & (align_bytes - 1)) == 0
    return True


def _default_copy_vec(idt: str, odt: str) -> int:
    if idt == "bfloat16" and odt == "bfloat16":
        return 8
    return 4


def _choose_copy_vec(
    idt: str,
    odt: str,
    dims: tuple[int, ...],
    tensors: tuple[Any | None, ...],
) -> int:
    if idt == "bfloat16" and odt == "bfloat16":
        if all((d & 7) == 0 for d in dims) and all(_tensor_ptr_aligned(t, 16) for t in tensors):
            return 8
        if all((d & 3) == 0 for d in dims) and all(_tensor_ptr_aligned(t, 8) for t in tensors):
            return 4
        return 1
    if all((d & 3) == 0 for d in dims):
        ok = True
        for t in tensors:
            if t is None:
                continue
            need = 16 if dtype_name(t) == "float32" else 8
            if not _tensor_ptr_aligned(t, need):
                ok = False
                break
        if ok:
            return 4
    return 1


def _emit_vec_copy_body(idt: str, odt: str, vec: int) -> list[str]:
    if idt == odt:
        if (idt == "bfloat16" and vec == 8) or (idt == "float32" and vec == 4):
            return [
                "    ld.global.v4.b32 {%r_b0, %r_b1, %r_b2, %r_b3}, [%rd_sptr];",
                "    st.global.v4.b32 [%rd_dptr], {%r_b0, %r_b1, %r_b2, %r_b3};",
            ]
        if idt == "bfloat16" and vec == 4:
            return [
                "    ld.global.v2.b32 {%r_b0, %r_b1}, [%rd_sptr];",
                "    st.global.v2.b32 [%rd_dptr], {%r_b0, %r_b1};",
            ]
        if idt == "bfloat16":
            return [
                "    ld.global.u16 %h0, [%rd_sptr];",
                "    st.global.u16 [%rd_dptr], %h0;",
            ]
        return [
            "    ld.global.f32 %f_v0, [%rd_sptr];",
            "    st.global.f32 [%rd_dptr], %f_v0;",
        ]
    if vec == 4 and idt == "float32" and odt == "bfloat16":
        return [
            "    ld.global.v4.f32 {%f_v0, %f_v1, %f_v2, %f_v3}, [%rd_sptr];",
            "    cvt.rn.bf16x2.f32 %r_b0, %f_v1, %f_v0;",
            "    cvt.rn.bf16x2.f32 %r_b1, %f_v3, %f_v2;",
            "    st.global.v2.b32 [%rd_dptr], {%r_b0, %r_b1};",
        ]
    if vec == 4 and idt == "bfloat16" and odt == "float32":
        return [
            "    ld.global.v2.b32 {%r_b0, %r_b1}, [%rd_sptr];",
            "    mov.b32 {%h0, %h1}, %r_b0;",
            "    cvt.f32.bf16 %f_v0, %h0;",
            "    cvt.f32.bf16 %f_v1, %h1;",
            "    mov.b32 {%h0, %h1}, %r_b1;",
            "    cvt.f32.bf16 %f_v2, %h0;",
            "    cvt.f32.bf16 %f_v3, %h1;",
            "    st.global.v4.f32 [%rd_dptr], {%f_v0, %f_v1, %f_v2, %f_v3};",
        ]
    return [
        *emit_ld_elem(idt, "%f_v0", "%rd_sptr", "%h0"),
        *emit_st_elem(odt, "%f_v0", "%rd_dptr", "%h0"),
    ]


def _emit_vec_zero_store(odt: str, vec: int) -> list[str]:
    if (odt == "bfloat16" and vec == 8) or (odt == "float32" and vec == 4):
        return ["    st.global.v4.b32 [%rd_dptr], {%r_z, %r_z, %r_z, %r_z};"]
    if odt == "bfloat16" and vec == 4:
        return ["    st.global.v2.b32 [%rd_dptr], {%r_z, %r_z};"]
    if odt == "bfloat16":
        return ["    st.global.u16 [%rd_dptr], %h_z;"]
    return ["    st.global.b32 [%rd_dptr], %r_z;"]


def split_channels_3_ptx(
    target: str,
    *,
    in_dtype: str = "bfloat16",
    out_dtype: str | None = None,
    vec: int | None = None,
) -> tuple[str, str]:
    """Emit vectorized PDL zero-spill ``[M, d0+d1+d2] -> ([M, d0], [M, d1], [M, d2])`` kernel."""
    tgt = str(target).strip()
    ver = _ptx_version(tgt)
    idt = _check_dt(in_dtype, "in_dtype")
    odt = _check_dt(in_dtype if out_dtype is None else out_dtype, "out_dtype")
    def_vec = _default_copy_vec(idt, odt)
    v = def_vec if vec is None else int(vec)
    in_vbytes = v * (4 if idt == "float32" else 2)
    out_vbytes = v * (4 if odt == "float32" else 2)
    in_vsh = in_vbytes.bit_length() - 1
    out_vsh = out_vbytes.bit_length() - 1
    in_stride = 32 * in_vbytes
    out_stride = 32 * out_vbytes
    suffix = "" if v == def_vec else f"_v{v}"
    kname = f"hnet_split3_{idt}_{odt}{suffix}"
    copy_body = _emit_vec_copy_body(idt, odt, v)
    need_rvec = (idt == odt and v >= 4) or (idt != odt and v == 4)
    need_fvec = (idt != odt) or (idt == "float32" and v == 1)
    need_h16 = "bfloat16" in (idt, odt) and (v == 1 or idt != odt)
    lines = [
        f".version {ver}",
        f".target {tgt}",
        ".address_size 64",
        "",
        f".visible .entry {kname}(",
        "    .param .u64 p_src,",
        "    .param .u64 p_o0,",
        "    .param .u64 p_o1,",
        "    .param .u64 p_o2,",
        "    .param .u32 p_M,",
        "    .param .u32 p_v0,",
        "    .param .u32 p_v1,",
        "    .param .u32 p_v2",
        ")",
        ".maxntid 256, 1, 1",
        "{",
        "    .reg .pred %p_oob, %p_lp;",
        "    .reg .u32 %r_bx, %r_tid, %r_warp, %r_lane, %r_row, %r_M, %r_v0, %r_v1, %r_v2, %r_v01, %r_vtot, %r_k;",
        "    .reg .u64 %rd_src, %rd_dst, %rd_srow, %rd_sptr, %rd_dptr, %rd_off, %rd_lane_in, %rd_lane_out;",
        *(["    .reg .b32 %r_b0, %r_b1, %r_b2, %r_b3;"] if need_rvec else []),
        *(["    .reg .f32 %f_v0, %f_v1, %f_v2, %f_v3;"] if need_fvec else []),
        *(["    .reg .b16 %h0, %h1;"] if need_h16 else []),
        "",
        "    ld.param.u32 %r_M, [p_M];",
        "    ld.param.u32 %r_v0, [p_v0];",
        "    ld.param.u32 %r_v1, [p_v1];",
        "    ld.param.u32 %r_v2, [p_v2];",
        "    ld.param.u64 %rd_src, [p_src];",
        "    mov.u32 %r_bx, %ctaid.x;",
        "    mov.u32 %r_tid, %tid.x;",
        "    shr.u32 %r_warp, %r_tid, 5;",
        "    and.b32 %r_lane, %r_tid, 31;",
        "    mad.lo.u32 %r_row, %r_bx, 8, %r_warp;",
        "    griddepcontrol.wait;",
        "    setp.ge.u32 %p_oob, %r_row, %r_M;",
        "    @%p_oob bra DONE;",
        "",
        "    add.u32 %r_v01, %r_v0, %r_v1;",
        "    add.u32 %r_vtot, %r_v01, %r_v2;",
        "    mul.wide.u32 %rd_off, %r_row, %r_vtot;",
        f"    shl.b64 %rd_off, %rd_off, {in_vsh};",
        "    add.u64 %rd_srow, %rd_src, %rd_off;",
        "    cvt.u64.u32 %rd_lane_in, %r_lane;",
        f"    shl.b64 %rd_lane_in, %rd_lane_in, {in_vsh};",
        "    cvt.u64.u32 %rd_lane_out, %r_lane;",
        f"    shl.b64 %rd_lane_out, %rd_lane_out, {out_vsh};",
        "",
        "    // Slice 0: src[row, 0:v0] -> o0",
        "    add.u64 %rd_sptr, %rd_srow, %rd_lane_in;",
        "    ld.param.u64 %rd_dst, [p_o0];",
        "    mul.wide.u32 %rd_off, %r_row, %r_v0;",
        f"    shl.b64 %rd_off, %rd_off, {out_vsh};",
        "    add.u64 %rd_dptr, %rd_dst, %rd_off;",
        "    add.u64 %rd_dptr, %rd_dptr, %rd_lane_out;",
        "    mov.u32 %r_k, %r_lane;",
        "LOOP_0:",
        "    setp.lt.u32 %p_lp, %r_k, %r_v0;",
        "    @!%p_lp bra PART_1;",
        *copy_body,
        f"    add.u64 %rd_sptr, %rd_sptr, {in_stride};",
        f"    add.u64 %rd_dptr, %rd_dptr, {out_stride};",
        "    add.u32 %r_k, %r_k, 32;",
        "    bra LOOP_0;",
        "",
        "PART_1:",
        "    // Slice 1: src[row, v0:v0+v1] -> o1",
        "    cvt.u64.u32 %rd_off, %r_v0;",
        f"    shl.b64 %rd_off, %rd_off, {in_vsh};",
        "    add.u64 %rd_sptr, %rd_srow, %rd_off;",
        "    add.u64 %rd_sptr, %rd_sptr, %rd_lane_in;",
        "    ld.param.u64 %rd_dst, [p_o1];",
        "    mul.wide.u32 %rd_off, %r_row, %r_v1;",
        f"    shl.b64 %rd_off, %rd_off, {out_vsh};",
        "    add.u64 %rd_dptr, %rd_dst, %rd_off;",
        "    add.u64 %rd_dptr, %rd_dptr, %rd_lane_out;",
        "    mov.u32 %r_k, %r_lane;",
        "LOOP_1:",
        "    setp.lt.u32 %p_lp, %r_k, %r_v1;",
        "    @!%p_lp bra PART_2;",
        *copy_body,
        f"    add.u64 %rd_sptr, %rd_sptr, {in_stride};",
        f"    add.u64 %rd_dptr, %rd_dptr, {out_stride};",
        "    add.u32 %r_k, %r_k, 32;",
        "    bra LOOP_1;",
        "",
        "PART_2:",
        "    // Slice 2: src[row, v0+v1:vtot] -> o2",
        "    cvt.u64.u32 %rd_off, %r_v01;",
        f"    shl.b64 %rd_off, %rd_off, {in_vsh};",
        "    add.u64 %rd_sptr, %rd_srow, %rd_off;",
        "    add.u64 %rd_sptr, %rd_sptr, %rd_lane_in;",
        "    ld.param.u64 %rd_dst, [p_o2];",
        "    mul.wide.u32 %rd_off, %r_row, %r_v2;",
        f"    shl.b64 %rd_off, %rd_off, {out_vsh};",
        "    add.u64 %rd_dptr, %rd_dst, %rd_off;",
        "    add.u64 %rd_dptr, %rd_dptr, %rd_lane_out;",
        "    mov.u32 %r_k, %r_lane;",
        "LOOP_2:",
        "    setp.lt.u32 %p_lp, %r_k, %r_v2;",
        "    @!%p_lp bra DONE;",
        *copy_body,
        f"    add.u64 %rd_sptr, %rd_sptr, {in_stride};",
        f"    add.u64 %rd_dptr, %rd_dptr, {out_stride};",
        "    add.u32 %r_k, %r_k, 32;",
        "    bra LOOP_2;",
        "DONE:",
        "    griddepcontrol.launch_dependents;",
        "    ret;",
        "}",
        "",
    ]
    return kname, "\n".join(lines)


def concat_channels_3_ptx(
    target: str,
    *,
    in_dtype: str = "float32",
    out_dtype: str | None = None,
    vec: int | None = None,
) -> tuple[str, str]:
    """Emit vectorized PDL zero-spill backward adjoint ``([M, d0], [M, d1], [M, d2]) -> [M, d0+d1+d2]``."""
    tgt = str(target).strip()
    ver = _ptx_version(tgt)
    idt = _check_dt(in_dtype, "in_dtype")
    odt = _check_dt(in_dtype if out_dtype is None else out_dtype, "out_dtype")
    def_vec = _default_copy_vec(idt, odt)
    v = def_vec if vec is None else int(vec)
    in_vbytes = v * (4 if idt == "float32" else 2)
    out_vbytes = v * (4 if odt == "float32" else 2)
    in_vsh = in_vbytes.bit_length() - 1
    out_vsh = out_vbytes.bit_length() - 1
    in_stride = 32 * in_vbytes
    out_stride = 32 * out_vbytes
    suffix = "" if v == def_vec else f"_v{v}"
    kname = f"hnet_concat3_{idt}_{odt}{suffix}"
    copy_body = _emit_vec_copy_body(idt, odt, v)
    zero_body = _emit_vec_zero_store(odt, v)
    need_rvec = (idt == odt and v >= 4) or (idt != odt and v == 4)
    need_fvec = (idt != odt) or (idt == "float32" and v == 1)
    need_h16 = "bfloat16" in (idt, odt) and (v == 1 or idt != odt)
    need_hz = odt == "bfloat16" and v == 1
    lines = [
        f".version {ver}",
        f".target {tgt}",
        ".address_size 64",
        "",
        f".visible .entry {kname}(",
        "    .param .u64 p_i0,",
        "    .param .u64 p_i1,",
        "    .param .u64 p_i2,",
        "    .param .u64 p_dst,",
        "    .param .u32 p_M,",
        "    .param .u32 p_v0,",
        "    .param .u32 p_v1,",
        "    .param .u32 p_v2",
        ")",
        ".maxntid 256, 1, 1",
        "{",
        "    .reg .pred %p_oob, %p_lp, %p_null;",
        "    .reg .u32 %r_bx, %r_tid, %r_warp, %r_lane, %r_row, %r_M, %r_v0, %r_v1, %r_v2, %r_v01, %r_vtot, %r_k;",
        "    .reg .b32 %r_z;",
        "    .reg .u64 %rd_src, %rd_dst, %rd_drow, %rd_sptr, %rd_dptr, %rd_off, %rd_lane_in, %rd_lane_out;",
        *(["    .reg .b32 %r_b0, %r_b1, %r_b2, %r_b3;"] if need_rvec else []),
        *(["    .reg .f32 %f_v0, %f_v1, %f_v2, %f_v3;"] if need_fvec else []),
        *(["    .reg .b16 %h0, %h1;"] if need_h16 else []),
        *(["    .reg .b16 %h_z;"] if need_hz else []),
        "",
        "    ld.param.u32 %r_M, [p_M];",
        "    ld.param.u32 %r_v0, [p_v0];",
        "    ld.param.u32 %r_v1, [p_v1];",
        "    ld.param.u32 %r_v2, [p_v2];",
        "    ld.param.u64 %rd_dst, [p_dst];",
        "    mov.u32 %r_bx, %ctaid.x;",
        "    mov.u32 %r_tid, %tid.x;",
        "    shr.u32 %r_warp, %r_tid, 5;",
        "    and.b32 %r_lane, %r_tid, 31;",
        "    mad.lo.u32 %r_row, %r_bx, 8, %r_warp;",
        "    mov.b32 %r_z, 0;",
        *(["    mov.b16 %h_z, 0;"] if need_hz else []),
        "    griddepcontrol.wait;",
        "    setp.ge.u32 %p_oob, %r_row, %r_M;",
        "    @%p_oob bra DONE;",
        "",
        "    add.u32 %r_v01, %r_v0, %r_v1;",
        "    add.u32 %r_vtot, %r_v01, %r_v2;",
        "    mul.wide.u32 %rd_off, %r_row, %r_vtot;",
        f"    shl.b64 %rd_off, %rd_off, {out_vsh};",
        "    add.u64 %rd_drow, %rd_dst, %rd_off;",
        "    cvt.u64.u32 %rd_lane_in, %r_lane;",
        f"    shl.b64 %rd_lane_in, %rd_lane_in, {in_vsh};",
        "    cvt.u64.u32 %rd_lane_out, %r_lane;",
        f"    shl.b64 %rd_lane_out, %rd_lane_out, {out_vsh};",
        "",
        "    // Slice 0: i0 -> dst[row, 0:v0]",
        "    add.u64 %rd_dptr, %rd_drow, %rd_lane_out;",
        "    mov.u32 %r_k, %r_lane;",
        "    ld.param.u64 %rd_src, [p_i0];",
        "    setp.eq.u64 %p_null, %rd_src, 0;",
        "    @%p_null bra ZERO_0;",
        "    mul.wide.u32 %rd_off, %r_row, %r_v0;",
        f"    shl.b64 %rd_off, %rd_off, {in_vsh};",
        "    add.u64 %rd_sptr, %rd_src, %rd_off;",
        "    add.u64 %rd_sptr, %rd_sptr, %rd_lane_in;",
        "LOOP_0:",
        "    setp.lt.u32 %p_lp, %r_k, %r_v0;",
        "    @!%p_lp bra PART_1;",
        *copy_body,
        f"    add.u64 %rd_sptr, %rd_sptr, {in_stride};",
        f"    add.u64 %rd_dptr, %rd_dptr, {out_stride};",
        "    add.u32 %r_k, %r_k, 32;",
        "    bra LOOP_0;",
        "ZERO_0:",
        "    setp.lt.u32 %p_lp, %r_k, %r_v0;",
        "    @!%p_lp bra PART_1;",
        *zero_body,
        f"    add.u64 %rd_dptr, %rd_dptr, {out_stride};",
        "    add.u32 %r_k, %r_k, 32;",
        "    bra ZERO_0;",
        "",
        "PART_1:",
        "    // Slice 1: i1 -> dst[row, v0:v0+v1]",
        "    cvt.u64.u32 %rd_off, %r_v0;",
        f"    shl.b64 %rd_off, %rd_off, {out_vsh};",
        "    add.u64 %rd_dptr, %rd_drow, %rd_off;",
        "    add.u64 %rd_dptr, %rd_dptr, %rd_lane_out;",
        "    mov.u32 %r_k, %r_lane;",
        "    ld.param.u64 %rd_src, [p_i1];",
        "    setp.eq.u64 %p_null, %rd_src, 0;",
        "    @%p_null bra ZERO_1;",
        "    mul.wide.u32 %rd_off, %r_row, %r_v1;",
        f"    shl.b64 %rd_off, %rd_off, {in_vsh};",
        "    add.u64 %rd_sptr, %rd_src, %rd_off;",
        "    add.u64 %rd_sptr, %rd_sptr, %rd_lane_in;",
        "LOOP_1:",
        "    setp.lt.u32 %p_lp, %r_k, %r_v1;",
        "    @!%p_lp bra PART_2;",
        *copy_body,
        f"    add.u64 %rd_sptr, %rd_sptr, {in_stride};",
        f"    add.u64 %rd_dptr, %rd_dptr, {out_stride};",
        "    add.u32 %r_k, %r_k, 32;",
        "    bra LOOP_1;",
        "ZERO_1:",
        "    setp.lt.u32 %p_lp, %r_k, %r_v1;",
        "    @!%p_lp bra PART_2;",
        *zero_body,
        f"    add.u64 %rd_dptr, %rd_dptr, {out_stride};",
        "    add.u32 %r_k, %r_k, 32;",
        "    bra ZERO_1;",
        "",
        "PART_2:",
        "    // Slice 2: i2 -> dst[row, v0+v1:vtot]",
        "    cvt.u64.u32 %rd_off, %r_v01;",
        f"    shl.b64 %rd_off, %rd_off, {out_vsh};",
        "    add.u64 %rd_dptr, %rd_drow, %rd_off;",
        "    add.u64 %rd_dptr, %rd_dptr, %rd_lane_out;",
        "    mov.u32 %r_k, %r_lane;",
        "    ld.param.u64 %rd_src, [p_i2];",
        "    setp.eq.u64 %p_null, %rd_src, 0;",
        "    @%p_null bra ZERO_2;",
        "    mul.wide.u32 %rd_off, %r_row, %r_v2;",
        f"    shl.b64 %rd_off, %rd_off, {in_vsh};",
        "    add.u64 %rd_sptr, %rd_src, %rd_off;",
        "    add.u64 %rd_sptr, %rd_sptr, %rd_lane_in;",
        "LOOP_2:",
        "    setp.lt.u32 %p_lp, %r_k, %r_v2;",
        "    @!%p_lp bra DONE;",
        *copy_body,
        f"    add.u64 %rd_sptr, %rd_sptr, {in_stride};",
        f"    add.u64 %rd_dptr, %rd_dptr, {out_stride};",
        "    add.u32 %r_k, %r_k, 32;",
        "    bra LOOP_2;",
        "ZERO_2:",
        "    setp.lt.u32 %p_lp, %r_k, %r_v2;",
        "    @!%p_lp bra DONE;",
        *zero_body,
        f"    add.u64 %rd_dptr, %rd_dptr, {out_stride};",
        "    add.u32 %r_k, %r_k, 32;",
        "    bra ZERO_2;",
        "DONE:",
        "    griddepcontrol.launch_dependents;",
        "    ret;",
        "}",
        "",
    ]
    return kname, "\n".join(lines)


def split_channels_3_gpu(
    src: Any,
    o0: Any,
    o1: Any,
    o2: Any,
    d0: int,
    d1: int,
    d2: int,
    *,
    stream: Any = None,
    target: str | None = None,
) -> None:
    rows = int(src.shape[0])
    if rows <= 0:
        return
    tgt = str(resolve_target(target))
    idt = _check_dt(src, "src")
    odt = _check_dt(o0, "o0")
    c0, c1, c2 = int(d0), int(d1), int(d2)
    vec = _choose_copy_vec(idt, odt, (c0, c1, c2), (src, o0, o1, o2))
    kname, ptx = split_channels_3_ptx(tgt, in_dtype=idt, out_dtype=odt, vec=vec)
    nk = _load_kernel(("split3_v2", idt, odt, vec), kname, ptx, tgt)
    nk.launch(
        grid=((rows + 7) // 8, 1, 1),
        block=(256, 1, 1),
        args=[src, o0, o1, o2, ("u32", rows), ("u32", c0 // vec), ("u32", c1 // vec), ("u32", c2 // vec)],
        stream=resolve_stream(ref=src, stream=stream),
        pdl=True,
    )


def concat_channels_3_gpu(
    i0: Any | None,
    i1: Any | None,
    i2: Any | None,
    dst: Any,
    d0: int,
    d1: int,
    d2: int,
    *,
    stream: Any = None,
    target: str | None = None,
) -> None:
    rows = int(dst.shape[0])
    if rows <= 0:
        return
    tgt = str(resolve_target(target))
    ref_in = i0 if i0 is not None else (i1 if i1 is not None else (i2 if i2 is not None else dst))
    idt = _check_dt(ref_in, "in")
    odt = _check_dt(dst, "dst")
    c0, c1, c2 = int(d0), int(d1), int(d2)
    vec = _choose_copy_vec(idt, odt, (c0, c1, c2), (i0, i1, i2, dst))
    kname, ptx = concat_channels_3_ptx(tgt, in_dtype=idt, out_dtype=odt, vec=vec)
    nk = _load_kernel(("concat3_v2", idt, odt, vec), kname, ptx, tgt)
    null = ("u64", 0)
    nk.launch(
        grid=((rows + 7) // 8, 1, 1),
        block=(256, 1, 1),
        args=[
            i0 if i0 is not None else null,
            i1 if i1 is not None else null,
            i2 if i2 is not None else null,
            dst,
            ("u32", rows),
            ("u32", c0 // vec),
            ("u32", c1 // vec),
            ("u32", c2 // vec),
        ],
        stream=resolve_stream(ref=dst, stream=stream),
        pdl=True,
    )


# ---------------------------------------------------------------------------
# 2. Dynamic Chunking Helpers (doc_id -> masks, router_prob, threshold, confidence, STE, ratio_loss)
# ---------------------------------------------------------------------------


def doc_id_to_masks_ptx(target: str) -> tuple[str, str]:
    """Emit pure-PTX 8.8/9.5 kernel converting ``doc_id: int32[B, L]`` -> ``(is_first, valid): f32[B, L]``."""
    tgt = str(target).strip()
    ver = _ptx_version(tgt)
    kname = "hnet_doc_id_to_masks"
    lines = [
        f".version {ver}",
        f".target {tgt}",
        ".address_size 64",
        "",
        f".visible .entry {kname}(",
        "    .param .u64 p_doc,",
        "    .param .u64 p_first,",
        "    .param .u64 p_valid,",
        "    .param .u32 p_L",
        ")",
        ".maxntid 256, 1, 1",
        "{",
        "    .reg .pred %p_oob, %p_neg, %p_t0, %p_chg;",
        "    .reg .u32 %r_b, %r_bx, %r_tid, %r_t, %r_L;",
        "    .reg .s32 %r_doc, %r_prev;",
        "    .reg .u64 %rd_doc, %rd_first, %rd_valid, %rd_idx, %rd_off, %rd_ptr;",
        "    .reg .f32 %f_v, %f_f;",
        "",
        "    mov.u32 %r_b, %ctaid.x;",
        "    mov.u32 %r_bx, %ctaid.y;",
        "    mov.u32 %r_tid, %tid.x;",
        "    mad.lo.u32 %r_t, %r_bx, 256, %r_tid;",
        "    ld.param.u32 %r_L, [p_L];",
        "    setp.ge.u32 %p_oob, %r_t, %r_L;",
        "    @%p_oob bra DONE;",
        "",
        "    mul.wide.u32 %rd_idx, %r_b, %r_L;",
        "    cvt.u64.u32 %rd_off, %r_t;",
        "    add.u64 %rd_idx, %rd_idx, %rd_off;",
        "    shl.b64 %rd_off, %rd_idx, 2;",
        "",
        "    ld.param.u64 %rd_doc, [p_doc];",
        "    add.u64 %rd_ptr, %rd_doc, %rd_off;",
        "    ld.global.s32 %r_doc, [%rd_ptr];",
        "    setp.lt.s32 %p_neg, %r_doc, 0;",
        "    @%p_neg bra WRITE_ZERO;",
        "",
        "    mov.f32 %f_v, 0f3F800000;",
        "    setp.eq.u32 %p_t0, %r_t, 0;",
        "    @%p_t0 bra WRITE_FIRST;",
        "    sub.u64 %rd_ptr, %rd_ptr, 4;",
        "    ld.global.s32 %r_prev, [%rd_ptr];",
        "    setp.ne.s32 %p_chg, %r_doc, %r_prev;",
        "    selp.f32 %f_f, 0f3F800000, 0f00000000, %p_chg;",
        "    bra STORE_OUT;",
        "",
        "WRITE_FIRST:",
        "    mov.f32 %f_f, 0f3F800000;",
        "    bra STORE_OUT;",
        "",
        "WRITE_ZERO:",
        "    mov.f32 %f_v, 0f00000000;",
        "    mov.f32 %f_f, 0f00000000;",
        "",
        "STORE_OUT:",
        "    ld.param.u64 %rd_first, [p_first];",
        "    add.u64 %rd_ptr, %rd_first, %rd_off;",
        "    st.global.f32 [%rd_ptr], %f_f;",
        "    ld.param.u64 %rd_valid, [p_valid];",
        "    add.u64 %rd_ptr, %rd_valid, %rd_off;",
        "    st.global.f32 [%rd_ptr], %f_v;",
        "DONE:",
        "    ret;",
        "}",
        "",
    ]
    return kname, "\n".join(lines)


def doc_id_to_masks_gpu(doc_id: Any, is_first: Any, valid: Any, *, stream: Any = None, target: str | None = None) -> None:
    tgt = str(resolve_target(target))
    kname, ptx = doc_id_to_masks_ptx(tgt)
    nk = _load_kernel(("doc_masks",), kname, ptx, tgt)
    b, l_dim = int(doc_id.shape[0]), int(doc_id.shape[1])
    nk.launch(
        grid=(b, (l_dim + 255) // 256, 1),
        block=(256, 1, 1),
        args=[doc_id, is_first, valid, ("u32", l_dim)],
        stream=resolve_stream(ref=doc_id, stream=stream),
    )


def router_prob_fwd_ptx(target: str, *, cos_dtype: str = "float32") -> tuple[str, str]:
    """Emit pure-PTX 8.8/9.5 kernel ``p_eff = valid * (0.5*(1 - cos)*(1 - is_first) + is_first)``."""
    tgt = str(target).strip()
    ver = _ptx_version(tgt)
    cdt = _check_dt(cos_dtype, "cos_dtype")
    csh = _elem_shift(cdt)
    kname = f"hnet_router_prob_fwd_{cdt}"
    lines = [
        f".version {ver}",
        f".target {tgt}",
        ".address_size 64",
        "",
        f".visible .entry {kname}(",
        "    .param .u64 p_cos,",
        "    .param .u64 p_first,",
        "    .param .u64 p_valid,",
        "    .param .u64 p_out,",
        "    .param .u32 p_N",
        ")",
        ".maxntid 256, 1, 1",
        "{",
        "    .reg .pred %p_oob;",
        "    .reg .u32 %r_bx, %r_tid, %r_i, %r_N;",
        "    .reg .u64 %rd_i, %rd_off, %rd_base, %rd_ptr;",
        "    .reg .f32 %f_cos, %f_first, %f_valid, %f_p, %f_omf, %f_out;",
        *(["    .reg .b16 %h0;"] if cdt == "bfloat16" else []),
        "",
        "    mov.u32 %r_bx, %ctaid.x;",
        "    mov.u32 %r_tid, %tid.x;",
        "    mad.lo.u32 %r_i, %r_bx, 256, %r_tid;",
        "    ld.param.u32 %r_N, [p_N];",
        "    setp.ge.u32 %p_oob, %r_i, %r_N;",
        "    @%p_oob bra DONE;",
        "",
        "    cvt.u64.u32 %rd_i, %r_i;",
        f"    shl.b64 %rd_off, %rd_i, {csh};",
        "    ld.param.u64 %rd_base, [p_cos];",
        "    add.u64 %rd_ptr, %rd_base, %rd_off;",
        *emit_ld_elem(cdt, "%f_cos", "%rd_ptr", "%h0"),
        "    shl.b64 %rd_off, %rd_i, 2;",
        "    ld.param.u64 %rd_base, [p_first];",
        "    add.u64 %rd_ptr, %rd_base, %rd_off;",
        "    ld.global.f32 %f_first, [%rd_ptr];",
        "    ld.param.u64 %rd_base, [p_valid];",
        "    add.u64 %rd_ptr, %rd_base, %rd_off;",
        "    ld.global.f32 %f_valid, [%rd_ptr];",
        "",
        "    sub.f32 %f_p, 0f3F800000, %f_cos;",
        "    mul.f32 %f_p, %f_p, 0f3F000000;",
        "    sub.f32 %f_omf, 0f3F800000, %f_first;",
        "    fma.rn.f32 %f_out, %f_p, %f_omf, %f_first;",
        "    mul.f32 %f_out, %f_out, %f_valid;",
        "",
        "    ld.param.u64 %rd_base, [p_out];",
        "    add.u64 %rd_ptr, %rd_base, %rd_off;",
        "    st.global.f32 [%rd_ptr], %f_out;",
        "DONE:",
        "    ret;",
        "}",
        "",
    ]
    return kname, "\n".join(lines)


def router_prob_bwd_ptx(target: str, *, dcos_dtype: str = "float32") -> tuple[str, str]:
    """Emit pure-PTX 8.8/9.5 backward kernel ``d_cos = -0.5 * dp * valid * (1 - is_first)``."""
    tgt = str(target).strip()
    ver = _ptx_version(tgt)
    ddt = _check_dt(dcos_dtype, "dcos_dtype")
    dsh = _elem_shift(ddt)
    kname = f"hnet_router_prob_bwd_{ddt}"
    lines = [
        f".version {ver}",
        f".target {tgt}",
        ".address_size 64",
        "",
        f".visible .entry {kname}(",
        "    .param .u64 p_dp,",
        "    .param .u64 p_first,",
        "    .param .u64 p_valid,",
        "    .param .u64 p_dcos,",
        "    .param .u32 p_N",
        ")",
        ".maxntid 256, 1, 1",
        "{",
        "    .reg .pred %p_oob;",
        "    .reg .u32 %r_bx, %r_tid, %r_i, %r_N;",
        "    .reg .u64 %rd_i, %rd_off, %rd_base, %rd_ptr;",
        "    .reg .f32 %f_dp, %f_first, %f_valid, %f_omf, %f_out;",
        *(["    .reg .b16 %h0;"] if ddt == "bfloat16" else []),
        "",
        "    mov.u32 %r_bx, %ctaid.x;",
        "    mov.u32 %r_tid, %tid.x;",
        "    mad.lo.u32 %r_i, %r_bx, 256, %r_tid;",
        "    ld.param.u32 %r_N, [p_N];",
        "    setp.ge.u32 %p_oob, %r_i, %r_N;",
        "    @%p_oob bra DONE;",
        "",
        "    cvt.u64.u32 %rd_i, %r_i;",
        "    shl.b64 %rd_off, %rd_i, 2;",
        "    ld.param.u64 %rd_base, [p_dp];",
        "    add.u64 %rd_ptr, %rd_base, %rd_off;",
        "    ld.global.f32 %f_dp, [%rd_ptr];",
        "    ld.param.u64 %rd_base, [p_first];",
        "    add.u64 %rd_ptr, %rd_base, %rd_off;",
        "    ld.global.f32 %f_first, [%rd_ptr];",
        "    ld.param.u64 %rd_base, [p_valid];",
        "    add.u64 %rd_ptr, %rd_base, %rd_off;",
        "    ld.global.f32 %f_valid, [%rd_ptr];",
        "",
        "    sub.f32 %f_omf, 0f3F800000, %f_first;",
        "    mul.f32 %f_out, %f_dp, %f_omf;",
        "    mul.f32 %f_out, %f_out, %f_valid;",
        "    mul.f32 %f_out, %f_out, 0fBF000000;",
        "",
        f"    shl.b64 %rd_off, %rd_i, {dsh};",
        "    ld.param.u64 %rd_base, [p_dcos];",
        "    add.u64 %rd_ptr, %rd_base, %rd_off;",
        *emit_st_elem(ddt, "%f_out", "%rd_ptr", "%h0"),
        "DONE:",
        "    ret;",
        "}",
        "",
    ]
    return kname, "\n".join(lines)


def router_prob_fwd_gpu(
    cos_sim: Any, is_first: Any, valid: Any, out: Any, *, stream: Any = None, target: str | None = None
) -> None:
    tgt = str(resolve_target(target))
    cdt = _check_dt(cos_sim, "cos_sim")
    kname, ptx = router_prob_fwd_ptx(tgt, cos_dtype=cdt)
    nk = _load_kernel(("router_prob_fwd", cdt), kname, ptx, tgt)
    n = int(cos_sim.numel())
    nk.launch(
        grid=((n + 255) // 256, 1, 1),
        block=(256, 1, 1),
        args=[cos_sim, is_first, valid, out, ("u32", n)],
        stream=resolve_stream(ref=cos_sim, stream=stream),
    )


def router_prob_bwd_gpu(
    dp: Any, is_first: Any, valid: Any, dcos: Any, *, stream: Any = None, target: str | None = None
) -> None:
    tgt = str(resolve_target(target))
    ddt = _check_dt(dcos, "dcos")
    kname, ptx = router_prob_bwd_ptx(tgt, dcos_dtype=ddt)
    nk = _load_kernel(("router_prob_bwd", ddt), kname, ptx, tgt)
    n = int(dp.numel())
    nk.launch(
        grid=((n + 255) // 256, 1, 1),
        block=(256, 1, 1),
        args=[dp, is_first, valid, dcos, ("u32", n)],
        stream=resolve_stream(ref=dp, stream=stream),
    )


def threshold_boundary_ptx(target: str) -> tuple[str, str]:
    """Emit pure-PTX 8.8/9.5 boundary decision kernel ``b = (valid && (is_first || p_eff >= 0.5))``."""
    tgt = str(target).strip()
    ver = _ptx_version(tgt)
    kname = "hnet_threshold_boundary"
    lines = [
        f".version {ver}",
        f".target {tgt}",
        ".address_size 64",
        "",
        f".visible .entry {kname}(",
        "    .param .u64 p_peff,",
        "    .param .u64 p_doc,",
        "    .param .u64 p_bi32,",
        "    .param .u64 p_bf32,",
        "    .param .u32 p_L",
        ")",
        ".maxntid 256, 1, 1",
        "{",
        "    .reg .pred %p_oob, %p_neg, %p_t0, %p_chg, %p_ge, %p_b;",
        "    .reg .u32 %r_b, %r_bx, %r_tid, %r_t, %r_L;",
        "    .reg .s32 %r_doc, %r_prev, %r_bi;",
        "    .reg .u64 %rd_idx, %rd_off, %rd_base, %rd_ptr;",
        "    .reg .f32 %f_p, %f_bf;",
        "",
        "    mov.u32 %r_b, %ctaid.x;",
        "    mov.u32 %r_bx, %ctaid.y;",
        "    mov.u32 %r_tid, %tid.x;",
        "    mad.lo.u32 %r_t, %r_bx, 256, %r_tid;",
        "    ld.param.u32 %r_L, [p_L];",
        "    setp.ge.u32 %p_oob, %r_t, %r_L;",
        "    @%p_oob bra DONE;",
        "",
        "    mul.wide.u32 %rd_idx, %r_b, %r_L;",
        "    cvt.u64.u32 %rd_off, %r_t;",
        "    add.u64 %rd_idx, %rd_idx, %rd_off;",
        "    shl.b64 %rd_off, %rd_idx, 2;",
        "",
        "    ld.param.u64 %rd_base, [p_doc];",
        "    add.u64 %rd_ptr, %rd_base, %rd_off;",
        "    ld.global.s32 %r_doc, [%rd_ptr];",
        "    setp.lt.s32 %p_neg, %r_doc, 0;",
        "    @%p_neg bra WRITE_ZERO;",
        "",
        "    setp.eq.u32 %p_t0, %r_t, 0;",
        "    @%p_t0 bra WRITE_ONE;",
        "    sub.u64 %rd_ptr, %rd_ptr, 4;",
        "    ld.global.s32 %r_prev, [%rd_ptr];",
        "    setp.ne.s32 %p_chg, %r_doc, %r_prev;",
        "    @%p_chg bra WRITE_ONE;",
        "",
        "    ld.param.u64 %rd_base, [p_peff];",
        "    add.u64 %rd_ptr, %rd_base, %rd_off;",
        "    ld.global.f32 %f_p, [%rd_ptr];",
        "    setp.ge.f32 %p_b, %f_p, 0f3F000000;",
        "    selp.s32 %r_bi, 1, 0, %p_b;",
        "    selp.f32 %f_bf, 0f3F800000, 0f00000000, %p_b;",
        "    bra STORE_OUT;",
        "",
        "WRITE_ONE:",
        "    mov.s32 %r_bi, 1;",
        "    mov.f32 %f_bf, 0f3F800000;",
        "    bra STORE_OUT;",
        "",
        "WRITE_ZERO:",
        "    mov.s32 %r_bi, 0;",
        "    mov.f32 %f_bf, 0f00000000;",
        "",
        "STORE_OUT:",
        "    ld.param.u64 %rd_base, [p_bi32];",
        "    add.u64 %rd_ptr, %rd_base, %rd_off;",
        "    st.global.s32 [%rd_ptr], %r_bi;",
        "    ld.param.u64 %rd_base, [p_bf32];",
        "    add.u64 %rd_ptr, %rd_base, %rd_off;",
        "    st.global.f32 [%rd_ptr], %f_bf;",
        "DONE:",
        "    ret;",
        "}",
        "",
    ]
    return kname, "\n".join(lines)


def threshold_boundary_gpu(
    p_eff: Any, doc_id: Any, b_i32: Any, b_f32: Any, *, stream: Any = None, target: str | None = None
) -> None:
    tgt = str(resolve_target(target))
    kname, ptx = threshold_boundary_ptx(tgt)
    nk = _load_kernel(("thresh_bnd",), kname, ptx, tgt)
    b, l_dim = int(doc_id.shape[0]), int(doc_id.shape[1])
    nk.launch(
        grid=(b, (l_dim + 255) // 256, 1),
        block=(256, 1, 1),
        args=[p_eff, doc_id, b_i32, b_f32, ("u32", l_dim)],
        stream=resolve_stream(ref=p_eff, stream=stream),
    )


def selected_confidence_fwd_ptx(target: str) -> tuple[str, str]:
    """Emit pure-PTX 8.8/9.5 kernel ``c_t = valid * (p * b + (1 - p) * (1 - b))``."""
    tgt = str(target).strip()
    ver = _ptx_version(tgt)
    kname = "hnet_selected_conf_fwd"
    lines = [
        f".version {ver}",
        f".target {tgt}",
        ".address_size 64",
        "",
        f".visible .entry {kname}(",
        "    .param .u64 p_p,",
        "    .param .u64 p_b,",
        "    .param .u64 p_valid,",
        "    .param .u64 p_c,",
        "    .param .u32 p_N",
        ")",
        ".maxntid 256, 1, 1",
        "{",
        "    .reg .pred %p_oob;",
        "    .reg .u32 %r_bx, %r_tid, %r_i, %r_N;",
        "    .reg .u64 %rd_i, %rd_off, %rd_base, %rd_ptr;",
        "    .reg .f32 %f_p, %f_b, %f_v, %f_omp, %f_omb, %f_c;",
        "",
        "    mov.u32 %r_bx, %ctaid.x;",
        "    mov.u32 %r_tid, %tid.x;",
        "    mad.lo.u32 %r_i, %r_bx, 256, %r_tid;",
        "    ld.param.u32 %r_N, [p_N];",
        "    setp.ge.u32 %p_oob, %r_i, %r_N;",
        "    @%p_oob bra DONE;",
        "",
        "    cvt.u64.u32 %rd_i, %r_i;",
        "    shl.b64 %rd_off, %rd_i, 2;",
        "    ld.param.u64 %rd_base, [p_p];",
        "    add.u64 %rd_ptr, %rd_base, %rd_off;",
        "    ld.global.f32 %f_p, [%rd_ptr];",
        "    ld.param.u64 %rd_base, [p_b];",
        "    add.u64 %rd_ptr, %rd_base, %rd_off;",
        "    ld.global.f32 %f_b, [%rd_ptr];",
        "    ld.param.u64 %rd_base, [p_valid];",
        "    add.u64 %rd_ptr, %rd_base, %rd_off;",
        "    ld.global.f32 %f_v, [%rd_ptr];",
        "",
        "    sub.f32 %f_omp, 0f3F800000, %f_p;",
        "    sub.f32 %f_omb, 0f3F800000, %f_b;",
        "    mul.f32 %f_c, %f_omp, %f_omb;",
        "    fma.rn.f32 %f_c, %f_p, %f_b, %f_c;",
        "    mul.f32 %f_c, %f_c, %f_v;",
        "",
        "    ld.param.u64 %rd_base, [p_c];",
        "    add.u64 %rd_ptr, %rd_base, %rd_off;",
        "    st.global.f32 [%rd_ptr], %f_c;",
        "DONE:",
        "    ret;",
        "}",
        "",
    ]
    return kname, "\n".join(lines)


def selected_confidence_bwd_ptx(target: str) -> tuple[str, str]:
    """Emit pure-PTX 8.8/9.5 backward kernel ``dp = valid * dc * (2*b - 1)``."""
    tgt = str(target).strip()
    ver = _ptx_version(tgt)
    kname = "hnet_selected_conf_bwd"
    lines = [
        f".version {ver}",
        f".target {tgt}",
        ".address_size 64",
        "",
        f".visible .entry {kname}(",
        "    .param .u64 p_dc,",
        "    .param .u64 p_b,",
        "    .param .u64 p_valid,",
        "    .param .u64 p_dp,",
        "    .param .u32 p_N",
        ")",
        ".maxntid 256, 1, 1",
        "{",
        "    .reg .pred %p_oob;",
        "    .reg .u32 %r_bx, %r_tid, %r_i, %r_N;",
        "    .reg .u64 %rd_i, %rd_off, %rd_base, %rd_ptr;",
        "    .reg .f32 %f_dc, %f_b, %f_v, %f_sgn, %f_dp;",
        "",
        "    mov.u32 %r_bx, %ctaid.x;",
        "    mov.u32 %r_tid, %tid.x;",
        "    mad.lo.u32 %r_i, %r_bx, 256, %r_tid;",
        "    ld.param.u32 %r_N, [p_N];",
        "    setp.ge.u32 %p_oob, %r_i, %r_N;",
        "    @%p_oob bra DONE;",
        "",
        "    cvt.u64.u32 %rd_i, %r_i;",
        "    shl.b64 %rd_off, %rd_i, 2;",
        "    ld.param.u64 %rd_base, [p_dc];",
        "    add.u64 %rd_ptr, %rd_base, %rd_off;",
        "    ld.global.f32 %f_dc, [%rd_ptr];",
        "    ld.param.u64 %rd_base, [p_b];",
        "    add.u64 %rd_ptr, %rd_base, %rd_off;",
        "    ld.global.f32 %f_b, [%rd_ptr];",
        "    ld.param.u64 %rd_base, [p_valid];",
        "    add.u64 %rd_ptr, %rd_base, %rd_off;",
        "    ld.global.f32 %f_v, [%rd_ptr];",
        "",
        "    fma.rn.f32 %f_sgn, %f_b, 0f40000000, 0fBF800000;",
        "    mul.f32 %f_dp, %f_dc, %f_sgn;",
        "    mul.f32 %f_dp, %f_dp, %f_v;",
        "",
        "    ld.param.u64 %rd_base, [p_dp];",
        "    add.u64 %rd_ptr, %rd_base, %rd_off;",
        "    st.global.f32 [%rd_ptr], %f_dp;",
        "DONE:",
        "    ret;",
        "}",
        "",
    ]
    return kname, "\n".join(lines)


def selected_confidence_fwd_gpu(
    p_eff: Any, b_f32: Any, valid: Any, out: Any, *, stream: Any = None, target: str | None = None
) -> None:
    tgt = str(resolve_target(target))
    kname, ptx = selected_confidence_fwd_ptx(tgt)
    nk = _load_kernel(("sel_conf_fwd",), kname, ptx, tgt)
    n = int(p_eff.numel())
    nk.launch(
        grid=((n + 255) // 256, 1, 1),
        block=(256, 1, 1),
        args=[p_eff, b_f32, valid, out, ("u32", n)],
        stream=resolve_stream(ref=p_eff, stream=stream),
    )


def selected_confidence_bwd_gpu(
    dc: Any, b_f32: Any, valid: Any, dp: Any, *, stream: Any = None, target: str | None = None
) -> None:
    tgt = str(resolve_target(target))
    kname, ptx = selected_confidence_bwd_ptx(tgt)
    nk = _load_kernel(("sel_conf_bwd",), kname, ptx, tgt)
    n = int(dc.numel())
    nk.launch(
        grid=((n + 255) // 256, 1, 1),
        block=(256, 1, 1),
        args=[dc, b_f32, valid, dp, ("u32", n)],
        stream=resolve_stream(ref=dc, stream=stream),
    )


def ste_modulate_fwd_ptx(target: str, *, z_dtype: str = "bfloat16", multiply_c: bool = False) -> tuple[str, str]:
    """Emit pure-PTX 8.8/9.5 STE forward kernel: copy (``ste=1``) or ``z * c`` (``multiply_c=True``)."""
    tgt = str(target).strip()
    ver = _ptx_version(tgt)
    zdt = _check_dt(z_dtype, "z_dtype")
    zsh = _elem_shift(zdt)
    mtag = "mulc" if multiply_c else "ste1"
    kname = f"hnet_ste_mod_fwd_{zdt}_{mtag}"
    scale_lines = (
        [
            "    ld.param.u64 %rd_c, [p_c];",
            "    cvt.u64.u32 %rd_off, %r_row;",
            "    shl.b64 %rd_off, %rd_off, 2;",
            "    add.u64 %rd_ptr, %rd_c, %rd_off;",
            "    ld.global.f32 %f_c, [%rd_ptr];",
            "    mul.f32 %f_v, %f_v, %f_c;",
        ]
        if multiply_c
        else []
    )
    lines = [
        f".version {ver}",
        f".target {tgt}",
        ".address_size 64",
        "",
        f".visible .entry {kname}(",
        "    .param .u64 p_z,",
        "    .param .u64 p_c,",
        "    .param .u64 p_y,",
        "    .param .u32 p_D",
        ")",
        ".maxntid 256, 1, 1",
        "{",
        "    .reg .pred %p_oob;",
        "    .reg .u32 %r_row, %r_bx, %r_tid, %r_d, %r_D;",
        "    .reg .u64 %rd_d, %rd_off, %rd_z, %rd_c, %rd_y, %rd_ptr;",
        "    .reg .f32 %f_v, %f_c;",
        *(["    .reg .b16 %h0;"] if zdt == "bfloat16" else []),
        "",
        "    mov.u32 %r_row, %ctaid.x;",
        "    mov.u32 %r_bx, %ctaid.y;",
        "    mov.u32 %r_tid, %tid.x;",
        "    mad.lo.u32 %r_d, %r_bx, 256, %r_tid;",
        "    ld.param.u32 %r_D, [p_D];",
        "    setp.ge.u32 %p_oob, %r_d, %r_D;",
        "    @%p_oob bra DONE;",
        "",
        "    cvt.u64.u32 %rd_d, %r_d;",
        "    mul.wide.u32 %rd_off, %r_row, %r_D;",
        "    add.u64 %rd_off, %rd_off, %rd_d;",
        f"    shl.b64 %rd_off, %rd_off, {zsh};",
        "    ld.param.u64 %rd_z, [p_z];",
        "    add.u64 %rd_ptr, %rd_z, %rd_off;",
        *emit_ld_elem(zdt, "%f_v", "%rd_ptr", "%h0"),
        *scale_lines,
        "    ld.param.u64 %rd_y, [p_y];",
        "    add.u64 %rd_ptr, %rd_y, %rd_off;",
        *emit_st_elem(zdt, "%f_v", "%rd_ptr", "%h0"),
        "DONE:",
        "    ret;",
        "}",
        "",
    ]
    return kname, "\n".join(lines)


def ste_modulate_bwd_ptx(
    target: str,
    *,
    z_dtype: str = "bfloat16",
    dy_dtype: str = "float32",
    dz_dtype: str = "float32",
    multiply_c: bool = False,
    compute_dc: bool = True,
) -> tuple[str, str]:
    """Emit deterministic 256-thread CTA-per-row backward for STE modulation (zero float atomics)."""
    tgt = str(target).strip()
    ver = _ptx_version(tgt)
    zdt = _check_dt(z_dtype, "z_dtype")
    dydt = _check_dt(dy_dtype, "dy_dtype")
    dzdt = _check_dt(dz_dtype, "dz_dtype")
    zsh, dysh, dzsh = _elem_shift(zdt), _elem_shift(dydt), _elem_shift(dzdt)
    need_h16 = "bfloat16" in (zdt, dydt, dzdt)
    mtag = "mulc" if multiply_c else "ste1"
    dctag = "dc1" if compute_dc else "dc0"
    kname = f"hnet_ste_mod_bwd_{zdt}_{dydt}_{dzdt}_{mtag}_{dctag}"

    scale_dz = ["    mul.f32 %f_dz, %f_dy, %f_c;"] if multiply_c else ["    mov.f32 %f_dz, %f_dy;"]
    dc_acc = ["    fma.rn.f32 %f_acc, %f_dy, %f_z, %f_acc;"] if compute_dc else []
    dc_red = (
        [
            *emit_cta_reduce_sum_256("%f_acc", "sm_dot", label="AFTER_STE_DOT"),
            "    setp.eq.u32 %p_t0, %r_tid, 0;",
            "    @!%p_t0 bra DONE;",
            "    ld.param.u64 %rd_dc, [p_dc];",
            "    setp.eq.u64 %p_null, %rd_dc, 0;",
            "    @%p_null bra DONE;",
            "    cvt.u64.u32 %rd_off, %r_row;",
            "    shl.b64 %rd_off, %rd_off, 2;",
            "    add.u64 %rd_ptr, %rd_dc, %rd_off;",
            "    st.global.f32 [%rd_ptr], %f_acc;",
        ]
        if compute_dc
        else []
    )
    lines = [
        f".version {ver}",
        f".target {tgt}",
        ".address_size 64",
        "",
        f".visible .entry {kname}(",
        "    .param .u64 p_z,",
        "    .param .u64 p_c,",
        "    .param .u64 p_dy,",
        "    .param .u64 p_dz,",
        "    .param .u64 p_dc,",
        "    .param .u32 p_D",
        ")",
        ".maxntid 256, 1, 1",
        "{",
        *(["    .shared .align 4 .f32 sm_dot[8];"] if compute_dc else []),
        "    .reg .pred %p_done, %p_l0, %p_t0, %p_null, %p_dz_ok;",
        "    .reg .u32 %r_row, %r_tid, %r_D, %r_d, %lane, %warp;",
        "    .reg .u64 %rd_base, %rd_z_row, %rd_dy_row, %rd_dz_row, %rd_c, %rd_dc;",
        "    .reg .u64 %rd_d64, %rd_off, %rd_ptr, %tmp_rd0, %p_off;",
        "    .reg .f32 %f_c, %f_z, %f_dy, %f_dz, %f_acc, %sh;",
        *(["    .reg .b16 %h0;"] if need_h16 else []),
        "",
        "    mov.u32 %r_row, %ctaid.x;",
        "    mov.u32 %r_tid, %tid.x;",
        "    and.b32 %lane, %r_tid, 31;",
        "    shr.u32 %warp, %r_tid, 5;",
        "    ld.param.u32 %r_D, [p_D];",
        "",
        "    mov.f32 %f_c, 0f3F800000;",
        *(
            [
                "    ld.param.u64 %rd_c, [p_c];",
                "    cvt.u64.u32 %rd_off, %r_row;",
                "    shl.b64 %rd_off, %rd_off, 2;",
                "    add.u64 %rd_ptr, %rd_c, %rd_off;",
                "    ld.global.f32 %f_c, [%rd_ptr];",
            ]
            if multiply_c
            else []
        ),
        "",
        "    mul.wide.u32 %rd_base, %r_row, %r_D;",
        "    ld.param.u64 %rd_z_row, [p_z];",
        f"    shl.b64 %rd_off, %rd_base, {zsh};",
        "    add.u64 %rd_z_row, %rd_z_row, %rd_off;",
        "    ld.param.u64 %rd_dy_row, [p_dy];",
        f"    shl.b64 %rd_off, %rd_base, {dysh};",
        "    add.u64 %rd_dy_row, %rd_dy_row, %rd_off;",
        "    ld.param.u64 %rd_dz_row, [p_dz];",
        "    setp.ne.u64 %p_dz_ok, %rd_dz_row, 0;",
        f"    shl.b64 %rd_off, %rd_base, {dzsh};",
        "    add.u64 %rd_dz_row, %rd_dz_row, %rd_off;",
        "",
        "    mov.f32 %f_acc, 0f00000000;",
        "    mov.u32 %r_d, %r_tid;",
        "LOOP_D:",
        "    setp.ge.u32 %p_done, %r_d, %r_D;",
        "    @%p_done bra END_D;",
        "    cvt.u64.u32 %rd_d64, %r_d;",
        f"    shl.b64 %rd_off, %rd_d64, {dysh};",
        "    add.u64 %rd_ptr, %rd_dy_row, %rd_off;",
        *emit_ld_elem(dydt, "%f_dy", "%rd_ptr", "%h0"),
        *(
            [
                f"    shl.b64 %rd_off, %rd_d64, {zsh};",
                "    add.u64 %rd_ptr, %rd_z_row, %rd_off;",
                *emit_ld_elem(zdt, "%f_z", "%rd_ptr", "%h0"),
            ]
            if compute_dc
            else []
        ),
        *dc_acc,
        "    @!%p_dz_ok bra NEXT_D;",
        *scale_dz,
        f"    shl.b64 %rd_off, %rd_d64, {dzsh};",
        "    add.u64 %rd_ptr, %rd_dz_row, %rd_off;",
        *emit_st_elem(dzdt, "%f_dz", "%rd_ptr", "%h0"),
        "NEXT_D:",
        "    add.u32 %r_d, %r_d, 256;",
        "    bra LOOP_D;",
        "END_D:",
        *dc_red,
        "DONE:",
        "    ret;",
        "}",
        "",
    ]
    return kname, "\n".join(lines)


def ste_modulate_fwd_gpu(
    z_up: Any,
    c_t: Any,
    out: Any,
    *,
    multiply_c: bool = False,
    stream: Any = None,
    target: str | None = None,
) -> None:
    tgt = str(resolve_target(target))
    zdt = _check_dt(z_up, "z_up")
    kname, ptx = ste_modulate_fwd_ptx(tgt, z_dtype=zdt, multiply_c=multiply_c)
    nk = _load_kernel(("ste_fwd", zdt, bool(multiply_c)), kname, ptx, tgt)
    rows = int(z_up.shape[0]) * int(z_up.shape[1])
    d_dim = int(z_up.shape[2])
    nk.launch(
        grid=(rows, (d_dim + 255) // 256, 1),
        block=(256, 1, 1),
        args=[z_up, c_t, out, ("u32", d_dim)],
        stream=resolve_stream(ref=z_up, stream=stream),
    )


def ste_modulate_bwd_gpu(
    z_up: Any,
    c_t: Any,
    dy: Any,
    dz: Any | None,
    dc: Any | None,
    *,
    multiply_c: bool = False,
    compute_dc: bool = True,
    stream: Any = None,
    target: str | None = None,
) -> None:
    tgt = str(resolve_target(target))
    zdt = _check_dt(z_up, "z_up")
    dydt = _check_dt(dy, "dy")
    dzdt = _check_dt(dz, "dz") if dz is not None else dydt
    eff_dc = bool(compute_dc) and (dc is not None)
    kname, ptx = ste_modulate_bwd_ptx(
        tgt, z_dtype=zdt, dy_dtype=dydt, dz_dtype=dzdt, multiply_c=multiply_c, compute_dc=eff_dc
    )
    nk = _load_kernel(("ste_bwd", zdt, dydt, dzdt, bool(multiply_c), eff_dc), kname, ptx, tgt)
    rows = int(z_up.shape[0]) * int(z_up.shape[1])
    d_dim = int(z_up.shape[2])
    null = ("u64", 0)
    nk.launch(
        grid=(rows, 1, 1),
        block=(256, 1, 1),
        args=[z_up, c_t, dy, dz if dz is not None else null, dc if eff_dc else null, ("u32", d_dim)],
        stream=resolve_stream(ref=dy, stream=stream),
    )


def ratio_loss_fwd_ptx(target: str) -> tuple[str, str]:
    """Emit single-CTA deterministic PTX 8.8/9.5 kernel for H-Net ratio loss (zero host sync)."""
    tgt = str(target).strip()
    ver = _ptx_version(tgt)
    kname = "hnet_ratio_loss_fwd"
    lines = [
        f".version {ver}",
        f".target {tgt}",
        ".address_size 64",
        "",
        f".visible .entry {kname}(",
        "    .param .u64 p_peff,",
        "    .param .u64 p_bf32,",
        "    .param .u64 p_valid,",
        "    .param .u64 p_loss_out,",
        "    .param .u64 p_stats_out,",
        "    .param .u32 p_N,",
        "    .param .f32 p_target_ratio,",
        "    .param .f32 p_weight",
        ")",
        ".maxntid 256, 1, 1",
        "{",
        "    .shared .align 4 .f32 sm_b[8];",
        "    .shared .align 4 .f32 sm_p[8];",
        "    .shared .align 4 .f32 sm_v[8];",
        "    .reg .pred %p_done, %p_l0, %p_t0, %p_vpos, %p_has_st;",
        "    .reg .u32 %r_tid, %r_i, %r_N, %lane, %warp;",
        "    .reg .u64 %rd_i, %rd_off, %rd_p, %rd_b, %rd_v, %rd_ptr, %rd_out, %rd_st, %tmp_rd0, %p_off;",
        "    .reg .f32 %f_sb, %f_sp, %f_sv, %f_p, %f_b, %f_v, %sh;",
        "    .reg .f32 %f_F, %f_G, %f_N, %f_Nm1, %f_omF, %f_omG, %f_t0, %f_t1, %f_loss, %f_w;",
        "",
        "    mov.u32 %r_tid, %tid.x;",
        "    and.b32 %lane, %r_tid, 31;",
        "    shr.u32 %warp, %r_tid, 5;",
        "    ld.param.u32 %r_N, [p_N];",
        "    ld.param.u64 %rd_p, [p_peff];",
        "    ld.param.u64 %rd_b, [p_bf32];",
        "    ld.param.u64 %rd_v, [p_valid];",
        "",
        "    mov.f32 %f_sb, 0f00000000;",
        "    mov.f32 %f_sp, 0f00000000;",
        "    mov.f32 %f_sv, 0f00000000;",
        "    mov.u32 %r_i, %r_tid;",
        "LOOP_I:",
        "    setp.ge.u32 %p_done, %r_i, %r_N;",
        "    @%p_done bra END_I;",
        "    cvt.u64.u32 %rd_i, %r_i;",
        "    shl.b64 %rd_off, %rd_i, 2;",
        "    add.u64 %rd_ptr, %rd_v, %rd_off;",
        "    ld.global.f32 %f_v, [%rd_ptr];",
        "    add.u64 %rd_ptr, %rd_b, %rd_off;",
        "    ld.global.f32 %f_b, [%rd_ptr];",
        "    add.u64 %rd_ptr, %rd_p, %rd_off;",
        "    ld.global.f32 %f_p, [%rd_ptr];",
        "    fma.rn.f32 %f_sb, %f_b, %f_v, %f_sb;",
        "    fma.rn.f32 %f_sp, %f_p, %f_v, %f_sp;",
        "    add.f32 %f_sv, %f_sv, %f_v;",
        "    add.u32 %r_i, %r_i, 256;",
        "    bra LOOP_I;",
        "END_I:",
        *emit_cta_reduce_sum_256("%f_sb", "sm_b", label="AFTER_RL_B"),
        *emit_cta_reduce_sum_256("%f_sp", "sm_p", label="AFTER_RL_P"),
        *emit_cta_reduce_sum_256("%f_sv", "sm_v", label="AFTER_RL_V"),
        "",
        "    setp.eq.u32 %p_t0, %r_tid, 0;",
        "    @!%p_t0 bra DONE;",
        "    mov.f32 %f_F, 0f00000000;",
        "    mov.f32 %f_G, 0f00000000;",
        "    mov.f32 %f_loss, 0f00000000;",
        "    setp.gt.f32 %p_vpos, %f_sv, 0f00000000;",
        "    @!%p_vpos bra STORE_RL;",
        "    div.rn.f32 %f_F, %f_sb, %f_sv;",
        "    div.rn.f32 %f_G, %f_sp, %f_sv;",
        "    ld.param.f32 %f_N, [p_target_ratio];",
        "    ld.param.f32 %f_w, [p_weight];",
        "    sub.f32 %f_Nm1, %f_N, 0f3F800000;",
        "    sub.f32 %f_omF, 0f3F800000, %f_F;",
        "    sub.f32 %f_omG, 0f3F800000, %f_G;",
        "    mul.f32 %f_t0, %f_Nm1, %f_F;",
        "    mul.f32 %f_t0, %f_t0, %f_G;",
        "    fma.rn.f32 %f_t1, %f_omF, %f_omG, %f_t0;",
        "    mul.f32 %f_t1, %f_t1, %f_N;",
        "    div.rn.f32 %f_loss, %f_t1, %f_Nm1;",
        "    mul.f32 %f_loss, %f_loss, %f_w;",
        "STORE_RL:",
        "    ld.param.u64 %rd_out, [p_loss_out];",
        "    st.global.f32 [%rd_out], %f_loss;",
        "    ld.param.u64 %rd_st, [p_stats_out];",
        "    setp.ne.u64 %p_has_st, %rd_st, 0;",
        "    @!%p_has_st bra DONE;",
        "    st.global.f32 [%rd_st+0], %f_F;",
        "    st.global.f32 [%rd_st+4], %f_sv;",
        "DONE:",
        "    ret;",
        "}",
        "",
    ]
    return kname, "\n".join(lines)


def ratio_loss_bwd_ptx(target: str) -> tuple[str, str]:
    """Emit pure-PTX 8.8/9.5 backward kernel for H-Net ratio loss (reads ``(F, valid_sum)`` on device)."""
    tgt = str(target).strip()
    ver = _ptx_version(tgt)
    kname = "hnet_ratio_loss_bwd"
    lines = [
        f".version {ver}",
        f".target {tgt}",
        ".address_size 64",
        "",
        f".visible .entry {kname}(",
        "    .param .u64 p_dloss,",
        "    .param .u64 p_valid,",
        "    .param .u64 p_stats,",
        "    .param .u64 p_dp,",
        "    .param .u32 p_N,",
        "    .param .f32 p_target_ratio,",
        "    .param .f32 p_weight",
        ")",
        ".maxntid 256, 1, 1",
        "{",
        "    .reg .pred %p_oob, %p_vpos;",
        "    .reg .u32 %r_bx, %r_tid, %r_i, %r_N;",
        "    .reg .u64 %rd_i, %rd_off, %rd_base, %rd_ptr;",
        "    .reg .f32 %f_dl, %f_F, %f_sv, %f_N, %f_Nm1, %f_w, %f_coeff, %f_v, %f_dp;",
        "",
        "    mov.u32 %r_bx, %ctaid.x;",
        "    mov.u32 %r_tid, %tid.x;",
        "    mad.lo.u32 %r_i, %r_bx, 256, %r_tid;",
        "    ld.param.u32 %r_N, [p_N];",
        "    setp.ge.u32 %p_oob, %r_i, %r_N;",
        "    @%p_oob bra DONE;",
        "",
        "    ld.param.u64 %rd_base, [p_stats];",
        "    ld.global.f32 %f_F, [%rd_base+0];",
        "    ld.global.f32 %f_sv, [%rd_base+4];",
        "    mov.f32 %f_coeff, 0f00000000;",
        "    setp.gt.f32 %p_vpos, %f_sv, 0f00000000;",
        "    @!%p_vpos bra WRITE_DP;",
        "    ld.param.u64 %rd_base, [p_dloss];",
        "    ld.global.f32 %f_dl, [%rd_base];",
        "    ld.param.f32 %f_N, [p_target_ratio];",
        "    ld.param.f32 %f_w, [p_weight];",
        "    sub.f32 %f_Nm1, %f_N, 0f3F800000;",
        "    fma.rn.f32 %f_coeff, %f_N, %f_F, 0fBF800000;",
        "    mul.f32 %f_coeff, %f_coeff, %f_N;",
        "    div.rn.f32 %f_coeff, %f_coeff, %f_Nm1;",
        "    mul.f32 %f_coeff, %f_coeff, %f_w;",
        "    mul.f32 %f_coeff, %f_coeff, %f_dl;",
        "    div.rn.f32 %f_coeff, %f_coeff, %f_sv;",
        "",
        "WRITE_DP:",
        "    cvt.u64.u32 %rd_i, %r_i;",
        "    shl.b64 %rd_off, %rd_i, 2;",
        "    ld.param.u64 %rd_base, [p_valid];",
        "    add.u64 %rd_ptr, %rd_base, %rd_off;",
        "    ld.global.f32 %f_v, [%rd_ptr];",
        "    mul.f32 %f_dp, %f_coeff, %f_v;",
        "    ld.param.u64 %rd_base, [p_dp];",
        "    add.u64 %rd_ptr, %rd_base, %rd_off;",
        "    st.global.f32 [%rd_ptr], %f_dp;",
        "DONE:",
        "    ret;",
        "}",
        "",
    ]
    return kname, "\n".join(lines)


def ratio_loss_fwd_gpu(
    p_eff: Any,
    b_f32: Any,
    valid: Any,
    loss_out: Any,
    stats_out: Any,
    *,
    target_ratio: float,
    weight: float,
    stream: Any = None,
    target: str | None = None,
) -> None:
    tgt = str(resolve_target(target))
    kname, ptx = ratio_loss_fwd_ptx(tgt)
    nk = _load_kernel(("ratio_loss_fwd",), kname, ptx, tgt)
    n = int(p_eff.numel())
    nk.launch(
        grid=(1, 1, 1),
        block=(256, 1, 1),
        args=[
            p_eff,
            b_f32,
            valid,
            loss_out,
            stats_out,
            ("u32", n),
            ("f32", float(target_ratio)),
            ("f32", float(weight)),
        ],
        stream=resolve_stream(ref=p_eff, stream=stream),
    )


def ratio_loss_bwd_gpu(
    dloss: Any,
    valid: Any,
    stats: Any,
    dp_out: Any,
    *,
    target_ratio: float,
    weight: float,
    stream: Any = None,
    target: str | None = None,
) -> None:
    tgt = str(resolve_target(target))
    kname, ptx = ratio_loss_bwd_ptx(tgt)
    nk = _load_kernel(("ratio_loss_bwd",), kname, ptx, tgt)
    n = int(dp_out.numel())
    nk.launch(
        grid=((n + 255) // 256, 1, 1),
        block=(256, 1, 1),
        args=[
            dloss,
            valid,
            stats,
            dp_out,
            ("u32", n),
            ("f32", float(target_ratio)),
            ("f32", float(weight)),
        ],
        stream=resolve_stream(ref=dp_out, stream=stream),
    )


# ---------------------------------------------------------------------------
# 3. Async Hierarchical Decode Pure-PTX Helpers (Single-CTA, Zero Host Sync)
# ---------------------------------------------------------------------------


def decode_router_step_ptx(target: str, *, qk_dtype: str = "bfloat16") -> tuple[str, str]:
    """Emit 1-CTA pure-PTX 8.8/9.5 router step writing ``(p_t: f32[1], b_flag: i32[1])`` and updating ``prev_k``."""
    tgt = str(target).strip()
    ver = _ptx_version(tgt)
    dt = _check_dt(qk_dtype, "qk_dtype")
    sh = _elem_shift(dt)
    need_h16 = dt == "bfloat16"
    kname = f"hnet_decode_router_step_{dt}"
    lines = [
        f".version {ver}",
        f".target {tgt}",
        ".address_size 64",
        "",
        f".visible .entry {kname}(",
        "    .param .u64 p_q,",
        "    .param .u64 p_k,",
        "    .param .u64 p_prev_k,",
        "    .param .u64 p_step,",
        "    .param .u64 p_p_out,",
        "    .param .u64 p_b_out,",
        "    .param .u32 p_D,",
        "    .param .f32 p_eps",
        ")",
        ".maxntid 256, 1, 1",
        "{",
        "    .shared .align 4 .f32 sm_q2[8];",
        "    .shared .align 4 .f32 sm_k2[8];",
        "    .shared .align 4 .f32 sm_dot[8];",
        "    .reg .pred %p_done, %p_l0, %p_t0, %p_first, %p_ge;",
        "    .reg .u32 %r_tid, %r_d, %r_D, %lane, %warp;",
        "    .reg .s32 %r_step, %r_b;",
        "    .reg .u64 %rd_q, %rd_k, %rd_pk, %rd_st, %rd_pout, %rd_bout;",
        "    .reg .u64 %rd_d64, %rd_off, %rd_ptr, %tmp_rd0, %p_off;",
        "    .reg .f32 %f_eps, %f_q2, %f_k2, %f_dot, %f_q, %f_k, %f_pk, %f_invq, %f_invk, %f_kn, %f_p, %sh;",
        *(["    .reg .b16 %h0;"] if need_h16 else []),
        "",
        "    mov.u32 %r_tid, %tid.x;",
        "    and.b32 %lane, %r_tid, 31;",
        "    shr.u32 %warp, %r_tid, 5;",
        "    ld.param.u32 %r_D, [p_D];",
        "    ld.param.f32 %f_eps, [p_eps];",
        "    ld.param.u64 %rd_q, [p_q];",
        "    ld.param.u64 %rd_k, [p_k];",
        "    ld.param.u64 %rd_pk, [p_prev_k];",
        "",
        "    mov.f32 %f_q2, 0f00000000;",
        "    mov.f32 %f_k2, 0f00000000;",
        "    mov.f32 %f_dot, 0f00000000;",
        "    mov.u32 %r_d, %r_tid;",
        "LOOP_1:",
        "    setp.ge.u32 %p_done, %r_d, %r_D;",
        "    @%p_done bra END_1;",
        "    cvt.u64.u32 %rd_d64, %r_d;",
        f"    shl.b64 %rd_off, %rd_d64, {sh};",
        "    add.u64 %rd_ptr, %rd_q, %rd_off;",
        *emit_ld_elem(dt, "%f_q", "%rd_ptr", "%h0"),
        "    add.u64 %rd_ptr, %rd_k, %rd_off;",
        *emit_ld_elem(dt, "%f_k", "%rd_ptr", "%h0"),
        "    shl.b64 %rd_off, %rd_d64, 2;",
        "    add.u64 %rd_ptr, %rd_pk, %rd_off;",
        "    ld.global.f32 %f_pk, [%rd_ptr];",
        "    fma.rn.f32 %f_q2, %f_q, %f_q, %f_q2;",
        "    fma.rn.f32 %f_k2, %f_k, %f_k, %f_k2;",
        "    fma.rn.f32 %f_dot, %f_q, %f_pk, %f_dot;",
        "    add.u32 %r_d, %r_d, 256;",
        "    bra LOOP_1;",
        "END_1:",
        *emit_cta_reduce_sum_256("%f_q2", "sm_q2", label="AFTER_DR_Q2"),
        *emit_cta_reduce_sum_256("%f_k2", "sm_k2", label="AFTER_DR_K2"),
        *emit_cta_reduce_sum_256("%f_dot", "sm_dot", label="AFTER_DR_DOT"),
        "    add.f32 %f_q2, %f_q2, %f_eps;",
        "    sqrt.rn.f32 %f_q2, %f_q2;",
        "    div.rn.f32 %f_invq, 0f3F800000, %f_q2;",
        "    add.f32 %f_k2, %f_k2, %f_eps;",
        "    sqrt.rn.f32 %f_k2, %f_k2;",
        "    div.rn.f32 %f_invk, 0f3F800000, %f_k2;",
        "",
        "    // Update prev_k_norm = k_t / ||k_t||_2 in FP32",
        "    mov.u32 %r_d, %r_tid;",
        "LOOP_2:",
        "    setp.ge.u32 %p_done, %r_d, %r_D;",
        "    @%p_done bra END_2;",
        "    cvt.u64.u32 %rd_d64, %r_d;",
        f"    shl.b64 %rd_off, %rd_d64, {sh};",
        "    add.u64 %rd_ptr, %rd_k, %rd_off;",
        *emit_ld_elem(dt, "%f_k", "%rd_ptr", "%h0"),
        "    mul.f32 %f_kn, %f_k, %f_invk;",
        "    shl.b64 %rd_off, %rd_d64, 2;",
        "    add.u64 %rd_ptr, %rd_pk, %rd_off;",
        "    st.global.f32 [%rd_ptr], %f_kn;",
        "    add.u32 %r_d, %r_d, 256;",
        "    bra LOOP_2;",
        "END_2:",
        "    setp.eq.u32 %p_t0, %r_tid, 0;",
        "    @!%p_t0 bra DONE;",
        "    ld.param.u64 %rd_st, [p_step];",
        "    ld.global.s32 %r_step, [%rd_st];",
        "    setp.eq.s32 %p_first, %r_step, 0;",
        "    mul.f32 %f_dot, %f_dot, %f_invq;",
        "    sub.f32 %f_p, 0f3F800000, %f_dot;",
        "    mul.f32 %f_p, %f_p, 0f3F000000;",
        "    selp.f32 %f_p, 0f3F800000, %f_p, %p_first;",
        "    setp.ge.f32 %p_ge, %f_p, 0f3F000000;",
        "    selp.s32 %r_b, 1, 0, %p_ge;",
        "    add.s32 %r_step, %r_step, 1;",
        "    st.global.s32 [%rd_st], %r_step;",
        "    ld.param.u64 %rd_pout, [p_p_out];",
        "    st.global.f32 [%rd_pout], %f_p;",
        "    ld.param.u64 %rd_bout, [p_b_out];",
        "    st.global.s32 [%rd_bout], %r_b;",
        "DONE:",
        "    ret;",
        "}",
        "",
    ]
    return kname, "\n".join(lines)


def decode_router_step_gpu(
    q_t: Any,
    k_t: Any,
    prev_k_norm: Any,
    step_idx: Any,
    p_out: Any,
    b_flag_out: Any,
    *,
    eps: float = 1e-6,
    stream: Any = None,
    target: str | None = None,
) -> None:
    tgt = str(resolve_target(target))
    dt = _check_dt(q_t, "q_t")
    kname, ptx = decode_router_step_ptx(tgt, qk_dtype=dt)
    nk = _load_kernel(("dec_router", dt), kname, ptx, tgt)
    d_dim = int(q_t.shape[-1])
    nk.launch(
        grid=(1, 1, 1),
        block=(256, 1, 1),
        args=[q_t, k_t, prev_k_norm, step_idx, p_out, b_flag_out, ("u32", d_dim), ("f32", float(eps))],
        stream=resolve_stream(ref=q_t, stream=stream),
    )


def decode_rms_norm_ptx(target: str, *, dtype: str = "bfloat16") -> tuple[str, str]:
    """Emit 1-CTA per row pure-PTX 8.8/9.5 RMSNorm kernel for single-token decode."""
    tgt = str(target).strip()
    ver = _ptx_version(tgt)
    dt = _check_dt(dtype, "dtype")
    sh = _elem_shift(dt)
    need_h16 = dt == "bfloat16"
    kname = f"hnet_decode_rms_norm_{dt}"
    lines = [
        f".version {ver}",
        f".target {tgt}",
        ".address_size 64",
        "",
        f".visible .entry {kname}(",
        "    .param .u64 p_x,",
        "    .param .u64 p_w,",
        "    .param .u64 p_y,",
        "    .param .u32 p_D,",
        "    .param .f32 p_eps",
        ")",
        ".maxntid 256, 1, 1",
        "{",
        "    .shared .align 4 .f32 sm_s2[8];",
        "    .reg .pred %p_done, %p_l0;",
        "    .reg .u32 %r_row, %r_tid, %r_d, %r_D, %lane, %warp;",
        "    .reg .u64 %rd_base, %rd_x, %rd_w, %rd_y, %rd_d64, %rd_off, %rd_ptr, %tmp_rd0, %p_off;",
        "    .reg .f32 %f_eps, %f_acc, %f_x, %f_w, %f_Df, %f_rstd, %f_y, %sh;",
        *(["    .reg .b16 %h0;"] if need_h16 else []),
        "",
        "    mov.u32 %r_row, %ctaid.x;",
        "    mov.u32 %r_tid, %tid.x;",
        "    and.b32 %lane, %r_tid, 31;",
        "    shr.u32 %warp, %r_tid, 5;",
        "    ld.param.u32 %r_D, [p_D];",
        "    ld.param.f32 %f_eps, [p_eps];",
        "    mul.wide.u32 %rd_base, %r_row, %r_D;",
        f"    shl.b64 %rd_off, %rd_base, {sh};",
        "    ld.param.u64 %rd_x, [p_x];",
        "    add.u64 %rd_x, %rd_x, %rd_off;",
        "    ld.param.u64 %rd_y, [p_y];",
        "    add.u64 %rd_y, %rd_y, %rd_off;",
        "    ld.param.u64 %rd_w, [p_w];",
        "",
        "    mov.f32 %f_acc, 0f00000000;",
        "    mov.u32 %r_d, %r_tid;",
        "LOOP_1:",
        "    setp.ge.u32 %p_done, %r_d, %r_D;",
        "    @%p_done bra END_1;",
        "    cvt.u64.u32 %rd_d64, %r_d;",
        f"    shl.b64 %rd_off, %rd_d64, {sh};",
        "    add.u64 %rd_ptr, %rd_x, %rd_off;",
        *emit_ld_elem(dt, "%f_x", "%rd_ptr", "%h0"),
        "    fma.rn.f32 %f_acc, %f_x, %f_x, %f_acc;",
        "    add.u32 %r_d, %r_d, 256;",
        "    bra LOOP_1;",
        "END_1:",
        *emit_cta_reduce_sum_256("%f_acc", "sm_s2", label="AFTER_DRMS"),
        "    cvt.rn.f32.u32 %f_Df, %r_D;",
        "    div.rn.f32 %f_acc, %f_acc, %f_Df;",
        "    add.f32 %f_acc, %f_acc, %f_eps;",
        "    sqrt.rn.f32 %f_acc, %f_acc;",
        "    div.rn.f32 %f_rstd, 0f3F800000, %f_acc;",
        "",
        "    mov.u32 %r_d, %r_tid;",
        "LOOP_2:",
        "    setp.ge.u32 %p_done, %r_d, %r_D;",
        "    @%p_done bra DONE;",
        "    cvt.u64.u32 %rd_d64, %r_d;",
        f"    shl.b64 %rd_off, %rd_d64, {sh};",
        "    add.u64 %rd_ptr, %rd_x, %rd_off;",
        *emit_ld_elem(dt, "%f_x", "%rd_ptr", "%h0"),
        "    add.u64 %rd_ptr, %rd_w, %rd_off;",
        *emit_ld_elem(dt, "%f_w", "%rd_ptr", "%h0"),
        "    mul.f32 %f_y, %f_x, %f_rstd;",
        "    mul.f32 %f_y, %f_y, %f_w;",
        "    add.u64 %rd_ptr, %rd_y, %rd_off;",
        *emit_st_elem(dt, "%f_y", "%rd_ptr", "%h0"),
        "    add.u32 %r_d, %r_d, 256;",
        "    bra LOOP_2;",
        "DONE:",
        "    ret;",
        "}",
        "",
    ]
    return kname, "\n".join(lines)


def decode_rms_norm_gpu(
    x: Any, w: Any, y: Any, *, eps: float = 1e-5, stream: Any = None, target: str | None = None
) -> None:
    tgt = str(resolve_target(target))
    dt = _check_dt(x, "x")
    kname, ptx = decode_rms_norm_ptx(tgt, dtype=dt)
    nk = _load_kernel(("dec_rms", dt), kname, ptx, tgt)
    d_dim = int(x.shape[-1])
    rows = int(x.numel()) // d_dim
    nk.launch(
        grid=(rows, 1, 1),
        block=(256, 1, 1),
        args=[x, w, y, ("u32", d_dim), ("f32", float(eps))],
        stream=resolve_stream(ref=x, stream=stream),
    )


def decode_res_add_ptx(target: str, *, a_dtype: str = "bfloat16", b_dtype: str = "bfloat16", out_dtype: str = "bfloat16") -> tuple[str, str]:
    """Emit pure-PTX 8.8/9.5 elementwise ``out = a + b`` for single-token decode."""
    tgt = str(target).strip()
    ver = _ptx_version(tgt)
    adt, bdt, odt = _check_dt(a_dtype, "a"), _check_dt(b_dtype, "b"), _check_dt(out_dtype, "out")
    ash, bsh, osh = _elem_shift(adt), _elem_shift(bdt), _elem_shift(odt)
    need_h16 = "bfloat16" in (adt, bdt, odt)
    kname = f"hnet_decode_add_{adt}_{bdt}_{odt}"
    lines = [
        f".version {ver}",
        f".target {tgt}",
        ".address_size 64",
        "",
        f".visible .entry {kname}(",
        "    .param .u64 p_a,",
        "    .param .u64 p_b,",
        "    .param .u64 p_out,",
        "    .param .u32 p_N",
        ")",
        ".maxntid 256, 1, 1",
        "{",
        "    .reg .pred %p_oob;",
        "    .reg .u32 %r_bx, %r_tid, %r_i, %r_N;",
        "    .reg .u64 %rd_i, %rd_off, %rd_base, %rd_ptr;",
        "    .reg .f32 %f_a, %f_b, %f_o;",
        *(["    .reg .b16 %h0;"] if need_h16 else []),
        "",
        "    mov.u32 %r_bx, %ctaid.x;",
        "    mov.u32 %r_tid, %tid.x;",
        "    mad.lo.u32 %r_i, %r_bx, 256, %r_tid;",
        "    ld.param.u32 %r_N, [p_N];",
        "    setp.ge.u32 %p_oob, %r_i, %r_N;",
        "    @%p_oob bra DONE;",
        "    cvt.u64.u32 %rd_i, %r_i;",
        f"    shl.b64 %rd_off, %rd_i, {ash};",
        "    ld.param.u64 %rd_base, [p_a];",
        "    add.u64 %rd_ptr, %rd_base, %rd_off;",
        *emit_ld_elem(adt, "%f_a", "%rd_ptr", "%h0"),
        f"    shl.b64 %rd_off, %rd_i, {bsh};",
        "    ld.param.u64 %rd_base, [p_b];",
        "    add.u64 %rd_ptr, %rd_base, %rd_off;",
        *emit_ld_elem(bdt, "%f_b", "%rd_ptr", "%h0"),
        "    add.f32 %f_o, %f_a, %f_b;",
        f"    shl.b64 %rd_off, %rd_i, {osh};",
        "    ld.param.u64 %rd_base, [p_out];",
        "    add.u64 %rd_ptr, %rd_base, %rd_off;",
        *emit_st_elem(odt, "%f_o", "%rd_ptr", "%h0"),
        "DONE:",
        "    ret;",
        "}",
        "",
    ]
    return kname, "\n".join(lines)


def decode_res_add_gpu(a: Any, b: Any, out: Any, *, stream: Any = None, target: str | None = None) -> None:
    tgt = str(resolve_target(target))
    adt, bdt, odt = _check_dt(a, "a"), _check_dt(b, "b"), _check_dt(out, "out")
    kname, ptx = decode_res_add_ptx(tgt, a_dtype=adt, b_dtype=bdt, out_dtype=odt)
    nk = _load_kernel(("dec_add", adt, bdt, odt), kname, ptx, tgt)
    n = int(out.numel())
    nk.launch(
        grid=((n + 255) // 256, 1, 1),
        block=(256, 1, 1),
        args=[a, b, out, ("u32", n)],
        stream=resolve_stream(ref=out, stream=stream),
    )


def decode_linear_ptx(
    target: str,
    *,
    x_dtype: str = "bfloat16",
    w_dtype: str = "bfloat16",
    out_dtype: str = "bfloat16",
) -> tuple[str, str]:
    """Emit pure-PTX 8.8/9.5 deterministic 1-CTA-per-output GEMV ``y[b, n] = sum_k x[b, k] * W[n, k]``."""
    tgt = str(target).strip()
    ver = _ptx_version(tgt)
    xdt = _check_dt(x_dtype, "x_dtype")
    wdt = _check_dt(w_dtype, "w_dtype")
    odt = _check_dt(out_dtype, "out_dtype")
    xsh, wsh, osh = _elem_shift(xdt), _elem_shift(wdt), _elem_shift(odt)
    need_h16 = "bfloat16" in (xdt, wdt, odt)
    kname = f"hnet_decode_linear_{xdt}_{wdt}_{odt}"
    lines = [
        f".version {ver}",
        f".target {tgt}",
        ".address_size 64",
        "",
        f".visible .entry {kname}(",
        "    .param .u64 p_x,",
        "    .param .u64 p_w,",
        "    .param .u64 p_y,",
        "    .param .u32 p_K,",
        "    .param .u32 p_N",
        ")",
        ".maxntid 256, 1, 1",
        "{",
        "    .shared .align 4 .f32 sm_dot[8];",
        "    .reg .pred %p_done, %p_l0, %p_t0;",
        "    .reg .u32 %r_b, %r_n, %r_tid, %r_k, %r_K, %r_N, %lane, %warp;",
        "    .reg .u64 %rd_x_row, %rd_w_row, %rd_y, %rd_k64, %rd_off, %rd_ptr, %tmp_rd0, %p_off;",
        "    .reg .f32 %f_acc, %f_x, %f_w, %sh;",
        *(["    .reg .b16 %h0;"] if need_h16 else []),
        "",
        "    mov.u32 %r_n, %ctaid.x;",
        "    mov.u32 %r_b, %ctaid.y;",
        "    mov.u32 %r_tid, %tid.x;",
        "    and.b32 %lane, %r_tid, 31;",
        "    shr.u32 %warp, %r_tid, 5;",
        "    ld.param.u32 %r_K, [p_K];",
        "    ld.param.u32 %r_N, [p_N];",
        "",
        "    mul.wide.u32 %rd_off, %r_b, %r_K;",
        f"    shl.b64 %rd_off, %rd_off, {xsh};",
        "    ld.param.u64 %rd_x_row, [p_x];",
        "    add.u64 %rd_x_row, %rd_x_row, %rd_off;",
        "",
        "    mul.wide.u32 %rd_off, %r_n, %r_K;",
        f"    shl.b64 %rd_off, %rd_off, {wsh};",
        "    ld.param.u64 %rd_w_row, [p_w];",
        "    add.u64 %rd_w_row, %rd_w_row, %rd_off;",
        "",
        "    mov.f32 %f_acc, 0f00000000;",
        "    mov.u32 %r_k, %r_tid;",
        "LOOP_K:",
        "    setp.ge.u32 %p_done, %r_k, %r_K;",
        "    @%p_done bra END_K;",
        "    cvt.u64.u32 %rd_k64, %r_k;",
        f"    shl.b64 %rd_off, %rd_k64, {xsh};",
        "    add.u64 %rd_ptr, %rd_x_row, %rd_off;",
        *emit_ld_elem(xdt, "%f_x", "%rd_ptr", "%h0"),
        f"    shl.b64 %rd_off, %rd_k64, {wsh};",
        "    add.u64 %rd_ptr, %rd_w_row, %rd_off;",
        *emit_ld_elem(wdt, "%f_w", "%rd_ptr", "%h0"),
        "    fma.rn.f32 %f_acc, %f_x, %f_w, %f_acc;",
        "    add.u32 %r_k, %r_k, 256;",
        "    bra LOOP_K;",
        "END_K:",
        *emit_cta_reduce_sum_256("%f_acc", "sm_dot", label="AFTER_DLIN"),
        "    setp.eq.u32 %p_t0, %r_tid, 0;",
        "    @!%p_t0 bra DONE;",
        "    mul.wide.u32 %rd_off, %r_b, %r_N;",
        "    cvt.u64.u32 %rd_k64, %r_n;",
        "    add.u64 %rd_off, %rd_off, %rd_k64;",
        f"    shl.b64 %rd_off, %rd_off, {osh};",
        "    ld.param.u64 %rd_y, [p_y];",
        "    add.u64 %rd_ptr, %rd_y, %rd_off;",
        *emit_st_elem(odt, "%f_acc", "%rd_ptr", "%h0"),
        "DONE:",
        "    ret;",
        "}",
        "",
    ]
    return kname, "\n".join(lines)


def decode_linear_gpu(
    x: Any,
    weight: Any,
    out: Any,
    *,
    stream: Any = None,
    target: str | None = None,
) -> None:
    tgt = str(resolve_target(target))
    xdt = _check_dt(x, "x")
    wdt = _check_dt(weight, "weight")
    odt = _check_dt(out, "out")
    kname, ptx = decode_linear_ptx(tgt, x_dtype=xdt, w_dtype=wdt, out_dtype=odt)
    nk = _load_kernel(("dec_lin", xdt, wdt, odt), kname, ptx, tgt)
    b = int(x.shape[0])
    k_dim = int(x.shape[1])
    n_dim = int(weight.shape[0])
    nk.launch(
        grid=(n_dim, b, 1),
        block=(256, 1, 1),
        args=[x, weight, out, ("u32", k_dim), ("u32", n_dim)],
        stream=resolve_stream(ref=x, stream=stream),
    )


def decode_pad_slice_ptx(target: str, *, dtype: str = "bfloat16") -> tuple[str, str]:
    """Emit pure-PTX 8.8/9.5 channel pad/slice kernel ``[B, d_in] -> [B, d_out]`` for async decode."""
    tgt = str(target).strip()
    ver = _ptx_version(tgt)
    dt = _check_dt(dtype, "dtype")
    sh = _elem_shift(dt)
    need_h16 = dt == "bfloat16"
    kname = f"hnet_decode_pad_slice_{dt}"
    lines = [
        f".version {ver}",
        f".target {tgt}",
        ".address_size 64",
        "",
        f".visible .entry {kname}(",
        "    .param .u64 p_in,",
        "    .param .u64 p_out,",
        "    .param .u32 p_din,",
        "    .param .u32 p_dout",
        ")",
        ".maxntid 256, 1, 1",
        "{",
        "    .reg .pred %p_oob, %p_zero;",
        "    .reg .u32 %r_row, %r_bx, %r_tid, %r_col, %r_din, %r_dout;",
        "    .reg .u64 %rd_col, %rd_off, %rd_in, %rd_out, %rd_ptr;",
        "    .reg .f32 %f_v;",
        *(["    .reg .b16 %h0;"] if need_h16 else []),
        "",
        "    mov.u32 %r_row, %ctaid.x;",
        "    mov.u32 %r_bx, %ctaid.y;",
        "    mov.u32 %r_tid, %tid.x;",
        "    mad.lo.u32 %r_col, %r_bx, 256, %r_tid;",
        "    ld.param.u32 %r_dout, [p_dout];",
        "    setp.ge.u32 %p_oob, %r_col, %r_dout;",
        "    @%p_oob bra DONE;",
        "",
        "    ld.param.u32 %r_din, [p_din];",
        "    mov.f32 %f_v, 0f00000000;",
        "    setp.ge.u32 %p_zero, %r_col, %r_din;",
        "    @%p_zero bra STORE_V;",
        "    cvt.u64.u32 %rd_col, %r_col;",
        "    mul.wide.u32 %rd_off, %r_row, %r_din;",
        "    add.u64 %rd_off, %rd_off, %rd_col;",
        f"    shl.b64 %rd_off, %rd_off, {sh};",
        "    ld.param.u64 %rd_in, [p_in];",
        "    add.u64 %rd_ptr, %rd_in, %rd_off;",
        *emit_ld_elem(dt, "%f_v", "%rd_ptr", "%h0"),
        "STORE_V:",
        "    cvt.u64.u32 %rd_col, %r_col;",
        "    mul.wide.u32 %rd_off, %r_row, %r_dout;",
        "    add.u64 %rd_off, %rd_off, %rd_col;",
        f"    shl.b64 %rd_off, %rd_off, {sh};",
        "    ld.param.u64 %rd_out, [p_out];",
        "    add.u64 %rd_ptr, %rd_out, %rd_off;",
        *emit_st_elem(dt, "%f_v", "%rd_ptr", "%h0"),
        "DONE:",
        "    ret;",
        "}",
        "",
    ]
    return kname, "\n".join(lines)


def decode_pad_slice_gpu(x: Any, out: Any, *, stream: Any = None, target: str | None = None) -> None:
    tgt = str(resolve_target(target))
    dt = _check_dt(x, "x")
    kname, ptx = decode_pad_slice_ptx(tgt, dtype=dt)
    nk = _load_kernel(("dec_pad_slice", dt), kname, ptx, tgt)
    rows = int(x.shape[0])
    d_in = int(x.shape[1])
    d_out = int(out.shape[1])
    nk.launch(
        grid=(rows, (d_out + 255) // 256, 1),
        block=(256, 1, 1),
        args=[x, out, ("u32", d_in), ("u32", d_out)],
        stream=resolve_stream(ref=x, stream=stream),
    )


def cast_tensor_ptx(target: str, *, src_dtype: str = "float32", dst_dtype: str = "bfloat16") -> tuple[str, str]:
    """Emit pure-PTX 8.8/9.5 zero-spill elementwise ``float32 <-> bfloat16`` cast kernel."""
    tgt = str(target).strip()
    ver = _ptx_version(tgt)
    sdt, ddt = _check_dt(src_dtype, "src_dtype"), _check_dt(dst_dtype, "dst_dtype")
    ssh, dsh = _elem_shift(sdt), _elem_shift(ddt)
    need_h16 = "bfloat16" in (sdt, ddt)
    kname = f"hnet_cast_{sdt}_{ddt}"
    lines = [
        f".version {ver}",
        f".target {tgt}",
        ".address_size 64",
        "",
        f".visible .entry {kname}(",
        "    .param .u64 p_src,",
        "    .param .u64 p_dst,",
        "    .param .u32 p_N",
        ")",
        ".maxntid 256, 1, 1",
        "{",
        "    .reg .pred %p_oob;",
        "    .reg .u32 %r_bx, %r_tid, %r_i, %r_N;",
        "    .reg .u64 %rd_i, %rd_off, %rd_base, %rd_ptr;",
        "    .reg .f32 %f_v;",
        *(["    .reg .b16 %h0;"] if need_h16 else []),
        "",
        "    mov.u32 %r_bx, %ctaid.x;",
        "    mov.u32 %r_tid, %tid.x;",
        "    mad.lo.u32 %r_i, %r_bx, 256, %r_tid;",
        "    ld.param.u32 %r_N, [p_N];",
        "    setp.ge.u32 %p_oob, %r_i, %r_N;",
        "    @%p_oob bra DONE;",
        "    cvt.u64.u32 %rd_i, %r_i;",
        f"    shl.b64 %rd_off, %rd_i, {ssh};",
        "    ld.param.u64 %rd_base, [p_src];",
        "    add.u64 %rd_ptr, %rd_base, %rd_off;",
        *emit_ld_elem(sdt, "%f_v", "%rd_ptr", "%h0"),
        f"    shl.b64 %rd_off, %rd_i, {dsh};",
        "    ld.param.u64 %rd_base, [p_dst];",
        "    add.u64 %rd_ptr, %rd_base, %rd_off;",
        *emit_st_elem(ddt, "%f_v", "%rd_ptr", "%h0"),
        "DONE:",
        "    ret;",
        "}",
        "",
    ]
    return kname, "\n".join(lines)


def cast_tensor_gpu(src: Any, dst: Any, *, stream: Any = None, target: str | None = None) -> None:
    tgt = str(resolve_target(target))
    sdt, ddt = _check_dt(src, "src"), _check_dt(dst, "dst")
    kname, ptx = cast_tensor_ptx(tgt, src_dtype=sdt, dst_dtype=ddt)
    nk = _load_kernel(("cast", sdt, ddt), kname, ptx, tgt)
    n = int(src.numel())
    nk.launch(
        grid=((n + 255) // 256, 1, 1),
        block=(256, 1, 1),
        args=[src, dst, ("u32", n)],
        stream=resolve_stream(ref=src, stream=stream),
    )


# ---------------------------------------------------------------------------
# 4. Cartesia H-Net v4 Pure-PTX PDL Primitives (pad_channels_learned & fp32_linear_bf16_io)
# ---------------------------------------------------------------------------


def _custom_vjp_bf16_kw() -> dict[str, Any]:
    if "supports_bf16_act_grads" in inspect.signature(ag.custom_vjp).parameters:
        return {"supports_bf16_act_grads": True}
    return {}


def _emit_pred_ld_f32(dt: str, dst_f: str, ptr_reg: str, pred_reg: str, h_reg: str) -> list[str]:
    """Emit branchless predicated global load to FP32 register (loads 0.0 when pred is False)."""
    if dt == "bfloat16":
        return [
            f"    mov.b16 {h_reg}, 0;",
            f"    @{pred_reg} ld.global.u16 {h_reg}, [{ptr_reg}];",
            f"    cvt.f32.bf16 {dst_f}, {h_reg};",
        ]
    return [
        f"    mov.f32 {dst_f}, 0f00000000;",
        f"    @{pred_reg} ld.global.f32 {dst_f}, [{ptr_reg}];",
    ]


def _emit_pred_st_f32(dt: str, src_f: str, ptr_reg: str, offset_bytes: int, pred_reg: str, h_reg: str) -> list[str]:
    """Emit predicated global store from FP32 register at [ptr_reg + offset_bytes]."""
    addr = f"[{ptr_reg}+{offset_bytes}]" if offset_bytes else f"[{ptr_reg}]"
    if dt == "bfloat16":
        return [
            f"    cvt.rn.bf16.f32 {h_reg}, {src_f};",
            f"    @{pred_reg} st.global.u16 {addr}, {h_reg};",
        ]
    return [f"    @{pred_reg} st.global.f32 {addr}, {src_f};"]


def pad_channels_learned_fwd_ptx(
    target: str,
    *,
    x_dtype: str = "bfloat16",
    pad_dtype: str = "bfloat16",
    out_dtype: str | None = None,
) -> tuple[str, str]:
    """Emit PDL zero-spill ``out[r, :d_in] = x[r, :]``, ``out[r, d_in:] = pad_vec[:]`` kernel."""
    tgt = str(target).strip()
    ver = _ptx_version(tgt)
    xdt = _check_dt(x_dtype, "x_dtype")
    pdt = _check_dt(pad_dtype, "pad_dtype")
    odt = _check_dt(x_dtype if out_dtype is None else out_dtype, "out_dtype")
    xsh, psh, osh = _elem_shift(xdt), _elem_shift(pdt), _elem_shift(odt)
    need_h16 = "bfloat16" in (xdt, pdt, odt)
    kname = f"hnet_pad_learned_fwd_{xdt}_{pdt}_{odt}"
    lines = [
        f".version {ver}",
        f".target {tgt}",
        ".address_size 64",
        "",
        f".visible .entry {kname}(",
        "    .param .u64 p_x,",
        "    .param .u64 p_pad,",
        "    .param .u64 p_out,",
        "    .param .u32 p_R,",
        "    .param .u32 p_din,",
        "    .param .u32 p_dout",
        ")",
        ".maxntid 256, 1, 1",
        "{",
        "    .reg .pred %p_oob, %p_lp;",
        "    .reg .u32 %r_bx, %r_tid, %r_warp, %r_lane, %r_row, %r_R, %r_din, %r_dout, %r_dpad, %r_c;",
        "    .reg .u64 %rd_x, %rd_pad, %rd_out, %rd_xrow, %rd_orow, %rd_orow_p, %rd_c, %rd_off, %rd_ptr;",
        "    .reg .f32 %f_v;",
        *(["    .reg .b16 %h0;"] if need_h16 else []),
        "",
        "    ld.param.u32 %r_R, [p_R];",
        "    ld.param.u32 %r_din, [p_din];",
        "    ld.param.u32 %r_dout, [p_dout];",
        "    ld.param.u64 %rd_x, [p_x];",
        "    ld.param.u64 %rd_pad, [p_pad];",
        "    ld.param.u64 %rd_out, [p_out];",
        "    mov.u32 %r_bx, %ctaid.x;",
        "    mov.u32 %r_tid, %tid.x;",
        "    shr.u32 %r_warp, %r_tid, 5;",
        "    and.b32 %r_lane, %r_tid, 31;",
        "    mad.lo.u32 %r_row, %r_bx, 8, %r_warp;",
        "    griddepcontrol.wait;",
        "    setp.ge.u32 %p_oob, %r_row, %r_R;",
        "    @%p_oob bra DONE;",
        "",
        "    mul.wide.u32 %rd_off, %r_row, %r_din;",
        f"    shl.b64 %rd_off, %rd_off, {xsh};",
        "    add.u64 %rd_xrow, %rd_x, %rd_off;",
        "    mul.wide.u32 %rd_off, %r_row, %r_dout;",
        f"    shl.b64 %rd_off, %rd_off, {osh};",
        "    add.u64 %rd_orow, %rd_out, %rd_off;",
        "",
        "    // Part 0: copy x[row, 0:d_in] -> out[row, 0:d_in]",
        "    mov.u32 %r_c, %r_lane;",
        "LOOP_X:",
        "    setp.lt.u32 %p_lp, %r_c, %r_din;",
        "    @!%p_lp bra PART_PAD;",
        "    cvt.u64.u32 %rd_c, %r_c;",
        f"    shl.b64 %rd_off, %rd_c, {xsh};",
        "    add.u64 %rd_ptr, %rd_xrow, %rd_off;",
        *emit_ld_elem(xdt, "%f_v", "%rd_ptr", "%h0"),
        f"    shl.b64 %rd_off, %rd_c, {osh};",
        "    add.u64 %rd_ptr, %rd_orow, %rd_off;",
        *emit_st_elem(odt, "%f_v", "%rd_ptr", "%h0"),
        "    add.u32 %r_c, %r_c, 32;",
        "    bra LOOP_X;",
        "",
        "PART_PAD:",
        "    // Part 1: broadcast pad_vec[0:d_pad] -> out[row, d_in:d_out]",
        "    sub.u32 %r_dpad, %r_dout, %r_din;",
        "    cvt.u64.u32 %rd_off, %r_din;",
        f"    shl.b64 %rd_off, %rd_off, {osh};",
        "    add.u64 %rd_orow_p, %rd_orow, %rd_off;",
        "    mov.u32 %r_c, %r_lane;",
        "LOOP_PAD:",
        "    setp.lt.u32 %p_lp, %r_c, %r_dpad;",
        "    @!%p_lp bra DONE;",
        "    cvt.u64.u32 %rd_c, %r_c;",
        f"    shl.b64 %rd_off, %rd_c, {psh};",
        "    add.u64 %rd_ptr, %rd_pad, %rd_off;",
        *emit_ld_elem(pdt, "%f_v", "%rd_ptr", "%h0"),
        f"    shl.b64 %rd_off, %rd_c, {osh};",
        "    add.u64 %rd_ptr, %rd_orow_p, %rd_off;",
        *emit_st_elem(odt, "%f_v", "%rd_ptr", "%h0"),
        "    add.u32 %r_c, %r_c, 32;",
        "    bra LOOP_PAD;",
        "DONE:",
        "    griddepcontrol.launch_dependents;",
        "    ret;",
        "}",
        "",
    ]
    return kname, "\n".join(lines)


def pad_channels_learned_bwd_dx_ptx(
    target: str,
    *,
    dy_dtype: str = "bfloat16",
    dx_dtype: str = "bfloat16",
) -> tuple[str, str]:
    """Emit PDL zero-spill backward slice ``dx[r, :d_in] = dy[r, :d_in]`` kernel."""
    tgt = str(target).strip()
    ver = _ptx_version(tgt)
    dydt = _check_dt(dy_dtype, "dy_dtype")
    dxdt = _check_dt(dx_dtype, "dx_dtype")
    dysh, dxsh = _elem_shift(dydt), _elem_shift(dxdt)
    need_h16 = "bfloat16" in (dydt, dxdt)
    kname = f"hnet_pad_learned_bwd_dx_{dydt}_{dxdt}"
    lines = [
        f".version {ver}",
        f".target {tgt}",
        ".address_size 64",
        "",
        f".visible .entry {kname}(",
        "    .param .u64 p_dy,",
        "    .param .u64 p_dx,",
        "    .param .u32 p_R,",
        "    .param .u32 p_din,",
        "    .param .u32 p_dout",
        ")",
        ".maxntid 256, 1, 1",
        "{",
        "    .reg .pred %p_oob, %p_lp;",
        "    .reg .u32 %r_bx, %r_tid, %r_warp, %r_lane, %r_row, %r_R, %r_din, %r_dout, %r_c;",
        "    .reg .u64 %rd_dy, %rd_dx, %rd_dyrow, %rd_dxrow, %rd_c, %rd_off, %rd_ptr;",
        "    .reg .f32 %f_v;",
        *(["    .reg .b16 %h0;"] if need_h16 else []),
        "",
        "    ld.param.u32 %r_R, [p_R];",
        "    ld.param.u32 %r_din, [p_din];",
        "    ld.param.u32 %r_dout, [p_dout];",
        "    ld.param.u64 %rd_dy, [p_dy];",
        "    ld.param.u64 %rd_dx, [p_dx];",
        "    mov.u32 %r_bx, %ctaid.x;",
        "    mov.u32 %r_tid, %tid.x;",
        "    shr.u32 %r_warp, %r_tid, 5;",
        "    and.b32 %r_lane, %r_tid, 31;",
        "    mad.lo.u32 %r_row, %r_bx, 8, %r_warp;",
        "    griddepcontrol.wait;",
        "    setp.ge.u32 %p_oob, %r_row, %r_R;",
        "    @%p_oob bra DONE;",
        "",
        "    mul.wide.u32 %rd_off, %r_row, %r_dout;",
        f"    shl.b64 %rd_off, %rd_off, {dysh};",
        "    add.u64 %rd_dyrow, %rd_dy, %rd_off;",
        "    mul.wide.u32 %rd_off, %r_row, %r_din;",
        f"    shl.b64 %rd_off, %rd_off, {dxsh};",
        "    add.u64 %rd_dxrow, %rd_dx, %rd_off;",
        "",
        "    mov.u32 %r_c, %r_lane;",
        "LOOP_C:",
        "    setp.lt.u32 %p_lp, %r_c, %r_din;",
        "    @!%p_lp bra DONE;",
        "    cvt.u64.u32 %rd_c, %r_c;",
        f"    shl.b64 %rd_off, %rd_c, {dysh};",
        "    add.u64 %rd_ptr, %rd_dyrow, %rd_off;",
        *emit_ld_elem(dydt, "%f_v", "%rd_ptr", "%h0"),
        f"    shl.b64 %rd_off, %rd_c, {dxsh};",
        "    add.u64 %rd_ptr, %rd_dxrow, %rd_off;",
        *emit_st_elem(dxdt, "%f_v", "%rd_ptr", "%h0"),
        "    add.u32 %r_c, %r_c, 32;",
        "    bra LOOP_C;",
        "DONE:",
        "    griddepcontrol.launch_dependents;",
        "    ret;",
        "}",
        "",
    ]
    return kname, "\n".join(lines)


def pad_channels_learned_bwd_dpad_ptx(
    target: str,
    *,
    dy_dtype: str = "bfloat16",
    dpad_dtype: str = "float32",
) -> tuple[str, str]:
    """Emit deterministic coalesced 32-col-tile PDL zero-spill column sum ``dpad[c] = sum_r dy[r, d_in+c]``."""
    tgt = str(target).strip()
    ver = _ptx_version(tgt)
    dydt = _check_dt(dy_dtype, "dy_dtype")
    dpdt = _check_dt(dpad_dtype, "dpad_dtype")
    dysh, dpsh = _elem_shift(dydt), _elem_shift(dpdt)
    need_h16 = "bfloat16" in (dydt, dpdt)
    kname = f"hnet_pad_learned_bwd_dpad_{dydt}_{dpdt}"
    lines = [
        f".version {ver}",
        f".target {tgt}",
        ".address_size 64",
        "",
        f".visible .entry {kname}(",
        "    .param .u64 p_dy,",
        "    .param .u64 p_dpad,",
        "    .param .u32 p_R,",
        "    .param .u32 p_din,",
        "    .param .u32 p_dout,",
        "    .param .u32 p_dpad_len",
        ")",
        ".maxntid 256, 1, 1",
        "{",
        "    .shared .align 4 .f32 sm_col[256];",
        "    .reg .pred %p_col_ok, %p_lp, %p_w0;",
        "    .reg .u32 %r_bx, %r_tid, %r_warp, %r_lane, %r_c, %r_col, %r_r, %r_R, %r_din, %r_dout, %r_dpad;",
        "    .reg .u64 %rd_dy, %rd_dpad, %rd_col, %rd_off, %rd_ptr, %rd_sm, %rd_sm_base, %rd_row_stride;",
        "    .reg .f32 %f_acc, %f_v;",
        *(["    .reg .b16 %h0;"] if need_h16 else []),
        "",
        "    ld.param.u32 %r_R, [p_R];",
        "    ld.param.u32 %r_din, [p_din];",
        "    ld.param.u32 %r_dout, [p_dout];",
        "    ld.param.u32 %r_dpad, [p_dpad_len];",
        "    ld.param.u64 %rd_dy, [p_dy];",
        "    ld.param.u64 %rd_dpad, [p_dpad];",
        "    mov.u32 %r_bx, %ctaid.x;",
        "    mov.u32 %r_tid, %tid.x;",
        "    shr.u32 %r_warp, %r_tid, 5;",
        "    and.b32 %r_lane, %r_tid, 31;",
        "    mad.lo.u32 %r_c, %r_bx, 32, %r_lane;",
        "    setp.lt.u32 %p_col_ok, %r_c, %r_dpad;",
        "    mov.f32 %f_acc, 0f00000000;",
        "    griddepcontrol.wait;",
        "    @!%p_col_ok bra STORE_SMEM;",
        "",
        "    add.u32 %r_col, %r_din, %r_c;",
        "    cvt.u64.u32 %rd_col, %r_col;",
        "    mul.wide.u32 %rd_off, %r_warp, %r_dout;",
        "    add.u64 %rd_off, %rd_off, %rd_col;",
        f"    shl.b64 %rd_off, %rd_off, {dysh};",
        "    add.u64 %rd_ptr, %rd_dy, %rd_off;",
        "    mul.wide.u32 %rd_row_stride, %r_dout, 8;",
        f"    shl.b64 %rd_row_stride, %rd_row_stride, {dysh};",
        "    mov.u32 %r_r, %r_warp;",
        "LOOP_R:",
        "    setp.lt.u32 %p_lp, %r_r, %r_R;",
        "    @!%p_lp bra STORE_SMEM;",
        *emit_ld_elem(dydt, "%f_v", "%rd_ptr", "%h0"),
        "    add.f32 %f_acc, %f_acc, %f_v;",
        "    add.u64 %rd_ptr, %rd_ptr, %rd_row_stride;",
        "    add.u32 %r_r, %r_r, 8;",
        "    bra LOOP_R;",
        "",
        "STORE_SMEM:",
        "    mov.u64 %rd_sm_base, sm_col;",
        "    cvt.u64.u32 %rd_off, %r_tid;",
        "    shl.b64 %rd_off, %rd_off, 2;",
        "    add.u64 %rd_sm, %rd_sm_base, %rd_off;",
        "    st.shared.f32 [%rd_sm], %f_acc;",
        "    bar.sync 0;",
        "",
        "    setp.eq.u32 %p_w0, %r_warp, 0;",
        "    @!%p_w0 bra DONE;",
        "    @!%p_col_ok bra DONE;",
        "    cvt.u64.u32 %rd_off, %r_lane;",
        "    shl.b64 %rd_off, %rd_off, 2;",
        "    add.u64 %rd_sm, %rd_sm_base, %rd_off;",
        "    ld.shared.f32 %f_acc, [%rd_sm+0];",
        "    ld.shared.f32 %f_v, [%rd_sm+128];",
        "    add.f32 %f_acc, %f_acc, %f_v;",
        "    ld.shared.f32 %f_v, [%rd_sm+256];",
        "    add.f32 %f_acc, %f_acc, %f_v;",
        "    ld.shared.f32 %f_v, [%rd_sm+384];",
        "    add.f32 %f_acc, %f_acc, %f_v;",
        "    ld.shared.f32 %f_v, [%rd_sm+512];",
        "    add.f32 %f_acc, %f_acc, %f_v;",
        "    ld.shared.f32 %f_v, [%rd_sm+640];",
        "    add.f32 %f_acc, %f_acc, %f_v;",
        "    ld.shared.f32 %f_v, [%rd_sm+768];",
        "    add.f32 %f_acc, %f_acc, %f_v;",
        "    ld.shared.f32 %f_v, [%rd_sm+896];",
        "    add.f32 %f_acc, %f_acc, %f_v;",
        "    cvt.u64.u32 %rd_off, %r_c;",
        f"    shl.b64 %rd_off, %rd_off, {dpsh};",
        "    add.u64 %rd_ptr, %rd_dpad, %rd_off;",
        *emit_st_elem(dpdt, "%f_acc", "%rd_ptr", "%h0"),
        "DONE:",
        "    griddepcontrol.launch_dependents;",
        "    ret;",
        "}",
        "",
    ]
    return kname, "\n".join(lines)


def pad_channels_learned_fwd_gpu(
    x: Any,
    pad_vec: Any,
    out: Any,
    *,
    stream: Any = None,
    target: str | None = None,
) -> None:
    d_in = int(x.shape[-1])
    d_out = int(out.shape[-1])
    rows = int(x.numel()) // d_in
    if rows <= 0:
        return
    tgt = str(resolve_target(target))
    xdt = _check_dt(x, "x")
    pdt = _check_dt(pad_vec, "pad_vec")
    odt = _check_dt(out, "out")
    kname, ptx = pad_channels_learned_fwd_ptx(tgt, x_dtype=xdt, pad_dtype=pdt, out_dtype=odt)
    nk = _load_kernel(("pad_learned_fwd", xdt, pdt, odt), kname, ptx, tgt)
    nk.launch(
        grid=((rows + 7) // 8, 1, 1),
        block=(256, 1, 1),
        args=[x, pad_vec, out, ("u32", rows), ("u32", d_in), ("u32", d_out)],
        stream=resolve_stream(ref=x, stream=stream),
        pdl=True,
    )


def pad_channels_learned_bwd_dx_gpu(
    dy: Any,
    dx: Any,
    *,
    stream: Any = None,
    target: str | None = None,
) -> None:
    d_in = int(dx.shape[-1])
    d_out = int(dy.shape[-1])
    rows = int(dx.numel()) // d_in
    if rows <= 0:
        return
    tgt = str(resolve_target(target))
    dydt = _check_dt(dy, "dy")
    dxdt = _check_dt(dx, "dx")
    kname, ptx = pad_channels_learned_bwd_dx_ptx(tgt, dy_dtype=dydt, dx_dtype=dxdt)
    nk = _load_kernel(("pad_learned_bwd_dx", dydt, dxdt), kname, ptx, tgt)
    nk.launch(
        grid=((rows + 7) // 8, 1, 1),
        block=(256, 1, 1),
        args=[dy, dx, ("u32", rows), ("u32", d_in), ("u32", d_out)],
        stream=resolve_stream(ref=dy, stream=stream),
        pdl=True,
    )


def pad_channels_learned_bwd_dpad_gpu(
    dy: Any,
    dpad: Any,
    *,
    d_in: int,
    stream: Any = None,
    target: str | None = None,
) -> None:
    d_out = int(dy.shape[-1])
    d_pad = d_out - int(d_in)
    rows = int(dy.numel()) // d_out
    if d_pad <= 0:
        return
    tgt = str(resolve_target(target))
    dydt = _check_dt(dy, "dy")
    dpdt = _check_dt(dpad, "dpad")
    kname, ptx = pad_channels_learned_bwd_dpad_ptx(tgt, dy_dtype=dydt, dpad_dtype=dpdt)
    nk = _load_kernel(("pad_learned_bwd_dpad", dydt, dpdt), kname, ptx, tgt)
    nk.launch(
        grid=((d_pad + 31) // 32, 1, 1),
        block=(256, 1, 1),
        args=[dy, dpad, ("u32", rows), ("u32", int(d_in)), ("u32", d_out), ("u32", d_pad)],
        stream=resolve_stream(ref=dy, stream=stream),
        pdl=True,
    )


def pad_channels_learned(x: ag.Var, pad_vec: ag.Var) -> ag.Var:
    """Append learned ``pad_vec: [d_pad]`` to ``x: [..., d_in]`` -> ``[..., d_in + d_pad]``.

    Pure-PTX PDL zero-spill forward and deterministic zero-atomic backward (supports BF16 & FP32
    activations and BF16 activation grads via ``supports_bf16_act_grads=True``).
    """
    if x.ndim < 2 or pad_vec.ndim != 1:
        raise ValueError(
            f"pad_channels_learned expects x:[..., d_in] (ndim>=2) and pad_vec:[d_pad], "
            f"got {x.shape} and {pad_vec.shape}"
        )
    d_in = int(x.shape[-1])
    d_pad = int(pad_vec.shape[0])
    if d_in <= 0 or d_pad <= 0:
        raise ValueError(f"pad_channels_learned requires d_in > 0 and d_pad > 0, got d_in={d_in}, d_pad={d_pad}")
    out_shape = (*tuple(int(v) for v in x.shape[:-1]), d_in + d_pad)
    xn, pn = x.name, pad_vec.name

    def _fwd_np(ctx: dict[str, np.ndarray], outs: tuple[str, ...]) -> None:
        xv = ctx[xn].astype(np.float64)
        pv = ctx[pn].astype(np.float64)
        out = np.empty(out_shape, dtype=np.float64)
        out[..., :d_in] = xv
        out[..., d_in:] = pv
        ctx[outs[0]][...] = out.astype(ctx[outs[0]].dtype)

    def _bwd_np(
        ctx: dict[str, np.ndarray],
        douts: tuple[str, ...],
        dins: tuple[str | None, ...],
    ) -> None:
        dy = ctx[douts[0]].astype(np.float64)
        if dins[0] is not None:
            ctx[dins[0]][...] = dy[..., :d_in].astype(ctx[dins[0]].dtype)
        if dins[1] is not None:
            dpad = np.sum(dy[..., d_in:].reshape(-1, d_pad), axis=0)
            ctx[dins[1]][...] = dpad.astype(ctx[dins[1]].dtype)

    def _fwd_gpu(ctx: dict[str, Any], ins: tuple[str, ...], outs: tuple[str, ...]) -> None:
        pad_channels_learned_fwd_gpu(ctx[ins[0]], ctx[ins[1]], ctx[outs[0]])

    def _bwd_gpu(
        ctx: dict[str, Any],
        _ins: tuple[str, ...],
        _outs: tuple[str, ...],
        douts: tuple[str, ...],
        dins: tuple[str | None, ...],
    ) -> None:
        if dins[0] is not None:
            pad_channels_learned_bwd_dx_gpu(ctx[douts[0]], ctx[dins[0]])
        if dins[1] is not None:
            pad_channels_learned_bwd_dpad_gpu(ctx[douts[0]], ctx[dins[1]], d_in=d_in)

    (out_v,) = ag.custom_vjp(
        "hnet_pad_channels_learned",
        inputs=(x, pad_vec),
        out_specs=(("pad_learned", out_shape, x.dtype),),
        fwd_numpy=_fwd_np,
        bwd_numpy=_bwd_np,
        fwd_gpu=_fwd_gpu,
        bwd_gpu=_bwd_gpu,
        saved_input_indices=(),
        deterministic=True,
        **_custom_vjp_bf16_kw(),
    )
    return out_v


def _emit_4x4_fma_unroll4(sa_stride_bytes: int, sb_stride_bytes: int) -> list[str]:
    """Emit 4 software-pipelined K-steps of 4x4 FP32 FMAs via ping-pong ``ld.shared.v4.f32``."""
    out: list[str] = [
        "    ld.shared.v4.f32 {%fa0, %fa1, %fa2, %fa3}, [%rd_sa_ld];",
        "    ld.shared.v4.f32 {%fb0, %fb1, %fb2, %fb3}, [%rd_sb_ld];",
    ]
    regs = (("%fa", "%fb"), ("%ga", "%gb"))
    for s in range(4):
        cur_a, cur_b = regs[s & 1]
        if s + 1 < 4:
            nxt_a, nxt_b = regs[(s + 1) & 1]
            sa_off = (s + 1) * sa_stride_bytes
            sb_off = (s + 1) * sb_stride_bytes
            out.append(f"    ld.shared.v4.f32 {{{nxt_a}0, {nxt_a}1, {nxt_a}2, {nxt_a}3}}, [%rd_sa_ld+{sa_off}];")
            out.append(f"    ld.shared.v4.f32 {{{nxt_b}0, {nxt_b}1, {nxt_b}2, {nxt_b}3}}, [%rd_sb_ld+{sb_off}];")
        for a in range(4):
            for b in range(4):
                out.append(f"    fma.rn.f32 %fc{a}{b}, {cur_a}{a}, {cur_b}{b}, %fc{a}{b};")
    return out


def _zero_acc_4x4() -> list[str]:
    return [f"    mov.f32 %fc{a}{b}, 0f00000000;" for a in range(4) for b in range(4)]


def fp32_linear_fwd_ptx(
    target: str,
    *,
    x_dtype: str = "bfloat16",
    out_dtype: str = "bfloat16",
) -> tuple[str, str]:
    """Emit 64x64x16 SMEM-tiled FP32-weight GEMM ``Y[M, N] = X[M, K] @ W_f32[N, K]^T`` (PDL, 0 B spills)."""
    tgt = str(target).strip()
    ver = _ptx_version(tgt)
    xdt = _check_dt(x_dtype, "x_dtype")
    odt = _check_dt(out_dtype, "out_dtype")
    xsh, osh = _elem_shift(xdt), _elem_shift(odt)
    obytes = 1 << osh
    need_h16 = "bfloat16" in (xdt, odt)
    kname = f"hnet_fp32_lin_fwd_{xdt}_{odt}"

    load_a_b: list[str] = []
    for i in range(4):
        r_add = i * 16
        sm_off = i * 64
        sm_addr_a = f"[%rd_sa_st+{sm_off}]" if sm_off else "[%rd_sa_st]"
        sm_addr_b = f"[%rd_sb_st+{sm_off}]" if sm_off else "[%rd_sb_st]"
        load_a_b.extend(
            [
                f"    add.u32 %r_mg, %r_m0, {r_add};" if r_add else "    mov.u32 %r_mg, %r_m0;",
                "    setp.lt.u32 %p_ok, %r_mg, %r_M;",
                "    and.pred %p_ok, %p_ok, %p_k_ok;",
                "    mul.wide.u32 %rd_off, %r_mg, %r_K;",
                "    add.u64 %rd_off, %rd_off, %rd_kg;",
                f"    shl.b64 %rd_off, %rd_off, {xsh};",
                "    add.u64 %rd_ptr, %rd_x, %rd_off;",
                *_emit_pred_ld_f32(xdt, "%f_v", "%rd_ptr", "%p_ok", "%h0"),
                f"    st.shared.f32 {sm_addr_a}, %f_v;",
                f"    add.u32 %r_ng, %r_n0, {r_add};" if r_add else "    mov.u32 %r_ng, %r_n0;",
                "    setp.lt.u32 %p_ok, %r_ng, %r_N;",
                "    and.pred %p_ok, %p_ok, %p_k_ok;",
                "    mul.wide.u32 %rd_off, %r_ng, %r_K;",
                "    add.u64 %rd_off, %rd_off, %rd_kg;",
                "    shl.b64 %rd_off, %rd_off, 2;",
                "    add.u64 %rd_ptr, %rd_w, %rd_off;",
                *_emit_pred_ld_f32("float32", "%f_v", "%rd_ptr", "%p_ok", "%h0"),
                f"    st.shared.f32 {sm_addr_b}, %f_v;",
            ]
        )

    store_epilogue: list[str] = [
        "    shl.b32 %r_tmp, %r_tx, 2;",
        "    add.u32 %r_nc0, %r_n_base, %r_tmp;",
        "    setp.lt.u32 %p_c0, %r_nc0, %r_N;",
        "    add.u32 %r_tmp, %r_nc0, 1;",
        "    setp.lt.u32 %p_c1, %r_tmp, %r_N;",
        "    add.u32 %r_tmp, %r_nc0, 2;",
        "    setp.lt.u32 %p_c2, %r_tmp, %r_N;",
        "    add.u32 %r_tmp, %r_nc0, 3;",
        "    setp.lt.u32 %p_c3, %r_tmp, %r_N;",
        "    cvt.u64.u32 %rd_nc0, %r_nc0;",
        "    shl.b32 %r_tmp, %r_ty, 2;",
        "    add.u32 %r_mr0, %r_m_base, %r_tmp;",
    ]
    for a in range(4):
        store_epilogue.extend(
            [
                f"    add.u32 %r_mg, %r_mr0, {a};" if a else "    mov.u32 %r_mg, %r_mr0;",
                "    setp.ge.u32 %p_oob, %r_mg, %r_M;",
                f"    @%p_oob bra EP_ROW_{a};",
                "    mul.wide.u32 %rd_off, %r_mg, %r_N;",
                "    add.u64 %rd_off, %rd_off, %rd_nc0;",
                f"    shl.b64 %rd_off, %rd_off, {osh};",
                "    add.u64 %rd_ptr, %rd_y, %rd_off;",
                *_emit_pred_st_f32(odt, f"%fc{a}0", "%rd_ptr", 0 * obytes, "%p_c0", "%h0"),
                *_emit_pred_st_f32(odt, f"%fc{a}1", "%rd_ptr", 1 * obytes, "%p_c1", "%h0"),
                *_emit_pred_st_f32(odt, f"%fc{a}2", "%rd_ptr", 2 * obytes, "%p_c2", "%h0"),
                *_emit_pred_st_f32(odt, f"%fc{a}3", "%rd_ptr", 3 * obytes, "%p_c3", "%h0"),
                f"EP_ROW_{a}:",
            ]
        )

    lines = [
        f".version {ver}",
        f".target {tgt}",
        ".address_size 64",
        "",
        f".visible .entry {kname}(",
        "    .param .u64 p_x,",
        "    .param .u64 p_w,",
        "    .param .u64 p_y,",
        "    .param .u32 p_M,",
        "    .param .u32 p_N,",
        "    .param .u32 p_K",
        ")",
        ".maxntid 256, 1, 1",
        "{",
        "    .shared .align 16 .f32 sm_A[1088];",
        "    .shared .align 16 .f32 sm_B[1088];",
        "    .reg .pred %p_k_loop, %p_k_ok, %p_ok, %p_kk, %p_oob, %p_c0, %p_c1, %p_c2, %p_c3;",
        "    .reg .u32 %r_tid, %r_tx, %r_ty, %r_M, %r_N, %r_K, %r_m_base, %r_n_base, %r_m0, %r_n0;",
        "    .reg .u32 %r_k0, %r_kg, %r_mg, %r_ng, %r_kk, %r_tmp, %r_nc0, %r_mr0;",
        "    .reg .u64 %rd_x, %rd_w, %rd_y, %rd_sa_st, %rd_sb_st, %rd_sa_ld0, %rd_sb_ld0;",
        "    .reg .u64 %rd_sa_ld, %rd_sb_ld, %rd_kg, %rd_off, %rd_ptr, %rd_nc0;",
        "    .reg .f32 %f_v, %fa0, %fa1, %fa2, %fa3, %fb0, %fb1, %fb2, %fb3;",
        "    .reg .f32 %ga0, %ga1, %ga2, %ga3, %gb0, %gb1, %gb2, %gb3;",
        "    .reg .f32 %fc00, %fc01, %fc02, %fc03, %fc10, %fc11, %fc12, %fc13;",
        "    .reg .f32 %fc20, %fc21, %fc22, %fc23, %fc30, %fc31, %fc32, %fc33;",
        *(["    .reg .b16 %h0;"] if need_h16 else []),
        "",
        "    ld.param.u64 %rd_x, [p_x];",
        "    ld.param.u64 %rd_w, [p_w];",
        "    ld.param.u64 %rd_y, [p_y];",
        "    ld.param.u32 %r_M, [p_M];",
        "    ld.param.u32 %r_N, [p_N];",
        "    ld.param.u32 %r_K, [p_K];",
        "    mov.u32 %r_tid, %tid.x;",
        "    and.b32 %r_tx, %r_tid, 15;",
        "    shr.u32 %r_ty, %r_tid, 4;",
        "    mov.u32 %r_tmp, %ctaid.y;",
        "    shl.b32 %r_m_base, %r_tmp, 6;",
        "    mov.u32 %r_tmp, %ctaid.x;",
        "    shl.b32 %r_n_base, %r_tmp, 6;",
        "    add.u32 %r_m0, %r_m_base, %r_ty;",
        "    add.u32 %r_n0, %r_n_base, %r_ty;",
        "",
        "    mad.lo.u32 %r_tmp, %r_tx, 68, %r_ty;",
        "    cvt.u64.u32 %rd_off, %r_tmp;",
        "    shl.b64 %rd_off, %rd_off, 2;",
        "    mov.u64 %rd_sa_st, sm_A;",
        "    add.u64 %rd_sa_st, %rd_sa_st, %rd_off;",
        "    mov.u64 %rd_sb_st, sm_B;",
        "    add.u64 %rd_sb_st, %rd_sb_st, %rd_off;",
        "",
        "    cvt.u64.u32 %rd_off, %r_ty;",
        "    shl.b64 %rd_off, %rd_off, 4;",
        "    mov.u64 %rd_sa_ld0, sm_A;",
        "    add.u64 %rd_sa_ld0, %rd_sa_ld0, %rd_off;",
        "    cvt.u64.u32 %rd_off, %r_tx;",
        "    shl.b64 %rd_off, %rd_off, 4;",
        "    mov.u64 %rd_sb_ld0, sm_B;",
        "    add.u64 %rd_sb_ld0, %rd_sb_ld0, %rd_off;",
        "",
        *_zero_acc_4x4(),
        "    griddepcontrol.wait;",
        "    mov.u32 %r_k0, 0;",
        "LOOP_K:",
        "    setp.lt.u32 %p_k_loop, %r_k0, %r_K;",
        "    @!%p_k_loop bra EPILOGUE;",
        "    add.u32 %r_kg, %r_k0, %r_tx;",
        "    setp.lt.u32 %p_k_ok, %r_kg, %r_K;",
        "    cvt.u64.u32 %rd_kg, %r_kg;",
        *load_a_b,
        "    bar.sync 0;",
        "    mov.u64 %rd_sa_ld, %rd_sa_ld0;",
        "    mov.u64 %rd_sb_ld, %rd_sb_ld0;",
        "    mov.u32 %r_kk, 0;",
        "LOOP_KK:",
        *_emit_4x4_fma_unroll4(272, 272),
        "    add.u64 %rd_sa_ld, %rd_sa_ld, 1088;",
        "    add.u64 %rd_sb_ld, %rd_sb_ld, 1088;",
        "    add.u32 %r_kk, %r_kk, 1;",
        "    setp.lt.u32 %p_kk, %r_kk, 4;",
        "    @%p_kk bra LOOP_KK;",
        "    bar.sync 0;",
        "    add.u32 %r_k0, %r_k0, 16;",
        "    bra LOOP_K;",
        "",
        "EPILOGUE:",
        *store_epilogue,
        "DONE:",
        "    griddepcontrol.launch_dependents;",
        "    ret;",
        "}",
        "",
    ]
    return kname, "\n".join(lines)


def fp32_linear_bwd_dx_ptx(
    target: str,
    *,
    dy_dtype: str = "bfloat16",
    dx_dtype: str = "bfloat16",
) -> tuple[str, str]:
    """Emit 64x64x16 SMEM-tiled FP32-weight GEMM ``dX[M, K] = dY[M, N] @ W_f32[N, K]`` (PDL, 0 B spills)."""
    tgt = str(target).strip()
    ver = _ptx_version(tgt)
    dydt = _check_dt(dy_dtype, "dy_dtype")
    dxdt = _check_dt(dx_dtype, "dx_dtype")
    dysh, dxsh = _elem_shift(dydt), _elem_shift(dxdt)
    dxbytes = 1 << dxsh
    need_h16 = "bfloat16" in (dydt, dxdt)
    kname = f"hnet_fp32_lin_bwd_dx_{dydt}_{dxdt}"

    load_a_b: list[str] = []
    for i in range(4):
        r_add = i * 16
        sm_a_off = i * 64
        sm_a_addr = f"[%rd_sa_st+{sm_a_off}]" if sm_a_off else "[%rd_sa_st]"
        rn_add = i * 4
        sm_b_off = i * 1024
        sm_b_addr = f"[%rd_sb_st+{sm_b_off}]" if sm_b_off else "[%rd_sb_st]"
        load_a_b.extend(
            [
                f"    add.u32 %r_mg, %r_m0, {r_add};" if r_add else "    mov.u32 %r_mg, %r_m0;",
                "    setp.lt.u32 %p_ok, %r_mg, %r_M;",
                "    and.pred %p_ok, %p_ok, %p_n_ok;",
                "    mul.wide.u32 %rd_off, %r_mg, %r_N;",
                "    add.u64 %rd_off, %rd_off, %rd_ng;",
                f"    shl.b64 %rd_off, %rd_off, {dysh};",
                "    add.u64 %rd_ptr, %rd_dy, %rd_off;",
                *_emit_pred_ld_f32(dydt, "%f_v", "%rd_ptr", "%p_ok", "%h0"),
                f"    st.shared.f32 {sm_a_addr}, %f_v;",
                f"    add.u32 %r_wn, %r_wn0, {rn_add};" if rn_add else "    mov.u32 %r_wn, %r_wn0;",
                "    setp.lt.u32 %p_ok, %r_wn, %r_N;",
                "    and.pred %p_ok, %p_ok, %p_wk_ok;",
                "    mul.wide.u32 %rd_off, %r_wn, %r_K;",
                "    add.u64 %rd_off, %rd_off, %rd_wk;",
                "    shl.b64 %rd_off, %rd_off, 2;",
                "    add.u64 %rd_ptr, %rd_w, %rd_off;",
                *_emit_pred_ld_f32("float32", "%f_v", "%rd_ptr", "%p_ok", "%h0"),
                f"    st.shared.f32 {sm_b_addr}, %f_v;",
            ]
        )

    store_epilogue: list[str] = [
        "    shl.b32 %r_tmp, %r_tx, 2;",
        "    add.u32 %r_kc0, %r_k_base, %r_tmp;",
        "    setp.lt.u32 %p_c0, %r_kc0, %r_K;",
        "    add.u32 %r_tmp, %r_kc0, 1;",
        "    setp.lt.u32 %p_c1, %r_tmp, %r_K;",
        "    add.u32 %r_tmp, %r_kc0, 2;",
        "    setp.lt.u32 %p_c2, %r_tmp, %r_K;",
        "    add.u32 %r_tmp, %r_kc0, 3;",
        "    setp.lt.u32 %p_c3, %r_tmp, %r_K;",
        "    cvt.u64.u32 %rd_kc0, %r_kc0;",
        "    shl.b32 %r_tmp, %r_ty, 2;",
        "    add.u32 %r_mr0, %r_m_base, %r_tmp;",
    ]
    for a in range(4):
        store_epilogue.extend(
            [
                f"    add.u32 %r_mg, %r_mr0, {a};" if a else "    mov.u32 %r_mg, %r_mr0;",
                "    setp.ge.u32 %p_oob, %r_mg, %r_M;",
                f"    @%p_oob bra EP_ROW_{a};",
                "    mul.wide.u32 %rd_off, %r_mg, %r_K;",
                "    add.u64 %rd_off, %rd_off, %rd_kc0;",
                f"    shl.b64 %rd_off, %rd_off, {dxsh};",
                "    add.u64 %rd_ptr, %rd_dx, %rd_off;",
                *_emit_pred_st_f32(dxdt, f"%fc{a}0", "%rd_ptr", 0 * dxbytes, "%p_c0", "%h0"),
                *_emit_pred_st_f32(dxdt, f"%fc{a}1", "%rd_ptr", 1 * dxbytes, "%p_c1", "%h0"),
                *_emit_pred_st_f32(dxdt, f"%fc{a}2", "%rd_ptr", 2 * dxbytes, "%p_c2", "%h0"),
                *_emit_pred_st_f32(dxdt, f"%fc{a}3", "%rd_ptr", 3 * dxbytes, "%p_c3", "%h0"),
                f"EP_ROW_{a}:",
            ]
        )

    lines = [
        f".version {ver}",
        f".target {tgt}",
        ".address_size 64",
        "",
        f".visible .entry {kname}(",
        "    .param .u64 p_dy,",
        "    .param .u64 p_w,",
        "    .param .u64 p_dx,",
        "    .param .u32 p_M,",
        "    .param .u32 p_N,",
        "    .param .u32 p_K",
        ")",
        ".maxntid 256, 1, 1",
        "{",
        "    .shared .align 16 .f32 sm_A[1088];",
        "    .shared .align 16 .f32 sm_B[1024];",
        "    .reg .pred %p_n_loop, %p_n_ok, %p_wk_ok, %p_ok, %p_kk, %p_oob, %p_c0, %p_c1, %p_c2, %p_c3;",
        "    .reg .u32 %r_tid, %r_tx, %r_ty, %r_c64, %r_r4, %r_M, %r_N, %r_K, %r_m_base, %r_k_base, %r_m0;",
        "    .reg .u32 %r_n0, %r_ng, %r_mg, %r_wn0, %r_wn, %r_wk, %r_kk, %r_tmp, %r_kc0, %r_mr0;",
        "    .reg .u64 %rd_dy, %rd_w, %rd_dx, %rd_sa_st, %rd_sb_st, %rd_sa_ld0, %rd_sb_ld0;",
        "    .reg .u64 %rd_sa_ld, %rd_sb_ld, %rd_ng, %rd_wk, %rd_off, %rd_ptr, %rd_kc0;",
        "    .reg .f32 %f_v, %fa0, %fa1, %fa2, %fa3, %fb0, %fb1, %fb2, %fb3;",
        "    .reg .f32 %ga0, %ga1, %ga2, %ga3, %gb0, %gb1, %gb2, %gb3;",
        "    .reg .f32 %fc00, %fc01, %fc02, %fc03, %fc10, %fc11, %fc12, %fc13;",
        "    .reg .f32 %fc20, %fc21, %fc22, %fc23, %fc30, %fc31, %fc32, %fc33;",
        *(["    .reg .b16 %h0;"] if need_h16 else []),
        "",
        "    ld.param.u64 %rd_dy, [p_dy];",
        "    ld.param.u64 %rd_w, [p_w];",
        "    ld.param.u64 %rd_dx, [p_dx];",
        "    ld.param.u32 %r_M, [p_M];",
        "    ld.param.u32 %r_N, [p_N];",
        "    ld.param.u32 %r_K, [p_K];",
        "    mov.u32 %r_tid, %tid.x;",
        "    and.b32 %r_tx, %r_tid, 15;",
        "    shr.u32 %r_ty, %r_tid, 4;",
        "    and.b32 %r_c64, %r_tid, 63;",
        "    shr.u32 %r_r4, %r_tid, 6;",
        "    mov.u32 %r_tmp, %ctaid.y;",
        "    shl.b32 %r_m_base, %r_tmp, 6;",
        "    mov.u32 %r_tmp, %ctaid.x;",
        "    shl.b32 %r_k_base, %r_tmp, 6;",
        "    add.u32 %r_m0, %r_m_base, %r_ty;",
        "    add.u32 %r_wk, %r_k_base, %r_c64;",
        "    setp.lt.u32 %p_wk_ok, %r_wk, %r_K;",
        "    cvt.u64.u32 %rd_wk, %r_wk;",
        "",
        "    mad.lo.u32 %r_tmp, %r_tx, 68, %r_ty;",
        "    cvt.u64.u32 %rd_off, %r_tmp;",
        "    shl.b64 %rd_off, %rd_off, 2;",
        "    mov.u64 %rd_sa_st, sm_A;",
        "    add.u64 %rd_sa_st, %rd_sa_st, %rd_off;",
        "",
        "    mad.lo.u32 %r_tmp, %r_r4, 64, %r_c64;",
        "    cvt.u64.u32 %rd_off, %r_tmp;",
        "    shl.b64 %rd_off, %rd_off, 2;",
        "    mov.u64 %rd_sb_st, sm_B;",
        "    add.u64 %rd_sb_st, %rd_sb_st, %rd_off;",
        "",
        "    cvt.u64.u32 %rd_off, %r_ty;",
        "    shl.b64 %rd_off, %rd_off, 4;",
        "    mov.u64 %rd_sa_ld0, sm_A;",
        "    add.u64 %rd_sa_ld0, %rd_sa_ld0, %rd_off;",
        "    cvt.u64.u32 %rd_off, %r_tx;",
        "    shl.b64 %rd_off, %rd_off, 4;",
        "    mov.u64 %rd_sb_ld0, sm_B;",
        "    add.u64 %rd_sb_ld0, %rd_sb_ld0, %rd_off;",
        "",
        *_zero_acc_4x4(),
        "    griddepcontrol.wait;",
        "    mov.u32 %r_n0, 0;",
        "LOOP_N:",
        "    setp.lt.u32 %p_n_loop, %r_n0, %r_N;",
        "    @!%p_n_loop bra EPILOGUE;",
        "    add.u32 %r_ng, %r_n0, %r_tx;",
        "    setp.lt.u32 %p_n_ok, %r_ng, %r_N;",
        "    cvt.u64.u32 %rd_ng, %r_ng;",
        "    add.u32 %r_wn0, %r_n0, %r_r4;",
        *load_a_b,
        "    bar.sync 0;",
        "    mov.u64 %rd_sa_ld, %rd_sa_ld0;",
        "    mov.u64 %rd_sb_ld, %rd_sb_ld0;",
        "    mov.u32 %r_kk, 0;",
        "LOOP_KK:",
        *_emit_4x4_fma_unroll4(272, 256),
        "    add.u64 %rd_sa_ld, %rd_sa_ld, 1088;",
        "    add.u64 %rd_sb_ld, %rd_sb_ld, 1024;",
        "    add.u32 %r_kk, %r_kk, 1;",
        "    setp.lt.u32 %p_kk, %r_kk, 4;",
        "    @%p_kk bra LOOP_KK;",
        "    bar.sync 0;",
        "    add.u32 %r_n0, %r_n0, 16;",
        "    bra LOOP_N;",
        "",
        "EPILOGUE:",
        *store_epilogue,
        "DONE:",
        "    griddepcontrol.launch_dependents;",
        "    ret;",
        "}",
        "",
    ]
    return kname, "\n".join(lines)


def fp32_linear_bwd_dw_part_ptx(
    target: str,
    *,
    dy_dtype: str = "bfloat16",
    x_dtype: str = "bfloat16",
) -> tuple[str, str]:
    """Emit Split-M 64x64x16 SMEM-tiled FP32 GEMM ``part[s, N, K] = sum_{m in slice s} dY[m, N]^T @ X[m, K]``."""
    tgt = str(target).strip()
    ver = _ptx_version(tgt)
    dydt = _check_dt(dy_dtype, "dy_dtype")
    xdt = _check_dt(x_dtype, "x_dtype")
    dysh, xsh = _elem_shift(dydt), _elem_shift(xdt)
    need_h16 = "bfloat16" in (dydt, xdt)
    kname = f"hnet_fp32_lin_bwd_dw_part_{dydt}_{xdt}"

    load_a_b: list[str] = []
    for i in range(4):
        rm_add = i * 4
        sm_off = i * 1024
        sm_a_addr = f"[%rd_sa_st+{sm_off}]" if sm_off else "[%rd_sa_st]"
        sm_b_addr = f"[%rd_sb_st+{sm_off}]" if sm_off else "[%rd_sb_st]"
        load_a_b.extend(
            [
                f"    add.u32 %r_mg, %r_m_cur, {rm_add};" if rm_add else "    mov.u32 %r_mg, %r_m_cur;",
                "    setp.lt.u32 %p_m_ok, %r_mg, %r_m_end;",
                "    and.pred %p_ok, %p_m_ok, %p_cn_ok;",
                "    mul.wide.u32 %rd_off, %r_mg, %r_N;",
                "    add.u64 %rd_off, %rd_off, %rd_cn;",
                f"    shl.b64 %rd_off, %rd_off, {dysh};",
                "    add.u64 %rd_ptr, %rd_dy, %rd_off;",
                *_emit_pred_ld_f32(dydt, "%f_v", "%rd_ptr", "%p_ok", "%h0"),
                f"    st.shared.f32 {sm_a_addr}, %f_v;",
                "    and.pred %p_ok, %p_m_ok, %p_ck_ok;",
                "    mul.wide.u32 %rd_off, %r_mg, %r_K;",
                "    add.u64 %rd_off, %rd_off, %rd_ck;",
                f"    shl.b64 %rd_off, %rd_off, {xsh};",
                "    add.u64 %rd_ptr, %rd_x, %rd_off;",
                *_emit_pred_ld_f32(xdt, "%f_v", "%rd_ptr", "%p_ok", "%h0"),
                f"    st.shared.f32 {sm_b_addr}, %f_v;",
            ]
        )

    store_epilogue: list[str] = [
        "    mul.wide.u32 %rd_off, %r_N, %r_K;",
        "    cvt.u64.u32 %rd_s, %r_s;",
        "    mul.lo.u64 %rd_off, %rd_off, %rd_s;",
        "    shl.b64 %rd_off, %rd_off, 2;",
        "    add.u64 %rd_out, %rd_out, %rd_off;",
        "    shl.b32 %r_tmp, %r_tx, 2;",
        "    add.u32 %r_kc0, %r_k_base, %r_tmp;",
        "    setp.lt.u32 %p_c0, %r_kc0, %r_K;",
        "    add.u32 %r_tmp, %r_kc0, 1;",
        "    setp.lt.u32 %p_c1, %r_tmp, %r_K;",
        "    add.u32 %r_tmp, %r_kc0, 2;",
        "    setp.lt.u32 %p_c2, %r_tmp, %r_K;",
        "    add.u32 %r_tmp, %r_kc0, 3;",
        "    setp.lt.u32 %p_c3, %r_tmp, %r_K;",
        "    cvt.u64.u32 %rd_kc0, %r_kc0;",
        "    shl.b32 %r_tmp, %r_ty, 2;",
        "    add.u32 %r_nr0, %r_n_base, %r_tmp;",
    ]
    for a in range(4):
        store_epilogue.extend(
            [
                f"    add.u32 %r_ng, %r_nr0, {a};" if a else "    mov.u32 %r_ng, %r_nr0;",
                "    setp.ge.u32 %p_oob, %r_ng, %r_N;",
                f"    @%p_oob bra EP_ROW_{a};",
                "    mul.wide.u32 %rd_off, %r_ng, %r_K;",
                "    add.u64 %rd_off, %rd_off, %rd_kc0;",
                "    shl.b64 %rd_off, %rd_off, 2;",
                "    add.u64 %rd_ptr, %rd_out, %rd_off;",
                *_emit_pred_st_f32("float32", f"%fc{a}0", "%rd_ptr", 0, "%p_c0", "%h0"),
                *_emit_pred_st_f32("float32", f"%fc{a}1", "%rd_ptr", 4, "%p_c1", "%h0"),
                *_emit_pred_st_f32("float32", f"%fc{a}2", "%rd_ptr", 8, "%p_c2", "%h0"),
                *_emit_pred_st_f32("float32", f"%fc{a}3", "%rd_ptr", 12, "%p_c3", "%h0"),
                f"EP_ROW_{a}:",
            ]
        )

    lines = [
        f".version {ver}",
        f".target {tgt}",
        ".address_size 64",
        "",
        f".visible .entry {kname}(",
        "    .param .u64 p_dy,",
        "    .param .u64 p_x,",
        "    .param .u64 p_out,",
        "    .param .u32 p_M,",
        "    .param .u32 p_N,",
        "    .param .u32 p_K,",
        "    .param .u32 p_chunk_m",
        ")",
        ".maxntid 256, 1, 1",
        "{",
        "    .shared .align 16 .f32 sm_A[1024];",
        "    .shared .align 16 .f32 sm_B[1024];",
        "    .reg .pred %p_m_loop, %p_m_ok, %p_cn_ok, %p_ck_ok, %p_ok, %p_kk, %p_oob, %p_c0, %p_c1, %p_c2, %p_c3;",
        "    .reg .u32 %r_tid, %r_tx, %r_ty, %r_c64, %r_r4, %r_s, %r_M, %r_N, %r_K, %r_chunk_m;",
        "    .reg .u32 %r_n_base, %r_k_base, %r_m0, %r_m_end, %r_m_cur, %r_mg, %r_ng, %r_cn, %r_ck;",
        "    .reg .u32 %r_kk, %r_tmp, %r_kc0, %r_nr0;",
        "    .reg .u64 %rd_dy, %rd_x, %rd_out, %rd_sa_st, %rd_sb_st, %rd_sa_ld0, %rd_sb_ld0;",
        "    .reg .u64 %rd_sa_ld, %rd_sb_ld, %rd_cn, %rd_ck, %rd_off, %rd_ptr, %rd_s, %rd_kc0;",
        "    .reg .f32 %f_v, %fa0, %fa1, %fa2, %fa3, %fb0, %fb1, %fb2, %fb3;",
        "    .reg .f32 %ga0, %ga1, %ga2, %ga3, %gb0, %gb1, %gb2, %gb3;",
        "    .reg .f32 %fc00, %fc01, %fc02, %fc03, %fc10, %fc11, %fc12, %fc13;",
        "    .reg .f32 %fc20, %fc21, %fc22, %fc23, %fc30, %fc31, %fc32, %fc33;",
        *(["    .reg .b16 %h0;"] if need_h16 else []),
        "",
        "    ld.param.u64 %rd_dy, [p_dy];",
        "    ld.param.u64 %rd_x, [p_x];",
        "    ld.param.u64 %rd_out, [p_out];",
        "    ld.param.u32 %r_M, [p_M];",
        "    ld.param.u32 %r_N, [p_N];",
        "    ld.param.u32 %r_K, [p_K];",
        "    ld.param.u32 %r_chunk_m, [p_chunk_m];",
        "    mov.u32 %r_tid, %tid.x;",
        "    and.b32 %r_tx, %r_tid, 15;",
        "    shr.u32 %r_ty, %r_tid, 4;",
        "    and.b32 %r_c64, %r_tid, 63;",
        "    shr.u32 %r_r4, %r_tid, 6;",
        "    mov.u32 %r_tmp, %ctaid.y;",
        "    shl.b32 %r_n_base, %r_tmp, 6;",
        "    mov.u32 %r_tmp, %ctaid.x;",
        "    shl.b32 %r_k_base, %r_tmp, 6;",
        "    mov.u32 %r_s, %ctaid.z;",
        "",
        "    mul.lo.u32 %r_m0, %r_s, %r_chunk_m;",
        "    add.u32 %r_m_end, %r_m0, %r_chunk_m;",
        "    min.u32 %r_m_end, %r_m_end, %r_M;",
        "",
        "    add.u32 %r_cn, %r_n_base, %r_c64;",
        "    setp.lt.u32 %p_cn_ok, %r_cn, %r_N;",
        "    cvt.u64.u32 %rd_cn, %r_cn;",
        "    add.u32 %r_ck, %r_k_base, %r_c64;",
        "    setp.lt.u32 %p_ck_ok, %r_ck, %r_K;",
        "    cvt.u64.u32 %rd_ck, %r_ck;",
        "",
        "    mad.lo.u32 %r_tmp, %r_r4, 64, %r_c64;",
        "    cvt.u64.u32 %rd_off, %r_tmp;",
        "    shl.b64 %rd_off, %rd_off, 2;",
        "    mov.u64 %rd_sa_st, sm_A;",
        "    add.u64 %rd_sa_st, %rd_sa_st, %rd_off;",
        "    mov.u64 %rd_sb_st, sm_B;",
        "    add.u64 %rd_sb_st, %rd_sb_st, %rd_off;",
        "",
        "    cvt.u64.u32 %rd_off, %r_ty;",
        "    shl.b64 %rd_off, %rd_off, 4;",
        "    mov.u64 %rd_sa_ld0, sm_A;",
        "    add.u64 %rd_sa_ld0, %rd_sa_ld0, %rd_off;",
        "    cvt.u64.u32 %rd_off, %r_tx;",
        "    shl.b64 %rd_off, %rd_off, 4;",
        "    mov.u64 %rd_sb_ld0, sm_B;",
        "    add.u64 %rd_sb_ld0, %rd_sb_ld0, %rd_off;",
        "",
        *_zero_acc_4x4(),
        "    griddepcontrol.wait;",
        "LOOP_M:",
        "    setp.lt.u32 %p_m_loop, %r_m0, %r_m_end;",
        "    @!%p_m_loop bra EPILOGUE;",
        "    add.u32 %r_m_cur, %r_m0, %r_r4;",
        *load_a_b,
        "    bar.sync 0;",
        "    mov.u64 %rd_sa_ld, %rd_sa_ld0;",
        "    mov.u64 %rd_sb_ld, %rd_sb_ld0;",
        "    mov.u32 %r_kk, 0;",
        "LOOP_KK:",
        *_emit_4x4_fma_unroll4(256, 256),
        "    add.u64 %rd_sa_ld, %rd_sa_ld, 1024;",
        "    add.u64 %rd_sb_ld, %rd_sb_ld, 1024;",
        "    add.u32 %r_kk, %r_kk, 1;",
        "    setp.lt.u32 %p_kk, %r_kk, 4;",
        "    @%p_kk bra LOOP_KK;",
        "    bar.sync 0;",
        "    add.u32 %r_m0, %r_m0, 16;",
        "    bra LOOP_M;",
        "",
        "EPILOGUE:",
        *store_epilogue,
        "DONE:",
        "    griddepcontrol.launch_dependents;",
        "    ret;",
        "}",
        "",
    ]
    return kname, "\n".join(lines)


def fp32_linear_bwd_dw_reduce_ptx(target: str) -> tuple[str, str]:
    """Emit deterministic Split-M reduction ``dw[idx] = sum_{s=0..S-1} part[s, idx]`` (PDL, 0 B spills)."""
    tgt = str(target).strip()
    ver = _ptx_version(tgt)
    kname = "hnet_fp32_lin_bwd_dw_reduce"
    lines = [
        f".version {ver}",
        f".target {tgt}",
        ".address_size 64",
        "",
        f".visible .entry {kname}(",
        "    .param .u64 p_part,",
        "    .param .u64 p_dw,",
        "    .param .u32 p_NK,",
        "    .param .u32 p_S",
        ")",
        ".maxntid 256, 1, 1",
        "{",
        "    .reg .pred %p_oob, %p_lp;",
        "    .reg .u32 %r_bx, %r_tid, %r_idx, %r_NK, %r_S, %r_s;",
        "    .reg .u64 %rd_part, %rd_dw, %rd_off, %rd_stride, %rd_ptr;",
        "    .reg .f32 %f_acc, %f_v;",
        "",
        "    ld.param.u64 %rd_part, [p_part];",
        "    ld.param.u64 %rd_dw, [p_dw];",
        "    ld.param.u32 %r_NK, [p_NK];",
        "    ld.param.u32 %r_S, [p_S];",
        "    mov.u32 %r_bx, %ctaid.x;",
        "    mov.u32 %r_tid, %tid.x;",
        "    mad.lo.u32 %r_idx, %r_bx, 256, %r_tid;",
        "    griddepcontrol.wait;",
        "    setp.ge.u32 %p_oob, %r_idx, %r_NK;",
        "    @%p_oob bra DONE;",
        "",
        "    cvt.u64.u32 %rd_off, %r_idx;",
        "    shl.b64 %rd_off, %rd_off, 2;",
        "    add.u64 %rd_ptr, %rd_part, %rd_off;",
        "    cvt.u64.u32 %rd_stride, %r_NK;",
        "    shl.b64 %rd_stride, %rd_stride, 2;",
        "    mov.f32 %f_acc, 0f00000000;",
        "    mov.u32 %r_s, 0;",
        "LOOP_S:",
        "    setp.lt.u32 %p_lp, %r_s, %r_S;",
        "    @!%p_lp bra STORE;",
        "    ld.global.f32 %f_v, [%rd_ptr];",
        "    add.f32 %f_acc, %f_acc, %f_v;",
        "    add.u64 %rd_ptr, %rd_ptr, %rd_stride;",
        "    add.u32 %r_s, %r_s, 1;",
        "    bra LOOP_S;",
        "STORE:",
        "    add.u64 %rd_ptr, %rd_dw, %rd_off;",
        "    st.global.f32 [%rd_ptr], %f_acc;",
        "DONE:",
        "    griddepcontrol.launch_dependents;",
        "    ret;",
        "}",
        "",
    ]
    return kname, "\n".join(lines)


def _choose_fp32_dw_split_m(m_dim: int, n_dim: int, k_dim: int) -> int:
    tiles_nk = ((n_dim + 63) // 64) * ((k_dim + 63) // 64)
    if m_dim <= 128 or tiles_nk >= 256:
        return 1
    desired = max(1, 256 // max(1, tiles_nk))
    max_by_m = max(1, (m_dim + 127) // 128)
    return min(32, desired, max_by_m)


def fp32_linear_fwd_gpu(
    x: Any,
    w_f32: Any,
    y: Any,
    *,
    stream: Any = None,
    target: str | None = None,
) -> None:
    m_dim, k_dim = int(x.shape[0]), int(x.shape[1])
    n_dim = int(w_f32.shape[0])
    if m_dim <= 0 or n_dim <= 0:
        return
    if _check_dt(w_f32, "w_f32") != "float32":
        raise TypeError(f"fp32_linear_fwd_gpu requires float32 w_f32, got {dtype_name(w_f32)!r}")
    tgt = str(resolve_target(target))
    xdt = _check_dt(x, "x")
    odt = _check_dt(y, "y")
    kname, ptx = fp32_linear_fwd_ptx(tgt, x_dtype=xdt, out_dtype=odt)
    nk = _load_kernel(("fp32_lin_fwd", xdt, odt), kname, ptx, tgt)
    nk.launch(
        grid=((n_dim + 63) // 64, (m_dim + 63) // 64, 1),
        block=(256, 1, 1),
        args=[x, w_f32, y, ("u32", m_dim), ("u32", n_dim), ("u32", k_dim)],
        stream=resolve_stream(ref=x, stream=stream),
        pdl=True,
    )


def fp32_linear_bwd_dx_gpu(
    dy: Any,
    w_f32: Any,
    dx: Any,
    *,
    stream: Any = None,
    target: str | None = None,
) -> None:
    m_dim, n_dim = int(dy.shape[0]), int(dy.shape[1])
    k_dim = int(w_f32.shape[1])
    if m_dim <= 0 or k_dim <= 0:
        return
    if _check_dt(w_f32, "w_f32") != "float32":
        raise TypeError(f"fp32_linear_bwd_dx_gpu requires float32 w_f32, got {dtype_name(w_f32)!r}")
    tgt = str(resolve_target(target))
    dydt = _check_dt(dy, "dy")
    dxdt = _check_dt(dx, "dx")
    kname, ptx = fp32_linear_bwd_dx_ptx(tgt, dy_dtype=dydt, dx_dtype=dxdt)
    nk = _load_kernel(("fp32_lin_bwd_dx", dydt, dxdt), kname, ptx, tgt)
    nk.launch(
        grid=((k_dim + 63) // 64, (m_dim + 63) // 64, 1),
        block=(256, 1, 1),
        args=[dy, w_f32, dx, ("u32", m_dim), ("u32", n_dim), ("u32", k_dim)],
        stream=resolve_stream(ref=dy, stream=stream),
        pdl=True,
    )


def fp32_linear_bwd_dw_gpu(
    dy: Any,
    x: Any,
    dw: Any,
    *,
    workspace: Any | None = None,
    split_m: int | None = None,
    stream: Any = None,
    target: str | None = None,
) -> None:
    m_dim, n_dim = int(dy.shape[0]), int(dy.shape[1])
    k_dim = int(x.shape[1])
    if n_dim <= 0 or k_dim <= 0:
        return
    if _check_dt(dw, "dw") != "float32":
        raise TypeError(f"fp32_linear_bwd_dw_gpu requires float32 dw, got {dtype_name(dw)!r}")
    tgt = str(resolve_target(target))
    dydt = _check_dt(dy, "dy")
    xdt = _check_dt(x, "x")
    s_eff = _choose_fp32_dw_split_m(m_dim, n_dim, k_dim) if split_m is None else max(1, int(split_m))
    chunk_m = max(1, (m_dim + s_eff - 1) // s_eff)
    st = resolve_stream(ref=dy, stream=stream)

    kname_p, ptx_p = fp32_linear_bwd_dw_part_ptx(tgt, dy_dtype=dydt, x_dtype=xdt)
    nk_p = _load_kernel(("fp32_lin_bwd_dw_part", dydt, xdt), kname_p, ptx_p, tgt)
    if s_eff == 1:
        nk_p.launch(
            grid=((k_dim + 63) // 64, (n_dim + 63) // 64, 1),
            block=(256, 1, 1),
            args=[dy, x, dw, ("u32", m_dim), ("u32", n_dim), ("u32", k_dim), ("u32", chunk_m)],
            stream=st,
            pdl=True,
        )
        return

    if workspace is None:
        import sleek

        part = sleek.empty(s_eff, n_dim, k_dim, dtype=sleek.float32, device="cuda")
    else:
        part = workspace
    nk_p.launch(
        grid=((k_dim + 63) // 64, (n_dim + 63) // 64, s_eff),
        block=(256, 1, 1),
        args=[dy, x, part, ("u32", m_dim), ("u32", n_dim), ("u32", k_dim), ("u32", chunk_m)],
        stream=st,
        pdl=True,
    )
    kname_r, ptx_r = fp32_linear_bwd_dw_reduce_ptx(tgt)
    nk_r = _load_kernel(("fp32_lin_bwd_dw_reduce",), kname_r, ptx_r, tgt)
    nk_tot = n_dim * k_dim
    nk_r.launch(
        grid=((nk_tot + 255) // 256, 1, 1),
        block=(256, 1, 1),
        args=[part, dw, ("u32", nk_tot), ("u32", s_eff)],
        stream=st,
        pdl=True,
    )


def fp32_linear_bf16_io(
    x: ag.Var,
    w_f32: ag.Var,
    *,
    out_dtype: str | None = None,
) -> ag.Var:
    """Exact Cartesia FP32 linear ``y = x @ w_f32.T`` with BF16/FP32 IO & FP32 weights.

    Pure-PTX 64x64x16 SMEM-tiled ``fma.rn.f32`` forward/backward (0 B spills, PDL-enabled,
    deterministic Split-M ``dW`` reduction, ``supports_bf16_act_grads=True``, ``CUDAGraph``-safe).
    """
    if x.ndim != 2 or w_f32.ndim != 2:
        raise ValueError(f"fp32_linear_bf16_io expects 2-D x:[M, K] and w:[N, K], got {x.shape} and {w_f32.shape}")
    m_dim, k_dim = int(x.shape[0]), int(x.shape[1])
    n_dim, wk_dim = int(w_f32.shape[0]), int(w_f32.shape[1])
    if k_dim != wk_dim:
        raise ValueError(f"fp32_linear_bf16_io K mismatch: x={x.shape}, w={w_f32.shape}")
    if str(w_f32.dtype) != "float32":
        raise TypeError(f"fp32_linear_bf16_io requires float32 weight w_f32, got {w_f32.dtype!r}")
    odt = str(x.dtype) if out_dtype is None else str(out_dtype)
    if odt not in _FP32_OR_BF16:
        raise TypeError(f"fp32_linear_bf16_io unsupported out_dtype={odt!r}")

    xn, wn = x.name, w_f32.name
    split_m = _choose_fp32_dw_split_m(m_dim, n_dim, k_dim)
    gpu_state: dict[str, Any] = {}

    def _fwd_np(ctx: dict[str, np.ndarray], outs: tuple[str, ...]) -> None:
        xv = ctx[xn].astype(np.float64)
        wv = ctx[wn].astype(np.float64)
        ctx[outs[0]][...] = (xv @ wv.T).astype(ctx[outs[0]].dtype)

    def _bwd_np(
        ctx: dict[str, np.ndarray],
        douts: tuple[str, ...],
        dins: tuple[str | None, ...],
    ) -> None:
        dy = ctx[douts[0]].astype(np.float64)
        if dins[0] is not None:
            wv = ctx[wn].astype(np.float64)
            ctx[dins[0]][...] = (dy @ wv).astype(ctx[dins[0]].dtype)
        if dins[1] is not None:
            xv = ctx[xn].astype(np.float64)
            ctx[dins[1]][...] = (dy.T @ xv).astype(ctx[dins[1]].dtype)

    def _fwd_gpu(ctx: dict[str, Any], ins: tuple[str, ...], outs: tuple[str, ...]) -> None:
        fp32_linear_fwd_gpu(ctx[ins[0]], ctx[ins[1]], ctx[outs[0]])

    def _bwd_gpu(
        ctx: dict[str, Any],
        ins: tuple[str, ...],
        _outs: tuple[str, ...],
        douts: tuple[str, ...],
        dins: tuple[str | None, ...],
    ) -> None:
        if dins[0] is not None:
            fp32_linear_bwd_dx_gpu(ctx[douts[0]], ctx[ins[1]], ctx[dins[0]])
        if dins[1] is not None:
            part = None
            if split_m > 1:
                part = gpu_state.get("dw_part")
                if part is None:
                    import sleek

                    part = sleek.empty(split_m, n_dim, k_dim, dtype=sleek.float32, device="cuda")
                    gpu_state["dw_part"] = part
            fp32_linear_bwd_dw_gpu(ctx[douts[0]], ctx[ins[0]], ctx[dins[1]], workspace=part, split_m=split_m)

    (y_v,) = ag.custom_vjp(
        "hnet_fp32_linear_bf16_io",
        inputs=(x, w_f32),
        out_specs=(("fp32_lin_y", (m_dim, n_dim), odt),),
        fwd_numpy=_fwd_np,
        bwd_numpy=_bwd_np,
        fwd_gpu=_fwd_gpu,
        bwd_gpu=_bwd_gpu,
        saved_input_indices=(0, 1),
        deterministic=True,
        **_custom_vjp_bf16_kw(),
    )
    return y_v


def compile_all_hnet_ptx_helpers(
    targets: tuple[str, ...] = BLACKWELL_TARGETS,
) -> dict[str, dict[str, dict[str, int]]]:
    """Offline CPU-only preflight compiling every H-Net PTX helper across all 4 Blackwell targets.

    Enforces ``allow_spill=False, lint=True`` (``0 B`` local-memory stack spills, ``0`` fence-lint
    errors) without touching any GPU.
    """
    report: dict[str, dict[str, dict[str, int]]] = {}
    for tgt in targets:
        tgt_rep: dict[str, dict[str, int]] = {}
        emitters: list[tuple[str, str]] = [
            split_channels_3_ptx(tgt, in_dtype="bfloat16", out_dtype="bfloat16"),
            split_channels_3_ptx(tgt, in_dtype="bfloat16", out_dtype="bfloat16", vec=4),
            split_channels_3_ptx(tgt, in_dtype="bfloat16", out_dtype="bfloat16", vec=1),
            split_channels_3_ptx(tgt, in_dtype="float32", out_dtype="float32"),
            split_channels_3_ptx(tgt, in_dtype="float32", out_dtype="float32", vec=1),
            concat_channels_3_ptx(tgt, in_dtype="float32", out_dtype="float32"),
            concat_channels_3_ptx(tgt, in_dtype="float32", out_dtype="float32", vec=1),
            concat_channels_3_ptx(tgt, in_dtype="bfloat16", out_dtype="bfloat16"),
            concat_channels_3_ptx(tgt, in_dtype="bfloat16", out_dtype="bfloat16", vec=4),
            concat_channels_3_ptx(tgt, in_dtype="bfloat16", out_dtype="bfloat16", vec=1),
            concat_channels_3_ptx(tgt, in_dtype="float32", out_dtype="bfloat16"),
            concat_channels_3_ptx(tgt, in_dtype="bfloat16", out_dtype="float32"),
            doc_id_to_masks_ptx(tgt),
            router_prob_fwd_ptx(tgt, cos_dtype="bfloat16"),
            router_prob_fwd_ptx(tgt, cos_dtype="float32"),
            router_prob_bwd_ptx(tgt, dcos_dtype="float32"),
            threshold_boundary_ptx(tgt),
            selected_confidence_fwd_ptx(tgt),
            selected_confidence_bwd_ptx(tgt),
            ste_modulate_fwd_ptx(tgt, z_dtype="bfloat16", multiply_c=False),
            ste_modulate_fwd_ptx(tgt, z_dtype="bfloat16", multiply_c=True),
            ste_modulate_bwd_ptx(tgt, z_dtype="bfloat16", dy_dtype="float32", dz_dtype="float32", multiply_c=False),
            ste_modulate_bwd_ptx(tgt, z_dtype="bfloat16", dy_dtype="float32", dz_dtype="float32", multiply_c=True),
            ratio_loss_fwd_ptx(tgt),
            ratio_loss_bwd_ptx(tgt),
            decode_router_step_ptx(tgt, qk_dtype="bfloat16"),
            decode_router_step_ptx(tgt, qk_dtype="float32"),
            decode_rms_norm_ptx(tgt, dtype="bfloat16"),
            decode_res_add_ptx(tgt, a_dtype="bfloat16", b_dtype="float32", out_dtype="bfloat16"),
            decode_linear_ptx(tgt, x_dtype="bfloat16", w_dtype="bfloat16", out_dtype="bfloat16"),
            decode_linear_ptx(tgt, x_dtype="bfloat16", w_dtype="bfloat16", out_dtype="float32"),
            decode_pad_slice_ptx(tgt, dtype="bfloat16"),
            cast_tensor_ptx(tgt, src_dtype="float32", dst_dtype="bfloat16"),
            cast_tensor_ptx(tgt, src_dtype="bfloat16", dst_dtype="float32"),
            pad_channels_learned_fwd_ptx(tgt, x_dtype="bfloat16", pad_dtype="bfloat16", out_dtype="bfloat16"),
            pad_channels_learned_fwd_ptx(tgt, x_dtype="float32", pad_dtype="float32", out_dtype="float32"),
            pad_channels_learned_bwd_dx_ptx(tgt, dy_dtype="bfloat16", dx_dtype="bfloat16"),
            pad_channels_learned_bwd_dx_ptx(tgt, dy_dtype="float32", dx_dtype="float32"),
            pad_channels_learned_bwd_dpad_ptx(tgt, dy_dtype="bfloat16", dpad_dtype="float32"),
            pad_channels_learned_bwd_dpad_ptx(tgt, dy_dtype="float32", dpad_dtype="float32"),
            fp32_linear_fwd_ptx(tgt, x_dtype="bfloat16", out_dtype="bfloat16"),
            fp32_linear_fwd_ptx(tgt, x_dtype="bfloat16", out_dtype="float32"),
            fp32_linear_fwd_ptx(tgt, x_dtype="float32", out_dtype="float32"),
            fp32_linear_bwd_dx_ptx(tgt, dy_dtype="bfloat16", dx_dtype="bfloat16"),
            fp32_linear_bwd_dx_ptx(tgt, dy_dtype="float32", dx_dtype="bfloat16"),
            fp32_linear_bwd_dx_ptx(tgt, dy_dtype="float32", dx_dtype="float32"),
            fp32_linear_bwd_dw_part_ptx(tgt, dy_dtype="bfloat16", x_dtype="bfloat16"),
            fp32_linear_bwd_dw_part_ptx(tgt, dy_dtype="float32", x_dtype="bfloat16"),
            fp32_linear_bwd_dw_part_ptx(tgt, dy_dtype="float32", x_dtype="float32"),
            fp32_linear_bwd_dw_reduce_ptx(tgt),
        ]
        for kname, ptx_src in emitters:
            _cubin, info = compile_ptx_to_cubin(ptx_src, target=tgt, allow_spill=False, lint=True)
            if int(info.get("stack_bytes", 0)) != 0:
                raise RuntimeError(f"PTX helper {kname} on {tgt} spilled {info['stack_bytes']} B!")
            tgt_rep[kname] = dict(info)
        report[tgt] = tgt_rep
    return report
