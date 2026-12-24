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

from typing import Any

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
        ]
        for kname, ptx_src in emitters:
            _cubin, info = compile_ptx_to_cubin(ptx_src, target=tgt, allow_spill=False, lint=True)
            if int(info.get("stack_bytes", 0)) != 0:
                raise RuntimeError(f"PTX helper {kname} on {tgt} spilled {info['stack_bytes']} B!")
            tgt_rep[kname] = dict(info)
        report[tgt] = tgt_rep
    return report
