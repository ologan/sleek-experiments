# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Zero-PyTorch Blackwell Mamba-2 Block (Training on ``sleek.autograd`` + O(1) Recurrent Decode).

Implements the exact Mamba-2 SSD block strictly on public Sleek APIs (zero PyTorch, zero
private ``sleek._*`` imports):

  - **Training (``mamba2_block_forward``)**:
    ``Pre-RMSNorm -> in_proj (or split in_proj_zxbc + dt_proj) -> (z, xBC, dt)``
    ``-> ag.causal_conv1d(..., silu=True, doc_id=doc_id) -> split (x, B, C)``
    ``-> ag.mamba2_ssd_chunk_scan(..., z=z, D=D, dt_bias=dt_bias, dt_softplus=True)``
    (with optional exact ``doc_id`` state-reset across packed document boundaries)
    ``-> out_proj + residual`` (with optional 2-D ``[B*T, D]`` residual stream so
    ``sleek.autograd``'s ``fuse_add_rms_norm`` triggers across consecutive layers, and
    optional MXFP8 byte-stage projections via public ``sleek.dsl`` ``MX8``).
  - **CPU Float64 Reference & Decode (``mamba2_block_prefill_numpy``, ``mamba2_block_step_numpy``)**:
    Exact sequential float64 oracle proving prefill == O(1) recurrent decode to ``< 1e-12``.
  - **GPU O(1) Recurrent Decode (``Mamba2State``, ``Mamba2StepWorkspace``, ``mamba2_block_step_gpu``)**:
    Zero-allocation, ``CUDAGraph``-capturable decode step built directly on
    ``sleek.ssm.causal_conv1d_step`` and ``sleek.ssm.mamba2_ssd_step``.
"""
from __future__ import annotations

import inspect
import math
import struct
from dataclasses import dataclass
from typing import Any

import numpy as np
import sleek.autograd as ag
from config import HNetMamba2Config
from ptx_helpers import (
    cast_tensor_gpu,
    concat_channels_3_gpu,
    decode_linear_gpu,
    decode_res_add_gpu,
    decode_rms_norm_gpu,
    split_channels_3_gpu,
)
from sleek.ptx import (
    NativeKernel,
    compile_ptx_to_cubin,
    dtype_name,
    emit_cta_reduce_sum_256,
    emit_ld_elem,
    emit_st_elem,
    emit_warp_reduce_sum,
    get_native_kernel,
    resolve_stream,
    resolve_target,
)
from sleek.ssm import (
    causal_conv1d_reference_f64,
    causal_conv1d_step,
    causal_conv1d_step_reference_f64,
    mamba2_ssd_reference_f64,
    mamba2_ssd_step,
)

__all__ = [
    "BLACKWELL_TARGETS",
    "DEFAULT_SSD_RESET_DECAY",
    "Mamba2State",
    "Mamba2StepWorkspace",
    "compile_all_mamba2_v3_ptx",
    "concat_channels_2_gpu",
    "concat_channels_2_ptx",
    "mamba2_block_forward",
    "mamba2_block_prefill_numpy",
    "mamba2_block_step_gpu",
    "mamba2_block_step_numpy",
    "mamba2_init_params",
    "mamba2_param_specs",
    "mamba2_param_wd_scales",
    "mxfp8_linear",
    "mxfp8_linear_programs",
    "mxfp8_quantize_dequantize_numpy",
    "split_channels_2",
    "split_channels_2_gpu",
    "split_channels_2_ptx",
    "split_channels_3",
]

BLACKWELL_TARGETS: tuple[str, ...] = ("sm_120a", "sm_100f", "sm_103f", "sm_107f")
DEFAULT_SSD_RESET_DECAY: float = 50.0
_FP32_OR_BF16 = ("float32", "bfloat16")
_FWD_MAX_BT_CTAS: int = 512
_BWD_PART_MAX_CTAS: int = 256


def _custom_vjp_bf16_kw() -> dict[str, Any]:
    """Safely enable ``supports_bf16_act_grads=True`` when supported by ``ag.custom_vjp``."""
    if "supports_bf16_act_grads" in inspect.signature(ag.custom_vjp).parameters:
        return {"supports_bf16_act_grads": True}
    return {}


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
    in_b = 4 if idt == "float32" else 2
    out_b = 4 if odt == "float32" else 2
    if idt == "bfloat16" and odt == "bfloat16":
        if all((d & 7) == 0 for d in dims) and all(_tensor_ptr_aligned(t, 16) for t in tensors):
            return 8
        if all((d & 3) == 0 for d in dims) and all(_tensor_ptr_aligned(t, 8) for t in tensors):
            return 4
        return 1
    if all((d & 3) == 0 for d in dims):
        req_in = 4 * in_b
        req_out = 4 * out_b
        # tensors[0] is src or i0..; check every tensor against max(req_in, req_out) or exact
        # Conservatively align FP32 to 16B and BF16 to 8B via dtype_name
        ok = True
        for t in tensors:
            if t is None:
                continue
            dt = dtype_name(t)
            need = 16 if dt == "float32" else 8
            if not _tensor_ptr_aligned(t, need):
                ok = False
                break
        if ok and req_in in (8, 16) and req_out in (8, 16):
            return 4
    return 1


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


def _check_dt(x: Any, name: str) -> str:
    norm = dtype_name(x)
    if norm not in _FP32_OR_BF16:
        raise TypeError(f"{name} must be float32 or bfloat16, got {norm!r}")
    return norm


def _f32_hex(val: float) -> str:
    bits = struct.unpack("<I", struct.pack("<f", float(val)))[0]
    return f"0f{bits:08X}"


def _load_m2_kernel(key: tuple[Any, ...], kname: str, ptx_src: str, target: str) -> NativeKernel:
    def _compile() -> bytes:
        cubin, _ = compile_ptx_to_cubin(ptx_src, target=target, allow_spill=False, lint=True)
        return cubin

    return get_native_kernel("hnet_mamba2_v3", (*key, target), kname, _compile)


# ---------------------------------------------------------------------------
# Parameter Specs, Initialization & Weight-Decay Masks
# ---------------------------------------------------------------------------


def mamba2_param_specs(
    cfg: HNetMamba2Config,
    *,
    prefix: str = "",
    dtype: str = "bfloat16",
    split_dt_proj: bool = False,
) -> dict[str, tuple[tuple[int, ...], str]]:
    """Symbolic ``{param_name: (shape, dtype)}`` specs for one Mamba-2 block (0 bytes allocated).

    ``A_log``, ``D``, and ``dt_bias`` are always kept in ``float32`` to match GPU Blackwell
    ``mamba2_ssd_chunk_scan`` / ``mamba2_ssd_step`` precision contracts.

    When ``split_dt_proj=True``, splits ``in_proj`` into ``in_proj_zxbc`` of shape
    ``(d_inner + d_conv_ch, d_model)`` (exact multiple of 32 for MXFP8 on Blackwell!) and
    ``dt_proj`` of shape ``(nheads, d_model)`` (always BF16/FP32).
    """
    p = str(prefix)
    dt = str(dtype)
    d = int(cfg.d_model)
    d_inner = cfg.d_inner
    d_conv_ch = cfg.d_conv_ch
    d_in_proj = cfg.d_in_proj
    h = cfg.nheads
    k = int(cfg.d_conv)
    specs: dict[str, tuple[tuple[int, ...], str]] = {f"{p}norm_w": ((d,), dt)}
    if split_dt_proj:
        specs[f"{p}in_proj_zxbc"] = ((d_inner + d_conv_ch, d), dt)
        specs[f"{p}dt_proj"] = ((h, d), dt)
    else:
        specs[f"{p}in_proj"] = ((d_in_proj, d), dt)
    specs.update(
        {
            f"{p}conv_w": ((d_conv_ch, k), dt),
            f"{p}conv_b": ((d_conv_ch,), dt),
            f"{p}A_log": ((h,), "float32"),
            f"{p}D": ((h,), "float32"),
            f"{p}dt_bias": ((h,), "float32"),
            f"{p}out_proj": ((d, d_inner), dt),
        }
    )
    return specs


def _truncated_normal(rng: np.random.Generator, shape: tuple[int, ...], std: float) -> np.ndarray:
    arr = rng.normal(loc=0.0, scale=float(std), size=shape)
    bound = 2.0 * float(std)
    return np.clip(arr, -bound, bound).astype(np.float32)


def mamba2_init_params(
    cfg: HNetMamba2Config,
    *,
    prefix: str = "",
    seed: int = 0,
    split_dt_proj: bool = False,
) -> dict[str, np.ndarray]:
    """Deterministically initialize FP32 NumPy parameters for one Mamba-2 block.

    When ``split_dt_proj=True``, slices the exact same truncated-normal draw used for ``in_proj``
    into ``in_proj_zxbc`` and ``dt_proj`` so split vs fused initializations are weight-identical!
    """
    rng = np.random.default_rng(int(seed))
    p = str(prefix)
    d = int(cfg.d_model)
    d_inner = cfg.d_inner
    d_conv_ch = cfg.d_conv_ch
    d_in_proj = cfg.d_in_proj
    h = cfg.nheads
    k = int(cfg.d_conv)

    # Log-uniform dt in [dt_min, dt_max], mapped via inverse softplus: x = dt + log(1 - exp(-dt))
    log_dt = rng.uniform(math.log(cfg.dt_min), math.log(cfg.dt_max), size=(h,))
    dt_init = np.maximum(np.exp(log_dt), float(cfg.dt_init_floor))
    dt_bias = (dt_init + np.log(-np.expm1(-dt_init))).astype(np.float32)

    a_lo, a_hi = float(cfg.a_init_range[0]), float(cfg.a_init_range[1])
    a_vals = rng.uniform(a_lo, a_hi, size=(h,))
    a_log = np.log(a_vals).astype(np.float32)

    conv_bound = 1.0 / math.sqrt(float(k))
    conv_w = rng.uniform(-conv_bound, conv_bound, size=(d_conv_ch, k)).astype(np.float32)

    full_in = _truncated_normal(rng, (d_in_proj, d), cfg.init_std)
    out_w = _truncated_normal(rng, (d, d_inner), cfg.init_std)

    params: dict[str, np.ndarray] = {f"{p}norm_w": np.ones((d,), dtype=np.float32)}
    if split_dt_proj:
        d_zxbc = d_inner + d_conv_ch
        params[f"{p}in_proj_zxbc"] = np.ascontiguousarray(full_in[:d_zxbc], dtype=np.float32)
        params[f"{p}dt_proj"] = np.ascontiguousarray(full_in[d_zxbc:], dtype=np.float32)
    else:
        params[f"{p}in_proj"] = full_in
    params.update(
        {
            f"{p}conv_w": conv_w,
            f"{p}conv_b": np.zeros((d_conv_ch,), dtype=np.float32),
            f"{p}A_log": a_log,
            f"{p}D": np.ones((h,), dtype=np.float32),
            f"{p}dt_bias": dt_bias,
            f"{p}out_proj": out_w,
        }
    )
    return params


def mamba2_param_wd_scales(
    cfg: HNetMamba2Config,
    *,
    prefix: str = "",
    split_dt_proj: bool = False,
) -> dict[str, float]:
    """Per-parameter weight-decay multipliers (0 WD on norms, ``A_log``, ``D``, ``dt_bias``, conv bias)."""
    _ = cfg
    p = str(prefix)
    scales: dict[str, float] = {f"{p}norm_w": 0.0}
    if split_dt_proj:
        scales[f"{p}in_proj_zxbc"] = 1.0
        scales[f"{p}dt_proj"] = 1.0
    else:
        scales[f"{p}in_proj"] = 1.0
    scales.update(
        {
            f"{p}conv_w": 1.0,
            f"{p}conv_b": 0.0,
            f"{p}A_log": 0.0,
            f"{p}D": 0.0,
            f"{p}dt_bias": 0.0,
            f"{p}out_proj": 1.0,
        }
    )
    return scales


# ---------------------------------------------------------------------------
# Differentiable 2-Way & 3-Way Last-Axis Channel Splits (CPU + Pure-PTX GPU)
# ---------------------------------------------------------------------------


def _emit_vec_copy_body(idt: str, odt: str, vec: int) -> list[str]:
    """Emit vectorized or scalar load+store body for ``vec`` elements from ``%rd_sptr`` to ``%rd_dptr``."""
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


def split_channels_2_ptx(
    target: str,
    *,
    in_dtype: str = "bfloat16",
    out_dtype: str | None = None,
    vec: int | None = None,
) -> tuple[str, str]:
    """Emit vectorized PDL zero-spill ``[M, d0+d1] -> ([M, d0], [M, d1])`` kernel (8 warps = 8 rows/CTA)."""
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
    kname = f"m2v3_split2_{idt}_{odt}{suffix}"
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
        "    .param .u32 p_M,",
        "    .param .u32 p_v0,",
        "    .param .u32 p_v1",
        ")",
        ".maxntid 256, 1, 1",
        "{",
        "    .reg .pred %p_oob, %p_lp;",
        "    .reg .u32 %r_bx, %r_tid, %r_warp, %r_lane, %r_row, %r_M, %r_v0, %r_v1, %r_vtot, %r_k;",
        "    .reg .u64 %rd_src, %rd_dst, %rd_srow, %rd_sptr, %rd_dptr, %rd_off, %rd_lane_in, %rd_lane_out;",
        *(["    .reg .b32 %r_b0, %r_b1, %r_b2, %r_b3;"] if need_rvec else []),
        *(["    .reg .f32 %f_v0, %f_v1, %f_v2, %f_v3;"] if need_fvec else []),
        *(["    .reg .b16 %h0, %h1;"] if need_h16 else []),
        "",
        "    ld.param.u32 %r_M, [p_M];",
        "    ld.param.u32 %r_v0, [p_v0];",
        "    ld.param.u32 %r_v1, [p_v1];",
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
        "    add.u32 %r_vtot, %r_v0, %r_v1;",
        "    mul.wide.u32 %rd_off, %r_row, %r_vtot;",
        f"    shl.b64 %rd_off, %rd_off, {in_vsh};",
        "    add.u64 %rd_srow, %rd_src, %rd_off;",
        "    cvt.u64.u32 %rd_lane_in, %r_lane;",
        f"    shl.b64 %rd_lane_in, %rd_lane_in, {in_vsh};",
        "    cvt.u64.u32 %rd_lane_out, %r_lane;",
        f"    shl.b64 %rd_lane_out, %rd_lane_out, {out_vsh};",
        "",
        "    // Slice 0: src[row, 0:v0] -> o0[row, 0:v0]",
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
        "    // Slice 1: src[row, v0:v0+v1] -> o1[row, 0:v1]",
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
        "    @!%p_lp bra DONE;",
        *copy_body,
        f"    add.u64 %rd_sptr, %rd_sptr, {in_stride};",
        f"    add.u64 %rd_dptr, %rd_dptr, {out_stride};",
        "    add.u32 %r_k, %r_k, 32;",
        "    bra LOOP_1;",
        "DONE:",
        "    griddepcontrol.launch_dependents;",
        "    ret;",
        "}",
        "",
    ]
    return kname, "\n".join(lines)


def concat_channels_2_ptx(
    target: str,
    *,
    in_dtype: str = "float32",
    out_dtype: str | None = None,
    vec: int | None = None,
) -> tuple[str, str]:
    """Emit vectorized PDL zero-spill backward adjoint ``([M, d0], [M, d1]) -> [M, d0+d1]``."""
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
    kname = f"m2v3_concat2_{idt}_{odt}{suffix}"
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
        "    .param .u64 p_dst,",
        "    .param .u32 p_M,",
        "    .param .u32 p_v0,",
        "    .param .u32 p_v1",
        ")",
        ".maxntid 256, 1, 1",
        "{",
        "    .reg .pred %p_oob, %p_lp, %p_null;",
        "    .reg .u32 %r_bx, %r_tid, %r_warp, %r_lane, %r_row, %r_M, %r_v0, %r_v1, %r_vtot, %r_k;",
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
        "    add.u32 %r_vtot, %r_v0, %r_v1;",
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
        "    @!%p_lp bra DONE;",
        *copy_body,
        f"    add.u64 %rd_sptr, %rd_sptr, {in_stride};",
        f"    add.u64 %rd_dptr, %rd_dptr, {out_stride};",
        "    add.u32 %r_k, %r_k, 32;",
        "    bra LOOP_1;",
        "ZERO_1:",
        "    setp.lt.u32 %p_lp, %r_k, %r_v1;",
        "    @!%p_lp bra DONE;",
        *zero_body,
        f"    add.u64 %rd_dptr, %rd_dptr, {out_stride};",
        "    add.u32 %r_k, %r_k, 32;",
        "    bra ZERO_1;",
        "DONE:",
        "    griddepcontrol.launch_dependents;",
        "    ret;",
        "}",
        "",
    ]
    return kname, "\n".join(lines)


def split_channels_2_gpu(
    src: Any,
    o0: Any,
    o1: Any,
    d0: int,
    d1: int,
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
    c0, c1 = int(d0), int(d1)
    vec = _choose_copy_vec(idt, odt, (c0, c1), (src, o0, o1))
    kname, ptx = split_channels_2_ptx(tgt, in_dtype=idt, out_dtype=odt, vec=vec)
    nk = _load_m2_kernel(("split2_v2", idt, odt, vec), kname, ptx, tgt)
    nk.launch(
        grid=((rows + 7) // 8, 1, 1),
        block=(256, 1, 1),
        args=[src, o0, o1, ("u32", rows), ("u32", c0 // vec), ("u32", c1 // vec)],
        stream=resolve_stream(ref=src, stream=stream),
        pdl=True,
    )


def concat_channels_2_gpu(
    i0: Any | None,
    i1: Any | None,
    dst: Any,
    d0: int,
    d1: int,
    *,
    stream: Any = None,
    target: str | None = None,
) -> None:
    rows = int(dst.shape[0])
    if rows <= 0:
        return
    tgt = str(resolve_target(target))
    ref_in = i0 if i0 is not None else (i1 if i1 is not None else dst)
    idt = _check_dt(ref_in, "in")
    odt = _check_dt(dst, "dst")
    c0, c1 = int(d0), int(d1)
    vec = _choose_copy_vec(idt, odt, (c0, c1), (i0, i1, dst))
    kname, ptx = concat_channels_2_ptx(tgt, in_dtype=idt, out_dtype=odt, vec=vec)
    nk = _load_m2_kernel(("concat2_v2", idt, odt, vec), kname, ptx, tgt)
    null = ("u64", 0)
    nk.launch(
        grid=((rows + 7) // 8, 1, 1),
        block=(256, 1, 1),
        args=[
            i0 if i0 is not None else null,
            i1 if i1 is not None else null,
            dst,
            ("u32", rows),
            ("u32", c0 // vec),
            ("u32", c1 // vec),
        ],
        stream=resolve_stream(ref=dst, stream=stream),
        pdl=True,
    )


def split_channels_2(x: ag.Var, d0: int, d1: int) -> tuple[ag.Var, ag.Var]:
    """Split 2-D ``[M, d0 + d1]`` into ``([M, d0], [M, d1])`` with exact concat backward."""
    if x.ndim != 2:
        raise ValueError(f"split_channels_2 expects 2-D [M, D], got {x.shape}")
    m_dim, d_tot = int(x.shape[0]), int(x.shape[1])
    c0, c1 = int(d0), int(d1)
    if c0 <= 0 or c1 <= 0 or (c0 + c1) != d_tot:
        raise ValueError(f"split_channels_2: invalid split ({c0}, {c1}) for width {d_tot}")

    xn = x.name
    dt = x.dtype
    out_names_box: list[tuple[str, str]] = []

    def _fwd_np(ctx: dict[str, np.ndarray], outs: tuple[str, ...]) -> None:
        xv = ctx[xn]
        ctx[outs[0]][...] = xv[:, :c0].astype(ctx[outs[0]].dtype, copy=False)
        ctx[outs[1]][...] = xv[:, c0:].astype(ctx[outs[1]].dtype, copy=False)

    def _bwd_np(
        ctx: dict[str, np.ndarray],
        douts: tuple[str, ...],
        dins: tuple[str | None, ...],
    ) -> None:
        if dins[0] is None:
            return
        o0, o1 = out_names_box[0]
        dst = ctx[dins[0]]
        dst.fill(0.0)
        if f"d_{o0}" in douts:
            dst[:, :c0] = ctx[f"d_{o0}"].astype(dst.dtype, copy=False)
        if f"d_{o1}" in douts:
            dst[:, c0:] = ctx[f"d_{o1}"].astype(dst.dtype, copy=False)

    def _fwd_gpu(ctx: dict[str, Any], ins: tuple[str, ...], outs: tuple[str, ...]) -> None:
        split_channels_2_gpu(ctx[ins[0]], ctx[outs[0]], ctx[outs[1]], c0, c1)

    def _bwd_gpu(
        ctx: dict[str, Any],
        _ins: tuple[str, ...],
        outs: tuple[str, ...],
        douts: tuple[str, ...],
        dins: tuple[str | None, ...],
    ) -> None:
        if dins[0] is None:
            return
        dout_set = set(douts)
        g0 = ctx[f"d_{outs[0]}"] if f"d_{outs[0]}" in dout_set else None
        g1 = ctx[f"d_{outs[1]}"] if f"d_{outs[1]}" in dout_set else None
        concat_channels_2_gpu(g0, g1, ctx[dins[0]], c0, c1)

    o0_v, o1_v = ag.custom_vjp(
        "mamba2_split2",
        inputs=(x,),
        out_specs=(("sp2_0", (m_dim, c0), dt), ("sp2_1", (m_dim, c1), dt)),
        fwd_numpy=_fwd_np,
        bwd_numpy=_bwd_np,
        fwd_gpu=_fwd_gpu,
        bwd_gpu=_bwd_gpu,
        saved_input_indices=(),
        deterministic=True,
        **_custom_vjp_bf16_kw(),
    )
    out_names_box.append((o0_v.name, o1_v.name))
    return o0_v, o1_v


def split_channels_3(x: ag.Var, d0: int, d1: int, d2: int) -> tuple[ag.Var, ag.Var, ag.Var]:
    """Split 2-D ``[M, d0 + d1 + d2]`` into ``([M, d0], [M, d1], [M, d2])`` with exact concat backward."""
    if x.ndim != 2:
        raise ValueError(f"split_channels_3 expects 2-D [M, D], got {x.shape}")
    m_dim, d_tot = int(x.shape[0]), int(x.shape[1])
    c0, c1, c2 = int(d0), int(d1), int(d2)
    if c0 <= 0 or c1 <= 0 or c2 <= 0 or (c0 + c1 + c2) != d_tot:
        raise ValueError(f"split_channels_3: invalid split ({c0}, {c1}, {c2}) for width {d_tot}")

    xn = x.name
    dt = x.dtype
    s01 = c0 + c1
    out_names_box: list[tuple[str, str, str]] = []

    def _fwd_np(ctx: dict[str, np.ndarray], outs: tuple[str, ...]) -> None:
        xv = ctx[xn]
        ctx[outs[0]][...] = xv[:, :c0].astype(ctx[outs[0]].dtype, copy=False)
        ctx[outs[1]][...] = xv[:, c0:s01].astype(ctx[outs[1]].dtype, copy=False)
        ctx[outs[2]][...] = xv[:, s01:].astype(ctx[outs[2]].dtype, copy=False)

    def _bwd_np(
        ctx: dict[str, np.ndarray],
        douts: tuple[str, ...],
        dins: tuple[str | None, ...],
    ) -> None:
        if dins[0] is None:
            return
        o0, o1, o2 = out_names_box[0]
        dst = ctx[dins[0]]
        dst.fill(0.0)
        if f"d_{o0}" in douts:
            dst[:, :c0] = ctx[f"d_{o0}"].astype(dst.dtype, copy=False)
        if f"d_{o1}" in douts:
            dst[:, c0:s01] = ctx[f"d_{o1}"].astype(dst.dtype, copy=False)
        if f"d_{o2}" in douts:
            dst[:, s01:] = ctx[f"d_{o2}"].astype(dst.dtype, copy=False)

    def _fwd_gpu(ctx: dict[str, Any], ins: tuple[str, ...], outs: tuple[str, ...]) -> None:
        split_channels_3_gpu(ctx[ins[0]], ctx[outs[0]], ctx[outs[1]], ctx[outs[2]], c0, c1, c2)

    def _bwd_gpu(
        ctx: dict[str, Any],
        _ins: tuple[str, ...],
        outs: tuple[str, ...],
        douts: tuple[str, ...],
        dins: tuple[str | None, ...],
    ) -> None:
        if dins[0] is None:
            return
        dout_set = set(douts)
        g0 = ctx[f"d_{outs[0]}"] if f"d_{outs[0]}" in dout_set else None
        g1 = ctx[f"d_{outs[1]}"] if f"d_{outs[1]}" in dout_set else None
        g2 = ctx[f"d_{outs[2]}"] if f"d_{outs[2]}" in dout_set else None
        concat_channels_3_gpu(g0, g1, g2, ctx[dins[0]], c0, c1, c2)

    o0_v, o1_v, o2_v = ag.custom_vjp(
        "mamba2_split3",
        inputs=(x,),
        out_specs=(("sp0", (m_dim, c0), dt), ("sp1", (m_dim, c1), dt), ("sp2", (m_dim, c2), dt)),
        fwd_numpy=_fwd_np,
        bwd_numpy=_bwd_np,
        fwd_gpu=_fwd_gpu,
        bwd_gpu=_bwd_gpu,
        saved_input_indices=(),
        deterministic=True,
        **_custom_vjp_bf16_kw(),
    )
    out_names_box.append((o0_v.name, o1_v.name, o2_v.name))
    return o0_v, o1_v, o2_v


# ---------------------------------------------------------------------------
# Exact Packed-Document SSD State Reset & Fused Skip + SiLU Gate (CPU + PTX)
# ---------------------------------------------------------------------------

_LOG2E_HEX = _f32_hex(1.0 / math.log(2.0))
_LN2_HEX = _f32_hex(math.log(2.0))
_SP_HI_HEX = _f32_hex(20.0)
_SP_LO_HEX = _f32_hex(-4.0)
_NEG_HALF_HEX = _f32_hex(-0.5)
_THIRD_HEX = _f32_hex(1.0 / 3.0)
_MIN_NEGA_HEX = _f32_hex(1e-4)
_CLAMP_Z_LO_HEX = _f32_hex(-100.0)
_CLAMP_Z_HI_HEX = _f32_hex(100.0)


def _emit_softplus_f32_inline(val_reg: str) -> list[str]:
    """Branchless overflow-free FP32 ``softplus(x) = ln(1 + exp(x))`` into ``val_reg``."""
    return [
        f"    setp.gtu.f32 %p_sp_hi, {val_reg}, {_SP_HI_HEX};",
        f"    setp.lt.f32 %p_sp_lo, {val_reg}, {_SP_LO_HEX};",
        f"    min.f32 %f_sp_c, {val_reg}, {_SP_HI_HEX};",
        f"    mul.f32 %f_sp_e, %f_sp_c, {_LOG2E_HEX};",
        "    ex2.approx.ftz.f32 %f_sp_e, %f_sp_e;",
        f"    fma.rn.f32 %f_sp_t, %f_sp_e, {_THIRD_HEX}, {_NEG_HALF_HEX};",
        "    fma.rn.f32 %f_sp_t, %f_sp_e, %f_sp_t, 0f3F800000;",
        "    mul.f32 %f_sp_t, %f_sp_e, %f_sp_t;",
        "    add.f32 %f_sp_l, %f_sp_e, 0f3F800000;",
        "    lg2.approx.ftz.f32 %f_sp_l, %f_sp_l;",
        f"    mul.f32 %f_sp_l, %f_sp_l, {_LN2_HEX};",
        "    selp.f32 %f_sp_l, %f_sp_t, %f_sp_l, %p_sp_lo;",
        f"    selp.f32 {val_reg}, {val_reg}, %f_sp_l, %p_sp_hi;",
    ]


def _emit_rcp_nr_f32(dst: str, src: str, tmp: str) -> list[str]:
    """Emit fast 0.5-ULP FP32 reciprocal ``1 / src`` via ``rcp.approx.ftz`` + 1 Newton-Raphson step."""
    return [
        f"    rcp.approx.ftz.f32 {dst}, {src};",
        f"    neg.f32 {tmp}, {src};",
        f"    fma.rn.f32 {tmp}, {tmp}, {dst}, 0f3F800000;",
        f"    fma.rn.f32 {dst}, {dst}, {tmp}, {dst};",
    ]


def _emit_sigmoid_f32_inline(sig_reg: str, x_reg: str, *, oms_reg: str | None = None) -> list[str]:
    """Branchless overflow-free FP32 ``sigmoid(x)`` (and optional ``1 - sigmoid(x)``), zero ``div.rn``."""
    lines = [
        f"    abs.f32 %f_sg0, {x_reg};",
        "    neg.f32 %f_sg0, %f_sg0;",
        f"    mul.f32 %f_sg0, %f_sg0, {_LOG2E_HEX};",
        "    ex2.approx.ftz.f32 %f_sg0, %f_sg0;",
        "    add.f32 %f_sg1, %f_sg0, 0f3F800000;",
        *_emit_rcp_nr_f32("%f_sg2", "%f_sg1", "%f_sg3"),
        "    mul.f32 %f_sg3, %f_sg0, %f_sg2;",
        f"    setp.ge.f32 %p_sg, {x_reg}, 0f00000000;",
        f"    selp.f32 {sig_reg}, %f_sg2, %f_sg3, %p_sg;",
    ]
    if oms_reg is not None:
        lines.append(f"    selp.f32 {oms_reg}, %f_sg3, %f_sg2, %p_sg;")
    return lines


def _emit_ld_pair_f32(dt: str, f0: str, f1: str, ptr: str, r_pk: str, h0: str, h1: str) -> list[str]:
    if dt == "bfloat16":
        return [
            f"    ld.global.b32 {r_pk}, [{ptr}];",
            f"    mov.b32 {{{h0}, {h1}}}, {r_pk};",
            f"    cvt.f32.bf16 {f0}, {h0};",
            f"    cvt.f32.bf16 {f1}, {h1};",
        ]
    return [f"    ld.global.v2.f32 {{{f0}, {f1}}}, [{ptr}];"]


def _emit_st_pair_f32(dt: str, f0: str, f1: str, ptr: str, r_pk: str) -> list[str]:
    if dt == "bfloat16":
        return [
            f"    cvt.rn.bf16x2.f32 {r_pk}, {f1}, {f0};",
            f"    st.global.b32 [{ptr}], {r_pk};",
        ]
    return [f"    st.global.v2.f32 [{ptr}], {{{f0}, {f1}}};"]


def _emit_copy_pair(sdt: str, ddt: str, sptr: str, dptr: str, r0: str, r1: str, f0: str, f1: str, h0: str, h1: str) -> list[str]:
    if sdt == ddt:
        if sdt == "bfloat16":
            return [f"    ld.global.b32 {r0}, [{sptr}];", f"    st.global.b32 [{dptr}], {r0};"]
        return [
            f"    ld.global.v2.b32 {{{r0}, {r1}}}, [{sptr}];",
            f"    st.global.v2.b32 [{dptr}], {{{r0}, {r1}}};",
        ]
    return [
        *_emit_ld_pair_f32(sdt, f0, f1, sptr, r0, h0, h1),
        *_emit_st_pair_f32(ddt, f0, f1, dptr, r0),
    ]


def _emit_copy_single(sdt: str, ddt: str, sptr: str, dptr: str, f0: str, h0: str) -> list[str]:
    if sdt == ddt:
        if sdt == "bfloat16":
            return [f"    ld.global.u16 {h0}, [{sptr}];", f"    st.global.u16 [{dptr}], {h0};"]
        return [f"    ld.global.f32 {f0}, [{sptr}];", f"    st.global.f32 [{dptr}], {f0};"]
    return [*emit_ld_elem(sdt, f0, sptr, h0), *emit_st_elem(ddt, f0, dptr, h0)]


def _emit_zero_pair(dt: str, ptr: str, r_z: str) -> list[str]:
    if dt == "bfloat16":
        return [f"    st.global.b32 [{ptr}], {r_z};"]
    return [f"    st.global.v2.b32 [{ptr}], {{{r_z}, {r_z}}};"]


def _emit_zero_single(dt: str, ptr: str, r_z: str, h_z: str) -> list[str]:
    if dt == "bfloat16":
        return [f"    st.global.u16 [{ptr}], {h_z};"]
    return [f"    st.global.b32 [{ptr}], {r_z};"]


def _ssd_doc_reset_prep_fwd_ptx(
    target: str,
    *,
    x_dtype: str,
    dt_dtype: str,
    vec2: bool = True,
) -> tuple[str, str]:
    """Emit multi-row warp-per-row persistent PDL PTX prep resetting SSD decay at doc boundaries."""
    tgt = str(target).strip()
    ver = _ptx_version(tgt)
    xsh, dtsh = _elem_shift(x_dtype), _elem_shift(dt_dtype)
    need_h16 = "bfloat16" in (x_dtype, dt_dtype)
    kname = f"m2v3_doc_rst_fwd_{x_dtype}_{dt_dtype}" + ("" if vec2 else "_s")
    p_step = 64 if vec2 else 32
    p_init = ["    shl.b32 %r_p, %lane, 1;"] if vec2 else ["    mov.u32 %r_p, %lane;"]

    if vec2:
        copy_p = _emit_copy_pair(x_dtype, x_dtype, "%rd_sptr", "%rd_dptr", "%r_pk0", "%r_pk1", "%f_x0", "%f_x1", "%h0", "%h1")
        zero_p = _emit_zero_pair(x_dtype, "%rd_dptr", "%r_zero")
        scale_p = [
            *_emit_ld_pair_f32(x_dtype, "%f_x0", "%f_x1", "%rd_sptr", "%r_pk0", "%h0", "%h1"),
            "    mul.f32 %f_x0, %f_x0, %f_scale;",
            "    mul.f32 %f_x1, %f_x1, %f_scale;",
            *_emit_st_pair_f32(x_dtype, "%f_x0", "%f_x1", "%rd_dptr", "%r_pk0"),
        ]
    else:
        copy_p = _emit_copy_single(x_dtype, x_dtype, "%rd_sptr", "%rd_dptr", "%f_x0", "%h0")
        zero_p = _emit_zero_single(x_dtype, "%rd_dptr", "%r_zero", "%h_zero")
        scale_p = [
            *emit_ld_elem(x_dtype, "%f_x0", "%rd_sptr", "%h0"),
            "    mul.f32 %f_x0, %f_x0, %f_scale;",
            *emit_st_elem(x_dtype, "%f_x0", "%rd_dptr", "%h0"),
        ]

    lines = [
        f".version {ver}",
        f".target {tgt}",
        ".address_size 64",
        "",
        f".visible .entry {kname}(",
        "    .param .u64 p_x,",
        "    .param .u64 p_dt,",
        "    .param .u64 p_A,",
        "    .param .u64 p_dt_bias,",
        "    .param .u64 p_doc,",
        "    .param .u64 p_xmod,",
        "    .param .u64 p_dtmod,",
        "    .param .u32 p_T,",
        "    .param .u32 p_H,",
        "    .param .u32 p_P,",
        "    .param .u32 p_base,",
        "    .param .u32 p_rem,",
        "    .param .f32 p_R,",
        "    .param .f32 p_invR",
        ")",
        ".maxntid 256, 1, 1",
        "{",
        "    .reg .pred %p_oob, %p_ex, %p_cnt, %p_loop, %p_l0, %p_pad, %p_bnd, %p_rst, %p_tpos, %p_twrap;",
        "    .reg .pred %p_sp_hi, %p_sp_lo;",
        "    .reg .u32 %r_ctax, %r_ctay, %r_tid, %lane, %warp, %r_T, %r_H, %r_P, %r_h;",
        "    .reg .u32 %r_base, %r_rem, %r_min, %r_bt, %r_cnt, %r_t, %r_bth, %r_p;",
        "    .reg .b32 %r_zero, %r_pk0, %r_pk1;",
        "    .reg .s32 %s_doc, %s_prev;",
        "    .reg .u64 %rd_doc, %rd_bthp, %rd_hp, %rd_base, %rd_off, %rd_sptr, %rd_dptr, %rd_p;",
        "    .reg .f32 %f_dt, %f_bias, %f_u, %f_a, %f_nega, %f_inv_nega, %f_R, %f_invR;",
        "    .reg .f32 %f_dtrst, %f_nega_invR, %f_scale, %f_x0, %f_x1;",
        "    .reg .f32 %f_sp_c, %f_sp_e, %f_sp_t, %f_sp_l;",
        *(["    .reg .b16 %h0, %h1, %h_zero;"] if need_h16 else []),
        "",
        "    ld.param.u32 %r_T, [p_T];",
        "    ld.param.u32 %r_H, [p_H];",
        "    ld.param.u32 %r_P, [p_P];",
        "    ld.param.u32 %r_base, [p_base];",
        "    ld.param.u32 %r_rem, [p_rem];",
        "    ld.param.f32 %f_R, [p_R];",
        "    ld.param.f32 %f_invR, [p_invR];",
        "    mov.u32 %r_ctax, %ctaid.x;",
        "    mov.u32 %r_ctay, %ctaid.y;",
        "    mov.u32 %r_tid, %tid.x;",
        "    and.b32 %lane, %r_tid, 31;",
        "    shr.u32 %warp, %r_tid, 5;",
        "    mad.lo.u32 %r_h, %r_ctay, 8, %warp;",
        "    mov.b32 %r_zero, 0;",
        *(["    mov.b16 %h_zero, 0;"] if need_h16 else []),
        "    griddepcontrol.wait;",
        "    setp.ge.u32 %p_oob, %r_h, %r_H;",
        "    @%p_oob bra DONE;",
        "",
        "    // Persistent balanced bt range [bt_start, bt_start + cnt)",
        "    setp.lt.u32 %p_ex, %r_ctax, %r_rem;",
        "    min.u32 %r_min, %r_ctax, %r_rem;",
        "    mad.lo.u32 %r_bt, %r_ctax, %r_base, %r_min;",
        "    selp.u32 %r_cnt, 1, 0, %p_ex;",
        "    add.u32 %r_cnt, %r_cnt, %r_base;",
        "    setp.eq.u32 %p_cnt, %r_cnt, 0;",
        "    @%p_cnt bra DONE;",
        "",
        "    // Load per-head A[h] and dt_bias[h] ONCE per warp",
        "    cvt.u64.u32 %rd_off, %r_h;",
        "    shl.b64 %rd_off, %rd_off, 2;",
        "    ld.param.u64 %rd_base, [p_dt_bias];",
        "    add.u64 %rd_sptr, %rd_base, %rd_off;",
        "    ld.global.f32 %f_bias, [%rd_sptr];",
        "    ld.param.u64 %rd_base, [p_A];",
        "    add.u64 %rd_sptr, %rd_base, %rd_off;",
        "    ld.global.f32 %f_a, [%rd_sptr];",
        "    neg.f32 %f_nega, %f_a;",
        f"    max.f32 %f_nega, %f_nega, {_MIN_NEGA_HEX};",
        *_emit_rcp_nr_f32("%f_inv_nega", "%f_nega", "%f_sp_c"),
        "    mul.f32 %f_dtrst, %f_R, %f_inv_nega;",
        "    mul.f32 %f_nega_invR, %f_nega, %f_invR;",
        "",
        "    // Initial t = bt_start % T (single rem outside loop) & prev doc_id",
        "    rem.u32 %r_t, %r_bt, %r_T;",
        "    cvt.u64.u32 %rd_off, %r_bt;",
        "    shl.b64 %rd_off, %rd_off, 2;",
        "    ld.param.u64 %rd_base, [p_doc];",
        "    add.u64 %rd_doc, %rd_base, %rd_off;",
        "    mov.s32 %s_prev, 0;",
        "    setp.gt.u32 %p_tpos, %r_t, 0;",
        "    sub.u64 %rd_sptr, %rd_doc, 4;",
        "    @%p_tpos ld.global.s32 %s_prev, [%rd_sptr];",
        "",
        "    mad.lo.u32 %r_bth, %r_bt, %r_H, %r_h;",
        "    mul.wide.u32 %rd_bthp, %r_bth, %r_P;",
        "    mul.wide.u32 %rd_hp, %r_H, %r_P;",
        "    setp.eq.u32 %p_l0, %lane, 0;",
        "",
        "LOOP_BT:",
        "    ld.global.s32 %s_doc, [%rd_doc];",
        "    setp.lt.s32 %p_pad, %s_doc, 0;",
        "    setp.gt.u32 %p_tpos, %r_t, 0;",
        "    setp.ne.s32 %p_bnd, %s_doc, %s_prev;",
        "    and.pred %p_bnd, %p_bnd, %p_tpos;",
        "    or.pred %p_rst, %p_pad, %p_bnd;",
        "    mov.s32 %s_prev, %s_doc;",
        "    add.u32 %r_t, %r_t, 1;",
        "    setp.eq.u32 %p_twrap, %r_t, %r_T;",
        "    selp.u32 %r_t, 0, %r_t, %p_twrap;",
        "",
        "    @%p_rst bra DO_RST;",
        "    // FAST PATH (non-reset >98% tokens): fire lane-0 dt load BEFORE x copy so DRAM latencies overlap!",
        "    @!%p_l0 bra FAST_COPY_INIT;",
        "    cvt.u64.u32 %rd_off, %r_bth;",
        f"    shl.b64 %rd_off, %rd_off, {dtsh};",
        "    ld.param.u64 %rd_base, [p_dt];",
        "    add.u64 %rd_sptr, %rd_base, %rd_off;",
        *emit_ld_elem(dt_dtype, "%f_dt", "%rd_sptr", "%h0"),
        "FAST_COPY_INIT:",
        *p_init,
        "FAST_COPY_P:",
        "    setp.lt.u32 %p_loop, %r_p, %r_P;",
        "    @!%p_loop bra FAST_DTMOD;",
        "    cvt.u64.u32 %rd_p, %r_p;",
        "    add.u64 %rd_off, %rd_bthp, %rd_p;",
        f"    shl.b64 %rd_off, %rd_off, {xsh};",
        "    ld.param.u64 %rd_base, [p_x];",
        "    add.u64 %rd_sptr, %rd_base, %rd_off;",
        "    ld.param.u64 %rd_base, [p_xmod];",
        "    add.u64 %rd_dptr, %rd_base, %rd_off;",
        *copy_p,
        f"    add.u32 %r_p, %r_p, {p_step};",
        "    bra FAST_COPY_P;",
        "FAST_DTMOD:",
        "    @!%p_l0 bra NEXT_BT;",
        "    add.f32 %f_u, %f_dt, %f_bias;",
        *_emit_softplus_f32_inline("%f_u"),
        "    cvt.u64.u32 %rd_off, %r_bth;",
        "    shl.b64 %rd_off, %rd_off, 2;",
        "    ld.param.u64 %rd_base, [p_dtmod];",
        "    add.u64 %rd_dptr, %rd_base, %rd_off;",
        "    st.global.f32 [%rd_dptr], %f_u;",
        "    bra NEXT_BT;",
        "",
        "DO_RST:",
        "    // Store dtmod = dt_rst on lane 0",
        "    @!%p_l0 bra RST_CHECK_PAD;",
        "    cvt.u64.u32 %rd_off, %r_bth;",
        "    shl.b64 %rd_off, %rd_off, 2;",
        "    ld.param.u64 %rd_base, [p_dtmod];",
        "    add.u64 %rd_dptr, %rd_base, %rd_off;",
        "    st.global.f32 [%rd_dptr], %f_dtrst;",
        "RST_CHECK_PAD:",
        "    @!%p_pad bra RST_BND;",
        "    // PAD PATH (doc_id < 0): zero xmod without reading x or dt",
        *p_init,
        "PAD_ZERO_P:",
        "    setp.lt.u32 %p_loop, %r_p, %r_P;",
        "    @!%p_loop bra NEXT_BT;",
        "    cvt.u64.u32 %rd_p, %r_p;",
        "    add.u64 %rd_off, %rd_bthp, %rd_p;",
        f"    shl.b64 %rd_off, %rd_off, {xsh};",
        "    ld.param.u64 %rd_base, [p_xmod];",
        "    add.u64 %rd_dptr, %rd_base, %rd_off;",
        *zero_p,
        f"    add.u32 %r_p, %r_p, {p_step};",
        "    bra PAD_ZERO_P;",
        "",
        "RST_BND:",
        "    // BOUNDARY PATH: compute scale = softplus(dt + bias) * (neg_a / R) and scale x",
        "    cvt.u64.u32 %rd_off, %r_bth;",
        f"    shl.b64 %rd_off, %rd_off, {dtsh};",
        "    ld.param.u64 %rd_base, [p_dt];",
        "    add.u64 %rd_sptr, %rd_base, %rd_off;",
        *emit_ld_elem(dt_dtype, "%f_dt", "%rd_sptr", "%h0"),
        "    add.f32 %f_u, %f_dt, %f_bias;",
        *_emit_softplus_f32_inline("%f_u"),
        "    mul.f32 %f_scale, %f_u, %f_nega_invR;",
        *p_init,
        "BND_SCALE_P:",
        "    setp.lt.u32 %p_loop, %r_p, %r_P;",
        "    @!%p_loop bra NEXT_BT;",
        "    cvt.u64.u32 %rd_p, %r_p;",
        "    add.u64 %rd_off, %rd_bthp, %rd_p;",
        f"    shl.b64 %rd_off, %rd_off, {xsh};",
        "    ld.param.u64 %rd_base, [p_x];",
        "    add.u64 %rd_sptr, %rd_base, %rd_off;",
        "    ld.param.u64 %rd_base, [p_xmod];",
        "    add.u64 %rd_dptr, %rd_base, %rd_off;",
        *scale_p,
        f"    add.u32 %r_p, %r_p, {p_step};",
        "    bra BND_SCALE_P;",
        "",
        "NEXT_BT:",
        "    add.u64 %rd_doc, %rd_doc, 4;",
        "    add.u32 %r_bth, %r_bth, %r_H;",
        "    add.u64 %rd_bthp, %rd_bthp, %rd_hp;",
        "    sub.u32 %r_cnt, %r_cnt, 1;",
        "    setp.gt.u32 %p_cnt, %r_cnt, 0;",
        "    @%p_cnt bra LOOP_BT;",
        "DONE:",
        "    griddepcontrol.launch_dependents;",
        "    ret;",
        "}",
        "",
    ]
    return kname, "\n".join(lines)


def _ssd_doc_reset_prep_bwd_elem_ptx(
    target: str,
    *,
    x_dtype: str,
    dx_dtype: str,
    dt_dtype: str,
    ddt_dtype: str,
    dxm_dtype: str | None = None,
    vec2: bool = True,
) -> tuple[str, str]:
    """Emit persistent warp-per-row PDL Stage-1 backward for ``_ssd_doc_reset_prep`` (0 SMEM, 0 atomics)."""
    tgt = str(target).strip()
    ver = _ptx_version(tgt)
    dxm_dt = dx_dtype if dxm_dtype is None else dxm_dtype
    xsh, dxmsh, dxsh = _elem_shift(x_dtype), _elem_shift(dxm_dt), _elem_shift(dx_dtype)
    dtsh, ddtsh = _elem_shift(dt_dtype), _elem_shift(ddt_dtype)
    need_h16 = "bfloat16" in (x_dtype, dxm_dt, dx_dtype, dt_dtype, ddt_dtype)
    dx_tag = dx_dtype if dxm_dt == dx_dtype else f"{dxm_dt}_{dx_dtype}"
    kname = f"m2v3_doc_rst_bwd1_{x_dtype}_{dx_tag}_{dt_dtype}_{ddt_dtype}" + ("" if vec2 else "_s")
    p_step = 64 if vec2 else 32
    p_init = ["    shl.b32 %r_p, %lane, 1;"] if vec2 else ["    mov.u32 %r_p, %lane;"]

    if vec2:
        copy_p = _emit_copy_pair(dxm_dt, dx_dtype, "%rd_sptr", "%rd_dptr", "%r_pk0", "%r_pk1", "%f_x0", "%f_x1", "%h0", "%h1")
        zero_p = _emit_zero_pair(dx_dtype, "%rd_dptr", "%r_zero")
        bnd_p = [
            f"    shl.b64 %rd_off, %rd_elem, {dxmsh};",
            "    ld.param.u64 %rd_base, [p_dxmod];",
            "    add.u64 %rd_sptr, %rd_base, %rd_off;",
            *_emit_ld_pair_f32(dxm_dt, "%f_dxm0", "%f_dxm1", "%rd_sptr", "%r_pk0", "%h0", "%h1"),
            f"    shl.b64 %rd_off, %rd_elem, {xsh};",
            "    ld.param.u64 %rd_base, [p_x];",
            "    add.u64 %rd_sptr, %rd_base, %rd_off;",
            *_emit_ld_pair_f32(x_dtype, "%f_x0", "%f_x1", "%rd_sptr", "%r_pk0", "%h0", "%h1"),
            "    fma.rn.f32 %f_dot, %f_dxm0, %f_x0, %f_dot;",
            "    fma.rn.f32 %f_dot, %f_dxm1, %f_x1, %f_dot;",
            "    @!%p_dxok bra BND_NEXT_P;",
            "    mul.f32 %f_dxm0, %f_dxm0, %f_scale;",
            "    mul.f32 %f_dxm1, %f_dxm1, %f_scale;",
            f"    shl.b64 %rd_off, %rd_elem, {dxsh};",
            "    ld.param.u64 %rd_base, [p_dx];",
            "    add.u64 %rd_dptr, %rd_base, %rd_off;",
            *_emit_st_pair_f32(dx_dtype, "%f_dxm0", "%f_dxm1", "%rd_dptr", "%r_pk0"),
        ]
    else:
        copy_p = _emit_copy_single(dxm_dt, dx_dtype, "%rd_sptr", "%rd_dptr", "%f_x0", "%h0")
        zero_p = _emit_zero_single(dx_dtype, "%rd_dptr", "%r_zero", "%h_zero")
        bnd_p = [
            f"    shl.b64 %rd_off, %rd_elem, {dxmsh};",
            "    ld.param.u64 %rd_base, [p_dxmod];",
            "    add.u64 %rd_sptr, %rd_base, %rd_off;",
            *emit_ld_elem(dxm_dt, "%f_dxm0", "%rd_sptr", "%h0"),
            f"    shl.b64 %rd_off, %rd_elem, {xsh};",
            "    ld.param.u64 %rd_base, [p_x];",
            "    add.u64 %rd_sptr, %rd_base, %rd_off;",
            *emit_ld_elem(x_dtype, "%f_x0", "%rd_sptr", "%h0"),
            "    fma.rn.f32 %f_dot, %f_dxm0, %f_x0, %f_dot;",
            "    @!%p_dxok bra BND_NEXT_P;",
            "    mul.f32 %f_dxm0, %f_dxm0, %f_scale;",
            f"    shl.b64 %rd_off, %rd_elem, {dxsh};",
            "    ld.param.u64 %rd_base, [p_dx];",
            "    add.u64 %rd_dptr, %rd_base, %rd_off;",
            *emit_st_elem(dx_dtype, "%f_dxm0", "%rd_dptr", "%h0"),
        ]

    lines = [
        f".version {ver}",
        f".target {tgt}",
        ".address_size 64",
        "",
        f".visible .entry {kname}(",
        "    .param .u64 p_x,",
        "    .param .u64 p_dt,",
        "    .param .u64 p_A,",
        "    .param .u64 p_dt_bias,",
        "    .param .u64 p_doc,",
        "    .param .u64 p_dxmod,",
        "    .param .u64 p_ddtmod,",
        "    .param .u64 p_dx,",
        "    .param .u64 p_ddt,",
        "    .param .u64 p_da_part,",
        "    .param .u64 p_db_part,",
        "    .param .u32 p_T,",
        "    .param .u32 p_H,",
        "    .param .u32 p_P,",
        "    .param .u32 p_base,",
        "    .param .u32 p_rem,",
        "    .param .u32 p_G,",
        "    .param .f32 p_R,",
        "    .param .f32 p_invR",
        ")",
        ".maxntid 256, 1, 1",
        "{",
        "    .reg .pred %p_oob, %p_ex, %p_cnt, %p_loop, %p_l0, %p_pad, %p_bnd, %p_rst, %p_tpos, %p_twrap;",
        "    .reg .pred %p_sp_hi, %p_sp_lo, %p_sg, %p_dxok, %p_ddtok, %p_aok, %p_bok, %p_gtmin;",
        "    .reg .u32 %r_ctax, %r_ctay, %r_tid, %lane, %warp, %r_T, %r_H, %r_P, %r_h, %r_G;",
        "    .reg .u32 %r_base, %r_rem, %r_min, %r_bt, %r_cnt, %r_t, %r_bth, %r_p;",
        "    .reg .b32 %r_zero, %r_pk0, %r_pk1;",
        "    .reg .s32 %s_doc, %s_prev;",
        "    .reg .u64 %rd_doc, %rd_bthp, %rd_hp, %rd_base, %rd_off, %rd_elem, %rd_sptr, %rd_dptr, %rd_p;",
        "    .reg .f32 %f_dt, %f_bias, %f_uraw, %f_u, %f_sig, %f_a, %f_nega, %f_inv_nega, %f_R, %f_invR;",
        "    .reg .f32 %f_nega_invR, %f_R_inv_nega2, %f_scale, %f_x0, %f_x1, %f_dxm0, %f_dxm1;",
        "    .reg .f32 %f_dot, %sh, %f_ddtm, %f_du, %f_da, %f_da_acc, %f_db_acc, %f_t0;",
        "    .reg .f32 %f_sp_c, %f_sp_e, %f_sp_t, %f_sp_l, %f_sg0, %f_sg1, %f_sg2, %f_sg3;",
        *(["    .reg .b16 %h0, %h1, %h_zero;"] if need_h16 else []),
        "",
        "    ld.param.u32 %r_T, [p_T];",
        "    ld.param.u32 %r_H, [p_H];",
        "    ld.param.u32 %r_P, [p_P];",
        "    ld.param.u32 %r_base, [p_base];",
        "    ld.param.u32 %r_rem, [p_rem];",
        "    ld.param.u32 %r_G, [p_G];",
        "    ld.param.f32 %f_R, [p_R];",
        "    ld.param.f32 %f_invR, [p_invR];",
        "    mov.u32 %r_ctax, %ctaid.x;",
        "    mov.u32 %r_ctay, %ctaid.y;",
        "    mov.u32 %r_tid, %tid.x;",
        "    and.b32 %lane, %r_tid, 31;",
        "    shr.u32 %warp, %r_tid, 5;",
        "    mad.lo.u32 %r_h, %r_ctay, 8, %warp;",
        "    mov.b32 %r_zero, 0;",
        *(["    mov.b16 %h_zero, 0;"] if need_h16 else []),
        "    mov.f32 %f_da_acc, 0f00000000;",
        "    mov.f32 %f_db_acc, 0f00000000;",
        "    griddepcontrol.wait;",
        "    setp.ge.u32 %p_oob, %r_h, %r_H;",
        "    @%p_oob bra DONE;",
        "",
        "    setp.eq.u32 %p_l0, %lane, 0;",
        "    setp.lt.u32 %p_ex, %r_ctax, %r_rem;",
        "    min.u32 %r_min, %r_ctax, %r_rem;",
        "    mad.lo.u32 %r_bt, %r_ctax, %r_base, %r_min;",
        "    selp.u32 %r_cnt, 1, 0, %p_ex;",
        "    add.u32 %r_cnt, %r_cnt, %r_base;",
        "    setp.eq.u32 %p_cnt, %r_cnt, 0;",
        "    @%p_cnt bra WRITE_PARTS;",
        "",
        "    // Load per-head A[h] and dt_bias[h] ONCE per warp",
        "    cvt.u64.u32 %rd_off, %r_h;",
        "    shl.b64 %rd_off, %rd_off, 2;",
        "    ld.param.u64 %rd_base, [p_dt_bias];",
        "    add.u64 %rd_sptr, %rd_base, %rd_off;",
        "    ld.global.f32 %f_bias, [%rd_sptr];",
        "    ld.param.u64 %rd_base, [p_A];",
        "    add.u64 %rd_sptr, %rd_base, %rd_off;",
        "    ld.global.f32 %f_a, [%rd_sptr];",
        "    neg.f32 %f_nega, %f_a;",
        f"    setp.gt.f32 %p_gtmin, %f_nega, {_MIN_NEGA_HEX};",
        f"    max.f32 %f_nega, %f_nega, {_MIN_NEGA_HEX};",
        *_emit_rcp_nr_f32("%f_inv_nega", "%f_nega", "%f_t0"),
        "    mul.f32 %f_nega_invR, %f_nega, %f_invR;",
        "    mul.f32 %f_t0, %f_inv_nega, %f_inv_nega;",
        "    mul.f32 %f_R_inv_nega2, %f_R, %f_t0;",
        "",
        "    ld.param.u64 %rd_base, [p_dx];",
        "    setp.ne.u64 %p_dxok, %rd_base, 0;",
        "    ld.param.u64 %rd_base, [p_ddt];",
        "    setp.ne.u64 %p_ddtok, %rd_base, 0;",
        "",
        "    rem.u32 %r_t, %r_bt, %r_T;",
        "    cvt.u64.u32 %rd_off, %r_bt;",
        "    shl.b64 %rd_off, %rd_off, 2;",
        "    ld.param.u64 %rd_base, [p_doc];",
        "    add.u64 %rd_doc, %rd_base, %rd_off;",
        "    mov.s32 %s_prev, 0;",
        "    setp.gt.u32 %p_tpos, %r_t, 0;",
        "    sub.u64 %rd_sptr, %rd_doc, 4;",
        "    @%p_tpos ld.global.s32 %s_prev, [%rd_sptr];",
        "",
        "    mad.lo.u32 %r_bth, %r_bt, %r_H, %r_h;",
        "    mul.wide.u32 %rd_bthp, %r_bth, %r_P;",
        "    mul.wide.u32 %rd_hp, %r_H, %r_P;",
        "",
        "LOOP_BT:",
        "    ld.global.s32 %s_doc, [%rd_doc];",
        "    setp.lt.s32 %p_pad, %s_doc, 0;",
        "    setp.gt.u32 %p_tpos, %r_t, 0;",
        "    setp.ne.s32 %p_bnd, %s_doc, %s_prev;",
        "    and.pred %p_bnd, %p_bnd, %p_tpos;",
        "    or.pred %p_rst, %p_pad, %p_bnd;",
        "    mov.s32 %s_prev, %s_doc;",
        "    add.u32 %r_t, %r_t, 1;",
        "    setp.eq.u32 %p_twrap, %r_t, %r_T;",
        "    selp.u32 %r_t, 0, %r_t, %p_twrap;",
        "",
        "    @%p_rst bra DO_RST;",
        "    // FAST PATH 1 (non-reset >98% tokens): fire lane-0 dt/ddtm loads BEFORE dxmod->dx copy to overlap DRAM latency!",
        "    @!%p_l0 bra FAST_COPY_CHK;",
        "    cvt.u64.u32 %rd_off, %r_bth;",
        f"    shl.b64 %rd_off, %rd_off, {dtsh};",
        "    ld.param.u64 %rd_base, [p_dt];",
        "    add.u64 %rd_sptr, %rd_base, %rd_off;",
        *emit_ld_elem(dt_dtype, "%f_dt", "%rd_sptr", "%h0"),
        "    cvt.u64.u32 %rd_off, %r_bth;",
        "    shl.b64 %rd_off, %rd_off, 2;",
        "    ld.param.u64 %rd_base, [p_ddtmod];",
        "    add.u64 %rd_sptr, %rd_base, %rd_off;",
        "    ld.global.f32 %f_ddtm, [%rd_sptr];",
        "FAST_COPY_CHK:",
        "    @!%p_dxok bra FAST_SCALAR;",
        *p_init,
        "FAST_COPY_P:",
        "    setp.lt.u32 %p_loop, %r_p, %r_P;",
        "    @!%p_loop bra FAST_SCALAR;",
        "    cvt.u64.u32 %rd_p, %r_p;",
        "    add.u64 %rd_elem, %rd_bthp, %rd_p;",
        f"    shl.b64 %rd_off, %rd_elem, {dxmsh};",
        "    ld.param.u64 %rd_base, [p_dxmod];",
        "    add.u64 %rd_sptr, %rd_base, %rd_off;",
        f"    shl.b64 %rd_off, %rd_elem, {dxsh};",
        "    ld.param.u64 %rd_base, [p_dx];",
        "    add.u64 %rd_dptr, %rd_base, %rd_off;",
        *copy_p,
        f"    add.u32 %r_p, %r_p, {p_step};",
        "    bra FAST_COPY_P;",
        "FAST_SCALAR:",
        "    @!%p_l0 bra NEXT_BT;",
        "    add.f32 %f_uraw, %f_dt, %f_bias;",
        *_emit_sigmoid_f32_inline("%f_sig", "%f_uraw"),
        "    mul.f32 %f_du, %f_ddtm, %f_sig;",
        "    add.f32 %f_db_acc, %f_db_acc, %f_du;",
        "    @!%p_ddtok bra NEXT_BT;",
        "    cvt.u64.u32 %rd_off, %r_bth;",
        f"    shl.b64 %rd_off, %rd_off, {ddtsh};",
        "    ld.param.u64 %rd_base, [p_ddt];",
        "    add.u64 %rd_dptr, %rd_base, %rd_off;",
        *emit_st_elem(ddt_dtype, "%f_du", "%rd_dptr", "%h0"),
        "    bra NEXT_BT;",
        "",
        "DO_RST:",
        "    @!%p_pad bra RST_BND;",
        "    // FAST PATH 2 (pad token): dx = 0, ddt = 0, da_acc += ddtm * R / neg_a^2",
        "    @!%p_dxok bra PAD_SCALAR;",
        *p_init,
        "PAD_ZERO_P:",
        "    setp.lt.u32 %p_loop, %r_p, %r_P;",
        "    @!%p_loop bra PAD_SCALAR;",
        "    cvt.u64.u32 %rd_p, %r_p;",
        "    add.u64 %rd_elem, %rd_bthp, %rd_p;",
        f"    shl.b64 %rd_off, %rd_elem, {dxsh};",
        "    ld.param.u64 %rd_base, [p_dx];",
        "    add.u64 %rd_dptr, %rd_base, %rd_off;",
        *zero_p,
        f"    add.u32 %r_p, %r_p, {p_step};",
        "    bra PAD_ZERO_P;",
        "PAD_SCALAR:",
        "    @!%p_l0 bra NEXT_BT;",
        "    cvt.u64.u32 %rd_off, %r_bth;",
        "    shl.b64 %rd_off, %rd_off, 2;",
        "    ld.param.u64 %rd_base, [p_ddtmod];",
        "    add.u64 %rd_sptr, %rd_base, %rd_off;",
        "    ld.global.f32 %f_ddtm, [%rd_sptr];",
        "    mul.f32 %f_da, %f_ddtm, %f_R_inv_nega2;",
        "    selp.f32 %f_da, %f_da, 0f00000000, %p_gtmin;",
        "    add.f32 %f_da_acc, %f_da_acc, %f_da;",
        "    @!%p_ddtok bra NEXT_BT;",
        "    cvt.u64.u32 %rd_off, %r_bth;",
        f"    shl.b64 %rd_off, %rd_off, {ddtsh};",
        "    ld.param.u64 %rd_base, [p_ddt];",
        "    add.u64 %rd_dptr, %rd_base, %rd_off;",
        *_emit_zero_single(ddt_dtype, "%rd_dptr", "%r_zero", "%h_zero"),
        "    bra NEXT_BT;",
        "",
        "RST_BND:",
        "    // BOUNDARY PATH: compute scale, dx = dxmod * scale, warp-reduce dot(dxmod, x)",
        "    cvt.u64.u32 %rd_off, %r_bth;",
        f"    shl.b64 %rd_off, %rd_off, {dtsh};",
        "    ld.param.u64 %rd_base, [p_dt];",
        "    add.u64 %rd_sptr, %rd_base, %rd_off;",
        *emit_ld_elem(dt_dtype, "%f_dt", "%rd_sptr", "%h0"),
        "    add.f32 %f_uraw, %f_dt, %f_bias;",
        "    mov.f32 %f_u, %f_uraw;",
        *_emit_softplus_f32_inline("%f_u"),
        "    mul.f32 %f_scale, %f_u, %f_nega_invR;",
        "    mov.f32 %f_dot, 0f00000000;",
        *p_init,
        "BND_LOOP_P:",
        "    setp.lt.u32 %p_loop, %r_p, %r_P;",
        "    @!%p_loop bra BND_END_P;",
        "    cvt.u64.u32 %rd_p, %r_p;",
        "    add.u64 %rd_elem, %rd_bthp, %rd_p;",
        *bnd_p,
        "BND_NEXT_P:",
        f"    add.u32 %r_p, %r_p, {p_step};",
        "    bra BND_LOOP_P;",
        "BND_END_P:",
        *emit_warp_reduce_sum("%f_dot", "%sh"),
        "    @!%p_l0 bra NEXT_BT;",
        *_emit_sigmoid_f32_inline("%f_sig", "%f_uraw"),
        "    cvt.u64.u32 %rd_off, %r_bth;",
        "    shl.b64 %rd_off, %rd_off, 2;",
        "    ld.param.u64 %rd_base, [p_ddtmod];",
        "    add.u64 %rd_sptr, %rd_base, %rd_off;",
        "    ld.global.f32 %f_ddtm, [%rd_sptr];",
        "    mul.f32 %f_du, %f_dot, %f_nega_invR;",
        "    mul.f32 %f_du, %f_du, %f_sig;",
        "    add.f32 %f_db_acc, %f_db_acc, %f_du;",
        "    mul.f32 %f_da, %f_ddtm, %f_R_inv_nega2;",
        "    mul.f32 %f_t0, %f_u, %f_invR;",
        "    neg.f32 %f_t0, %f_t0;",
        "    fma.rn.f32 %f_da, %f_dot, %f_t0, %f_da;",
        "    selp.f32 %f_da, %f_da, 0f00000000, %p_gtmin;",
        "    add.f32 %f_da_acc, %f_da_acc, %f_da;",
        "    @!%p_ddtok bra NEXT_BT;",
        "    cvt.u64.u32 %rd_off, %r_bth;",
        f"    shl.b64 %rd_off, %rd_off, {ddtsh};",
        "    ld.param.u64 %rd_base, [p_ddt];",
        "    add.u64 %rd_dptr, %rd_base, %rd_off;",
        *emit_st_elem(ddt_dtype, "%f_du", "%rd_dptr", "%h0"),
        "",
        "NEXT_BT:",
        "    add.u64 %rd_doc, %rd_doc, 4;",
        "    add.u32 %r_bth, %r_bth, %r_H;",
        "    add.u64 %rd_bthp, %rd_bthp, %rd_hp;",
        "    sub.u32 %r_cnt, %r_cnt, 1;",
        "    setp.gt.u32 %p_cnt, %r_cnt, 0;",
        "    @%p_cnt bra LOOP_BT;",
        "",
        "WRITE_PARTS:",
        "    @!%p_l0 bra DONE;",
        "    mul.wide.u32 %rd_off, %r_h, %r_G;",
        "    cvt.u64.u32 %rd_p, %r_ctax;",
        "    add.u64 %rd_off, %rd_off, %rd_p;",
        "    shl.b64 %rd_off, %rd_off, 2;",
        "    ld.param.u64 %rd_base, [p_da_part];",
        "    setp.ne.u64 %p_aok, %rd_base, 0;",
        "    @!%p_aok bra ST_BP;",
        "    add.u64 %rd_dptr, %rd_base, %rd_off;",
        "    st.global.f32 [%rd_dptr], %f_da_acc;",
        "ST_BP:",
        "    ld.param.u64 %rd_base, [p_db_part];",
        "    setp.ne.u64 %p_bok, %rd_base, 0;",
        "    @!%p_bok bra DONE;",
        "    add.u64 %rd_dptr, %rd_base, %rd_off;",
        "    st.global.f32 [%rd_dptr], %f_db_acc;",
        "DONE:",
        "    griddepcontrol.launch_dependents;",
        "    ret;",
        "}",
        "",
    ]
    return kname, "\n".join(lines)


def _ssd_head_reduce_f32_ptx(target: str) -> tuple[str, str]:
    """Deterministic PDL Stage-2 per-head coalesced reduction ``[H, G] -> [H]`` (0 float atomics)."""
    tgt = str(target).strip()
    ver = _ptx_version(tgt)
    kname = "m2v3_head_reduce_f32"
    lines = [
        f".version {ver}",
        f".target {tgt}",
        ".address_size 64",
        "",
        f".visible .entry {kname}(",
        "    .param .u64 p_src,",
        "    .param .u64 p_dst,",
        "    .param .u32 p_G",
        ")",
        ".maxntid 256, 1, 1",
        "{",
        "    .shared .align 4 .f32 sm_h[8];",
        "    .reg .pred %p_loop, %p_l0, %p_t0;",
        "    .reg .u32 %r_h, %r_tid, %lane, %warp, %r_G, %r_i;",
        "    .reg .u64 %rd_src, %rd_dst, %rd_h, %rd_row, %rd_off, %rd_ptr, %tmp_rd0, %p_off;",
        "    .reg .f32 %f_acc, %f_v, %sh;",
        "",
        "    mov.u32 %r_h, %ctaid.x;",
        "    mov.u32 %r_tid, %tid.x;",
        "    and.b32 %lane, %r_tid, 31;",
        "    shr.u32 %warp, %r_tid, 5;",
        "    ld.param.u32 %r_G, [p_G];",
        "    ld.param.u64 %rd_src, [p_src];",
        "    mul.wide.u32 %rd_row, %r_h, %r_G;",
        "    shl.b64 %rd_row, %rd_row, 2;",
        "    add.u64 %rd_src, %rd_src, %rd_row;",
        "    mov.f32 %f_acc, 0f00000000;",
        "    mov.u32 %r_i, %r_tid;",
        "    griddepcontrol.wait;",
        "LOOP_I:",
        "    setp.lt.u32 %p_loop, %r_i, %r_G;",
        "    @!%p_loop bra END_I;",
        "    cvt.u64.u32 %rd_off, %r_i;",
        "    shl.b64 %rd_off, %rd_off, 2;",
        "    add.u64 %rd_ptr, %rd_src, %rd_off;",
        "    ld.global.f32 %f_v, [%rd_ptr];",
        "    add.f32 %f_acc, %f_acc, %f_v;",
        "    add.u32 %r_i, %r_i, 256;",
        "    bra LOOP_I;",
        "END_I:",
        *emit_cta_reduce_sum_256("%f_acc", "sm_h", label="AFTER_HRED"),
        "    setp.eq.u32 %p_t0, %r_tid, 0;",
        "    @!%p_t0 bra DONE;",
        "    ld.param.u64 %rd_dst, [p_dst];",
        "    cvt.u64.u32 %rd_h, %r_h;",
        "    shl.b64 %rd_off, %rd_h, 2;",
        "    add.u64 %rd_ptr, %rd_dst, %rd_off;",
        "    st.global.f32 [%rd_ptr], %f_acc;",
        "DONE:",
        "    griddepcontrol.launch_dependents;",
        "    ret;",
        "}",
        "",
    ]
    return kname, "\n".join(lines)


def _ssd_head_reduce2_f32_ptx(target: str) -> tuple[str, str]:
    """Fused deterministic PDL Stage-2 per-head coalesced reduction for 2 buffers ``[H, G] -> [H]``."""
    tgt = str(target).strip()
    ver = _ptx_version(tgt)
    kname = "m2v3_head_reduce2_f32"
    lines = [
        f".version {ver}",
        f".target {tgt}",
        ".address_size 64",
        "",
        f".visible .entry {kname}(",
        "    .param .u64 p_src0,",
        "    .param .u64 p_dst0,",
        "    .param .u64 p_src1,",
        "    .param .u64 p_dst1,",
        "    .param .u32 p_G",
        ")",
        ".maxntid 256, 1, 1",
        "{",
        "    .shared .align 4 .f32 sm_h0[8];",
        "    .shared .align 4 .f32 sm_h1[8];",
        "    .reg .pred %p_loop, %p_l0, %p_t0, %p_ok0, %p_ok1;",
        "    .reg .u32 %r_h, %r_tid, %lane, %warp, %r_G, %r_i;",
        "    .reg .u64 %rd_s0, %rd_d0, %rd_s1, %rd_d1, %rd_h, %rd_row, %rd_off, %rd_ptr, %tmp_rd0, %p_off;",
        "    .reg .f32 %f_a0, %f_a1, %f_v, %sh;",
        "",
        "    mov.u32 %r_h, %ctaid.x;",
        "    mov.u32 %r_tid, %tid.x;",
        "    and.b32 %lane, %r_tid, 31;",
        "    shr.u32 %warp, %r_tid, 5;",
        "    ld.param.u32 %r_G, [p_G];",
        "    ld.param.u64 %rd_s0, [p_src0];",
        "    ld.param.u64 %rd_d0, [p_dst0];",
        "    ld.param.u64 %rd_s1, [p_src1];",
        "    ld.param.u64 %rd_d1, [p_dst1];",
        "    setp.ne.u64 %p_ok0, %rd_d0, 0;",
        "    setp.ne.u64 %p_ok1, %rd_d1, 0;",
        "    mul.wide.u32 %rd_row, %r_h, %r_G;",
        "    shl.b64 %rd_row, %rd_row, 2;",
        "    add.u64 %rd_s0, %rd_s0, %rd_row;",
        "    add.u64 %rd_s1, %rd_s1, %rd_row;",
        "    mov.f32 %f_a0, 0f00000000;",
        "    mov.f32 %f_a1, 0f00000000;",
        "    mov.u32 %r_i, %r_tid;",
        "    griddepcontrol.wait;",
        "LOOP_I:",
        "    setp.lt.u32 %p_loop, %r_i, %r_G;",
        "    @!%p_loop bra END_I;",
        "    cvt.u64.u32 %rd_off, %r_i;",
        "    shl.b64 %rd_off, %rd_off, 2;",
        "    @!%p_ok0 bra DO_1;",
        "    add.u64 %rd_ptr, %rd_s0, %rd_off;",
        "    ld.global.f32 %f_v, [%rd_ptr];",
        "    add.f32 %f_a0, %f_a0, %f_v;",
        "DO_1:",
        "    @!%p_ok1 bra NEXT_I;",
        "    add.u64 %rd_ptr, %rd_s1, %rd_off;",
        "    ld.global.f32 %f_v, [%rd_ptr];",
        "    add.f32 %f_a1, %f_a1, %f_v;",
        "NEXT_I:",
        "    add.u32 %r_i, %r_i, 256;",
        "    bra LOOP_I;",
        "END_I:",
        *emit_cta_reduce_sum_256("%f_a0", "sm_h0", label="AFTER_HRED2_0"),
        *emit_cta_reduce_sum_256("%f_a1", "sm_h1", label="AFTER_HRED2_1"),
        "    setp.eq.u32 %p_t0, %r_tid, 0;",
        "    @!%p_t0 bra DONE;",
        "    cvt.u64.u32 %rd_h, %r_h;",
        "    shl.b64 %rd_off, %rd_h, 2;",
        "    @!%p_ok0 bra ST_1;",
        "    add.u64 %rd_ptr, %rd_d0, %rd_off;",
        "    st.global.f32 [%rd_ptr], %f_a0;",
        "ST_1:",
        "    @!%p_ok1 bra DONE;",
        "    add.u64 %rd_ptr, %rd_d1, %rd_off;",
        "    st.global.f32 [%rd_ptr], %f_a1;",
        "DONE:",
        "    griddepcontrol.launch_dependents;",
        "    ret;",
        "}",
        "",
    ]
    return kname, "\n".join(lines)


def _ssd_skip_silu_fwd_ptx(target: str, *, dt: str, vec2: bool = True) -> tuple[str, str]:
    """Emit multi-row warp-per-row persistent PDL fused ``y = (y_raw + x * D[h]) * silu(z)`` kernel."""
    tgt = str(target).strip()
    ver = _ptx_version(tgt)
    sh = _elem_shift(dt)
    need_h16 = dt == "bfloat16"
    kname = f"m2v3_skip_silu_fwd_{dt}" + ("" if vec2 else "_s")
    p_step = 64 if vec2 else 32
    p_init = ["    shl.b32 %r_p, %lane, 1;"] if vec2 else ["    mov.u32 %r_p, %lane;"]

    if vec2:
        inner = [
            "    ld.param.u64 %rd_base, [p_yraw];",
            "    add.u64 %rd_ptr, %rd_base, %rd_off;",
            *_emit_ld_pair_f32(dt, "%f_yr0", "%f_yr1", "%rd_ptr", "%r_pk0", "%h0", "%h1"),
            "    ld.param.u64 %rd_base, [p_x];",
            "    add.u64 %rd_ptr, %rd_base, %rd_off;",
            *_emit_ld_pair_f32(dt, "%f_x0", "%f_x1", "%rd_ptr", "%r_pk0", "%h0", "%h1"),
            "    ld.param.u64 %rd_base, [p_z];",
            "    add.u64 %rd_ptr, %rd_base, %rd_off;",
            *_emit_ld_pair_f32(dt, "%f_z0", "%f_z1", "%rd_ptr", "%r_pk0", "%h0", "%h1"),
            # Element 0
            "    fma.rn.f32 %f_ypre, %f_x0, %f_D, %f_yr0;",
            *_emit_sigmoid_f32_inline("%f_sig", "%f_z0"),
            "    mul.f32 %f_silu, %f_z0, %f_sig;",
            "    setp.eq.f32 %p_ninf, %f_z0, 0fFF800000;",
            "    selp.f32 %f_silu, 0f00000000, %f_silu, %p_ninf;",
            "    mul.f32 %f_o0, %f_ypre, %f_silu;",
            # Element 1
            "    fma.rn.f32 %f_ypre, %f_x1, %f_D, %f_yr1;",
            *_emit_sigmoid_f32_inline("%f_sig", "%f_z1"),
            "    mul.f32 %f_silu, %f_z1, %f_sig;",
            "    setp.eq.f32 %p_ninf, %f_z1, 0fFF800000;",
            "    selp.f32 %f_silu, 0f00000000, %f_silu, %p_ninf;",
            "    mul.f32 %f_o1, %f_ypre, %f_silu;",
            "    ld.param.u64 %rd_base, [p_out];",
            "    add.u64 %rd_ptr, %rd_base, %rd_off;",
            *_emit_st_pair_f32(dt, "%f_o0", "%f_o1", "%rd_ptr", "%r_pk0"),
        ]
    else:
        inner = [
            "    ld.param.u64 %rd_base, [p_yraw];",
            "    add.u64 %rd_ptr, %rd_base, %rd_off;",
            *emit_ld_elem(dt, "%f_yr0", "%rd_ptr", "%h0"),
            "    ld.param.u64 %rd_base, [p_x];",
            "    add.u64 %rd_ptr, %rd_base, %rd_off;",
            *emit_ld_elem(dt, "%f_x0", "%rd_ptr", "%h0"),
            "    ld.param.u64 %rd_base, [p_z];",
            "    add.u64 %rd_ptr, %rd_base, %rd_off;",
            *emit_ld_elem(dt, "%f_z0", "%rd_ptr", "%h0"),
            "    fma.rn.f32 %f_ypre, %f_x0, %f_D, %f_yr0;",
            *_emit_sigmoid_f32_inline("%f_sig", "%f_z0"),
            "    mul.f32 %f_silu, %f_z0, %f_sig;",
            "    setp.eq.f32 %p_ninf, %f_z0, 0fFF800000;",
            "    selp.f32 %f_silu, 0f00000000, %f_silu, %p_ninf;",
            "    mul.f32 %f_o0, %f_ypre, %f_silu;",
            "    ld.param.u64 %rd_base, [p_out];",
            "    add.u64 %rd_ptr, %rd_base, %rd_off;",
            *emit_st_elem(dt, "%f_o0", "%rd_ptr", "%h0"),
        ]

    lines = [
        f".version {ver}",
        f".target {tgt}",
        ".address_size 64",
        "",
        f".visible .entry {kname}(",
        "    .param .u64 p_yraw,",
        "    .param .u64 p_x,",
        "    .param .u64 p_D,",
        "    .param .u64 p_z,",
        "    .param .u64 p_out,",
        "    .param .u32 p_H,",
        "    .param .u32 p_P,",
        "    .param .u32 p_base,",
        "    .param .u32 p_rem",
        ")",
        ".maxntid 256, 1, 1",
        "{",
        "    .reg .pred %p_oob, %p_ex, %p_cnt, %p_loop, %p_sg, %p_ninf;",
        "    .reg .u32 %r_ctax, %r_ctay, %r_tid, %lane, %warp, %r_H, %r_P, %r_h;",
        "    .reg .u32 %r_base, %r_rem, %r_min, %r_bt, %r_cnt, %r_bth, %r_p;",
        "    .reg .b32 %r_pk0;",
        "    .reg .u64 %rd_bthp, %rd_hp, %rd_base, %rd_off, %rd_ptr, %rd_p;",
        "    .reg .f32 %f_D, %f_yr0, %f_yr1, %f_x0, %f_x1, %f_z0, %f_z1, %f_ypre, %f_sig, %f_silu, %f_o0, %f_o1;",
        "    .reg .f32 %f_sg0, %f_sg1, %f_sg2, %f_sg3;",
        *(["    .reg .b16 %h0, %h1;"] if need_h16 else []),
        "",
        "    ld.param.u32 %r_H, [p_H];",
        "    ld.param.u32 %r_P, [p_P];",
        "    ld.param.u32 %r_base, [p_base];",
        "    ld.param.u32 %r_rem, [p_rem];",
        "    mov.u32 %r_ctax, %ctaid.x;",
        "    mov.u32 %r_ctay, %ctaid.y;",
        "    mov.u32 %r_tid, %tid.x;",
        "    and.b32 %lane, %r_tid, 31;",
        "    shr.u32 %warp, %r_tid, 5;",
        "    mad.lo.u32 %r_h, %r_ctay, 8, %warp;",
        "    griddepcontrol.wait;",
        "    setp.ge.u32 %p_oob, %r_h, %r_H;",
        "    @%p_oob bra DONE;",
        "",
        "    setp.lt.u32 %p_ex, %r_ctax, %r_rem;",
        "    min.u32 %r_min, %r_ctax, %r_rem;",
        "    mad.lo.u32 %r_bt, %r_ctax, %r_base, %r_min;",
        "    selp.u32 %r_cnt, 1, 0, %p_ex;",
        "    add.u32 %r_cnt, %r_cnt, %r_base;",
        "    setp.eq.u32 %p_cnt, %r_cnt, 0;",
        "    @%p_cnt bra DONE;",
        "",
        "    cvt.u64.u32 %rd_off, %r_h;",
        "    shl.b64 %rd_off, %rd_off, 2;",
        "    ld.param.u64 %rd_base, [p_D];",
        "    add.u64 %rd_ptr, %rd_base, %rd_off;",
        "    ld.global.f32 %f_D, [%rd_ptr];",
        "",
        "    mad.lo.u32 %r_bth, %r_bt, %r_H, %r_h;",
        "    mul.wide.u32 %rd_bthp, %r_bth, %r_P;",
        "    mul.wide.u32 %rd_hp, %r_H, %r_P;",
        "",
        "LOOP_BT:",
        *p_init,
        "LOOP_P:",
        "    setp.lt.u32 %p_loop, %r_p, %r_P;",
        "    @!%p_loop bra NEXT_BT;",
        "    cvt.u64.u32 %rd_p, %r_p;",
        "    add.u64 %rd_off, %rd_bthp, %rd_p;",
        f"    shl.b64 %rd_off, %rd_off, {sh};",
        *inner,
        f"    add.u32 %r_p, %r_p, {p_step};",
        "    bra LOOP_P;",
        "NEXT_BT:",
        "    add.u64 %rd_bthp, %rd_bthp, %rd_hp;",
        "    sub.u32 %r_cnt, %r_cnt, 1;",
        "    setp.gt.u32 %p_cnt, %r_cnt, 0;",
        "    @%p_cnt bra LOOP_BT;",
        "DONE:",
        "    griddepcontrol.launch_dependents;",
        "    ret;",
        "}",
        "",
    ]
    return kname, "\n".join(lines)


def _ssd_skip_silu_bwd_elem_ptx(
    target: str,
    *,
    in_dt: str,
    g_dt: str,
    vec2: bool = True,
) -> tuple[str, str]:
    """Emit persistent warp-per-row PDL Stage-1 backward for ``_ssd_skip_silu_gate`` (0 SMEM, 0 atomics)."""
    tgt = str(target).strip()
    ver = _ptx_version(tgt)
    ish, gsh = _elem_shift(in_dt), _elem_shift(g_dt)
    need_h16 = "bfloat16" in (in_dt, g_dt)
    kname = f"m2v3_skip_silu_bwd1_{in_dt}_{g_dt}" + ("" if vec2 else "_s")
    p_step = 64 if vec2 else 32
    p_init = ["    shl.b32 %r_p, %lane, 1;"] if vec2 else ["    mov.u32 %r_p, %lane;"]

    if vec2:
        inner = [
            f"    shl.b64 %rd_inoff, %rd_elem, {ish};",
            f"    shl.b64 %rd_goff, %rd_elem, {gsh};",
            "    ld.param.u64 %rd_base, [p_yraw];",
            "    add.u64 %rd_ptr, %rd_base, %rd_inoff;",
            *_emit_ld_pair_f32(in_dt, "%f_yr0", "%f_yr1", "%rd_ptr", "%r_pk0", "%h0", "%h1"),
            "    ld.param.u64 %rd_base, [p_x];",
            "    add.u64 %rd_ptr, %rd_base, %rd_inoff;",
            *_emit_ld_pair_f32(in_dt, "%f_x0", "%f_x1", "%rd_ptr", "%r_pk0", "%h0", "%h1"),
            "    ld.param.u64 %rd_base, [p_z];",
            "    add.u64 %rd_ptr, %rd_base, %rd_inoff;",
            *_emit_ld_pair_f32(in_dt, "%f_z0", "%f_z1", "%rd_ptr", "%r_pk0", "%h0", "%h1"),
            "    ld.param.u64 %rd_base, [p_dy];",
            "    add.u64 %rd_ptr, %rd_base, %rd_goff;",
            *_emit_ld_pair_f32(g_dt, "%f_dy0", "%f_dy1", "%rd_ptr", "%r_pk0", "%h0", "%h1"),
            # Element 0 -> f_dypre0, f_dz0, accumulate f_acc
            "    fma.rn.f32 %f_ypre, %f_x0, %f_D, %f_yr0;",
            *_emit_sigmoid_f32_inline("%f_sig", "%f_z0", oms_reg="%f_oms"),
            "    mul.f32 %f_silu, %f_z0, %f_sig;",
            "    setp.eq.f32 %p_ninf, %f_z0, 0fFF800000;",
            "    selp.f32 %f_silu, 0f00000000, %f_silu, %p_ninf;",
            "    mul.f32 %f_dypre0, %f_dy0, %f_silu;",
            "    fma.rn.f32 %f_acc, %f_dypre0, %f_x0, %f_acc;",
            "    @!%p_dzok bra ELEM1;",
            f"    max.NaN.f32 %f_zc, %f_z0, {_CLAMP_Z_LO_HEX};",
            f"    min.NaN.f32 %f_zc, %f_zc, {_CLAMP_Z_HI_HEX};",
            "    fma.rn.f32 %f_dsilu, %f_zc, %f_oms, 0f3F800000;",
            "    mul.f32 %f_dsilu, %f_sig, %f_dsilu;",
            "    mul.f32 %f_dz0, %f_dy0, %f_ypre;",
            "    mul.f32 %f_dz0, %f_dz0, %f_dsilu;",
            "ELEM1:",
            # Element 1 -> f_dypre1, f_dz1, accumulate f_acc
            "    fma.rn.f32 %f_ypre, %f_x1, %f_D, %f_yr1;",
            *_emit_sigmoid_f32_inline("%f_sig", "%f_z1", oms_reg="%f_oms"),
            "    mul.f32 %f_silu, %f_z1, %f_sig;",
            "    setp.eq.f32 %p_ninf, %f_z1, 0fFF800000;",
            "    selp.f32 %f_silu, 0f00000000, %f_silu, %p_ninf;",
            "    mul.f32 %f_dypre1, %f_dy1, %f_silu;",
            "    fma.rn.f32 %f_acc, %f_dypre1, %f_x1, %f_acc;",
            "    @!%p_dzok bra ST_G;",
            f"    max.NaN.f32 %f_zc, %f_z1, {_CLAMP_Z_LO_HEX};",
            f"    min.NaN.f32 %f_zc, %f_zc, {_CLAMP_Z_HI_HEX};",
            "    fma.rn.f32 %f_dsilu, %f_zc, %f_oms, 0f3F800000;",
            "    mul.f32 %f_dsilu, %f_sig, %f_dsilu;",
            "    mul.f32 %f_dz1, %f_dy1, %f_ypre;",
            "    mul.f32 %f_dz1, %f_dz1, %f_dsilu;",
            "ST_G:",
            "    @!%p_yrok bra SKIP_YR;",
            "    ld.param.u64 %rd_base, [p_dyraw];",
            "    add.u64 %rd_ptr, %rd_base, %rd_goff;",
            *_emit_st_pair_f32(g_dt, "%f_dypre0", "%f_dypre1", "%rd_ptr", "%r_pk0"),
            "SKIP_YR:",
            "    @!%p_dxok bra SKIP_DX;",
            "    mul.f32 %f_x0, %f_dypre0, %f_D;",
            "    mul.f32 %f_x1, %f_dypre1, %f_D;",
            "    ld.param.u64 %rd_base, [p_dx];",
            "    add.u64 %rd_ptr, %rd_base, %rd_goff;",
            *_emit_st_pair_f32(g_dt, "%f_x0", "%f_x1", "%rd_ptr", "%r_pk0"),
            "SKIP_DX:",
            "    @!%p_dzok bra NEXT_P;",
            "    ld.param.u64 %rd_base, [p_dz];",
            "    add.u64 %rd_ptr, %rd_base, %rd_goff;",
            *_emit_st_pair_f32(g_dt, "%f_dz0", "%f_dz1", "%rd_ptr", "%r_pk0"),
        ]
    else:
        inner = [
            f"    shl.b64 %rd_inoff, %rd_elem, {ish};",
            f"    shl.b64 %rd_goff, %rd_elem, {gsh};",
            "    ld.param.u64 %rd_base, [p_yraw];",
            "    add.u64 %rd_ptr, %rd_base, %rd_inoff;",
            *emit_ld_elem(in_dt, "%f_yr0", "%rd_ptr", "%h0"),
            "    ld.param.u64 %rd_base, [p_x];",
            "    add.u64 %rd_ptr, %rd_base, %rd_inoff;",
            *emit_ld_elem(in_dt, "%f_x0", "%rd_ptr", "%h0"),
            "    ld.param.u64 %rd_base, [p_z];",
            "    add.u64 %rd_ptr, %rd_base, %rd_inoff;",
            *emit_ld_elem(in_dt, "%f_z0", "%rd_ptr", "%h0"),
            "    ld.param.u64 %rd_base, [p_dy];",
            "    add.u64 %rd_ptr, %rd_base, %rd_goff;",
            *emit_ld_elem(g_dt, "%f_dy0", "%rd_ptr", "%h0"),
            "    fma.rn.f32 %f_ypre, %f_x0, %f_D, %f_yr0;",
            *_emit_sigmoid_f32_inline("%f_sig", "%f_z0", oms_reg="%f_oms"),
            "    mul.f32 %f_silu, %f_z0, %f_sig;",
            "    setp.eq.f32 %p_ninf, %f_z0, 0fFF800000;",
            "    selp.f32 %f_silu, 0f00000000, %f_silu, %p_ninf;",
            "    mul.f32 %f_dypre0, %f_dy0, %f_silu;",
            "    fma.rn.f32 %f_acc, %f_dypre0, %f_x0, %f_acc;",
            "    @!%p_yrok bra SKIP_YR;",
            "    ld.param.u64 %rd_base, [p_dyraw];",
            "    add.u64 %rd_ptr, %rd_base, %rd_goff;",
            *emit_st_elem(g_dt, "%f_dypre0", "%rd_ptr", "%h0"),
            "SKIP_YR:",
            "    @!%p_dxok bra SKIP_DX;",
            "    mul.f32 %f_x0, %f_dypre0, %f_D;",
            "    ld.param.u64 %rd_base, [p_dx];",
            "    add.u64 %rd_ptr, %rd_base, %rd_goff;",
            *emit_st_elem(g_dt, "%f_x0", "%rd_ptr", "%h0"),
            "SKIP_DX:",
            "    @!%p_dzok bra NEXT_P;",
            f"    max.NaN.f32 %f_zc, %f_z0, {_CLAMP_Z_LO_HEX};",
            f"    min.NaN.f32 %f_zc, %f_zc, {_CLAMP_Z_HI_HEX};",
            "    fma.rn.f32 %f_dsilu, %f_zc, %f_oms, 0f3F800000;",
            "    mul.f32 %f_dsilu, %f_sig, %f_dsilu;",
            "    mul.f32 %f_dz0, %f_dy0, %f_ypre;",
            "    mul.f32 %f_dz0, %f_dz0, %f_dsilu;",
            "    ld.param.u64 %rd_base, [p_dz];",
            "    add.u64 %rd_ptr, %rd_base, %rd_goff;",
            *emit_st_elem(g_dt, "%f_dz0", "%rd_ptr", "%h0"),
        ]

    lines = [
        f".version {ver}",
        f".target {tgt}",
        ".address_size 64",
        "",
        f".visible .entry {kname}(",
        "    .param .u64 p_yraw,",
        "    .param .u64 p_x,",
        "    .param .u64 p_D,",
        "    .param .u64 p_z,",
        "    .param .u64 p_dy,",
        "    .param .u64 p_dyraw,",
        "    .param .u64 p_dx,",
        "    .param .u64 p_dz,",
        "    .param .u64 p_dD_part,",
        "    .param .u32 p_H,",
        "    .param .u32 p_P,",
        "    .param .u32 p_base,",
        "    .param .u32 p_rem,",
        "    .param .u32 p_G",
        ")",
        ".maxntid 256, 1, 1",
        "{",
        "    .reg .pred %p_oob, %p_ex, %p_cnt, %p_loop, %p_l0, %p_sg, %p_ninf;",
        "    .reg .pred %p_yrok, %p_dxok, %p_dzok, %p_ddok;",
        "    .reg .u32 %r_ctax, %r_ctay, %r_tid, %lane, %warp, %r_H, %r_P, %r_h, %r_G;",
        "    .reg .u32 %r_base, %r_rem, %r_min, %r_bt, %r_cnt, %r_bth, %r_p;",
        "    .reg .b32 %r_pk0;",
        "    .reg .u64 %rd_bthp, %rd_hp, %rd_base, %rd_elem, %rd_inoff, %rd_goff, %rd_ptr, %rd_p;",
        "    .reg .f32 %f_D, %f_yr0, %f_yr1, %f_x0, %f_x1, %f_z0, %f_z1, %f_dy0, %f_dy1;",
        "    .reg .f32 %f_ypre, %f_sig, %f_oms, %f_silu, %f_zc, %f_dsilu;",
        "    .reg .f32 %f_dypre0, %f_dypre1, %f_dz0, %f_dz1, %f_acc, %sh;",
        "    .reg .f32 %f_sg0, %f_sg1, %f_sg2, %f_sg3;",
        *(["    .reg .b16 %h0, %h1;"] if need_h16 else []),
        "",
        "    ld.param.u32 %r_H, [p_H];",
        "    ld.param.u32 %r_P, [p_P];",
        "    ld.param.u32 %r_base, [p_base];",
        "    ld.param.u32 %r_rem, [p_rem];",
        "    ld.param.u32 %r_G, [p_G];",
        "    mov.u32 %r_ctax, %ctaid.x;",
        "    mov.u32 %r_ctay, %ctaid.y;",
        "    mov.u32 %r_tid, %tid.x;",
        "    and.b32 %lane, %r_tid, 31;",
        "    shr.u32 %warp, %r_tid, 5;",
        "    mad.lo.u32 %r_h, %r_ctay, 8, %warp;",
        "    mov.f32 %f_acc, 0f00000000;",
        "    griddepcontrol.wait;",
        "    setp.ge.u32 %p_oob, %r_h, %r_H;",
        "    @%p_oob bra DONE;",
        "",
        "    setp.eq.u32 %p_l0, %lane, 0;",
        "    setp.lt.u32 %p_ex, %r_ctax, %r_rem;",
        "    min.u32 %r_min, %r_ctax, %r_rem;",
        "    mad.lo.u32 %r_bt, %r_ctax, %r_base, %r_min;",
        "    selp.u32 %r_cnt, 1, 0, %p_ex;",
        "    add.u32 %r_cnt, %r_cnt, %r_base;",
        "    setp.eq.u32 %p_cnt, %r_cnt, 0;",
        "    @%p_cnt bra REDUCE_DD;",
        "",
        "    cvt.u64.u32 %rd_inoff, %r_h;",
        "    shl.b64 %rd_inoff, %rd_inoff, 2;",
        "    ld.param.u64 %rd_base, [p_D];",
        "    add.u64 %rd_ptr, %rd_base, %rd_inoff;",
        "    ld.global.f32 %f_D, [%rd_ptr];",
        "",
        "    ld.param.u64 %rd_base, [p_dyraw];",
        "    setp.ne.u64 %p_yrok, %rd_base, 0;",
        "    ld.param.u64 %rd_base, [p_dx];",
        "    setp.ne.u64 %p_dxok, %rd_base, 0;",
        "    ld.param.u64 %rd_base, [p_dz];",
        "    setp.ne.u64 %p_dzok, %rd_base, 0;",
        "",
        "    mad.lo.u32 %r_bth, %r_bt, %r_H, %r_h;",
        "    mul.wide.u32 %rd_bthp, %r_bth, %r_P;",
        "    mul.wide.u32 %rd_hp, %r_H, %r_P;",
        "",
        "LOOP_BT:",
        *p_init,
        "LOOP_P:",
        "    setp.lt.u32 %p_loop, %r_p, %r_P;",
        "    @!%p_loop bra NEXT_BT;",
        "    cvt.u64.u32 %rd_p, %r_p;",
        "    add.u64 %rd_elem, %rd_bthp, %rd_p;",
        *inner,
        "NEXT_P:",
        f"    add.u32 %r_p, %r_p, {p_step};",
        "    bra LOOP_P;",
        "NEXT_BT:",
        "    add.u64 %rd_bthp, %rd_bthp, %rd_hp;",
        "    sub.u32 %r_cnt, %r_cnt, 1;",
        "    setp.gt.u32 %p_cnt, %r_cnt, 0;",
        "    @%p_cnt bra LOOP_BT;",
        "",
        "REDUCE_DD:",
        "    ld.param.u64 %rd_base, [p_dD_part];",
        "    setp.ne.u64 %p_ddok, %rd_base, 0;",
        "    @!%p_ddok bra DONE;",
        *emit_warp_reduce_sum("%f_acc", "%sh"),
        "    @!%p_l0 bra DONE;",
        "    mul.wide.u32 %rd_goff, %r_h, %r_G;",
        "    cvt.u64.u32 %rd_p, %r_ctax;",
        "    add.u64 %rd_goff, %rd_goff, %rd_p;",
        "    shl.b64 %rd_goff, %rd_goff, 2;",
        "    add.u64 %rd_ptr, %rd_base, %rd_goff;",
        "    st.global.f32 [%rd_ptr], %f_acc;",
        "DONE:",
        "    griddepcontrol.launch_dependents;",
        "    ret;",
        "}",
        "",
    ]
    return kname, "\n".join(lines)


def _ssd_doc_reset_prep_fwd_gpu(
    x: Any,
    dt_raw: Any,
    a_neg: Any,
    dt_bias: Any,
    doc_id: Any,
    x_mod: Any,
    dt_mod: Any,
    *,
    t_dim: int,
    h_dim: int,
    p_dim: int,
    reset_decay: float,
    stream: Any = None,
    target: str | None = None,
) -> None:
    bt_dim = int(x.shape[0]) * int(x.shape[1]) if x.ndim == 4 else int(doc_id.numel())
    if bt_dim <= 0 or h_dim <= 0 or p_dim <= 0:
        return
    tgt = str(resolve_target(target))
    xdt = _check_dt(x, "x")
    dtdt = _check_dt(dt_raw, "dt")
    align_req = 4 if xdt == "bfloat16" else 8
    vec2 = ((p_dim & 1) == 0) and _tensor_ptr_aligned(x, align_req) and _tensor_ptr_aligned(x_mod, align_req)
    kn, ptx = _ssd_doc_reset_prep_fwd_ptx(tgt, x_dtype=xdt, dt_dtype=dtdt, vec2=vec2)
    nk = _load_m2_kernel(("doc_rst_fwd_v2", xdt, dtdt, vec2), kn, ptx, tgt)
    num_ctas = min(bt_dim, _FWD_MAX_BT_CTAS)
    base_rows, rem_rows = divmod(bt_dim, num_ctas)
    r_val = float(reset_decay)
    nk.launch(
        grid=(num_ctas, (h_dim + 7) // 8, 1),
        block=(256, 1, 1),
        args=[
            x,
            dt_raw,
            a_neg,
            dt_bias,
            doc_id,
            x_mod,
            dt_mod,
            ("u32", int(t_dim)),
            ("u32", int(h_dim)),
            ("u32", int(p_dim)),
            ("u32", base_rows),
            ("u32", rem_rows),
            ("f32", r_val),
            ("f32", 1.0 / r_val),
        ],
        stream=resolve_stream(ref=x, stream=stream),
        pdl=True,
    )


def _ssd_doc_reset_prep_bwd_gpu(
    x: Any,
    dt_raw: Any,
    a_neg: Any,
    dt_bias: Any,
    doc_id: Any,
    dx_mod: Any,
    ddt_mod: Any,
    dx: Any | None,
    ddt: Any | None,
    da: Any | None,
    db: Any | None,
    da_part: Any,
    db_part: Any,
    *,
    b_dim: int,
    t_dim: int,
    h_dim: int,
    p_dim: int,
    reset_decay: float,
    stream: Any = None,
    target: str | None = None,
) -> None:
    bt_dim = int(b_dim) * int(t_dim)
    if bt_dim <= 0 or h_dim <= 0 or p_dim <= 0:
        return
    tgt = str(resolve_target(target))
    st = resolve_stream(ref=dx_mod, stream=stream)
    xdt = _check_dt(x, "x")
    dxmdt = _check_dt(dx_mod, "dxmod")
    dxdt = _check_dt(dx, "dx") if dx is not None else dxmdt
    dtdt = _check_dt(dt_raw, "dt")
    ddtdt = _check_dt(ddt, "ddt") if ddt is not None else dtdt
    vec2 = (
        ((p_dim & 1) == 0)
        and _tensor_ptr_aligned(x, 4 if xdt == "bfloat16" else 8)
        and _tensor_ptr_aligned(dx_mod, 4 if dxmdt == "bfloat16" else 8)
        and _tensor_ptr_aligned(dx, 4 if dxdt == "bfloat16" else 8)
    )
    if int(da_part.shape[0]) < int(h_dim) or int(db_part.shape[0]) < int(h_dim):
        raise ValueError(
            f"da_part/db_part must have shape [H, G] with H>={h_dim}, got {da_part.shape}, {db_part.shape}"
        )
    num_ctas = min(bt_dim, int(da_part.shape[1]))
    base_rows, rem_rows = divmod(bt_dim, num_ctas)
    r_val = float(reset_decay)
    null = ("u64", 0)
    kn1, ptx1 = _ssd_doc_reset_prep_bwd_elem_ptx(
        tgt, x_dtype=xdt, dx_dtype=dxdt, dt_dtype=dtdt, ddt_dtype=ddtdt, dxm_dtype=dxmdt, vec2=vec2
    )
    nk1 = _load_m2_kernel(("doc_rst_bwd1_v2", xdt, dxmdt, dxdt, dtdt, ddtdt, vec2), kn1, ptx1, tgt)
    nk1.launch(
        grid=(num_ctas, (h_dim + 7) // 8, 1),
        block=(256, 1, 1),
        args=[
            x,
            dt_raw,
            a_neg,
            dt_bias,
            doc_id,
            dx_mod,
            ddt_mod,
            dx if dx is not None else null,
            ddt if ddt is not None else null,
            da_part if da is not None else null,
            db_part if db is not None else null,
            ("u32", int(t_dim)),
            ("u32", int(h_dim)),
            ("u32", int(p_dim)),
            ("u32", base_rows),
            ("u32", rem_rows),
            ("u32", num_ctas),
            ("f32", r_val),
            ("f32", 1.0 / r_val),
        ],
        stream=st,
        pdl=True,
    )
    if da is not None or db is not None:
        kn2, ptx2 = _ssd_head_reduce2_f32_ptx(tgt)
        nk2 = _load_m2_kernel(("head_red2_v2",), kn2, ptx2, tgt)
        nk2.launch(
            grid=(int(h_dim), 1, 1),
            block=(256, 1, 1),
            args=[
                da_part,
                da if da is not None else null,
                db_part,
                db if db is not None else null,
                ("u32", num_ctas),
            ],
            stream=st,
            pdl=True,
        )


def _ssd_skip_silu_fwd_gpu(
    y_raw: Any,
    x: Any,
    d_skip: Any,
    z: Any,
    out: Any,
    *,
    h_dim: int,
    p_dim: int,
    stream: Any = None,
    target: str | None = None,
) -> None:
    bt_dim = int(y_raw.shape[0]) * int(y_raw.shape[1])
    if bt_dim <= 0 or h_dim <= 0 or p_dim <= 0:
        return
    tgt = str(resolve_target(target))
    dt = _check_dt(y_raw, "y_raw")
    align_req = 4 if dt == "bfloat16" else 8
    vec2 = (
        ((p_dim & 1) == 0)
        and _tensor_ptr_aligned(y_raw, align_req)
        and _tensor_ptr_aligned(x, align_req)
        and _tensor_ptr_aligned(z, align_req)
        and _tensor_ptr_aligned(out, align_req)
    )
    kn, ptx = _ssd_skip_silu_fwd_ptx(tgt, dt=dt, vec2=vec2)
    nk = _load_m2_kernel(("skip_silu_fwd_v2", dt, vec2), kn, ptx, tgt)
    num_ctas = min(bt_dim, _FWD_MAX_BT_CTAS)
    base_rows, rem_rows = divmod(bt_dim, num_ctas)
    nk.launch(
        grid=(num_ctas, (h_dim + 7) // 8, 1),
        block=(256, 1, 1),
        args=[
            y_raw,
            x,
            d_skip,
            z,
            out,
            ("u32", int(h_dim)),
            ("u32", int(p_dim)),
            ("u32", base_rows),
            ("u32", rem_rows),
        ],
        stream=resolve_stream(ref=y_raw, stream=stream),
        pdl=True,
    )


def _ssd_skip_silu_bwd_gpu(
    y_raw: Any,
    x: Any,
    d_skip: Any,
    z: Any,
    dy: Any,
    dy_raw: Any | None,
    dx: Any | None,
    dz: Any | None,
    dd_out: Any | None,
    dd_part: Any,
    *,
    b_dim: int,
    t_dim: int,
    h_dim: int,
    p_dim: int,
    stream: Any = None,
    target: str | None = None,
) -> None:
    bt_dim = int(b_dim) * int(t_dim)
    if bt_dim <= 0 or h_dim <= 0 or p_dim <= 0:
        return
    tgt = str(resolve_target(target))
    st = resolve_stream(ref=dy, stream=stream)
    idt = _check_dt(y_raw, "y_raw")
    gdt = _check_dt(dy, "dy")
    in_align = 4 if idt == "bfloat16" else 8
    g_align = 4 if gdt == "bfloat16" else 8
    vec2 = (
        ((p_dim & 1) == 0)
        and _tensor_ptr_aligned(y_raw, in_align)
        and _tensor_ptr_aligned(x, in_align)
        and _tensor_ptr_aligned(z, in_align)
        and _tensor_ptr_aligned(dy, g_align)
        and _tensor_ptr_aligned(dy_raw, g_align)
        and _tensor_ptr_aligned(dx, g_align)
        and _tensor_ptr_aligned(dz, g_align)
    )
    if int(dd_part.shape[0]) < int(h_dim):
        raise ValueError(f"dd_part must have shape [H, G] with H>={h_dim}, got {dd_part.shape}")
    num_ctas = min(bt_dim, int(dd_part.shape[1]))
    base_rows, rem_rows = divmod(bt_dim, num_ctas)
    null = ("u64", 0)
    kn1, ptx1 = _ssd_skip_silu_bwd_elem_ptx(tgt, in_dt=idt, g_dt=gdt, vec2=vec2)
    nk1 = _load_m2_kernel(("skip_silu_bwd1_v2", idt, gdt, vec2), kn1, ptx1, tgt)
    nk1.launch(
        grid=(num_ctas, (h_dim + 7) // 8, 1),
        block=(256, 1, 1),
        args=[
            y_raw,
            x,
            d_skip,
            z,
            dy,
            dy_raw if dy_raw is not None else null,
            dx if dx is not None else null,
            dz if dz is not None else null,
            dd_part if dd_out is not None else null,
            ("u32", int(h_dim)),
            ("u32", int(p_dim)),
            ("u32", base_rows),
            ("u32", rem_rows),
            ("u32", num_ctas),
        ],
        stream=st,
        pdl=True,
    )
    if dd_out is not None:
        kn2, ptx2 = _ssd_head_reduce_f32_ptx(tgt)
        nk2 = _load_m2_kernel(("head_red_v2",), kn2, ptx2, tgt)
        nk2.launch(
            grid=(int(h_dim), 1, 1),
            block=(256, 1, 1),
            args=[dd_part, dd_out, ("u32", num_ctas)],
            stream=st,
            pdl=True,
        )


def _softplus_f64(u: np.ndarray) -> np.ndarray:
    return np.maximum(u, 0.0) + np.log1p(np.exp(-np.abs(u)))


def _sigmoid_f64(u: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    e = np.exp(-np.abs(u))
    inv = 1.0 / (1.0 + e)
    sig = np.where(u >= 0.0, inv, e * inv)
    oms = np.where(u >= 0.0, e * inv, inv)
    return sig, oms


def _ssd_doc_reset_prep(
    x: ag.Var,
    dt_raw: ag.Var,
    a_neg: ag.Var,
    dt_bias: ag.Var,
    doc_id: ag.Var,
    *,
    reset_decay: float = DEFAULT_SSD_RESET_DECAY,
) -> tuple[ag.Var, ag.Var]:
    """Reset Mamba-2 SSD hidden state across packed ``doc_id`` boundaries with exact gradients."""
    b_dim, t_dim, h_dim, p_dim = (int(v) for v in x.shape)
    bt_dim = b_dim * t_dim
    r_val = float(reset_decay)
    if r_val <= 0.0:
        raise ValueError(f"reset_decay must be > 0, got {r_val}")

    doc_sg = ag.stop_gradient(doc_id)
    xn, dtn, an, dbn, docn = x.name, dt_raw.name, a_neg.name, dt_bias.name, doc_sg.name
    part_state: dict[str, Any] = {}

    def _fwd_np(ctx: dict[str, np.ndarray], outs: tuple[str, ...]) -> None:
        xv = ctx[xn].astype(np.float64)
        dtv = ctx[dtn].astype(np.float64)
        av = ctx[an].astype(np.float64)
        dbv = ctx[dbn].astype(np.float64)
        docv = ctx[docn].astype(np.int32)

        is_pad = docv < 0
        is_bnd = np.zeros((b_dim, t_dim), dtype=bool)
        if t_dim > 1:
            is_bnd[:, 1:] = docv[:, 1:] != docv[:, :-1]
        is_rst = is_pad | is_bnd

        u = dtv + dbv[None, None, :]
        dt_orig = _softplus_f64(u)
        neg_a = np.maximum(-av, 1e-4)
        dt_rst = r_val / neg_a

        dt_mod = np.where(is_rst[:, :, None], dt_rst[None, None, :], dt_orig)
        scale = np.where(is_pad[:, :, None], 0.0, np.where(is_rst[:, :, None], dt_orig / dt_rst[None, None, :], 1.0))
        x_mod = xv * scale[:, :, :, None]
        ctx[outs[0]][...] = x_mod.astype(ctx[outs[0]].dtype)
        ctx[outs[1]][...] = dt_mod.astype(ctx[outs[1]].dtype)

    def _bwd_np(
        ctx: dict[str, np.ndarray],
        douts: tuple[str, ...],
        dins: tuple[str | None, ...],
    ) -> None:
        xv = ctx[xn].astype(np.float64)
        dtv = ctx[dtn].astype(np.float64)
        av = ctx[an].astype(np.float64)
        dbv = ctx[dbn].astype(np.float64)
        docv = ctx[docn].astype(np.int32)

        dxm = ctx[douts[0]].astype(np.float64)
        ddtm = ctx[douts[1]].astype(np.float64)

        is_pad = docv < 0
        is_bnd = np.zeros((b_dim, t_dim), dtype=bool)
        if t_dim > 1:
            is_bnd[:, 1:] = docv[:, 1:] != docv[:, :-1]
        is_rst = is_pad | is_bnd

        u = dtv + dbv[None, None, :]
        dt_orig = _softplus_f64(u)
        sig_u, _ = _sigmoid_f64(u)
        gt_min = (-av) > 1e-4
        neg_a = np.maximum(-av, 1e-4)
        dt_rst = r_val / neg_a

        scale = np.where(is_pad[:, :, None], 0.0, np.where(is_rst[:, :, None], dt_orig / dt_rst[None, None, :], 1.0))
        if dins[0] is not None:
            ctx[dins[0]][...] = (dxm * scale[:, :, :, None]).astype(ctx[dins[0]].dtype)

        dot_dx_x = np.sum(dxm * xv, axis=-1)  # [B, T, H]
        d_dt_orig = np.where(
            is_pad[:, :, None],
            0.0,
            np.where(is_rst[:, :, None], dot_dx_x * (neg_a[None, None, :] / r_val), ddtm),
        )
        du = d_dt_orig * sig_u

        if dins[1] is not None:
            ctx[dins[1]][...] = du.astype(ctx[dins[1]].dtype)
        if dins[2] is not None:
            da_pad = ddtm * (r_val / (neg_a * neg_a))[None, None, :]
            da_bnd = da_pad - dot_dx_x * (dt_orig / r_val)
            da_all = np.where(is_rst[:, :, None], np.where(is_pad[:, :, None], da_pad, da_bnd), 0.0)
            da_h = np.where(gt_min, np.sum(da_all, axis=(0, 1)), 0.0)
            ctx[dins[2]][...] = da_h.astype(ctx[dins[2]].dtype)
        if dins[3] is not None:
            ctx[dins[3]][...] = np.sum(du, axis=(0, 1)).astype(ctx[dins[3]].dtype)

    def _fwd_gpu(ctx: dict[str, Any], ins: tuple[str, ...], outs: tuple[str, ...]) -> None:
        _ssd_doc_reset_prep_fwd_gpu(
            ctx[ins[0]],
            ctx[ins[1]],
            ctx[ins[2]],
            ctx[ins[3]],
            ctx[ins[4]],
            ctx[outs[0]],
            ctx[outs[1]],
            t_dim=t_dim,
            h_dim=h_dim,
            p_dim=p_dim,
            reset_decay=r_val,
        )

    def _bwd_gpu(
        ctx: dict[str, Any],
        ins: tuple[str, ...],
        _outs: tuple[str, ...],
        douts: tuple[str, ...],
        dins: tuple[str | None, ...],
    ) -> None:
        import sleek

        if "da_part" not in part_state:
            num_ctas = max(1, min(bt_dim, _BWD_PART_MAX_CTAS))
            part_state["da_part"] = sleek.zeros(h_dim, num_ctas, dtype=sleek.float32, device="cuda")
            part_state["db_part"] = sleek.zeros(h_dim, num_ctas, dtype=sleek.float32, device="cuda")

        _ssd_doc_reset_prep_bwd_gpu(
            ctx[ins[0]],
            ctx[ins[1]],
            ctx[ins[2]],
            ctx[ins[3]],
            ctx[ins[4]],
            ctx[douts[0]],
            ctx[douts[1]],
            ctx[dins[0]] if dins[0] is not None else None,
            ctx[dins[1]] if dins[1] is not None else None,
            ctx[dins[2]] if dins[2] is not None else None,
            ctx[dins[3]] if dins[3] is not None else None,
            part_state["da_part"],
            part_state["db_part"],
            b_dim=b_dim,
            t_dim=t_dim,
            h_dim=h_dim,
            p_dim=p_dim,
            reset_decay=r_val,
        )

    x_mod, dt_mod = ag.custom_vjp(
        "mamba2_ssd_doc_reset_prep",
        inputs=(x, dt_raw, a_neg, dt_bias, doc_sg),
        out_specs=(("ssd_x_mod", x.shape, x.dtype), ("ssd_dt_mod", dt_raw.shape, "float32")),
        fwd_numpy=_fwd_np,
        bwd_numpy=_bwd_np,
        fwd_gpu=_fwd_gpu,
        bwd_gpu=_bwd_gpu,
        saved_input_indices=(0, 1, 2, 3, 4),
        deterministic=True,
        **_custom_vjp_bf16_kw(),
    )
    return x_mod, dt_mod


def _ssd_skip_silu_gate(y_raw: ag.Var, x: ag.Var, d_skip: ag.Var, z: ag.Var) -> ag.Var:
    """Compute ``y = (y_raw + x * D) * silu(z)`` with zero-atomic deterministic GPU backward."""
    b_dim, t_dim, h_dim, p_dim = (int(v) for v in y_raw.shape)
    bt_dim = b_dim * t_dim
    yrn, xn, dn, zn = y_raw.name, x.name, d_skip.name, z.name
    part_state: dict[str, Any] = {}

    def _fwd_np(ctx: dict[str, np.ndarray], outs: tuple[str, ...]) -> None:
        yr = ctx[yrn].astype(np.float64)
        xv = ctx[xn].astype(np.float64)
        dv = ctx[dn].astype(np.float64)
        zv = ctx[zn].astype(np.float64)
        y_pre = yr + xv * dv[None, None, :, None]
        sig_z, _ = _sigmoid_f64(zv)
        silu_z = np.where(np.isneginf(zv), 0.0, zv * sig_z)
        ctx[outs[0]][...] = (y_pre * silu_z).astype(ctx[outs[0]].dtype)

    def _bwd_np(
        ctx: dict[str, np.ndarray],
        douts: tuple[str, ...],
        dins: tuple[str | None, ...],
    ) -> None:
        yr = ctx[yrn].astype(np.float64)
        xv = ctx[xn].astype(np.float64)
        dv = ctx[dn].astype(np.float64)
        zv = ctx[zn].astype(np.float64)
        dy = ctx[douts[0]].astype(np.float64)

        y_pre = yr + xv * dv[None, None, :, None]
        sig_z, oms_z = _sigmoid_f64(zv)
        silu_z = np.where(np.isneginf(zv), 0.0, zv * sig_z)
        zc = np.clip(zv, -100.0, 100.0)
        dsilu_z = sig_z * (1.0 + zc * oms_z)

        dy_pre = dy * silu_z
        if dins[0] is not None:
            ctx[dins[0]][...] = dy_pre.astype(ctx[dins[0]].dtype)
        if dins[1] is not None:
            ctx[dins[1]][...] = (dy_pre * dv[None, None, :, None]).astype(ctx[dins[1]].dtype)
        if dins[2] is not None:
            ctx[dins[2]][...] = np.sum(dy_pre * xv, axis=(0, 1, 3)).astype(ctx[dins[2]].dtype)
        if dins[3] is not None:
            ctx[dins[3]][...] = (dy * y_pre * dsilu_z).astype(ctx[dins[3]].dtype)

    def _fwd_gpu(ctx: dict[str, Any], ins: tuple[str, ...], outs: tuple[str, ...]) -> None:
        _ssd_skip_silu_fwd_gpu(
            ctx[ins[0]],
            ctx[ins[1]],
            ctx[ins[2]],
            ctx[ins[3]],
            ctx[outs[0]],
            h_dim=h_dim,
            p_dim=p_dim,
        )

    def _bwd_gpu(
        ctx: dict[str, Any],
        ins: tuple[str, ...],
        _outs: tuple[str, ...],
        douts: tuple[str, ...],
        dins: tuple[str | None, ...],
    ) -> None:
        import sleek

        if "dd_part" not in part_state:
            num_ctas = max(1, min(bt_dim, _BWD_PART_MAX_CTAS))
            part_state["dd_part"] = sleek.zeros(h_dim, num_ctas, dtype=sleek.float32, device="cuda")

        _ssd_skip_silu_bwd_gpu(
            ctx[ins[0]],
            ctx[ins[1]],
            ctx[ins[2]],
            ctx[ins[3]],
            ctx[douts[0]],
            ctx[dins[0]] if dins[0] is not None else None,
            ctx[dins[1]] if dins[1] is not None else None,
            ctx[dins[3]] if dins[3] is not None else None,
            ctx[dins[2]] if dins[2] is not None else None,
            part_state["dd_part"],
            b_dim=b_dim,
            t_dim=t_dim,
            h_dim=h_dim,
            p_dim=p_dim,
        )

    (out,) = ag.custom_vjp(
        "mamba2_ssd_skip_silu_gate",
        inputs=(y_raw, x, d_skip, z),
        out_specs=(("ssd_y_gated", y_raw.shape, y_raw.dtype),),
        fwd_numpy=_fwd_np,
        bwd_numpy=_bwd_np,
        fwd_gpu=_fwd_gpu,
        bwd_gpu=_bwd_gpu,
        saved_input_indices=(0, 1, 2, 3),
        deterministic=True,
        **_custom_vjp_bf16_kw(),
    )
    return out


# ---------------------------------------------------------------------------
# Opt-in MXFP8 Byte-Stage Projection Hook (Public sleek.dsl MX8 + Exact Oracle)
# ---------------------------------------------------------------------------


def _build_e4m3fn_lut() -> np.ndarray:
    """256-entry exact IEEE-style FP8 E4M3FN decode LUT (bias=7, no inf, 0x7F/0xFF=NaN)."""
    lut = np.empty(256, dtype=np.float32)
    for code in range(256):
        sign = -1.0 if (code & 0x80) else 1.0
        exp = (code >> 3) & 0x0F
        mant = code & 0x07
        if exp == 0x0F and mant == 0x07:
            lut[code] = np.nan
        elif exp == 0:
            lut[code] = sign * (mant / 8.0) * (2.0**-6)
        else:
            lut[code] = sign * (1.0 + mant / 8.0) * (2.0 ** (exp - 7))
    return lut


_E4M3FN_LUT = _build_e4m3fn_lut()
_E4M3FN_POS_VALS = _E4M3FN_LUT[:127].copy()  # 0..126 monotonic in [0, 448]


def _e4m3fn_round_satfinite(x: np.ndarray) -> np.ndarray:
    """Round FP32 array to nearest-even finite E4M3FN values (saturating at +-448, preserving NaN)."""
    xf = np.asarray(x, dtype=np.float32)
    is_nan = np.isnan(xf)
    sign = np.signbit(xf)
    ax = np.clip(np.abs(np.where(is_nan, 0.0, xf)), 0.0, 448.0).astype(np.float32)
    idx_hi = np.searchsorted(_E4M3FN_POS_VALS, ax, side="left")
    idx_hi = np.clip(idx_hi, 0, 126)
    idx_lo = np.maximum(idx_hi - 1, 0)
    v_lo = _E4M3FN_POS_VALS[idx_lo]
    v_hi = _E4M3FN_POS_VALS[idx_hi]
    d_lo = ax - v_lo
    d_hi = v_hi - ax
    # Round-to-nearest-even tie break (even code has LSB == 0)
    choose_hi = (d_hi < d_lo) | ((d_hi == d_lo) & ((idx_hi & 1) == 0))
    mag = np.where(choose_hi, v_hi, v_lo)
    out = np.where(sign, -mag, mag).astype(np.float32)
    return np.where(is_nan, np.float32(np.nan), out)


def mxfp8_quantize_dequantize_numpy(v: np.ndarray, *, axis: int = -1) -> np.ndarray:
    """Exact OCP MXFP8 (E4M3FN + UE8M0 per-32 block) quantize -> dequantize CPU oracle.

    Matches Sleek's ``MX8`` (``FORMATS["mxfp8"]``) E4M3FN / UE8M0 round-up-scale contract bit-for-bit
    without importing any private ``sleek._*`` module.
    """
    arr = np.asarray(v, dtype=np.float32)
    w = np.moveaxis(arr, axis, -1)
    orig_shape = w.shape
    k = int(orig_shape[-1])
    rows = int(math.prod(orig_shape[:-1]))
    w2 = w.reshape(rows, k)
    kp = ((k + 31) // 32) * 32
    if kp != k:
        w2 = np.concatenate([w2, np.zeros((rows, kp - k), dtype=np.float32)], axis=1)
    blocks = w2.reshape(rows, kp // 32, 32)

    with np.errstate(invalid="ignore", divide="ignore", over="ignore", under="ignore"):
        amax = np.max(np.abs(blocks), axis=-1)  # [rows, nblk]
        # UE8M0 round-up exponent matching OCP MXFP8 / Sleek mx_scale(amax, emax=448.0)
        q_ratio = np.divide(amax, np.float32(448.0), dtype=np.float32)
        bits = q_ratio.view(np.uint32)
        exp_raw = (bits >> np.uint32(23)) & np.uint32(0xFF)
        mant = bits & np.uint32(0x7FFFFF)
        non_fin = ~np.isfinite(q_ratio)
        is_zero = amax == np.float32(0.0)
        # Round scale up to next power of 2 when mantissa != 0
        e_byte = np.where(mant != 0, np.minimum(exp_raw + np.uint32(1), np.uint32(254)), exp_raw)
        e_byte = np.where(is_zero, np.uint32(0), e_byte)
        e_byte = np.where(non_fin, np.uint32(255), e_byte).astype(np.uint8)

        inv_scale = np.ldexp(np.float32(1.0), 127 - e_byte.astype(np.int64)).astype(np.float32)
        scale_val = np.ldexp(np.float32(1.0), e_byte.astype(np.int64) - 127).astype(np.float32)
        scale_val = np.where(e_byte == 255, np.float32(np.nan), scale_val)

        scaled = np.multiply(blocks, inv_scale[..., None], dtype=np.float32)
        q_vals = _e4m3fn_round_satfinite(scaled)
        q_vals = np.where((e_byte == 255)[..., None], np.float32(np.nan), q_vals)
        deq = np.multiply(q_vals, scale_val[..., None], dtype=np.float32)

    out = deq.reshape(rows, kp)[:, :k].reshape(orig_shape)
    return np.moveaxis(out, -1, axis).astype(np.float32)


def _mxfp8_sf_bytes(rows: int, cols: int) -> int:
    """CUTLASS ``128x4`` blocked E8M0 scale buffer length in bytes for ``[rows, cols]`` along ``cols``."""
    return ((int(rows) + 127) // 128) * ((int(cols) + 127) // 128) * 512


_MX8_COMPILED_CACHE: dict[tuple[str, str], Any] = {}


def mxfp8_linear_programs() -> dict[str, Any]:
    """Return the public ``sleek.dsl`` ``@kernel`` programs backing ``mxfp8_linear``."""
    from sleek.dsl import BF16, F32, MX8, dims, kernel

    M, N, K = dims(M=None, N=None, K=None)

    def _mk(name: str, ann: dict[str, Any], fn: Any) -> Any:
        fn.__annotations__ = ann
        return kernel(name=name)(fn)

    def qrows(x):
        return {"q": MX8.along(K)(x)}

    def qcols(x):
        return {"q": MX8.along(M)(x)}

    def dual_q(x):
        return {"qr": MX8.along(K)(x), "qc": MX8.along(M)(x)}

    def fwd_bf16(a, b):
        return {"c": BF16(a @ b.T)}

    def dx_bf16(a, b):
        return {"c": BF16(a @ b.T)}

    def dw_f32(a, b):
        return {"c": F32(a @ b.T)}

    return {
        "qrows": _mk("m2v3_mx8_qrows", {"x": BF16[M, K]}, qrows),
        "qcols": _mk("m2v3_mx8_qcols", {"x": BF16[M, K]}, qcols),
        "dual_q": _mk("m2v3_mx8_dual_q", {"x": BF16[M, K]}, dual_q),
        "fwd_bf16": _mk("m2v3_mx8_fwd_bf16", {"a": MX8[M, K], "b": MX8[N, K]}, fwd_bf16),
        "dx_bf16": _mk("m2v3_mx8_dx_bf16", {"a": MX8[M, K], "b": MX8.along(K)[N, K].major(N)}, dx_bf16),
        "dw_f32": _mk(
            "m2v3_mx8_dw_f32",
            {"a": MX8.along(K)[M, K].major(M), "b": MX8.along(K)[N, K].major(N)},
            dw_f32,
        ),
    }


def _get_compiled_mx8_kernels(target: str) -> dict[str, Any]:
    import sleek

    progs = mxfp8_linear_programs()
    out: dict[str, Any] = {}
    for name, prog in progs.items():
        ckey = (target, name)
        hit = _MX8_COMPILED_CACHE.get(ckey)
        if hit is None:
            hit = sleek.compile(prog, target=target, allow_spill=False)
            _MX8_COMPILED_CACHE[ckey] = hit
        out[name] = hit
    return out


def mxfp8_linear(x: ag.Var, w: ag.Var) -> ag.Var:
    """Opt-in Blackwell MXFP8 linear ``y = x @ w.T`` via public ``sleek.dsl`` ``MX8`` + CPU oracle.

    Requires ``M % 32 == 0``, ``N % 32 == 0``, and ``K % 32 == 0`` (satisfied by ``in_proj_zxbc``
    when ``split_dt_proj=True`` and by ``out_proj``).
    """
    if x.ndim != 2 or w.ndim != 2 or int(x.shape[1]) != int(w.shape[1]):
        raise ValueError(f"mxfp8_linear expects x:[M, K], w:[N, K], got {x.shape}, {w.shape}")
    m_dim, k_dim = int(x.shape[0]), int(x.shape[1])
    n_dim = int(w.shape[0])
    if (m_dim % 32) != 0 or (n_dim % 32) != 0 or (k_dim % 32) != 0:
        raise ValueError(
            f"mxfp8_linear requires M, N, K to be multiples of 32 (MXFP8 block size), "
            f"got M={m_dim}, N={n_dim}, K={k_dim}"
        )

    xn, wn = x.name, w.name
    gpu_ws: dict[str, Any] = {}

    def _fwd_np(ctx: dict[str, np.ndarray], outs: tuple[str, ...]) -> None:
        xq = mxfp8_quantize_dequantize_numpy(ctx[xn], axis=1).astype(np.float64)
        wq = mxfp8_quantize_dequantize_numpy(ctx[wn], axis=1).astype(np.float64)
        ctx[outs[0]][...] = (xq @ wq.T).astype(ctx[outs[0]].dtype)

    def _bwd_np(
        ctx: dict[str, np.ndarray],
        douts: tuple[str, ...],
        dins: tuple[str | None, ...],
    ) -> None:
        dy = ctx[douts[0]]
        if dins[0] is not None:
            dy_q = mxfp8_quantize_dequantize_numpy(dy, axis=1).astype(np.float64)
            w_qc = mxfp8_quantize_dequantize_numpy(ctx[wn], axis=0).astype(np.float64)
            ctx[dins[0]][...] = (dy_q @ w_qc).astype(ctx[dins[0]].dtype)
        if dins[1] is not None:
            dy_qc = mxfp8_quantize_dequantize_numpy(dy, axis=0).astype(np.float64)
            x_qc = mxfp8_quantize_dequantize_numpy(ctx[xn], axis=0).astype(np.float64)
            ctx[dins[1]][...] = (dy_qc.T @ x_qc).astype(ctx[dins[1]].dtype)

    def _ensure_gpu_ws() -> dict[str, Any]:
        if gpu_ws:
            return gpu_ws
        import sleek

        tgt = str(resolve_target(None))
        ks = _get_compiled_mx8_kernels(tgt)
        gpu_ws.update(
            {
                "ks": ks,
                "x_qr": sleek.zeros(m_dim, k_dim, dtype=sleek.float8_e4m3fn, device="cuda"),
                "x_sfr": sleek.zeros(_mxfp8_sf_bytes(m_dim, k_dim), dtype=sleek.float8_e8m0fnu, device="cuda"),
                "x_qc": sleek.zeros(m_dim, k_dim, dtype=sleek.float8_e4m3fn, device="cuda"),
                "x_sfc": sleek.zeros(_mxfp8_sf_bytes(k_dim, m_dim), dtype=sleek.float8_e8m0fnu, device="cuda"),
                "w_qr": sleek.zeros(n_dim, k_dim, dtype=sleek.float8_e4m3fn, device="cuda"),
                "w_sfr": sleek.zeros(_mxfp8_sf_bytes(n_dim, k_dim), dtype=sleek.float8_e8m0fnu, device="cuda"),
                "w_qc": sleek.zeros(n_dim, k_dim, dtype=sleek.float8_e4m3fn, device="cuda"),
                "w_sfc": sleek.zeros(_mxfp8_sf_bytes(k_dim, n_dim), dtype=sleek.float8_e8m0fnu, device="cuda"),
                "dy_bf16": sleek.zeros(m_dim, n_dim, dtype=sleek.bfloat16, device="cuda"),
                "dy_qr": sleek.zeros(m_dim, n_dim, dtype=sleek.float8_e4m3fn, device="cuda"),
                "dy_sfr": sleek.zeros(_mxfp8_sf_bytes(m_dim, n_dim), dtype=sleek.float8_e8m0fnu, device="cuda"),
                "dy_qc": sleek.zeros(m_dim, n_dim, dtype=sleek.float8_e4m3fn, device="cuda"),
                "dy_sfc": sleek.zeros(_mxfp8_sf_bytes(n_dim, m_dim), dtype=sleek.float8_e8m0fnu, device="cuda"),
                "dx_bf16": sleek.zeros(m_dim, k_dim, dtype=sleek.bfloat16, device="cuda"),
                "dw_f32": sleek.zeros(n_dim, k_dim, dtype=sleek.float32, device="cuda"),
            }
        )
        return gpu_ws

    def _fwd_gpu(ctx: dict[str, Any], ins: tuple[str, ...], outs: tuple[str, ...]) -> None:
        ws = _ensure_gpu_ws()
        ks = ws["ks"]
        st = resolve_stream(ref=ctx[ins[0]])
        ks["qrows"](x=ctx[ins[0]], q=ws["x_qr"], q_sf=ws["x_sfr"], stream=st)
        ks["qrows"](x=ctx[ins[1]], q=ws["w_qr"], q_sf=ws["w_sfr"], stream=st)
        ks["fwd_bf16"](a=ws["x_qr"], a_sf=ws["x_sfr"], b=ws["w_qr"], b_sf=ws["w_sfr"], c=ctx[outs[0]], stream=st)

    def _bwd_gpu(
        ctx: dict[str, Any],
        ins: tuple[str, ...],
        _outs: tuple[str, ...],
        douts: tuple[str, ...],
        dins: tuple[str | None, ...],
    ) -> None:
        if dins[0] is None and dins[1] is None:
            return
        ws = _ensure_gpu_ws()
        ks = ws["ks"]
        st = resolve_stream(ref=ctx[douts[0]])
        dy_t = ctx[douts[0]]
        if dtype_name(dy_t) == "bfloat16":
            dy16 = dy_t
        else:
            cast_tensor_gpu(dy_t, ws["dy_bf16"], stream=st)
            dy16 = ws["dy_bf16"]
        ks["dual_q"](
            x=dy16, qr=ws["dy_qr"], qr_sf=ws["dy_sfr"], qc=ws["dy_qc"], qc_sf=ws["dy_sfc"], stream=st
        )
        if dins[0] is not None:
            ks["qcols"](x=ctx[ins[1]], q=ws["w_qc"], q_sf=ws["w_sfc"], stream=st)
            dx_dst = ctx[dins[0]]
            dx_out = dx_dst if dtype_name(dx_dst) == "bfloat16" else ws["dx_bf16"]
            ks["dx_bf16"](
                a=ws["dy_qr"], a_sf=ws["dy_sfr"], b=ws["w_qc"].T, b_sf=ws["w_sfc"], c=dx_out, stream=st
            )
            if dx_out is not dx_dst:
                cast_tensor_gpu(dx_out, dx_dst, stream=st)
        if dins[1] is not None:
            ks["qcols"](x=ctx[ins[0]], q=ws["x_qc"], q_sf=ws["x_sfc"], stream=st)
            dw_dst = ctx[dins[1]]
            dw_out = dw_dst if dtype_name(dw_dst) == "float32" else ws["dw_f32"]
            ks["dw_f32"](
                a=ws["dy_qc"].T, a_sf=ws["dy_sfc"], b=ws["x_qc"].T, b_sf=ws["x_sfc"], c=dw_out, stream=st
            )
            if dw_out is not dw_dst:
                cast_tensor_gpu(dw_out, dw_dst, stream=st)

    (y,) = ag.custom_vjp(
        "mamba2_mxfp8_linear",
        inputs=(x, w),
        out_specs=(("mx8_lin_y", (m_dim, n_dim), x.dtype),),
        fwd_numpy=_fwd_np,
        bwd_numpy=_bwd_np,
        fwd_gpu=_fwd_gpu,
        bwd_gpu=_bwd_gpu,
        saved_input_indices=(0, 1),
        deterministic=True,
        **_custom_vjp_bf16_kw(),
    )
    return y


def compile_all_mamba2_v3_ptx(
    targets: tuple[str, ...] = BLACKWELL_TARGETS,
    *,
    include_fallbacks: bool = False,
) -> dict[str, dict[str, dict[str, int]]]:
    """Offline ``$0.00`` CPU compile + strict ``allow_spill=False, lint=True`` audit across Blackwell targets."""
    report: dict[str, dict[str, dict[str, int]]] = {}
    for tgt in targets:
        emitters: list[tuple[str, str]] = [
            split_channels_2_ptx(tgt, in_dtype="bfloat16", out_dtype="bfloat16"),
            split_channels_2_ptx(tgt, in_dtype="float32", out_dtype="float32"),
            concat_channels_2_ptx(tgt, in_dtype="bfloat16", out_dtype="bfloat16"),
            concat_channels_2_ptx(tgt, in_dtype="float32", out_dtype="float32"),
            concat_channels_2_ptx(tgt, in_dtype="float32", out_dtype="bfloat16"),
            _ssd_doc_reset_prep_fwd_ptx(tgt, x_dtype="bfloat16", dt_dtype="bfloat16", vec2=True),
            _ssd_doc_reset_prep_fwd_ptx(tgt, x_dtype="float32", dt_dtype="float32", vec2=True),
            _ssd_doc_reset_prep_bwd_elem_ptx(
                tgt, x_dtype="bfloat16", dx_dtype="bfloat16", dt_dtype="bfloat16", ddt_dtype="bfloat16", vec2=True
            ),
            _ssd_doc_reset_prep_bwd_elem_ptx(
                tgt, x_dtype="bfloat16", dx_dtype="float32", dt_dtype="bfloat16", ddt_dtype="float32", vec2=True
            ),
            _ssd_doc_reset_prep_bwd_elem_ptx(
                tgt, x_dtype="float32", dx_dtype="float32", dt_dtype="float32", ddt_dtype="float32", vec2=True
            ),
            _ssd_head_reduce_f32_ptx(tgt),
            _ssd_skip_silu_fwd_ptx(tgt, dt="bfloat16", vec2=True),
            _ssd_skip_silu_fwd_ptx(tgt, dt="float32", vec2=True),
            _ssd_skip_silu_bwd_elem_ptx(tgt, in_dt="bfloat16", g_dt="bfloat16", vec2=True),
            _ssd_skip_silu_bwd_elem_ptx(tgt, in_dt="bfloat16", g_dt="float32", vec2=True),
            _ssd_skip_silu_bwd_elem_ptx(tgt, in_dt="float32", g_dt="float32", vec2=True),
        ]
        if include_fallbacks:
            emitters.extend(
                [
                    split_channels_2_ptx(tgt, in_dtype="bfloat16", out_dtype="bfloat16", vec=4),
                    split_channels_2_ptx(tgt, in_dtype="bfloat16", out_dtype="bfloat16", vec=1),
                    split_channels_2_ptx(tgt, in_dtype="float32", out_dtype="float32", vec=1),
                    concat_channels_2_ptx(tgt, in_dtype="bfloat16", out_dtype="bfloat16", vec=4),
                    concat_channels_2_ptx(tgt, in_dtype="bfloat16", out_dtype="bfloat16", vec=1),
                    concat_channels_2_ptx(tgt, in_dtype="float32", out_dtype="float32", vec=1),
                    concat_channels_2_ptx(tgt, in_dtype="float32", out_dtype="bfloat16", vec=1),
                    concat_channels_2_ptx(tgt, in_dtype="bfloat16", out_dtype="float32"),
                    _ssd_doc_reset_prep_fwd_ptx(tgt, x_dtype="bfloat16", dt_dtype="bfloat16", vec2=False),
                    _ssd_doc_reset_prep_fwd_ptx(tgt, x_dtype="float32", dt_dtype="float32", vec2=False),
                    _ssd_doc_reset_prep_bwd_elem_ptx(
                        tgt,
                        x_dtype="bfloat16",
                        dx_dtype="bfloat16",
                        dt_dtype="bfloat16",
                        ddt_dtype="bfloat16",
                        vec2=False,
                    ),
                    _ssd_head_reduce2_f32_ptx(tgt),
                    _ssd_skip_silu_fwd_ptx(tgt, dt="bfloat16", vec2=False),
                    _ssd_skip_silu_bwd_elem_ptx(tgt, in_dt="bfloat16", g_dt="bfloat16", vec2=False),
                ]
            )
        for kname, ptx_src in emitters:
            cubin, stats = compile_ptx_to_cubin(ptx_src, target=tgt, allow_spill=False, lint=True)
            entry = report.setdefault(kname, {})
            entry[tgt] = {
                "cubin_bytes": len(cubin),
                "regs": int(stats["regs"]),
                "stack_bytes": int(stats["stack_bytes"]),
                "spill_stores": int(stats["spill_stores"]),
                "spill_loads": int(stats["spill_loads"]),
                "smem_bytes": int(stats["smem_bytes"]),
            }
    return report


# ---------------------------------------------------------------------------
# Differentiable Training Forward (sleek.autograd)
# ---------------------------------------------------------------------------


def mamba2_block_forward(
    u: ag.Var,
    params: dict[str, ag.Var],
    cfg: HNetMamba2Config,
    *,
    prefix: str = "",
    doc_id: ag.Var | None = None,
    split_dt_proj: bool = False,
    reset_ssd_on_doc: bool = False,
    keep_residual_2d: bool = False,
    use_mxfp8_byte_proj: bool = False,
    batch_size: int | None = None,
    seq_len: int | None = None,
    ssd_reset_decay: float = DEFAULT_SSD_RESET_DECAY,
) -> ag.Var:
    """Traced Mamba-2 block forward on ``sleek.autograd``.

    Supports both 3-D ``[B, T, D]`` and 2-D ``[B*T, D]`` residual streams:
      - When ``keep_residual_2d=True``, keeps the residual ``ag.add(u_2d, y_2d)`` in 2-D ``[B*T, D]``
        so consecutive Mamba-2 layers have zero intervening ``ag.reshape`` ops and Sleek's
        ``fuse_add_rms_norm`` pass fuses ``add + rms_norm`` across every Mamba-2 layer!
      - When ``split_dt_proj=True``, projects ``in_proj_zxbc`` (width ``d_inner + d_conv_ch``,
        exact multiple of 32) separately from tiny ``dt_proj`` (width ``nheads``).
      - When ``reset_ssd_on_doc=True`` and ``doc_id is not None``, resets the SSD recurrent hidden
        state at every packed document boundary (``t > 0`` with ``doc_id[b, t] != doc_id[b, t-1]``
        or ``doc_id[b, t] < 0``) to ``exp(-ssd_reset_decay)`` while preserving exact token input
        weight ``dt_orig * x`` and exact gradients.
      - When ``use_mxfp8_byte_proj=True`` (requires ``split_dt_proj=True``), dispatches
        ``in_proj_zxbc`` and ``out_proj`` through ``mxfp8_linear`` (public ``sleek.dsl`` ``MX8``).
    """
    if use_mxfp8_byte_proj and not split_dt_proj:
        raise ValueError(
            "mamba2_block_forward: use_mxfp8_byte_proj=True requires split_dt_proj=True "
            "so in_proj_zxbc has output width divisible by 32"
        )

    if u.ndim == 3:
        b_dim, t_dim, d_dim = (int(v) for v in u.shape)
        m_rows = b_dim * t_dim
        u_2d = ag.reshape(u, (m_rows, d_dim))
    elif u.ndim == 2:
        m_rows, d_dim = (int(v) for v in u.shape)
        if batch_size is not None and seq_len is not None:
            b_dim, t_dim = int(batch_size), int(seq_len)
        elif doc_id is not None and doc_id.ndim == 2:
            b_dim, t_dim = int(doc_id.shape[0]), int(doc_id.shape[1])
        else:
            raise ValueError(
                "mamba2_block_forward with 2-D u:[B*T, D] requires (batch_size, seq_len) or 2-D doc_id"
            )
        if b_dim * t_dim != m_rows:
            raise ValueError(f"mamba2_block_forward: u.shape[0]={m_rows} != B*T={b_dim}*{t_dim}")
        u_2d = u
    else:
        raise ValueError(f"mamba2_block_forward expects u:[B, T, D] or [B*T, D], got {u.shape}")

    if d_dim != int(cfg.d_model):
        raise ValueError(f"mamba2_block_forward: u.shape[-1]={d_dim} != cfg.d_model={cfg.d_model}")

    p = str(prefix)
    d_inner = cfg.d_inner
    d_conv_ch = cfg.d_conv_ch
    h = cfg.nheads
    p_dim = int(cfg.headdim)
    g_dim = int(cfg.ngroups)
    n_dim = int(cfg.d_state)

    h_norm = ag.rms_norm(u_2d, params[f"{p}norm_w"], eps=cfg.rms_norm_eps)
    if split_dt_proj:
        if use_mxfp8_byte_proj:
            zxbc_2d = mxfp8_linear(h_norm, params[f"{p}in_proj_zxbc"])
        else:
            zxbc_2d = ag.linear(h_norm, params[f"{p}in_proj_zxbc"])
        dt_2d = ag.linear(h_norm, params[f"{p}dt_proj"])
        z_2d, xbc_2d = split_channels_2(zxbc_2d, d_inner, d_conv_ch)
    else:
        proj = ag.linear(h_norm, params[f"{p}in_proj"])
        z_2d, xbc_2d, dt_2d = split_channels_3(proj, d_inner, d_conv_ch, h)

    xbc_3d = ag.reshape(xbc_2d, (b_dim, t_dim, d_conv_ch))
    xbc_conv = ag.causal_conv1d(
        xbc_3d,
        params[f"{p}conv_w"],
        params[f"{p}conv_b"],
        silu=True,
        doc_id=doc_id,
    )
    x_2d, b_2d, c_2d = split_channels_3(
        ag.reshape(xbc_conv, (m_rows, d_conv_ch)),
        d_inner,
        g_dim * n_dim,
        g_dim * n_dim,
    )

    a_neg = ag.neg(ag.exp(params[f"{p}A_log"]))
    x_4d = ag.reshape(x_2d, (b_dim, t_dim, h, p_dim))
    dt_3d = ag.reshape(dt_2d, (b_dim, t_dim, h))
    b_4d = ag.reshape(b_2d, (b_dim, t_dim, g_dim, n_dim))
    c_4d = ag.reshape(c_2d, (b_dim, t_dim, g_dim, n_dim))
    z_4d = ag.reshape(z_2d, (b_dim, t_dim, h, p_dim))

    if reset_ssd_on_doc and doc_id is not None:
        x_mod, dt_mod = _ssd_doc_reset_prep(
            x_4d,
            dt_3d,
            a_neg,
            params[f"{p}dt_bias"],
            doc_id,
            reset_decay=ssd_reset_decay,
        )
        y_ssd_raw = ag.mamba2_ssd_chunk_scan(
            x_mod,
            dt_mod,
            a_neg,
            b_4d,
            c_4d,
            chunk_size=cfg.chunk_size,
            dt_softplus=False,
        )
        y_ssd = _ssd_skip_silu_gate(y_ssd_raw, x_4d, params[f"{p}D"], z_4d)
    else:
        y_ssd = ag.mamba2_ssd_chunk_scan(
            x_4d,
            dt_3d,
            a_neg,
            b_4d,
            c_4d,
            chunk_size=cfg.chunk_size,
            D=params[f"{p}D"],
            z=z_4d,
            dt_bias=params[f"{p}dt_bias"],
            dt_softplus=True,
        )

    y_ssd_2d = ag.reshape(y_ssd, (m_rows, d_inner))
    if use_mxfp8_byte_proj:
        y_2d = mxfp8_linear(y_ssd_2d, params[f"{p}out_proj"])
    else:
        y_2d = ag.linear(y_ssd_2d, params[f"{p}out_proj"])

    if keep_residual_2d:
        return ag.add(u_2d, y_2d)
    if u.ndim == 3:
        return ag.add(u, ag.reshape(y_2d, (b_dim, t_dim, d_dim)))
    return ag.reshape(ag.add(u_2d, y_2d), (b_dim, t_dim, d_dim))


# ---------------------------------------------------------------------------
# O(1) Recurrent Decode State, CPU Float64 Oracle, and GPU CUDAGraph Step
# ---------------------------------------------------------------------------


@dataclass
class Mamba2State:
    """Recurrent decode state for one Mamba-2 block (rolling conv window + FP32 SSM state)."""

    conv_state: Any  # [B, K - 1, d_conv_ch]
    ssm_state: Any  # [B, H, P, N]

    @classmethod
    def zeros_numpy(cls, cfg: HNetMamba2Config, *, batch_size: int = 1) -> Mamba2State:
        b = int(batch_size)
        return cls(
            conv_state=np.zeros((b, int(cfg.d_conv) - 1, cfg.d_conv_ch), dtype=np.float64),
            ssm_state=np.zeros((b, cfg.nheads, int(cfg.headdim), int(cfg.d_state)), dtype=np.float64),
        )

    @classmethod
    def zeros_cuda(
        cls,
        cfg: HNetMamba2Config,
        *,
        batch_size: int = 1,
        conv_dtype: str = "bfloat16",
        device: str = "cuda",
    ) -> Mamba2State:
        import sleek

        b = int(batch_size)
        dt_c = sleek.bfloat16 if conv_dtype == "bfloat16" else sleek.float32
        return cls(
            conv_state=sleek.zeros(b, int(cfg.d_conv) - 1, cfg.d_conv_ch, dtype=dt_c, device=device),
            ssm_state=sleek.zeros(b, cfg.nheads, int(cfg.headdim), int(cfg.d_state), dtype=sleek.float32, device=device),
        )

    def reset_numpy(self) -> None:
        self.conv_state.fill(0.0)
        self.ssm_state.fill(0.0)

    def reset_cuda(self) -> None:
        self.conv_state.fill_(0.0)
        self.ssm_state.fill_(0.0)


@dataclass
class Mamba2StepWorkspace:
    """Pre-allocated static GPU scratch buffers for zero-alloc ``CUDAGraph`` Mamba-2 decode."""

    h_norm: Any  # [B, D] bf16
    proj: Any  # [B, d_in_proj] or [B, d_inner + d_conv_ch] bf16
    z: Any  # [B, d_inner] bf16
    xbc: Any  # [B, d_conv_ch] bf16
    dt: Any  # [B, H] bf16
    xbc_conv: Any  # [B, d_conv_ch] bf16
    x: Any  # [B, d_inner] bf16
    B_ssm: Any  # [B, G*N] bf16
    C_ssm: Any  # [B, G*N] bf16
    y_ssd: Any  # [B, H, P] bf16
    y_proj: Any  # [B, D] bf16

    @classmethod
    def allocate(
        cls,
        cfg: HNetMamba2Config,
        *,
        batch_size: int = 1,
        device: str = "cuda",
        split_dt_proj: bool = False,
    ) -> Mamba2StepWorkspace:
        import sleek

        b = int(batch_size)
        d = int(cfg.d_model)
        gn = int(cfg.ngroups) * int(cfg.d_state)
        proj_w = (cfg.d_inner + cfg.d_conv_ch) if split_dt_proj else cfg.d_in_proj
        return cls(
            h_norm=sleek.zeros(b, d, dtype=sleek.bfloat16, device=device),
            proj=sleek.zeros(b, proj_w, dtype=sleek.bfloat16, device=device),
            z=sleek.zeros(b, cfg.d_inner, dtype=sleek.bfloat16, device=device),
            xbc=sleek.zeros(b, cfg.d_conv_ch, dtype=sleek.bfloat16, device=device),
            dt=sleek.zeros(b, cfg.nheads, dtype=sleek.bfloat16, device=device),
            xbc_conv=sleek.zeros(b, cfg.d_conv_ch, dtype=sleek.bfloat16, device=device),
            x=sleek.zeros(b, cfg.d_inner, dtype=sleek.bfloat16, device=device),
            B_ssm=sleek.zeros(b, gn, dtype=sleek.bfloat16, device=device),
            C_ssm=sleek.zeros(b, gn, dtype=sleek.bfloat16, device=device),
            y_ssd=sleek.zeros(b, cfg.nheads, int(cfg.headdim), dtype=sleek.bfloat16, device=device),
            y_proj=sleek.zeros(b, d, dtype=sleek.bfloat16, device=device),
        )


def _rms_norm_f64(x: np.ndarray, w: np.ndarray, eps: float) -> np.ndarray:
    ms = np.mean(x * x, axis=-1, keepdims=True)
    return (x / np.sqrt(ms + float(eps))) * w


def mamba2_block_prefill_numpy(
    u: np.ndarray,
    params: dict[str, np.ndarray],
    cfg: HNetMamba2Config,
    *,
    prefix: str = "",
    doc_id: np.ndarray | None = None,
    initial_state: Mamba2State | None = None,
    return_final_state: bool = False,
    split_dt_proj: bool = False,
    reset_ssd_on_doc: bool = False,
    use_mxfp8_byte_proj: bool = False,
    ssd_reset_decay: float = DEFAULT_SSD_RESET_DECAY,
) -> np.ndarray | tuple[np.ndarray, Mamba2State]:
    """Exact ``float64`` NumPy prefill oracle for one Mamba-2 block (matches ``mamba2_block_forward``)."""
    if use_mxfp8_byte_proj and not split_dt_proj:
        raise ValueError("mamba2_block_prefill_numpy: use_mxfp8_byte_proj=True requires split_dt_proj=True")

    u64 = np.asarray(u, dtype=np.float64)
    b, t, d = u64.shape
    p = str(prefix)
    d_inner = cfg.d_inner
    d_conv_ch = cfg.d_conv_ch
    h = cfg.nheads
    p_dim = int(cfg.headdim)
    g_dim = int(cfg.ngroups)
    n_dim = int(cfg.d_state)

    eff_split = bool(split_dt_proj or (f"{p}in_proj_zxbc" in params and f"{p}in_proj" not in params))

    norm_w = np.asarray(params[f"{p}norm_w"], dtype=np.float64)
    conv_w = np.asarray(params[f"{p}conv_w"], dtype=np.float64)
    conv_b = np.asarray(params[f"{p}conv_b"], dtype=np.float64)
    a_neg = -np.exp(np.asarray(params[f"{p}A_log"], dtype=np.float64))
    d_skip = np.asarray(params[f"{p}D"], dtype=np.float64)
    dt_bias = np.asarray(params[f"{p}dt_bias"], dtype=np.float64)
    out_proj = np.asarray(params[f"{p}out_proj"], dtype=np.float64)

    h_norm = _rms_norm_f64(u64.reshape(b * t, d), norm_w, cfg.rms_norm_eps)
    if eff_split:
        in_zxbc = np.asarray(params[f"{p}in_proj_zxbc"], dtype=np.float64)
        dt_w = np.asarray(params[f"{p}dt_proj"], dtype=np.float64)
        if use_mxfp8_byte_proj:
            h_q = mxfp8_quantize_dequantize_numpy(h_norm, axis=1).astype(np.float64)
            w_q = mxfp8_quantize_dequantize_numpy(in_zxbc, axis=1).astype(np.float64)
            zxbc = (h_q @ w_q.T).reshape(b, t, d_inner + d_conv_ch)
        else:
            zxbc = (h_norm @ in_zxbc.T).reshape(b, t, d_inner + d_conv_ch)
        z = zxbc[:, :, :d_inner].reshape(b, t, h, p_dim)
        xbc = zxbc[:, :, d_inner:]
        dt = (h_norm @ dt_w.T).reshape(b, t, h)
    else:
        in_proj = np.asarray(params[f"{p}in_proj"], dtype=np.float64)
        proj = (h_norm @ in_proj.T).reshape(b, t, cfg.d_in_proj)
        z = proj[:, :, :d_inner].reshape(b, t, h, p_dim)
        xbc = proj[:, :, d_inner : d_inner + d_conv_ch]
        dt = proj[:, :, d_inner + d_conv_ch :]

    xbc_conv = causal_conv1d_reference_f64(xbc, conv_w, conv_b, silu=True, doc_id=doc_id)
    gn = g_dim * n_dim
    x = xbc_conv[:, :, :d_inner].reshape(b, t, h, p_dim)
    b_ssm = xbc_conv[:, :, d_inner : d_inner + gn].reshape(b, t, g_dim, n_dim)
    c_ssm = xbc_conv[:, :, d_inner + gn :].reshape(b, t, g_dim, n_dim)

    init_ssm = None if initial_state is None else np.asarray(initial_state.ssm_state, dtype=np.float64)
    if reset_ssd_on_doc and doc_id is not None:
        doc_arr = np.asarray(doc_id, dtype=np.int32).reshape(b, t)
        is_pad = doc_arr < 0
        is_bnd = np.zeros((b, t), dtype=bool)
        if t > 1:
            is_bnd[:, 1:] = doc_arr[:, 1:] != doc_arr[:, :-1]
        is_rst = is_pad | is_bnd

        dt_orig = _softplus_f64(dt + dt_bias[None, None, :])
        neg_a = np.maximum(-a_neg, 1e-4)
        dt_rst = float(ssd_reset_decay) / neg_a
        dt_mod = np.where(is_rst[:, :, None], dt_rst[None, None, :], dt_orig)
        scale = np.where(is_pad[:, :, None], 0.0, np.where(is_rst[:, :, None], dt_orig / dt_rst[None, None, :], 1.0))
        x_mod = x * scale[:, :, :, None]

        ssd_res = mamba2_ssd_reference_f64(
            x_mod,
            dt_mod,
            a_neg,
            b_ssm,
            c_ssm,
            dt_softplus=False,
            initial_states=init_ssm,
            return_final_states=return_final_state,
        )
        if return_final_state:
            y_ssd_raw, final_ssm = ssd_res  # type: ignore[misc]
        else:
            y_ssd_raw = ssd_res
            final_ssm = None
        y_pre = y_ssd_raw + x * d_skip[None, None, :, None]
        sig_z, _ = _sigmoid_f64(z)
        silu_z = np.where(np.isneginf(z), 0.0, z * sig_z)
        y_ssd = y_pre * silu_z
    else:
        ssd_res = mamba2_ssd_reference_f64(
            x,
            dt,
            a_neg,
            b_ssm,
            c_ssm,
            D=d_skip,
            z=z,
            dt_bias=dt_bias,
            dt_softplus=True,
            initial_states=init_ssm,
            return_final_states=return_final_state,
        )
        if return_final_state:
            y_ssd, final_ssm = ssd_res  # type: ignore[misc]
        else:
            y_ssd = ssd_res
            final_ssm = None

    if return_final_state:
        km1 = int(cfg.d_conv) - 1
        final_conv = np.zeros((b, km1, d_conv_ch), dtype=np.float64)
        take = min(km1, t)
        if take > 0:
            final_conv[:, km1 - take :, :] = xbc[:, t - take :, :]
        final_st = Mamba2State(conv_state=final_conv, ssm_state=final_ssm)
    else:
        final_st = None

    y_ssd_2d = y_ssd.reshape(b * t, d_inner)
    if use_mxfp8_byte_proj:
        y_q = mxfp8_quantize_dequantize_numpy(y_ssd_2d, axis=1).astype(np.float64)
        wo_q = mxfp8_quantize_dequantize_numpy(out_proj, axis=1).astype(np.float64)
        y_out = (y_q @ wo_q.T).reshape(b, t, d)
    else:
        y_out = (y_ssd_2d @ out_proj.T).reshape(b, t, d)

    out = u64 + y_out
    if return_final_state:
        assert final_st is not None
        return out, final_st
    return out


def mamba2_block_step_numpy(
    u_t: np.ndarray,
    params: dict[str, np.ndarray],
    state: Mamba2State,
    cfg: HNetMamba2Config,
    *,
    prefix: str = "",
    reset_flag: np.ndarray | None = None,
    inplace: bool = True,
    split_dt_proj: bool = False,
) -> tuple[np.ndarray, Mamba2State]:
    """Exact O(1) ``float64`` single-step Mamba-2 decode matching prefill to ``< 1e-12``."""
    u64 = np.asarray(u_t, dtype=np.float64)
    if u64.ndim != 2:
        raise ValueError(f"mamba2_block_step_numpy expects u_t:[B, D], got {u64.shape}")
    b, _d = u64.shape
    p = str(prefix)
    d_inner = cfg.d_inner
    d_conv_ch = cfg.d_conv_ch
    h = cfg.nheads
    p_dim = int(cfg.headdim)
    g_dim = int(cfg.ngroups)
    n_dim = int(cfg.d_state)

    eff_split = bool(split_dt_proj or (f"{p}in_proj_zxbc" in params and f"{p}in_proj" not in params))

    norm_w = np.asarray(params[f"{p}norm_w"], dtype=np.float64)
    conv_w = np.asarray(params[f"{p}conv_w"], dtype=np.float64)
    conv_b = np.asarray(params[f"{p}conv_b"], dtype=np.float64)
    a_neg = -np.exp(np.asarray(params[f"{p}A_log"], dtype=np.float64))
    d_skip = np.asarray(params[f"{p}D"], dtype=np.float64)
    dt_bias = np.asarray(params[f"{p}dt_bias"], dtype=np.float64)
    out_proj = np.asarray(params[f"{p}out_proj"], dtype=np.float64)

    h_norm = _rms_norm_f64(u64, norm_w, cfg.rms_norm_eps)
    if eff_split:
        in_zxbc = np.asarray(params[f"{p}in_proj_zxbc"], dtype=np.float64)
        dt_w = np.asarray(params[f"{p}dt_proj"], dtype=np.float64)
        zxbc_t = h_norm @ in_zxbc.T
        z_t = zxbc_t[:, :d_inner].reshape(b, 1, h, p_dim)
        xbc_t = zxbc_t[:, d_inner:]
        dt_t = (h_norm @ dt_w.T).reshape(b, 1, h)
    else:
        in_proj = np.asarray(params[f"{p}in_proj"], dtype=np.float64)
        proj = h_norm @ in_proj.T  # [B, d_in_proj]
        z_t = proj[:, :d_inner].reshape(b, 1, h, p_dim)
        xbc_t = proj[:, d_inner : d_inner + d_conv_ch]
        dt_t = proj[:, d_inner + d_conv_ch :].reshape(b, 1, h)

    xbc_conv_t, next_conv = causal_conv1d_step_reference_f64(
        xbc_t, conv_w, state.conv_state, conv_b, silu=True, reset_flag=reset_flag
    )
    gn = g_dim * n_dim
    x_t = xbc_conv_t[:, :d_inner].reshape(b, 1, h, p_dim)
    b_t = xbc_conv_t[:, d_inner : d_inner + gn].reshape(b, 1, g_dim, n_dim)
    c_t = xbc_conv_t[:, d_inner + gn :].reshape(b, 1, g_dim, n_dim)

    ssm_in = np.asarray(state.ssm_state, dtype=np.float64)
    if reset_flag is not None:
        rst = np.asarray(reset_flag) != 0
        ssm_in = np.where(rst[:, None, None, None], 0.0, ssm_in)

    y_ssd, next_ssm = mamba2_ssd_reference_f64(
        x_t,
        dt_t,
        a_neg,
        b_t,
        c_t,
        D=d_skip,
        z=z_t,
        dt_bias=dt_bias,
        dt_softplus=True,
        initial_states=ssm_in,
        return_final_states=True,
    )
    y_out = u64 + y_ssd[:, 0].reshape(b, d_inner) @ out_proj.T
    if inplace:
        state.conv_state[...] = next_conv
        state.ssm_state[...] = next_ssm
        return y_out, state
    return y_out, Mamba2State(conv_state=next_conv, ssm_state=next_ssm)


def mamba2_block_step_gpu(
    u_t: Any,
    params: dict[str, Any],
    state: Mamba2State,
    cfg: HNetMamba2Config,
    workspace: Mamba2StepWorkspace,
    *,
    a_neg_cache: Any,
    prefix: str = "",
    reset_flag: Any = None,
    out: Any = None,
    stream: Any = None,
    target: str | None = None,
    split_dt_proj: bool = False,
) -> Any:
    """Zero-allocation, ``CUDAGraph``-capturable O(1) GPU Mamba-2 decode step.

    ``a_neg_cache`` is precomputed ``-exp(A_log)`` (FP32 ``[H]``) on CUDA so zero transcendental
    allocations occur inside the captured decode graph.
    """
    p = str(prefix)
    b = int(u_t.shape[0])
    d_inner = cfg.d_inner
    d_conv_ch = cfg.d_conv_ch
    h = cfg.nheads
    p_dim = int(cfg.headdim)
    g_dim = int(cfg.ngroups)
    n_dim = int(cfg.d_state)
    gn = g_dim * n_dim

    eff_split = bool(split_dt_proj or (f"{p}in_proj_zxbc" in params and f"{p}in_proj" not in params))

    decode_rms_norm_gpu(
        u_t, params[f"{p}norm_w"], workspace.h_norm, eps=cfg.rms_norm_eps, stream=stream, target=target
    )
    if eff_split:
        decode_linear_gpu(workspace.h_norm, params[f"{p}in_proj_zxbc"], workspace.proj, stream=stream, target=target)
        decode_linear_gpu(workspace.h_norm, params[f"{p}dt_proj"], workspace.dt, stream=stream, target=target)
        split_channels_2_gpu(
            workspace.proj,
            workspace.z,
            workspace.xbc,
            d_inner,
            d_conv_ch,
            stream=stream,
            target=target,
        )
    else:
        decode_linear_gpu(workspace.h_norm, params[f"{p}in_proj"], workspace.proj, stream=stream, target=target)
        split_channels_3_gpu(
            workspace.proj,
            workspace.z,
            workspace.xbc,
            workspace.dt,
            d_inner,
            d_conv_ch,
            h,
            stream=stream,
            target=target,
        )
    causal_conv1d_step(
        workspace.xbc,
        params[f"{p}conv_w"],
        state.conv_state,
        params[f"{p}conv_b"],
        silu=True,
        reset_flag=reset_flag,
        out=workspace.xbc_conv,
        target=target,
        stream=stream,
    )
    split_channels_3_gpu(
        workspace.xbc_conv,
        workspace.x,
        workspace.B_ssm,
        workspace.C_ssm,
        d_inner,
        gn,
        gn,
        stream=stream,
        target=target,
    )
    mamba2_ssd_step(
        workspace.x.view(b, h, p_dim),
        workspace.dt.view(b, h),
        a_neg_cache,
        workspace.B_ssm.view(b, g_dim, n_dim),
        workspace.C_ssm.view(b, g_dim, n_dim),
        state.ssm_state,
        D=params[f"{p}D"],
        z=workspace.z.view(b, h, p_dim),
        dt_bias=params[f"{p}dt_bias"],
        dt_softplus=True,
        out=workspace.y_ssd,
        target=target,
        stream=stream,
    )
    decode_linear_gpu(
        workspace.y_ssd.view(b, d_inner),
        params[f"{p}out_proj"],
        workspace.y_proj,
        stream=stream,
        target=target,
    )
    dst = u_t if out is None else out
    decode_res_add_gpu(u_t, workspace.y_proj, dst, stream=stream, target=target)
    return dst
