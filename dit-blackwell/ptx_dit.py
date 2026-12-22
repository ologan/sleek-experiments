# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Pure-PTX 8.8 (plus PTX 9.5 ``.2pi`` option) ``0 B``-spill Multimodal DiT Primitives.

Clean-room Blackwell primitives built strictly on public ``sleek.ptx`` and ``sleek.quant`` APIs
(100% PyTorch-free, zero ``sleek._*`` private imports, ``0 B`` local-memory stack spills, and
``sleek_ptx`` ``fence_lint`` clean across ``sm_120a``, ``sm_100f``, and ``sm_103f``):

  1. ``adaln_zero_norm_bf16`` (``mode="layer"`` or ``"rms"``, ``has_weight=True|False``):
     Single-pass fused AdaLN-Zero normalization + affine timestep modulation
     ``y[b, n, c] = norm(x[b, n, c]) * w[c] * (1 + scale[b, c]) + shift[b, c]``,
     broadcasting ``[B, D]`` conditioning across all ``N`` spatiotemporal tokens without
     materializing ``[B, N, D]`` modulation tensors (eliminates 3 separate elementwise HBM
     passes per DiT sublayer).
  2. ``gated_residual_add_bf16``:
     Fused AdaLN-Zero residual gate ``out[b, n, c] = x[b, n, c] + gate[b, c] * sub[b, n, c]``.
  3. ``qk_norm_mrope_3d_bf16``:
     Fused per-head RMSNorm (QK-Norm, shared ``[D]`` or per-head ``[H, D]`` weights) +
     **3D Interleaved-MRoPE** (``positions: int32[3, N]`` for ``(t, h, w)`` interleaved across
     head-dimension frequency pairs, Qwen3-VL ``arXiv:2511.21631`` / Wan2.2 style), with:
       - ``trig_mode="table"``: Pure-PTX 8.8 exact FP32 ``cos/sin`` table lookup,
       - ``trig_mode="ptx95_2pi"``: PTX 9.5 cycle-based ``sin/cos.approx.2pi.ftz.f32`` (zero trig tables),
       - ``layout="bhnd"`` or fused ``"bnhd_to_bhnd"`` (eliminates a separate Q/K transpose pass).
  4. ``svdquant_lowrank_residual_bf16`` (``rank in {16, 32}``):
     Single-kernel fused **SVDQuant / Nunchaku** (``arXiv:2411.05007``) low-rank BF16 residual add
     ``Y = Y_quant + alpha * (X @ U) @ V`` (zero intermediate ``[M, r]`` or ``[M, N]`` HBM traffic).
  5. ``gelu_tanh_bf16`` & ``transpose_4d_middle_bf16``:
     Pure-PTX 8.8 FFN GELU activation (``tanh.approx.f32``) and coalesced ``[B, A, C, D] -> [B, C, A, D]``
     layout transpose for ``V`` and attention output ``O``.
  6. ``vsa_select_topk_blocks``:
     Pure-PTX 8.8 zero-host-sync, ``CUDAGraph``-capturable GPU Top-K block-score sparse selector
     for Video Sparse Attention (VSA / VSA2), producing ascending CSR ``kv_indices`` with bit-31
     ``FULL`` markers and deterministic lower-index tie-breaking.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import sleek_ptx
from sleek.ptx import (
    NativeKernel,
    alloc_like,
    compile_ptx_to_cubin,
    dtype_name,
    emit_cta_reduce_sum_256,
    emit_warp_reduce_sum,
    f32_hex,
    get_native_kernel,
    resolve_stream,
    resolve_target,
)
from sleek.quant import bf16_u16_to_f32, f32_to_bf16_u16, pack_w4_groupwise

__all__ = [
    "adaln_zero_norm_bf16",
    "adaln_zero_norm_bf16_ptx",
    "build_3d_video_positions",
    "build_interleaved_mrope_axis_map",
    "build_mrope_cos_sin_tables",
    "compile_dit_ptx_kernels",
    "gated_residual_add_bf16",
    "gated_residual_add_bf16_ptx",
    "gelu_tanh_bf16",
    "gelu_tanh_bf16_ptx",
    "qk_norm_mrope_3d_bf16",
    "qk_norm_mrope_3d_bf16_ptx",
    "svdquant_decompose",
    "svdquant_lowrank_residual_bf16",
    "svdquant_lowrank_residual_bf16_ptx",
    "transpose_4d_middle_bf16",
    "transpose_4d_middle_bf16_ptx",
    "vsa_select_topk_blocks",
    "vsa_select_topk_blocks_ptx",
]

_SQRT_2_OVER_PI_HEX = f32_hex(math.sqrt(2.0 / math.pi))
_GELU_CUBIC_HEX = f32_hex(0.044715)
_HALF_HEX = f32_hex(0.5)
_ONE_HEX = f32_hex(1.0)
_NEG_INF_HEX = "0fFF800000"

_VALID_NORM_MODES = ("layer", "rms")
_VALID_TRIG_MODES = ("table", "ptx95_2pi")
_VALID_MROPE_LAYOUTS = ("bhnd", "bnhd_to_bhnd")
_VALID_SVD_RANKS = (16, 32)
_MAX_VSA_TOPK = 256


def _check_cuda_tensor(name: str, t: Any, want_dts: tuple[str, ...], fn_name: str) -> str:
    if not getattr(t, "is_cuda", False):
        raise TypeError(f"{fn_name}: {name} must live on CUDA")
    got_dt = dtype_name(t)
    if got_dt not in want_dts:
        raise TypeError(f"{fn_name}: {name} must have dtype in {want_dts}, got {got_dt}")
    if hasattr(t, "is_contiguous") and not t.is_contiguous():
        raise ValueError(f"{fn_name}: {name} must be contiguous")
    return got_dt


# ---------------------------------------------------------------------------
# 3D Interleaved-MRoPE & SVDQuant CPU Geometry / Preprocessing Helpers
# ---------------------------------------------------------------------------


def build_interleaved_mrope_axis_map(
    head_dim: int,
    sections: tuple[int, int, int] | None = None,
) -> np.ndarray:
    """Build Qwen3-VL / Wan2.2 3D Interleaved-MRoPE axis assignment ``int32[head_dim // 2]``.

    Unlike contiguous MRoPE (which packs all ``t`` pairs at high frequencies and all ``w`` pairs
    at low frequencies), Interleaved-MRoPE distributes ``(t=0, h=1, w=2)`` round-robin across
    the rotary spectrum up to the spatial budget, placing any extra temporal pairs in the tail.

    Default sections match Qwen3-VL ratios (``(24, 20, 20)`` for ``D=128``, ``(12, 10, 10)`` for
    ``D=64``; general even ``D`` allocates ``m_h = m_w = P // 3``, ``m_t = P - m_h - m_w``).
    """
    d = int(head_dim)
    if d <= 0 or (d % 2) != 0:
        raise ValueError(f"head_dim must be a positive even integer, got {head_dim}")
    half_d = d // 2
    if sections is None:
        if half_d == 64:
            sections = (24, 20, 20)
        elif half_d == 32:
            sections = (12, 10, 10)
        else:
            m_hw = half_d // 3
            sections = (half_d - 2 * m_hw, m_hw, m_hw)
    mt, mh, mw = (int(sections[0]), int(sections[1]), int(sections[2]))
    if mt < 0 or mh < 0 or mw < 0 or (mt + mh + mw) != half_d:
        raise ValueError(
            f"sections={sections} must be non-negative and sum to head_dim // 2 = {half_d}"
        )

    axis_map = np.empty((half_d,), dtype=np.int32)
    rem = [mt, mh, mw]
    idx = 0
    while idx < half_d:
        for ax in (0, 1, 2):
            if rem[ax] > 0:
                axis_map[idx] = ax
                rem[ax] -= 1
                idx += 1
    return axis_map


def build_3d_video_positions(num_frames: int, height: int, width: int) -> np.ndarray:
    """Build canonical row-major 3D spatiotemporal token coordinates ``int32[3, F * H * W]``.

    Row 0 = temporal frame index ``t in [0, F)``,
    Row 1 = spatial height index ``h in [0, H)``,
    Row 2 = spatial width index ``w in [0, W)``.
    """
    f, h, w = int(num_frames), int(height), int(width)
    if f <= 0 or h <= 0 or w <= 0:
        raise ValueError(f"Grid dimensions must be positive, got ({num_frames}, {height}, {width})")
    tt, hh, ww = np.meshgrid(
        np.arange(f, dtype=np.int32),
        np.arange(h, dtype=np.int32),
        np.arange(w, dtype=np.int32),
        indexing="ij",
    )
    return np.ascontiguousarray(np.stack([tt.ravel(), hh.ravel(), ww.ravel()], axis=0), dtype=np.int32)


def build_mrope_cos_sin_tables(
    max_pos: int,
    head_dim: int,
    *,
    theta: float = 10000.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute float64-accurate ``cos_table[max_pos, D//2]``, ``sin_table[max_pos, D//2]``,
    and ``inv_freq_over_2pi[D//2]`` (all contiguous ``float32``) for 3D Interleaved-MRoPE.
    """
    mp = int(max_pos)
    d = int(head_dim)
    if mp <= 0:
        raise ValueError(f"max_pos must be > 0, got {max_pos}")
    if d <= 0 or (d % 2) != 0:
        raise ValueError(f"head_dim must be a positive even integer, got {head_dim}")
    if not math.isfinite(theta) or theta <= 0.0:
        raise ValueError(f"theta must be finite and > 0, got {theta}")
    exponents = np.arange(0, d, 2, dtype=np.float64) / float(d)
    inv_freq = float(theta) ** (-exponents)
    pos = np.arange(mp, dtype=np.float64)[:, None]
    angles = pos * inv_freq[None, :]
    cos_t = np.ascontiguousarray(np.cos(angles).astype(np.float32))
    sin_t = np.ascontiguousarray(np.sin(angles).astype(np.float32))
    inv_freq_2pi = np.ascontiguousarray((inv_freq / (2.0 * math.pi)).astype(np.float32))
    return cos_t, sin_t, inv_freq_2pi


def svdquant_decompose(
    weight_nk: np.ndarray,
    *,
    rank: int = 16,
    group_size: int = 32,
) -> dict[str, Any]:
    """SVDQuant (``arXiv:2411.05007``) low-rank + NVFP4 groupwise residual decomposition.

    Given a linear weight ``W: [N_out, K_in]`` (used as ``Y = X @ W.T``):
      1. Extract top-``rank`` singular branch ``W_lr = U_w[:, :r] @ diag(S[:r]) @ Vt_w[:r, :]``
         factored into ``U: [K_in, r] = Vt_w[:r].T * sqrt(S[:r])`` and
         ``V: [r, N_out] = sqrt(S[:r])[:, None] * U_w[:, :r].T`` so ``(X @ U) @ V == X @ W_lr.T``.
      2. Quantize the smoothed residual ``W_res = W - W_lr`` into NVFP4 E2M1 nibbles via
         public ``sleek.quant.pack_w4_groupwise(..., fmt="nvfp4", scale_dtype="bfloat16")``.
    """
    r = int(rank)
    if r not in _VALID_SVD_RANKS:
        raise ValueError(f"svdquant_decompose: rank must be in {_VALID_SVD_RANKS}, got {rank}")
    w_f64 = np.asarray(weight_nk, dtype=np.float64)
    if w_f64.ndim != 2:
        raise ValueError(f"svdquant_decompose: expected 2-D weight [N, K], got {w_f64.shape}")
    n_out, k_in = w_f64.shape
    if r > min(n_out, k_in):
        raise ValueError(f"svdquant_decompose: rank={r} exceeds min(N={n_out}, K={k_in})")

    u_svd, s_svd, vt_svd = np.linalg.svd(w_f64, full_matrices=False)
    sqrt_s = np.sqrt(np.maximum(s_svd[:r], 0.0))
    u_lr_f32 = np.ascontiguousarray((vt_svd[:r, :].T * sqrt_s[None, :]).astype(np.float32))
    v_lr_f32 = np.ascontiguousarray((sqrt_s[:, None] * u_svd[:, :r].T).astype(np.float32))

    # Quantize low-rank factors to BF16 first so residual captures BF16 rounding of low-rank branch too
    u_lr_bf16_u16 = f32_to_bf16_u16(u_lr_f32)
    v_lr_bf16_u16 = f32_to_bf16_u16(v_lr_f32)
    u_eff = bf16_u16_to_f32(u_lr_bf16_u16).astype(np.float64)
    v_eff = bf16_u16_to_f32(v_lr_bf16_u16).astype(np.float64)
    w_lr_eff = (u_eff @ v_eff).T  # [N_out, K_in]
    w_res = (w_f64 - w_lr_eff).astype(np.float32)

    w_packed_u8, w_scales_bf16_u16 = pack_w4_groupwise(
        w_res,
        group_size=int(group_size),
        fmt="nvfp4",
        scale_dtype="bfloat16",
    )
    return {
        "w_packed_u8": w_packed_u8,
        "w_scales_bf16_u16": w_scales_bf16_u16,
        "u_bf16_u16": u_lr_bf16_u16,
        "v_bf16_u16": v_lr_bf16_u16,
        "u_f32": bf16_u16_to_f32(u_lr_bf16_u16),
        "v_f32": bf16_u16_to_f32(v_lr_bf16_u16),
        "rank": r,
        "group_size": int(group_size),
    }


# ---------------------------------------------------------------------------
# 1. Fused AdaLN-Zero Modulation + LayerNorm / RMSNorm (PTX 8.8, 0 B spills)
# ---------------------------------------------------------------------------


def adaln_zero_norm_bf16_ptx(
    target: str,
    *,
    mode: str = "layer",
    has_weight: bool = True,
) -> str:
    """Emit pure-PTX 8.8 ``0 B``-spill fused AdaLN-Zero + LayerNorm/RMSNorm kernel.

    Computes ``y[b, n, c] = norm(x[b, n, c]) * (w[c] if has_weight else 1) * (1 + scale[b, c]) + shift[b, c]``
    using 8-warp (256-thread) deterministic CTA reductions (1 CTA per token row ``r in [0, B*N)``).
    """
    if mode not in _VALID_NORM_MODES:
        raise ValueError(f"mode must be in {_VALID_NORM_MODES}, got {mode!r}")
    w_tag = "w" if has_weight else "now"
    entry = f"dit_adaln_zero_{mode}_{w_tag}_bf16"
    w_param = "    .param .u64 p_w,\n" if has_weight else ""
    w_reg_decl = "    .reg .b16 %h_w;\n    .reg .u64 %rd_w;\n    .reg .f32 %f_w;\n" if has_weight else ""
    w_param_ld = "    ld.param.u64 %rd_w, [p_w];\n" if has_weight else ""
    w_apply = (
        "    add.u64 %rd_p, %rd_w, %rd_tmp;\n"
        "    ld.global.u16 %h_w, [%rd_p];\n"
        "    cvt.f32.bf16 %f_w, %h_w;\n"
        "    mul.rn.f32 %f_xn, %f_xn, %f_w;\n"
        if has_weight
        else ""
    )

    if mode == "rms":
        cta_red = "\n".join(
            emit_cta_reduce_sum_256(
                "%f_ss",
                "smem_red",
                lane_reg="%r_lane",
                warp_reg="%r_warp",
                tmp_f32="%f_sh",
                tmp_u64="%rd_tmp",
                ptr_u64="%rd_sm",
                pred_reg="%p_l0",
                label="AFTER_RMS_RED",
            )
        )
        return f"""
.version 8.8
.target {target}
.address_size 64

.visible .entry {entry}(
    .param .u64 p_x,
    .param .u64 p_shift,
    .param .u64 p_scale,
{w_param}    .param .u64 p_out,
    .param .u32 p_d,
    .param .u32 p_n_tok,
    .param .f32 p_eps
) {{
    .shared .align 4 .f32 smem_red[8];
    .reg .pred %p_loop, %p_l0;
    .reg .b16 %h_x, %h_sc, %h_sh, %h_o;
    .reg .u32 %r_row, %r_tid, %r_lane, %r_warp, %r_d, %r_ntok, %r_b, %r_c;
    .reg .u64 %rd_x_row, %rd_o_row, %rd_sh_row, %rd_sc_row, %rd_tmp, %rd_sm, %rd_p;
    .reg .f32 %f_ss, %f_x, %f_xn, %f_sc, %f_shv, %f_y, %f_sh, %f_d, %f_eps, %f_inv;
{w_reg_decl}
    mov.u32 %r_row, %ctaid.x;
    mov.u32 %r_tid, %tid.x;
    and.b32 %r_lane, %r_tid, 31;
    shr.u32 %r_warp, %r_tid, 5;
    ld.param.u32 %r_d, [p_d];
    ld.param.u32 %r_ntok, [p_n_tok];
    ld.param.f32 %f_eps, [p_eps];
    div.u32 %r_b, %r_row, %r_ntok;

    // Row base pointers (BF16 = 2 B)
    mul.wide.u32 %rd_tmp, %r_row, %r_d;
    shl.b64 %rd_tmp, %rd_tmp, 1;
    ld.param.u64 %rd_x_row, [p_x];
    add.u64 %rd_x_row, %rd_x_row, %rd_tmp;
    ld.param.u64 %rd_o_row, [p_out];
    add.u64 %rd_o_row, %rd_o_row, %rd_tmp;

    // Batch modulation base pointers [B, D]
    mul.wide.u32 %rd_tmp, %r_b, %r_d;
    shl.b64 %rd_tmp, %rd_tmp, 1;
    ld.param.u64 %rd_sh_row, [p_shift];
    add.u64 %rd_sh_row, %rd_sh_row, %rd_tmp;
    ld.param.u64 %rd_sc_row, [p_scale];
    add.u64 %rd_sc_row, %rd_sc_row, %rd_tmp;
{w_param_ld}
    // Pass 1: sum(x^2) in FP32
    mov.f32 %f_ss, 0f00000000;
    mov.u32 %r_c, %r_tid;
L_SUM:
    setp.lt.u32 %p_loop, %r_c, %r_d;
    @!%p_loop bra L_SUM_DONE;
    mul.wide.u32 %rd_tmp, %r_c, 2;
    add.u64 %rd_p, %rd_x_row, %rd_tmp;
    ld.global.u16 %h_x, [%rd_p];
    cvt.f32.bf16 %f_x, %h_x;
    fma.rn.f32 %f_ss, %f_x, %f_x, %f_ss;
    add.u32 %r_c, %r_c, 256;
    bra L_SUM;
L_SUM_DONE:

{cta_red}

    cvt.rn.f32.u32 %f_d, %r_d;
    div.rn.f32 %f_ss, %f_ss, %f_d;
    add.rn.f32 %f_ss, %f_ss, %f_eps;
    sqrt.rn.f32 %f_ss, %f_ss;
    div.rn.f32 %f_inv, {_ONE_HEX}, %f_ss;

    // Pass 2: normalize + modulate y = norm(x) * w * (1 + scale) + shift
    mov.u32 %r_c, %r_tid;
L_MOD:
    setp.lt.u32 %p_loop, %r_c, %r_d;
    @!%p_loop bra L_DONE;
    mul.wide.u32 %rd_tmp, %r_c, 2;
    add.u64 %rd_p, %rd_x_row, %rd_tmp;
    ld.global.u16 %h_x, [%rd_p];
    cvt.f32.bf16 %f_x, %h_x;
    mul.rn.f32 %f_xn, %f_x, %f_inv;
{w_apply}    add.u64 %rd_p, %rd_sc_row, %rd_tmp;
    ld.global.u16 %h_sc, [%rd_p];
    cvt.f32.bf16 %f_sc, %h_sc;
    add.rn.f32 %f_sc, %f_sc, {_ONE_HEX};
    add.u64 %rd_p, %rd_sh_row, %rd_tmp;
    ld.global.u16 %h_sh, [%rd_p];
    cvt.f32.bf16 %f_shv, %h_sh;
    fma.rn.f32 %f_y, %f_xn, %f_sc, %f_shv;
    cvt.rn.bf16.f32 %h_o, %f_y;
    add.u64 %rd_p, %rd_o_row, %rd_tmp;
    st.global.u16 [%rd_p], %h_o;
    add.u32 %r_c, %r_c, 256;
    bra L_MOD;
L_DONE:
    ret;
}}
"""

    # mode == "layer": centered two-pass LayerNorm (strictly non-negative variance) + modulation
    cta_red_mean = "\n".join(
        emit_cta_reduce_sum_256(
            "%f_sum",
            "smem_red",
            lane_reg="%r_lane",
            warp_reg="%r_warp",
            tmp_f32="%f_sh",
            tmp_u64="%rd_tmp",
            ptr_u64="%rd_sm",
            pred_reg="%p_l0",
            label="AFTER_MEAN_RED",
        )
    )
    cta_red_var = "\n".join(
        emit_cta_reduce_sum_256(
            "%f_ss",
            "smem_red",
            lane_reg="%r_lane",
            warp_reg="%r_warp",
            tmp_f32="%f_sh",
            tmp_u64="%rd_tmp",
            ptr_u64="%rd_sm",
            pred_reg="%p_l0",
            label="AFTER_VAR_RED",
        )
    )
    return f"""
.version 8.8
.target {target}
.address_size 64

.visible .entry {entry}(
    .param .u64 p_x,
    .param .u64 p_shift,
    .param .u64 p_scale,
{w_param}    .param .u64 p_out,
    .param .u32 p_d,
    .param .u32 p_n_tok,
    .param .f32 p_eps
) {{
    .shared .align 4 .f32 smem_red[8];
    .reg .pred %p_loop, %p_l0;
    .reg .b16 %h_x, %h_sc, %h_sh, %h_o;
    .reg .u32 %r_row, %r_tid, %r_lane, %r_warp, %r_d, %r_ntok, %r_b, %r_c;
    .reg .u64 %rd_x_row, %rd_o_row, %rd_sh_row, %rd_sc_row, %rd_tmp, %rd_sm, %rd_p;
    .reg .f32 %f_sum, %f_mean, %f_ss, %f_x, %f_dx, %f_xn, %f_sc, %f_shv, %f_y, %f_sh, %f_d, %f_eps, %f_inv;
{w_reg_decl}
    mov.u32 %r_row, %ctaid.x;
    mov.u32 %r_tid, %tid.x;
    and.b32 %r_lane, %r_tid, 31;
    shr.u32 %r_warp, %r_tid, 5;
    ld.param.u32 %r_d, [p_d];
    ld.param.u32 %r_ntok, [p_n_tok];
    ld.param.f32 %f_eps, [p_eps];
    div.u32 %r_b, %r_row, %r_ntok;

    mul.wide.u32 %rd_tmp, %r_row, %r_d;
    shl.b64 %rd_tmp, %rd_tmp, 1;
    ld.param.u64 %rd_x_row, [p_x];
    add.u64 %rd_x_row, %rd_x_row, %rd_tmp;
    ld.param.u64 %rd_o_row, [p_out];
    add.u64 %rd_o_row, %rd_o_row, %rd_tmp;

    mul.wide.u32 %rd_tmp, %r_b, %r_d;
    shl.b64 %rd_tmp, %rd_tmp, 1;
    ld.param.u64 %rd_sh_row, [p_shift];
    add.u64 %rd_sh_row, %rd_sh_row, %rd_tmp;
    ld.param.u64 %rd_sc_row, [p_scale];
    add.u64 %rd_sc_row, %rd_sc_row, %rd_tmp;
{w_param_ld}
    // Pass 1: mean(x) in FP32
    mov.f32 %f_sum, 0f00000000;
    mov.u32 %r_c, %r_tid;
L_MEAN:
    setp.lt.u32 %p_loop, %r_c, %r_d;
    @!%p_loop bra L_MEAN_DONE;
    mul.wide.u32 %rd_tmp, %r_c, 2;
    add.u64 %rd_p, %rd_x_row, %rd_tmp;
    ld.global.u16 %h_x, [%rd_p];
    cvt.f32.bf16 %f_x, %h_x;
    add.rn.f32 %f_sum, %f_sum, %f_x;
    add.u32 %r_c, %r_c, 256;
    bra L_MEAN;
L_MEAN_DONE:

{cta_red_mean}

    cvt.rn.f32.u32 %f_d, %r_d;
    div.rn.f32 %f_mean, %f_sum, %f_d;
    bar.sync 0;

    // Pass 2: centered variance sum((x - mean)^2) in FP32
    mov.f32 %f_ss, 0f00000000;
    mov.u32 %r_c, %r_tid;
L_VAR:
    setp.lt.u32 %p_loop, %r_c, %r_d;
    @!%p_loop bra L_VAR_DONE;
    mul.wide.u32 %rd_tmp, %r_c, 2;
    add.u64 %rd_p, %rd_x_row, %rd_tmp;
    ld.global.u16 %h_x, [%rd_p];
    cvt.f32.bf16 %f_x, %h_x;
    sub.rn.f32 %f_dx, %f_x, %f_mean;
    fma.rn.f32 %f_ss, %f_dx, %f_dx, %f_ss;
    add.u32 %r_c, %r_c, 256;
    bra L_VAR;
L_VAR_DONE:

{cta_red_var}

    div.rn.f32 %f_ss, %f_ss, %f_d;
    add.rn.f32 %f_ss, %f_ss, %f_eps;
    sqrt.rn.f32 %f_ss, %f_ss;
    div.rn.f32 %f_inv, {_ONE_HEX}, %f_ss;

    // Pass 3: modulate and write y = ((x - mean) * inv) * w * (1 + scale) + shift
    mov.u32 %r_c, %r_tid;
L_MOD:
    setp.lt.u32 %p_loop, %r_c, %r_d;
    @!%p_loop bra L_DONE;
    mul.wide.u32 %rd_tmp, %r_c, 2;
    add.u64 %rd_p, %rd_x_row, %rd_tmp;
    ld.global.u16 %h_x, [%rd_p];
    cvt.f32.bf16 %f_x, %h_x;
    sub.rn.f32 %f_dx, %f_x, %f_mean;
    mul.rn.f32 %f_xn, %f_dx, %f_inv;
{w_apply}    add.u64 %rd_p, %rd_sc_row, %rd_tmp;
    ld.global.u16 %h_sc, [%rd_p];
    cvt.f32.bf16 %f_sc, %h_sc;
    add.rn.f32 %f_sc, %f_sc, {_ONE_HEX};
    add.u64 %rd_p, %rd_sh_row, %rd_tmp;
    ld.global.u16 %h_sh, [%rd_p];
    cvt.f32.bf16 %f_shv, %h_sh;
    fma.rn.f32 %f_y, %f_xn, %f_sc, %f_shv;
    cvt.rn.bf16.f32 %h_o, %f_y;
    add.u64 %rd_p, %rd_o_row, %rd_tmp;
    st.global.u16 [%rd_p], %h_o;
    add.u32 %r_c, %r_c, 256;
    bra L_MOD;
L_DONE:
    ret;
}}
"""


def _get_adaln_kernel(target: str, mode: str, has_weight: bool) -> NativeKernel:
    w_tag = "w" if has_weight else "now"
    entry = f"dit_adaln_zero_{mode}_{w_tag}_bf16"
    return get_native_kernel(
        "dit_blackwell.adaln_zero",
        (target, mode, has_weight),
        entry,
        lambda: compile_ptx_to_cubin(
            adaln_zero_norm_bf16_ptx(target, mode=mode, has_weight=has_weight),
            target=target,
            allow_spill=False,
            lint=True,
        )[0],
    )


def adaln_zero_norm_bf16(
    x: Any,
    shift: Any,
    scale: Any,
    *,
    weight: Any = None,
    mode: str = "layer",
    eps: float = 1e-6,
    out: Any = None,
    target: str | None = None,
    stream: Any = None,
) -> Any:
    """Launch fused AdaLN-Zero normalization + modulation on CUDA BF16 tensors.

    Accepts ``x: [B, N, D]`` (or ``[M, D]`` with ``shift/scale: [B, D]`` where ``M % B == 0``),
    ``shift: [B, D]``, ``scale: [B, D]``, optional ``weight: [D]``.
    """
    _check_cuda_tensor("x", x, ("bfloat16",), "adaln_zero_norm_bf16")
    _check_cuda_tensor("shift", shift, ("bfloat16",), "adaln_zero_norm_bf16")
    _check_cuda_tensor("scale", scale, ("bfloat16",), "adaln_zero_norm_bf16")
    if len(x.shape) == 3:
        B, N, D = (int(v) for v in x.shape)
        M = B * N
    elif len(x.shape) == 2:
        M, D = (int(v) for v in x.shape)
        B = int(shift.shape[0])
        if B <= 0 or (M % B) != 0:
            raise ValueError(f"adaln_zero_norm_bf16: M={M} must be divisible by B={B}")
        N = M // B
    else:
        raise ValueError(f"adaln_zero_norm_bf16: expected 2-D or 3-D x, got {tuple(x.shape)}")

    if tuple(int(v) for v in shift.shape) != (B, D) or tuple(int(v) for v in scale.shape) != (B, D):
        raise ValueError(
            f"adaln_zero_norm_bf16: shift/scale must have shape ({B}, {D}), "
            f"got {tuple(shift.shape)} and {tuple(scale.shape)}"
        )
    has_weight = weight is not None
    if has_weight:
        _check_cuda_tensor("weight", weight, ("bfloat16",), "adaln_zero_norm_bf16")
        if tuple(int(v) for v in weight.shape) != (D,):
            raise ValueError(f"adaln_zero_norm_bf16: weight must have shape ({D},), got {tuple(weight.shape)}")

    if out is None:
        out = alloc_like(x, tuple(int(v) for v in x.shape), dtype="bfloat16")
    else:
        _check_cuda_tensor("out", out, ("bfloat16",), "adaln_zero_norm_bf16")
        if tuple(int(v) for v in out.shape) != tuple(int(v) for v in x.shape):
            raise ValueError(f"adaln_zero_norm_bf16: out shape {tuple(out.shape)} != x shape {tuple(x.shape)}")

    if M == 0 or D == 0:
        return out

    eff_target = str(resolve_target(target))
    eff_stream = resolve_stream(ref=x, stream=stream)
    nk = _get_adaln_kernel(eff_target, mode, has_weight)
    args: list[Any] = [x, shift, scale]
    if has_weight:
        args.append(weight)
    args.extend([out, int(D), int(N), float(eps)])
    nk.launch(grid=(M, 1, 1), block=(256, 1, 1), args=args, stream=eff_stream)
    return out


# ---------------------------------------------------------------------------
# 2. Fused AdaLN-Zero Gated Residual Add (PTX 8.8, 0 B spills)
# ---------------------------------------------------------------------------


def gated_residual_add_bf16_ptx(target: str) -> str:
    """Emit pure-PTX 8.8 ``0 B``-spill gated residual add ``out[b,n,c] = x[b,n,c] + gate[b,c] * sub[b,n,c]``."""
    return f"""
.version 8.8
.target {target}
.address_size 64

.visible .entry dit_gated_residual_add_bf16(
    .param .u64 p_x,
    .param .u64 p_gate,
    .param .u64 p_sub,
    .param .u64 p_out,
    .param .u32 p_total,
    .param .u32 p_d,
    .param .u32 p_n_tok
) {{
    .reg .pred %p_ok;
    .reg .b16 %h_x, %h_g, %h_s, %h_o;
    .reg .u32 %r_idx, %r_tot, %r_d, %r_ntok, %r_row, %r_col, %r_b, %r_gidx;
    .reg .u64 %rd_x, %rd_g, %rd_s, %rd_o, %rd_off, %rd_p;
    .reg .f32 %f_x, %f_g, %f_s, %f_y;

    mov.u32 %r_idx, %ctaid.x;
    shl.b32 %r_idx, %r_idx, 8;
    mov.u32 %r_tot, %tid.x;
    add.u32 %r_idx, %r_idx, %r_tot;
    ld.param.u32 %r_tot, [p_total];
    setp.lt.u32 %p_ok, %r_idx, %r_tot;
    @!%p_ok bra L_EXIT;

    ld.param.u32 %r_d, [p_d];
    ld.param.u32 %r_ntok, [p_n_tok];
    div.u32 %r_row, %r_idx, %r_d;
    rem.u32 %r_col, %r_idx, %r_d;
    div.u32 %r_b, %r_row, %r_ntok;
    mad.lo.u32 %r_gidx, %r_b, %r_d, %r_col;

    ld.param.u64 %rd_x, [p_x];
    ld.param.u64 %rd_g, [p_gate];
    ld.param.u64 %rd_s, [p_sub];
    ld.param.u64 %rd_o, [p_out];

    mul.wide.u32 %rd_off, %r_idx, 2;
    add.u64 %rd_p, %rd_x, %rd_off;
    ld.global.u16 %h_x, [%rd_p];
    cvt.f32.bf16 %f_x, %h_x;

    add.u64 %rd_p, %rd_s, %rd_off;
    ld.global.u16 %h_s, [%rd_p];
    cvt.f32.bf16 %f_s, %h_s;

    mul.wide.u32 %rd_off, %r_gidx, 2;
    add.u64 %rd_p, %rd_g, %rd_off;
    ld.global.u16 %h_g, [%rd_p];
    cvt.f32.bf16 %f_g, %h_g;

    fma.rn.f32 %f_y, %f_g, %f_s, %f_x;
    cvt.rn.bf16.f32 %h_o, %f_y;

    mul.wide.u32 %rd_off, %r_idx, 2;
    add.u64 %rd_p, %rd_o, %rd_off;
    st.global.u16 [%rd_p], %h_o;
L_EXIT:
    ret;
}}
"""


def _get_gated_res_kernel(target: str) -> NativeKernel:
    return get_native_kernel(
        "dit_blackwell.gated_residual_add",
        (target,),
        "dit_gated_residual_add_bf16",
        lambda: compile_ptx_to_cubin(
            gated_residual_add_bf16_ptx(target),
            target=target,
            allow_spill=False,
            lint=True,
        )[0],
    )


def gated_residual_add_bf16(
    x: Any,
    gate: Any,
    sub: Any,
    *,
    out: Any = None,
    target: str | None = None,
    stream: Any = None,
) -> Any:
    """Launch fused AdaLN-Zero gated residual add ``out = x + gate * sub`` on CUDA BF16 tensors."""
    _check_cuda_tensor("x", x, ("bfloat16",), "gated_residual_add_bf16")
    _check_cuda_tensor("gate", gate, ("bfloat16",), "gated_residual_add_bf16")
    _check_cuda_tensor("sub", sub, ("bfloat16",), "gated_residual_add_bf16")
    if tuple(int(v) for v in x.shape) != tuple(int(v) for v in sub.shape):
        raise ValueError(f"gated_residual_add_bf16: x shape {tuple(x.shape)} != sub shape {tuple(sub.shape)}")
    if len(x.shape) == 3:
        B, N, D = (int(v) for v in x.shape)
        M = B * N
    elif len(x.shape) == 2:
        M, D = (int(v) for v in x.shape)
        B = int(gate.shape[0])
        if B <= 0 or (M % B) != 0:
            raise ValueError(f"gated_residual_add_bf16: M={M} must be divisible by B={B}")
        N = M // B
    else:
        raise ValueError(f"gated_residual_add_bf16: expected 2-D or 3-D x, got {tuple(x.shape)}")
    if tuple(int(v) for v in gate.shape) != (B, D):
        raise ValueError(f"gated_residual_add_bf16: gate shape {tuple(gate.shape)} != ({B}, {D})")

    if out is None:
        out = alloc_like(x, tuple(int(v) for v in x.shape), dtype="bfloat16")
    else:
        _check_cuda_tensor("out", out, ("bfloat16",), "gated_residual_add_bf16")
        if tuple(int(v) for v in out.shape) != tuple(int(v) for v in x.shape):
            raise ValueError(f"gated_residual_add_bf16: out shape {tuple(out.shape)} != x shape {tuple(x.shape)}")

    total = M * D
    if total == 0:
        return out
    eff_target = str(resolve_target(target))
    eff_stream = resolve_stream(ref=x, stream=stream)
    nk = _get_gated_res_kernel(eff_target)
    nk.launch(
        grid=((total + 255) // 256, 1, 1),
        block=(256, 1, 1),
        args=[x, gate, sub, out, int(total), int(D), int(N)],
        stream=eff_stream,
    )
    return out


# ---------------------------------------------------------------------------
# 3. Fused QK-Norm + 3D Interleaved-MRoPE (PTX 8.8 table OR PTX 9.5 .2pi)
# ---------------------------------------------------------------------------


def qk_norm_mrope_3d_bf16_ptx(
    target: str,
    *,
    trig_mode: str = "table",
    layout: str = "bhnd",
) -> str:
    """Emit zero-spill fused per-head QK-Norm + 3D Interleaved-MRoPE kernel.

    - ``trig_mode="table"`` emits pure-PTX **8.8** reading exact FP32 ``cos_table[max_pos, D//2]``
      and ``sin_table[max_pos, D//2]``.
    - ``trig_mode="ptx95_2pi"`` emits PTX **9.5** computing ``sin/cos.approx.2pi.ftz.f32`` on the fly
      from ``inv_freq_over_2pi[D//2]`` (zero trig tables in HBM!).
    - ``layout="bhnd"`` reads ``[B, H, N, D]`` and writes ``[B, H, N, D]``.
    - ``layout="bnhd_to_bhnd"`` reads ``[B, N, H, D]`` (direct linear output) and writes ``[B, H, N, D]``
      (direct ``sleek.attention`` input), eliminating a separate transpose HBM pass.
    """
    if trig_mode not in _VALID_TRIG_MODES:
        raise ValueError(f"trig_mode must be in {_VALID_TRIG_MODES}, got {trig_mode!r}")
    if layout not in _VALID_MROPE_LAYOUTS:
        raise ValueError(f"layout must be in {_VALID_MROPE_LAYOUTS}, got {layout!r}")

    ptx_ver = "9.5" if trig_mode == "ptx95_2pi" else "8.8"
    entry = f"dit_qk_norm_mrope3d_{trig_mode}_{layout}_bf16"
    warp_red = "\n".join(emit_warp_reduce_sum("%f_ss", "%f_sh", indent="    "))

    if trig_mode == "table":
        trig_params = (
            "    .param .u64 p_cos,\n"
            "    .param .u64 p_sin,\n"
        )
        trig_regs = "    .reg .u64 %rd_cos, %rd_sin;\n"
        trig_ld_params = (
            "    ld.param.u64 %rd_cos, [p_cos];\n"
            "    ld.param.u64 %rd_sin, [p_sin];\n"
        )
        trig_eval = """    // Table lookup: cos_table[pos * half_d + p], sin_table[pos * half_d + p]
    mul.wide.u32 %rd_tmp, %r_pos, %r_half;
    cvt.u64.u32 %rd_p, %r_p;
    add.u64 %rd_tmp, %rd_tmp, %rd_p;
    shl.b64 %rd_tmp, %rd_tmp, 2;
    add.u64 %rd_p, %rd_cos, %rd_tmp;
    ld.global.f32 %f_c, [%rd_p];
    add.u64 %rd_p, %rd_sin, %rd_tmp;
    ld.global.f32 %f_s, [%rd_p];"""
    else:
        trig_params = "    .param .u64 p_inv_freq_2pi,\n"
        trig_regs = "    .reg .u64 %rd_if2p;\n    .reg .f32 %f_pos, %f_if2p, %f_cyc;\n"
        trig_ld_params = "    ld.param.u64 %rd_if2p, [p_inv_freq_2pi];\n"
        trig_eval = """    // PTX 9.5 cycle-based trig: cycles = pos * (inv_freq / (2 * pi))
    cvt.rn.f32.s32 %f_pos, %r_pos;
    mul.wide.u32 %rd_tmp, %r_p, 4;
    add.u64 %rd_p, %rd_if2p, %rd_tmp;
    ld.global.f32 %f_if2p, [%rd_p];
    mul.rn.f32 %f_cyc, %f_pos, %f_if2p;
    sin.approx.2pi.ftz.f32 %f_s, %f_cyc;
    cos.approx.2pi.ftz.f32 %f_c, %f_cyc;"""

    if layout == "bhnd":
        in_row_calc = """    // Input layout [B, H, N, D]: row = job
    mul.wide.u32 %rd_tmp, %r_job, %r_d;
    shl.b64 %rd_tmp, %rd_tmp, 1;
    ld.param.u64 %rd_in_row, [p_x];
    add.u64 %rd_in_row, %rd_in_row, %rd_tmp;"""
    else:
        in_row_calc = """    // Input layout [B, N, H, D]: in_row = (b * N + n) * H + h
    mad.lo.u32 %r_in_row, %r_b, %r_n, %r_ni;
    mad.lo.u32 %r_in_row, %r_in_row, %r_h, %r_hi;
    mul.wide.u32 %rd_tmp, %r_in_row, %r_d;
    shl.b64 %rd_tmp, %rd_tmp, 1;
    ld.param.u64 %rd_in_row, [p_x];
    add.u64 %rd_in_row, %rd_in_row, %rd_tmp;"""

    return f"""
.version {ptx_ver}
.target {target}
.address_size 64

.visible .entry {entry}(
    .param .u64 p_x,
    .param .u64 p_w,
    .param .u64 p_positions,
    .param .u64 p_axis_map,
{trig_params}    .param .u64 p_out,
    .param .u32 p_total_jobs,
    .param .u32 p_h,
    .param .u32 p_n,
    .param .u32 p_d,
    .param .u32 p_w_h_stride,
    .param .f32 p_eps
) {{
    .reg .pred %p_ok, %p_loop;
    .reg .b16 %h_v0, %h_v1, %h_w0, %h_w1, %h_y0, %h_y1;
    .reg .u32 %r_tid, %r_lane, %r_warp, %r_job, %r_tot, %r_h, %r_n, %r_d, %r_half;
    .reg .u32 %r_ni, %r_tmp, %r_hi, %r_b, %r_in_row, %r_p, %r_p1, %r_ax, %r_pos_idx, %r_whs;
    .reg .s32 %r_pos;
    .reg .u64 %rd_in_row, %rd_out_row, %rd_w_row, %rd_pos, %rd_ax, %rd_tmp, %rd_p;
    .reg .f32 %f_ss, %f_v0, %f_v1, %f_w0, %f_w1, %f_x0, %f_x1, %f_c, %f_s, %f_ns, %f_y0, %f_y1;
    .reg .f32 %f_sh, %f_d, %f_eps, %f_inv;
{trig_regs}
    mov.u32 %r_tid, %tid.x;
    and.b32 %r_lane, %r_tid, 31;
    shr.u32 %r_warp, %r_tid, 5;
    mov.u32 %r_job, %ctaid.x;
    shl.b32 %r_job, %r_job, 2;
    add.u32 %r_job, %r_job, %r_warp;

    ld.param.u32 %r_tot, [p_total_jobs];
    setp.lt.u32 %p_ok, %r_job, %r_tot;
    @!%p_ok bra L_EXIT;

    ld.param.u32 %r_h, [p_h];
    ld.param.u32 %r_n, [p_n];
    ld.param.u32 %r_d, [p_d];
    shr.u32 %r_half, %r_d, 1;
    ld.param.u32 %r_whs, [p_w_h_stride];
    ld.param.f32 %f_eps, [p_eps];

    // Decode (b, h, n) from BHND job index
    rem.u32 %r_ni, %r_job, %r_n;
    div.u32 %r_tmp, %r_job, %r_n;
    rem.u32 %r_hi, %r_tmp, %r_h;
    div.u32 %r_b, %r_tmp, %r_h;

{in_row_calc}

    // Output layout is always [B, H, N, D]
    mul.wide.u32 %rd_tmp, %r_job, %r_d;
    shl.b64 %rd_tmp, %rd_tmp, 1;
    ld.param.u64 %rd_out_row, [p_out];
    add.u64 %rd_out_row, %rd_out_row, %rd_tmp;

    // QK-Norm weight row (w_h_stride == 0 for shared [D], D for per-head [H, D])
    mul.wide.u32 %rd_tmp, %r_hi, %r_whs;
    shl.b64 %rd_tmp, %rd_tmp, 1;
    ld.param.u64 %rd_w_row, [p_w];
    add.u64 %rd_w_row, %rd_w_row, %rd_tmp;

    ld.param.u64 %rd_pos, [p_positions];
    ld.param.u64 %rd_ax, [p_axis_map];
{trig_ld_params}
    // Pass 1: per-head RMSNorm sum of squares across 32 warp lanes
    mov.f32 %f_ss, 0f00000000;
    mov.u32 %r_p, %r_lane;
L_RMS:
    setp.lt.u32 %p_loop, %r_p, %r_half;
    @!%p_loop bra L_RMS_DONE;
    mul.wide.u32 %rd_tmp, %r_p, 2;
    add.u64 %rd_p, %rd_in_row, %rd_tmp;
    ld.global.u16 %h_v0, [%rd_p];
    cvt.f32.bf16 %f_v0, %h_v0;
    add.u32 %r_p1, %r_p, %r_half;
    mul.wide.u32 %rd_tmp, %r_p1, 2;
    add.u64 %rd_p, %rd_in_row, %rd_tmp;
    ld.global.u16 %h_v1, [%rd_p];
    cvt.f32.bf16 %f_v1, %h_v1;
    fma.rn.f32 %f_ss, %f_v0, %f_v0, %f_ss;
    fma.rn.f32 %f_ss, %f_v1, %f_v1, %f_ss;
    add.u32 %r_p, %r_p, 32;
    bra L_RMS;
L_RMS_DONE:

{warp_red}

    cvt.rn.f32.u32 %f_d, %r_d;
    div.rn.f32 %f_ss, %f_ss, %f_d;
    add.rn.f32 %f_ss, %f_ss, %f_eps;
    sqrt.rn.f32 %f_ss, %f_ss;
    div.rn.f32 %f_inv, {_ONE_HEX}, %f_ss;

    // Pass 2: QK-Norm + 3D Interleaved-MRoPE rotate-half
    mov.u32 %r_p, %r_lane;
L_ROT:
    setp.lt.u32 %p_loop, %r_p, %r_half;
    @!%p_loop bra L_EXIT;

    // Load pair (v[p], v[p + half_d]) and weights (w[p], w[p + half_d])
    mul.wide.u32 %rd_tmp, %r_p, 2;
    add.u64 %rd_p, %rd_in_row, %rd_tmp;
    ld.global.u16 %h_v0, [%rd_p];
    cvt.f32.bf16 %f_v0, %h_v0;
    add.u64 %rd_p, %rd_w_row, %rd_tmp;
    ld.global.u16 %h_w0, [%rd_p];
    cvt.f32.bf16 %f_w0, %h_w0;

    add.u32 %r_p1, %r_p, %r_half;
    mul.wide.u32 %rd_tmp, %r_p1, 2;
    add.u64 %rd_p, %rd_in_row, %rd_tmp;
    ld.global.u16 %h_v1, [%rd_p];
    cvt.f32.bf16 %f_v1, %h_v1;
    add.u64 %rd_p, %rd_w_row, %rd_tmp;
    ld.global.u16 %h_w1, [%rd_p];
    cvt.f32.bf16 %f_w1, %h_w1;

    mul.rn.f32 %f_x0, %f_v0, %f_inv;
    mul.rn.f32 %f_x0, %f_x0, %f_w0;
    mul.rn.f32 %f_x1, %f_v1, %f_inv;
    mul.rn.f32 %f_x1, %f_x1, %f_w1;

    // Interleaved axis lookup: axis = axis_map[p], pos = positions[axis, n]
    mul.wide.u32 %rd_tmp, %r_p, 4;
    add.u64 %rd_p, %rd_ax, %rd_tmp;
    ld.global.u32 %r_ax, [%rd_p];
    mad.lo.u32 %r_pos_idx, %r_ax, %r_n, %r_ni;
    mul.wide.u32 %rd_tmp, %r_pos_idx, 4;
    add.u64 %rd_p, %rd_pos, %rd_tmp;
    ld.global.s32 %r_pos, [%rd_p];

{trig_eval}

    // Rotate-half: y0 = x0*c - x1*s ; y1 = x1*c + x0*s
    mul.rn.f32 %f_y0, %f_x0, %f_c;
    neg.f32 %f_ns, %f_s;
    fma.rn.f32 %f_y0, %f_x1, %f_ns, %f_y0;
    mul.rn.f32 %f_y1, %f_x1, %f_c;
    fma.rn.f32 %f_y1, %f_x0, %f_s, %f_y1;

    cvt.rn.bf16.f32 %h_y0, %f_y0;
    cvt.rn.bf16.f32 %h_y1, %f_y1;

    mul.wide.u32 %rd_tmp, %r_p, 2;
    add.u64 %rd_p, %rd_out_row, %rd_tmp;
    st.global.u16 [%rd_p], %h_y0;
    mul.wide.u32 %rd_tmp, %r_p1, 2;
    add.u64 %rd_p, %rd_out_row, %rd_tmp;
    st.global.u16 [%rd_p], %h_y1;

    add.u32 %r_p, %r_p, 32;
    bra L_ROT;
L_EXIT:
    ret;
}}
"""


def _get_mrope_kernel(target: str, trig_mode: str, layout: str) -> NativeKernel:
    entry = f"dit_qk_norm_mrope3d_{trig_mode}_{layout}_bf16"
    return get_native_kernel(
        "dit_blackwell.qk_norm_mrope3d",
        (target, trig_mode, layout),
        entry,
        lambda: compile_ptx_to_cubin(
            qk_norm_mrope_3d_bf16_ptx(target, trig_mode=trig_mode, layout=layout),
            target=target,
            allow_spill=False,
            lint=True,
        )[0],
    )


def qk_norm_mrope_3d_bf16(
    x: Any,
    weight: Any,
    positions: Any,
    axis_map: Any,
    *,
    cos_table: Any = None,
    sin_table: Any = None,
    inv_freq_over_2pi: Any = None,
    trig_mode: str = "table",
    layout: str = "bhnd",
    eps: float = 1e-6,
    out: Any = None,
    target: str | None = None,
    stream: Any = None,
) -> Any:
    """Launch fused QK-Norm + 3D Interleaved-MRoPE on CUDA BF16 tensors.

    Output is always ``[B, H, N, D]`` (ready for ``sleek.attention``).
    """
    _check_cuda_tensor("x", x, ("bfloat16",), "qk_norm_mrope_3d_bf16")
    _check_cuda_tensor("weight", weight, ("bfloat16",), "qk_norm_mrope_3d_bf16")
    _check_cuda_tensor("positions", positions, ("int32",), "qk_norm_mrope_3d_bf16")
    _check_cuda_tensor("axis_map", axis_map, ("int32",), "qk_norm_mrope_3d_bf16")
    if len(x.shape) != 4:
        raise ValueError(f"qk_norm_mrope_3d_bf16: expected 4-D x, got {tuple(x.shape)}")
    if layout == "bhnd":
        B, H, N, D = (int(v) for v in x.shape)
    elif layout == "bnhd_to_bhnd":
        B, N, H, D = (int(v) for v in x.shape)
    else:
        raise ValueError(f"qk_norm_mrope_3d_bf16: layout must be in {_VALID_MROPE_LAYOUTS}, got {layout!r}")
    if D <= 0 or (D % 2) != 0:
        raise ValueError(f"qk_norm_mrope_3d_bf16: head_dim D must be positive even, got {D}")
    half_d = D // 2

    if tuple(int(v) for v in weight.shape) == (D,):
        w_h_stride = 0
    elif tuple(int(v) for v in weight.shape) == (H, D):
        w_h_stride = D
    else:
        raise ValueError(f"qk_norm_mrope_3d_bf16: weight must be ({D},) or ({H}, {D}), got {tuple(weight.shape)}")
    if tuple(int(v) for v in positions.shape) != (3, N):
        raise ValueError(f"qk_norm_mrope_3d_bf16: positions must have shape (3, {N}), got {tuple(positions.shape)}")
    if tuple(int(v) for v in axis_map.shape) != (half_d,):
        raise ValueError(f"qk_norm_mrope_3d_bf16: axis_map must have shape ({half_d},), got {tuple(axis_map.shape)}")

    trig_args: list[Any]
    if trig_mode == "table":
        if cos_table is None or sin_table is None:
            raise ValueError("qk_norm_mrope_3d_bf16: cos_table and sin_table are required for trig_mode='table'")
        _check_cuda_tensor("cos_table", cos_table, ("float32",), "qk_norm_mrope_3d_bf16")
        _check_cuda_tensor("sin_table", sin_table, ("float32",), "qk_norm_mrope_3d_bf16")
        if len(cos_table.shape) != 2 or int(cos_table.shape[1]) != half_d:
            raise ValueError(f"qk_norm_mrope_3d_bf16: cos_table must have shape [max_pos, {half_d}]")
        if tuple(int(v) for v in sin_table.shape) != tuple(int(v) for v in cos_table.shape):
            raise ValueError("qk_norm_mrope_3d_bf16: sin_table shape must match cos_table")
        trig_args = [cos_table, sin_table]
    elif trig_mode == "ptx95_2pi":
        if inv_freq_over_2pi is None:
            raise ValueError("qk_norm_mrope_3d_bf16: inv_freq_over_2pi is required for trig_mode='ptx95_2pi'")
        _check_cuda_tensor("inv_freq_over_2pi", inv_freq_over_2pi, ("float32",), "qk_norm_mrope_3d_bf16")
        if tuple(int(v) for v in inv_freq_over_2pi.shape) != (half_d,):
            raise ValueError(f"qk_norm_mrope_3d_bf16: inv_freq_over_2pi must have shape ({half_d},)")
        trig_args = [inv_freq_over_2pi]
    else:
        raise ValueError(f"qk_norm_mrope_3d_bf16: trig_mode must be in {_VALID_TRIG_MODES}, got {trig_mode!r}")

    out_shape = (B, H, N, D)
    if out is None:
        out = alloc_like(x, out_shape, dtype="bfloat16")
    else:
        _check_cuda_tensor("out", out, ("bfloat16",), "qk_norm_mrope_3d_bf16")
        if tuple(int(v) for v in out.shape) != out_shape:
            raise ValueError(f"qk_norm_mrope_3d_bf16: out shape {tuple(out.shape)} != {out_shape}")

    total_jobs = B * H * N
    if total_jobs == 0:
        return out
    eff_target = str(resolve_target(target))
    eff_stream = resolve_stream(ref=x, stream=stream)
    nk = _get_mrope_kernel(eff_target, trig_mode, layout)
    nk.launch(
        grid=((total_jobs + 3) // 4, 1, 1),
        block=(128, 1, 1),
        args=[x, weight, positions, axis_map, *trig_args, out, int(total_jobs), int(H), int(N), int(D), int(w_h_stride), float(eps)],
        stream=eff_stream,
    )
    return out


# ---------------------------------------------------------------------------
# 4. Fused SVDQuant Low-Rank BF16 Residual Add (PTX 8.8, 0 B spills)
# ---------------------------------------------------------------------------


def svdquant_lowrank_residual_bf16_ptx(target: str, *, rank: int = 16) -> str:
    """Emit pure-PTX 8.8 ``0 B``-spill single-kernel SVDQuant low-rank residual add.

    Computes ``Y[m, n] = BF16(Y_quant[m, n] + alpha * ((X[m, :] @ U) @ V[:, n]))``
    for ``rank in {16, 32}`` with 100% coalesced reads/writes and zero intermediate
    ``[M, r]`` or ``[M, N]`` HBM allocations.
    """
    r = int(rank)
    if r not in _VALID_SVD_RANKS:
        raise ValueError(f"svdquant_lowrank_residual_bf16_ptx: rank must be in {_VALID_SVD_RANKS}, got {rank}")
    r_shift = 4 if r == 16 else 5
    r_mask = r - 1
    n_groups = 256 // r  # 16 groups for r=16; 8 groups for r=32
    entry = f"dit_svdquant_residual_r{r}_bf16"

    # Deterministic fixed-order reduction across groups g = 0..n_groups-1 for tid < r
    grp_reduce_lines = [
        "    mov.f32 %f_zsum, 0f00000000;",
    ]
    for g in range(n_groups):
        byte_off = g * r * 4
        grp_reduce_lines.append(f"    ld.shared.f32 %f_tmp, [%rd_sptr+{byte_off}];")
        grp_reduce_lines.append("    add.rn.f32 %f_zsum, %f_zsum, %f_tmp;")
    grp_reduce_str = "\n".join(grp_reduce_lines)

    return f"""
.version 8.8
.target {target}
.address_size 64

.visible .entry {entry}(
    .param .u64 p_x,
    .param .u64 p_u,
    .param .u64 p_v,
    .param .u64 p_yq,
    .param .u64 p_out,
    .param .u32 p_k,
    .param .u32 p_n,
    .param .f32 p_alpha
) {{
    .shared .align 4 .f32 s_red[256];
    .shared .align 4 .f32 s_z[{r}];
    .reg .pred %p_loop, %p_r, %p_j;
    .reg .b16 %h_x, %h_u, %h_v, %h_yq, %h_o;
    .reg .u32 %r_m, %r_tid, %r_grp, %r_j, %r_k, %r_n, %r_ki, %r_ni, %r_sidx;
    .reg .u64 %rd_x_row, %rd_u, %rd_v, %rd_yq_row, %rd_o_row, %rd_tmp, %rd_p, %rd_sptr;
    .reg .f32 %f_acc, %f_x, %f_u, %f_v, %f_yq, %f_zj, %f_zsum, %f_tmp, %f_alpha;

    mov.u32 %r_m, %ctaid.x;
    mov.u32 %r_tid, %tid.x;
    shr.u32 %r_grp, %r_tid, {r_shift};
    and.b32 %r_j, %r_tid, {r_mask};

    ld.param.u32 %r_k, [p_k];
    ld.param.u32 %r_n, [p_n];
    ld.param.f32 %f_alpha, [p_alpha];

    // Row base pointers
    mul.wide.u32 %rd_tmp, %r_m, %r_k;
    shl.b64 %rd_tmp, %rd_tmp, 1;
    ld.param.u64 %rd_x_row, [p_x];
    add.u64 %rd_x_row, %rd_x_row, %rd_tmp;

    mul.wide.u32 %rd_tmp, %r_m, %r_n;
    shl.b64 %rd_tmp, %rd_tmp, 1;
    ld.param.u64 %rd_yq_row, [p_yq];
    add.u64 %rd_yq_row, %rd_yq_row, %rd_tmp;
    ld.param.u64 %rd_o_row, [p_out];
    add.u64 %rd_o_row, %rd_o_row, %rd_tmp;

    ld.param.u64 %rd_u, [p_u];
    ld.param.u64 %rd_v, [p_v];

    // Stage 1: coalesced Z[j] = sum_k X[m, k] * U[k, j]
    mov.f32 %f_acc, 0f00000000;
    mov.u32 %r_ki, %r_grp;
L_DOWN:
    setp.lt.u32 %p_loop, %r_ki, %r_k;
    @!%p_loop bra L_DOWN_DONE;
    mul.wide.u32 %rd_tmp, %r_ki, 2;
    add.u64 %rd_p, %rd_x_row, %rd_tmp;
    ld.global.u16 %h_x, [%rd_p];
    cvt.f32.bf16 %f_x, %h_x;

    // U[ki, j] where U is [K, r] row-major (100% coalesced across j)
    shl.b32 %r_sidx, %r_ki, {r_shift};
    add.u32 %r_sidx, %r_sidx, %r_j;
    mul.wide.u32 %rd_tmp, %r_sidx, 2;
    add.u64 %rd_p, %rd_u, %rd_tmp;
    ld.global.u16 %h_u, [%rd_p];
    cvt.f32.bf16 %f_u, %h_u;

    fma.rn.f32 %f_acc, %f_x, %f_u, %f_acc;
    add.u32 %r_ki, %r_ki, {n_groups};
    bra L_DOWN;
L_DOWN_DONE:

    // Store partial sum s_red[grp * r + j]
    mul.wide.u32 %rd_tmp, %r_tid, 4;
    mov.u64 %rd_sptr, s_red;
    add.u64 %rd_sptr, %rd_sptr, %rd_tmp;
    st.shared.f32 [%rd_sptr], %f_acc;
    bar.sync 0;

    // First r threads deterministically reduce across the {n_groups} groups into s_z[0..r-1]
    setp.lt.u32 %p_r, %r_tid, {r};
    @!%p_r bra L_AFTER_Z;
    mul.wide.u32 %rd_tmp, %r_tid, 4;
    mov.u64 %rd_sptr, s_red;
    add.u64 %rd_sptr, %rd_sptr, %rd_tmp;
{grp_reduce_str}
    mul.rn.f32 %f_zsum, %f_zsum, %f_alpha;
    mov.u64 %rd_sptr, s_z;
    add.u64 %rd_sptr, %rd_sptr, %rd_tmp;
    st.shared.f32 [%rd_sptr], %f_zsum;
L_AFTER_Z:
    bar.sync 0;

    // Stage 2: coalesced Y[m, n] = BF16(Y_quant[m, n] + sum_j s_z[j] * V[j, n])
    mov.u32 %r_ni, %r_tid;
L_UP:
    setp.lt.u32 %p_loop, %r_ni, %r_n;
    @!%p_loop bra L_EXIT;
    mov.f32 %f_acc, 0f00000000;
    mov.u32 %r_j, 0;
L_RANK:
    setp.lt.u32 %p_j, %r_j, {r};
    @!%p_j bra L_RANK_DONE;
    mul.wide.u32 %rd_tmp, %r_j, 4;
    mov.u64 %rd_sptr, s_z;
    add.u64 %rd_sptr, %rd_sptr, %rd_tmp;
    ld.shared.f32 %f_zj, [%rd_sptr];

    // V[j, ni] where V is [r, N] row-major (100% coalesced across ni)
    mul.wide.u32 %rd_tmp, %r_j, %r_n;
    cvt.u64.u32 %rd_p, %r_ni;
    add.u64 %rd_tmp, %rd_tmp, %rd_p;
    shl.b64 %rd_tmp, %rd_tmp, 1;
    add.u64 %rd_p, %rd_v, %rd_tmp;
    ld.global.u16 %h_v, [%rd_p];
    cvt.f32.bf16 %f_v, %h_v;

    fma.rn.f32 %f_acc, %f_zj, %f_v, %f_acc;
    add.u32 %r_j, %r_j, 1;
    bra L_RANK;
L_RANK_DONE:

    mul.wide.u32 %rd_tmp, %r_ni, 2;
    add.u64 %rd_p, %rd_yq_row, %rd_tmp;
    ld.global.u16 %h_yq, [%rd_p];
    cvt.f32.bf16 %f_yq, %h_yq;
    add.rn.f32 %f_acc, %f_acc, %f_yq;
    cvt.rn.bf16.f32 %h_o, %f_acc;
    add.u64 %rd_p, %rd_o_row, %rd_tmp;
    st.global.u16 [%rd_p], %h_o;

    add.u32 %r_ni, %r_ni, 256;
    bra L_UP;
L_EXIT:
    ret;
}}
"""


def _get_svdquant_res_kernel(target: str, rank: int) -> NativeKernel:
    entry = f"dit_svdquant_residual_r{rank}_bf16"
    return get_native_kernel(
        "dit_blackwell.svdquant_residual",
        (target, rank),
        entry,
        lambda: compile_ptx_to_cubin(
            svdquant_lowrank_residual_bf16_ptx(target, rank=rank),
            target=target,
            allow_spill=False,
            lint=True,
        )[0],
    )


def svdquant_lowrank_residual_bf16(
    x: Any,
    u: Any,
    v: Any,
    y_quant: Any,
    *,
    alpha: float = 1.0,
    out: Any = None,
    target: str | None = None,
    stream: Any = None,
) -> Any:
    """Launch fused SVDQuant low-rank BF16 residual add ``Y = Y_quant + alpha * (X @ U) @ V``."""
    _check_cuda_tensor("x", x, ("bfloat16",), "svdquant_lowrank_residual_bf16")
    _check_cuda_tensor("u", u, ("bfloat16",), "svdquant_lowrank_residual_bf16")
    _check_cuda_tensor("v", v, ("bfloat16",), "svdquant_lowrank_residual_bf16")
    _check_cuda_tensor("y_quant", y_quant, ("bfloat16",), "svdquant_lowrank_residual_bf16")

    if len(x.shape) == 2:
        M, K = (int(val) for val in x.shape)
        out_prefix = (M,)
    elif len(x.shape) == 3:
        B, S, K = (int(val) for val in x.shape)
        M = B * S
        out_prefix = (B, S)
    else:
        raise ValueError(f"svdquant_lowrank_residual_bf16: expected 2-D or 3-D x, got {tuple(x.shape)}")

    if len(u.shape) != 2 or len(v.shape) != 2:
        raise ValueError(f"svdquant_lowrank_residual_bf16: u and v must be 2-D, got {tuple(u.shape)}, {tuple(v.shape)}")
    K_u, r = (int(val) for val in u.shape)
    r_v, N = (int(val) for val in v.shape)
    if K_u != K or r_v != r or r not in _VALID_SVD_RANKS:
        raise ValueError(
            f"svdquant_lowrank_residual_bf16: incompatible shapes x={tuple(x.shape)}, u={tuple(u.shape)}, "
            f"v={tuple(v.shape)} (rank must be in {_VALID_SVD_RANKS})"
        )
    out_shape = (*out_prefix, N)
    if tuple(int(val) for val in y_quant.shape) != out_shape:
        raise ValueError(f"svdquant_lowrank_residual_bf16: y_quant shape {tuple(y_quant.shape)} != {out_shape}")

    if out is None:
        out = alloc_like(y_quant, out_shape, dtype="bfloat16")
    else:
        _check_cuda_tensor("out", out, ("bfloat16",), "svdquant_lowrank_residual_bf16")
        if tuple(int(val) for val in out.shape) != out_shape:
            raise ValueError(f"svdquant_lowrank_residual_bf16: out shape {tuple(out.shape)} != {out_shape}")

    if M == 0 or N == 0:
        return out
    eff_target = str(resolve_target(target))
    eff_stream = resolve_stream(ref=x, stream=stream)
    nk = _get_svdquant_res_kernel(eff_target, r)
    nk.launch(
        grid=(M, 1, 1),
        block=(256, 1, 1),
        args=[x, u, v, y_quant, out, int(K), int(N), float(alpha)],
        stream=eff_stream,
    )
    return out


# ---------------------------------------------------------------------------
# 5. Pure-PTX 8.8 GELU (tanh-approx) & 4-D Middle Transpose (0 B spills)
# ---------------------------------------------------------------------------


def gelu_tanh_bf16_ptx(target: str) -> str:
    """Emit pure-PTX 8.8 ``0 B``-spill BF16 tanh-approx GELU using hardware ``tanh.approx.f32``."""
    return f"""
.version 8.8
.target {target}
.address_size 64

.visible .entry dit_gelu_tanh_bf16(
    .param .u64 p_x,
    .param .u64 p_out,
    .param .u32 p_total
) {{
    .reg .pred %p_ok;
    .reg .b16 %h_x, %h_o;
    .reg .u32 %r_idx, %r_tot;
    .reg .u64 %rd_x, %rd_o, %rd_off, %rd_p;
    .reg .f32 %f_x, %f_x2, %f_x3, %f_inner, %f_t, %f_y;

    mov.u32 %r_idx, %ctaid.x;
    shl.b32 %r_idx, %r_idx, 8;
    mov.u32 %r_tot, %tid.x;
    add.u32 %r_idx, %r_idx, %r_tot;
    ld.param.u32 %r_tot, [p_total];
    setp.lt.u32 %p_ok, %r_idx, %r_tot;
    @!%p_ok bra L_EXIT;

    ld.param.u64 %rd_x, [p_x];
    ld.param.u64 %rd_o, [p_out];
    mul.wide.u32 %rd_off, %r_idx, 2;
    add.u64 %rd_p, %rd_x, %rd_off;
    ld.global.u16 %h_x, [%rd_p];
    cvt.f32.bf16 %f_x, %h_x;

    // 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
    mul.rn.f32 %f_x2, %f_x, %f_x;
    mul.rn.f32 %f_x3, %f_x2, %f_x;
    fma.rn.f32 %f_inner, {_GELU_CUBIC_HEX}, %f_x3, %f_x;
    mul.rn.f32 %f_inner, %f_inner, {_SQRT_2_OVER_PI_HEX};
    tanh.approx.f32 %f_t, %f_inner;
    add.rn.f32 %f_t, %f_t, {_ONE_HEX};
    mul.rn.f32 %f_y, %f_x, {_HALF_HEX};
    mul.rn.f32 %f_y, %f_y, %f_t;

    cvt.rn.bf16.f32 %h_o, %f_y;
    add.u64 %rd_p, %rd_o, %rd_off;
    st.global.u16 [%rd_p], %h_o;
L_EXIT:
    ret;
}}
"""


def _get_gelu_kernel(target: str) -> NativeKernel:
    return get_native_kernel(
        "dit_blackwell.gelu_tanh",
        (target,),
        "dit_gelu_tanh_bf16",
        lambda: compile_ptx_to_cubin(
            gelu_tanh_bf16_ptx(target),
            target=target,
            allow_spill=False,
            lint=True,
        )[0],
    )


def gelu_tanh_bf16(
    x: Any,
    *,
    out: Any = None,
    target: str | None = None,
    stream: Any = None,
) -> Any:
    """Launch pure-PTX 8.8 BF16 tanh-approx GELU on CUDA."""
    _check_cuda_tensor("x", x, ("bfloat16",), "gelu_tanh_bf16")
    shape = tuple(int(v) for v in x.shape)
    if out is None:
        out = alloc_like(x, shape, dtype="bfloat16")
    else:
        _check_cuda_tensor("out", out, ("bfloat16",), "gelu_tanh_bf16")
        if tuple(int(v) for v in out.shape) != shape:
            raise ValueError(f"gelu_tanh_bf16: out shape {tuple(out.shape)} != {shape}")
    total = 1
    for d in shape:
        total *= d
    if total == 0:
        return out
    eff_target = str(resolve_target(target))
    eff_stream = resolve_stream(ref=x, stream=stream)
    nk = _get_gelu_kernel(eff_target)
    nk.launch(
        grid=((total + 255) // 256, 1, 1),
        block=(256, 1, 1),
        args=[x, out, int(total)],
        stream=eff_stream,
    )
    return out


def transpose_4d_middle_bf16_ptx(target: str) -> str:
    """Emit pure-PTX 8.8 ``0 B``-spill bit-exact ``[B, A, C, D] -> [B, C, A, D]`` BF16 transpose."""
    return f"""
.version 8.8
.target {target}
.address_size 64

.visible .entry dit_transpose_4d_middle_bf16(
    .param .u64 p_in,
    .param .u64 p_out,
    .param .u32 p_total,
    .param .u32 p_a,
    .param .u32 p_c,
    .param .u32 p_d
) {{
    .reg .pred %p_ok;
    .reg .b16 %h_v;
    .reg .u32 %r_out, %r_tot, %r_a, %r_c, %r_d, %r_di, %r_ai, %r_ci, %r_bi, %r_t, %r_in;
    .reg .u64 %rd_in, %rd_out, %rd_off, %rd_p;

    mov.u32 %r_out, %ctaid.x;
    shl.b32 %r_out, %r_out, 8;
    mov.u32 %r_tot, %tid.x;
    add.u32 %r_out, %r_out, %r_tot;
    ld.param.u32 %r_tot, [p_total];
    setp.lt.u32 %p_ok, %r_out, %r_tot;
    @!%p_ok bra L_EXIT;

    ld.param.u32 %r_a, [p_a];
    ld.param.u32 %r_c, [p_c];
    ld.param.u32 %r_d, [p_d];

    // Output is [B, C, A, D] (coalesced writes along D)
    rem.u32 %r_di, %r_out, %r_d;
    div.u32 %r_t, %r_out, %r_d;
    rem.u32 %r_ai, %r_t, %r_a;
    div.u32 %r_t, %r_t, %r_a;
    rem.u32 %r_ci, %r_t, %r_c;
    div.u32 %r_bi, %r_t, %r_c;

    // Input is [B, A, C, D]
    mad.lo.u32 %r_in, %r_bi, %r_a, %r_ai;
    mad.lo.u32 %r_in, %r_in, %r_c, %r_ci;
    mad.lo.u32 %r_in, %r_in, %r_d, %r_di;

    ld.param.u64 %rd_in, [p_in];
    ld.param.u64 %rd_out, [p_out];
    mul.wide.u32 %rd_off, %r_in, 2;
    add.u64 %rd_p, %rd_in, %rd_off;
    ld.global.u16 %h_v, [%rd_p];
    mul.wide.u32 %rd_off, %r_out, 2;
    add.u64 %rd_p, %rd_out, %rd_off;
    st.global.u16 [%rd_p], %h_v;
L_EXIT:
    ret;
}}
"""


def _get_transpose_4d_kernel(target: str) -> NativeKernel:
    return get_native_kernel(
        "dit_blackwell.transpose_4d_middle",
        (target,),
        "dit_transpose_4d_middle_bf16",
        lambda: compile_ptx_to_cubin(
            transpose_4d_middle_bf16_ptx(target),
            target=target,
            allow_spill=False,
            lint=True,
        )[0],
    )


def transpose_4d_middle_bf16(
    x: Any,
    *,
    out: Any = None,
    target: str | None = None,
    stream: Any = None,
) -> Any:
    """Bit-exact ``[B, A, C, D] -> [B, C, A, D]`` BF16 layout transpose on CUDA."""
    _check_cuda_tensor("x", x, ("bfloat16",), "transpose_4d_middle_bf16")
    if len(x.shape) != 4:
        raise ValueError(f"transpose_4d_middle_bf16: expected 4-D x, got {tuple(x.shape)}")
    B, A, C, D = (int(v) for v in x.shape)
    out_shape = (B, C, A, D)
    if out is None:
        out = alloc_like(x, out_shape, dtype="bfloat16")
    else:
        _check_cuda_tensor("out", out, ("bfloat16",), "transpose_4d_middle_bf16")
        if tuple(int(v) for v in out.shape) != out_shape:
            raise ValueError(f"transpose_4d_middle_bf16: out shape {tuple(out.shape)} != {out_shape}")
    total = B * A * C * D
    if total == 0:
        return out
    eff_target = str(resolve_target(target))
    eff_stream = resolve_stream(ref=x, stream=stream)
    nk = _get_transpose_4d_kernel(eff_target)
    nk.launch(
        grid=((total + 255) // 256, 1, 1),
        block=(256, 1, 1),
        args=[x, out, int(total), int(A), int(C), int(D)],
        stream=eff_stream,
    )
    return out


# ---------------------------------------------------------------------------
# 6. GPU-Friendly VSA Top-K Block-Score Sparse Selector (PTX 8.8, 0 B spills)
# ---------------------------------------------------------------------------


def vsa_select_topk_blocks_ptx(target: str) -> str:
    """Emit pure-PTX 8.8 ``0 B``-spill zero-host-sync VSA Top-K block-score CSR selector.

    Selects ``eff_k = min(top_k, n_kv)`` highest-scoring KV blocks per query-block row
    (``block_scores: F32[num_rows, n_kv]``) under strict deterministic tie-breaking (higher score
    wins; ties broken by smaller KV block index; NaN canonicalized to ``-inf``), optionally
    forcing the diagonal self-block ``row % n_kv``, then parallel rank-sorts selected indices
    into ascending CSR order with optional bit-31 ``FULL`` flag (``0x80000000``).
    """
    # Emit deterministic 32-lane warp max-argmax reduction with %r_has validity flag
    warp_argmax_lines: list[str] = []
    for off in (16, 8, 4, 2, 1):
        warp_argmax_lines.extend(
            [
                f"    shfl.sync.bfly.b32 %f_ov, %f_bv, {off}, 31, 0xffffffff;",
                f"    shfl.sync.bfly.b32 %r_oi, %r_bi, {off}, 31, 0xffffffff;",
                f"    shfl.sync.bfly.b32 %r_oh, %r_bh, {off}, 31, 0xffffffff;",
                "    // Take peer if peer valid AND (self invalid OR ov > bv OR (ov == bv && oi < bi))",
                "    setp.ne.u32 %p_oh, %r_oh, 0;",
                "    setp.eq.u32 %p_self_inv, %r_bh, 0;",
                "    setp.gt.f32 %p_gt, %f_ov, %f_bv;",
                "    setp.eq.f32 %p_eq, %f_ov, %f_bv;",
                "    setp.lt.u32 %p_lti, %r_oi, %r_bi;",
                "    and.pred %p_tie, %p_eq, %p_lti;",
                "    or.pred %p_better, %p_gt, %p_tie;",
                "    or.pred %p_better, %p_better, %p_self_inv;",
                "    and.pred %p_take, %p_oh, %p_better;",
                "    selp.f32 %f_bv, %f_ov, %f_bv, %p_take;",
                "    selp.u32 %r_bi, %r_oi, %r_bi, %p_take;",
                "    selp.u32 %r_bh, %r_oh, %r_bh, %p_take;",
            ]
        )
    warp_argmax_str = "\n".join(warp_argmax_lines)

    # Fixed-order warp 1..7 merge in thread 0
    cta_argmax_lines: list[str] = [
        "    ld.shared.f32 %f_bv, [s_val+0];",
        "    ld.shared.u32 %r_bi, [s_idx+0];",
        "    ld.shared.u32 %r_bh, [s_has+0];",
    ]
    for w_i in range(1, 8):
        off_b = w_i * 4
        cta_argmax_lines.extend(
            [
                f"    ld.shared.f32 %f_ov, [s_val+{off_b}];",
                f"    ld.shared.u32 %r_oi, [s_idx+{off_b}];",
                f"    ld.shared.u32 %r_oh, [s_has+{off_b}];",
                "    setp.ne.u32 %p_oh, %r_oh, 0;",
                "    setp.eq.u32 %p_self_inv, %r_bh, 0;",
                "    setp.gt.f32 %p_gt, %f_ov, %f_bv;",
                "    setp.eq.f32 %p_eq, %f_ov, %f_bv;",
                "    setp.lt.u32 %p_lti, %r_oi, %r_bi;",
                "    and.pred %p_tie, %p_eq, %p_lti;",
                "    or.pred %p_better, %p_gt, %p_tie;",
                "    or.pred %p_better, %p_better, %p_self_inv;",
                "    and.pred %p_take, %p_oh, %p_better;",
                "    selp.f32 %f_bv, %f_ov, %f_bv, %p_take;",
                "    selp.u32 %r_bi, %r_oi, %r_bi, %p_take;",
                "    selp.u32 %r_bh, %r_oh, %r_bh, %p_take;",
            ]
        )
    cta_argmax_str = "\n".join(cta_argmax_lines)

    return f"""
.version 8.8
.target {target}
.address_size 64

.visible .entry dit_vsa_select_topk_blocks(
    .param .u64 p_scores,
    .param .u64 p_kv_num,
    .param .u64 p_kv_idx,
    .param .u32 p_n_kv,
    .param .u32 p_top_k,
    .param .u32 p_force_diag,
    .param .u32 p_mark_full
) {{
    .shared .align 4 .f32 s_val[8];
    .shared .align 4 .u32 s_idx[8];
    .shared .align 4 .u32 s_has[8];
    .shared .align 4 .u32 s_sel[{_MAX_VSA_TOPK}];
    .shared .align 4 .f32 s_last_val;
    .shared .align 4 .u32 s_last_idx;
    .shared .align 4 .u32 s_has_bound;

    .reg .pred %p_loop, %p_k, %p_nan, %p_skip, %p_hb, %p_ltv, %p_eqv, %p_gti, %p_ok_cand;
    .reg .pred %p_oh, %p_self_inv, %p_gt, %p_eq, %p_lti, %p_tie, %p_better, %p_take, %p_l0, %p_t0;
    .reg .pred %p_fd, %p_mf, %p_out, %p_rl, %p_less;
    .reg .u32 %r_row, %r_tid, %r_lane, %r_warp, %r_nkv, %r_topk, %r_effk, %r_fd, %r_mf;
    .reg .u32 %r_diag, %r_t, %r_k, %r_bi, %r_bh, %r_oi, %r_oh, %r_last_idx, %r_hb;
    .reg .u32 %r_my_idx, %r_other_idx, %r_rank, %r_j, %r_enc, %r_out_off;
    .reg .u64 %rd_sc_row, %rd_knum, %rd_kidx_row, %rd_tmp, %rd_p, %rd_sp;
    .reg .f32 %f_v, %f_bv, %f_ov, %f_last_val;

    mov.u32 %r_row, %ctaid.x;
    mov.u32 %r_tid, %tid.x;
    and.b32 %r_lane, %r_tid, 31;
    shr.u32 %r_warp, %r_tid, 5;

    ld.param.u32 %r_nkv, [p_n_kv];
    ld.param.u32 %r_topk, [p_top_k];
    ld.param.u32 %r_fd, [p_force_diag];
    ld.param.u32 %r_mf, [p_mark_full];
    min.u32 %r_effk, %r_topk, %r_nkv;
    min.u32 %r_effk, %r_effk, {_MAX_VSA_TOPK};

    mul.wide.u32 %rd_tmp, %r_row, %r_nkv;
    shl.b64 %rd_tmp, %rd_tmp, 2;
    ld.param.u64 %rd_sc_row, [p_scores];
    add.u64 %rd_sc_row, %rd_sc_row, %rd_tmp;

    ld.param.u64 %rd_knum, [p_kv_num];
    mul.wide.u32 %rd_tmp, %r_row, %r_topk;
    shl.b64 %rd_tmp, %rd_tmp, 2;
    ld.param.u64 %rd_kidx_row, [p_kv_idx];
    add.u64 %rd_kidx_row, %rd_kidx_row, %rd_tmp;

    // Optional forced diagonal self-block (row % n_kv)
    rem.u32 %r_diag, %r_row, %r_nkv;
    setp.ne.u32 %p_fd, %r_fd, 0;
    mov.u32 %r_t, 0;

    setp.eq.u32 %p_t0, %r_tid, 0;
    @!%p_t0 bra L_INIT_SYNC;
    st.shared.u32 [s_has_bound], 0;
    st.shared.f32 [s_last_val], 0f00000000;
    st.shared.u32 [s_last_idx], 0;
    @%p_fd st.shared.u32 [s_sel+0], %r_diag;
    // Write kv_num_blocks[row] = eff_k
    mul.wide.u32 %rd_tmp, %r_row, 4;
    add.u64 %rd_p, %rd_knum, %rd_tmp;
    st.global.u32 [%rd_p], %r_effk;
L_INIT_SYNC:
    bar.sync 0;

    selp.u32 %r_t, 1, 0, %p_fd;

L_TOPK:
    setp.lt.u32 %p_loop, %r_t, %r_effk;
    @!%p_loop bra L_SORT;

    ld.shared.u32 %r_hb, [s_has_bound];
    ld.shared.f32 %f_last_val, [s_last_val];
    ld.shared.u32 %r_last_idx, [s_last_idx];
    setp.ne.u32 %p_hb, %r_hb, 0;

    mov.f32 %f_bv, {_NEG_INF_HEX};
    mov.u32 %r_bi, 0;
    mov.u32 %r_bh, 0;

    mov.u32 %r_k, %r_tid;
L_SCAN:
    setp.lt.u32 %p_k, %r_k, %r_nkv;
    @!%p_k bra L_SCAN_DONE;

    // Skip forced diagonal if force_diag != 0
    setp.eq.u32 %p_skip, %r_k, %r_diag;
    and.pred %p_skip, %p_skip, %p_fd;
    @%p_skip bra L_SCAN_NEXT;

    mul.wide.u32 %rd_tmp, %r_k, 4;
    add.u64 %rd_p, %rd_sc_row, %rd_tmp;
    ld.global.f32 %f_v, [%rd_p];
    // Canonicalize NaN -> -inf
    setp.neu.f32 %p_nan, %f_v, %f_v;
    selp.f32 %f_v, {_NEG_INF_HEX}, %f_v, %p_nan;

    // If previous pick bound exists, enforce strict lexicographic order: (v < last_v) || (v == last_v && k > last_i)
    @!%p_hb bra L_CAND_OK;
    setp.lt.f32 %p_ltv, %f_v, %f_last_val;
    setp.eq.f32 %p_eqv, %f_v, %f_last_val;
    setp.gt.u32 %p_gti, %r_k, %r_last_idx;
    and.pred %p_tie, %p_eqv, %p_gti;
    or.pred %p_ok_cand, %p_ltv, %p_tie;
    @!%p_ok_cand bra L_SCAN_NEXT;

L_CAND_OK:
    setp.eq.u32 %p_self_inv, %r_bh, 0;
    setp.gt.f32 %p_gt, %f_v, %f_bv;
    setp.eq.f32 %p_eq, %f_v, %f_bv;
    setp.lt.u32 %p_lti, %r_k, %r_bi;
    and.pred %p_tie, %p_eq, %p_lti;
    or.pred %p_better, %p_gt, %p_tie;
    or.pred %p_better, %p_better, %p_self_inv;
    selp.f32 %f_bv, %f_v, %f_bv, %p_better;
    selp.u32 %r_bi, %r_k, %r_bi, %p_better;
    selp.u32 %r_bh, 1, %r_bh, %p_better;

L_SCAN_NEXT:
    add.u32 %r_k, %r_k, 256;
    bra L_SCAN;
L_SCAN_DONE:

{warp_argmax_str}

    setp.eq.u32 %p_l0, %r_lane, 0;
    @!%p_l0 bra L_CTA_SYNC;
    mul.wide.u32 %rd_tmp, %r_warp, 4;
    mov.u64 %rd_sp, s_val;
    add.u64 %rd_sp, %rd_sp, %rd_tmp;
    st.shared.f32 [%rd_sp], %f_bv;
    mov.u64 %rd_sp, s_idx;
    add.u64 %rd_sp, %rd_sp, %rd_tmp;
    st.shared.u32 [%rd_sp], %r_bi;
    mov.u64 %rd_sp, s_has;
    add.u64 %rd_sp, %rd_sp, %rd_tmp;
    st.shared.u32 [%rd_sp], %r_bh;
L_CTA_SYNC:
    bar.sync 0;

    @!%p_t0 bra L_NEXT_PASS;
{cta_argmax_str}
    mul.wide.u32 %rd_tmp, %r_t, 4;
    mov.u64 %rd_sp, s_sel;
    add.u64 %rd_sp, %rd_sp, %rd_tmp;
    st.shared.u32 [%rd_sp], %r_bi;
    st.shared.f32 [s_last_val], %f_bv;
    st.shared.u32 [s_last_idx], %r_bi;
    st.shared.u32 [s_has_bound], 1;
L_NEXT_PASS:
    bar.sync 0;
    add.u32 %r_t, %r_t, 1;
    bra L_TOPK;

L_SORT:
    // Parallel O(eff_k) exact rank sort for unique indices s_sel[0..eff_k-1]
    setp.lt.u32 %p_out, %r_tid, %r_effk;
    @!%p_out bra L_EXIT;

    mul.wide.u32 %rd_tmp, %r_tid, 4;
    mov.u64 %rd_sp, s_sel;
    add.u64 %rd_sp, %rd_sp, %rd_tmp;
    ld.shared.u32 %r_my_idx, [%rd_sp];

    mov.u32 %r_rank, 0;
    mov.u32 %r_j, 0;
L_RANK:
    setp.lt.u32 %p_rl, %r_j, %r_effk;
    @!%p_rl bra L_RANK_DONE;
    mul.wide.u32 %rd_tmp, %r_j, 4;
    mov.u64 %rd_sp, s_sel;
    add.u64 %rd_sp, %rd_sp, %rd_tmp;
    ld.shared.u32 %r_other_idx, [%rd_sp];
    setp.lt.u32 %p_less, %r_other_idx, %r_my_idx;
    selp.u32 %r_out_off, 1, 0, %p_less;
    add.u32 %r_rank, %r_rank, %r_out_off;
    add.u32 %r_j, %r_j, 1;
    bra L_RANK;
L_RANK_DONE:

    setp.ne.u32 %p_mf, %r_mf, 0;
    or.b32 %r_enc, %r_my_idx, 0x80000000;
    selp.u32 %r_enc, %r_enc, %r_my_idx, %p_mf;

    mul.wide.u32 %rd_tmp, %r_rank, 4;
    add.u64 %rd_p, %rd_kidx_row, %rd_tmp;
    st.global.u32 [%rd_p], %r_enc;
L_EXIT:
    ret;
}}
"""


def _get_vsa_topk_kernel(target: str) -> NativeKernel:
    return get_native_kernel(
        "dit_blackwell.vsa_select_topk",
        (target,),
        "dit_vsa_select_topk_blocks",
        lambda: compile_ptx_to_cubin(
            vsa_select_topk_blocks_ptx(target),
            target=target,
            allow_spill=False,
            lint=True,
        )[0],
    )


def vsa_select_topk_blocks(
    block_scores: Any,
    top_k: int,
    *,
    force_diagonal: bool = True,
    mark_full: bool = True,
    kv_num_blocks: Any = None,
    kv_indices: Any = None,
    target: str | None = None,
    stream: Any = None,
) -> tuple[Any, Any]:
    """Launch pure-PTX 8.8 GPU VSA Top-K block selector into static CSR buffers (0 host syncs)."""
    _check_cuda_tensor("block_scores", block_scores, ("float32",), "vsa_select_topk_blocks")
    if len(block_scores.shape) not in (2, 4):
        raise ValueError(
            f"vsa_select_topk_blocks: expected 2-D [rows, n_kv] or 4-D [B, H, n_q, n_kv], got {tuple(block_scores.shape)}"
        )
    if len(block_scores.shape) == 4:
        B, H, nq, nkv = (int(v) for v in block_scores.shape)
        num_rows = B * H * nq
        num_shape: tuple[int, ...] = (B, H, nq)
        idx_shape: tuple[int, ...] = (B, H, nq, int(top_k))
    else:
        num_rows, nkv = (int(v) for v in block_scores.shape)
        num_shape = (num_rows,)
        idx_shape = (num_rows, int(top_k))

    tk = int(top_k)
    if tk <= 0 or tk > _MAX_VSA_TOPK:
        raise ValueError(f"vsa_select_topk_blocks: top_k must be in 1..{_MAX_VSA_TOPK}, got {top_k}")
    if nkv <= 0:
        raise ValueError(f"vsa_select_topk_blocks: n_kv must be > 0, got {nkv}")

    if kv_num_blocks is None:
        kv_num_blocks = alloc_like(block_scores, num_shape, dtype="int32")
    else:
        _check_cuda_tensor("kv_num_blocks", kv_num_blocks, ("int32",), "vsa_select_topk_blocks")
        if tuple(int(v) for v in kv_num_blocks.shape) != num_shape:
            raise ValueError(f"vsa_select_topk_blocks: kv_num_blocks shape {tuple(kv_num_blocks.shape)} != {num_shape}")

    if kv_indices is None:
        kv_indices = alloc_like(block_scores, idx_shape, dtype="int32")
    else:
        _check_cuda_tensor("kv_indices", kv_indices, ("int32",), "vsa_select_topk_blocks")
        if tuple(int(v) for v in kv_indices.shape) != idx_shape:
            raise ValueError(f"vsa_select_topk_blocks: kv_indices shape {tuple(kv_indices.shape)} != {idx_shape}")

    if num_rows == 0:
        return kv_num_blocks, kv_indices
    eff_target = str(resolve_target(target))
    eff_stream = resolve_stream(ref=block_scores, stream=stream)
    nk = _get_vsa_topk_kernel(eff_target)
    nk.launch(
        grid=(num_rows, 1, 1),
        block=(256, 1, 1),
        args=[
            block_scores,
            kv_num_blocks,
            kv_indices,
            int(nkv),
            tk,
            1 if force_diagonal else 0,
            1 if mark_full else 0,
        ],
        stream=eff_stream,
    )
    return kv_num_blocks, kv_indices


# ---------------------------------------------------------------------------
# CPU Preflight Compiler & Audit Utility ($0.00)
# ---------------------------------------------------------------------------


def compile_dit_ptx_kernels(target: str) -> list[dict[str, Any]]:
    """Compile ALL pure-PTX DiT kernels for ``target`` on CPU ($0.00) and audit spills + ``fence_lint``."""
    specs: list[tuple[str, str, str]] = [
        ("adaln_zero_layer_w_bf16", "8.8", adaln_zero_norm_bf16_ptx(target, mode="layer", has_weight=True)),
        ("adaln_zero_layer_now_bf16", "8.8", adaln_zero_norm_bf16_ptx(target, mode="layer", has_weight=False)),
        ("adaln_zero_rms_w_bf16", "8.8", adaln_zero_norm_bf16_ptx(target, mode="rms", has_weight=True)),
        ("adaln_zero_rms_now_bf16", "8.8", adaln_zero_norm_bf16_ptx(target, mode="rms", has_weight=False)),
        ("gated_residual_add_bf16", "8.8", gated_residual_add_bf16_ptx(target)),
        (
            "qk_norm_mrope3d_table_bhnd_bf16",
            "8.8",
            qk_norm_mrope_3d_bf16_ptx(target, trig_mode="table", layout="bhnd"),
        ),
        (
            "qk_norm_mrope3d_table_bnhd2bhnd_bf16",
            "8.8",
            qk_norm_mrope_3d_bf16_ptx(target, trig_mode="table", layout="bnhd_to_bhnd"),
        ),
        (
            "qk_norm_mrope3d_ptx95_2pi_bhnd_bf16",
            "9.5",
            qk_norm_mrope_3d_bf16_ptx(target, trig_mode="ptx95_2pi", layout="bhnd"),
        ),
        (
            "qk_norm_mrope3d_ptx95_2pi_bnhd2bhnd_bf16",
            "9.5",
            qk_norm_mrope_3d_bf16_ptx(target, trig_mode="ptx95_2pi", layout="bnhd_to_bhnd"),
        ),
        ("svdquant_residual_r16_bf16", "8.8", svdquant_lowrank_residual_bf16_ptx(target, rank=16)),
        ("svdquant_residual_r32_bf16", "8.8", svdquant_lowrank_residual_bf16_ptx(target, rank=32)),
        ("gelu_tanh_bf16", "8.8", gelu_tanh_bf16_ptx(target)),
        ("transpose_4d_middle_bf16", "8.8", transpose_4d_middle_bf16_ptx(target)),
        ("vsa_select_topk_blocks", "8.8", vsa_select_topk_blocks_ptx(target)),
    ]
    records: list[dict[str, Any]] = []
    for name, ptx_ver, ptx_src in specs:
        reports = sleek_ptx.lint_text(ptx_src)
        verdict = sleek_ptx.verdict(reports)
        n_diag = sum(len(getattr(r, "diagnostics", ())) for r in reports)
        cubin, st = compile_ptx_to_cubin(ptx_src, target=target, allow_spill=False, lint=True)
        records.append(
            {
                "name": name,
                "target": target,
                "ptx_version": ptx_ver,
                "regs": int(st.get("regs", 0)),
                "stack_bytes": int(st.get("stack_bytes", 0)),
                "spill_stores": int(st.get("spill_stores", 0)),
                "spill_loads": int(st.get("spill_loads", 0)),
                "smem_bytes": int(st.get("smem_bytes", 0)),
                "cubin_bytes": len(cubin),
                "fence_lint_verdict": verdict,
                "fence_lint_diagnostics": n_diag,
            }
        )
    return records
