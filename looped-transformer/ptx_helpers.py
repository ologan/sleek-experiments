# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Pure-PTX 8.8 ``0 B``-spill helper kernels for Looped / Recurrent-Depth Transformers.

Every kernel emitted here targets Blackwell (``sm_120a``, ``sm_100f``, ``sm_103f``) using
strictly public ``sleek.ptx`` and ``sleek.quant`` APIs with zero PyTorch dependency,
zero local-memory stack spills (``allow_spill=False``), and clean ``sleek_ptx.lint_text``
verification:

  1. ``convergence_halt_ptx``: deterministic single-CTA FP32 reduction computing
     ``||h_t - h_{t-1}||_2^2 / (||h_t||_2^2 + eps)`` on GPU, writing ``continue_flag[0] = 0|1``
     (and optional ``metric_out[0]`` + fused copy-back ``h_prev <- h_curr`` for zero-MEMCPY WHILE loops).
  2. ``ouro_exit_gate_ptx``: Ouro / LoopLM per-token sigmoid gate projection + cumulative survival
     halting probability update (``cdf_t = cdf_{t-1} + (1 - cdf_{t-1}) * p_t``) + GPU exit flag.
  3. ``huginn_input_inject_ptx``: fused Huginn Prelude injection adapter
     ``h_in = rmsnorm(alpha * h_prev + beta * x_prelude, w_adapt)`` (supports both additive
     ``alpha=1, beta=1`` and learned scalar mix).
  4. ``gather_rows_bounded_ptx`` & ``scatter_rows_bounded_ptx``: CUDAGraph-safe ragged row
     compaction paired with ``sleek.algorithms.select_flagged`` + ``Bounded(indices, count)``,
     with 2-instruction inactive-CTA early exit and atomic-free deterministic scatter/accumulate.
  5. ``while_flag_step_ptx``: self-contained pure-PTX 8.8 CUDA conditional graph controllers
     (``looped_while_flag_init``, ``looped_while_flag_step``, ``looped_set_cond_from_flag``)
     using ``.extern .func cudaGraphSetConditional``.
  6. Core transformer block helpers: ``rms_norm_bf16_ptx``, ``swiglu_bf16_ptx``,
     ``residual_add_bf16_ptx``, ``mla_append_kv_ptx``, ``compute_paged_slots_ptx``, and
     ``mor_update_flags_ptx``.

Each kernel is paired with an exact ``float64`` NumPy reference oracle for offline CPU verification.
"""
from __future__ import annotations

import hashlib
import math
from typing import Any

import numpy as np
from sleek.ptx import (
    NativeKernel,
    alloc_like,
    compile_ptx_to_cubin,
    dtype_name,
    emit_cta_reduce_sum_256,
    f32_hex,
    get_native_kernel,
    resolve_stream,
    resolve_target,
)
from sleek.quant import bf16_u16_to_f32, f32_to_bf16_u16

__all__ = [
    "BLACKWELL_TARGETS",
    "bf16_sha256_np",
    "compile_all_ptx_helpers",
    "compute_paged_slots",
    "compute_paged_slots_ptx",
    "compute_paged_slots_ref",
    "convergence_halt",
    "convergence_halt_ptx",
    "convergence_halt_ref_f64",
    "from_cuda_bf16",
    "gather_rows_bounded",
    "gather_rows_bounded_ptx",
    "gather_rows_bounded_ref_f64",
    "huginn_input_inject",
    "huginn_input_inject_ptx",
    "huginn_input_inject_ref_f64",
    "mla_append_kv",
    "mla_append_kv_ptx",
    "mor_update_flags",
    "mor_update_flags_ptx",
    "mor_update_flags_ref_f64",
    "ouro_exit_gate",
    "ouro_exit_gate_ptx",
    "ouro_exit_gate_ref_f64",
    "residual_add_bf16",
    "residual_add_bf16_ptx",
    "rms_norm_bf16",
    "rms_norm_bf16_ptx",
    "round_bf16_np",
    "scatter_rows_bounded",
    "scatter_rows_bounded_ptx",
    "scatter_rows_bounded_ref_f64",
    "swiglu_bf16",
    "swiglu_bf16_ptx",
    "to_cuda_bf16",
    "while_flag_step_ptx",
]

BLACKWELL_TARGETS: tuple[str, ...] = ("sm_120a", "sm_100f", "sm_103f")

_LOG2E_HEX = f32_hex(1.0 / math.log(2.0))
_CLAMP_EXP_LO_HEX = f32_hex(-88.0)
_CLAMP_EXP_HI_HEX = f32_hex(88.0)

_BLOCK_SHIFT: dict[int, int] = {16: 4, 32: 5, 64: 6}
_VALID_D_LATENT = (128, 256, 512)
_VALID_D_ROPE = (32, 64)


# ---------------------------------------------------------------------------
# BF16 Host/Device Conversion & Hashing Helpers (Zero PyTorch)
# ---------------------------------------------------------------------------


def round_bf16_np(arr: np.ndarray) -> np.ndarray:
    """Round an array to exact IEEE BF16 RNE and return its float64 value."""
    u16 = f32_to_bf16_u16(np.ascontiguousarray(arr, dtype=np.float32))
    return bf16_u16_to_f32(u16).astype(np.float64)


def bf16_sha256_np(arr: np.ndarray) -> str:
    """Deterministic SHA-256 over the raw little-endian uint16 BF16 bit pattern."""
    u16 = f32_to_bf16_u16(np.ascontiguousarray(arr, dtype=np.float32))
    return hashlib.sha256(np.ascontiguousarray(u16, dtype="<u2").tobytes()).hexdigest()


def to_cuda_bf16(arr: np.ndarray) -> Any:
    """Upload a NumPy array to a contiguous CUDA ``sleek.bfloat16`` tensor."""
    import sleek

    u16 = f32_to_bf16_u16(np.ascontiguousarray(arr, dtype=np.float32))
    return sleek.from_numpy(u16).to("cuda").view(sleek.bfloat16).reshape(tuple(int(d) for d in arr.shape))


def from_cuda_bf16(t: Any) -> np.ndarray:
    """Download a CUDA ``sleek.bfloat16`` tensor to host ``np.float32``."""
    import sleek

    return bf16_u16_to_f32(t.view(sleek.uint16).cpu().numpy())


def _check_cuda(name: str, t: Any, want_dts: tuple[str, ...], fn_name: str) -> str:
    if not getattr(t, "is_cuda", False):
        raise TypeError(f"{fn_name}: {name} must live on CUDA")
    dt = dtype_name(t)
    if dt not in want_dts:
        raise TypeError(f"{fn_name}: {name} must have dtype in {want_dts}, got {dt}")
    if hasattr(t, "is_contiguous") and not t.is_contiguous():
        raise ValueError(f"{fn_name}: {name} must be contiguous")
    return dt


def _cached_helper(target: str, key_tag: str, entry_name: str, ptx_fn) -> NativeKernel:
    def _compile() -> bytes:
        ptx = ptx_fn()
        cubin, _stats = compile_ptx_to_cubin(ptx, target=target, allow_spill=False, lint=True)
        return cubin

    return get_native_kernel("looped_transformer", (key_tag, target), entry_name, _compile)


# ---------------------------------------------------------------------------
# 1. Convergence Halting Kernel (||h_t - h_{t-1}||_2^2 / (||h_t||_2^2 + eps))
# ---------------------------------------------------------------------------


def convergence_halt_ptx(target: str) -> str:
    """Emit pure-PTX 8.8 zero-spill single-CTA convergence-norm halting kernel.

    Computes ``ratio = sum((h_curr - h_prev)^2) / (sum(h_curr^2) + eps)`` in deterministic
    8-warp FP32 reduction, writes ``continue_flag[0] = 1`` iff ``ratio > tol_sq`` (else ``0``),
    optionally stores ``metric_out[0] = ratio`` (when ``p_metric_out != 0``), and optionally
    copies ``h_prev[i] = h_curr[i]`` in-kernel (when ``p_copy_back != 0``) so single-step
    CUDA 13.5 ``WHILE`` loops require zero ``CU_GRAPH_NODE_TYPE_MEMCPY`` nodes.
    """
    red_diff = "\n".join(
        emit_cta_reduce_sum_256(
            "%f_diff_sq",
            "smem_diff",
            lane_reg="%r_lane",
            warp_reg="%r_warp",
            tmp_f32="%f_sh",
            tmp_u64="%rd_tmp",
            ptr_u64="%rd_sm",
            pred_reg="%p_l0",
            label="AFTER_CONV_DIFF",
        )
    )
    red_norm = "\n".join(
        emit_cta_reduce_sum_256(
            "%f_norm_sq",
            "smem_norm",
            lane_reg="%r_lane",
            warp_reg="%r_warp",
            tmp_f32="%f_sh",
            tmp_u64="%rd_tmp",
            ptr_u64="%rd_sm",
            pred_reg="%p_l0",
            label="AFTER_CONV_NORM",
        )
    )
    return f"""
.version 8.8
.target {target}
.address_size 64

.visible .entry looped_convergence_halt_bf16(
    .param .u64 p_h_curr,
    .param .u64 p_h_prev,
    .param .u64 p_continue_flag,
    .param .u64 p_metric_out,
    .param .u32 p_n,
    .param .f32 p_tol_sq,
    .param .f32 p_eps,
    .param .u32 p_copy_back
)
.maxntid 256, 1, 1
{{
    .shared .align 4 .f32 smem_diff[8];
    .shared .align 4 .f32 smem_norm[8];
    .reg .pred %p_loop, %p_l0, %p_t0, %p_cont, %p_copy, %p_has_m;
    .reg .b16 %h_c, %h_p;
    .reg .u32 %r_tid, %r_lane, %r_warp, %r_n, %r_i, %r_copy, %r_flag;
    .reg .u64 %rd_c, %rd_p, %rd_flag, %rd_m, %rd_off, %rd_tmp, %rd_sm, %rd_addr;
    .reg .f32 %f_c, %f_p, %f_d, %f_diff_sq, %f_norm_sq, %f_sh, %f_eps, %f_tol_sq, %f_den, %f_ratio;

    mov.u32 %r_tid, %tid.x;
    and.b32 %r_lane, %r_tid, 31;
    shr.u32 %r_warp, %r_tid, 5;

    ld.param.u64 %rd_c, [p_h_curr];
    ld.param.u64 %rd_p, [p_h_prev];
    ld.param.u64 %rd_flag, [p_continue_flag];
    ld.param.u64 %rd_m, [p_metric_out];
    ld.param.u32 %r_n, [p_n];
    ld.param.f32 %f_tol_sq, [p_tol_sq];
    ld.param.f32 %f_eps, [p_eps];
    ld.param.u32 %r_copy, [p_copy_back];
    setp.ne.u32 %p_copy, %r_copy, 0;

    mov.f32 %f_diff_sq, 0f00000000;
    mov.f32 %f_norm_sq, 0f00000000;
    mov.u32 %r_i, %r_tid;
L_CONV:
    setp.lt.u32 %p_loop, %r_i, %r_n;
    @!%p_loop bra L_CONV_DONE;

    mul.wide.u32 %rd_off, %r_i, 2;
    add.u64 %rd_addr, %rd_c, %rd_off;
    ld.global.u16 %h_c, [%rd_addr];
    cvt.f32.bf16 %f_c, %h_c;

    add.u64 %rd_addr, %rd_p, %rd_off;
    ld.global.u16 %h_p, [%rd_addr];
    cvt.f32.bf16 %f_p, %h_p;

    sub.f32 %f_d, %f_c, %f_p;
    fma.rn.f32 %f_diff_sq, %f_d, %f_d, %f_diff_sq;
    fma.rn.f32 %f_norm_sq, %f_c, %f_c, %f_norm_sq;

    @%p_copy st.global.u16 [%rd_addr], %h_c;

    add.u32 %r_i, %r_i, 256;
    bra L_CONV;
L_CONV_DONE:

{red_diff}
{red_norm}

    setp.eq.u32 %p_t0, %r_tid, 0;
    @!%p_t0 bra L_EXIT;

    add.f32 %f_den, %f_norm_sq, %f_eps;
    div.rn.f32 %f_ratio, %f_diff_sq, %f_den;

    setp.ne.u64 %p_has_m, %rd_m, 0;
    @%p_has_m st.global.f32 [%rd_m], %f_ratio;

    // setp.gt.f32 evaluates false on NaN, safely halting divergent states.
    setp.gt.f32 %p_cont, %f_ratio, %f_tol_sq;
    selp.u32 %r_flag, 1, 0, %p_cont;
    st.global.s32 [%rd_flag], %r_flag;

L_EXIT:
    ret;
}}
"""


def convergence_halt_ref_f64(
    h_curr: np.ndarray,
    h_prev: np.ndarray,
    *,
    tol_sq: float,
    eps: float = 1e-8,
) -> tuple[int, float]:
    """Exact float64 reference for ``convergence_halt``."""
    hc = np.asarray(h_curr, dtype=np.float64).reshape(-1)
    hp = np.asarray(h_prev, dtype=np.float64).reshape(-1)
    if hc.shape != hp.shape:
        raise ValueError(f"convergence_halt_ref_f64: shape mismatch {hc.shape} vs {hp.shape}")
    diff_sq = float(np.sum((hc - hp) ** 2))
    norm_sq = float(np.sum(hc**2))
    ratio = diff_sq / (norm_sq + float(eps))
    cont = 1 if (math.isfinite(ratio) and ratio > float(tol_sq)) else 0
    return cont, ratio


def convergence_halt(
    h_curr: Any,
    h_prev: Any,
    continue_flag: Any,
    *,
    tol_sq: float,
    eps: float = 1e-8,
    metric_out: Any = None,
    copy_back: bool = False,
    target: str | None = None,
    stream: Any = None,
) -> Any:
    """Compute relative convergence norm on GPU and write ``continue_flag[0] = 0|1`` (zero host sync)."""
    _check_cuda("h_curr", h_curr, ("bfloat16",), "convergence_halt")
    _check_cuda("h_prev", h_prev, ("bfloat16",), "convergence_halt")
    _check_cuda("continue_flag", continue_flag, ("int32",), "convergence_halt")
    if tuple(h_curr.shape) != tuple(h_prev.shape):
        raise ValueError(f"convergence_halt: shape mismatch {tuple(h_curr.shape)} vs {tuple(h_prev.shape)}")
    metric_ptr = 0
    if metric_out is not None:
        _check_cuda("metric_out", metric_out, ("float32",), "convergence_halt")
        metric_ptr = int(metric_out.data_ptr())
    n = int(h_curr.numel())
    eff_target = str(resolve_target(target))
    eff_stream = resolve_stream(ref=h_curr, stream=stream)
    nk = _cached_helper(
        eff_target, "convergence_halt", "looped_convergence_halt_bf16", lambda: convergence_halt_ptx(eff_target)
    )
    nk.launch(
        grid=(1, 1, 1),
        block=(256, 1, 1),
        args=[
            h_curr,
            h_prev,
            continue_flag,
            ("u64", metric_ptr),
            ("u32", n),
            ("f32", float(tol_sq)),
            ("f32", float(eps)),
            ("u32", 1 if copy_back else 0),
        ],
        stream=eff_stream,
    )
    return continue_flag


# ---------------------------------------------------------------------------
# 2. Ouro Cumulative Halting Exit Gate Kernel
# ---------------------------------------------------------------------------


def ouro_exit_gate_ptx(target: str) -> str:
    """Emit pure-PTX 8.8 zero-spill Ouro/LoopLM learned exit-gate kernel.

    For each token ``b in 0..B-1``:
      - ``logit_b = dot(h[b, :], w_gate[:]) + b_gate`` (deterministic 8-warp FP32 reduction)
      - ``p_b = sigmoid(logit_b)``
      - ``cdf_new = cdf_old + (1 - cdf_old) * p_b`` (monotone survival CDF in ``[0, 1]``)
      - ``active_mask[b] = 1`` if ``cdf_new < threshold`` else ``0``
      - Updates ``cum_prob[b] = cdf_new`` and sets ``continue_flag[0] = 1`` iff any token
        remains active (zero host sync, atomic-free, 0-bit deterministic).
    """
    cta_red = "\n".join(
        emit_cta_reduce_sum_256(
            "%f_dot",
            "smem_gate",
            lane_reg="%r_lane",
            warp_reg="%r_warp",
            tmp_f32="%f_sh",
            tmp_u64="%rd_tmp",
            ptr_u64="%rd_sm",
            pred_reg="%p_l0",
            label="AFTER_OURO_DOT",
        )
    )
    return f"""
.version 8.8
.target {target}
.address_size 64

.visible .entry looped_ouro_exit_gate_bf16(
    .param .u64 p_h,
    .param .u64 p_w_gate,
    .param .u64 p_cum_prob,
    .param .u64 p_active_mask,
    .param .u64 p_continue_flag,
    .param .u32 p_batch,
    .param .u32 p_d,
    .param .f32 p_b_gate,
    .param .f32 p_threshold
)
.maxntid 256, 1, 1
{{
    .shared .align 4 .f32 smem_gate[8];
    .reg .pred %p_b_loop, %p_c_loop, %p_l0, %p_t0, %p_act;
    .reg .b16 %h_x;
    .reg .u32 %r_tid, %r_lane, %r_warp, %r_b, %r_batch, %r_d, %r_c, %r_any, %r_act;
    .reg .u64 %rd_h, %rd_wg, %rd_cum, %rd_mask, %rd_flag, %rd_row, %rd_off, %rd_tmp, %rd_sm, %rd_p;
    .reg .f32 %f_dot, %f_x, %f_w, %f_sh, %f_bg, %f_thr, %f_z, %f_e, %f_prob, %f_cdf, %f_rem;

    mov.u32 %r_tid, %tid.x;
    and.b32 %r_lane, %r_tid, 31;
    shr.u32 %r_warp, %r_tid, 5;

    ld.param.u64 %rd_h, [p_h];
    ld.param.u64 %rd_wg, [p_w_gate];
    ld.param.u64 %rd_cum, [p_cum_prob];
    ld.param.u64 %rd_mask, [p_active_mask];
    ld.param.u64 %rd_flag, [p_continue_flag];
    ld.param.u32 %r_batch, [p_batch];
    ld.param.u32 %r_d, [p_d];
    ld.param.f32 %f_bg, [p_b_gate];
    ld.param.f32 %f_thr, [p_threshold];

    mov.u32 %r_any, 0;
    mov.u32 %r_b, 0;
L_BATCH:
    setp.lt.u32 %p_b_loop, %r_b, %r_batch;
    @!%p_b_loop bra L_BATCH_DONE;

    mul.wide.u32 %rd_tmp, %r_b, %r_d;
    shl.b64 %rd_tmp, %rd_tmp, 1;
    add.u64 %rd_row, %rd_h, %rd_tmp;

    mov.f32 %f_dot, 0f00000000;
    mov.u32 %r_c, %r_tid;
L_DOT:
    setp.lt.u32 %p_c_loop, %r_c, %r_d;
    @!%p_c_loop bra L_DOT_DONE;
    mul.wide.u32 %rd_off, %r_c, 2;
    add.u64 %rd_p, %rd_row, %rd_off;
    ld.global.u16 %h_x, [%rd_p];
    cvt.f32.bf16 %f_x, %h_x;
    mul.wide.u32 %rd_off, %r_c, 4;
    add.u64 %rd_p, %rd_wg, %rd_off;
    ld.global.f32 %f_w, [%rd_p];
    fma.rn.f32 %f_dot, %f_x, %f_w, %f_dot;
    add.u32 %r_c, %r_c, 256;
    bra L_DOT;
L_DOT_DONE:

{cta_red}

    setp.eq.u32 %p_t0, %r_tid, 0;
    @!%p_t0 bra L_NEXT_B;

    // logit = dot + b_gate; p = 1 / (1 + exp(-logit))
    add.f32 %f_z, %f_dot, %f_bg;
    neg.f32 %f_z, %f_z;
    max.f32 %f_z, %f_z, {_CLAMP_EXP_LO_HEX};
    min.f32 %f_z, %f_z, {_CLAMP_EXP_HI_HEX};
    mul.rn.f32 %f_z, %f_z, {_LOG2E_HEX};
    ex2.approx.f32 %f_e, %f_z;
    add.f32 %f_e, %f_e, 0f3F800000;
    div.rn.f32 %f_prob, 0f3F800000, %f_e;

    // cdf_new = min(1.0, cdf_old + max(0.0, 1.0 - cdf_old) * p)
    mul.wide.u32 %rd_off, %r_b, 4;
    add.u64 %rd_p, %rd_cum, %rd_off;
    ld.global.f32 %f_cdf, [%rd_p];
    sub.f32 %f_rem, 0f3F800000, %f_cdf;
    max.f32 %f_rem, %f_rem, 0f00000000;
    fma.rn.f32 %f_cdf, %f_rem, %f_prob, %f_cdf;
    min.f32 %f_cdf, %f_cdf, 0f3F800000;
    st.global.f32 [%rd_p], %f_cdf;

    setp.lt.f32 %p_act, %f_cdf, %f_thr;
    selp.u32 %r_act, 1, 0, %p_act;
    add.u64 %rd_p, %rd_mask, %rd_off;
    st.global.s32 [%rd_p], %r_act;
    or.b32 %r_any, %r_any, %r_act;

L_NEXT_B:
    bar.sync 0;
    add.u32 %r_b, %r_b, 1;
    bra L_BATCH;
L_BATCH_DONE:

    setp.eq.u32 %p_t0, %r_tid, 0;
    @%p_t0 st.global.s32 [%rd_flag], %r_any;
    ret;
}}
"""


def ouro_exit_gate_ref_f64(
    h: np.ndarray,
    w_gate: np.ndarray,
    cum_prob: np.ndarray,
    *,
    b_gate: float = 0.0,
    threshold: float = 0.9,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Exact float64 reference for ``ouro_exit_gate``."""
    h64 = np.asarray(h, dtype=np.float64)
    wg = np.asarray(w_gate, dtype=np.float64)
    cdf = np.asarray(cum_prob, dtype=np.float64).copy()
    logits = h64 @ wg + float(b_gate)
    clamped = np.clip(-logits, -88.0, 88.0)
    p = 1.0 / (1.0 + np.exp(clamped))
    rem = np.maximum(0.0, 1.0 - cdf)
    cdf_new = np.minimum(1.0, cdf + rem * p)
    active = (cdf_new < float(threshold)).astype(np.int32)
    cont = int(np.any(active != 0))
    return cdf_new, active, cont


def ouro_exit_gate(
    h: Any,
    w_gate: Any,
    cum_prob: Any,
    active_mask: Any,
    continue_flag: Any,
    *,
    b_gate: float = 0.0,
    threshold: float = 0.9,
    target: str | None = None,
    stream: Any = None,
) -> Any:
    """Update Ouro cumulative halting probabilities and GPU continue flag (zero host sync)."""
    _check_cuda("h", h, ("bfloat16",), "ouro_exit_gate")
    _check_cuda("w_gate", w_gate, ("float32",), "ouro_exit_gate")
    _check_cuda("cum_prob", cum_prob, ("float32",), "ouro_exit_gate")
    _check_cuda("active_mask", active_mask, ("int32",), "ouro_exit_gate")
    _check_cuda("continue_flag", continue_flag, ("int32",), "ouro_exit_gate")
    if len(h.shape) != 2:
        raise ValueError(f"ouro_exit_gate: h must be 2-D [B, D], got {tuple(h.shape)}")
    B, D = int(h.shape[0]), int(h.shape[1])
    eff_target = str(resolve_target(target))
    eff_stream = resolve_stream(ref=h, stream=stream)
    nk = _cached_helper(
        eff_target, "ouro_exit_gate", "looped_ouro_exit_gate_bf16", lambda: ouro_exit_gate_ptx(eff_target)
    )
    nk.launch(
        grid=(1, 1, 1),
        block=(256, 1, 1),
        args=[
            h,
            w_gate,
            cum_prob,
            active_mask,
            continue_flag,
            ("u32", B),
            ("u32", D),
            ("f32", float(b_gate)),
            ("f32", float(threshold)),
        ],
        stream=eff_stream,
    )
    return continue_flag


# ---------------------------------------------------------------------------
# 3. Huginn Input-Injection Adapter Kernel: rmsnorm(alpha*h_prev + beta*x_prelude, w)
# ---------------------------------------------------------------------------


def huginn_input_inject_ptx(target: str) -> str:
    """Emit pure-PTX 8.8 zero-spill fused Huginn input-injection adapter kernel.

    Computes ``out[b] = rmsnorm(alpha * h_prev[b] + beta * x_prelude[b], w_adapt, eps)``
    with deterministic 8-warp FP32 reduction (1 CTA per token row, 0 B stack spills).
    """
    cta_red = "\n".join(
        emit_cta_reduce_sum_256(
            "%f_ss",
            "smem_inj",
            lane_reg="%r_lane",
            warp_reg="%r_warp",
            tmp_f32="%f_sh",
            tmp_u64="%rd_tmp",
            ptr_u64="%rd_sm",
            pred_reg="%p_l0",
            label="AFTER_INJ_RED",
        )
    )
    return f"""
.version 8.8
.target {target}
.address_size 64

.visible .entry looped_huginn_input_inject_bf16(
    .param .u64 p_h_prev,
    .param .u64 p_x_prelude,
    .param .u64 p_w_adapt,
    .param .u64 p_out,
    .param .u32 p_d,
    .param .f32 p_alpha,
    .param .f32 p_beta,
    .param .f32 p_eps
)
.maxntid 256, 1, 1
{{
    .shared .align 4 .f32 smem_inj[8];
    .reg .pred %p_loop, %p_l0;
    .reg .b16 %h_hp, %h_xp, %h_w, %h_o;
    .reg .u32 %r_row, %r_tid, %r_lane, %r_warp, %r_d, %r_c;
    .reg .u64 %rd_hp, %rd_xp, %rd_w, %rd_o, %rd_tmp, %rd_sm, %rd_p;
    .reg .f32 %f_ss, %f_hp, %f_xp, %f_mix, %f_w, %f_sh, %f_alpha, %f_beta, %f_d, %f_eps, %f_inv;

    mov.u32 %r_row, %ctaid.x;
    mov.u32 %r_tid, %tid.x;
    and.b32 %r_lane, %r_tid, 31;
    shr.u32 %r_warp, %r_tid, 5;
    ld.param.u32 %r_d, [p_d];
    ld.param.f32 %f_alpha, [p_alpha];
    ld.param.f32 %f_beta, [p_beta];
    ld.param.f32 %f_eps, [p_eps];

    mul.wide.u32 %rd_tmp, %r_row, %r_d;
    shl.b64 %rd_tmp, %rd_tmp, 1;
    ld.param.u64 %rd_hp, [p_h_prev];
    add.u64 %rd_hp, %rd_hp, %rd_tmp;
    ld.param.u64 %rd_xp, [p_x_prelude];
    add.u64 %rd_xp, %rd_xp, %rd_tmp;
    ld.param.u64 %rd_o, [p_out];
    add.u64 %rd_o, %rd_o, %rd_tmp;
    ld.param.u64 %rd_w, [p_w_adapt];

    mov.f32 %f_ss, 0f00000000;
    mov.u32 %r_c, %r_tid;
L_SUM:
    setp.lt.u32 %p_loop, %r_c, %r_d;
    @!%p_loop bra L_SUM_DONE;
    mul.wide.u32 %rd_tmp, %r_c, 2;
    add.u64 %rd_p, %rd_hp, %rd_tmp;
    ld.global.u16 %h_hp, [%rd_p];
    cvt.f32.bf16 %f_hp, %h_hp;
    add.u64 %rd_p, %rd_xp, %rd_tmp;
    ld.global.u16 %h_xp, [%rd_p];
    cvt.f32.bf16 %f_xp, %h_xp;
    mul.rn.f32 %f_mix, %f_hp, %f_alpha;
    fma.rn.f32 %f_mix, %f_xp, %f_beta, %f_mix;
    fma.rn.f32 %f_ss, %f_mix, %f_mix, %f_ss;
    add.u32 %r_c, %r_c, 256;
    bra L_SUM;
L_SUM_DONE:

{cta_red}

    cvt.rn.f32.u32 %f_d, %r_d;
    div.rn.f32 %f_ss, %f_ss, %f_d;
    add.f32 %f_ss, %f_ss, %f_eps;
    sqrt.rn.f32 %f_ss, %f_ss;
    div.rn.f32 %f_inv, 0f3F800000, %f_ss;

    mov.u32 %r_c, %r_tid;
L_NORM:
    setp.lt.u32 %p_loop, %r_c, %r_d;
    @!%p_loop bra L_DONE;
    mul.wide.u32 %rd_tmp, %r_c, 2;
    add.u64 %rd_p, %rd_hp, %rd_tmp;
    ld.global.u16 %h_hp, [%rd_p];
    cvt.f32.bf16 %f_hp, %h_hp;
    add.u64 %rd_p, %rd_xp, %rd_tmp;
    ld.global.u16 %h_xp, [%rd_p];
    cvt.f32.bf16 %f_xp, %h_xp;
    mul.rn.f32 %f_mix, %f_hp, %f_alpha;
    fma.rn.f32 %f_mix, %f_xp, %f_beta, %f_mix;
    add.u64 %rd_p, %rd_w, %rd_tmp;
    ld.global.u16 %h_w, [%rd_p];
    cvt.f32.bf16 %f_w, %h_w;
    mul.rn.f32 %f_mix, %f_mix, %f_inv;
    mul.rn.f32 %f_mix, %f_mix, %f_w;
    cvt.rn.bf16.f32 %h_o, %f_mix;
    add.u64 %rd_p, %rd_o, %rd_tmp;
    st.global.u16 [%rd_p], %h_o;
    add.u32 %r_c, %r_c, 256;
    bra L_NORM;
L_DONE:
    ret;
}}
"""


def huginn_input_inject_ref_f64(
    h_prev: np.ndarray,
    x_prelude: np.ndarray,
    w_adapt: np.ndarray,
    *,
    alpha: float = 1.0,
    beta: float = 1.0,
    eps: float = 1e-6,
) -> np.ndarray:
    """Exact float64 reference for ``huginn_input_inject``."""
    mix = float(alpha) * np.asarray(h_prev, dtype=np.float64) + float(beta) * np.asarray(x_prelude, dtype=np.float64)
    inv_rms = 1.0 / np.sqrt(np.mean(mix * mix, axis=-1, keepdims=True) + float(eps))
    return mix * inv_rms * np.asarray(w_adapt, dtype=np.float64)


def huginn_input_inject(
    h_prev: Any,
    x_prelude: Any,
    w_adapt: Any,
    *,
    alpha: float = 1.0,
    beta: float = 1.0,
    eps: float = 1e-6,
    out: Any = None,
    target: str | None = None,
    stream: Any = None,
) -> Any:
    """Fused Huginn Prelude injection adapter ``rmsnorm(alpha*h_prev + beta*x_prelude, w_adapt)``."""
    _check_cuda("h_prev", h_prev, ("bfloat16",), "huginn_input_inject")
    _check_cuda("x_prelude", x_prelude, ("bfloat16",), "huginn_input_inject")
    _check_cuda("w_adapt", w_adapt, ("bfloat16",), "huginn_input_inject")
    if len(h_prev.shape) != 2 or tuple(h_prev.shape) != tuple(x_prelude.shape):
        raise ValueError(
            f"huginn_input_inject: expected matching 2-D [B, D], got {tuple(h_prev.shape)} vs {tuple(x_prelude.shape)}"
        )
    B, D = int(h_prev.shape[0]), int(h_prev.shape[1])
    if out is None:
        out = alloc_like(h_prev, (B, D))
    else:
        _check_cuda("out", out, ("bfloat16",), "huginn_input_inject")
    eff_target = str(resolve_target(target))
    eff_stream = resolve_stream(ref=h_prev, stream=stream)
    nk = _cached_helper(
        eff_target, "huginn_input_inject", "looped_huginn_input_inject_bf16", lambda: huginn_input_inject_ptx(eff_target)
    )
    nk.launch(
        grid=(B, 1, 1),
        block=(256, 1, 1),
        args=[
            h_prev,
            x_prelude,
            w_adapt,
            out,
            ("u32", D),
            ("f32", float(alpha)),
            ("f32", float(beta)),
            ("f32", float(eps)),
        ],
        stream=eff_stream,
    )
    return out


# ---------------------------------------------------------------------------
# 4. CUDAGraph-Safe Bounded Ragged Row Compaction (Gather & Scatter)
# ---------------------------------------------------------------------------


def gather_rows_bounded_ptx(target: str) -> str:
    """Emit pure-PTX 8.8 zero-spill GPU-count-predicated BF16 row gather kernel.

    Grid: ``(max_rows, 1, 1)``, Block: ``(256, 1, 1)``.
    CTAs with ``ctaid.x >= count[0]`` exit immediately (zero HBM traffic for exited tokens,
    zero host sync inside captured ``CUDAGraph``). Uses vectorized ``v4.b32`` (16 B = 8 BF16)
    copies for aligned spans plus a clean ``u16`` tail for arbitrary ``D``.
    """
    return f"""
.version 8.8
.target {target}
.address_size 64

.visible .entry looped_gather_rows_bounded_bf16(
    .param .u64 p_src,
    .param .u64 p_indices,
    .param .u64 p_count,
    .param .u64 p_dst,
    .param .u32 p_d,
    .param .u32 p_src_rows
)
.maxntid 256, 1, 1
{{
    .reg .pred %p_oob, %p_loop, %p_vec;
    .reg .b16 %h_v;
    .reg .s32 %s_cnt, %s_src_row;
    .reg .u32 %r_row, %r_tid, %r_d, %r_src_rows, %r_vec_end, %r_c, %r_v0, %r_v1, %r_v2, %r_v3;
    .reg .u64 %rd_src, %rd_dst, %rd_idx, %rd_cnt, %rd_tmp, %rd_srow, %rd_drow, %rd_sp, %rd_dp;

    mov.u32 %r_row, %ctaid.x;
    ld.param.u64 %rd_cnt, [p_count];
    ld.global.s32 %s_cnt, [%rd_cnt];
    setp.le.s32 %p_oob, %s_cnt, 0;
    @%p_oob bra DONE;
    setp.ge.u32 %p_oob, %r_row, %s_cnt;
    @%p_oob bra DONE;

    ld.param.u64 %rd_idx, [p_indices];
    mul.wide.u32 %rd_tmp, %r_row, 4;
    add.u64 %rd_idx, %rd_idx, %rd_tmp;
    ld.global.s32 %s_src_row, [%rd_idx];
    setp.lt.s32 %p_oob, %s_src_row, 0;
    @%p_oob bra DONE;
    ld.param.u32 %r_src_rows, [p_src_rows];
    setp.ge.u32 %p_oob, %s_src_row, %r_src_rows;
    @%p_oob bra DONE;

    mov.u32 %r_tid, %tid.x;
    ld.param.u32 %r_d, [p_d];

    mul.wide.u32 %rd_tmp, %s_src_row, %r_d;
    shl.b64 %rd_tmp, %rd_tmp, 1;
    ld.param.u64 %rd_src, [p_src];
    add.u64 %rd_srow, %rd_src, %rd_tmp;

    mul.wide.u32 %rd_tmp, %r_row, %r_d;
    shl.b64 %rd_tmp, %rd_tmp, 1;
    ld.param.u64 %rd_dst, [p_dst];
    add.u64 %rd_drow, %rd_dst, %rd_tmp;

    // Fast path: 16-byte (8 BF16) coalesced vectorized loop when row pointers are 16B-aligned
    or.b64 %rd_tmp, %rd_srow, %rd_drow;
    and.b64 %rd_tmp, %rd_tmp, 15;
    setp.eq.u64 %p_vec, %rd_tmp, 0;
    @!%p_vec bra SCALAR_START;

    and.b32 %r_vec_end, %r_d, 0xFFFFFFF8;
    shl.b32 %r_c, %r_tid, 3;
L_VEC:
    setp.lt.u32 %p_loop, %r_c, %r_vec_end;
    @!%p_loop bra L_TAIL_INIT;
    mul.wide.u32 %rd_tmp, %r_c, 2;
    add.u64 %rd_sp, %rd_srow, %rd_tmp;
    add.u64 %rd_dp, %rd_drow, %rd_tmp;
    ld.global.v4.b32 {{%r_v0, %r_v1, %r_v2, %r_v3}}, [%rd_sp];
    st.global.v4.b32 [%rd_dp], {{%r_v0, %r_v1, %r_v2, %r_v3}};
    add.u32 %r_c, %r_c, 2048;
    bra L_VEC;

L_TAIL_INIT:
    add.u32 %r_c, %r_vec_end, %r_tid;
    bra L_SCALAR;

SCALAR_START:
    mov.u32 %r_c, %r_tid;
L_SCALAR:
    setp.lt.u32 %p_loop, %r_c, %r_d;
    @!%p_loop bra DONE;
    mul.wide.u32 %rd_tmp, %r_c, 2;
    add.u64 %rd_sp, %rd_srow, %rd_tmp;
    add.u64 %rd_dp, %rd_drow, %rd_tmp;
    ld.global.u16 %h_v, [%rd_sp];
    st.global.u16 [%rd_dp], %h_v;
    add.u32 %r_c, %r_c, 256;
    bra L_SCALAR;

DONE:
    ret;
}}
"""


def scatter_rows_bounded_ptx(target: str) -> str:
    """Emit pure-PTX 8.8 zero-spill GPU-count-predicated BF16 row scatter/accumulate kernel.

    Grid: ``(max_rows, 1, 1)``, Block: ``(256, 1, 1)``.
    CTAs with ``ctaid.x >= count[0]`` exit immediately. Unique destination indices from
    ``sleek.algorithms.select_flagged`` guarantee zero data races and 0-bit determinism
    without atomics for both overwrite (``accumulate=0``) and residual-add (``accumulate=1``).
    """
    return f"""
.version 8.8
.target {target}
.address_size 64

.visible .entry looped_scatter_rows_bounded_bf16(
    .param .u64 p_dst,
    .param .u64 p_src,
    .param .u64 p_indices,
    .param .u64 p_count,
    .param .u32 p_d,
    .param .u32 p_dst_rows,
    .param .u32 p_accumulate
)
.maxntid 256, 1, 1
{{
    .reg .pred %p_oob, %p_loop, %p_acc, %p_vec;
    .reg .b16 %h_s, %h_d, %h_o;
    .reg .s32 %s_cnt, %s_dst_row;
    .reg .u32 %r_row, %r_tid, %r_d, %r_dst_rows, %r_acc, %r_vec_end, %r_c, %r_v0, %r_v1, %r_v2, %r_v3;
    .reg .u64 %rd_dst, %rd_src, %rd_idx, %rd_cnt, %rd_tmp, %rd_drow, %rd_srow, %rd_dp, %rd_sp;
    .reg .f32 %f_s, %f_d, %f_o;

    mov.u32 %r_row, %ctaid.x;
    ld.param.u64 %rd_cnt, [p_count];
    ld.global.s32 %s_cnt, [%rd_cnt];
    setp.le.s32 %p_oob, %s_cnt, 0;
    @%p_oob bra DONE;
    setp.ge.u32 %p_oob, %r_row, %s_cnt;
    @%p_oob bra DONE;

    ld.param.u64 %rd_idx, [p_indices];
    mul.wide.u32 %rd_tmp, %r_row, 4;
    add.u64 %rd_idx, %rd_idx, %rd_tmp;
    ld.global.s32 %s_dst_row, [%rd_idx];
    setp.lt.s32 %p_oob, %s_dst_row, 0;
    @%p_oob bra DONE;
    ld.param.u32 %r_dst_rows, [p_dst_rows];
    setp.ge.u32 %p_oob, %s_dst_row, %r_dst_rows;
    @%p_oob bra DONE;

    mov.u32 %r_tid, %tid.x;
    ld.param.u32 %r_d, [p_d];
    ld.param.u32 %r_acc, [p_accumulate];
    setp.ne.u32 %p_acc, %r_acc, 0;

    mul.wide.u32 %rd_tmp, %s_dst_row, %r_d;
    shl.b64 %rd_tmp, %rd_tmp, 1;
    ld.param.u64 %rd_dst, [p_dst];
    add.u64 %rd_drow, %rd_dst, %rd_tmp;

    mul.wide.u32 %rd_tmp, %r_row, %r_d;
    shl.b64 %rd_tmp, %rd_tmp, 1;
    ld.param.u64 %rd_src, [p_src];
    add.u64 %rd_srow, %rd_src, %rd_tmp;

    @%p_acc bra ACC_START;

    // Overwrite fast path: 16-byte vectorized copy when aligned
    or.b64 %rd_tmp, %rd_srow, %rd_drow;
    and.b64 %rd_tmp, %rd_tmp, 15;
    setp.eq.u64 %p_vec, %rd_tmp, 0;
    @!%p_vec bra COPY_SCALAR_START;

    and.b32 %r_vec_end, %r_d, 0xFFFFFFF8;
    shl.b32 %r_c, %r_tid, 3;
L_COPY_VEC:
    setp.lt.u32 %p_loop, %r_c, %r_vec_end;
    @!%p_loop bra L_COPY_TAIL_INIT;
    mul.wide.u32 %rd_tmp, %r_c, 2;
    add.u64 %rd_sp, %rd_srow, %rd_tmp;
    add.u64 %rd_dp, %rd_drow, %rd_tmp;
    ld.global.v4.b32 {{%r_v0, %r_v1, %r_v2, %r_v3}}, [%rd_sp];
    st.global.v4.b32 [%rd_dp], {{%r_v0, %r_v1, %r_v2, %r_v3}};
    add.u32 %r_c, %r_c, 2048;
    bra L_COPY_VEC;

L_COPY_TAIL_INIT:
    add.u32 %r_c, %r_vec_end, %r_tid;
    bra L_COPY_SCALAR;

COPY_SCALAR_START:
    mov.u32 %r_c, %r_tid;
L_COPY_SCALAR:
    setp.lt.u32 %p_loop, %r_c, %r_d;
    @!%p_loop bra DONE;
    mul.wide.u32 %rd_tmp, %r_c, 2;
    add.u64 %rd_sp, %rd_srow, %rd_tmp;
    add.u64 %rd_dp, %rd_drow, %rd_tmp;
    ld.global.u16 %h_s, [%rd_sp];
    st.global.u16 [%rd_dp], %h_s;
    add.u32 %r_c, %r_c, 256;
    bra L_COPY_SCALAR;

ACC_START:
    mov.u32 %r_c, %r_tid;
L_ACC:
    setp.lt.u32 %p_loop, %r_c, %r_d;
    @!%p_loop bra DONE;
    mul.wide.u32 %rd_tmp, %r_c, 2;
    add.u64 %rd_sp, %rd_srow, %rd_tmp;
    add.u64 %rd_dp, %rd_drow, %rd_tmp;
    ld.global.u16 %h_s, [%rd_sp];
    ld.global.u16 %h_d, [%rd_dp];
    cvt.f32.bf16 %f_s, %h_s;
    cvt.f32.bf16 %f_d, %h_d;
    add.f32 %f_o, %f_d, %f_s;
    cvt.rn.bf16.f32 %h_o, %f_o;
    st.global.u16 [%rd_dp], %h_o;
    add.u32 %r_c, %r_c, 256;
    bra L_ACC;

DONE:
    ret;
}}
"""


def gather_rows_bounded_ref_f64(
    src: np.ndarray,
    indices: np.ndarray,
    count: int,
    *,
    out: np.ndarray | None = None,
) -> np.ndarray:
    """Exact NumPy reference for ``gather_rows_bounded``."""
    src_arr = np.asarray(src, dtype=np.float64)
    idx_arr = np.asarray(indices, dtype=np.int32).reshape(-1)
    max_rows = int(idx_arr.shape[0])
    D = int(src_arr.shape[1])
    dst = np.zeros((max_rows, D), dtype=np.float64) if out is None else np.asarray(out, dtype=np.float64).copy()
    cnt = max(0, min(int(count), max_rows))
    for r in range(cnt):
        srow = int(idx_arr[r])
        if 0 <= srow < src_arr.shape[0]:
            dst[r] = src_arr[srow]
    return dst


def scatter_rows_bounded_ref_f64(
    dst: np.ndarray,
    src: np.ndarray,
    indices: np.ndarray,
    count: int,
    *,
    accumulate: bool = False,
) -> np.ndarray:
    """Exact NumPy reference for ``scatter_rows_bounded``."""
    out = np.asarray(dst, dtype=np.float64).copy()
    src_arr = np.asarray(src, dtype=np.float64)
    idx_arr = np.asarray(indices, dtype=np.int32).reshape(-1)
    cnt = max(0, min(int(count), int(idx_arr.shape[0]), int(src_arr.shape[0])))
    for r in range(cnt):
        drow = int(idx_arr[r])
        if 0 <= drow < out.shape[0]:
            if accumulate:
                out[drow] = out[drow] + src_arr[r]
            else:
                out[drow] = src_arr[r]
    return out


def gather_rows_bounded(
    x: Any,
    indices: Any,
    count: Any,
    *,
    out: Any = None,
    target: str | None = None,
    stream: Any = None,
) -> Any:
    """Gather the first ``count[0]`` rows indexed by ``indices`` from ``x`` with zero host sync."""
    _check_cuda("x", x, ("bfloat16",), "gather_rows_bounded")
    _check_cuda("indices", indices, ("int32",), "gather_rows_bounded")
    _check_cuda("count", count, ("int32",), "gather_rows_bounded")
    src_rows, D = int(x.shape[0]), int(x.shape[1])
    max_rows = int(indices.shape[0])
    if out is None:
        out = alloc_like(x, (max_rows, D))
    else:
        _check_cuda("out", out, ("bfloat16",), "gather_rows_bounded")
    eff_target = str(resolve_target(target))
    eff_stream = resolve_stream(ref=x, stream=stream)
    nk = _cached_helper(
        eff_target,
        "gather_rows_bounded",
        "looped_gather_rows_bounded_bf16",
        lambda: gather_rows_bounded_ptx(eff_target),
    )
    nk.launch(
        grid=(max_rows, 1, 1),
        block=(256, 1, 1),
        args=[x, indices, count, out, ("u32", D), ("u32", src_rows)],
        stream=eff_stream,
    )
    return out


def scatter_rows_bounded(
    dst: Any,
    src: Any,
    indices: Any,
    count: Any,
    *,
    accumulate: bool = False,
    target: str | None = None,
    stream: Any = None,
) -> Any:
    """Scatter (or residual-add) the first ``count[0]`` rows of ``src`` into ``dst[indices[r]]``."""
    _check_cuda("dst", dst, ("bfloat16",), "scatter_rows_bounded")
    _check_cuda("src", src, ("bfloat16",), "scatter_rows_bounded")
    _check_cuda("indices", indices, ("int32",), "scatter_rows_bounded")
    _check_cuda("count", count, ("int32",), "scatter_rows_bounded")
    dst_rows, D = int(dst.shape[0]), int(dst.shape[1])
    max_rows = int(indices.shape[0])
    eff_target = str(resolve_target(target))
    eff_stream = resolve_stream(ref=dst, stream=stream)
    nk = _cached_helper(
        eff_target,
        "scatter_rows_bounded",
        "looped_scatter_rows_bounded_bf16",
        lambda: scatter_rows_bounded_ptx(eff_target),
    )
    nk.launch(
        grid=(max_rows, 1, 1),
        block=(256, 1, 1),
        args=[dst, src, indices, count, ("u32", D), ("u32", dst_rows), ("u32", 1 if accumulate else 0)],
        stream=eff_stream,
    )
    return dst


# ---------------------------------------------------------------------------
# 5. Pure-PTX 8.8 CUDA Conditional WHILE/IF Flag Step Kernels (Standalone Fallback)
# ---------------------------------------------------------------------------


def while_flag_step_ptx(target: str) -> str:
    """Emit pure-PTX 8.8 zero-spill conditional graph kernels (``cudaGraphSetConditional``).

    Provides three tiny 1-thread entry points for ``sleek.cuda.GraphBuilder``:
      - ``looped_while_flag_init(handle, continue_flag, state, step_idx)``:
        Entry check before entering ``WHILE`` (supports 0-iteration early exit!).
        ``state[0] = steps_left``, ``state[1] = iters_executed``.
      - ``looped_while_flag_step(handle, continue_flag, state, step_idx)``:
        Decrements ``state[0]``, increments ``state[1]`` and ``step_idx[0]``, continues iff
        ``state[0] > 0 && continue_flag[0] != 0``.
      - ``looped_set_cond_from_flag(handle, continue_flag, state)``:
        Sets an inner ``IF`` conditional handle to ``1`` iff ``state[0] > 0 && continue_flag[0] != 0``
        (used by 2-step zero-copy ping-pong ``WHILE`` loops to gate the odd second half-step!).
    """
    return f"""
.version 8.8
.target {target}
.address_size 64

.extern .func cudaGraphSetConditional
(
    .param .b64 cudaGraphSetConditional_param_0,
    .param .b32 cudaGraphSetConditional_param_1
)
;

.visible .entry looped_while_flag_init(
    .param .u64 p_handle,
    .param .u64 p_continue_flag,
    .param .u64 p_state,
    .param .u64 p_step_idx
)
.maxntid 1, 1, 1
{{
    .reg .pred %p_stop, %p_flag, %p_has_idx;
    .reg .s32 %r_left, %r_flag;
    .reg .u32 %u_val;
    .reg .u64 %rd_h, %rd_flag, %rd_st, %rd_idx;

    ld.param.u64 %rd_h, [p_handle];
    ld.param.u64 %rd_flag, [p_continue_flag];
    ld.param.u64 %rd_st, [p_state];
    ld.param.u64 %rd_idx, [p_step_idx];

    setp.ne.u64 %p_has_idx, %rd_idx, 0;
    @%p_has_idx st.global.s32 [%rd_idx], 0;

    ld.global.s32 %r_left, [%rd_st+0];
    setp.le.s32 %p_stop, %r_left, 0;
    @%p_stop bra STOP_INIT;

    ld.global.s32 %r_flag, [%rd_flag];
    setp.eq.s32 %p_flag, %r_flag, 0;
    @%p_flag bra STOP_INIT;

    mov.u32 %u_val, 1;
    bra SET_INIT;
STOP_INIT:
    mov.u32 %u_val, 0;
SET_INIT:
    {{
        .param .b64 param0;
        .param .b32 param1;
        st.param.b64 [param0+0], %rd_h;
        st.param.b32 [param1+0], %u_val;
        call.uni cudaGraphSetConditional, (param0, param1);
    }}
    ret;
}}

.visible .entry looped_while_flag_step(
    .param .u64 p_handle,
    .param .u64 p_continue_flag,
    .param .u64 p_state,
    .param .u64 p_step_idx
)
.maxntid 1, 1, 1
{{
    .reg .pred %p_stop, %p_flag, %p_has_idx;
    .reg .s32 %r_left, %r_done, %r_flag;
    .reg .u32 %u_val;
    .reg .u64 %rd_h, %rd_flag, %rd_st, %rd_idx;

    ld.param.u64 %rd_h, [p_handle];
    ld.param.u64 %rd_flag, [p_continue_flag];
    ld.param.u64 %rd_st, [p_state];
    ld.param.u64 %rd_idx, [p_step_idx];

    ld.global.s32 %r_done, [%rd_st+4];
    add.s32 %r_done, %r_done, 1;
    st.global.s32 [%rd_st+4], %r_done;

    setp.ne.u64 %p_has_idx, %rd_idx, 0;
    @%p_has_idx st.global.s32 [%rd_idx], %r_done;

    ld.global.s32 %r_left, [%rd_st+0];
    sub.s32 %r_left, %r_left, 1;
    st.global.s32 [%rd_st+0], %r_left;
    setp.le.s32 %p_stop, %r_left, 0;
    @%p_stop bra STOP_STEP;

    ld.global.s32 %r_flag, [%rd_flag];
    setp.eq.s32 %p_flag, %r_flag, 0;
    @%p_flag bra STOP_STEP;

    mov.u32 %u_val, 1;
    bra SET_STEP;
STOP_STEP:
    mov.u32 %u_val, 0;
SET_STEP:
    {{
        .param .b64 param0;
        .param .b32 param1;
        st.param.b64 [param0+0], %rd_h;
        st.param.b32 [param1+0], %u_val;
        call.uni cudaGraphSetConditional, (param0, param1);
    }}
    ret;
}}

.visible .entry looped_set_cond_from_flag(
    .param .u64 p_handle,
    .param .u64 p_continue_flag,
    .param .u64 p_state
)
.maxntid 1, 1, 1
{{
    .reg .pred %p_stop, %p_flag;
    .reg .s32 %r_left, %r_flag;
    .reg .u32 %u_val;
    .reg .u64 %rd_h, %rd_flag, %rd_st;

    ld.param.u64 %rd_h, [p_handle];
    ld.param.u64 %rd_flag, [p_continue_flag];
    ld.param.u64 %rd_st, [p_state];

    ld.global.s32 %r_left, [%rd_st+0];
    setp.le.s32 %p_stop, %r_left, 0;
    @%p_stop bra STOP_IF;

    ld.global.s32 %r_flag, [%rd_flag];
    setp.eq.s32 %p_flag, %r_flag, 0;
    @%p_flag bra STOP_IF;

    mov.u32 %u_val, 1;
    bra SET_IF;
STOP_IF:
    mov.u32 %u_val, 0;
SET_IF:
    {{
        .param .b64 param0;
        .param .b32 param1;
        st.param.b64 [param0+0], %rd_h;
        st.param.b32 [param1+0], %u_val;
        call.uni cudaGraphSetConditional, (param0, param1);
    }}
    ret;
}}
"""


# ---------------------------------------------------------------------------
# 6. Core Looped Transformer Block Pure-PTX 8.8 Helpers (0 B Spills)
# ---------------------------------------------------------------------------


def rms_norm_bf16_ptx(target: str) -> str:
    """Emit pure-PTX 8.8 zero-spill deterministic 8-warp BF16 RMSNorm (``[M, D] -> [M, D]``)."""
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

.visible .entry looped_rms_norm_bf16(
    .param .u64 p_x,
    .param .u64 p_w,
    .param .u64 p_out,
    .param .u32 p_d,
    .param .f32 p_eps
)
.maxntid 256, 1, 1
{{
    .shared .align 4 .f32 smem_red[8];
    .reg .pred %p_loop, %p_l0;
    .reg .b16 %h_x, %h_w, %h_o;
    .reg .u32 %r_row, %r_tid, %r_lane, %r_warp, %r_d, %r_c;
    .reg .u64 %rd_x_row, %rd_w, %rd_o_row, %rd_tmp, %rd_sm, %rd_p;
    .reg .f32 %f_ss, %f_x, %f_w, %f_sh, %f_d, %f_eps, %f_inv;

    mov.u32 %r_row, %ctaid.x;
    mov.u32 %r_tid, %tid.x;
    and.b32 %r_lane, %r_tid, 31;
    shr.u32 %r_warp, %r_tid, 5;
    ld.param.u32 %r_d, [p_d];
    ld.param.f32 %f_eps, [p_eps];

    mul.wide.u32 %rd_tmp, %r_row, %r_d;
    shl.b64 %rd_tmp, %rd_tmp, 1;
    ld.param.u64 %rd_x_row, [p_x];
    add.u64 %rd_x_row, %rd_x_row, %rd_tmp;
    ld.param.u64 %rd_o_row, [p_out];
    add.u64 %rd_o_row, %rd_o_row, %rd_tmp;
    ld.param.u64 %rd_w, [p_w];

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
    add.f32 %f_ss, %f_ss, %f_eps;
    sqrt.rn.f32 %f_ss, %f_ss;
    div.rn.f32 %f_inv, 0f3F800000, %f_ss;

    mov.u32 %r_c, %r_tid;
L_NORM:
    setp.lt.u32 %p_loop, %r_c, %r_d;
    @!%p_loop bra L_DONE;
    mul.wide.u32 %rd_tmp, %r_c, 2;
    add.u64 %rd_p, %rd_x_row, %rd_tmp;
    ld.global.u16 %h_x, [%rd_p];
    cvt.f32.bf16 %f_x, %h_x;
    add.u64 %rd_p, %rd_w, %rd_tmp;
    ld.global.u16 %h_w, [%rd_p];
    cvt.f32.bf16 %f_w, %h_w;
    mul.rn.f32 %f_x, %f_x, %f_inv;
    mul.rn.f32 %f_x, %f_x, %f_w;
    cvt.rn.bf16.f32 %h_o, %f_x;
    add.u64 %rd_p, %rd_o_row, %rd_tmp;
    st.global.u16 [%rd_p], %h_o;
    add.u32 %r_c, %r_c, 256;
    bra L_NORM;
L_DONE:
    ret;
}}
"""


def swiglu_bf16_ptx(target: str) -> str:
    """Emit pure-PTX 8.8 zero-spill BF16 SwiGLU kernel ``out = silu(gate) * up``."""
    return f"""
.version 8.8
.target {target}
.address_size 64

.visible .entry looped_swiglu_bf16(
    .param .u64 p_gate,
    .param .u64 p_up,
    .param .u64 p_out,
    .param .u32 p_n
)
.maxntid 256, 1, 1
{{
    .reg .pred %p_in;
    .reg .b16 %h_g, %h_u, %h_o;
    .reg .u32 %r_idx, %r_n, %r_cta, %r_tid;
    .reg .u64 %rd_off, %rd_g, %rd_u, %rd_o;
    .reg .f32 %f_g, %f_u, %f_ng, %f_e, %f_den, %f_silu, %f_res;

    mov.u32 %r_cta, %ctaid.x;
    mov.u32 %r_tid, %tid.x;
    mad.lo.u32 %r_idx, %r_cta, 256, %r_tid;
    ld.param.u32 %r_n, [p_n];
    setp.lt.u32 %p_in, %r_idx, %r_n;
    @!%p_in bra DONE;

    mul.wide.u32 %rd_off, %r_idx, 2;
    ld.param.u64 %rd_g, [p_gate];
    add.u64 %rd_g, %rd_g, %rd_off;
    ld.global.u16 %h_g, [%rd_g];
    cvt.f32.bf16 %f_g, %h_g;

    ld.param.u64 %rd_u, [p_up];
    add.u64 %rd_u, %rd_u, %rd_off;
    ld.global.u16 %h_u, [%rd_u];
    cvt.f32.bf16 %f_u, %h_u;

    neg.f32 %f_ng, %f_g;
    max.f32 %f_ng, %f_ng, {_CLAMP_EXP_LO_HEX};
    min.f32 %f_ng, %f_ng, {_CLAMP_EXP_HI_HEX};
    mul.rn.f32 %f_ng, %f_ng, {_LOG2E_HEX};
    ex2.approx.f32 %f_e, %f_ng;
    add.f32 %f_den, %f_e, 0f3F800000;
    div.rn.f32 %f_silu, %f_g, %f_den;
    mul.rn.f32 %f_res, %f_silu, %f_u;

    cvt.rn.bf16.f32 %h_o, %f_res;
    ld.param.u64 %rd_o, [p_out];
    add.u64 %rd_o, %rd_o, %rd_off;
    st.global.u16 [%rd_o], %h_o;
DONE:
    ret;
}}
"""


def residual_add_bf16_ptx(target: str) -> str:
    """Emit pure-PTX 8.8 zero-spill BF16 residual add kernel ``out = a + scale * b``."""
    return f"""
.version 8.8
.target {target}
.address_size 64

.visible .entry looped_residual_add_bf16(
    .param .u64 p_a,
    .param .u64 p_b,
    .param .u64 p_out,
    .param .u32 p_n,
    .param .f32 p_scale
)
.maxntid 256, 1, 1
{{
    .reg .pred %p_in;
    .reg .b16 %h_a, %h_b, %h_o;
    .reg .u32 %r_idx, %r_n, %r_cta, %r_tid;
    .reg .u64 %rd_off, %rd_p;
    .reg .f32 %f_a, %f_b, %f_sc, %f_o;

    mov.u32 %r_cta, %ctaid.x;
    mov.u32 %r_tid, %tid.x;
    mad.lo.u32 %r_idx, %r_cta, 256, %r_tid;
    ld.param.u32 %r_n, [p_n];
    setp.lt.u32 %p_in, %r_idx, %r_n;
    @!%p_in bra DONE;

    ld.param.f32 %f_sc, [p_scale];
    mul.wide.u32 %rd_off, %r_idx, 2;
    ld.param.u64 %rd_p, [p_a];
    add.u64 %rd_p, %rd_p, %rd_off;
    ld.global.u16 %h_a, [%rd_p];
    cvt.f32.bf16 %f_a, %h_a;

    ld.param.u64 %rd_p, [p_b];
    add.u64 %rd_p, %rd_p, %rd_off;
    ld.global.u16 %h_b, [%rd_p];
    cvt.f32.bf16 %f_b, %h_b;

    fma.rn.f32 %f_o, %f_b, %f_sc, %f_a;
    cvt.rn.bf16.f32 %h_o, %f_o;
    ld.param.u64 %rd_p, [p_out];
    add.u64 %rd_p, %rd_p, %rd_off;
    st.global.u16 [%rd_p], %h_o;
DONE:
    ret;
}}
"""


def compute_paged_slots_ptx(target: str) -> str:
    """Emit pure-PTX 8.8 zero-spill GPU slot-mapping calculator for paged KV / MLA overwrite.

    Computes for each batch element ``b in 0..B-1``:
      ``pos = kv_lens[b] - 1``
      ``positions[b] = pos``
      ``slot_mapping[b] = page_table[b, pos // block_size] * block_size + (pos % block_size)``
    with zero host sync (negative when ``pos < 0`` so write kernels skip cleanly).
    """
    return f"""
.version 8.8
.target {target}
.address_size 64

.visible .entry looped_compute_paged_slots(
    .param .u64 p_page_table,
    .param .u64 p_kv_lens,
    .param .u64 p_positions,
    .param .u64 p_slots,
    .param .u32 p_batch,
    .param .u32 p_max_blocks,
    .param .u32 p_block_shift
)
.maxntid 256, 1, 1
{{
    .reg .pred %p_in, %p_neg, %p_oob;
    .reg .s32 %s_len, %s_pos, %s_blk_idx, %s_off, %s_pblk, %s_slot, %s_mask, %s_one;
    .reg .u32 %r_b, %r_cta, %r_tid, %r_batch, %r_max_blk, %r_bshift, %r_idx, %r_bs;
    .reg .u64 %rd_pt, %rd_lens, %rd_pos, %rd_sl, %rd_off, %rd_p;

    mov.u32 %r_cta, %ctaid.x;
    mov.u32 %r_tid, %tid.x;
    mad.lo.u32 %r_b, %r_cta, 256, %r_tid;
    ld.param.u32 %r_batch, [p_batch];
    setp.lt.u32 %p_in, %r_b, %r_batch;
    @!%p_in bra DONE;

    ld.param.u64 %rd_pt, [p_page_table];
    ld.param.u64 %rd_lens, [p_kv_lens];
    ld.param.u64 %rd_pos, [p_positions];
    ld.param.u64 %rd_sl, [p_slots];
    ld.param.u32 %r_max_blk, [p_max_blocks];
    ld.param.u32 %r_bshift, [p_block_shift];

    mul.wide.u32 %rd_off, %r_b, 4;
    add.u64 %rd_p, %rd_lens, %rd_off;
    ld.global.s32 %s_len, [%rd_p];
    sub.s32 %s_pos, %s_len, 1;

    add.u64 %rd_p, %rd_pos, %rd_off;
    st.global.s32 [%rd_p], %s_pos;

    setp.lt.s32 %p_neg, %s_pos, 0;
    @%p_neg bra WRITE_NEG;

    shr.s32 %s_blk_idx, %s_pos, %r_bshift;
    setp.ge.u32 %p_oob, %s_blk_idx, %r_max_blk;
    @%p_oob bra WRITE_NEG;

    mov.s32 %s_one, 1;
    shl.b32 %r_bs, %s_one, %r_bshift;
    sub.s32 %s_mask, %r_bs, 1;
    and.b32 %s_off, %s_pos, %s_mask;

    mad.lo.u32 %r_idx, %r_b, %r_max_blk, %s_blk_idx;
    mul.wide.u32 %rd_p, %r_idx, 4;
    add.u64 %rd_p, %rd_pt, %rd_p;
    ld.global.s32 %s_pblk, [%rd_p];
    setp.lt.s32 %p_neg, %s_pblk, 0;
    @%p_neg bra WRITE_NEG;

    shl.b32 %s_slot, %s_pblk, %r_bshift;
    add.s32 %s_slot, %s_slot, %s_off;
    add.u64 %rd_p, %rd_sl, %rd_off;
    st.global.s32 [%rd_p], %s_slot;
    bra DONE;

WRITE_NEG:
    mov.s32 %s_slot, -1;
    add.u64 %rd_p, %rd_sl, %rd_off;
    st.global.s32 [%rd_p], %s_slot;
DONE:
    ret;
}}
"""


def compute_paged_slots_ref(
    page_table: np.ndarray,
    kv_lens: np.ndarray,
    block_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact NumPy reference for ``compute_paged_slots``."""
    pt = np.asarray(page_table, dtype=np.int32)
    lens = np.asarray(kv_lens, dtype=np.int32).reshape(-1)
    B, max_blocks = pt.shape
    positions = lens - 1
    slots = np.full((B,), -1, dtype=np.int32)
    for b in range(B):
        pos = int(positions[b])
        if pos < 0:
            continue
        blk_idx = pos // block_size
        if blk_idx >= max_blocks:
            continue
        pblk = int(pt[b, blk_idx])
        if pblk < 0:
            continue
        slots[b] = pblk * block_size + (pos % block_size)
    return positions, slots


def compute_paged_slots(
    page_table: Any,
    kv_lens: Any,
    *,
    block_size: int,
    positions_out: Any = None,
    slots_out: Any = None,
    target: str | None = None,
    stream: Any = None,
) -> tuple[Any, Any]:
    """Compute GPU-resident ``(positions, slot_mapping)`` from ``page_table`` and ``kv_lens``."""
    if block_size not in _BLOCK_SHIFT:
        raise ValueError(f"compute_paged_slots: block_size must be in {tuple(_BLOCK_SHIFT)}, got {block_size}")
    _check_cuda("page_table", page_table, ("int32",), "compute_paged_slots")
    _check_cuda("kv_lens", kv_lens, ("int32",), "compute_paged_slots")
    B, max_blocks = int(page_table.shape[0]), int(page_table.shape[1])
    if positions_out is None:
        positions_out = alloc_like(kv_lens, (B,), dtype="int32")
    if slots_out is None:
        slots_out = alloc_like(kv_lens, (B,), dtype="int32")
    eff_target = str(resolve_target(target))
    eff_stream = resolve_stream(ref=kv_lens, stream=stream)
    nk = _cached_helper(
        eff_target, "compute_paged_slots", "looped_compute_paged_slots", lambda: compute_paged_slots_ptx(eff_target)
    )
    grid_x = (B + 255) // 256
    nk.launch(
        grid=(grid_x, 1, 1),
        block=(256, 1, 1),
        args=[
            page_table,
            kv_lens,
            positions_out,
            slots_out,
            ("u32", B),
            ("u32", max_blocks),
            ("u32", _BLOCK_SHIFT[block_size]),
        ],
        stream=eff_stream,
    )
    return positions_out, slots_out


def mla_append_kv_ptx(target: str, *, d_latent: int, d_rope: int, block_size: int) -> str:
    """Emit pure-PTX 8.8 zero-spill paged MLA append/overwrite kernel (1 warp per batch row)."""
    if d_latent not in _VALID_D_LATENT:
        raise ValueError(f"mla_append_kv_ptx: d_latent must be in {_VALID_D_LATENT}, got {d_latent}")
    if d_rope not in _VALID_D_ROPE:
        raise ValueError(f"mla_append_kv_ptx: d_rope must be in {_VALID_D_ROPE}, got {d_rope}")
    if block_size not in _BLOCK_SHIFT:
        raise ValueError(f"mla_append_kv_ptx: block_size must be in {tuple(_BLOCK_SHIFT)}, got {block_size}")

    bshift = _BLOCK_SHIFT[block_size]
    bmask = block_size - 1
    entry = f"looped_mla_append_kv_dl{d_latent}_dr{d_rope}_bs{block_size}"

    if d_latent == 128:
        ckv_shift = 3
        ckv_regs = ".reg .b32 %rc0, %rc1;"
        ckv_copy = "    ld.global.v2.b32 {%rc0, %rc1}, [%rd_cs];\n    st.global.v2.b32 [%rd_cd], {%rc0, %rc1};"
    elif d_latent == 256:
        ckv_shift = 4
        ckv_regs = ".reg .b32 %rc0, %rc1, %rc2, %rc3;"
        ckv_copy = (
            "    ld.global.v4.b32 {%rc0, %rc1, %rc2, %rc3}, [%rd_cs];\n"
            "    st.global.v4.b32 [%rd_cd], {%rc0, %rc1, %rc2, %rc3};"
        )
    else:
        ckv_shift = 4
        ckv_regs = ".reg .b32 %rc0, %rc1, %rc2, %rc3;"
        ckv_copy = (
            "    ld.global.v4.b32 {%rc0, %rc1, %rc2, %rc3}, [%rd_cs];\n"
            "    st.global.v4.b32 [%rd_cd], {%rc0, %rc1, %rc2, %rc3};\n"
            "    ld.global.v4.b32 {%rc0, %rc1, %rc2, %rc3}, [%rd_cs+512];\n"
            "    st.global.v4.b32 [%rd_cd+512], {%rc0, %rc1, %rc2, %rc3};"
        )

    if d_rope == 32:
        kpe_shift = 1
        kpe_regs = ".reg .u16 %hk0;"
        kpe_copy = "    ld.global.u16 %hk0, [%rd_ks];\n    st.global.u16 [%rd_kd], %hk0;"
    else:
        kpe_shift = 2
        kpe_regs = ".reg .b32 %rk0;"
        kpe_copy = "    ld.global.b32 %rk0, [%rd_ks];\n    st.global.b32 [%rd_kd], %rk0;"

    return f"""
.version 8.8
.target {target}
.address_size 64

.visible .entry {entry}(
    .param .u64 p_ckv,
    .param .u64 p_kpe,
    .param .u64 p_ckv_cache,
    .param .u64 p_kpe_cache,
    .param .u64 p_page_table,
    .param .u64 p_kv_lens,
    .param .u32 p_kpe_stride,
    .param .u32 p_max_blocks,
    .param .u32 p_max_slots
)
.maxntid 32, 1, 1
{{
    .reg .pred %p_skip;
    .reg .s32 %s_len, %s_pos, %s_pblk;
    .reg .u32 %r_b, %r_lane, %r_lblk, %r_off, %r_lin, %r_lb, %r_max_blk, %r_max_sl, %r_kstr, %r_pt_i;
    .reg .u64 %rd_tmp, %rd_lb, %rd_pt, %rd_lens, %rd_cs, %rd_cd, %rd_ks, %rd_kd;
    {ckv_regs}
    {kpe_regs}

    mov.u32 %r_b, %ctaid.x;
    mov.u32 %r_lane, %tid.x;
    ld.param.u32 %r_max_blk, [p_max_blocks];
    ld.param.u32 %r_max_sl, [p_max_slots];
    ld.param.u32 %r_kstr, [p_kpe_stride];

    ld.param.u64 %rd_lens, [p_kv_lens];
    mul.wide.u32 %rd_tmp, %r_b, 4;
    add.u64 %rd_lens, %rd_lens, %rd_tmp;
    ld.global.s32 %s_len, [%rd_lens];
    sub.s32 %s_pos, %s_len, 1;
    setp.lt.s32 %p_skip, %s_pos, 0;
    @%p_skip bra DONE;

    shr.s32 %r_lblk, %s_pos, {bshift};
    setp.ge.u32 %p_skip, %r_lblk, %r_max_blk;
    @%p_skip bra DONE;
    and.b32 %r_off, %s_pos, {bmask};

    ld.param.u64 %rd_pt, [p_page_table];
    mad.lo.u32 %r_pt_i, %r_b, %r_max_blk, %r_lblk;
    mul.wide.u32 %rd_tmp, %r_pt_i, 4;
    add.u64 %rd_pt, %rd_pt, %rd_tmp;
    ld.global.s32 %s_pblk, [%rd_pt];
    setp.lt.s32 %p_skip, %s_pblk, 0;
    @%p_skip bra DONE;

    shl.b32 %r_lin, %s_pblk, {bshift};
    add.u32 %r_lin, %r_lin, %r_off;
    setp.ge.u32 %p_skip, %r_lin, %r_max_sl;
    @%p_skip bra DONE;

    shl.b32 %r_lb, %r_lane, {ckv_shift};
    cvt.u64.u32 %rd_lb, %r_lb;
    ld.param.u64 %rd_cs, [p_ckv];
    mul.wide.u32 %rd_tmp, %r_b, {d_latent * 2};
    add.u64 %rd_cs, %rd_cs, %rd_tmp;
    add.u64 %rd_cs, %rd_cs, %rd_lb;

    ld.param.u64 %rd_cd, [p_ckv_cache];
    mul.wide.u32 %rd_tmp, %r_lin, {d_latent * 2};
    add.u64 %rd_cd, %rd_cd, %rd_tmp;
    add.u64 %rd_cd, %rd_cd, %rd_lb;
{ckv_copy}

    shl.b32 %r_lb, %r_lane, {kpe_shift};
    cvt.u64.u32 %rd_lb, %r_lb;
    ld.param.u64 %rd_ks, [p_kpe];
    mul.wide.u32 %rd_tmp, %r_b, %r_kstr;
    shl.b64 %rd_tmp, %rd_tmp, 1;
    add.u64 %rd_ks, %rd_ks, %rd_tmp;
    add.u64 %rd_ks, %rd_ks, %rd_lb;

    ld.param.u64 %rd_kd, [p_kpe_cache];
    mul.wide.u32 %rd_tmp, %r_lin, {d_rope * 2};
    add.u64 %rd_kd, %rd_kd, %rd_tmp;
    add.u64 %rd_kd, %rd_kd, %rd_lb;
{kpe_copy}

DONE:
    ret;
}}
"""


def mor_update_flags_ptx(target: str) -> str:
    """Emit pure-PTX 8.8 zero-spill Mixture-of-Recursions per-token routing flag kernel.

    Evaluates per-token router score ``s_b = dot(h[b, :], w_router[:]) + b_router`` for
    currently active tokens (where ``prev_flags[b] != 0``), writing ``next_flags[b] = 1``
    iff ``prev_flags[b] != 0 && sigmoid(s_b) >= threshold`` (monotone exit: once exited,
    always exited). Deterministic 1 CTA per token row, 0 B spills, zero host sync.
    """
    cta_red = "\n".join(
        emit_cta_reduce_sum_256(
            "%f_dot",
            "smem_mor",
            lane_reg="%r_lane",
            warp_reg="%r_warp",
            tmp_f32="%f_sh",
            tmp_u64="%rd_tmp",
            ptr_u64="%rd_sm",
            pred_reg="%p_l0",
            label="AFTER_MOR_RED",
        )
    )
    return f"""
.version 8.8
.target {target}
.address_size 64

.visible .entry looped_mor_update_flags_bf16(
    .param .u64 p_h,
    .param .u64 p_w_router,
    .param .u64 p_prev_flags,
    .param .u64 p_next_flags,
    .param .u32 p_d,
    .param .f32 p_b_router,
    .param .f32 p_threshold
)
.maxntid 256, 1, 1
{{
    .shared .align 4 .f32 smem_mor[8];
    .reg .pred %p_alive, %p_loop, %p_l0, %p_t0, %p_keep;
    .reg .b16 %h_x;
    .reg .u32 %r_row, %r_tid, %r_lane, %r_warp, %r_d, %r_c, %r_prev, %r_out;
    .reg .u64 %rd_h, %rd_w, %rd_pf, %rd_nf, %rd_row, %rd_off, %rd_tmp, %rd_sm, %rd_p;
    .reg .f32 %f_dot, %f_x, %f_w, %f_sh, %f_br, %f_thr, %f_z, %f_e, %f_prob;

    mov.u32 %r_row, %ctaid.x;
    mov.u32 %r_tid, %tid.x;
    ld.param.u64 %rd_pf, [p_prev_flags];
    ld.param.u64 %rd_nf, [p_next_flags];
    cvt.u64.u32 %rd_off, %r_row;
    add.u64 %rd_p, %rd_pf, %rd_off;
    ld.global.u8 %r_prev, [%rd_p];
    setp.ne.u32 %p_alive, %r_prev, 0;
    @%p_alive bra ALIVE;

    setp.eq.u32 %p_t0, %r_tid, 0;
    mov.u32 %r_out, 0;
    add.u64 %rd_p, %rd_nf, %rd_off;
    @%p_t0 st.global.u8 [%rd_p], %r_out;
    ret;

ALIVE:
    and.b32 %r_lane, %r_tid, 31;
    shr.u32 %r_warp, %r_tid, 5;
    ld.param.u32 %r_d, [p_d];
    ld.param.f32 %f_br, [p_b_router];
    ld.param.f32 %f_thr, [p_threshold];
    ld.param.u64 %rd_h, [p_h];
    ld.param.u64 %rd_w, [p_w_router];

    mul.wide.u32 %rd_tmp, %r_row, %r_d;
    shl.b64 %rd_tmp, %rd_tmp, 1;
    add.u64 %rd_row, %rd_h, %rd_tmp;

    mov.f32 %f_dot, 0f00000000;
    mov.u32 %r_c, %r_tid;
L_DOT:
    setp.lt.u32 %p_loop, %r_c, %r_d;
    @!%p_loop bra L_DOT_DONE;
    mul.wide.u32 %rd_tmp, %r_c, 2;
    add.u64 %rd_p, %rd_row, %rd_tmp;
    ld.global.u16 %h_x, [%rd_p];
    cvt.f32.bf16 %f_x, %h_x;
    mul.wide.u32 %rd_tmp, %r_c, 4;
    add.u64 %rd_p, %rd_w, %rd_tmp;
    ld.global.f32 %f_w, [%rd_p];
    fma.rn.f32 %f_dot, %f_x, %f_w, %f_dot;
    add.u32 %r_c, %r_c, 256;
    bra L_DOT;
L_DOT_DONE:

{cta_red}

    setp.eq.u32 %p_t0, %r_tid, 0;
    @!%p_t0 bra DONE;

    add.f32 %f_z, %f_dot, %f_br;
    neg.f32 %f_z, %f_z;
    max.f32 %f_z, %f_z, {_CLAMP_EXP_LO_HEX};
    min.f32 %f_z, %f_z, {_CLAMP_EXP_HI_HEX};
    mul.rn.f32 %f_z, %f_z, {_LOG2E_HEX};
    ex2.approx.f32 %f_e, %f_z;
    add.f32 %f_e, %f_e, 0f3F800000;
    div.rn.f32 %f_prob, 0f3F800000, %f_e;

    setp.ge.f32 %p_keep, %f_prob, %f_thr;
    selp.u32 %r_out, 1, 0, %p_keep;
    add.u64 %rd_p, %rd_nf, %rd_off;
    st.global.u8 [%rd_p], %r_out;
DONE:
    ret;
}}
"""


def mor_update_flags_ref_f64(
    h: np.ndarray,
    w_router: np.ndarray,
    prev_flags: np.ndarray,
    *,
    b_router: float = 0.0,
    threshold: float = 0.5,
) -> np.ndarray:
    """Exact float64 reference for ``mor_update_flags``."""
    h64 = np.asarray(h, dtype=np.float64)
    w64 = np.asarray(w_router, dtype=np.float64)
    pf = np.asarray(prev_flags, dtype=np.int32).reshape(-1)
    logits = h64 @ w64 + float(b_router)
    probs = 1.0 / (1.0 + np.exp(np.clip(-logits, -88.0, 88.0)))
    return ((pf != 0) & (probs >= float(threshold))).astype(np.int32)


def mor_update_flags(
    h: Any,
    w_router: Any,
    prev_flags: Any,
    next_flags: Any,
    *,
    b_router: float = 0.0,
    threshold: float = 0.5,
    target: str | None = None,
    stream: Any = None,
) -> Any:
    """Update monotone per-token MoR survival flags (``uint8``) on GPU with zero host sync."""
    _check_cuda("h", h, ("bfloat16",), "mor_update_flags")
    _check_cuda("w_router", w_router, ("float32",), "mor_update_flags")
    _check_cuda("prev_flags", prev_flags, ("uint8",), "mor_update_flags")
    _check_cuda("next_flags", next_flags, ("uint8",), "mor_update_flags")
    B, D = int(h.shape[0]), int(h.shape[1])
    eff_target = str(resolve_target(target))
    eff_stream = resolve_stream(ref=h, stream=stream)
    nk = _cached_helper(
        eff_target, "mor_update_flags", "looped_mor_update_flags_bf16", lambda: mor_update_flags_ptx(eff_target)
    )
    nk.launch(
        grid=(B, 1, 1),
        block=(256, 1, 1),
        args=[h, w_router, prev_flags, next_flags, ("u32", D), ("f32", float(b_router)), ("f32", float(threshold))],
        stream=eff_stream,
    )
    return next_flags


def rms_norm_bf16(
    x: Any,
    weight: Any,
    *,
    eps: float = 1e-6,
    out: Any = None,
    target: str | None = None,
    stream: Any = None,
) -> Any:
    """Deterministic 8-warp pure-PTX BF16 RMSNorm (``[M, D] -> [M, D]``)."""
    _check_cuda("x", x, ("bfloat16",), "rms_norm_bf16")
    _check_cuda("weight", weight, ("bfloat16",), "rms_norm_bf16")
    M, D = int(x.shape[0]), int(x.shape[1])
    if out is None:
        out = alloc_like(x, (M, D))
    else:
        _check_cuda("out", out, ("bfloat16",), "rms_norm_bf16")
    eff_target = str(resolve_target(target))
    eff_stream = resolve_stream(ref=x, stream=stream)
    nk = _cached_helper(eff_target, "rms_norm", "looped_rms_norm_bf16", lambda: rms_norm_bf16_ptx(eff_target))
    nk.launch(grid=(M, 1, 1), block=(256, 1, 1), args=[x, weight, out, ("u32", D), ("f32", float(eps))], stream=eff_stream)
    return out


def swiglu_bf16(
    gate: Any,
    up: Any,
    *,
    out: Any = None,
    target: str | None = None,
    stream: Any = None,
) -> Any:
    """Pure-PTX BF16 SwiGLU ``out = silu(gate) * up``."""
    _check_cuda("gate", gate, ("bfloat16",), "swiglu_bf16")
    _check_cuda("up", up, ("bfloat16",), "swiglu_bf16")
    if out is None:
        out = alloc_like(gate, tuple(int(d) for d in gate.shape))
    else:
        _check_cuda("out", out, ("bfloat16",), "swiglu_bf16")
    n = int(gate.numel())
    eff_target = str(resolve_target(target))
    eff_stream = resolve_stream(ref=gate, stream=stream)
    nk = _cached_helper(eff_target, "swiglu", "looped_swiglu_bf16", lambda: swiglu_bf16_ptx(eff_target))
    nk.launch(grid=((n + 255) // 256, 1, 1), block=(256, 1, 1), args=[gate, up, out, ("u32", n)], stream=eff_stream)
    return out


def residual_add_bf16(
    a: Any,
    b: Any,
    *,
    scale: float = 1.0,
    out: Any = None,
    target: str | None = None,
    stream: Any = None,
) -> Any:
    """Pure-PTX BF16 residual addition ``out = a + scale * b``."""
    _check_cuda("a", a, ("bfloat16",), "residual_add_bf16")
    _check_cuda("b", b, ("bfloat16",), "residual_add_bf16")
    if out is None:
        out = alloc_like(a, tuple(int(d) for d in a.shape))
    else:
        _check_cuda("out", out, ("bfloat16",), "residual_add_bf16")
    n = int(a.numel())
    eff_target = str(resolve_target(target))
    eff_stream = resolve_stream(ref=a, stream=stream)
    nk = _cached_helper(eff_target, "residual_add", "looped_residual_add_bf16", lambda: residual_add_bf16_ptx(eff_target))
    nk.launch(
        grid=((n + 255) // 256, 1, 1),
        block=(256, 1, 1),
        args=[a, b, out, ("u32", n), ("f32", float(scale))],
        stream=eff_stream,
    )
    return out


def mla_append_kv(
    ckv: Any,
    kpe: Any,
    cache: Any,
    page_table: Any,
    kv_lens: Any,
    *,
    target: str | None = None,
    stream: Any = None,
) -> None:
    """Write/overwrite current token ``(ckv, kpe)`` into paged ``MLACache`` at ``kv_lens[b] - 1``."""
    _check_cuda("ckv", ckv, ("bfloat16",), "mla_append_kv")
    _check_cuda("kpe", kpe, ("bfloat16",), "mla_append_kv")
    _check_cuda("page_table", page_table, ("int32",), "mla_append_kv")
    _check_cuda("kv_lens", kv_lens, ("int32",), "mla_append_kv")
    B = int(ckv.shape[0])
    dl, dr, bs = int(cache.d_latent), int(cache.d_rope), int(cache.block_size)
    max_blocks = int(page_table.shape[1])
    max_slots = int(cache.num_blocks) * bs
    kpe_stride = int(kpe.shape[1])
    eff_target = str(resolve_target(target))
    eff_stream = resolve_stream(ref=ckv, stream=stream)
    entry = f"looped_mla_append_kv_dl{dl}_dr{dr}_bs{bs}"
    nk = _cached_helper(
        eff_target,
        f"mla_append_dl{dl}_dr{dr}_bs{bs}",
        entry,
        lambda: mla_append_kv_ptx(eff_target, d_latent=dl, d_rope=dr, block_size=bs),
    )
    nk.launch(
        grid=(B, 1, 1),
        block=(32, 1, 1),
        args=[
            ckv,
            kpe,
            cache.ckv_cache,
            cache.kpe_cache,
            page_table,
            kv_lens,
            ("u32", kpe_stride),
            ("u32", max_blocks),
            ("u32", max_slots),
        ],
        stream=eff_stream,
    )


# ---------------------------------------------------------------------------
# CPU Static Preflight Compiler & Auditor (0 B Spills + sleek_ptx.lint_text)
# ---------------------------------------------------------------------------


def compile_all_ptx_helpers(
    target: str,
    *,
    mla_shapes: tuple[tuple[int, int, int], ...] = ((128, 32, 16), (512, 64, 16)),
) -> list[dict[str, Any]]:
    """Compile and ``fence_lint``-audit every custom PTX 8.8 helper on CPU (``allow_spill=False``)."""
    import sleek_ptx

    specs: list[tuple[str, str]] = [
        ("convergence_halt", convergence_halt_ptx(target)),
        ("ouro_exit_gate", ouro_exit_gate_ptx(target)),
        ("huginn_input_inject", huginn_input_inject_ptx(target)),
        ("gather_rows_bounded", gather_rows_bounded_ptx(target)),
        ("scatter_rows_bounded", scatter_rows_bounded_ptx(target)),
        ("while_flag_step", while_flag_step_ptx(target)),
        ("rms_norm_bf16", rms_norm_bf16_ptx(target)),
        ("swiglu_bf16", swiglu_bf16_ptx(target)),
        ("residual_add_bf16", residual_add_bf16_ptx(target)),
        ("compute_paged_slots", compute_paged_slots_ptx(target)),
        ("mor_update_flags", mor_update_flags_ptx(target)),
    ]
    for dl, dr, bs in mla_shapes:
        specs.append((f"mla_append_kv_dl{dl}_dr{dr}_bs{bs}", mla_append_kv_ptx(target, d_latent=dl, d_rope=dr, block_size=bs)))

    records: list[dict[str, Any]] = []
    for name, ptx in specs:
        rep = sleek_ptx.lint_text(ptx)
        verdict = sleek_ptx.verdict(rep)
        diags = sleek_ptx.diagnostics(rep)
        cubin, stats = compile_ptx_to_cubin(ptx, target=target, allow_spill=False, lint=True)
        records.append(
            {
                "name": name,
                "target": target,
                "regs": int(stats.get("regs", 0)),
                "stack_bytes": int(stats.get("stack_bytes", 0)),
                "spill_stores": int(stats.get("spill_stores", 0)),
                "spill_loads": int(stats.get("spill_loads", 0)),
                "smem_bytes": int(stats.get("smem_bytes", 0)),
                "cubin_bytes": len(cubin),
                "fence_lint_verdict": verdict,
                "fence_lint_diagnostics": len(diags),
            }
        )
    return records
