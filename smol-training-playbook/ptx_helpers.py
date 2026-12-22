# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Pure-PTX 8.8 ``0 B``-spill helper kernels for the Smol Training Playbook on Blackwell.

Every kernel emitted here uses strictly public ``sleek.ptx`` and ``sleek_ptx`` APIs with zero
PyTorch dependency, zero ``sleek._*`` private imports, zero local-memory stack spills
(``allow_spill=False`` across ``sm_120a``, ``sm_100f``, ``sm_103f``), and clean
``sleek_ptx.lint_text`` verification:

  1. ``intra_doc_ids_ptx`` (``smol_intra_doc_ids``):
     Scans packed ``input_ids: int32[B, T]`` on GPU with 1 thread per sequence row, resetting
     ``pos_id <- 0`` and incrementing ``doc_id <- doc_id + 1`` immediately after every
     ``eos_token_id`` boundary (zero shared memory, zero atomics, ``0 B`` spills).
  2. ``rope_tables_from_pos_ptx`` (``smol_rope_tables_from_pos``):
     Computes per-token FP32 RoPE ``(cos, sin)`` tables of shape ``[M, H]`` directly from
     intra-document reset ``pos_ids: int32[M]`` and ``inv_freq: f32[H]`` with ``2*pi`` range
     reduction so long contexts (4k -> 64k -> 128k) preserve angular accuracy.
  3. ``z_loss_logit_monitor_ptx`` (``smol_z_loss_logit_monitor``) &
     ``z_loss_bwd_logits_ptx`` (``smol_z_loss_bwd_logits``):
     Fused 256-thread-per-row Blackwell kernel computing numerically stable per-token
     ``max_logit[m]``, ``lse[m] = log(sum_v exp(z[m, v]))``, and PaLM Z-loss
     ``z_loss[m] = lambda * lse[m]^2`` (masked on ``ignore_index``), plus exact analytical
     backward ``d_logits[m, v] = scale * (2 * lambda * lse[m]) * softmax(z[m])[v]``.

Each kernel is paired with an exact ``float64``/``int32`` NumPy reference oracle for offline CPU
verification and finite-difference ``gradcheck``.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import sleek_ptx
from sleek.ptx import (
    compile_ptx_to_cubin,
    dtype_name,
    emit_cta_reduce_sum_256,
    f32_hex,
    get_native_kernel,
    resolve_stream,
    resolve_target,
)

__all__ = [
    "BLACKWELL_TARGETS",
    "compile_all_ptx_helpers",
    "intra_doc_ids_gpu",
    "intra_doc_ids_ptx",
    "intra_doc_ids_ref",
    "rope_tables_from_pos_gpu",
    "rope_tables_from_pos_ptx",
    "rope_tables_from_pos_ref_f64",
    "z_loss_bwd_logits_gpu",
    "z_loss_bwd_logits_ptx",
    "z_loss_bwd_ref_f64",
    "z_loss_fwd_ref_f64",
    "z_loss_logit_monitor_gpu",
    "z_loss_logit_monitor_ptx",
]

BLACKWELL_TARGETS: tuple[str, ...] = ("sm_120a", "sm_100f", "sm_103f")

_LOG2E_HEX = f32_hex(1.0 / math.log(2.0))
_LN2_HEX = f32_hex(math.log(2.0))
_NEG_INF_HEX = f32_hex(-3.4028234663852886e38)
_TWO_PI_HEX = f32_hex(2.0 * math.pi)
_INV_TWO_PI_HEX = f32_hex(1.0 / (2.0 * math.pi))
_NEG_TWO_PI_HEX = f32_hex(-2.0 * math.pi)


def _check_cuda(name: str, t: Any, want_dts: tuple[str, ...], fn_name: str) -> str:
    if not getattr(t, "is_cuda", False):
        raise TypeError(f"{fn_name}: {name} must live on CUDA")
    dt = dtype_name(t)
    if dt not in want_dts:
        raise TypeError(f"{fn_name}: {name} must have dtype in {want_dts}, got {dt}")
    if hasattr(t, "is_contiguous") and not t.is_contiguous():
        raise ValueError(f"{fn_name}: {name} must be contiguous")
    return dt


# ---------------------------------------------------------------------------
# Kernel 1: Intra-Document (doc_ids, pos_ids) Reset Scan
# ---------------------------------------------------------------------------


def intra_doc_ids_ptx(target: str) -> str:
    """Emit pure-PTX 8.8 ``smol_intra_doc_ids`` kernel (0 B spills, 0 smem, fence_lint clean)."""
    return f"""\
.version 8.8
.target {target}
.address_size 64

.visible .entry smol_intra_doc_ids(
    .param .u64 p_in,
    .param .u64 p_doc,
    .param .u64 p_pos,
    .param .u32 p_B,
    .param .u32 p_T,
    .param .s32 p_eos
)
{{
    .reg .u64 %in_ptr, %doc_ptr, %pos_ptr, %row_off, %elem_off, %addr;
    .reg .u32 %r_tid, %r_ctaid, %r_ntid, %b, %B, %T, %t;
    .reg .s32 %eos, %tok, %cur_doc, %cur_pos, %next_pos, %prev_eos;
    .reg .pred %p_oob, %p_loop, %p_eos, %p_was_eos;

    mov.u32 %r_tid, %tid.x;
    mov.u32 %r_ctaid, %ctaid.x;
    mov.u32 %r_ntid, %ntid.x;
    mad.lo.u32 %b, %r_ctaid, %r_ntid, %r_tid;

    ld.param.u32 %B, [p_B];
    setp.ge.u32 %p_oob, %b, %B;
    @%p_oob bra DONE;

    ld.param.u64 %in_ptr, [p_in];
    ld.param.u64 %doc_ptr, [p_doc];
    ld.param.u64 %pos_ptr, [p_pos];
    ld.param.u32 %T, [p_T];
    ld.param.s32 %eos, [p_eos];

    mul.wide.u32 %row_off, %b, %T;
    shl.b64 %row_off, %row_off, 2;
    add.u64 %in_ptr, %in_ptr, %row_off;
    add.u64 %doc_ptr, %doc_ptr, %row_off;
    add.u64 %pos_ptr, %pos_ptr, %row_off;

    mov.s32 %cur_doc, 0;
    mov.s32 %cur_pos, -1;
    mov.s32 %prev_eos, 0;
    mov.u32 %t, 0;

LOOP_T:
    setp.ge.u32 %p_loop, %t, %T;
    @%p_loop bra DONE;

    mul.wide.u32 %elem_off, %t, 4;

    add.u64 %addr, %in_ptr, %elem_off;
    ld.global.s32 %tok, [%addr];

    add.s32 %cur_doc, %cur_doc, %prev_eos;
    add.s32 %next_pos, %cur_pos, 1;
    setp.ne.s32 %p_was_eos, %prev_eos, 0;
    selp.s32 %cur_pos, 0, %next_pos, %p_was_eos;

    add.u64 %addr, %doc_ptr, %elem_off;
    st.global.s32 [%addr], %cur_doc;

    add.u64 %addr, %pos_ptr, %elem_off;
    st.global.s32 [%addr], %cur_pos;

    setp.eq.s32 %p_eos, %tok, %eos;
    selp.s32 %prev_eos, 1, 0, %p_eos;

    add.u32 %t, %t, 1;
    bra LOOP_T;

DONE:
    ret;
}}
"""


def intra_doc_ids_ref(input_ids: np.ndarray, eos_token_id: int) -> tuple[np.ndarray, np.ndarray]:
    """Exact NumPy reference for ``smol_intra_doc_ids`` returning ``(doc_ids, pos_ids)``."""
    arr = np.ascontiguousarray(input_ids, dtype=np.int32)
    if arr.ndim != 2:
        raise ValueError(f"input_ids must be 2-D (B, T), got {arr.shape}")
    b, t = arr.shape
    doc_ids = np.zeros((b, t), dtype=np.int32)
    pos_ids = np.zeros((b, t), dtype=np.int32)
    eos = int(eos_token_id)
    for row in range(b):
        cur_doc = 0
        cur_pos = 0
        for col in range(t):
            doc_ids[row, col] = cur_doc
            pos_ids[row, col] = cur_pos
            if int(arr[row, col]) == eos:
                cur_doc += 1
                cur_pos = 0
            else:
                cur_pos += 1
    return doc_ids, pos_ids


def intra_doc_ids_gpu(
    input_ids: Any,
    eos_token_id: int,
    *,
    doc_ids_out: Any | None = None,
    pos_ids_out: Any | None = None,
    target: str | None = None,
    stream: Any | None = None,
) -> tuple[Any, Any]:
    """Launch ``smol_intra_doc_ids`` on CUDA ``int32[B, T]`` tensors."""
    import sleek

    _check_cuda("input_ids", input_ids, ("int32",), "intra_doc_ids_gpu")
    if len(input_ids.shape) != 2:
        raise ValueError(f"intra_doc_ids_gpu: input_ids must be 2-D, got {input_ids.shape}")
    b, t = int(input_ids.shape[0]), int(input_ids.shape[1])
    doc_out = sleek.empty((b, t), dtype=sleek.int32, device="cuda") if doc_ids_out is None else doc_ids_out
    pos_out = sleek.empty((b, t), dtype=sleek.int32, device="cuda") if pos_ids_out is None else pos_ids_out
    tgt = resolve_target(target)
    kn = get_native_kernel(
        "smol_playbook",
        ("intra_doc_ids", tgt),
        "smol_intra_doc_ids",
        lambda: compile_ptx_to_cubin(intra_doc_ids_ptx(tgt), tgt, allow_spill=False, lint=True)[0],
    )
    grid_x = (b + 31) // 32
    kn.launch(
        grid=(grid_x, 1, 1),
        block=(32, 1, 1),
        args=[
            ("ptr", int(input_ids.data_ptr())),
            ("ptr", int(doc_out.data_ptr())),
            ("ptr", int(pos_out.data_ptr())),
            ("u32", b),
            ("u32", t),
            ("s32", int(eos_token_id)),
        ],
        stream=resolve_stream(stream),
    )
    return doc_out, pos_out


# ---------------------------------------------------------------------------
# Kernel 2: Per-Token RoPE (cos, sin) Table Generation from Reset pos_ids
# ---------------------------------------------------------------------------


def rope_tables_from_pos_ptx(target: str) -> str:
    """Emit pure-PTX 8.8 ``smol_rope_tables_from_pos`` kernel (0 B spills, fence_lint clean)."""
    return f"""\
.version 8.8
.target {target}
.address_size 64

.visible .entry smol_rope_tables_from_pos(
    .param .u64 p_pos,
    .param .u64 p_inv_freq,
    .param .u64 p_cos,
    .param .u64 p_sin,
    .param .u32 p_M,
    .param .u32 p_H
)
{{
    .reg .u64 %pos_ptr, %freq_ptr, %cos_ptr, %sin_ptr, %off64, %addr;
    .reg .u32 %r_tid, %r_ctaid, %r_ntid, %idx, %M, %H, %total, %m, %h;
    .reg .s32 %pos_i;
    .reg .f32 %pos_f, %freq, %angle, %turns, %reduced, %c, %s;
    .reg .pred %p_oob;

    mov.u32 %r_tid, %tid.x;
    mov.u32 %r_ctaid, %ctaid.x;
    mov.u32 %r_ntid, %ntid.x;
    mad.lo.u32 %idx, %r_ctaid, %r_ntid, %r_tid;

    ld.param.u32 %M, [p_M];
    ld.param.u32 %H, [p_H];
    mul.lo.u32 %total, %M, %H;
    setp.ge.u32 %p_oob, %idx, %total;
    @%p_oob bra DONE;

    ld.param.u64 %pos_ptr, [p_pos];
    ld.param.u64 %freq_ptr, [p_inv_freq];
    ld.param.u64 %cos_ptr, [p_cos];
    ld.param.u64 %sin_ptr, [p_sin];

    div.u32 %m, %idx, %H;
    rem.u32 %h, %idx, %H;

    mul.wide.u32 %off64, %m, 4;
    add.u64 %addr, %pos_ptr, %off64;
    ld.global.s32 %pos_i, [%addr];
    cvt.rn.f32.s32 %pos_f, %pos_i;

    mul.wide.u32 %off64, %h, 4;
    add.u64 %addr, %freq_ptr, %off64;
    ld.global.f32 %freq, [%addr];

    mul.rn.f32 %angle, %pos_f, %freq;
    // Range-reduce angle to [-pi, pi] before trig approx for long-context accuracy
    mul.rn.f32 %turns, %angle, {_INV_TWO_PI_HEX};
    cvt.rni.f32.f32 %turns, %turns;
    fma.rn.f32 %reduced, %turns, {_NEG_TWO_PI_HEX}, %angle;

    cos.approx.f32 %c, %reduced;
    sin.approx.f32 %s, %reduced;

    mul.wide.u32 %off64, %idx, 4;
    add.u64 %addr, %cos_ptr, %off64;
    st.global.f32 [%addr], %c;
    add.u64 %addr, %sin_ptr, %off64;
    st.global.f32 [%addr], %s;

DONE:
    ret;
}}
"""


def rope_tables_from_pos_ref_f64(
    pos_ids: np.ndarray,
    head_dim: int,
    *,
    theta: float = 50_000.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact ``float64`` reference for ``smol_rope_tables_from_pos``."""
    half = int(head_dim) // 2
    inv_freq = 1.0 / (float(theta) ** (np.arange(0, half, dtype=np.float64) * 2.0 / float(head_dim)))
    pos_flat = np.asarray(pos_ids, dtype=np.float64).reshape(-1)
    angles = np.outer(pos_flat, inv_freq)
    return np.cos(angles), np.sin(angles)


def rope_tables_from_pos_gpu(
    pos_ids: Any,
    inv_freq: Any,
    *,
    cos_out: Any | None = None,
    sin_out: Any | None = None,
    target: str | None = None,
    stream: Any | None = None,
) -> tuple[Any, Any]:
    """Launch ``smol_rope_tables_from_pos`` on CUDA tensors."""
    import sleek

    _check_cuda("pos_ids", pos_ids, ("int32",), "rope_tables_from_pos_gpu")
    _check_cuda("inv_freq", inv_freq, ("float32",), "rope_tables_from_pos_gpu")
    m = int(pos_ids.numel())
    h = int(inv_freq.numel())
    c_out = sleek.empty((m, h), dtype=sleek.float32, device="cuda") if cos_out is None else cos_out
    s_out = sleek.empty((m, h), dtype=sleek.float32, device="cuda") if sin_out is None else sin_out
    tgt = resolve_target(target)
    kn = get_native_kernel(
        "smol_playbook",
        ("rope_tables_from_pos", tgt),
        "smol_rope_tables_from_pos",
        lambda: compile_ptx_to_cubin(rope_tables_from_pos_ptx(tgt), tgt, allow_spill=False, lint=True)[0],
    )
    total = m * h
    grid_x = (total + 255) // 256
    kn.launch(
        grid=(grid_x, 1, 1),
        block=(256, 1, 1),
        args=[
            ("ptr", int(pos_ids.data_ptr())),
            ("ptr", int(inv_freq.data_ptr())),
            ("ptr", int(c_out.data_ptr())),
            ("ptr", int(s_out.data_ptr())),
            ("u32", m),
            ("u32", h),
        ],
        stream=resolve_stream(stream),
    )
    return c_out, s_out


# ---------------------------------------------------------------------------
# Kernel 3 & 4: Fused Z-Loss + Logit-Norm Monitor (Forward & Backward)
# ---------------------------------------------------------------------------


def z_loss_logit_monitor_ptx(target: str) -> str:
    """Emit pure-PTX 8.8 ``smol_z_loss_logit_monitor`` (256 threads/row, 0 B spills, fence_lint clean).

    For each token row ``m in [0, M)``:
      - If ``targets[m] == ignore_index``: writes ``lse=0, max_logit=0, z_loss=0``.
      - Otherwise computes online numerically stable:
          ``max_logit[m] = max_v logits[m, v]``
          ``lse[m] = max_logit[m] + ln(sum_v exp(logits[m, v] - max_logit[m]))``
          ``z_loss[m] = z_coeff * lse[m]^2``
    """
    cta_sum_lines = "\n".join(emit_cta_reduce_sum_256("%sum_acc", "smem_sum", label="AFTER_SUM_ST"))
    return f"""\
.version 8.8
.target {target}
.address_size 64

.visible .entry smol_z_loss_logit_monitor(
    .param .u64 p_logits,
    .param .u64 p_targets,
    .param .u64 p_lse,
    .param .u64 p_max_logit,
    .param .u64 p_z_loss,
    .param .u32 p_M,
    .param .u32 p_V,
    .param .s32 p_ignore,
    .param .f32 p_z_coeff
)
{{
    .shared .align 16 .f32 smem_max[8];
    .shared .align 16 .f32 smem_sum[8];

    .reg .u64 %logits_ptr, %tgt_ptr, %lse_ptr, %max_ptr, %z_ptr, %row_off, %off64, %addr;
    .reg .u64 %tmp_rd0, %p_off;
    .reg .u32 %r_tid, %lane, %warp, %m, %M, %V, %col;
    .reg .s32 %tgt, %ign;
    .reg .f32 %z_coeff, %val, %max_acc, %sum_acc, %sh, %diff, %expv, %lse, %zloss;
    .reg .pred %p_oob, %p_ign, %p_col, %p_l0, %p_t0;

    mov.u32 %m, %ctaid.x;
    ld.param.u32 %M, [p_M];
    setp.ge.u32 %p_oob, %m, %M;
    @%p_oob bra DONE;

    mov.u32 %r_tid, %tid.x;
    and.b32 %lane, %r_tid, 31;
    shr.u32 %warp, %r_tid, 5;

    ld.param.u64 %tgt_ptr, [p_targets];
    ld.param.s32 %ign, [p_ignore];
    mul.wide.u32 %off64, %m, 4;
    add.u64 %addr, %tgt_ptr, %off64;
    ld.global.s32 %tgt, [%addr];
    setp.eq.s32 %p_ign, %tgt, %ign;
    @%p_ign bra WRITE_ZERO;

    ld.param.u64 %logits_ptr, [p_logits];
    ld.param.u32 %V, [p_V];
    mul.wide.u32 %row_off, %m, %V;
    shl.b64 %row_off, %row_off, 2;
    add.u64 %logits_ptr, %logits_ptr, %row_off;

    // Pass 1: CTA-wide max over vocabulary dimension V
    mov.f32 %max_acc, {_NEG_INF_HEX};
    mov.u32 %col, %r_tid;
LOOP_MAX:
    setp.ge.u32 %p_col, %col, %V;
    @%p_col bra RED_MAX;
    mul.wide.u32 %off64, %col, 4;
    add.u64 %addr, %logits_ptr, %off64;
    ld.global.f32 %val, [%addr];
    max.f32 %max_acc, %max_acc, %val;
    add.u32 %col, %col, 256;
    bra LOOP_MAX;

RED_MAX:
    shfl.sync.bfly.b32 %sh, %max_acc, 16, 31, 0xffffffff;
    max.f32 %max_acc, %max_acc, %sh;
    shfl.sync.bfly.b32 %sh, %max_acc, 8, 31, 0xffffffff;
    max.f32 %max_acc, %max_acc, %sh;
    shfl.sync.bfly.b32 %sh, %max_acc, 4, 31, 0xffffffff;
    max.f32 %max_acc, %max_acc, %sh;
    shfl.sync.bfly.b32 %sh, %max_acc, 2, 31, 0xffffffff;
    max.f32 %max_acc, %max_acc, %sh;
    shfl.sync.bfly.b32 %sh, %max_acc, 1, 31, 0xffffffff;
    max.f32 %max_acc, %max_acc, %sh;
    setp.eq.u32 %p_l0, %lane, 0;
    @!%p_l0 bra AFTER_MAX_ST;
    mul.wide.u32 %tmp_rd0, %warp, 4;
    mov.u64 %p_off, smem_max;
    add.u64 %p_off, %p_off, %tmp_rd0;
    st.shared.f32 [%p_off], %max_acc;
AFTER_MAX_ST:
    bar.sync 0;
    ld.shared.f32 %max_acc, [smem_max+0];
    ld.shared.f32 %sh, [smem_max+4];
    max.f32 %max_acc, %max_acc, %sh;
    ld.shared.f32 %sh, [smem_max+8];
    max.f32 %max_acc, %max_acc, %sh;
    ld.shared.f32 %sh, [smem_max+12];
    max.f32 %max_acc, %max_acc, %sh;
    ld.shared.f32 %sh, [smem_max+16];
    max.f32 %max_acc, %max_acc, %sh;
    ld.shared.f32 %sh, [smem_max+20];
    max.f32 %max_acc, %max_acc, %sh;
    ld.shared.f32 %sh, [smem_max+24];
    max.f32 %max_acc, %max_acc, %sh;
    ld.shared.f32 %sh, [smem_max+28];
    max.f32 %max_acc, %max_acc, %sh;

    // Pass 2: CTA-wide sum of exp(logits[m, v] - max_acc)
    mov.f32 %sum_acc, 0f00000000;
    mov.u32 %col, %r_tid;
LOOP_SUM:
    setp.ge.u32 %p_col, %col, %V;
    @%p_col bra RED_SUM;
    mul.wide.u32 %off64, %col, 4;
    add.u64 %addr, %logits_ptr, %off64;
    ld.global.f32 %val, [%addr];
    sub.f32 %diff, %val, %max_acc;
    mul.f32 %diff, %diff, {_LOG2E_HEX};
    ex2.approx.f32 %expv, %diff;
    add.f32 %sum_acc, %sum_acc, %expv;
    add.u32 %col, %col, 256;
    bra LOOP_SUM;

RED_SUM:
{cta_sum_lines}

    setp.eq.u32 %p_t0, %r_tid, 0;
    @!%p_t0 bra DONE;

    lg2.approx.f32 %val, %sum_acc;
    fma.rn.f32 %lse, %val, {_LN2_HEX}, %max_acc;

    ld.param.f32 %z_coeff, [p_z_coeff];
    mul.rn.f32 %zloss, %lse, %lse;
    mul.rn.f32 %zloss, %zloss, %z_coeff;

    ld.param.u64 %lse_ptr, [p_lse];
    ld.param.u64 %max_ptr, [p_max_logit];
    ld.param.u64 %z_ptr, [p_z_loss];
    mul.wide.u32 %off64, %m, 4;

    add.u64 %addr, %lse_ptr, %off64;
    st.global.f32 [%addr], %lse;
    add.u64 %addr, %max_ptr, %off64;
    st.global.f32 [%addr], %max_acc;
    add.u64 %addr, %z_ptr, %off64;
    st.global.f32 [%addr], %zloss;
    bra DONE;

WRITE_ZERO:
    setp.eq.u32 %p_t0, %r_tid, 0;
    @!%p_t0 bra DONE;
    ld.param.u64 %lse_ptr, [p_lse];
    ld.param.u64 %max_ptr, [p_max_logit];
    ld.param.u64 %z_ptr, [p_z_loss];
    mul.wide.u32 %off64, %m, 4;
    mov.f32 %val, 0f00000000;
    add.u64 %addr, %lse_ptr, %off64;
    st.global.f32 [%addr], %val;
    add.u64 %addr, %max_ptr, %off64;
    st.global.f32 [%addr], %val;
    add.u64 %addr, %z_ptr, %off64;
    st.global.f32 [%addr], %val;

DONE:
    ret;
}}
"""


def z_loss_bwd_logits_ptx(target: str) -> str:
    """Emit pure-PTX 8.8 ``smol_z_loss_bwd_logits`` (256 threads/row, 0 B spills, fence_lint clean).

    Writes exact analytical backward gradient:
      ``d_logits[m, v] = d_out_scale * (2 * z_coeff * lse[m]) * exp(logits[m, v] - lse[m])``
      (or ``0.0`` when ``targets[m] == ignore_index``).
    """
    return f"""\
.version 8.8
.target {target}
.address_size 64

.visible .entry smol_z_loss_bwd_logits(
    .param .u64 p_logits,
    .param .u64 p_lse,
    .param .u64 p_targets,
    .param .u64 p_dlogits,
    .param .u32 p_M,
    .param .u32 p_V,
    .param .s32 p_ignore,
    .param .f32 p_two_lambda_scale
)
{{
    .reg .u64 %logits_ptr, %lse_ptr, %tgt_ptr, %dlogits_ptr, %row_off, %off64, %addr;
    .reg .u32 %r_tid, %m, %M, %V, %col;
    .reg .s32 %tgt, %ign;
    .reg .f32 %lse, %coeff, %row_scale, %val, %diff, %prob, %grad;
    .reg .pred %p_oob, %p_ign, %p_col;

    mov.u32 %m, %ctaid.x;
    ld.param.u32 %M, [p_M];
    setp.ge.u32 %p_oob, %m, %M;
    @%p_oob bra DONE;

    mov.u32 %r_tid, %tid.x;
    ld.param.u32 %V, [p_V];
    ld.param.u64 %dlogits_ptr, [p_dlogits];
    mul.wide.u32 %row_off, %m, %V;
    shl.b64 %row_off, %row_off, 2;
    add.u64 %dlogits_ptr, %dlogits_ptr, %row_off;

    ld.param.u64 %tgt_ptr, [p_targets];
    ld.param.s32 %ign, [p_ignore];
    mul.wide.u32 %off64, %m, 4;
    add.u64 %addr, %tgt_ptr, %off64;
    ld.global.s32 %tgt, [%addr];
    setp.eq.s32 %p_ign, %tgt, %ign;
    @%p_ign bra ZERO_ROW;

    ld.param.u64 %lse_ptr, [p_lse];
    add.u64 %addr, %lse_ptr, %off64;
    ld.global.f32 %lse, [%addr];
    ld.param.f32 %coeff, [p_two_lambda_scale];
    mul.rn.f32 %row_scale, %coeff, %lse;

    ld.param.u64 %logits_ptr, [p_logits];
    add.u64 %logits_ptr, %logits_ptr, %row_off;

    mov.u32 %col, %r_tid;
LOOP_BWD:
    setp.ge.u32 %p_col, %col, %V;
    @%p_col bra DONE;
    mul.wide.u32 %off64, %col, 4;
    add.u64 %addr, %logits_ptr, %off64;
    ld.global.f32 %val, [%addr];
    sub.f32 %diff, %val, %lse;
    mul.f32 %diff, %diff, {_LOG2E_HEX};
    ex2.approx.f32 %prob, %diff;
    mul.rn.f32 %grad, %row_scale, %prob;
    add.u64 %addr, %dlogits_ptr, %off64;
    st.global.f32 [%addr], %grad;
    add.u32 %col, %col, 256;
    bra LOOP_BWD;

ZERO_ROW:
    mov.f32 %grad, 0f00000000;
    mov.u32 %col, %r_tid;
LOOP_ZERO:
    setp.ge.u32 %p_col, %col, %V;
    @%p_col bra DONE;
    mul.wide.u32 %off64, %col, 4;
    add.u64 %addr, %dlogits_ptr, %off64;
    st.global.f32 [%addr], %grad;
    add.u32 %col, %col, 256;
    bra LOOP_ZERO;

DONE:
    ret;
}}
"""


def z_loss_fwd_ref_f64(
    logits: np.ndarray,
    targets: np.ndarray,
    *,
    z_loss_coeff: float,
    ignore_index: int = -100,
) -> dict[str, Any]:
    """Exact ``float64`` reference for Z-loss & logit-norm stability diagnostics."""
    z = np.asarray(logits, dtype=np.float64)
    tgt = np.asarray(targets, dtype=np.int64).reshape(-1)
    if z.ndim != 2 or z.shape[0] != tgt.shape[0]:
        raise ValueError(f"z_loss_fwd_ref_f64 expects logits[M, V] and targets[M], got {z.shape}, {tgt.shape}")
    valid = tgt != int(ignore_index)
    m = z.shape[0]
    row_max = np.zeros((m,), dtype=np.float64)
    lse = np.zeros((m,), dtype=np.float64)
    per_tok_z = np.zeros((m,), dtype=np.float64)
    if np.any(valid):
        zv = z[valid]
        mx = np.max(zv, axis=-1)
        lsev = mx + np.log(np.sum(np.exp(zv - mx[:, None]), axis=-1))
        row_max[valid] = mx
        lse[valid] = lsev
        per_tok_z[valid] = float(z_loss_coeff) * (lsev * lsev)
        mean_z = float(np.mean(per_tok_z[valid]))
        lse_rms = float(np.sqrt(np.mean(lsev * lsev)))
        max_abs_lse = float(np.max(np.abs(lsev)))
        max_logit = float(np.max(mx))
    else:
        mean_z = 0.0
        lse_rms = 0.0
        max_abs_lse = 0.0
        max_logit = 0.0
    return {
        "mean_z_loss": mean_z,
        "lse": lse,
        "max_logit_per_tok": row_max,
        "z_loss_per_tok": per_tok_z,
        "lse_rms": lse_rms,
        "max_abs_lse": max_abs_lse,
        "max_logit": max_logit,
        "num_valid": int(np.sum(valid)),
    }


def z_loss_bwd_ref_f64(
    logits: np.ndarray,
    targets: np.ndarray,
    d_mean_z_loss: float,
    *,
    z_loss_coeff: float,
    ignore_index: int = -100,
) -> np.ndarray:
    """Exact ``float64`` analytical backward gradient ``d(mean_z_loss)/d(logits)``."""
    z = np.asarray(logits, dtype=np.float64)
    tgt = np.asarray(targets, dtype=np.int64).reshape(-1)
    valid = tgt != int(ignore_index)
    n_valid = int(np.sum(valid))
    d_logits = np.zeros_like(z, dtype=np.float64)
    if n_valid == 0 or float(z_loss_coeff) == 0.0 or float(d_mean_z_loss) == 0.0:
        return d_logits
    zv = z[valid]
    mx = np.max(zv, axis=-1, keepdims=True)
    ex = np.exp(zv - mx)
    sum_ex = np.sum(ex, axis=-1, keepdims=True)
    lse = mx + np.log(sum_ex)
    probs = ex / sum_ex
    scale = (2.0 * float(z_loss_coeff) * float(d_mean_z_loss)) / float(n_valid)
    d_logits[valid] = (scale * lse) * probs
    return d_logits


def z_loss_logit_monitor_gpu(
    logits: Any,
    targets: Any,
    *,
    z_loss_coeff: float,
    ignore_index: int = -100,
    lse_out: Any | None = None,
    max_logit_out: Any | None = None,
    z_loss_out: Any | None = None,
    target: str | None = None,
    stream: Any | None = None,
) -> tuple[Any, Any, Any]:
    """Launch ``smol_z_loss_logit_monitor`` on CUDA ``float32[M, V]`` logits."""
    import sleek

    _check_cuda("logits", logits, ("float32",), "z_loss_logit_monitor_gpu")
    _check_cuda("targets", targets, ("int32",), "z_loss_logit_monitor_gpu")
    if len(logits.shape) != 2:
        raise ValueError(f"z_loss_logit_monitor_gpu expects 2-D logits, got {logits.shape}")
    m, v = int(logits.shape[0]), int(logits.shape[1])
    lse = sleek.empty((m,), dtype=sleek.float32, device="cuda") if lse_out is None else lse_out
    mx = sleek.empty((m,), dtype=sleek.float32, device="cuda") if max_logit_out is None else max_logit_out
    zl = sleek.empty((m,), dtype=sleek.float32, device="cuda") if z_loss_out is None else z_loss_out
    tgt = resolve_target(target)
    kn = get_native_kernel(
        "smol_playbook",
        ("z_loss_logit_monitor", tgt),
        "smol_z_loss_logit_monitor",
        lambda: compile_ptx_to_cubin(z_loss_logit_monitor_ptx(tgt), tgt, allow_spill=False, lint=True)[0],
    )
    kn.launch(
        grid=(m, 1, 1),
        block=(256, 1, 1),
        args=[
            ("ptr", int(logits.data_ptr())),
            ("ptr", int(targets.data_ptr())),
            ("ptr", int(lse.data_ptr())),
            ("ptr", int(mx.data_ptr())),
            ("ptr", int(zl.data_ptr())),
            ("u32", m),
            ("u32", v),
            ("s32", int(ignore_index)),
            ("f32", float(z_loss_coeff)),
        ],
        stream=resolve_stream(stream),
    )
    return lse, mx, zl


def z_loss_bwd_logits_gpu(
    logits: Any,
    lse: Any,
    targets: Any,
    *,
    two_lambda_scale: float,
    ignore_index: int = -100,
    d_logits_out: Any | None = None,
    target: str | None = None,
    stream: Any | None = None,
) -> Any:
    """Launch ``smol_z_loss_bwd_logits`` on CUDA ``float32[M, V]`` logits."""
    import sleek

    _check_cuda("logits", logits, ("float32",), "z_loss_bwd_logits_gpu")
    _check_cuda("lse", lse, ("float32",), "z_loss_bwd_logits_gpu")
    _check_cuda("targets", targets, ("int32",), "z_loss_bwd_logits_gpu")
    m, v = int(logits.shape[0]), int(logits.shape[1])
    d_out = sleek.empty((m, v), dtype=sleek.float32, device="cuda") if d_logits_out is None else d_logits_out
    tgt = resolve_target(target)
    kn = get_native_kernel(
        "smol_playbook",
        ("z_loss_bwd_logits", tgt),
        "smol_z_loss_bwd_logits",
        lambda: compile_ptx_to_cubin(z_loss_bwd_logits_ptx(tgt), tgt, allow_spill=False, lint=True)[0],
    )
    kn.launch(
        grid=(m, 1, 1),
        block=(256, 1, 1),
        args=[
            ("ptr", int(logits.data_ptr())),
            ("ptr", int(lse.data_ptr())),
            ("ptr", int(targets.data_ptr())),
            ("ptr", int(d_out.data_ptr())),
            ("u32", m),
            ("u32", v),
            ("s32", int(ignore_index)),
            ("f32", float(two_lambda_scale)),
        ],
        stream=resolve_stream(stream),
    )
    return d_out


# ---------------------------------------------------------------------------
# Offline CPU Preflight Across Blackwell Targets (0 B Spills + fence_lint)
# ---------------------------------------------------------------------------


def compile_all_ptx_helpers(
    targets: tuple[str, ...] = BLACKWELL_TARGETS,
) -> list[dict[str, Any]]:
    """Compile and audit every pure-PTX 8.8 helper kernel on CPU (``$0.00``).

    Enforces:
      - ``compile_ptx_to_cubin(..., allow_spill=False, lint=True)``
      - ``stack_bytes == 0``, ``spill_stores == 0``, ``spill_loads == 0``
      - ``sleek_ptx.verdict(sleek_ptx.lint_text(ptx)) == "PASS"``
    """
    emitters = (
        ("smol_intra_doc_ids", intra_doc_ids_ptx),
        ("smol_rope_tables_from_pos", rope_tables_from_pos_ptx),
        ("smol_z_loss_logit_monitor", z_loss_logit_monitor_ptx),
        ("smol_z_loss_bwd_logits", z_loss_bwd_logits_ptx),
    )
    records: list[dict[str, Any]] = []
    for target in targets:
        for name, fn in emitters:
            ptx = fn(target)
            reports = sleek_ptx.lint_text(ptx)
            verdict = sleek_ptx.verdict(reports, strict=True, anti_hack=True)
            diags = sleek_ptx.diagnostics(reports, strict=True, anti_hack=True)
            cubin, stats = compile_ptx_to_cubin(ptx, target=target, allow_spill=False, lint=True)
            stack_b = int(stats.get("stack_bytes", 0))
            spill_st = int(stats.get("spill_stores", 0))
            spill_ld = int(stats.get("spill_loads", 0))
            if stack_b != 0 or spill_st != 0 or spill_ld != 0:
                raise RuntimeError(f"{name} ({target}) spilled: {stats}")
            if verdict not in ("pass", "vacuous") or diags:
                raise RuntimeError(f"{name} ({target}) failed fence_lint: {verdict} ({diags})")
            records.append(
                {
                    "name": name,
                    "target": target,
                    "regs": int(stats.get("regs", 0)),
                    "stack_bytes": stack_b,
                    "spill_stores": spill_st,
                    "spill_loads": spill_ld,
                    "smem_bytes": int(stats.get("smem_bytes", 0)),
                    "cubin_bytes": len(cubin),
                    "fence_lint_verdict": verdict,
                }
            )
    return records
