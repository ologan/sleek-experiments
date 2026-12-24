# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Exact H-Net Dynamic Chunking (``RoutingModule``, ``ChunkLayer``, ``DeChunkLayer``, ``hnet_ratio_loss``).

Clean-room implementation built strictly on public Sleek Track 1 primitives (zero PyTorch, zero
private ``sleek._*`` imports):

  - **Routing (``RoutingModule``)**:
    ``q_t = W_q x_t``, ``k_t = W_k x_t`` with exact **identity initialization** (``W_q = W_k = I``),
    ``ag.l2_normalize``, ``ag.causal_shift(..., doc_id=doc_id)``, cosine dissimilarity
    ``p_t = 0.5 * (1 - <q_n, k_prev>)`` with ``p_eff = 1.0`` forced at segment starts and ``0.0``
    on padded ``doc_id < 0`` slots, hard boundary ``b_t = I(p_eff >= 0.5)``, and selected
    confidence ``c_t = p_eff * b_t + (1 - p_eff) * (1 - b_t)``.
  - **ChunkLayer (zero host sync!)**:
    Calls ``sleek.algorithms.prefix_chunk_indices`` (GPU) / ``prefix_chunk_indices_numpy`` (CPU)
    into fixed static capacity ``M_cap`` with ``-1`` inactive tails, gathers hidden states and
    boundary probs via ``ag.gather_rows``, expands width via ``ag.pad_channels``, and constructs
    dynamic intra-document CSR ``BlockMask`` skipping all ``chunk_doc_id == -1`` padded tail tiles.
  - **DeChunkLayer (exact EMA smoothing — zero ``log(1 - p)`` singularity!)**:
    Slices width via ``ag.slice_channels``, smooths via ``ag.gated_ema_scan`` (exact at ``P = 0``
    and ``P = 1``), upsamples deterministically via ``ag.segment_broadcast`` (zero-atomic backward),
    applies STE confidence modulation ``ste(c_t) = c_t + sg(1 - c_t)``, adds learned residual skip
    ``+ ag.linear(x_enc, residual_proj)``, and normalizes with ``ag.rms_norm``.
  - **Exact Ratio Loss (``hnet_ratio_loss``)**:
    ``L_ratio = (N / (N - 1)) * ((N - 1) * F * G + (1 - F) * (1 - G))`` with unique minimum ``1.0``
    at ``F = G = 1/N`` and exact gradient ``dL/dG = (N / (N - 1)) * (N * F - 1)``.
"""
from __future__ import annotations

import inspect
import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import sleek.autograd as ag
from config import HNetStageConfig
from ptx_helpers import (
    cast_tensor_gpu,
    doc_id_to_masks_gpu,
    fp32_linear_bf16_io,
    pad_channels_learned,
    ratio_loss_bwd_gpu,
    ratio_loss_fwd_gpu,
    router_prob_bwd_gpu,
    router_prob_fwd_gpu,
    selected_confidence_bwd_gpu,
    selected_confidence_fwd_gpu,
    ste_modulate_bwd_gpu,
    ste_modulate_fwd_gpu,
    threshold_boundary_gpu,
)
from sleek.algorithms import (
    gated_ema_scan_reference_f64,
    gather_rows_batched_numpy,
    prefix_chunk_indices,
    prefix_chunk_indices_numpy,
    segment_broadcast_numpy,
)
from sleek.dsl.block_mask import (
    allocate_document_block_mask_gpu,
    build_document_block_mask_gpu,
    document_block_mask_csr_numpy,
)

__all__ = [
    "ChunkLayer",
    "DeChunkLayer",
    "RoutingModule",
    "RoutingOutputs",
    "build_chunk_block_mask_numpy",
    "compute_chunk_routing_indices",
    "doc_id_to_masks",
    "doc_id_to_masks_numpy",
    "dynamic_doc_attention",
    "dynamic_doc_attention_bwd_f64",
    "dynamic_doc_attention_f64",
    "fp32_linear_bf16_io",
    "hnet_ratio_loss",
    "hnet_ratio_loss_numpy",
    "pad_channels_learned",
    "router_prob_from_cos",
    "selected_confidence",
    "ste_modulate",
]


# ---------------------------------------------------------------------------
# Pure-NumPy Exact Float64 Oracles & CSR BlockMask Helper
# ---------------------------------------------------------------------------


def doc_id_to_masks_numpy(doc_id: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute ``(is_first_mask, valid_mask)`` in float64 from ``doc_id: int[B, L]``."""
    doc = np.asarray(doc_id, dtype=np.int64)
    if doc.ndim != 2:
        raise ValueError(f"doc_id_to_masks_numpy expects 2-D [B, L], got {doc.shape}")
    b, l_dim = doc.shape
    valid = (doc >= 0).astype(np.float64)
    is_first = np.zeros((b, l_dim), dtype=np.float64)
    if l_dim > 0:
        is_first[:, 0] = valid[:, 0]
    if l_dim > 1:
        changed = (doc[:, 1:] >= 0) & (doc[:, 1:] != doc[:, :-1])
        is_first[:, 1:] = changed.astype(np.float64)
    return is_first, valid


def hnet_ratio_loss_numpy(
    p_eff: np.ndarray,
    b_mask: np.ndarray,
    target_ratio: float,
    *,
    valid_mask: np.ndarray | None = None,
    weight: float = 1.0,
) -> dict[str, float]:
    """Exact float64 H-Net ratio loss and analytical derivative ``dL/dG``.

    Let ``N = target_ratio > 1``, ``F = mean_valid(b_mask)`` (hard boundary rate, stop-grad),
    ``G = mean_valid(p_eff)`` (differentiable mean soft boundary probability):

        ``L_raw = (N / (N - 1)) * ((N - 1) * F * G + (1 - F) * (1 - G))``
        ``dL_raw / dG = (N / (N - 1)) * (N * F - 1)``
    """
    n = float(target_ratio)
    if n <= 1.0:
        raise ValueError(f"target_ratio must be > 1.0, got {n}")
    p_arr = np.asarray(p_eff, dtype=np.float64)
    b_arr = np.asarray(b_mask, dtype=np.float64)
    if valid_mask is None:
        v_arr = np.ones_like(p_arr, dtype=np.float64)
    else:
        v_arr = np.asarray(valid_mask, dtype=np.float64)
    v_sum = float(np.sum(v_arr))
    if v_sum <= 0.0:
        return {"loss": 0.0, "raw_loss": 0.0, "F": 0.0, "G": 0.0, "dL_dG": 0.0, "valid_count": 0.0}
    f_val = float(np.sum(b_arr * v_arr) / v_sum)
    g_val = float(np.sum(p_arr * v_arr) / v_sum)
    coeff = n / (n - 1.0)
    raw_loss = coeff * ((n - 1.0) * f_val * g_val + (1.0 - f_val) * (1.0 - g_val))
    dl_dg = coeff * (n * f_val - 1.0)
    w = float(weight)
    return {
        "loss": w * raw_loss,
        "raw_loss": raw_loss,
        "F": f_val,
        "G": g_val,
        "dL_dG": w * dl_dg,
        "valid_count": v_sum,
    }


def build_chunk_block_mask_numpy(
    chunk_doc_id: np.ndarray,
    *,
    q_block_size: int = 128,
    kv_block_size: int = 128,
    causal: bool = True,
) -> dict[str, Any]:
    """Build exact CPU CSR ``BlockMask`` arrays for ``chunk_doc_id`` skipping all ``-1`` tail tiles."""
    state, kv_num, kv_idx, q_num, q_idx, q_sem = document_block_mask_csr_numpy(
        np.asarray(chunk_doc_id, dtype=np.int32),
        q_block_size=int(q_block_size),
        kv_block_size=int(kv_block_size),
        causal=bool(causal),
        pad_to_full=True,
    )
    total_tiles = int(state.size)
    active_tiles = int(np.sum(state > 0))
    return {
        "block_state": state,
        "kv_num_blocks": kv_num,
        "kv_indices": kv_idx,
        "q_num_blocks": q_num,
        "q_indices": q_idx,
        "q_sem_ranks": q_sem,
        "active_tiles": active_tiles,
        "total_tiles": total_tiles,
        "sparsity": float(total_tiles - active_tiles) / float(max(1, total_tiles)),
    }


def dynamic_doc_attention_f64(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    doc_id: np.ndarray,
    *,
    scale: float | None = None,
    causal: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact float64 GQA attention with ``doc_id < 0`` unconditionally masked -> ``(out, probs)``."""
    qf = np.asarray(q, dtype=np.float64)
    kf = np.asarray(k, dtype=np.float64)
    vf = np.asarray(v, dtype=np.float64)
    doc = np.asarray(doc_id, dtype=np.int64)
    b, hq, t, d = qf.shape
    _, hkv, _, _ = kf.shape
    gqa = hq // hkv
    sc = (1.0 / math.sqrt(float(d))) if scale is None else float(scale)

    q_pos = np.arange(t, dtype=np.int64)[:, None]
    k_pos = np.arange(t, dtype=np.int64)[None, :]
    c_mask = (k_pos <= q_pos) if causal else np.ones((t, t), dtype=bool)
    out = np.zeros((b, hq, t, d), dtype=np.float64)
    probs = np.zeros((b, hq, t, t), dtype=np.float64)

    for bi in range(b):
        db = doc[bi]
        valid = (db[:, None] >= 0) & (db[None, :] >= 0) & (db[:, None] == db[None, :]) & c_mask
        for hi in range(hq):
            kh = hi // gqa
            scores = (qf[bi, hi] @ kf[bi, kh].T) * sc
            for r in range(t):
                m_row = valid[r]
                if not np.any(m_row):
                    continue
                s_v = scores[r, m_row]
                mx = float(np.max(s_v))
                ex = np.exp(s_v - mx)
                p_v = ex / float(np.sum(ex))
                probs[bi, hi, r, m_row] = p_v
                out[bi, hi, r, :] = p_v @ vf[bi, kh, m_row, :]
    return out, probs


def dynamic_doc_attention_bwd_f64(
    do: np.ndarray,
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    doc_id: np.ndarray,
    *,
    scale: float | None = None,
    causal: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact float64 analytic backward for ``dynamic_doc_attention_f64`` -> ``(dq, dk, dv)``."""
    dof = np.asarray(do, dtype=np.float64)
    qf = np.asarray(q, dtype=np.float64)
    kf = np.asarray(k, dtype=np.float64)
    vf = np.asarray(v, dtype=np.float64)
    b, hq, _t, d = qf.shape
    _, hkv, _, _ = kf.shape
    gqa = hq // hkv
    sc = (1.0 / math.sqrt(float(d))) if scale is None else float(scale)

    _out, probs = dynamic_doc_attention_f64(qf, kf, vf, doc_id, scale=sc, causal=causal)
    dq = np.zeros_like(qf)
    dk = np.zeros_like(kf)
    dv = np.zeros_like(vf)

    for bi in range(b):
        for hi in range(hq):
            kh = hi // gqa
            p_mat = probs[bi, hi]  # [T, T], strictly 0 on masked entries
            do_h = dof[bi, hi]  # [T, D]
            dv[bi, kh] += p_mat.T @ do_h
            dp_mat = do_h @ vf[bi, kh].T
            delta = np.sum(p_mat * dp_mat, axis=-1, keepdims=True)
            ds_mat = p_mat * (dp_mat - delta) * sc
            dq[bi, hi] = ds_mat @ kf[bi, kh]
            dk[bi, kh] += ds_mat.T @ qf[bi, hi]
    return dq, dk, dv


def _custom_vjp_bf16_kw() -> dict[str, Any]:
    """Safely enable ``supports_bf16_act_grads=True`` when supported by ``ag.custom_vjp``."""
    if "supports_bf16_act_grads" in inspect.signature(ag.custom_vjp).parameters:
        return {"supports_bf16_act_grads": True}
    return {}


# ---------------------------------------------------------------------------
# Traced sleak.autograd Primitives (CPU Float64 + Zero-Sync Pure-PTX GPU)
# ---------------------------------------------------------------------------


def doc_id_to_masks(doc_id: ag.Var) -> tuple[ag.Var, ag.Var]:
    """Convert ``doc_id: int32[B, L]`` -> ``(is_first_mask, valid_mask): float32[B, L]`` (no grad)."""
    if doc_id.ndim != 2:
        raise ValueError(f"doc_id_to_masks expects 2-D [B, L], got {doc_id.shape}")
    b, l_dim = int(doc_id.shape[0]), int(doc_id.shape[1])
    doc_sg = ag.stop_gradient(doc_id)
    dn = doc_sg.name

    def _fwd_np(ctx: dict[str, np.ndarray], outs: tuple[str, ...]) -> None:
        is_f, val = doc_id_to_masks_numpy(ctx[dn])
        ctx[outs[0]][...] = is_f.astype(ctx[outs[0]].dtype)
        ctx[outs[1]][...] = val.astype(ctx[outs[1]].dtype)

    def _bwd_noop(ctx: dict[str, np.ndarray], douts: tuple[str, ...], dins: tuple[str | None, ...]) -> None:
        _ = (ctx, douts, dins)

    def _fwd_gpu(ctx: dict[str, Any], ins: tuple[str, ...], outs: tuple[str, ...]) -> None:
        doc_id_to_masks_gpu(ctx[ins[0]], ctx[outs[0]], ctx[outs[1]])

    is_first, valid = ag.custom_vjp(
        "hnet_doc_masks",
        inputs=(doc_sg,),
        out_specs=(("is_first", (b, l_dim), "float32"), ("valid_mask", (b, l_dim), "float32")),
        fwd_numpy=_fwd_np,
        bwd_numpy=_bwd_noop,
        fwd_gpu=_fwd_gpu,
        bwd_gpu=None,
        saved_input_indices=(),
        deterministic=True,
    )
    return is_first, valid


def router_prob_from_cos(cos_sim: ag.Var, is_first_mask: ag.Var, valid_mask: ag.Var) -> ag.Var:
    """Compute ``p_eff = valid * (0.5*(1 - cos_sim)*(1 - is_first) + is_first)`` in ``float32``."""
    if cos_sim.shape != is_first_mask.shape or cos_sim.shape != valid_mask.shape:
        raise ValueError(
            f"router_prob_from_cos shape mismatch: cos={cos_sim.shape}, "
            f"is_first={is_first_mask.shape}, valid={valid_mask.shape}"
        )
    cn, fn, vn = cos_sim.name, is_first_mask.name, valid_mask.name

    def _fwd_np(ctx: dict[str, np.ndarray], outs: tuple[str, ...]) -> None:
        c = ctx[cn].astype(np.float64)
        f = ctx[fn].astype(np.float64)
        v = ctx[vn].astype(np.float64)
        p_raw = 0.5 * (1.0 - c)
        p_eff = v * (p_raw * (1.0 - f) + f)
        ctx[outs[0]][...] = p_eff.astype(ctx[outs[0]].dtype)

    def _bwd_np(
        ctx: dict[str, np.ndarray],
        douts: tuple[str, ...],
        dins: tuple[str | None, ...],
    ) -> None:
        if dins[0] is None:
            return
        dp = ctx[douts[0]].astype(np.float64)
        f = ctx[fn].astype(np.float64)
        v = ctx[vn].astype(np.float64)
        dcos = -0.5 * dp * v * (1.0 - f)
        ctx[dins[0]][...] = dcos.astype(ctx[dins[0]].dtype)

    def _fwd_gpu(ctx: dict[str, Any], ins: tuple[str, ...], outs: tuple[str, ...]) -> None:
        router_prob_fwd_gpu(ctx[ins[0]], ctx[ins[1]], ctx[ins[2]], ctx[outs[0]])

    def _bwd_gpu(
        ctx: dict[str, Any],
        ins: tuple[str, ...],
        _outs: tuple[str, ...],
        douts: tuple[str, ...],
        dins: tuple[str | None, ...],
    ) -> None:
        if dins[0] is not None:
            router_prob_bwd_gpu(ctx[douts[0]], ctx[ins[1]], ctx[ins[2]], ctx[dins[0]])

    (p_eff,) = ag.custom_vjp(
        "hnet_router_prob",
        inputs=(cos_sim, is_first_mask, valid_mask),
        out_specs=(("p_eff", cos_sim.shape, "float32"),),
        fwd_numpy=_fwd_np,
        bwd_numpy=_bwd_np,
        fwd_gpu=_fwd_gpu,
        bwd_gpu=_bwd_gpu,
        saved_input_indices=(1, 2),
        deterministic=True,
        **_custom_vjp_bf16_kw(),
    )
    return p_eff


def compute_chunk_routing_indices(
    p_eff: ag.Var,
    doc_id: ag.Var,
    *,
    max_chunks: int,
) -> tuple[ag.Var, ag.Var, ag.Var, ag.Var, ag.Var, ag.Var, ag.Var, ag.Var]:
    """Zero-host-sync discrete boundary threshold + ``prefix_chunk_indices`` inside ``StepGraph``.

    Detaches ``p_eff`` via ``ag.stop_gradient`` before computing discrete integer indices so
    ``sleek.autograd`` allocates zero gradient buffers for integer index tensors and routes all
    continuous gradients strictly through ``P_j`` (EMA), ``c_t`` (STE), and ``hnet_ratio_loss``.

    Returns:
      ``(b_mask_i32, b_mask_f32, chunk_idx, chunk_starts, chunk_ends, chunk_counts, chunk_doc_id, selected_positions)``
    """
    if p_eff.ndim != 2 or doc_id.shape != p_eff.shape:
        raise ValueError(f"compute_chunk_routing_indices: p_eff={p_eff.shape}, doc_id={doc_id.shape}")
    b, l_dim = int(p_eff.shape[0]), int(p_eff.shape[1])
    m_cap = int(max_chunks)
    if m_cap <= 0:
        raise ValueError(f"max_chunks must be > 0, got {m_cap}")

    p_sg = ag.stop_gradient(p_eff)
    doc_sg = ag.stop_gradient(doc_id)
    pn, dn = p_sg.name, doc_sg.name

    def _fwd_np(ctx: dict[str, np.ndarray], outs: tuple[str, ...]) -> None:
        pv = ctx[pn].astype(np.float64)
        doc = ctx[dn].astype(np.int32)
        is_f, val = doc_id_to_masks_numpy(doc)
        b_bool = (val > 0.0) & ((is_f > 0.0) | (pv >= 0.5))
        b_i32 = b_bool.astype(np.int32)
        b_f32 = b_bool.astype(np.float64)
        ci = prefix_chunk_indices_numpy(b_i32, doc_id=doc, max_chunks=m_cap, force_first=True)
        ctx[outs[0]][...] = b_i32.astype(ctx[outs[0]].dtype)
        ctx[outs[1]][...] = b_f32.astype(ctx[outs[1]].dtype)
        ctx[outs[2]][...] = ci.chunk_idx.astype(ctx[outs[2]].dtype)
        ctx[outs[3]][...] = ci.chunk_starts.astype(ctx[outs[3]].dtype)
        ctx[outs[4]][...] = ci.chunk_ends.astype(ctx[outs[4]].dtype)
        ctx[outs[5]][...] = ci.chunk_counts.astype(ctx[outs[5]].dtype)
        ctx[outs[6]][...] = ci.chunk_doc_id.astype(ctx[outs[6]].dtype)
        ctx[outs[7]][...] = ci.selected_positions.astype(ctx[outs[7]].dtype)

    def _bwd_noop(ctx: dict[str, np.ndarray], douts: tuple[str, ...], dins: tuple[str | None, ...]) -> None:
        _ = (ctx, douts, dins)

    def _fwd_gpu(ctx: dict[str, Any], ins: tuple[str, ...], outs: tuple[str, ...]) -> None:
        threshold_boundary_gpu(ctx[ins[0]], ctx[ins[1]], ctx[outs[0]], ctx[outs[1]])
        prefix_chunk_indices(
            ctx[outs[0]],
            doc_id=ctx[ins[1]],
            max_chunks=m_cap,
            force_first=True,
            chunk_idx=ctx[outs[2]],
            chunk_starts=ctx[outs[3]],
            chunk_ends=ctx[outs[4]],
            chunk_counts=ctx[outs[5]],
            chunk_doc_id=ctx[outs[6]],
            selected_positions=ctx[outs[7]],
        )

    outs = ag.custom_vjp(
        "hnet_chunk_routing",
        inputs=(p_sg, doc_sg),
        out_specs=(
            ("b_i32", (b, l_dim), "int32"),
            ("b_f32", (b, l_dim), "float32"),
            ("chunk_idx", (b, l_dim), "int32"),
            ("chunk_starts", (b, m_cap), "int32"),
            ("chunk_ends", (b, m_cap), "int32"),
            ("chunk_counts", (b,), "int32"),
            ("chunk_doc_id", (b, m_cap), "int32"),
            ("selected_pos", (b, m_cap), "int32"),
        ),
        fwd_numpy=_fwd_np,
        bwd_numpy=_bwd_noop,
        fwd_gpu=_fwd_gpu,
        bwd_gpu=None,
        saved_input_indices=(),
        deterministic=True,
    )
    return outs  # type: ignore[return-value]


def selected_confidence(p_eff: ag.Var, b_mask_f32: ag.Var, valid_mask: ag.Var) -> ag.Var:
    """Compute ``c_t = valid * (p_eff * b + (1 - p_eff) * (1 - b))`` with exact ``dp_eff`` backward."""
    if p_eff.shape != b_mask_f32.shape or p_eff.shape != valid_mask.shape:
        raise ValueError(
            f"selected_confidence shape mismatch: p={p_eff.shape}, b={b_mask_f32.shape}, valid={valid_mask.shape}"
        )
    pn, bn, vn = p_eff.name, b_mask_f32.name, valid_mask.name

    def _fwd_np(ctx: dict[str, np.ndarray], outs: tuple[str, ...]) -> None:
        pv = ctx[pn].astype(np.float64)
        bv = ctx[bn].astype(np.float64)
        vv = ctx[vn].astype(np.float64)
        cv = vv * (pv * bv + (1.0 - pv) * (1.0 - bv))
        ctx[outs[0]][...] = cv.astype(ctx[outs[0]].dtype)

    def _bwd_np(
        ctx: dict[str, np.ndarray],
        douts: tuple[str, ...],
        dins: tuple[str | None, ...],
    ) -> None:
        if dins[0] is None:
            return
        dc = ctx[douts[0]].astype(np.float64)
        bv = ctx[bn].astype(np.float64)
        vv = ctx[vn].astype(np.float64)
        dp = vv * dc * (2.0 * bv - 1.0)
        ctx[dins[0]][...] = dp.astype(ctx[dins[0]].dtype)

    def _fwd_gpu(ctx: dict[str, Any], ins: tuple[str, ...], outs: tuple[str, ...]) -> None:
        selected_confidence_fwd_gpu(ctx[ins[0]], ctx[ins[1]], ctx[ins[2]], ctx[outs[0]])

    def _bwd_gpu(
        ctx: dict[str, Any],
        ins: tuple[str, ...],
        _outs: tuple[str, ...],
        douts: tuple[str, ...],
        dins: tuple[str | None, ...],
    ) -> None:
        if dins[0] is not None:
            selected_confidence_bwd_gpu(ctx[douts[0]], ctx[ins[1]], ctx[ins[2]], ctx[dins[0]])

    (c_t,) = ag.custom_vjp(
        "hnet_selected_conf",
        inputs=(p_eff, b_mask_f32, valid_mask),
        out_specs=(("c_conf", p_eff.shape, "float32"),),
        fwd_numpy=_fwd_np,
        bwd_numpy=_bwd_np,
        fwd_gpu=_fwd_gpu,
        bwd_gpu=_bwd_gpu,
        saved_input_indices=(1, 2),
        deterministic=True,
    )
    return c_t


def ste_modulate(z_up: ag.Var, c_t: ag.Var, *, mode: str = "straight_through") -> ag.Var:
    """Apply H-Net confidence STE modulation ``z_up * ste(c_t)`` with deterministic zero-atomic backward.

    Modes:
      - ``"straight_through"`` (H-Net default): forward uses ``ste(c_t) = c_t + sg(1 - c_t) = 1.0``,
        backward passes ``dz_up = dy`` and ``dc_t = sum_d(dy * z_up)``.
      - ``"exact_c"``: forward uses ``z_up * c_t``, backward passes exact ``dz_up = dy * c_t`` and
        ``dc_t = sum_d(dy * z_up)`` (useful for direct end-to-end FD ``check_grad`` verification of
        the confidence branch).
      - ``"no_ste"``: identity pass-through ``y = z_up`` with ``dc_t = 0`` (isolates EMA + ratio-loss
        gradients for STE algebraic-identity verification).
    """
    if z_up.ndim != 3 or c_t.shape != z_up.shape[:2]:
        raise ValueError(f"ste_modulate expects z_up:[B, L, D] and c_t:[B, L], got {z_up.shape} and {c_t.shape}")
    if mode not in ("straight_through", "exact_c", "no_ste"):
        raise ValueError(f"ste_modulate: unsupported mode {mode!r}")

    mul_c = mode == "exact_c"
    want_dc = mode in ("straight_through", "exact_c")
    zn, cn = z_up.name, c_t.name

    def _fwd_np(ctx: dict[str, np.ndarray], outs: tuple[str, ...]) -> None:
        zv = ctx[zn].astype(np.float64)
        if mul_c:
            cv = ctx[cn].astype(np.float64)[:, :, None]
            ctx[outs[0]][...] = (zv * cv).astype(ctx[outs[0]].dtype)
        else:
            ctx[outs[0]][...] = zv.astype(ctx[outs[0]].dtype)

    def _bwd_np(
        ctx: dict[str, np.ndarray],
        douts: tuple[str, ...],
        dins: tuple[str | None, ...],
    ) -> None:
        dy = ctx[douts[0]].astype(np.float64)
        if dins[0] is not None:
            if mul_c:
                cv = ctx[cn].astype(np.float64)[:, :, None]
                ctx[dins[0]][...] = (dy * cv).astype(ctx[dins[0]].dtype)
            else:
                ctx[dins[0]][...] = dy.astype(ctx[dins[0]].dtype)
        if dins[1] is not None:
            if want_dc:
                zv = ctx[zn].astype(np.float64)
                ctx[dins[1]][...] = np.sum(dy * zv, axis=-1).astype(ctx[dins[1]].dtype)
            else:
                ctx[dins[1]].fill(0.0)

    def _fwd_gpu(ctx: dict[str, Any], ins: tuple[str, ...], outs: tuple[str, ...]) -> None:
        ste_modulate_fwd_gpu(ctx[ins[0]], ctx[ins[1]], ctx[outs[0]], multiply_c=mul_c)

    def _bwd_gpu(
        ctx: dict[str, Any],
        ins: tuple[str, ...],
        _outs: tuple[str, ...],
        douts: tuple[str, ...],
        dins: tuple[str | None, ...],
    ) -> None:
        dz_buf = ctx[dins[0]] if dins[0] is not None else None
        dc_buf = ctx[dins[1]] if dins[1] is not None else None
        if dz_buf is not None or dc_buf is not None:
            ste_modulate_bwd_gpu(
                ctx[ins[0]],
                ctx[ins[1]],
                ctx[douts[0]],
                dz_buf,
                dc_buf,
                multiply_c=mul_c,
                compute_dc=want_dc,
            )
            if not want_dc and dc_buf is not None:
                dc_buf.fill_(0.0)

    saved_in = (0, 1)
    (y,) = ag.custom_vjp(
        f"hnet_ste_{mode}",
        inputs=(z_up, c_t),
        out_specs=(("z_mod", z_up.shape, z_up.dtype),),
        fwd_numpy=_fwd_np,
        bwd_numpy=_bwd_np,
        fwd_gpu=_fwd_gpu,
        bwd_gpu=_bwd_gpu,
        saved_input_indices=saved_in,
        deterministic=True,
        **_custom_vjp_bf16_kw(),
    )
    return y


def hnet_ratio_loss(
    p_eff: ag.Var,
    b_mask_f32: ag.Var,
    valid_mask: ag.Var,
    *,
    target_ratio: float,
    weight: float = 0.03,
) -> ag.Var:
    """Differentiable H-Net compression ratio loss (zero host sync, static-slab safe)."""
    n_val = float(target_ratio)
    w_val = float(weight)
    if n_val <= 1.0:
        raise ValueError(f"hnet_ratio_loss: target_ratio must be > 1.0, got {n_val}")
    if w_val < 0.0:
        raise ValueError(f"hnet_ratio_loss: weight must be >= 0, got {w_val}")
    if p_eff.shape != b_mask_f32.shape or p_eff.shape != valid_mask.shape:
        raise ValueError(
            f"hnet_ratio_loss shape mismatch: p={p_eff.shape}, b={b_mask_f32.shape}, valid={valid_mask.shape}"
        )

    pn, bn, vn = p_eff.name, b_mask_f32.name, valid_mask.name
    stats_name_box: list[str] = []

    def _fwd_np(ctx: dict[str, np.ndarray], outs: tuple[str, ...]) -> None:
        info = hnet_ratio_loss_numpy(ctx[pn], ctx[bn], n_val, valid_mask=ctx[vn], weight=w_val)
        ctx[outs[0]][0] = info["loss"]
        ctx[outs[1]][0] = info["F"]
        ctx[outs[1]][1] = info["valid_count"]

    def _bwd_np(
        ctx: dict[str, np.ndarray],
        douts: tuple[str, ...],
        dins: tuple[str | None, ...],
    ) -> None:
        if dins[0] is None:
            return
        dloss = float(ctx[douts[0]].reshape(-1)[0])
        st = ctx[stats_name_box[0]]
        f_val = float(st[0])
        v_sum = float(st[1])
        if v_sum <= 0.0:
            ctx[dins[0]].fill(0.0)
            return
        coeff = dloss * w_val * (n_val / (n_val - 1.0)) * (n_val * f_val - 1.0) / v_sum
        vv = ctx[vn].astype(np.float64)
        ctx[dins[0]][...] = (coeff * vv).astype(ctx[dins[0]].dtype)

    def _fwd_gpu(ctx: dict[str, Any], ins: tuple[str, ...], outs: tuple[str, ...]) -> None:
        ratio_loss_fwd_gpu(
            ctx[ins[0]],
            ctx[ins[1]],
            ctx[ins[2]],
            ctx[outs[0]],
            ctx[outs[1]],
            target_ratio=n_val,
            weight=w_val,
        )

    def _bwd_gpu(
        ctx: dict[str, Any],
        ins: tuple[str, ...],
        outs: tuple[str, ...],
        douts: tuple[str, ...],
        dins: tuple[str | None, ...],
    ) -> None:
        if dins[0] is not None:
            ratio_loss_bwd_gpu(
                ctx[douts[0]],
                ctx[ins[2]],
                ctx[outs[1]],
                ctx[dins[0]],
                target_ratio=n_val,
                weight=w_val,
            )

    loss_v, stats_v = ag.custom_vjp(
        "hnet_ratio_loss",
        inputs=(p_eff, b_mask_f32, valid_mask),
        out_specs=(("ratio_loss", (1,), "float32"), ("ratio_stats", (2,), "float32")),
        fwd_numpy=_fwd_np,
        bwd_numpy=_bwd_np,
        fwd_gpu=_fwd_gpu,
        bwd_gpu=_bwd_gpu,
        saved_input_indices=(2,),
        saved_output_indices=(1,),
        deterministic=True,
    )
    stats_name_box.append(stats_v.name)
    return loss_v


_DYN_DOC_ATTN_COMPILE_CACHE: dict[tuple[Any, ...], Any] = {}


def dynamic_doc_attention(
    q: ag.Var,
    k: ag.Var,
    v: ag.Var,
    doc_id: ag.Var,
    *,
    scale: float | None = None,
    causal: bool = True,
) -> ag.Var:
    """Dynamic intra-document causal GQA attention inside ``StepGraph`` skipping ``doc_id < 0`` tails.

    - CPU: exact ``float64`` oracle matching ``document_block_mask_csr_numpy`` semantics.
    - GPU: zero-host-sync ``build_document_block_mask_gpu`` + ``CompiledAttention`` (forward &
      deterministic backward), pre-allocating static CSR workspaces on first eager warmup call so
      subsequent ``CUDAGraph`` capture and replay perform zero allocations and zero host syncs.
    """
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4 or doc_id.ndim != 2:
        raise ValueError(
            f"dynamic_doc_attention expects 4-D (B, H, T, D) q/k/v and 2-D [B, T] doc_id, "
            f"got {q.shape}, {k.shape}, {v.shape}, {doc_id.shape}"
        )
    b_dim, hq_dim, t_dim, d_dim = (int(x) for x in q.shape)
    _, hkv_dim, tkv_dim, dk_dim = (int(x) for x in k.shape)
    if tkv_dim != t_dim or dk_dim != d_dim or v.shape != k.shape or (hq_dim % hkv_dim) != 0:
        raise ValueError(f"dynamic_doc_attention shape mismatch: q={q.shape}, k={k.shape}, v={v.shape}")
    if doc_id.shape != (b_dim, t_dim):
        raise ValueError(f"dynamic_doc_attention: doc_id shape {doc_id.shape} != {(b_dim, t_dim)}")

    eff_scale = (1.0 / math.sqrt(float(d_dim))) if scale is None else float(scale)
    eff_causal = bool(causal)
    doc_sg = ag.stop_gradient(doc_id)
    qn, kn, vn, dn = q.name, k.name, v.name, doc_sg.name
    gpu_state: dict[str, Any] = {}

    def _fwd_np(ctx: dict[str, np.ndarray], outs: tuple[str, ...]) -> None:
        o64, _ = dynamic_doc_attention_f64(
            ctx[qn], ctx[kn], ctx[vn], ctx[dn], scale=eff_scale, causal=eff_causal
        )
        ctx[outs[0]][...] = o64.astype(ctx[outs[0]].dtype)

    def _bwd_np(
        ctx: dict[str, np.ndarray],
        douts: tuple[str, ...],
        dins: tuple[str | None, ...],
    ) -> None:
        dq, dk, dv = dynamic_doc_attention_bwd_f64(
            ctx[douts[0]], ctx[qn], ctx[kn], ctx[vn], ctx[dn], scale=eff_scale, causal=eff_causal
        )
        if dins[0] is not None:
            ctx[dins[0]][...] = dq.astype(ctx[dins[0]].dtype)
        if dins[1] is not None:
            ctx[dins[1]][...] = dk.astype(ctx[dins[1]].dtype)
        if dins[2] is not None:
            ctx[dins[2]][...] = dv.astype(ctx[dins[2]].dtype)

    def _ensure_gpu(ctx: dict[str, Any], q_t: Any, doc_t: Any) -> dict[str, Any]:
        if "attn" in gpu_state:
            return gpu_state
        import sleek
        from sleek.dsl.attention import AttentionVariant
        from sleek.ptx import resolve_target

        tgt_key = str(resolve_target(None))
        ckey = (d_dim, eff_causal, tgt_key)
        compiled = _DYN_DOC_ATTN_COMPILE_CACHE.get(ckey)
        if compiled is None:
            variant = AttentionVariant(
                name=f"hnet_dyn_doc_d{d_dim}_{'c' if eff_causal else 'f'}",
                head_dim=d_dim,
                causal=eff_causal,
                block_mask=True,
                doc_mask=True,
                batched=True,
            )
            compiled = sleek.compile(variant)
            _DYN_DOC_ATTN_COMPILE_CACHE[ckey] = compiled
        q_blk = int(compiled.q_block_size)
        kv_blk = int(compiled.kv_block_size)
        bm_fwd = allocate_document_block_mask_gpu(
            b_dim, t_dim, q_block_size=q_blk, kv_block_size=kv_blk, causal=eff_causal, ref=doc_t
        )
        lse = sleek.zeros(b_dim, hq_dim, t_dim, dtype=sleek.float32, device="cuda")
        gpu_state.update(
            {
                "attn": compiled,
                "bm_fwd": bm_fwd,
                "q_blk": q_blk,
                "kv_blk": kv_blk,
                "lse": lse,
            }
        )
        _ = (ctx, q_t)
        return gpu_state

    def _fwd_gpu(ctx: dict[str, Any], ins: tuple[str, ...], outs: tuple[str, ...]) -> None:
        st = _ensure_gpu(ctx, ctx[ins[0]], ctx[ins[3]])
        build_document_block_mask_gpu(
            ctx[ins[3]],
            workspace=st["bm_fwd"],
            q_block_size=st["q_blk"],
            kv_block_size=st["kv_blk"],
            causal=eff_causal,
        )
        st["attn"](
            ctx[ins[0]],
            ctx[ins[1]],
            ctx[ins[2]],
            scale=eff_scale,
            block_mask=st["bm_fwd"].to_block_mask(host=False),
            doc_id=ctx[ins[3]],
            out=ctx[outs[0]],
            lse=st["lse"],
        )

    def _bwd_gpu(
        ctx: dict[str, Any],
        ins: tuple[str, ...],
        outs: tuple[str, ...],
        douts: tuple[str, ...],
        dins: tuple[str | None, ...],
    ) -> None:
        import sleek

        st = _ensure_gpu(ctx, ctx[ins[0]], ctx[ins[3]])
        if "bwd_scratch" not in st:
            is_sm12 = str(getattr(st["attn"], "target", "")).startswith("sm_12")
            q_blk = 64 if (is_sm12 or d_dim == 256) else 128
            qb = (t_dim + q_blk - 1) // q_blk
            t_pad = ((t_dim + 127) // 128) * 128
            lse_log2 = sleek.zeros(b_dim, hq_dim, t_pad, dtype=sleek.float32, device="cuda")
            delta = sleek.zeros(b_dim, hq_dim, t_pad, dtype=sleek.float32, device="cuda")
            dq_accum = sleek.zeros(b_dim, hq_dim, t_pad, d_dim, dtype=sleek.float32, device="cuda")
            dq_sem = (
                sleek.zeros(b_dim, hq_dim, qb, dtype=sleek.int32, device="cuda")
                if is_sm12
                else sleek.zeros(b_dim, hq_dim, qb, 2, dtype=sleek.int32, device="cuda")
            )
            st["bwd_scratch"] = (lse_log2, delta, dq_accum, dq_sem)

        do_t = ctx[douts[0]]
        if str(do_t.dtype.name) == "bfloat16":
            do_bf16 = do_t
        else:
            if "do16" not in st:
                st["do16"] = sleek.zeros(b_dim, hq_dim, t_dim, d_dim, dtype=sleek.bfloat16, device="cuda")
            do_bf16 = st["do16"]
            cast_tensor_gpu(do_t, do_bf16)

        if dins[0] is not None and str(ctx[dins[0]].dtype.name) == "bfloat16":
            dq_dst = ctx[dins[0]]
        else:
            if "dq16" not in st:
                st["dq16"] = sleek.zeros(b_dim, hq_dim, t_dim, d_dim, dtype=sleek.bfloat16, device="cuda")
            dq_dst = st["dq16"]

        if dins[1] is not None and str(ctx[dins[1]].dtype.name) == "bfloat16":
            dk_dst = ctx[dins[1]]
        else:
            if "dk16" not in st:
                st["dk16"] = sleek.zeros(b_dim, hkv_dim, t_dim, d_dim, dtype=sleek.bfloat16, device="cuda")
            dk_dst = st["dk16"]

        if dins[2] is not None and str(ctx[dins[2]].dtype.name) == "bfloat16":
            dv_dst = ctx[dins[2]]
        else:
            if "dv16" not in st:
                st["dv16"] = sleek.zeros(b_dim, hkv_dim, t_dim, d_dim, dtype=sleek.bfloat16, device="cuda")
            dv_dst = st["dv16"]

        st["attn"].backward(
            ctx[ins[0]],
            ctx[ins[1]],
            ctx[ins[2]],
            ctx[outs[0]],
            st["lse"],
            do_bf16,
            scale=eff_scale,
            block_mask=st["bm_fwd"].to_block_mask(host=False),
            doc_id=ctx[ins[3]],
            out=(dq_dst, dk_dst, dv_dst),
            scratch=st["bwd_scratch"],
        )
        if dins[0] is not None and dq_dst is not ctx[dins[0]]:
            cast_tensor_gpu(dq_dst, ctx[dins[0]])
        if dins[1] is not None and dk_dst is not ctx[dins[1]]:
            cast_tensor_gpu(dk_dst, ctx[dins[1]])
        if dins[2] is not None and dv_dst is not ctx[dins[2]]:
            cast_tensor_gpu(dv_dst, ctx[dins[2]])

    (out,) = ag.custom_vjp(
        "hnet_dyn_doc_attn",
        inputs=(q, k, v, doc_sg),
        out_specs=(("doc_attn_o", q.shape, q.dtype),),
        fwd_numpy=_fwd_np,
        bwd_numpy=_bwd_np,
        fwd_gpu=_fwd_gpu,
        bwd_gpu=_bwd_gpu,
        saved_input_indices=(0, 1, 2, 3),
        saved_output_indices=(0,),
        deterministic=True,
        **_custom_vjp_bf16_kw(),
    )
    return out


# ---------------------------------------------------------------------------
# High-Level H-Net Dynamic Chunking Modules
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RoutingOutputs:
    """All traced outputs produced by ``RoutingModule.route_forward``."""

    p_eff: ag.Var
    b_mask_i32: ag.Var
    b_mask_f32: ag.Var
    c_t: ag.Var
    chunk_idx: ag.Var
    chunk_starts: ag.Var
    chunk_ends: ag.Var
    chunk_counts: ag.Var
    chunk_doc_id: ag.Var
    selected_positions: ag.Var
    is_first_mask: ag.Var
    valid_mask: ag.Var
    ratio_loss: ag.Var


class RoutingModule:
    """Cosine-dissimilarity boundary router with identity initialization (``W_q = W_k = I``)."""

    @staticmethod
    def param_specs(
        stage_cfg: HNetStageConfig,
        *,
        prefix: str = "",
        dtype: str = "bfloat16",
    ) -> dict[str, tuple[tuple[int, ...], str]]:
        d = int(stage_cfg.d_model)
        p = str(prefix)
        return {
            f"{p}W_q": ((d, d), str(dtype)),
            f"{p}W_k": ((d, d), str(dtype)),
        }

    @staticmethod
    def init_params(stage_cfg: HNetStageConfig, *, prefix: str = "") -> dict[str, np.ndarray]:
        """Initialize ``W_q = I`` and ``W_k = I`` (exact identity init per H-Net paper)."""
        d = int(stage_cfg.d_model)
        p = str(prefix)
        return {
            f"{p}W_q": np.eye(d, dtype=np.float32),
            f"{p}W_k": np.eye(d, dtype=np.float32),
        }

    @staticmethod
    def param_wd_scales(stage_cfg: HNetStageConfig, *, prefix: str = "") -> dict[str, float]:
        _ = stage_cfg
        p = str(prefix)
        return {f"{p}W_q": 1.0, f"{p}W_k": 1.0}

    @staticmethod
    def route_forward(
        x_enc: ag.Var,
        doc_id: ag.Var,
        params: dict[str, ag.Var],
        stage_cfg: HNetStageConfig,
        *,
        prefix: str = "",
        eps: float = 1e-6,
    ) -> RoutingOutputs:
        """Trace the full H-Net boundary routing pass into ``StepGraph`` (zero host sync)."""
        b, l_dim, d = (int(v) for v in x_enc.shape)
        p = str(prefix)
        is_first, valid = doc_id_to_masks(doc_id)

        x_2d = ag.reshape(x_enc, (b * l_dim, d))
        q = ag.reshape(ag.linear(x_2d, params[f"{p}W_q"]), (b, l_dim, d))
        k = ag.reshape(ag.linear(x_2d, params[f"{p}W_k"]), (b, l_dim, d))

        q_n = ag.l2_normalize(q, eps=eps)
        k_n = ag.l2_normalize(k, eps=eps)
        k_prev = ag.causal_shift(k_n, doc_id=doc_id)

        cos_sim = ag.sum_last(ag.mul(q_n, k_prev), keepdim=False)
        p_eff = router_prob_from_cos(cos_sim, is_first, valid)

        (
            b_i32,
            b_f32,
            chunk_idx,
            chunk_starts,
            chunk_ends,
            chunk_counts,
            chunk_doc_id,
            selected_positions,
        ) = compute_chunk_routing_indices(p_eff, doc_id, max_chunks=stage_cfg.max_chunks)

        c_t = selected_confidence(p_eff, b_f32, valid)
        r_loss = hnet_ratio_loss(
            p_eff,
            b_f32,
            valid,
            target_ratio=stage_cfg.target_ratio,
            weight=stage_cfg.ratio_loss_weight,
        )
        return RoutingOutputs(
            p_eff=p_eff,
            b_mask_i32=b_i32,
            b_mask_f32=b_f32,
            c_t=c_t,
            chunk_idx=chunk_idx,
            chunk_starts=chunk_starts,
            chunk_ends=chunk_ends,
            chunk_counts=chunk_counts,
            chunk_doc_id=chunk_doc_id,
            selected_positions=selected_positions,
            is_first_mask=is_first,
            valid_mask=valid,
            ratio_loss=r_loss,
        )

    @staticmethod
    def route_forward_numpy(
        x_enc: np.ndarray,
        doc_id: np.ndarray,
        params: dict[str, np.ndarray],
        stage_cfg: HNetStageConfig,
        *,
        prefix: str = "",
        eps: float = 1e-6,
    ) -> dict[str, Any]:
        """Exact ``float64`` NumPy oracle matching ``RoutingModule.route_forward``."""
        x64 = np.asarray(x_enc, dtype=np.float64)
        doc = np.asarray(doc_id, dtype=np.int32)
        b, l_dim, d = x64.shape
        p = str(prefix)
        wq = np.asarray(params[f"{p}W_q"], dtype=np.float64)
        wk = np.asarray(params[f"{p}W_k"], dtype=np.float64)

        is_first, valid = doc_id_to_masks_numpy(doc)
        q = (x64.reshape(b * l_dim, d) @ wq.T).reshape(b, l_dim, d)
        k = (x64.reshape(b * l_dim, d) @ wk.T).reshape(b, l_dim, d)
        q_n = q / np.sqrt(np.sum(q * q, axis=-1, keepdims=True) + float(eps))
        k_n = k / np.sqrt(np.sum(k * k, axis=-1, keepdims=True) + float(eps))

        k_prev = np.zeros_like(k_n)
        if l_dim > 1:
            same = (doc[:, 1:] >= 0) & (doc[:, :-1] == doc[:, 1:])
            k_prev[:, 1:, :] = np.where(same[:, :, None], k_n[:, :-1, :], 0.0)

        cos_sim = np.sum(q_n * k_prev, axis=-1)
        p_eff = valid * (0.5 * (1.0 - cos_sim) * (1.0 - is_first) + is_first)
        b_bool = (valid > 0.0) & ((is_first > 0.0) | (p_eff >= 0.5))
        b_i32 = b_bool.astype(np.int32)
        b_f64 = b_bool.astype(np.float64)
        c_t = valid * (p_eff * b_f64 + (1.0 - p_eff) * (1.0 - b_f64))

        ci = prefix_chunk_indices_numpy(b_i32, doc_id=doc, max_chunks=stage_cfg.max_chunks, force_first=True)
        rl = hnet_ratio_loss_numpy(
            p_eff, b_f64, stage_cfg.target_ratio, valid_mask=valid, weight=stage_cfg.ratio_loss_weight
        )
        return {
            "p_eff": p_eff,
            "b_mask_i32": b_i32,
            "b_mask_f64": b_f64,
            "c_t": c_t,
            "chunk_idx": ci.chunk_idx,
            "chunk_starts": ci.chunk_starts,
            "chunk_ends": ci.chunk_ends,
            "chunk_counts": ci.chunk_counts,
            "chunk_doc_id": ci.chunk_doc_id,
            "selected_positions": ci.selected_positions,
            "is_first_mask": is_first,
            "valid_mask": valid,
            "ratio_loss_info": rl,
        }


class ChunkLayer:
    """Static-capacity ragged compaction + width expansion (``gather_rows`` + zero/learned pad)."""

    @staticmethod
    def param_specs(
        stage_cfg: HNetStageConfig,
        *,
        prefix: str = "",
        dtype: str = "bfloat16",
    ) -> dict[str, tuple[tuple[int, ...], str]]:
        if stage_cfg.use_pad_dimension and int(stage_cfg.d_next) > int(stage_cfg.d_model):
            return {f"{prefix}pad_dimension": ((int(stage_cfg.d_next) - int(stage_cfg.d_model),), str(dtype))}
        return {}

    @staticmethod
    def init_params(stage_cfg: HNetStageConfig, *, prefix: str = "") -> dict[str, np.ndarray]:
        if stage_cfg.use_pad_dimension and int(stage_cfg.d_next) > int(stage_cfg.d_model):
            return {
                f"{prefix}pad_dimension": np.zeros(
                    (int(stage_cfg.d_next) - int(stage_cfg.d_model),), dtype=np.float32
                )
            }
        return {}

    @staticmethod
    def param_wd_scales(stage_cfg: HNetStageConfig, *, prefix: str = "") -> dict[str, float]:
        if stage_cfg.use_pad_dimension and int(stage_cfg.d_next) > int(stage_cfg.d_model):
            return {f"{prefix}pad_dimension": 0.0}
        return {}

    @staticmethod
    def forward(
        x_enc: ag.Var,
        routing: RoutingOutputs,
        stage_cfg: HNetStageConfig,
        *,
        params: dict[str, ag.Var] | None = None,
        prefix: str = "",
    ) -> tuple[ag.Var, ag.Var, ag.Var]:
        """Compact ``x_enc: [B, L, D]`` -> ``(x_next: [B, M_cap, D_next], p_chunk: [B, M_cap, 1], chunk_doc_id)``."""
        b, l_dim, _d = (int(v) for v in x_enc.shape)
        x_chunk = ag.gather_rows(x_enc, routing.selected_positions, count=routing.chunk_counts)
        p_chunk = ag.gather_rows(
            ag.reshape(routing.p_eff, (b, l_dim, 1)),
            routing.selected_positions,
            count=routing.chunk_counts,
        )
        if int(stage_cfg.d_next) > int(stage_cfg.d_model):
            if stage_cfg.use_pad_dimension:
                if params is None:
                    raise ValueError("ChunkLayer.forward with use_pad_dimension=True requires params")
                x_next = pad_channels_learned(x_chunk, params[f"{prefix}pad_dimension"])
            else:
                x_next = ag.pad_channels(x_chunk, int(stage_cfg.d_next))
        else:
            x_next = x_chunk
        return x_next, p_chunk, routing.chunk_doc_id

    @staticmethod
    def forward_numpy(
        x_enc: np.ndarray,
        routing_np: dict[str, Any],
        stage_cfg: HNetStageConfig,
        *,
        params: dict[str, np.ndarray] | None = None,
        prefix: str = "",
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        x64 = np.asarray(x_enc, dtype=np.float64)
        b, l_dim, d = x64.shape
        x_chunk = gather_rows_batched_numpy(x64, routing_np["selected_positions"], routing_np["chunk_counts"])
        p_chunk = gather_rows_batched_numpy(
            routing_np["p_eff"].reshape(b, l_dim, 1),
            routing_np["selected_positions"],
            routing_np["chunk_counts"],
        )
        if int(stage_cfg.d_next) > d:
            x_next = np.zeros((b, int(stage_cfg.max_chunks), int(stage_cfg.d_next)), dtype=np.float64)
            x_next[:, :, :d] = x_chunk
            if stage_cfg.use_pad_dimension:
                if params is None:
                    raise ValueError("ChunkLayer.forward_numpy with use_pad_dimension=True requires params")
                pad_v = np.asarray(params[f"{prefix}pad_dimension"], dtype=np.float64)
                x_next[:, :, d:] = pad_v[None, None, :]
        else:
            x_next = x_chunk
        return x_next, p_chunk, routing_np["chunk_doc_id"]


class DeChunkLayer:
    """Exact EMA smoothing + deterministic broadcast + STE modulation + residual skip (+ optional RMSNorm)."""

    @staticmethod
    def param_specs(
        stage_cfg: HNetStageConfig,
        *,
        prefix: str = "",
        dtype: str = "bfloat16",
    ) -> dict[str, tuple[tuple[int, ...], str]]:
        d = int(stage_cfg.d_model)
        p = str(prefix)
        res_dt = (
            "float32"
            if (str(stage_cfg.residual_proj_dtype) == "float32" or str(dtype) == "float32")
            else str(stage_cfg.residual_proj_dtype)
        )
        specs: dict[str, tuple[tuple[int, ...], str]] = {
            f"{p}residual_proj": ((d, d), res_dt),
        }
        if stage_cfg.use_dechunk_norm:
            specs[f"{p}dechunk_norm_w"] = ((d,), str(dtype))
        return specs

    @staticmethod
    def init_params(
        stage_cfg: HNetStageConfig,
        *,
        prefix: str = "",
        seed: int = 0,
    ) -> dict[str, np.ndarray]:
        d = int(stage_cfg.d_model)
        p = str(prefix)
        mode = stage_cfg.residual_proj_init
        if mode == "identity":
            res_w = np.eye(d, dtype=np.float32)
        elif mode == "zero":
            res_w = np.zeros((d, d), dtype=np.float32)
        else:
            rng = np.random.default_rng(int(seed))
            arr = rng.normal(loc=0.0, scale=float(stage_cfg.init_std), size=(d, d))
            bound = 2.0 * float(stage_cfg.init_std)
            res_w = np.clip(arr, -bound, bound).astype(np.float32)
        out: dict[str, np.ndarray] = {f"{p}residual_proj": res_w}
        if stage_cfg.use_dechunk_norm:
            out[f"{p}dechunk_norm_w"] = np.ones((d,), dtype=np.float32)
        return out

    @staticmethod
    def param_wd_scales(stage_cfg: HNetStageConfig, *, prefix: str = "") -> dict[str, float]:
        p = str(prefix)
        scales: dict[str, float] = {f"{p}residual_proj": 1.0}
        if stage_cfg.use_dechunk_norm:
            scales[f"{p}dechunk_norm_w"] = 0.0
        return scales

    @staticmethod
    def forward(
        z_main: ag.Var,
        x_enc: ag.Var,
        p_chunk: ag.Var,
        routing: RoutingOutputs,
        params: dict[str, ag.Var],
        stage_cfg: HNetStageConfig,
        *,
        prefix: str = "",
        ste_mode: str = "straight_through",
        residual_scale: float = 1.0,
    ) -> ag.Var:
        """Expand coarse ``z_main: [B, M_cap, D_next or D]`` back to ``[B, L, D]``."""
        b, l_dim, d = (int(v) for v in x_enc.shape)
        p = str(prefix)

        if int(z_main.shape[-1]) > d:
            z_chunk = ag.slice_channels(z_main, d)
        else:
            z_chunk = z_main

        z_bar = ag.gated_ema_scan(
            z_chunk,
            p_chunk,
            doc_id=routing.chunk_doc_id,
            count=routing.chunk_counts,
        )
        z_up = ag.segment_broadcast(
            z_bar,
            routing.chunk_idx,
            routing.chunk_starts,
            routing.chunk_ends,
            chunk_counts=routing.chunk_counts,
        )
        z_mod = ste_modulate(z_up, routing.c_t, mode=ste_mode)

        z_mod_2d = ag.reshape(z_mod, (b * l_dim, d))
        x_enc_2d = ag.reshape(x_enc, (b * l_dim, d))
        if str(stage_cfg.residual_proj_dtype) == "float32":
            res_2d = fp32_linear_bf16_io(x_enc_2d, params[f"{p}residual_proj"])
        else:
            res_2d = ag.linear(x_enc_2d, params[f"{p}residual_proj"])
        r_sc = float(residual_scale)
        if r_sc != 1.0:
            res_2d = ag.scale(res_2d, r_sc)
        summed = ag.add(z_mod_2d, res_2d)
        if stage_cfg.use_dechunk_norm:
            merged = ag.rms_norm(summed, params[f"{p}dechunk_norm_w"], eps=stage_cfg.rms_norm_eps)
        else:
            merged = summed
        return ag.reshape(merged, (b, l_dim, d))

    @staticmethod
    def forward_numpy(
        z_main: np.ndarray,
        x_enc: np.ndarray,
        p_chunk: np.ndarray,
        routing_np: dict[str, Any],
        params: dict[str, np.ndarray],
        stage_cfg: HNetStageConfig,
        *,
        prefix: str = "",
        ste_mode: str = "straight_through",
        residual_scale: float = 1.0,
    ) -> np.ndarray:
        """Exact ``float64`` NumPy oracle matching ``DeChunkLayer.forward``."""
        zm64 = np.asarray(z_main, dtype=np.float64)
        xe64 = np.asarray(x_enc, dtype=np.float64)
        b, l_dim, d = xe64.shape
        p = str(prefix)

        z_chunk = zm64[:, :, :d]
        z_bar = gated_ema_scan_reference_f64(
            z_chunk,
            np.asarray(p_chunk, dtype=np.float64),
            doc_id=routing_np["chunk_doc_id"],
            count=routing_np["chunk_counts"],
        )
        assert isinstance(z_bar, np.ndarray)
        z_up = segment_broadcast_numpy(z_bar, routing_np["chunk_idx"])
        if ste_mode == "exact_c":
            z_mod = z_up * routing_np["c_t"][:, :, None]
        else:
            z_mod = z_up

        res_w = np.asarray(params[f"{p}residual_proj"], dtype=np.float64)
        res = (xe64.reshape(b * l_dim, d) @ res_w.T).reshape(b, l_dim, d) * float(residual_scale)
        h = z_mod + res
        if stage_cfg.use_dechunk_norm:
            norm_w = np.asarray(params[f"{p}dechunk_norm_w"], dtype=np.float64)
            ms = np.mean(h * h, axis=-1, keepdims=True)
            return (h / np.sqrt(ms + float(stage_cfg.rms_norm_eps))) * norm_w[None, None, :]
        return h
